# Minor Project 23 - Soft customer clustering using Gaussian Mixture Models
# Run: python prototype.py

# %% Imports
import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, f1_score, precision_score,
                             recall_score, roc_auc_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# %% Load the data
# The data is synthetic. true_segment is used only for testing, never for training.
data = pd.read_csv("data/customers_synthetic.csv")
numeric = ["age", "annual_income_k", "spending_score", "purchase_frequency_month",
           "avg_basket_value", "online_ratio", "discount_sensitivity",
           "category_diversity", "recency_days", "loyalty_years"]
categorical = ["preferred_channel"]
features = numeric + categorical
print(data.shape)
print(data[features].isna().sum())

# %% Preprocessing
# Numbers: fill missing values with the median, then scale.
# Channel: one-hot encoding (App / Online / Store).
preprocess = ColumnTransformer([
    ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric),
    ("cat", OneHotEncoder(sparse_output=False), categorical),
])
X_all = preprocess.fit_transform(data[features])
print("Shape after encoding:", X_all.shape)

# The one-hot columns are only 0 or 1, which does not suit a Gaussian model.
# So the final model uses the numeric columns, and the encoded version is
# tested separately in the comparison below.
features = numeric
preprocess = Pipeline([("fill", SimpleImputer(strategy="median")),
                       ("scale", StandardScaler())])
X = preprocess.fit_transform(data[features])

# %% Tuning with 5-fold cross-validation
# The score is the average log-likelihood on the held-out fold (higher is better).
folds = KFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for cov in ["full", "tied", "diag", "spherical"]:
    for k in range(2, 9):
        model = GaussianMixture(k, covariance_type=cov, n_init=3, max_iter=300, random_state=42)
        cv = cross_val_score(model, X, cv=folds).mean()
        rows.append({"covariance": cov, "k": k, "cv_log_likelihood": cv,
                     "bic": model.fit(X).bic(X)})
tuning = pd.DataFrame(rows)
tuning.to_csv("outputs/tuning_results.csv", index=False)
best = tuning.loc[tuning.bic.idxmin()]
best_cv = tuning.loc[tuning.cv_log_likelihood.idxmax()]
print("Best by BIC:", best.covariance, best.k)
print("Best by cross-validation:", best_cv.covariance, best_cv.k)

# %% Train the final model (chosen by BIC)
k, cov = int(best.k), best.covariance
gmm = GaussianMixture(k, covariance_type=cov, n_init=5, max_iter=500, random_state=42).fit(X)
prob = gmm.predict_proba(X)

# %% Compare with other methods
# Cluster numbers are random, so match them to the true segments before scoring.
segments = sorted(data.true_segment.unique())
y = data.true_segment.map({s: i for i, s in enumerate(segments)}).to_numpy()

def match(labels):
    n = max(len(segments), labels.max() + 1)
    table = np.zeros((n, n))
    for c, t in zip(labels, y):
        table[c, t] += 1
    rows_, cols_ = linear_sum_assignment(-table)
    return dict(zip(rows_, cols_))

def scores(name, labels):
    mapping = match(labels)
    pred = np.array([mapping[c] for c in labels])
    return {"model": name,
            "precision": precision_score(y, pred, average="macro"),
            "recall": recall_score(y, pred, average="macro"),
            "f1": f1_score(y, pred, average="macro"),
            "silhouette": silhouette_score(X, labels)}, pred

models = {
    "K-Means": KMeans(k, n_init=10, random_state=42).fit_predict(X),
    "Agglomerative": AgglomerativeClustering(k).fit_predict(X),
    "GMM": prob.argmax(axis=1),
}
rows = [scores(n, l)[0] for n, l in models.items()]
with_channel = GaussianMixture(k, covariance_type=cov, n_init=5, max_iter=500,
                               random_state=42).fit_predict(X_all)
extra = scores("GMM + channel", with_channel)[0]
extra["silhouette"] = silhouette_score(X_all, with_channel)
comparison = pd.DataFrame(rows + [extra])
comparison.to_csv("outputs/model_comparison.csv", index=False)
print(comparison.round(4))

mapping = match(models["GMM"])
assert k == len(segments), "ROC-AUC needs one cluster per segment"
order = [c for c, t in sorted(mapping.items(), key=lambda p: p[1])]
pred = scores("GMM", models["GMM"])[1]
auc = roc_auc_score(y, prob[:, order], multi_class="ovr")
print("GMM ROC-AUC:", round(auc, 4))

# %% Feature importance
# Shuffle one column at a time and see how much the F1 score drops.
rng = np.random.default_rng(42)
base_f1 = f1_score(y, pred, average="macro")
drop = {}
for col in features:
    values = []
    for _ in range(10):
        copy = data[features].copy()
        copy[col] = rng.permutation(copy[col].to_numpy())
        new = [mapping[c] for c in gmm.predict(preprocess.transform(copy))]
        values.append(base_f1 - f1_score(y, new, average="macro"))
    drop[col] = np.mean(values)
importance = pd.Series(drop).sort_values()
importance.to_csv("outputs/feature_importance.csv", header=["f1_drop"])

# %% Save results and model
names = {c: segments[t] for c, t in mapping.items()}  # names come from the test labels
result = data.copy()
result["segment"] = [names[c] for c in models["GMM"]]
result["confidence"] = prob.max(axis=1).round(4)
for c in range(k):
    result[f"prob_{names[c]}"] = prob[:, c].round(4)
result.to_csv("outputs/clustered_customers.csv", index=False)
profile = result.groupby("segment")[numeric].mean().round(2)
profile.to_csv("outputs/cluster_profiles.csv")

metrics = {"covariance": cov, "k": k, "bic": round(float(gmm.bic(X)), 1),
           "roc_auc": round(float(auc), 4),
           **{m: round(float(comparison.iloc[2][m]), 4)
              for m in ["precision", "recall", "f1", "silhouette"]},
           "customers_below_70_percent": int((prob.max(axis=1) < 0.7).sum())}
with open("outputs/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
joblib.dump({"preprocess": preprocess, "gmm": gmm, "features": features, "names": names},
            "outputs/model.pkl")
print(metrics)

# %% Chart: model comparison
comparison.set_index("model").plot.bar(rot=0, figsize=(8, 4.5), title="Model comparison")
plt.legend(loc="lower right")
plt.tight_layout(); plt.savefig("outputs/model_comparison.png", dpi=150); plt.show()

# %% Chart: BIC for each setting
tuning.pivot(index="k", columns="covariance", values="bic").plot(marker="o", figsize=(8, 4.5))
plt.ylabel("BIC (lower is better)"); plt.title("Choosing k and covariance type")
plt.tight_layout(); plt.savefig("outputs/tuning_bic.png", dpi=150); plt.show()

# %% Chart: feature importance
importance.plot.barh(figsize=(8, 5), title="Feature importance (drop in F1)")
plt.tight_layout(); plt.savefig("outputs/feature_importance.png", dpi=150); plt.show()

# %% Chart: confusion matrix
ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=segments, xticks_rotation=30)
plt.tight_layout(); plt.savefig("outputs/confusion_matrix.png", dpi=150); plt.show()

# %% Chart: clusters in 2D
points = PCA(2).fit_transform(X)
plt.figure(figsize=(8, 5.5))
for name in segments:
    m = result.segment == name
    plt.scatter(points[m, 0], points[m, 1], s=15, alpha=0.6, label=name)
plt.legend(); plt.title("Customer segments (PCA)")
plt.tight_layout(); plt.savefig("outputs/clusters.png", dpi=150); plt.show()

# %% Chart: confidence
plt.figure(figsize=(8, 4.5))
plt.hist(prob.max(axis=1), bins=30)
plt.xlabel("Highest membership probability"); plt.ylabel("Customers")
plt.tight_layout(); plt.savefig("outputs/confidence.png", dpi=150); plt.show()
