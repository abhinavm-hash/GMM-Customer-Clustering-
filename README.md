# Minor Project 23: Soft Customer Clustering using GMM

## Aim
Hard clustering puts each customer in only one group. A Gaussian Mixture Model, trained with
Expectation-Maximization, gives the probability of a customer belonging to each group.

## Data
1,000 synthetic customers, 10 numeric features and 1 categorical feature (preferred channel).
Some values are missing and are filled with the median. `true_segment` is used only for testing.

## Results
| Model | Precision | Recall | F1 | Silhouette |
|---|---|---|---|---|
| K-Means | 0.952 | 0.949 | 0.949 | 0.241 |
| Agglomerative | 0.958 | 0.957 | 0.957 | 0.233 |
| GMM (diag, k=4) | 0.975 | 0.975 | 0.975 | 0.233 |
| GMM with channel | 0.732 | 0.642 | 0.644 | 0.094 |

GMM ROC-AUC: 0.999. Customers with highest probability below 0.70: 21.

## Observations
- 5-fold cross-validation and BIC were used to tune the number of clusters and covariance type.
- BIC chose diag covariance with 4 clusters. Cross-validated likelihood preferred 8 clusters.
  BIC was used because it penalises extra parameters and 4 segments are easier to use.
- One-hot encoding the channel reduced performance, so it is not used in the final model.
- Online ratio, recency and purchase frequency were the most important features.

## Limitations
The data is synthetic, so the scores are higher than we should expect on real customer data.

## How to run
    pip install -r requirements.txt
    python prototype.py
    streamlit run app.py

## Using the model
Load `outputs/model.pkl` with joblib, apply `preprocess.transform` to the numeric columns of
new data, then call `gmm.predict_proba`. Retrain when customer behaviour changes.
Only load model files that you trust.
