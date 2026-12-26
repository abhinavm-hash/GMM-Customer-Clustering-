# Demo app. Run prototype.py first, then: streamlit run app.py
import joblib
import pandas as pd
import streamlit as st

saved = joblib.load("outputs/model.pkl")
st.title("Customer Segment Predictor")

limits = {"age": (18, 75, 34), "annual_income_k": (12, 220, 80), "spending_score": (1, 100, 60),
          "purchase_frequency_month": (0, 20, 6), "avg_basket_value": (8, 320, 80),
          "online_ratio": (0.0, 1.0, 0.6), "discount_sensitivity": (0.0, 1.0, 0.5),
          "category_diversity": (1, 12, 5), "recency_days": (0, 180, 15),
          "loyalty_years": (0.0, 15.0, 3.0)}
values = {name: st.slider(name.replace("_", " "), *limits[name]) for name in saved["features"]}

if st.button("Predict"):
    X = saved["preprocess"].transform(pd.DataFrame([values]))
    probs = saved["gmm"].predict_proba(X)[0]
    out = pd.Series(probs, index=[saved["names"][i] for i in range(len(probs))])
    st.success("Most likely segment: " + out.idxmax())
    st.bar_chart(out)
