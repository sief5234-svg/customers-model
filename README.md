# Customers - Streamlit App

A Streamlit app that predicts customer churn using a Logistic Regression pipeline.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Model check
- Test accuracy: 0.733
- Test F1-score: 0.456

The preprocessing (missing-value handling, scaling and categorical encoding) is included inside `model.pkl`.
The model was trained using all input columns except `customer_id` and `churn`.
