# Telco Churn Prediction (Capstone)

## Problem & Dataset
Predict whether a telecom customer will churn based on demographics, account details, and service usage.
The dataset is provided in `data/telco.csv` with the target column `Churn Label`.

## Training Pipeline
Run the training script to fit a Logistic Regression model and save artifacts:

```bash
py -m src.training_pipeline
python train.py
```

Artifacts created in the repo root:
- `logistic_regression_model.joblib`
- `preprocessor.joblib`

## Evaluation
The training script prints ROC-AUC and F1 on a held-out test split.

## Notebook
Open `notebook.ipynb` to review data preparation, EDA, model selection/tuning, and feature importance.

## API Service
Start the FastAPI app locally:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
python predict.py
```

Example request payload:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"data\": {\"Age\": 37, \"Gender\": \"Male\"}}"
```

Note: send all original feature keys from the training data for reliable results.

## Docker
Build and run the container:

```bash
docker build -t telco-churn-api .
docker run -p 8000:8000 telco-churn-api
```

## Dependencies
Install pinned dependencies:

```bash
py -m pip install -r requirements.txt
```

## Deployment
Live service URL:
https://mlzcampcapstone1-production.up.railway.app

Example request:

```bash
curl -X POST "https://mlzcampcapstone1-production.up.railway.app/predict" \
  -H "Content-Type: application/json" \
  -d "{\"data\": {\"Customer ID\":\"8779-QRDMV\",\"Gender\":\"Male\",\"Age\":78,\"Under 30\":\"No\",\"Senior Citizen\":\"Yes\",\"Married\":\"No\",\"Dependents\":\"No\",\"Number of Dependents\":0,\"Country\":\"United States\",\"State\":\"California\",\"City\":\"Los Angeles\",\"Zip Code\":90022,\"Latitude\":34.02381,\"Longitude\":-118.156582,\"Population\":68701,\"Quarter\":\"Q3\",\"Referred a Friend\":\"No\",\"Number of Referrals\":0,\"Tenure in Months\":1,\"Offer\":\"None\",\"Phone Service\":\"No\",\"Avg Monthly Long Distance Charges\":0.0,\"Multiple Lines\":\"No\",\"Internet Service\":\"Yes\",\"Internet Type\":\"DSL\",\"Avg Monthly GB Download\":8,\"Online Security\":\"No\",\"Online Backup\":\"No\",\"Device Protection Plan\":\"Yes\",\"Premium Tech Support\":\"No\",\"Streaming TV\":\"No\",\"Streaming Movies\":\"Yes\",\"Streaming Music\":\"No\",\"Unlimited Data\":\"No\",\"Contract\":\"Month-to-Month\",\"Paperless Billing\":\"Yes\",\"Payment Method\":\"Bank Withdrawal\",\"Monthly Charge\":39.65,\"Total Charges\":39.65,\"Total Refunds\":0.0,\"Total Extra Data Charges\":20,\"Total Long Distance Charges\":0.0,\"Total Revenue\":59.65,\"Satisfaction Score\":3,\"Customer Status\":\"Churned\",\"Churn Score\":91,\"CLTV\":5433,\"Churn Category\":\"Competitor\",\"Churn Reason\":\"Competitor offered more data\"}}"
```
