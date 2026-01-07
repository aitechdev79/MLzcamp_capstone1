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
Provide either a URL for the deployed service or a short video/image showing interaction with the deployed API.
