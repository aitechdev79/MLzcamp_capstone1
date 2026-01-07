# Repository Guidelines

## Project Structure & Module Organization
- `main.py`: thin entrypoint that exposes the FastAPI app from `service/app.py`.
- `logistic_regression_model.joblib` and `preprocessor.joblib`: serialized artifacts loaded at runtime.
- `data/`: raw dataset (`data/telco.csv`).
- `src/`: model training and inference utilities (e.g., `src/training_pipeline.py`, `src/predict.py`).
- `service/app.py`: FastAPI service layer that validates input and calls the model.
- `models/`: reserved for future code or packaging.
- `Dockerfile`: container build for the API service.

## Build, Test, and Development Commands
- `pip install fastapi uvicorn pydantic pandas scikit-learn joblib`: install runtime dependencies (see `Dockerfile`).
- `uvicorn main:app --host 0.0.0.0 --port 8000`: run the API locally.
- `docker build -t telco-churn-api .`: build the container image.
- `docker run -p 8000:8000 telco-churn-api`: run the containerized API.

## Coding Style & Naming Conventions
- Python: 4-space indentation, snake_case for functions/variables, PascalCase for classes (e.g., `CustomerFeatures`).
- Keep API payload fields aligned with training feature names; avoid renaming inputs without updating the preprocessor pipeline.
- Prefer small, focused modules if you move logic into `src/` or `service/`.

## Testing Guidelines
- No automated tests are currently in the repository.
- If adding tests, use `pytest` and place them in `tests/` with names like `test_api.py`.
- Minimal validation: send a sample POST to `/predict` and verify a JSON response.

## Commit & Pull Request Guidelines
- No Git history is available here; default to Conventional Commits (e.g., `feat: add batch prediction endpoint`).
- PRs should include a clear description, reproduction or test steps, and note any model/artifact changes.
- If you add new artifacts, document their source and training context.

## Security & Configuration Tips
- Do not commit secrets or API keys; use environment variables or a local `.env` that is git-ignored.
- Treat model artifacts as build outputs; version them only when they are part of a release.

## Agent-Specific Instructions
- Follow repository instructions in `AGENTS.md` when using automated agents.
