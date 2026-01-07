from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd


class ChurnModel:
    def __init__(
        self,
        model_path: str = "logistic_regression_model.joblib",
        preprocessor_path: str = "preprocessor.joblib",
    ) -> None:
        self.model_path = Path(model_path)
        self.preprocessor_path = Path(preprocessor_path)
        self.model = None
        self.preprocessor = None
        self.required_features: Optional[list[str]] = None

    def load(self) -> None:
        self.model = joblib.load(self.model_path)
        self.preprocessor = joblib.load(self.preprocessor_path)
        if hasattr(self.preprocessor, "feature_names_in_"):
            self.required_features = list(self.preprocessor.feature_names_in_)

    def _prepare_frame(self, data: Dict[str, Any]) -> pd.DataFrame:
        if self.required_features:
            missing = [name for name in self.required_features if name not in data]
            if missing:
                raise ValueError(f"Missing required features: {', '.join(missing)}")
            ordered = {name: data[name] for name in self.required_features}
            return pd.DataFrame([ordered])
        return pd.DataFrame([data])

    def predict_proba(self, data: Dict[str, Any]) -> float:
        if self.model is None or self.preprocessor is None:
            self.load()
        frame = self._prepare_frame(data)
        processed = self.preprocessor.transform(frame)
        if hasattr(processed, "toarray"):
            processed = processed.toarray()
        proba = self.model.predict_proba(processed)[:, 1][0]
        return float(proba)
