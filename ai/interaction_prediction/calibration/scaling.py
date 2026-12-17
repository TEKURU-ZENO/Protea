import json
import os
from typing import Optional
import numpy as np
from scipy.optimize import minimize_scalar


class ProbabilityCalibrator:
    """Validation-fitted Temperature Scaling calibrator with ECE & Brier metrics."""

    def __init__(self, params_path: str = "data/benchmarks/calibration_params.json"):
        self.params_path = params_path
        self.temperature: float = 1.0
        self.is_fitted: bool = False
        self.method_name: str = "uncalibrated"
        self.last_ece: Optional[float] = None
        self.last_brier: Optional[float] = None
        self._load_params()

    def _load_params(self) -> None:
        if os.path.exists(self.params_path):
            try:
                with open(self.params_path, "r", encoding="utf-8") as f:
                    d = json.load(f)
                self.temperature = float(d.get("temperature", 1.0))
                self.is_fitted = bool(d.get("is_fitted", True))
                self.method_name = str(d.get("method_name", "temperature_scaling"))
                self.last_ece = d.get("test_ece_after")
                self.last_brier = d.get("test_brier_after")
            except Exception:
                pass

    @staticmethod
    def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        n = max(len(y_true), 1)
        for i in range(n_bins):
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
            if np.any(mask):
                acc = float(np.mean(y_true[mask]))
                conf = float(np.mean(y_prob[mask]))
                ece += (np.sum(mask) / n) * abs(acc - conf)
        return float(ece)

    @staticmethod
    def compute_brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        return float(np.mean((y_prob - y_true) ** 2))

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray) -> float:
        """Fits scalar temperature T minimizing validation negative log-likelihood (NLL)."""
        val_logits = np.asarray(val_logits, dtype=np.float64)
        val_labels = np.asarray(val_labels, dtype=np.float64)

        def nll(temp: float) -> float:
            scaled = np.clip(val_logits / temp, -50.0, 50.0)
            probs = 1.0 / (1.0 + np.exp(-scaled))
            probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
            return float(-np.mean(val_labels * np.log(probs) + (1.0 - val_labels) * np.log(1.0 - probs)))

        res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
        self.temperature = float(res.x)
        self.is_fitted = True
        self.method_name = f"temperature_scaling(T={self.temperature:.4f})"
        return self.temperature

    def calibrate(self, probability: float) -> float:
        """Applies temperature scaling to a raw sigmoid score in (0, 1)."""
        prob_clipped = float(np.clip(probability, 1e-7, 1.0 - 1e-7))
        logit = np.log(prob_clipped / (1.0 - prob_clipped))
        scaled_logit = np.clip(logit / max(self.temperature, 1e-4), -50.0, 50.0)
        return float(1.0 / (1.0 + np.exp(-scaled_logit)))

    def calibrate_logits(self, logits: np.ndarray) -> np.ndarray:
        scaled = np.clip(np.asarray(logits, dtype=np.float64) / max(self.temperature, 1e-4), -50.0, 50.0)
        return 1.0 / (1.0 + np.exp(-scaled))


calibrator = ProbabilityCalibrator()
