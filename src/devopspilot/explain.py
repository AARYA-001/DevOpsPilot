"""Per-prediction explanations for the linear model."""

from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline


def explain_prediction(model: Pipeline, frame: pd.DataFrame) -> dict[str, Any]:
    """Split one prediction's log-odds into a baseline and feature effects.

    Effects are measured against the average training record. They are
    log-odds values, not percentage points, and they are not causes.
    """
    classifier = model.named_steps["classifier"]
    scaled = model.named_steps["scaler"].transform(frame)[0]
    contributions = classifier.coef_[0] * scaled

    factors = [
        {
            "feature": name,
            "value": frame[name].iloc[0].item(),
            "contribution": round(float(amount), 6),
            "effect": "raises_risk" if amount > 0 else "lowers_risk",
        }
        for name, amount in zip(frame.columns, contributions, strict=True)
        if amount != 0
    ]
    factors.sort(key=lambda factor: abs(factor["contribution"]), reverse=True)

    return {
        "unit": "log_odds",
        "baseline": round(float(classifier.intercept_[0]), 6),
        "factors": factors,
    }
