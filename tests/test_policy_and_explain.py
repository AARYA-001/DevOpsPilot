import math

import pytest

from devopspilot.explain import explain_prediction
from devopspilot.generate_data import generate_dataset
from devopspilot.policy import decide
from devopspilot.train import build_candidate_models, split_features_target


@pytest.mark.parametrize(
    ("level", "service", "action"),
    [
        ("low", "docs-site", "approve"),
        ("low", "devopspilot", "approve"),
        ("low", "DevOpsPilot", "approve"),
        ("medium", "docs-site", "require_review"),
        ("high", "docs-site", "staged_rollout"),
        ("low", "payment-service", "require_review"),
        ("medium", "payment-service", "staged_rollout"),
        ("high", "payment-service", "staged_rollout"),
        ("low", None, "require_review"),
        ("medium", "made-up", "require_review"),
        ("high", None, "staged_rollout"),
        ("low", " Payment-Service ", "require_review"),
    ],
)
def test_release_rules(level, service, action) -> None:
    assert decide(level, service, failed_tests=0)["action"] == action


def test_explanation_adds_up_to_model_probability() -> None:
    features, target = split_features_target(generate_dataset(n_rows=800))
    model = build_candidate_models()["LogisticRegression"].fit(features, target)

    for index in range(20):
        frame = features.iloc[[index]]
        result = explain_prediction(model, frame)
        log_odds = result["baseline"] + sum(
            factor["contribution"] for factor in result["factors"]
        )

        assert 1 / (1 + math.exp(-log_odds)) == pytest.approx(
            model.predict_proba(frame)[0, 1], abs=1e-5
        )


@pytest.mark.parametrize("level", ["low", "medium", "high"])
@pytest.mark.parametrize("service", ["docs-site", "payment-service", None])
def test_failed_tests_always_block(level, service) -> None:
    assert decide(level, service, failed_tests=1)["action"] == "block"
