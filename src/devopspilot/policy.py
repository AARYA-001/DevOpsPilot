"""Release rules: model risk (chance) combined with service criticality (damage)."""

from typing import Any

# Server-side list, so a caller cannot declare its own service non-critical.
# Replace these example names with real ones. True means critical.
SERVICES = {
    "devopspilot": False,
    "payment-service": True,
    "auth-service": True,
    "docs-site": False,
    "notification-service": False,
}

DECISIONS = {
    # risk level: (normal service, critical service)
    "low": ("approve", "require_review"),
    "medium": ("require_review", "staged_rollout"),
    "high": ("staged_rollout", "staged_rollout"),
}


def decide(
    risk_level: str,
    service_name: str | None,
    failed_tests: int,
) -> dict[str, Any]:
    """Return the release action and the reasons for it."""
    name = service_name.strip().lower() if service_name else None
    critical = SERVICES.get(name)  # None means unknown.
    action = DECISIONS[risk_level][1 if critical else 0]
    reasons = [f"Model risk level is {risk_level}."]

    if critical is None:
        reasons.append("Service is missing or unknown, so approval is not automatic.")

        if action == "approve":
            action = "require_review"
    elif critical:
        reasons.append(f"{name} is a critical service.")

    if action == "staged_rollout":
        reasons.append("Get a human review, then release gradually.")

    # A hard rule: failed tests override the model score and service type.
    if failed_tests > 0:
        action = "block"
        reasons = [
            f"Model risk level is {risk_level}.",
            f"{failed_tests} failed test(s). Fix them before release.",
        ]

    return {"action": action, "service_critical": critical, "reasons": reasons}
