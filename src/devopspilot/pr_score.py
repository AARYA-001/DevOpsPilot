"""Advice-only 6-feature pull request risk scorer (no deployment tracking)."""

import argparse
import json
import math
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from devopspilot.app import risk_level
from devopspilot.explain import explain_prediction
from devopspilot.policy import decide
from devopspilot.train import (
    DATA_PATH,
    DECISION_THRESHOLD,
    HIGH_RISK_THRESHOLD,
    RANDOM_SEED,
    TARGET_COLUMN,
    split_train_test,
)
from devopspilot.validate_data import RANGE_RULES, sha256_file, validate_dataframe

# Reliable PR-time features only. Excluded intentionally:
# - team_experience_months (not reliably observable from GitHub)
# - previous_deployment_failures (no real deployment history yet)
# - deployment_hour / is_weekend (PR open time != release time)
PR_FEATURE_COLUMNS = [
    "files_changed",
    "lines_added",
    "lines_deleted",
    "test_coverage_percent",
    "failed_tests",
    "dependency_edits",
]

INTEGER_PR_FEATURES = set(PR_FEATURE_COLUMNS) - {"test_coverage_percent"}
PR_SCORER_SCOPE = "pr_6_feature_synthetic_baseline"
ADVICE_NOTICE = (
    "Advice only: 6-feature baseline trained on synthetic data. "
    "Do not use to approve or block real releases."
)

_PACKAGE_NAME_RE = re.compile(r"^([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)")
_NORMALIZE_NAME_RE = re.compile(r"[-_.]+")
_WHITESPACE_RE = re.compile(r"\s+")


def _normalize_package_name(raw_name: str) -> str:
    return _NORMALIZE_NAME_RE.sub("-", raw_name).lower()


def parse_requirements_file(text: str) -> dict[str, tuple[str, ...]]:
    """Map normalized package names to sorted canonical requirement specs."""
    packages: dict[str, list[str]] = {}

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()

        if not line or line.startswith("-"):
            continue

        match = _PACKAGE_NAME_RE.match(line)

        if not match:
            continue

        package_name = _normalize_package_name(match.group(1))
        canonical_spec = _WHITESPACE_RE.sub("", line).lower()
        packages.setdefault(package_name, []).append(canonical_spec)

    return {name: tuple(sorted(specs)) for name, specs in packages.items()}


def count_dependency_edits(base_text: str, head_text: str) -> int:
    """Count unique packages added, removed, or changed in requirements.in.

    A version bump (e.g. ``Flask==3.0`` -> ``Flask==3.1``) counts as 1 edit,
    not 2. Comments, blank lines, whitespace, and line reordering count as 0.
    """
    base_packages = parse_requirements_file(base_text)
    head_packages = parse_requirements_file(head_text)
    all_names = set(base_packages) | set(head_packages)

    return sum(
        1 for name in all_names if base_packages.get(name) != head_packages.get(name)
    )


def parse_numstat(output: str) -> tuple[int, int, int, list[str]]:
    """Parse ``git diff --numstat`` into file count, added/deleted lines, warnings."""
    files_changed = 0
    lines_added = 0
    lines_deleted = 0
    binary_files = 0

    for line in output.splitlines():
        if not line.strip():
            continue

        parts = line.split("\t", 2)

        if len(parts) != 3:
            continue

        added_str, deleted_str, _path = parts
        files_changed += 1

        if added_str == "-" or deleted_str == "-":
            binary_files += 1
            continue

        lines_added += int(added_str)
        lines_deleted += int(deleted_str)

    warnings: list[str] = []

    if binary_files:
        warnings.append(f"Skipped line counts for {binary_files} binary file(s).")

    return files_changed, lines_added, lines_deleted, warnings


def parse_junit_failed_tests(junit_path: Path) -> int | None:
    """Return failures + errors from a pytest JUnit XML file, or None if missing."""
    if not junit_path.is_file():
        return None

    try:
        root = ET.parse(junit_path).getroot()
    except (ET.ParseError, OSError):
        return None

    if root.tag == "testsuite":
        suites = [root]
    elif root.tag == "testsuites":
        suites = root.findall("testsuite")
    else:
        return None

    if not suites:
        return None

    total_failed = 0

    for suite in suites:
        failures_raw = suite.attrib.get("failures")
        errors_raw = suite.attrib.get("errors")

        if failures_raw is None or errors_raw is None:
            return None

        try:
            failures = int(failures_raw)
            errors = int(errors_raw)
        except ValueError:
            return None

        if failures < 0 or errors < 0:
            return None

        total_failed += failures + errors

    return total_failed


def parse_coverage_percent(coverage_path: Path) -> float | None:
    """Return overall line coverage percent from Cobertura XML, or None if absent."""
    if not coverage_path.is_file():
        return None

    try:
        root = ET.parse(coverage_path).getroot()
    except (ET.ParseError, OSError):
        return None

    raw_rate = root.attrib.get("line-rate")

    if raw_rate is None:
        return None

    try:
        rate = float(raw_rate)
    except ValueError:
        return None

    if not math.isfinite(rate) or not 0.0 <= rate <= 1.0:
        return None

    return round(rate * 100.0, 2)


def clip_features_to_model_range(
    raw_features: dict[str, int | float],
) -> tuple[dict[str, int | float], list[str]]:
    """Clamp extreme or boundary PR metrics into the model's valid range."""
    clipped: dict[str, int | float] = {}
    warnings: list[str] = []

    for name in PR_FEATURE_COLUMNS:
        value = raw_features[name]
        minimum, maximum = RANGE_RULES[name]

        if name in INTEGER_PR_FEATURES:
            clamped: int | float = int(min(max(int(value), minimum), maximum))
        else:
            clamped = round(float(min(max(float(value), minimum), maximum)), 2)

        if clamped != value:
            warnings.append(
                f"{name}={value} is outside model range [{minimum}, {maximum}]; "
                f"clipped to {clamped}."
            )

        clipped[name] = clamped

    return clipped, warnings


def _run_git(args: list[str], repo_root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )


def _git_show_optional(ref: str, relative_path: str, repo_root: Path) -> str:
    result = _run_git(["show", f"{ref}:{relative_path}"], repo_root)

    if result.returncode != 0:
        return ""

    return result.stdout


def collect_git_inputs(
    base_sha: str,
    head_sha: str,
    repo_root: Path = Path("."),
) -> tuple[int, int, int, int, list[str]]:
    """Collect diff stats and requirements.in package edits between two commits."""
    merge_base_proc = _run_git(["merge-base", base_sha, head_sha], repo_root)

    if merge_base_proc.returncode != 0:
        raise RuntimeError(
            f"Could not determine merge base for {base_sha} and {head_sha}: "
            f"{merge_base_proc.stderr.strip()}"
        )

    merge_base = merge_base_proc.stdout.strip()
    diff_proc = _run_git(["diff", "--numstat", merge_base, head_sha], repo_root)

    if diff_proc.returncode != 0:
        raise RuntimeError(f"git diff failed: {diff_proc.stderr.strip()}")

    files_changed, lines_added, lines_deleted, warnings = parse_numstat(
        diff_proc.stdout
    )
    base_req = _git_show_optional(merge_base, "requirements.in", repo_root)
    head_req = _git_show_optional(head_sha, "requirements.in", repo_root)
    dependency_edits = count_dependency_edits(base_req, head_req)

    return files_changed, lines_added, lines_deleted, dependency_edits, warnings


def train_pr_scorer(dataset_path: Path = DATA_PATH) -> tuple[Pipeline, str]:
    """Train the unweighted 6-feature LogisticRegression baseline for PR advice."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset does not exist: {dataset_path}")

    dataframe = pd.read_csv(dataset_path)
    validate_dataframe(dataframe)
    dataset_sha256 = sha256_file(dataset_path)

    features = dataframe[PR_FEATURE_COLUMNS].copy()
    target = dataframe[TARGET_COLUMN].copy()
    train_features, _test_features, train_target, _test_target = split_train_test(
        features,
        target,
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2_000,
                    random_state=RANDOM_SEED,
                    solver="lbfgs",
                ),
            ),
        ]
    )
    pipeline.fit(train_features, train_target)

    return pipeline, dataset_sha256


def score_pr(
    raw_features: dict[str, int | float | None],
    *,
    model: Pipeline,
    dataset_sha256: str,
    service_name: str = "devopspilot",
    extra_warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Return an advice-only PR risk report, or ``not_scored`` if inputs are missing."""
    warnings = list(extra_warnings or [])
    missing_reasons: list[str] = []

    if raw_features.get("test_coverage_percent") is None:
        missing_reasons.append(
            "Missing test coverage report; not scored "
            "(coverage is never assumed to be 0%)."
        )

    if raw_features.get("failed_tests") is None:
        missing_reasons.append(
            "Missing or unreadable pytest JUnit XML report; not scored."
        )

    if missing_reasons:
        return {
            "status": "not_scored",
            "advice_only": True,
            "model_scope": PR_SCORER_SCOPE,
            "data_notice": ADVICE_NOTICE,
            "dataset_sha256": dataset_sha256,
            "raw_features": raw_features,
            "reasons": missing_reasons,
            "warnings": warnings,
        }

    typed_raw: dict[str, int | float] = {}

    for name in PR_FEATURE_COLUMNS:
        value = raw_features[name]
        assert value is not None
        typed_raw[name] = value

    model_features, clip_warnings = clip_features_to_model_range(typed_raw)
    warnings.extend(clip_warnings)

    input_frame = pd.DataFrame([model_features], columns=PR_FEATURE_COLUMNS)
    probability = float(model.predict_proba(input_frame)[0, 1])
    level = risk_level(probability, DECISION_THRESHOLD, HIGH_RISK_THRESHOLD)
    prediction = int(probability >= DECISION_THRESHOLD)
    explanation = explain_prediction(model, input_frame)
    policy = decide(level, service_name, typed_raw["failed_tests"])

    # A demo score must not read as permission to release.
    if policy["action"] == "approve":
        policy = policy | {"action": "no extra review flagged"}

    return {
        "status": "scored",
        "advice_only": True,
        "model_scope": PR_SCORER_SCOPE,
        "data_notice": ADVICE_NOTICE,
        "dataset_sha256": dataset_sha256,
        "raw_features": typed_raw,
        "model_features": model_features,
        "failure_probability": round(probability, 6),
        "prediction": prediction,
        "decision_threshold": DECISION_THRESHOLD,
        "high_risk_threshold": HIGH_RISK_THRESHOLD,
        "risk_level": level,
        "explanation": explanation,
        "policy": policy,
        "warnings": warnings,
    }


def format_markdown_summary(report: dict[str, Any]) -> str:
    """Render a concise Markdown summary for GitHub Actions step summaries."""
    lines = [
        "## DevOpsPilot PR Risk Advice",
        "",
        f"> **{report['data_notice']}**",
        "",
    ]

    if report["status"] != "scored":
        lines.append("**Status:** `not scored`")
        lines.append("")

        for reason in report["reasons"]:
            lines.append(f"- {reason}")
    else:
        policy = report["policy"]
        lines.extend(
            [
                "| Field | Value |",
                "|---|---|",
                f"| Failure probability (synthetic) "
                f"| `{report['failure_probability']:.4f}` |",
                f"| Risk level | `{report['risk_level']}` |",
                f"| Suggested action (advice only) | `{policy['action']}` |",
                f"| Thresholds (medium / high) "
                f"| `{report['decision_threshold']}` "
                f"/ `{report['high_risk_threshold']}` |",
                "",
                "### Top Log-Odds Factors",
                "",
                "| Feature | Model value | Contribution | Effect |",
                "|---|---:|---:|---|",
            ]
        )

        for factor in report["explanation"]["factors"]:
            lines.append(
                f"| `{factor['feature']}` | `{factor['value']}` | "
                f"`{factor['contribution']:+.6f}` | `{factor['effect']}` |"
            )

        lines.extend(["", "### Measured vs. Scored Inputs", ""])
        lines.append("| Feature | Measured | Scored by model |")
        lines.append("|---|---:|---:|")

        for name in PR_FEATURE_COLUMNS:
            lines.append(
                f"| `{name}` | `{report['raw_features'][name]}` | "
                f"`{report['model_features'][name]}` |"
            )

        if policy["reasons"]:
            lines.extend(["", "### Policy Reasons", ""])

            for reason in policy["reasons"]:
                lines.append(f"- {reason}")

    if report["warnings"]:
        lines.extend(["", "### Warnings", ""])

        for warning in report["warnings"]:
            lines.append(f"- {warning}")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score a pull request using the advice-only 6-feature baseline."
    )
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--junit-xml", type=Path, required=True)
    parser.add_argument("--coverage-xml", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=DATA_PATH)
    parser.add_argument("--service-name", default="devopspilot")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--summary-file", type=Path, default=None)
    args = parser.parse_args()

    files_changed, lines_added, lines_deleted, dependency_edits, git_warnings = (
        collect_git_inputs(args.base_sha, args.head_sha)
    )
    failed_tests = parse_junit_failed_tests(args.junit_xml)
    coverage_percent = parse_coverage_percent(args.coverage_xml)

    model, dataset_sha256 = train_pr_scorer(args.dataset)
    report = score_pr(
        {
            "files_changed": files_changed,
            "lines_added": lines_added,
            "lines_deleted": lines_deleted,
            "test_coverage_percent": coverage_percent,
            "failed_tests": failed_tests,
            "dependency_edits": dependency_edits,
        },
        model=model,
        dataset_sha256=dataset_sha256,
        service_name=args.service_name,
        extra_warnings=git_warnings,
    )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    markdown = format_markdown_summary(report)

    if args.summary_file is not None:
        args.summary_file.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_file.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(markdown)

    print(markdown)


if __name__ == "__main__":
    main()
