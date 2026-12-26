from pathlib import Path

import pytest

from devopspilot.generate_data import generate_dataset, write_dataset
from devopspilot.pr_score import (
    PR_FEATURE_COLUMNS,
    clip_features_to_model_range,
    count_dependency_edits,
    format_markdown_summary,
    parse_coverage_percent,
    parse_junit_failed_tests,
    parse_numstat,
    score_pr,
    train_pr_scorer,
)
from devopspilot.validate_data import RANGE_RULES


@pytest.fixture(scope="module")
def pr_model_bundle(tmp_path_factory):
    dataset_path = tmp_path_factory.mktemp("pr-score") / "deployments.csv"
    write_dataset(generate_dataset(), dataset_path)
    model, dataset_sha = train_pr_scorer(dataset_path)
    return model, dataset_sha


def test_pr_features_exclude_unobservable_fields() -> None:
    assert len(PR_FEATURE_COLUMNS) == 6
    assert "team_experience_months" not in PR_FEATURE_COLUMNS
    assert "previous_deployment_failures" not in PR_FEATURE_COLUMNS
    assert "deployment_hour" not in PR_FEATURE_COLUMNS
    assert "is_weekend" not in PR_FEATURE_COLUMNS


def test_dependency_edits_counts_version_bump_as_one() -> None:
    base = "Flask==3.0\nnumpy\n# comment\nmatplotlib\n"
    head = "# moved comment\n\nflask == 3.1\nnumpy\nrequests>=2.32\n"
    # flask changed (1), matplotlib removed (1), requests added (1)
    assert count_dependency_edits(base, head) == 3


def test_dependency_edits_ignores_comments_order_and_whitespace() -> None:
    base = "Flask\npandas>=2.0\n"
    head = "pandas >= 2.0  # pin\n\nflask\n"
    assert count_dependency_edits(base, head) == 0


def test_parse_numstat_handles_binary_files() -> None:
    output = "10\t2\tsrc/app.py\n-\t-\tlogo.png\n0\t5\tREADME.md\n"
    files_changed, added, deleted, warnings = parse_numstat(output)
    assert (files_changed, added, deleted) == (3, 10, 7)
    assert len(warnings) == 1
    assert "binary" in warnings[0].lower()


def test_parse_junit_failed_tests(tmp_path: Path) -> None:
    junit = tmp_path / "junit.xml"
    junit.write_text(
        '<testsuites><testsuite failures="2" errors="1" tests="10"/></testsuites>',
        encoding="utf-8",
    )
    assert parse_junit_failed_tests(junit) == 3
    assert parse_junit_failed_tests(tmp_path / "missing.xml") is None


def test_parse_coverage_percent(tmp_path: Path) -> None:
    cov = tmp_path / "coverage.xml"
    cov.write_text('<coverage line-rate="0.8234"></coverage>', encoding="utf-8")
    assert parse_coverage_percent(cov) == 82.34
    assert parse_coverage_percent(tmp_path / "missing.xml") is None

    bad = tmp_path / "bad.xml"
    bad.write_text("<coverage></coverage>", encoding="utf-8")
    assert parse_coverage_percent(bad) is None


def test_clip_features_warns_on_extreme_values() -> None:
    raw = {
        "files_changed": 0,
        "lines_added": 0,
        "lines_deleted": 9000,
        "test_coverage_percent": 12.5,
        "failed_tests": 2,
        "dependency_edits": 1,
    }
    clipped, warnings = clip_features_to_model_range(raw)
    assert clipped["files_changed"] == RANGE_RULES["files_changed"][0]
    assert clipped["lines_added"] == RANGE_RULES["lines_added"][0]
    assert clipped["lines_deleted"] == RANGE_RULES["lines_deleted"][1]
    assert clipped["test_coverage_percent"] == RANGE_RULES["test_coverage_percent"][0]
    assert len(warnings) == 4


def test_score_pr_reports_not_scored_when_coverage_missing(pr_model_bundle) -> None:
    model, dataset_sha = pr_model_bundle
    report = score_pr(
        {
            "files_changed": 3,
            "lines_added": 40,
            "lines_deleted": 10,
            "test_coverage_percent": None,
            "failed_tests": 1,
            "dependency_edits": 0,
        },
        model=model,
        dataset_sha256=dataset_sha,
    )
    assert report["status"] == "not_scored"
    assert report["advice_only"] is True
    assert "0%" in report["reasons"][0]
    assert "not scored" in format_markdown_summary(report)


def test_score_pr_accepts_extreme_values_and_approves_low_risk_devopspilot(
    pr_model_bundle,
) -> None:
    model, dataset_sha = pr_model_bundle
    report = score_pr(
        {
            "files_changed": 1,
            "lines_added": 0,
            "lines_deleted": 15,
            "test_coverage_percent": 95.0,
            "failed_tests": 0,
            "dependency_edits": 0,
        },
        model=model,
        dataset_sha256=dataset_sha,
        service_name="DevOpsPilot",
    )
    assert report["status"] == "scored"
    assert report["advice_only"] is True
    assert report["raw_features"]["lines_added"] == 0
    assert report["model_features"]["lines_added"] == 1
    assert report["risk_level"] == "low"
    assert report["policy"]["action"] == "no extra review flagged"
    assert report["policy"]["service_critical"] is False
    assert any("lines_added=0" in w for w in report["warnings"])
    assert "DevOpsPilot PR Risk Advice" in format_markdown_summary(report)
