<div align="center">

# 🛡️ DevOpsPilot

**Predict deployment failure risk before release — with reproducible ML, strict artifact lineage, a hardened Flask/Gunicorn API, and automated CI security gates.**

![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1-000000?style=flat-square&logo=flask&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Hardened%20Non--Root-2496ED?style=flat-square&logo=docker&logoColor=white)
![Security](https://img.shields.io/badge/Security-Hadolint%20%2B%20Trivy-19B5FE?style=flat-square&logo=aquasecurity&logoColor=white)
![Code Style](https://img.shields.io/badge/Code%20Style-Black%20%2B%20Ruff-000000?style=flat-square)

[Quick Start](#-quick-start) • [Architecture](#-architecture--ml-lifecycle) • [Dataset](#-dataset--feature-contract) • [Model & Metrics](#-model-training--evaluation) • [API](#-api-reference) • [Container Security](#-container-hardening--ci) • [Make Targets](#-make-targets)

</div>

---

> [!IMPORTANT]
> **Synthetic Data Notice:** DevOpsPilot currently uses a deterministic synthetic dataset (`5,000` rows, `seed=42`). Evaluation metrics verify that the engineering pipeline works end-to-end and recovers encoded relationships—they must not be interpreted as real-world production accuracy or used as an autonomous release gate.
>
> **Demo only:** nothing is deployed and no real release outcomes are recorded. The pull request risk report is advice from a separate 6-feature model; it does not approve or block anything.

## ✨ Overview

**DevOpsPilot** is an end-to-end MLOps portfolio project that treats a machine learning model as a versioned, verifiable production artifact rather than an isolated notebook experiment. It answers one pre-deployment question:

> *Given signals available **before** a release starts, what is the estimated probability that the deployment will fail?*

Post-deployment outcomes (`rollback_status`, outage duration, incident counts) are intentionally excluded from both training and the API schema to prevent **label leakage**.

<details>
<summary><strong>🔄 How DevOps concepts map to MLOps in DevOpsPilot</strong></summary>

| DevOps Concept | DevOpsPilot MLOps Equivalent |
|---|---|
| Source code | `src/devopspilot/` training, validation, and serving code |
| Build artifact | `artifacts/devopspilot_model.joblib` serialized pipeline |
| Build metadata | `artifacts/metadata.json` with SHA-256 dataset lineage |
| Unit & integration tests | `pytest` suites for data contracts, determinism, and API errors |
| Configuration schema | 10-feature contract (9 required, `dependency_edits` optional) (`RANGE_RULES` & type checks) |
| Container image | Multi-stage, non-root Gunicorn runtime (`devopspilot:1.0.0`) |
| CI quality gates | Format (`black`), lint (`ruff`), coverage, Hadolint, and Trivy |

</details>

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.13+** (tested with `3.13` in CI)
- **GNU Make** and **Docker Engine** (for Linux, macOS, or WSL2 workflows)

### Option 1: Local Development (`venv` + `make`)

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install locked dependencies (or `make install-dev` for unpinned dev tools)
make install

# 3. Run formatting, lint, and test checks
make check

# 4. Generate dataset, validate contract, train model, and verify lineage
make data
make train
make model-check

# 5. Start the local Gunicorn API on 127.0.0.1:8000
make api
```

<details>
<summary><strong>🪟 Windows PowerShell notes</strong></summary>

The `Makefile` targets invoke `.venv/bin/*` and `gunicorn` (Unix/WSL2). On native Windows PowerShell, run the data, training, and test pipeline directly:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.lock.txt
ruff check src tests
pytest
$env:PYTHONPATH = "src"
python -m devopspilot.generate_data
python -m devopspilot.validate_data
python -m devopspilot.train train
python -m devopspilot.train check
```

For container builds (`make docker-build` / `make verify`) or Gunicorn serving (`make api`), run inside **WSL2** or a Linux/macOS shell.

</details>

### Option 2: Hardened Docker Container

```bash
# Generate data, train the artifact, and build the multi-stage image
make data && make train && make docker-build

# Run with read-only rootfs, dropped capabilities, and strict resource limits
docker run \
  --detach \
  --name devopspilot-api \
  --publish 127.0.0.1:8000:8000 \
  --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  --cap-drop ALL \
  --security-opt no-new-privileges=true \
  --memory 512m \
  --cpus 1.0 \
  devopspilot:1.0.0

# Test liveness, readiness, and prediction
curl -sf http://127.0.0.1:8000/health
curl -sf http://127.0.0.1:8000/ready
curl -sf -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"files_changed":32,"lines_added":850,"lines_deleted":180,"test_coverage_percent":71.5,"failed_tests":2,"previous_deployment_failures":1,"deployment_hour":22,"is_weekend":1,"team_experience_months":18}'
```

---

## 🏗️ Architecture & ML Lifecycle

### Serving Architecture

```mermaid
flowchart LR
    A["Developer / CI"] --> B["Pre-Deployment Features (JSON)"]
    B --> C["Strict Schema & Range Validation"]
    C --> D["Flask App Factory"]
    D --> E["Gunicorn (2 Workers)"]
    E --> F["scikit-learn Pipeline"]
    F --> G["Failure Probability"]
    G --> H["Risk Level (low / medium / high)"]
    G --> I["Binary Prediction (0 / 1)"]
    J["metadata.json"] --> D
    K["devopspilot_model.joblib"] --> F
    L["Hardened Container (UID 10001)"] --> E
    M["CI Security Gates (Hadolint + Trivy)"] --> L
```

### Reproducible Training & Lineage

```mermaid
flowchart TD
    A["Synthetic Generator (seed=42, n=5000)"] --> B["data/raw/deployments.csv"]
    B --> C["Schema, Type & Range Validation"]
    C --> D["Compute Dataset SHA-256"]
    D --> E["Stratified Split (80% Train / 20% Held-Out Test)"]
    E --> F["Training Partition (4,000 rows)"]
    E --> G["Held-Out Test Partition (1,000 rows)"]
    F --> H["5-Fold Stratified CV"]
    H --> I["StandardScaler + LogisticRegression"]
    H --> J["RandomForestClassifier"]
    I --> K["Select Winner by Mean CV F1"]
    J --> K
    K --> L["Refit Winning Pipeline on Full Train Split"]
    L --> M["One-Time Held-Out Evaluation"]
    G --> M
    M --> N["artifacts/devopspilot_model.joblib"]
    M --> O["artifacts/metadata.json"]
    M --> P["reports/metrics.json & Figures"]
```

- **Leakage-safe preprocessing:** `StandardScaler` is encapsulated inside the scikit-learn `Pipeline` so scaling parameters are fit independently within each cross-validation fold.
- **Verifiable lineage:** `metadata.json` records the exact `dataset_sha256`, `feature_contract`, `decision_threshold`, `python_version`, `scikit_learn_version`, and CV results. `make model-check` and API startup verify that the persisted model and metadata match the runtime feature contract.

---

## 🧾 Dataset & Feature Contract

The generator (`src/devopspilot/generate_data.py`) produces `5,000` deterministic synthetic deployment records (`seed=42`) with dataset SHA-256:

```text
5bfb2337072739351b309dcd8d08f56f461eaa1fd17ebf3ae1d0e18e54b2cb4b
```

| Feature | Type | Allowed Range | Description |
|---|---|---:|---|
| `files_changed` | `integer` | `1–150` | Number of files modified in the change |
| `lines_added` | `integer` | `1–5000` | Source lines added |
| `lines_deleted` | `integer` | `0–4000` | Source lines deleted |
| `test_coverage_percent` | `float` | `30.0–100.0` | Pre-deployment test coverage percentage |
| `failed_tests` | `integer` | `0–40` | Count of failing pre-deployment tests |
| `previous_deployment_failures` | `integer` | `0–10` | Prior failure count |
| `deployment_hour` | `integer` | `0–23` | Scheduled deployment hour (UTC/local) |
| `is_weekend` | `integer` | `0–1` | Weekend release indicator (`0` or `1`) |
| `team_experience_months` | `integer` | `1–120` | Team tenure in months |
| `dependency_edits` | `integer` | `0–50` | Optional dependency changes (defaults to `0` if omitted) |

- **Identifier (`deployment_id`):** Format `dep-00001`–`dep-05000`; validated for uniqueness and **excluded** from model features.
- **Target (`deployment_failed`):** Binary (`0` = succeeded, `1` = failed), constrained to an overall failure balance between `10%` and `40%`.

---

## 📊 Model Training & Evaluation

Two candidates are compared via 5-fold `StratifiedKFold` on the 80% training partition (`4,000` rows) using **F1** (at `decision_threshold = 0.20`) alongside Brier score and log loss. The unweighted `LogisticRegression` pipeline is evaluated once on the held-out 20% test partition (`1,000` rows) with calibrated thresholds (`decision_threshold = 0.20`, `high_risk_threshold = 0.40`).

**Selected Model:** `LogisticRegression` (v`1.1.0`, unweighted, fixed so predictions can be explained)

| Held-Out Metric | Score | Confusion Matrix Breakdown | Count |
|---|---:|---|---:|
| **Accuracy** | `0.7300` | **True Negative (TN)** | `624` |
| **Precision** | `0.3464` | **False Positive (FP)** | `200` |
| **Recall** | `0.6023` | **False Negative (FN)** | `70` |
| **F1 Score** | `0.4398` | **True Positive (TP)** | `106` |
| **ROC-AUC** | `0.7636` | **False Positive Rate** | `0.2427` |
| **Brier Score** | `0.1213` | **False Negative Rate** | `0.3977` |
| **Log Loss** | `0.3922` | **Mean Predicted Prob.** | `0.1757` (`0.1760` actual) |

> Running `make eda` and `make train` saves distribution charts, a correlation heatmap, confusion matrix, and ROC curve plots into `reports/figures/`.

---

## 🌐 API Reference

Served via the Flask application factory (`devopspilot.app:create_app()`) and Gunicorn.

| Method | Endpoint | Purpose | Success Code |
|---|---|---|---:|
| `GET` | `/` | Service discovery, endpoints, and example payload | `200` |
| `GET` | `/health` | Process liveness probe (stays `200` even if model is unloaded) | `200` |
| `GET` | `/ready` | Model readiness check (`503` if artifacts are missing/invalid) | `200` / `503` |
| `GET` | `/metadata` | Safe public model metadata (omits runtime paths & OS/Python details) | `200` / `503` |
| `POST` | `/predict` | Compute deployment failure probability and risk tier | `200` |

### `POST /predict` Example

**Request (`application/json`):**

```json
{
  "files_changed": 32,
  "lines_added": 850,
  "lines_deleted": 180,
  "test_coverage_percent": 71.5,
  "failed_tests": 2,
  "previous_deployment_failures": 1,
  "deployment_hour": 22,
  "is_weekend": 1,
  "team_experience_months": 18,
  "dependency_edits": 2,
  "service_name": "payment-service"
}
```

**Response (`200 OK`):**

```json
{
  "decision_threshold": 0.2,
  "high_risk_threshold": 0.4,
  "failure_probability": 0.531837,
  "model_version": "1.1.0",
  "prediction": 1,
  "risk_level": "high",
  "explanation": {
    "unit": "log_odds",
    "baseline": -1.784854,
    "factors": [
      {"feature": "is_weekend", "value": 1, "contribution": 0.455931, "effect": "raises_risk"}
    ]
  },
  "policy": {
    "action": "block",
    "service_critical": true,
    "reasons": [
      "Model risk level is high.",
      "2 failed test(s). Fix them before release."
    ]
  },
  "warnings": []
}
```

> **Risk Tiers:** `high` when `probability >= high_risk_threshold` (`0.40`), `medium` when `probability >= decision_threshold` (`0.20`), and `low` otherwise. Note: `prediction = 1` now starts at `0.20` (previously `0.50`). On the held-out test set, normal services see `69.4%` `approve`, `23.0%` `require_review`, and `7.6%` `staged_rollout` (with `39.8%` of failures scoring `low` and auto-approved on normal services); critical services still require human review or staged rollout `100%` of the time (`69.4%` review, `30.6%` staged). These shares are for releases with no failed tests; any failed test returns `block`.

<details>
<summary><strong>🛡️ Input Validation & Error Contract (4xx / 5xx)</strong></summary>

Requests with missing fields, wrong types (including booleans for integer/float fields), `NaN`/`Inf`, out-of-range numbers, or unknown/post-deployment fields such as `rollback_status` are rejected with **`422 Unprocessable Entity`**:

```json
{
  "files_changed": 32,
  "lines_added": 850,
  "lines_deleted": 180,
  "test_coverage_percent": 71.5,
  "failed_tests": 2,
  "previous_deployment_failures": 1,
  "deployment_hour": 22,
  "is_weekend": 1,
  "team_experience_months": 18,
  "rollback_status": 1
}
```

| Status | Error Code | Trigger |
|---:|---|---|
| `400` | `invalid_json` / `invalid_body` | Malformed JSON or non-object JSON payload |
| `404` | `not_found` | Unknown route |
| `405` | `method_not_allowed` | Unsupported HTTP verb for route |
| `415` | `unsupported_media_type` | `Content-Type` is not `application/json` |
| `422` | `missing_fields` / `unexpected_fields` / `validation_error` | Schema, type, or range violation |
| `500` | `inference_error` | Runtime failure during `predict_proba` |
| `503` | `model_unavailable` | Model or metadata missing/invalid on `/metadata` or `/predict` |

</details>

---

### Optional fields, explanations and release rules

- `dependency_edits` (integer, `0–50`) is a model input. If omitted it is assumed `0` and listed in `warnings`.
- `service_name` is used only by the release rules. Edit the service list in `src/devopspilot/policy.py`.
- `explanation` gives log-odds effects compared with the average training record. They are not percentages or causes.
- `policy.action` is advice (`approve`, `require_review`, `staged_rollout`, `block`). The API cannot stop a release.
- `failure_probability` comes from an unweighted, calibrated `LogisticRegression` model on synthetic data (`mean_predicted_probability` matches the ~`17.6%` dataset rate). Do not interpret it as real-world production failure probability.

| Model risk | Normal service | Critical service |
|---|---|---|
| low | approve | require_review |
| medium | require_review | staged_rollout |
| high | staged_rollout | staged_rollout |

A missing or unknown service is never approved automatically.

If `failed_tests` is above `0`, the action is always `block`, whatever the score or service. This is still advice: the API cannot stop a release.

---

## 🔐 Container Hardening & CI

### Runtime Container Controls

| Control | Implementation |
|---|---|
| **Non-root user** | Dedicated `devopspilot` account (`USER 10001:10001`, `/usr/sbin/nologin`) |
| **Minimal runtime** | Multi-stage `python:3.13.15-slim-bookworm` build; `pip`/`setuptools`/`wheel` removed |
| **Strict context** | Allowlist `.dockerignore` copying only `src/devopspilot`, model, and metadata |
| **Immutable rootfs** | `--read-only` root filesystem |
| **Controlled `/tmp`** | `--tmpfs /tmp:rw,noexec,nosuid,size=64m` for Gunicorn worker temp files |
| **Dropped privileges** | `--cap-drop ALL` and `--security-opt no-new-privileges=true` |
| **Resource bounds** | `--memory 512m`, `--cpus 1.0`, bound to `127.0.0.1` |
| **Static & CVE scans** | Hadolint (`Dockerfile`), Trivy secret scan, and Trivy `HIGH,CRITICAL` CVE gate |

> Security hardening reduces blast radius; it does not guarantee an image is completely vulnerability-free.

### GitHub Actions CI Pipeline

Triggered on pushes to `main`, pull requests to `main`, and `workflow_dispatch` with read-only (`contents: read`) repository permissions:

```mermaid
flowchart LR
    A["Python Quality (Black + Ruff)"] --> F["Docker Build"]
    B["Tests & Coverage (pytest-cov)"] --> F
    C["Generate & Validate Data"] --> D["Train & Check Model"]
    D --> F
    E["Hadolint (Dockerfile)"] --> F
    F --> G["Hardened Container Smoke Test"]
    F --> H["Trivy Vulnerability Gate"]
```

Generated datasets, model artifacts, coverage XML, and exported container tarballs pass between isolated jobs via GitHub Actions artifacts.

---

## 📂 Repository Structure

```text
DevOpsPilot/
├── .github/workflows/
│   └── ci.yml                       # Multi-job CI & security pipeline
├── artifacts/                       # Generated model & metadata (git-ignored)
├── data/
│   ├── raw/                         # Generated deployments.csv (git-ignored)
│   └── processed/
├── reports/
│   └── figures/                     # EDA, confusion matrix & ROC plots (git-ignored)
├── src/devopspilot/
│   ├── __init__.py
│   ├── app.py                       # Flask application factory & validation
│   ├── eda.py                       # Exploratory analysis & plot generation
│   ├── generate_data.py             # Deterministic synthetic data generator
│   ├── smoke.py                     # Smoke healthcheck helper
│   ├── train.py                     # CV selection, training, evaluation & check
│   └── validate_data.py             # Dataset schema, range & SHA-256 checks
├── tests/
│   ├── test_api.py                  # Flask endpoints & error contract tests
│   ├── test_data_pipeline.py        # Data determinism & validation tests
│   ├── test_model_training.py       # Training, persistence & metadata tests
│   └── test_smoke.py                # Smoke check test
├── .dockerignore
├── .gitignore
├── Dockerfile
├── Makefile
├── pyproject.toml                   # Black, Ruff & Pytest configuration
├── requirements.in                  # Direct runtime dependencies
├── requirements-dev.in              # Direct development dependencies
├── requirements.lock.txt            # Locked dev + runtime dependencies
└── requirements-runtime.lock.txt    # Locked runtime-only dependencies
```

---

## 🧰 Make Targets

| Target | Purpose |
|---|---|
| `make venv` | Create `.venv` virtual environment if missing |
| `make install` | Install exact locked dependencies from `requirements.lock.txt` |
| `make install-dev` | Install unpinned dependencies from `requirements-dev.in` |
| `make format` / `make format-check` | Run or verify `black` formatting across `src` and `tests` |
| `make lint` | Run `ruff check src tests` |
| `make test` | Run `pytest` |
| `make check` | Run `format-check`, `lint`, and `test` |
| `make coverage` | Run tests with line coverage and write `coverage.xml` |
| `make data` / `make validate-data` | Generate `data/raw/deployments.csv` and validate its contract |
| `make eda` / `make data-pipeline` | Generate EDA plots or run `data` + `validate-data` + `eda` |
| `make train` / `make evaluate` | Train & select model, or print saved `reports/metrics.json` |
| `make model-check` | Verify model artifacts, feature contract, and dataset SHA-256 lineage |
| `make api` | Verify model contract and launch Gunicorn locally on `127.0.0.1:8000` |
| `make docker-build` / `make docker-run` | Build `devopspilot:1.0.0` and start hardened `devopspilot-api` |
| `make docker-smoke` / `make docker-inspect` | Probe running container endpoints and verify runtime security flags |
| `make security` | Run Hadolint, Trivy secret scan, and Trivy vulnerability scan |
| `make verify` | Run full end-to-end check: quality, coverage, training, security, and smoke test |

---

## 🩺 Troubleshooting & Limitations

<details>
<summary><strong>🛠️ Common troubleshooting steps</strong></summary>

- **`ModuleNotFoundError`:** Ensure `.venv` is activated (`source .venv/bin/activate`) and dependencies are installed (`make install`), or run commands with `PYTHONPATH=src`.
- **`503 model_unavailable` / `/ready` returns `not_ready`:** Run `make data && make train && make model-check` so `artifacts/devopspilot_model.joblib` and `artifacts/metadata.json` exist and match the current dataset SHA-256.
- **Container name conflict (`devopspilot-api`):** Inspect with `docker ps -a --filter name='^/devopspilot-api$'` and remove if appropriate via `docker rm -f devopspilot-api`.
- **Port `8000` occupied:** Check the listener using port `8000` before overriding `make docker-run PORT=8001`.
- **Trivy vulnerability gate fails:** Inspect the full report in `reports/ci/trivy-full.txt` (`package`, `installed version`, `fixed version`, `severity`, `CVE ID`) and update the base image or locked dependency rather than suppressing findings blindly.

</details>

### Current Limitations

- **Synthetic signals:** Relationships are encoded by the generator; metrics reflect synthetic pattern recovery rather than production outcomes.
- **No live telemetry or registries:** No real CI/CD telemetry hooks, drift monitoring, schema registry, or online model registry are connected.
- **Boundary security:** The API container does not implement authentication, authorization, TLS termination, or distributed tracing—deploy behind an authenticated TLS gateway if exposed beyond localhost.

### Status

**Current milestone:** `v1.0.0` candidate — release-ready once local verification (`make verify`), pull request checks, GitHub Actions CI, and Trivy vulnerability scans pass cleanly.
