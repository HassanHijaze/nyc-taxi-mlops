# NYC Taxi Trip Duration: End-to-End MLOps Pipeline

[![Train taxi model](https://github.com/HassanHijaze/nyc-taxi-mlops/actions/workflows/train.yaml/badge.svg?event=pull_request)](https://github.com/HassanHijaze/nyc-taxi-mlops/actions/workflows/train.yaml)

A linear regression model that predicts NYC green taxi trip duration, turned from a notebook into an MLOps workflow: versioned data, tracked and registered models, CI training, a prediction API, and drift monitoring.

> **Note:** `trip_distance` is the taximeter distance measured during the trip. The model therefore replays historical trips; it does not predict duration at pickup time.

## Before and after retraining

Drift with the January model:

![Grafana dashboard before retraining](assets/grafana-before.png)

After retraining on August:

![Grafana dashboard after retraining](assets/grafana-after.png)

## Architecture

```mermaid
flowchart LR
    subgraph Data
        DVC["DVC"] --> DagsHub["DagsHub remote"]
    end

    subgraph CI["GitHub Actions (PR to main)"]
        Lint["Lint"] --> Tests["Tests"] --> TrainCI["Train"] --> Comment["RMSE comment on PR"]
    end

    Train["train.py"] --> MLflow["MLflow<br/>tracking + registry"]
    MLflow -- "model @production" --> API["FastAPI<br/>/predict"]
    API -- "features + prediction" --> Evidently["Evidently<br/>drift service"]
    Prometheus["Prometheus"] -- scrapes --> API
    Prometheus -- scrapes --> Evidently
    Grafana["Grafana"] -- reads --> Prometheus
    Prometheus -- alerts --> Alertmanager["Alertmanager"]
    Alertmanager -- notifies --> Slack["Slack<br/>#mlops-alerts"]
```

## Tech stack

| Area | Tools |
|---|---|
| Environment | uv |
| Data versioning | DVC + DagsHub |
| Experiment tracking and registry | MLflow |
| CI | GitHub Actions + CML |
| Serving | FastAPI |
| Monitoring | Evidently, Prometheus, Grafana |
| Containers | Docker Compose |
| Quality | pytest, Ruff + pre-commit |

## Prerequisites

- Docker Desktop, installed and running
- uv 0.13.5 or newer
- Python 3.13

## How to run

Run the steps in this order. The API loads the registered model from MLflow at startup, and the Evidently service needs `data/reference.parquet`, which `train.py` writes.

```bash
uv sync
cp .env.example .env
uv run dvc pull
docker compose up -d mlflow
MLFLOW_TRACKING_URI=http://localhost:5000 uv run python src/train.py
docker compose up --build -d
uv run python -m src.send_data --month 1 --n 500 --random --sleep 0.2
uv run python -m src.send_data --month 8 --n 500 --random --sleep 0.1
```

Setting `MLFLOW_TRACKING_URI` on the training command sends the run to the MLflow container.

`train.py` registers every run as a new model version but moves the `production` alias (and rewrites `data/reference.parquet`) only if its RMSE is less than or equal to the current production model's on the same test data.

To retrain on another month of 2024 data:

```bash
MLFLOW_TRACKING_URI=http://localhost:5000 uv run python src/train.py --month 8
```

After a promotion, run `docker compose up -d --force-recreate api evidently` so the services load the new model and reference data. A plain `restart` is not enough, because the reference file is mounted when the container is created.

To push new data, add your DagsHub credentials:

```bash
uv run dvc remote modify origin --local auth basic
uv run dvc remote modify origin --local user <dagshub-user>
uv run dvc remote modify origin --local password <dagshub-token>
```

The two `send_data` runs replay January trips (same month as the training data) and then August trips, so you can compare the dashboard before and after. `--random` sends a random sample of the month; sending only the first trips would compare a single day with the whole month. To test the alerts, add `--shift 1.5`, which multiplies `trip_distance` to simulate drift on purpose:

```bash
uv run python -m src.send_data --month 1 --n 500 --sleep 0.2 --shift 1.5
```

### Services

| Service | URL |
|---|---|
| MLflow | <http://localhost:5000> |
| API docs | <http://localhost:8000/docs> |
| Evidently metrics | <http://localhost:8001/metrics> |
| Prometheus | <http://localhost:9090> |
| Grafana | <http://localhost:3000> (login `admin` / `admin`, local only) |

### Example request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"PULocationID": 74, "DOLocationID": 75, "trip_distance": 2.5}'
```

Response (predicted duration in minutes, with the January model):

```json
{"duration": 12.286250807406354}
```

## Model registry

Every training run is logged in MLflow and registered as a new version. The `production` alias moves only when the new model's RMSE is less than or equal to the current one's on the same test data.

```mermaid
flowchart TD
    A["Train candidate"] --> B["Register new version"]
    B --> C["Evaluate candidate and current production<br/>on the same test data"]
    C --> D{"Candidate RMSE <=<br/>production RMSE?"}
    D -- yes --> E["Move production alias<br/>+ write data/reference.parquet"]
    E --> F["docker compose up -d --force-recreate api evidently"]
    D -- no --> G["Keep current production model<br/>(candidate stays registered)"]
```

In CI, a pull request fails if the candidate's RMSE is above 5.5.

**Rollback:** `MLFLOW_TRACKING_URI=http://localhost:5000 uv run python -m src.rollback --version <N>` moves the `production` alias back to version N and rebuilds the reference data for it.

![MLflow model registry](assets/mlflow.png)

## Monitoring

**API metrics** (`localhost:8000/metrics`):

- `api_prediction_requests_total`: number of predictions
- `api_prediction_latency_seconds`: prediction latency
- `api_predicted_duration_minutes`: distribution of predicted durations

**Drift metrics** (`localhost:8001/metrics`): the API sends each request's features and prediction to the Evidently service, which keeps the latest 500 events and compares them with `data/reference.parquet` (a sample of the training test set with its predictions). Drift is recomputed every 50 events.

- `evidently_drift_share`: share of drifted columns
- `evidently_prediction_drift_score`: drift score of the predictions
- `evidently_column_drift_score`: drift score per column
- `evidently_column_drifted`: 1 if the column drifted, else 0
- `evidently_duration_share`: share of predictions per duration bucket, training vs. current
- `evidently_window_rows`: rows in the current window

Drift uses Wasserstein distance for numeric columns (`trip_distance`, `prediction`) and Jensen–Shannon distance for the location IDs. Each column has its own threshold:

| Column | Threshold |
|---|---|
| `trip_distance` | 0.1 |
| `prediction` | 0.1 |
| `PULocationID` | 0.22 |
| `DOLocationID` | 0.30 |

The location thresholds were calibrated on 30 random 500-trip January windows with no real drift, where the noise reached at most 0.188 (`PULocationID`) and 0.264 (`DOLocationID`).

**Alert:** `PredictionDrift` fires in Prometheus when `evidently_prediction_drift_score` stays above 0.1 for 1 minute.

**Report:** each drift run also saves an HTML report to `reports/drift_report.html`.

## Drift alerts (Slack)

The `PredictionDrift` alert flows from Prometheus to Alertmanager, which posts it to the Slack channel `#mlops-alerts`.

Setup: create a Slack incoming webhook and save its URL in `monitoring/slack_webhook_url`. The file is git-ignored; never commit it. The `alertmanager` service cannot start without this file.

```bash
echo "https://hooks.slack.com/services/XXX/YYY/ZZZ" > monitoring/slack_webhook_url
```

![Slack drift alert](assets/slack-alert.png)

## Runbook: when the drift alert fires

1. Open `reports/drift_report.html` and check which columns drifted.
2. Decide whether the drift is real (a new data pattern) or noise.
3. If it is real, retrain on the recent month:

   ```bash
   MLFLOW_TRACKING_URI=http://localhost:5000 uv run python src/train.py --month <month>
   ```

   The candidate is promoted only if it beats production on the same test data.
4. If it was promoted, reload the services:

   ```bash
   docker compose up -d --force-recreate api evidently
   ```

5. Otherwise, no action is needed; the alert resolves when drift drops.
6. If the new model behaves badly in production, roll back to an earlier version:

   ```bash
   MLFLOW_TRACKING_URI=http://localhost:5000 uv run python -m src.rollback --version <N>
   docker compose up -d --force-recreate api evidently
   ```

Retraining is a human decision on purpose: drift does not always mean worse predictions.

## Testing

```bash
uv run pytest                  # unit tests
uv run pytest -m integration   # integration tests, needs the stack running
```

Pre-commit runs `ruff check --fix` and `ruff format` on `src/` and `tests/`:

```bash
uv run pre-commit install
```

## CI

`.github/workflows/train.yaml` runs on every pull request to `main`: lint, unit tests, then it pulls the data with DVC, trains the model, and posts the RMSE as a PR comment with CML. It needs the `DAGSHUB_USER` and `DAGSHUB_TOKEN` repository secrets. The job fails if the RMSE is above 5.5; the gate runs after the PR comment, so the RMSE is still posted.

## Known limits

- Grafana uses the default `admin` / `admin` login, which is fine only for local use.
- Drift scores for `PULocationID` and `DOLocationID` are noisy even with 500 events, so their thresholds are set just above the observed noise.

The starter notebook comes from [mle-monitoring-in-ml](https://github.com/neuefische/mle-monitoring-in-ml/blob/2a805a98f7d6cf2266b291c0984c98f93bc6d9d3/01-train-ml-model.ipynb).
