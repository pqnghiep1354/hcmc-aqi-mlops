# HCMC air quality forecasting: an MLOps learning project

A learning project that wires common MLOps tools around one model: an XGBoost regressor that predicts PM2.5 in Ho Chi
Minh City one hour ahead. Airflow retrains it, MLflow tracks and promotes it, FastAPI serves it, and Prometheus and
Grafana watch the API.

This README describes what the code in this repository does. No training results are recorded here.

## What is in the repository

| Part | Files | What it does |
|---|---|---|
| Data pipeline | `dvc.yaml`, `src/pipeline/preprocess.py` | Builds lag and rolling features from `data/raw/hcmc_aqi.csv` into `data/processed/processed_aqi.csv`. |
| Training | `src/pipeline/train.py`, `params.yaml` | Trains an XGBoost regressor (150 trees, depth 8, learning rate 0.05, early stopping) on 10 features to predict next-hour PM2.5. Time-ordered 80/20 split. Logs RMSE, MAE and R² to MLflow. |
| Promotion | `src/pipeline/evaluate.py` | Compares the new run's RMSE with the model in the MLflow `Production` stage and promotes the new one if it is lower. |
| Orchestration | `dags/aqi_retraining_dag.py` | Daily Airflow DAG `hcmc_aqi_retraining_pipeline`: check for new data (simulated, always true), `dvc pull`, train, evaluate and promote the model `hcmc-aqi-predictor`. |
| Serving | `src/api/`, `Dockerfile` | FastAPI app with `GET /health` and `POST /predict`. It loads `models:/hcmc-aqi-predictor/Production` from MLflow at start-up and exposes Prometheus metrics at `/metrics`. |
| Monitoring | `monitoring/` | Prometheus (port 9090) scrapes the API at `host.docker.internal:8000/metrics`; Grafana (port 3000) has a FastAPI dashboard file and an admin/admin login. |
| Airflow stack | `docker-compose.yaml`, `Dockerfile.airflow`, `config/airflow.cfg` | Airflow with the Celery executor, PostgreSQL and Redis; UI on port 8080, Flower on port 5555. |
| Tests | `tests/test_api.py` | 3 API tests with a mocked model: health, a valid prediction, and a 422 on bad input. |
| CI/CD | `.github/workflows/` | On pull requests: Ruff and pytest. On pushes to `main`: build and push the API image to Docker Hub, then deploy it to Google Cloud Run (needs repository secrets). |

The model features are `temperature`, `humidity`, `co_lag_1h`, `no2_lag_1h`, `o3_lag_1h`, `pm25_lag_1h`,
`pm25_rolling_3h_mean`, `hour_of_day`, `day_of_week` and `month_of_year` (`src/api/schemas.py`).

## Run it locally

You need Docker with Compose, about 4 GB of RAM for Docker, and Python 3.11 for the tests.

1. **Data.** The raw data is versioned with DVC on a private Google Drive remote, and no sample data is in the
   repository. To run the pipeline, put your own hourly air-quality file at `data/raw/hcmc_aqi.csv` with the columns
   `src/pipeline/preprocess.py` reads, or point DVC at your own remote.
2. **Settings.** `docker-compose.yaml` reads a `.env` file in the project folder. The file is not in the repository
   (`.gitignore` excludes it). Create it with these variables and change the password:

   ```bash
   AIRFLOW_UID=50000                      # run `id -u` and use your user ID
   AIRFLOW_PROJ_DIR=.
   _AIRFLOW_WWW_USER_USERNAME=airflow
   _AIRFLOW_WWW_USER_PASSWORD=change-me
   _PIP_ADDITIONAL_REQUIREMENTS=
   MLFLOW_TRACKING_URI=http://host.docker.internal:5000
   AIRFLOW__WEBSERVER__SECRET_KEY=        # python -c "import secrets; print(secrets.token_hex(16))"
   ```

   `config/airflow.cfg` holds only a placeholder for the webserver secret key; the variable above overrides it.

3. **MLflow.** No MLflow server is defined in the compose files. Start one on the host, for example
   `mlflow server --host 0.0.0.0 --port 5000`.
4. **Airflow.** `docker compose up -d --build`, then open `http://localhost:8080` and trigger
   `hcmc_aqi_retraining_pipeline`.
5. **API.** `docker build -t hcmc-aqi-api . && docker run -p 8000:80 -e MODULE_NAME=src.api.main -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 hcmc-aqi-api`,
   then open `http://localhost:8000/docs`. `/predict` returns 503 until a model is in the `Production` stage.
6. **Monitoring.** `docker compose -f monitoring/docker-compose.monitoring.yaml up -d`, then open Grafana at
   `http://localhost:3000`.

Tests: `pip install -r requirements.txt && pytest tests/`.

## Known gaps

- `docker-compose.yaml` follows the Airflow 3.1 template, while `Dockerfile.airflow` builds Airflow 2.8.1. Check
  that the two match before you rely on the stack.
- `train.py` calls `mean_squared_error(..., squared=False)`. scikit-learn removed that argument in version 1.6, and
  `requirements.txt` does not pin scikit-learn, so training fails on a fresh install until it uses
  `root_mean_squared_error`.
- The CI lint step runs `ruff check.` (no space), which is not a valid command.
- `Dockerfile` does not set `MODULE_NAME`, and its base image looks for `app/main.py` by default, so the image needs
  `MODULE_NAME=src.api.main` (as in step 5); the Cloud Run deploy does not set it either.
- Grafana loads dashboards from `monitoring/grafana/dashboards/`, which does not exist; the dashboard JSON sits in
  `monitoring/grafana/provisioning/dashboards/`, so Grafana starts without it until the file is moved.
- The data check in the DAG is a placeholder, and drift detection (Evidently) is listed in `requirements.txt` but not
  used yet.
- `notebooks/01_exploratory_data_analysis.ipynb` is empty.
