# Helpline Call Length Prediction (Bhopal)

## Project Details

- Course: SCSE3040 MLOps Mini Project
- Group ID: G007
- Problem ID: MP123
- Faculty: Dr. Amit Soni
- Batch: 3

## Active Contributor

| Name | Enrollment Number |
|---|---|
| Pragya Khokhar | S24CSEU2550 |

## Project Objective

The objective of this project is to predict citizen helpline call duration in minutes using machine learning. Accurate predictions can support staffing decisions, resource allocation and reduction of caller waiting times.

## Machine Learning Task

- Problem Type: Regression
- Target Variable: handle_min
- Evaluation Metric: Mean Absolute Error (MAE)

## Technology Stack

- Python 3.12
- Pandas and NumPy
- Scikit-learn
- Git and GitHub
- DVC
- MLflow
- FastAPI
- Pytest
- Docker
- GitHub Actions
- Kubernetes
- Joblib
- PyYAML

## Dataset Overview

| Dataset | Records |
|---|---:|
| Training dataset | 1000 |
| Later dataset | 300 |
| Holdout dataset | 250 |

## Input Features

- queue_wait_sec
- agent_exp_months
- previous_calls
- issue_count
- hour
- caller_age
- language
- team

## Data Quality Analysis

The training dataset was investigated for data quality issues before model training.

| Data Quality Issue | Finding |
|---|---|
| Data leakage | duration_from_phone_bill |
| Unit inconsistency | Team Alpha queue waiting time |
| Sentinel values | 33 records containing -999 in previous_calls |
| Duplicate rows | None detected |
| Stuck sensor | hour, from April 2 to April 15, 2026 |
| Target typos | None detected |
| Spelling variants | Language values normalized to three categories |

## Data Preprocessing

The preprocessing workflow includes:

- Removal of the leaking feature.
- Correction of inconsistent waiting-time units.
- Replacement of sentinel values with missing values.
- Treatment of stuck sensor readings.
- Normalization of language categories.
- Median imputation for numerical features.
- Most frequent imputation for categorical features.
- One-hot encoding of categorical features.

Scikit-learn pipelines are used to maintain consistent preprocessing during training and inference.

## Model Training and Evaluation

Three regression models were evaluated using Mean Absolute Error.

| Model | Validation MAE |
|---|---:|
| Linear Regression | 0.764344 |
| Gradient Boosting Regressor | 0.897401 |
| Random Forest Regressor | 1.050308 |

Linear Regression was selected as the initial best-performing model because it achieved the lowest validation MAE.

## Experiment Tracking

MLflow is used for experiment tracking and model registration.

- Experiment Name: MP123_Helpline
- Tracking Database: mlflow.db
- Registered Model Name: mp123-model
- Initial Model Version: 1
- Current Champion Version: 2
- Model Alias: champion
- Best Initial Run ID: 9f2f966138804c07a8626bd3f40bc976

Model parameters, evaluation metrics and the training dataset SHA256 hash are recorded in MLflow.

## Data Version Control

DVC is used to track the training and later datasets. Git is used to maintain source code, configuration files, DVC metadata and project documentation.

## Drift Monitoring

Population Stability Index (PSI) is used to measure changes in numerical feature distributions between the training and later datasets.

| Feature | PSI |
|---|---:|
| queue_wait_sec | 0.032362 |
| agent_exp_months | 3.587608 |
| previous_calls | 0.067084 |
| issue_count | 0.005554 |
| hour | 0.067482 |
| caller_age | 0.033348 |

**Most drifted feature:** agent_exp_months

## Group-wise Performance Monitoring

The initial model was evaluated separately for each team using the later dataset.

| Team | MAE |
|---|---:|
| Team Alpha | 1.385549 |
| Team Beta | 1.466147 |
| Team Gamma | 2.602606 |

**Worst-served group:** Team Gamma

## Model Retraining and Promotion

The later dataset was sorted chronologically and divided into retraining and evaluation subsets.

- Original training records: 1000
- Additional retraining records: 210
- Combined retraining records: 1210
- Evaluation records: 90

| Metric | Result |
|---|---:|
| Version 1 MAE | 1.903430 |
| Version 2 MAE | 1.724757 |
| Required improvement | 8% |
| Achieved improvement | 9.39% |

Version 2 exceeded the required improvement threshold and was promoted to champion.

## FastAPI Deployment

The trained model is served using FastAPI.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Application health check |
| POST | /predict | Predict helpline call duration |

Input validation is implemented using Pydantic. Invalid requests return HTTP status code 422.

## Structured Logging

The prediction endpoint generates structured JSON logs containing the prediction event, predicted duration and model name without recording personal caller details.

## Automated Testing

Pytest is used to verify:

- Health endpoint.
- Valid prediction requests.
- Rejection of negative queue waiting time.
- Rejection of agent experience exceeding 100 months.

**Test results: 4 passed.**

## Docker Deployment

The application is containerized using Docker.

- Base Image: python:3.12-slim
- Docker Image: mp123-api:1.0
- Application Port: 8000

The Dockerized application successfully returned HTTP 200 responses for both health and prediction requests.

## Continuous Integration

GitHub Actions is configured to install project dependencies and execute automated tests on repository pushes and pull requests to the main branch.

Workflow location: `.github/workflows/ci.yml`

## Kubernetes Configuration

Kubernetes deployment and service manifests are included.

- Deployment Name: mp123-api
- Service Name: mp123-svc
- Replicas: 4
- Container Port: 8000
- Service Port: 80
- Service Type: ClusterIP
- Readiness Probe: /health
- Liveness Probe: /health

The manifests provide deployment configuration for a Kubernetes environment.

## Holdout Predictions

Final holdout predictions were generated using the champion model.

- Champion Version: 2
- Total Predictions: 250
- Missing Values: 0
- Output File: `predictions/holdout_predictions.csv`

The prediction file contains two columns: record_id and prediction.

## Important Project Files

| File | Purpose |
|---|---|
| README.md | Project documentation |
| requirements.txt | Python dependencies |
| params.yaml | Project configuration |
| src/mp123/ | Machine learning source code |
| app/main.py | FastAPI application |
| tests/test_api.py | Automated API tests |
| models/model.joblib | Deployed champion model |
| models/model_v1.joblib | Initial model |
| models/model_v2.joblib | Retrained model |
| mlflow.db | Experiment tracking database |
| Dockerfile | Container build configuration |
| .dockerignore | Docker build exclusions |
| .github/workflows/ci.yml | Continuous integration |
| k8s/deployment.yaml | Kubernetes deployment |
| k8s/service.yaml | Kubernetes service |
| reports/findings.yaml | Data quality and monitoring findings |
| predictions/holdout_predictions.csv | Final holdout predictions |

## Installation and Execution

### Clone the Repository

`git clone https://github.com/Pragyaa13/G007_MP123_MLOps.git`

`cd G007_MP123_MLOps`

### Create a Virtual Environment

`python -m venv .venv`

### Activate the Virtual Environment on Windows

`.\.venv\Scripts\Activate.ps1`

### Install Dependencies

`pip install -r requirements.txt`

### Run Automated Tests

`python -m pytest -v`

### Start the FastAPI Application

`python -m uvicorn app.main:app --host 0.0.0.0 --port 8000`

API documentation: http://localhost:8000/docs

Health endpoint: http://localhost:8000/health

### Build the Docker Image

`docker build -t mp123-api:1.0 .`

### Run the Docker Container

`docker run --rm -d --name mp123-api -p 8000:8000 mp123-api:1.0`

### Stop the Docker Container

`docker stop mp123-api`

### Launch MLflow UI

`mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000`

MLflow dashboard: http://localhost:5000

## Individual Contribution

The active contributor independently implemented data analysis, data preprocessing, model training, experiment tracking, data version control, API development, automated testing, Docker configuration, continuous integration, Kubernetes configuration, drift monitoring, model retraining and holdout prediction generation.

## Project Status

Implementation completed. Final repository and submission verification pending.

## Conclusion

The project demonstrates an end-to-end MLOps workflow for helpline call duration prediction, covering data quality analysis, model development, experiment tracking, deployment, automated testing, monitoring and model lifecycle management.

The retrained model achieved a 9.39% reduction in MAE on the chronological evaluation subset and was promoted to champion version 2.
