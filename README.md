# Courier Delivery Time Prediction

A full-stack web application that estimates courier delivery duration using machine learning. The system supports two separate prediction datasets: real-world Brazilian e-commerce delivery data and a synthetic Indian courier dataset.

**Project scope:** Local development and execution.

## 1. Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React 19, TypeScript, Vite, Tailwind CSS |
| Backend | Python 3.12, FastAPI, Pydantic |
| Database | PostgreSQL 18, SQLAlchemy, Alembic |
| Machine Learning | Scikit-learn, HistGradientBoostingRegressor |
| Model explainability | SHAP, permutation importance |
| Authentication | JWT, Argon2 password hashing |
| Testing | Pytest, HTTPX, pytest-cov |

## 2. Main Features

- Customer registration and login.
- JWT-protected application routes and APIs.
- Courier type selection.
- Delivery-duration prediction.
- Prediction intervals and expected delivery datetime.
- Saved prediction history and detailed prediction view.
- Dashboard analytics and dataset/model summaries.
- Database persistence for users, shipments, predictions, model versions, and prediction logs.
- Separate models for real Olist and synthetic India datasets.

## 3. Project Structure

```text
Courier-Delivery-Time-Prediction/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── database/
│   │   ├── models/
│   │   ├── schemas/
│   │   └── services/
│   ├── tests/
│   ├── .env.example
│   └── alembic.ini
├── frontend/
│   ├── src/
│   ├── public/
│   └── .env.example
├── dataset/
│   ├── raw/
│   └── processed/
├── ml/
│   ├── data/
│   ├── preprocessing/
│   ├── features/
│   ├── training/
│   ├── evaluation/
│   ├── prediction/
│   └── artifacts/
├── database/
│   └── migrations/
├── documentation/
├── requirements.txt
└── README.md
```

## 4. Prerequisites

- Windows 10/11
- Python 3.12
- Node.js and npm
- PostgreSQL 18
- PowerShell

## 5. Local Setup

### 5.1 Python environment

From the project root:

```powershell
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

### 5.2 Backend environment configuration

Copy the example configuration:

```powershell
Copy-Item backend\.env.example backend\.env
```

Edit `backend\.env` locally and configure:

- PostgreSQL username and password.
- Database name and port.
- A unique JWT secret containing at least 32 characters.

Never commit the real `.env` file or share its contents.

### 5.3 Database setup

Create a PostgreSQL database named:

```text
courier_delivery_db
```

Apply database migrations from the backend directory:

```powershell
Set-Location backend
& "..\.venv\Scripts\python.exe" -m alembic upgrade head
Set-Location ..
```

The database migration head verified during project validation is `980c92829f97`.

The model registry must contain the active model-version records and their corresponding local model artifact paths. Verify the registry before using prediction endpoints.

### 5.4 Frontend setup

```powershell
Set-Location frontend
npm install
Set-Location ..
```

The frontend environment template uses:

```text
VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1
```

Copy `frontend\.env.example` to `frontend\.env` if you need to override the default API URL.

## 6. Run the Application

Open two PowerShell terminals.

### Terminal 1 — Backend

```powershell
$Project = "C:\Projects\Courier-Delivery-Time-Prediction"
Set-Location "$Project\backend"

& "$Project\.venv\Scripts\python.exe" -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### Terminal 2 — Frontend

```powershell
$Project = "C:\Projects\Courier-Delivery-Time-Prediction"
Set-Location "$Project\frontend"

npm run dev -- --host 127.0.0.1
```

### Local URLs

| Service | URL |
|---|---|
| Frontend | http://127.0.0.1:5173/ |
| Backend health | http://127.0.0.1:8000/api/v1/health |
| Swagger API documentation | http://127.0.0.1:8000/docs |
| ReDoc | http://127.0.0.1:8000/redoc |
| OpenAPI schema | http://127.0.0.1:8000/openapi.json |

## 7. API Overview

| Method | Endpoint | Access |
|---|---|---|
| GET | `/api/v1/health` | Public |
| POST | `/api/v1/auth/register` | Public |
| POST | `/api/v1/auth/login` | Public |
| GET | `/api/v1/auth/me` | Authenticated |
| GET | `/api/v1/predictions/courier-types` | Public |
| POST | `/api/v1/predictions/estimate` | Authenticated |
| GET | `/api/v1/predictions/history` | Authenticated |
| GET | `/api/v1/predictions/history/{prediction_id}` | Authenticated |
| GET | `/api/v1/analytics/overview` | Authenticated |

For login, the OAuth2 form uses `username` for the user's email address.

## 8. Machine Learning

The project uses two independently trained models.

### Real dataset — Olist

- Brazilian e-commerce delivery records from 2016–2018.
- 96,437 valid delivery-duration records after excluding invalid target durations.
- Predicts carrier-to-customer transit duration.
- Uses a log-transformed target.
- Selected algorithm: HistGradientBoostingRegressor.

### Synthetic dataset — India

- 50,000 generated records.
- 25 simulated Indian cities across 14 states.
- Uses simulated courier delivery assumptions.
- Selected algorithm: HistGradientBoostingRegressor.

### Shared model features

1. `item_count`
2. `package_weight_kg`
3. `package_volume_cm3`
4. `pickup_hour_sin`
5. `pickup_hour_cos`
6. `pickup_day_of_week_sin`
7. `pickup_day_of_week_cos`
8. `is_weekend`
9. `is_cross_state`
10. `purchase_to_carrier_hours`

Target: `actual_delivery_hours`.

### Independent test results

| Dataset | MAE (hours) | RMSE (hours) | R² |
|---|---:|---:|---:|
| Olist | 74.7089 | 105.9296 | 0.04702 |
| Synthetic India | 17.0603 | 24.3863 | 0.48243 |

These results are dataset-specific and should not be interpreted as proof of real-world courier performance in India.

## 9. Prediction Intervals

The application uses split conformal prediction intervals.

| Dataset | Calibration quantile (hours) |
|---|---:|
| Olist | 399.6668 |
| Synthetic India | 38.7378 |

The nominal target coverage is 90%. Actual coverage and interval width can vary across datasets and time periods. Intervals may be wide, particularly for the Olist dataset.

## 10. Testing and Validation

Run the backend test suite from the project root:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q
```

Run the frontend production build:

```powershell
Set-Location frontend
npm run build
Set-Location ..
```

The latest recorded backend test result is 66 passed, with one non-blocking Starlette/HTTPX deprecation warning. The latest frontend production build completed successfully.

## 11. Dataset and Model Limitations

- Olist data represents Brazilian e-commerce deliveries, not Indian courier operations.
- The Olist dataset is licensed under CC BY-NC-SA 4.0. Review its attribution, non-commercial, and share-alike requirements before redistribution or commercial use.
- The synthetic India dataset is simulated. It is not a collection of actual Indian courier company records.
- Olist carrier handover timestamps are used as a proxy for the prediction scenario; they do not represent a complete warehouse pickup-to-delivery process.
- Some geographic distances are approximate straight-line estimates.
- The Olist independent test R² is low, indicating limited explanatory performance and substantial prediction error.
- Long delivery-duration tails and temporal distribution changes affect model reliability.
- Conformal intervals do not guarantee 90% coverage under arbitrary distribution shifts.
- SHAP and feature importance describe model behavior; they do not establish causation.

## 12. Security Notes

- Passwords are stored using Argon2 hashing.
- JWT authentication protects customer-specific endpoints.
- Registration does not permit users to assign themselves an administrator role.
- Configure a strong, unique JWT secret for local use.
- Keep `.env`, database credentials, and private keys out of version control.

## 13. Documentation

See the `documentation/` folder for:

- Software requirements specification.
- System architecture.
- Database design.
- Machine learning design.
- Dataset compatibility and synthetic dataset design.
- Exploratory data analysis reports.
- Feature engineering report.
- Independent test evaluation.
- Prediction confidence and interval report.
- Optimization experiment report.
- Model serialization report.
- Final validation report.

## 14. Project Status

The local application implementation, backend integration, automated tests, and frontend production build have been completed and validated.

This is a local project setup, not a public production deployment. A complete manual browser journey and any real-world operational validation should be performed before claiming production readiness.
