# COURIER DELIVERY TIME PREDICTION
# SYSTEM ARCHITECTURE DOCUMENT

Document Version: 1.0
Project Phase: Phase 1 - Planning and Requirement Analysis
Application: Web Application
Deployment: Local Computer

---

# 1. ARCHITECTURE OVERVIEW

The Courier Delivery Time Prediction application follows
a layered architecture.

The system consists of:

1. Frontend presentation layer.
2. Backend API layer.
3. Machine learning layer.
4. Database layer.
5. Data preparation and model training pipeline.

The frontend communicates with the backend through REST APIs.
The backend manages authentication, validation, business logic,
database operations and machine learning predictions.

The backend loads the trained machine learning model and
uses it to estimate courier delivery duration.

PostgreSQL stores users, shipments, predictions, delivery
history and model version information.

---

# 2. HIGH-LEVEL SYSTEM ARCHITECTURE

```text
+--------------------------------------+
|          CUSTOMER / ADMIN            |
+-------------------+------------------+
                    |
                    v
+--------------------------------------+
|          FRONTEND APPLICATION        |
|                                      |
| React + TypeScript                   |
| Tailwind CSS                         |
| Recharts                             |
|                                      |
| Customer Portal                      |
| Admin Dashboard                      |
+-------------------+------------------+
                    |
              REST API / HTTP
                    |
                    v
+--------------------------------------+
|            BACKEND API               |
|                                      |
| FastAPI                              |
| Pydantic                             |
| SQLAlchemy                           |
|                                      |
| Authentication                       |
| Authorization                        |
| Shipment Management                  |
| Prediction Management                |
| Analytics                            |
+----------+---------------------------+
           |
           +-------------------+
           |                   |
           v                   v
+----------------------+  +----------------------+
| MACHINE LEARNING     |  | POSTGRESQL DATABASE  |
|                      |  |                      |
| Preprocessing        |  | Users                |
| Feature Engineering  |  | Courier Types        |
| Trained Model        |  | Shipments            |
| Prediction          |  | Predictions          |
| Prediction Interval  |  | Delivery History     |
| Model Version        |  | Model Versions       |
+----------------------+  +----------------------+

           ^
           |
+------------------------------+
| OFFLINE ML DEVELOPMENT       |
|                              |
| Dataset Preparation          |
| EDA                          |
| Model Training               |
| Model Evaluation             |
| Model Comparison             |
| Model Serialization          |
+------------------------------+
# 3. FRONTEND ARCHITECTURE

Technology:
- React
- TypeScript
- Tailwind CSS
- Recharts

The frontend provides the user interface.

## 3.1 Customer Interface

Responsibilities:

- Customer registration.
- Customer login.
- Shipment creation.
- Pickup location entry.
- Destination entry.
- Courier type selection.
- Pickup date and time selection.
- Prediction result display.
- Expected delivery date display.
- Prediction interval display.
- Shipment history.
- Shipment details.
- Customer profile.

## 3.2 Administrator Interface

Responsibilities:

- Administrator login.
- System overview.
- Customer information.
- Shipment management.
- Courier type management.
- Actual delivery recording.
- Prediction performance.
- Delivery analytics.
- Model evaluation metrics.
- Report visualization.

## 3.3 Frontend Rules

- Frontend must communicate with backend APIs.
- Frontend must not connect directly to PostgreSQL.
- Frontend must not independently load model artifacts.
- Backend authorization must protect restricted data.
- API errors must be displayed meaningfully.
- Loading states must be shown during API requests.

---

# 4. BACKEND ARCHITECTURE

Technology:
- Python
- FastAPI
- Pydantic
- SQLAlchemy

The backend acts as the central application layer.

## 4.1 Authentication Service

Responsibilities:

- Customer registration.
- Customer authentication.
- Administrator authentication.
- Password hashing.
- Token management.
- Role-based authorization.

## 4.2 Shipment Service

Responsibilities:

- Create shipments.
- Validate shipment information.
- Retrieve shipment records.
- Update permitted shipment information.
- Restrict customer access to owned shipments.

## 4.3 Prediction Service

Responsibilities:

- Receive prediction requests.
- Validate prediction inputs.
- Prepare model features.
- Call the trained model.
- Calculate expected delivery date.
- Generate prediction interval.
- Store prediction results.
- Record model version.

## 4.4 Analytics Service

Responsibilities:

- Calculate shipment statistics.
- Calculate delivery performance.
- Compare predicted and actual delivery duration.
- Retrieve model evaluation information.
- Provide administrator dashboard data.

## 4.5 API Versioning

The API will use the following base path:

/api/v1

Initial API groups:

- /api/v1/auth
- /api/v1/shipments
- /api/v1/predictions
- /api/v1/analytics
- /api/v1/admin

---

# 5. MACHINE LEARNING ARCHITECTURE

Technology:
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib

The machine learning system has two main workflows.

## 5.1 Offline Training Workflow

1. Collect real delivery datasets.
2. Generate synthetic development datasets.
3. Store raw datasets separately.
4. Perform exploratory data analysis.
5. Clean and validate data.
6. Engineer prediction features.
7. Split training, validation and test datasets.
8. Train regression algorithms.
9. Compare model performance.
10. Evaluate the selected model.
11. Calibrate prediction intervals.
12. Save the final model pipeline.
13. Record model version and evaluation results.

## 5.2 Candidate Algorithms

- Linear Regression.
- Decision Tree Regressor.
- Random Forest Regressor.
- Gradient Boosting Regressor.
- XGBoost Regressor.

## 5.3 Prediction Workflow

1. Receive shipment information.
2. Validate the input.
3. Prepare required features.
4. Apply saved preprocessing.
5. Load and execute the trained model.
6. Predict delivery duration in hours.
7. Calculate expected delivery date and time.
8. Calculate prediction interval.
9. Record model version.
10. Return prediction results to the frontend.

## 5.4 Target Variable

actual_delivery_hours

The model predicts the number of hours required
to deliver a shipment.

## 5.5 Prediction Output

- Predicted delivery duration.
- Expected delivery date and time.
- Lower prediction interval.
- Upper prediction interval.
- Interval coverage level.
- Model version.

Prediction intervals represent estimated uncertainty.
They are not guaranteed delivery commitments.

---

# 6. DATABASE ARCHITECTURE

Database: PostgreSQL

The database stores persistent application information.

## 6.1 Proposed Tables

### users

Stores customer and administrator account information.

### courier_types

Stores available courier service categories.

### shipments

Stores pickup, destination and shipment information.

### delivery_history

Stores actual shipment delivery information.

### predictions

Stores predicted delivery duration and prediction intervals.

### model_versions

Stores model version and evaluation information.

### prediction_logs

Stores prediction execution records for auditing
and troubleshooting.

## 6.2 Database Rules

- Use primary keys.
- Use foreign keys.
- Use appropriate indexes.
- Enforce required fields.
- Use suitable data types.
- Protect customer information.
- Use transactions for related database operations.
- Record timestamps consistently.

The final database structure will be defined
in DATABASE_DESIGN.md.

---

# 7. END-TO-END PREDICTION DATA FLOW

The following sequence describes a customer prediction.

1. Customer logs into the web application.
2. Customer opens the shipment prediction form.
3. Customer enters pickup and destination details.
4. Customer selects courier type.
5. Customer enters pickup date and time.
6. Frontend sends the request to FastAPI.
7. Backend authenticates the customer.
8. Backend validates the request.
9. Backend prepares the ML input features.
10. Prediction service executes the trained model.
11. Model returns predicted delivery duration.
12. Backend calculates expected delivery date and time.
13. Backend generates the calibrated prediction interval.
14. Backend saves the shipment and prediction.
15. Backend returns the prediction response.
16. Frontend displays the prediction result.

---

# 8. PREDICTION DATE CALCULATION

The model predicts delivery duration in hours.

Expected delivery datetime is calculated as:

Expected Delivery Datetime =
Pickup Datetime + Predicted Delivery Hours

Example:

Pickup Datetime:
2026-12-04 10:00

Predicted Delivery Duration:
30 hours

Expected Delivery Datetime:
2026-12-05 16:00

This is an illustrative calculation, not a model prediction.

The system must use consistent timezone handling.

---

# 9. API COMMUNICATION

The frontend communicates with FastAPI through HTTP requests.

Initial endpoint design:

| Method | Endpoint | Purpose |
|---|---|---|
| POST | /api/v1/auth/register | Register customer |
| POST | /api/v1/auth/login | Authenticate user |
| POST | /api/v1/shipments | Create shipment |
| GET | /api/v1/shipments | List authorized shipments |
| GET | /api/v1/shipments/{id} | Shipment details |
| POST | /api/v1/predictions | Generate prediction |
| GET | /api/v1/predictions/{id} | Retrieve prediction |
| GET | /api/v1/analytics/overview | Dashboard overview |
| GET | /api/v1/analytics/performance | Performance metrics |

These are proposed endpoint contracts.
Actual request and response schemas will be documented
during backend development.

---

# 10. SECURITY ARCHITECTURE

Security must be enforced by the backend.

Requirements:

- Secure password hashing.
- Authentication for protected endpoints.
- Role-based authorization.
- Customer ownership verification.
- Administrator access restrictions.
- Request validation.
- Secure database credentials.
- Environment-based configuration.
- Secret exclusion from Git.
- Safe error handling.
- Protection of sensitive logs.

The frontend must never be treated as the
authority for access permissions.

---

# 11. LOCAL DEVELOPMENT ARCHITECTURE

Initial local development components:

Frontend:
React development server.

Backend:
FastAPI application server.

Database:
Local PostgreSQL server.

Machine Learning:
Locally stored model artifacts.

The initial application will run on the user's computer.

No paid hosting or paid external APIs are required.

The exact ports and environment configuration
will be finalized during environment setup.

---

# 12. ERROR HANDLING AND RELIABILITY

The application must handle:

- Invalid user input.
- Authentication failures.
- Authorization failures.
- Database connection failures.
- Missing model artifacts.
- Model prediction errors.
- Invalid date and time values.
- Missing historical information.
- Unexpected API errors.

Errors must be logged safely and meaningful
messages must be returned to the frontend.

---

# 13. MODEL LIFECYCLE

The model lifecycle consists of:

1. Dataset collection.
2. Dataset validation.
3. Data preprocessing.
4. Feature engineering.
5. Model training.
6. Model comparison.
7. Model evaluation.
8. Prediction interval calibration.
9. Model serialization.
10. Model loading.
11. Application prediction.
12. Performance monitoring.
13. Model replacement when justified.

Each production prediction must identify
the model version that generated it.

---

# 14. ARCHITECTURE PRINCIPLES

The project will follow these principles:

- Separation of concerns.
- Modular development.
- Reusable components.
- Backend-controlled data access.
- Reproducible ML workflows.
- Secure authentication.
- Data validation.
- Maintainable code.
- Clear API contracts.
- Testable services.
- Free and local-first development.

---

# 15. FUTURE EXTENSIONS

Possible future improvements:

- Live GPS tracking.
- Real-time traffic information.
- Courier company integrations.
- Route optimization.
- More detailed geographic features.
- Additional courier service categories.
- Automated model retraining.
- Cloud deployment.
- Mobile application.

These are not required for the initial version.

---

# 16. DOCUMENT CONTROL

Project:
Courier Delivery Time Prediction

Document:
SYSTEM_ARCHITECTURE.md

Version:
1.0

Status:
Initial Architecture Specification

Deployment:
Local Computer

Application:
Web Application

Database:
PostgreSQL

Backend:
FastAPI

Frontend:
React + TypeScript

Machine Learning:
Scikit-learn + XGBoost

---

END OF SYSTEM ARCHITECTURE
