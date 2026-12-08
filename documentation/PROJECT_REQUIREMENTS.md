# COURIER DELIVERY TIME PREDICTION
# SOFTWARE REQUIREMENTS SPECIFICATION

Document Version: 1.0
Project Phase: Phase 1 - Planning and Requirement Analysis
Application Type: Web Application
Project Scope: Complete End-to-End System
Deployment: Local Computer
Dataset Strategy: Real + Synthetic

---

# 1. PROJECT OVERVIEW

## 1.1 Project Title

Courier Delivery Time Prediction

## 1.2 Project Description

The Courier Delivery Time Prediction system is a machine
learning-based web application designed to estimate the
time required to deliver courier shipments.

The application uses pickup location, destination,
courier service type, pickup date and historical delivery
information to generate estimated delivery durations.

The system converts predicted delivery duration into an
expected delivery date and provides a prediction interval
to communicate uncertainty.

The application includes a customer portal, administrator
dashboard, machine learning prediction engine, backend
REST APIs and PostgreSQL database.

## 1.3 Problem Statement

Courier delivery duration varies according to distance,
route characteristics, courier service type, pickup time,
historical delivery performance and operational conditions.

Simple fixed delivery estimates may not adequately
represent these differences.

The project aims to develop a predictive system that
learns patterns from historical delivery information
and estimates courier delivery duration.

## 1.4 Proposed Solution

Develop an end-to-end web application integrating:

- Machine learning regression models.
- Historical delivery data processing.
- Delivery duration prediction.
- Expected delivery date calculation.
- Prediction uncertainty estimation.
- Shipment management.
- Analytics dashboard.
- PostgreSQL database.
- REST API backend.

---

# 2. PROJECT OBJECTIVES

1. Develop a machine learning model to predict courier
   delivery duration.
2. Analyze historical courier delivery information.
3. Compare multiple regression algorithms.
4. Identify an appropriate predictive model using
   validation and test performance.
5. Estimate expected shipment delivery dates.
6. Provide calibrated prediction intervals.
7. Develop a web application for shipment predictions.
8. Store shipment and prediction information.
9. Build an administrator analytics dashboard.
10. Compare predicted delivery duration against actual
    delivery duration.
11. Evaluate model performance using regression metrics.
12. Maintain reproducible model versions and reports.

---

# 3. PROJECT SCOPE

## 3.1 Included Features

- Customer registration and login.
- Administrator login.
- Shipment information entry.
- Pickup and destination locations.
- Courier service type selection.
- Pickup date and time selection.
- Historical delivery dataset processing.
- Synthetic development dataset generation.
- Exploratory data analysis.
- Feature engineering.
- Regression model training.
- Regression model comparison.
- Model evaluation.
- Prediction interval estimation.
- Expected delivery date calculation.
- Shipment history.
- Actual delivery information recording.
- Prediction versus actual comparison.
- Administrator dashboard.
- Delivery analytics.
- Model performance reporting.
- Local application deployment.

## 3.2 Out of Scope for Initial Version

- Live GPS tracking.
- Real-time traffic integration.
- Automatic courier dispatch.
- Payment processing.
- Real courier company integration.
- Mobile native applications.
- Guaranteed delivery commitments.
- Automatic route optimization.

These features may be considered in future versions.

---

# 4. USER ROLES

## 4.1 Customer

The customer can:

- Register an account.
- Log in securely.
- Create a shipment prediction request.
- Enter pickup location.
- Enter destination location.
- Select courier service type.
- Enter pickup date and time.
- View predicted delivery duration.
- View expected delivery date.
- View prediction interval.
- View previous shipment records.
- View shipment prediction details.

Customers must only access their own shipment records.

## 4.2 Administrator

The administrator can:

- Log in securely.
- View system overview.
- View all registered customers.
- View all shipments.
- View shipment details.
- Manage courier service types.
- Record actual delivery information.
- View delivery performance.
- View prediction errors.
- View model evaluation metrics.
- Review model versions.
- Export available reports.

Administrator permissions must be separate from
customer permissions.

---

# 5. FUNCTIONAL REQUIREMENTS

Priority definitions:

Critical = Essential to the project's main objective.
High = Required for complete application functionality.
Medium = Useful additional functionality.

| ID | Requirement | Priority |
|---|---|---|
| FR-01 | Customer registration | High |
| FR-02 | Customer login | High |
| FR-03 | Administrator login | High |
| FR-04 | Shipment creation | Critical |
| FR-05 | Pickup location entry | Critical |
| FR-06 | Destination entry | Critical |
| FR-07 | Courier type selection | Critical |
| FR-08 | Pickup date and time entry | Critical |
| FR-09 | Shipment input validation | Critical |
| FR-10 | Delivery duration prediction | Critical |
| FR-11 | Expected delivery date calculation | Critical |
| FR-12 | Prediction interval generation | High |
| FR-13 | Prediction storage | High |
| FR-14 | Shipment history | High |
| FR-15 | Customer shipment details | High |
| FR-16 | Administrator dashboard | High |
| FR-17 | Delivery statistics | High |
| FR-18 | Actual delivery recording | High |
| FR-19 | Predicted versus actual comparison | High |
| FR-20 | Model evaluation reporting | High |
| FR-21 | Courier service management | Medium |
| FR-22 | Model version tracking | Medium |
| FR-23 | Analytics report export | Medium |

---

# 6. MACHINE LEARNING REQUIREMENTS

## 6.1 Machine Learning Objective

The machine learning system will predict courier
delivery duration in hours.

Target variable:

actual_delivery_hours

## 6.2 Input Features

Initial candidate features:

- pickup_city
- destination_city
- courier_type
- pickup_datetime
- distance_km
- pickup_day_of_week
- pickup_hour
- is_weekend
- historical_route_delivery_time
- historical_courier_performance

Feature availability and reliability must be checked
during dataset analysis.

## 6.3 Regression Algorithms

The following algorithms will be evaluated:

1. Linear Regression.
2. Decision Tree Regressor.
3. Random Forest Regressor.
4. Gradient Boosting Regressor.
5. XGBoost Regressor.

## 6.4 Model Evaluation

The model will be evaluated using:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- R-squared (R2).
- Validation performance.
- Test performance.
- Prediction interval coverage.

The final algorithm will be selected based on
validation performance and generalization.

## 6.5 Data Splitting

Training, validation and testing data must be separated.

Where delivery dates are available, temporal validation
will be considered to simulate future predictions.

Duplicate shipments and related records must not leak
between training and testing.

## 6.6 Prediction Output

The prediction system must provide:

- Predicted delivery duration in hours.
- Expected delivery date and time.
- Lower prediction interval.
- Upper prediction interval.
- Prediction interval coverage level.
- Model version.

## 6.7 Prediction Uncertainty

Prediction intervals will be calibrated using an
appropriate method such as conformal prediction.

A nominal 90% prediction interval must be evaluated
on independent test data.

The system must not present an arbitrary percentage
as a guaranteed probability of on-time delivery.

## 6.8 Model Persistence

The final preprocessing and prediction pipeline
must be saved as a reusable model artifact.

The application must record the model version used
for each prediction.

---

# 7. DATASET REQUIREMENTS

## 7.1 Dataset Strategy

Two separate data sources will be maintained.

### Real Dataset

Contains genuine historical delivery records.

Real data must have a documented source and
permission for its intended use.

### Synthetic Dataset

Contains artificially generated delivery records
for development, testing and experimentation.

Synthetic records must be explicitly labelled.

Synthetic results must not be presented as
real-world courier performance.

## 7.2 Initial Dataset Columns

- shipment_id
- pickup_city
- destination_city
- courier_type
- pickup_datetime
- actual_delivery_datetime
- distance_km
- actual_delivery_hours
- delivery_status

Additional features may be introduced after EDA.

## 7.3 Data Quality

The dataset must be checked for:

- Missing values.
- Duplicate records.
- Invalid dates.
- Negative delivery durations.
- Invalid distances.
- Inconsistent courier categories.
- Incorrect city names.
- Data leakage.
- Unrealistic delivery records.

## 7.4 Data Separation

Raw real data, raw synthetic data and processed
datasets must be stored separately.

Original raw data must not be overwritten.

---

# 8. NON-FUNCTIONAL REQUIREMENTS

## 8.1 Performance

The system should provide predictions efficiently
using the locally loaded model.

API and model response times will be measured
during integration testing.

## 8.2 Security

- Passwords must be securely hashed.
- Authentication must be implemented.
- Role-based authorization must be enforced.
- Database credentials must not be exposed.
- Customer shipment data must be protected.
- API inputs must be validated.

## 8.3 Reliability

- Proper exception handling.
- Database transaction management.
- Input validation.
- Meaningful error messages.
- Prediction failure handling.

## 8.4 Maintainability

- Modular backend architecture.
- Reusable frontend components.
- Separate ML pipeline.
- Consistent naming conventions.
- Technical documentation.

## 8.5 Reproducibility

- Fixed random seeds where applicable.
- Dataset source documentation.
- Model configuration records.
- Dependency version tracking.
- Saved evaluation reports.

---

# 9. TECHNOLOGY REQUIREMENTS

| Layer | Technology |
|---|---|
| Programming | Python |
| Frontend | React |
| Frontend Language | TypeScript |
| UI Styling | Tailwind CSS |
| Backend | FastAPI |
| Database | PostgreSQL |
| ORM | SQLAlchemy |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib |
| Machine Learning | Scikit-learn |
| Advanced ML | XGBoost |
| Model Storage | Joblib |
| Frontend Charts | Recharts |
| Testing | Pytest |
| Version Control | Git |

---

# 10. APPLICATION MODULES

## 10.1 Authentication Module

Registration, login, password hashing and
role-based access.

## 10.2 Shipment Module

Create, view and manage shipment records.

## 10.3 Location Module

Collect and validate pickup and destination
location information.

## 10.4 Machine Learning Module

Process input features and generate delivery
duration predictions.

## 10.5 Prediction Module

Calculate expected delivery date and prediction
intervals.

## 10.6 History Module

Maintain shipment and prediction history.

## 10.7 Administrator Module

Manage application information and review
shipment activity.

## 10.8 Analytics Module

Display delivery statistics, model performance
and prediction comparisons.

---

# 11. DATABASE REQUIREMENTS

The application will use PostgreSQL.

Initial proposed tables:

1. users
2. courier_types
3. shipments
4. delivery_history
5. predictions
6. model_versions
7. prediction_logs

Database implementation must include:

- Primary keys.
- Foreign keys.
- Appropriate indexes.
- Unique constraints.
- Data validation constraints.
- Transaction handling.

The final schema will be documented separately
in DATABASE_DESIGN.md.

---

# 12. API REQUIREMENTS

Initial proposed endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| POST | /auth/register | Customer registration |
| POST | /auth/login | Authentication |
| POST | /shipments | Create shipment |
| GET | /shipments | List authorized shipments |
| GET | /shipments/{id} | Shipment details |
| POST | /predictions | Generate prediction |
| GET | /predictions/{id} | Retrieve prediction |
| GET | /analytics/overview | Dashboard statistics |
| GET | /analytics/performance | Model and delivery metrics |

Actual API implementation will include versioning,
authentication and role-based access control.

---

# 13. FRONTEND REQUIREMENTS

## 13.1 Customer Pages

- Registration page.
- Login page.
- Customer dashboard.
- Shipment prediction form.
- Prediction result page.
- Shipment history page.
- Shipment detail page.
- Profile page.

## 13.2 Administrator Pages

- Administrator login.
- Overview dashboard.
- Shipment management.
- Customer management.
- Courier type management.
- Delivery analytics.
- Model performance page.

## 13.3 User Interface

The application must provide:

- Responsive design.
- Clear navigation.
- Form validation.
- Loading indicators.
- Error messages.
- Prediction result visualization.
- Accessible information hierarchy.

---

# 14. SECURITY AND PRIVACY REQUIREMENTS

- Store only required customer information.
- Hash passwords using an appropriate secure
  password hashing algorithm.
- Enforce authorization on the backend.
- Restrict customer records to their owners.
- Protect administrator endpoints.
- Store credentials in environment variables.
- Exclude secrets and private data from Git.
- Validate all user-supplied inputs.
- Avoid exposing sensitive information in logs.

---

# 15. PROJECT CONSTRAINTS AND ASSUMPTIONS

## 15.1 Constraints

- Initial development will run locally.
- Development tools should be free.
- PostgreSQL will be used as the database.
- The model will initially use historical data.
- No paid traffic API is required.
- No live courier company integration is required.

## 15.2 Assumptions

- Historical delivery information may be available
  in public or authorized datasets.
- Synthetic data may be needed for development.
- Pickup and destination locations will initially
  be represented by city-level information.
- Courier service categories will initially include
  Standard and Express.
- Actual delivery information will be recorded
  separately from model predictions.

---

# 16. PROJECT RISKS AND LIMITATIONS

| Risk | Mitigation |
|---|---|
| Insufficient real delivery data | Clearly labelled synthetic development data |
| Missing dataset features | Feature availability analysis |
| Model overfitting | Proper validation and test separation |
| Data leakage | Time-aware and grouped splitting |
| Poor prediction accuracy | Model comparison and error analysis |
| Unreliable confidence estimates | Independent interval calibration |
| Invalid location information | Input validation |
| Database errors | Constraints and transactions |
| Security vulnerabilities | Authentication and authorization tests |

Synthetic datasets may demonstrate application
functionality but cannot establish genuine
real-world prediction accuracy.

---

# 17. TESTING REQUIREMENTS

The project must include:

## Data Testing

- Missing-value checks.
- Duplicate checks.
- Date validation.
- Target variable validation.
- Feature consistency.

## ML Testing

- Model loading.
- Prediction output validation.
- Evaluation metric validation.
- Prediction interval coverage.
- Unseen input testing.

## Backend Testing

- Authentication.
- Shipment creation.
- Shipment retrieval.
- Authorization.
- Prediction API.
- Database operations.

## Frontend Testing

- Form validation.
- Navigation.
- API integration.
- Error handling.
- Prediction display.
- Dashboard data rendering.

## End-to-End Testing

A customer must be able to enter shipment
information and receive a saved prediction.

An administrator must be able to review shipment
records and delivery performance.

---

# 18. PROJECT ACCEPTANCE CRITERIA

The project will be considered complete when:

1. The documented dataset pipeline works.
2. Regression models are trained and compared.
3. A final model is evaluated on unseen data.
4. Prediction uncertainty is calibrated and evaluated.
5. The model artifact loads successfully.
6. PostgreSQL database operations work.
7. Customer authentication works.
8. Administrator authentication works.
9. Shipment creation works.
10. Delivery prediction API works.
11. Expected delivery date is calculated correctly.
12. Prediction history is saved.
13. Customers can view their own shipment history.
14. Administrators can review shipments.
15. Analytics use actual stored records.
16. Frontend and backend integration works.
17. Critical tests pass.
18. Local installation instructions are complete.
19. Technical documentation is complete.
20. A final demonstration can be performed.

---

# 19. DEVELOPMENT PHASES

The project will be implemented through 20 phases:

1. Project planning and requirements.
2. Development environment setup.
3. Dataset collection.
4. Exploratory data analysis.
5. Data preprocessing.
6. Feature engineering.
7. Model training.
8. Model comparison.
9. Model evaluation.
10. Prediction interval development.
11. Model optimization and explainability.
12. Model serialization.
13. Database development.
14. Backend development.
15. Frontend development.
16. Dashboard development.
17. System integration.
18. Testing and debugging.
19. Local deployment and documentation.
20. Final project validation.

---

# 20. DOCUMENT CONTROL

Project: Courier Delivery Time Prediction

Document: PROJECT_REQUIREMENTS.md

Version: 1.0

Status: Initial Requirements Specification

Prepared for: Project Development

Deployment Target: Local Computer

Application: Web

Dataset Strategy: Real + Synthetic

Scope: Complete End-to-End Implementation

Changes to requirements must be documented
and reflected in the relevant architecture,
database and ML design documents.

---

END OF PROJECT REQUIREMENTS
