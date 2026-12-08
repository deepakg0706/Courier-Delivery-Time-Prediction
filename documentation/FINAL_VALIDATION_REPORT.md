# Final Project Validation Report

**Project:** Courier Delivery Time Prediction
**Validation record date:** 8 December 2026
**Execution scope:** Local Windows development environment

## 1. Overall Status

The application implementation and automated validation stages have been completed. Documentation and handover files have been prepared.

This report records the latest verified results. Manual browser acceptance and real-world courier validation are not claimed as completed.

## 2. Technology and Environment

- Python 3.12.10
- FastAPI
- React 19 and TypeScript
- Vite
- PostgreSQL 18.6
- SQLAlchemy and Alembic
- Scikit-learn and HistGradientBoostingRegressor
- JWT authentication and Argon2 password hashing

## 3. Database Validation

- Seven principal application tables.
- Initial migration: `7e9b289cdb4c`.
- Integration migration: `980c92829f97`.
- Latest verified Alembic revision: `980c92829f97 (head)`.
- Courier types registered: Standard, Express, Same Day.
- Model registry includes separate real Olist and synthetic India model versions.

## 4. Backend Validation

### API integration

The authenticated prediction integration test passed all 32 checks, covering:

- Customer registration and role enforcement.
- Login and JWT issuance.
- Authenticated profile retrieval.
- Courier type retrieval.
- Prediction creation.
- Prediction interval and expected datetime.
- Prediction history and detail retrieval.
- Database persistence and cleanup.

### OpenAPI contract

20 out of 20 contract checks passed, including endpoint registration, schemas, documentation availability, and authentication requirements.

### Automated backend suite

| Result | Value |
|---|---:|
| Tests passed | 66 |
| Tests failed | 0 |
| Warnings | 1 |
| Total statement coverage | 75% |

The remaining warning concerns the deprecated Starlette TestClient integration with HTTPX. It did not cause test failures.

## 5. Frontend Validation

- Frontend and backend development servers were confirmed working during integration.
- Authentication and prediction functionality were integrated.
- Dashboard and prediction history pages were implemented.
- Lazy loading was added for the dashboard, prediction, and history pages.
- The latest production build completed successfully.

### Latest build output

| Asset | Size |
|---|---:|
| Initial JavaScript | 276.17 kB |
| Initial JavaScript gzip | 88.21 kB |
| Dashboard chunk | 425.05 kB |
| Prediction page chunk | 14.02 kB |
| History page chunk | 10.11 kB |
| CSS | 36.35 kB |

The initial JavaScript bundle was reduced from approximately 724.72 kB to 276.17 kB through lazy loading.

## 6. Independent Machine Learning Evaluation

The selected algorithm for both datasets is HistGradientBoostingRegressor.

| Dataset | Test MAE (hours) | Test RMSE (hours) | Test R² |
|---|---:|---:|---:|
| Olist | 74.7089 | 105.9296 | 0.04702 |
| Synthetic India | 17.0603 | 24.3863 | 0.48243 |

The results show that the synthetic dataset model performs better on its own simulated test distribution. The Olist model has weak independent-test explanatory performance and should not be presented as a highly accurate general-purpose delivery estimator.

## 7. Prediction Interval Evaluation

Split conformal calibration was used with a nominal target coverage of 90%.

| Dataset | Calibration quantile (hours) | Validation coverage |
|---|---:|---:|
| Olist | 399.6668 | 97.6289% |
| Synthetic India | 38.7378 | 89.1067% |

The Olist interval is particularly wide because of the long-tailed delivery-duration distribution and temporal variation. Coverage is not guaranteed under distribution shift.

## 8. Security and Dependency Checks

- Password hashing uses Argon2.
- Malformed password hashes are handled using narrowed exception handling.
- JWT validation tests passed.
- Registration enforces the customer role.
- The dependency consistency check (`pip check`) reported no broken requirements.
- Real environment files are excluded from version control by the root ignore rules.

## 9. Dataset Limitations

### Olist

- Brazilian e-commerce data from 2016–2018.
- 96,437 valid delivery-duration records.
- Carrier-to-customer transit duration is the modeled target.
- Not representative of Indian courier operations.
- CC BY-NC-SA 4.0 licensing must be respected.

### Synthetic India

- 50,000 simulated records.
- 25 cities and 14 states.
- Generated using assumptions and programmed relationships.
- Not verified real-world courier delivery evidence.

The datasets are modeled independently. Their currency, geographic, and operational differences must not be ignored.

## 10. Remaining Acceptance Checks

The following are not claimed as completed by automated tests:

1. Manually complete registration and login in the browser.
2. Verify dashboard loading and refresh.
3. Submit a prediction using the browser interface.
4. Confirm the saved prediction appears in history.
5. Open a history detail and refresh the page.
6. Verify logout and protected-route behavior.
7. Confirm the application starts correctly after a fresh local restart.

Real-world validation using actual Indian courier delivery records is also future work.

## 11. Final Assessment

**Implementation:** Completed
**Backend automated tests:** Passed
**Database migration validation:** Passed
**Frontend production build:** Passed
**API integration checks:** Passed
**Documentation handover:** Prepared
**Manual browser acceptance:** Pending confirmation
**Public production deployment:** Not performed

The project is suitable for local demonstration and further evaluation, subject to the documented model and dataset limitations.
