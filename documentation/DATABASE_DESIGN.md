# COURIER DELIVERY TIME PREDICTION
# DATABASE DESIGN DOCUMENT

Version: 1.0
Database: PostgreSQL
Status: Initial Database Design

---

# 1. DATABASE OVERVIEW

PostgreSQL will store the application's persistent data.

The database supports:

- User accounts.
- Customer and administrator roles.
- Courier service categories.
- Shipment information.
- Actual delivery information.
- Machine learning predictions.
- Model version information.
- Prediction execution logs.

The backend accesses the database through SQLAlchemy.

The frontend must never connect directly to PostgreSQL.

---

# 2. DATABASE DESIGN PRINCIPLES

- Use relational database design.
- Use primary keys.
- Use foreign keys.
- Enforce data integrity.
- Avoid unnecessary duplicate information.
- Use suitable data types.
- Use indexes for frequently queried fields.
- Store timestamps consistently.
- Protect customer information.
- Use database transactions.
- Maintain model and prediction history.

---

# 3. PROPOSED DATABASE TABLES

Initial tables:

1. users
2. courier_types
3. shipments
4. delivery_history
5. predictions
6. model_versions
7. prediction_logs

---

# 4. USERS TABLE

Purpose:

Stores customer and administrator account information.

| Column | Suggested Type | Description |
|---|---|---|
| user_id | BIGINT | Primary key |
| full_name | VARCHAR(120) | User name |
| email | VARCHAR(255) | Unique email |
| password_hash | VARCHAR(255) | Hashed password |
| role | VARCHAR(20) | customer or admin |
| is_active | BOOLEAN | Account status |
| created_at | TIMESTAMPTZ | Creation time |
| updated_at | TIMESTAMPTZ | Last update |

Constraints:

- user_id is the primary key.
- email must be unique.
- full_name is required.
- password_hash is required.
- role must be customer or admin.

Passwords must never be stored as plain text.

---

# 5. COURIER_TYPES TABLE

Purpose:

Stores available courier service categories.

| Column | Suggested Type | Description |
|---|---|---|
| courier_type_id | BIGINT | Primary key |
| name | VARCHAR(50) | Courier category |
| description | TEXT | Category description |
| is_active | BOOLEAN | Availability |
| created_at | TIMESTAMPTZ | Creation time |

Initial categories:

- Standard
- Express

Constraints:

- courier_type_id is the primary key.
- name must be unique.
- name is required.

---

# 6. SHIPMENTS TABLE

Purpose:

Stores customer shipment information.

| Column | Suggested Type | Description |
|---|---|---|
| shipment_id | BIGINT | Primary key |
| user_id | BIGINT | Customer foreign key |
| courier_type_id | BIGINT | Courier foreign key |
| pickup_city | VARCHAR(120) | Pickup city |
| destination_city | VARCHAR(120) | Destination city |
| distance_km | NUMERIC(10,2) | Estimated distance |
| pickup_datetime | TIMESTAMPTZ | Pickup time |
| shipment_status | VARCHAR(30) | Shipment status |
| created_at | TIMESTAMPTZ | Creation time |
| updated_at | TIMESTAMPTZ | Last update |

Relationships:

- user_id references users.user_id.
- courier_type_id references courier_types.courier_type_id.

Initial shipment statuses:

- created
- in_transit
- delivered
- cancelled

Important:

distance_km is optional until a reliable distance
calculation or input source is established.

---

# 7. DELIVERY_HISTORY TABLE

Purpose:

Stores actual delivery outcomes separately
from machine learning predictions.

| Column | Suggested Type | Description |
|---|---|---|
| delivery_history_id | BIGINT | Primary key |
| shipment_id | BIGINT | Shipment foreign key |
| actual_delivery_datetime | TIMESTAMPTZ | Actual delivery time |
| actual_delivery_hours | NUMERIC(10,2) | Actual duration |
| delivery_status | VARCHAR(30) | Delivery result |
| recorded_at | TIMESTAMPTZ | Record creation time |

Relationships:

- shipment_id references shipments.shipment_id.

The actual delivery duration is calculated using
the pickup datetime and actual delivery datetime.

Predictions must never be used as actual delivery labels.

---

# 8. PREDICTIONS TABLE

Purpose:

Stores the machine learning prediction generated
for a shipment.

| Column | Suggested Type | Description |
|---|---|---|
| prediction_id | BIGINT | Primary key |
| shipment_id | BIGINT | Shipment foreign key |
| model_version_id | BIGINT | Model foreign key |
| predicted_delivery_hours | NUMERIC(10,2) | Predicted duration |
| expected_delivery_datetime | TIMESTAMPTZ | Expected delivery |
| lower_interval_hours | NUMERIC(10,2) | Lower interval |
| upper_interval_hours | NUMERIC(10,2) | Upper interval |
| interval_coverage | NUMERIC(5,2) | Nominal coverage |
| created_at | TIMESTAMPTZ | Prediction time |

Relationships:

- shipment_id references shipments.shipment_id.
- model_version_id references model_versions.model_version_id.

Each new prediction must create a historical record.

Previous predictions must not be overwritten
when a new prediction is generated.

---

# 9. MODEL_VERSIONS TABLE

Purpose:

Maintains information about trained ML models.

| Column | Suggested Type | Description |
|---|---|---|
| model_version_id | BIGINT | Primary key |
| version_name | VARCHAR(100) | Model version |
| algorithm | VARCHAR(100) | Algorithm name |
| artifact_path | TEXT | Local artifact location |
| mae | NUMERIC(12,4) | Mean absolute error |
| rmse | NUMERIC(12,4) | Root mean squared error |
| r2_score | NUMERIC(10,4) | R-squared |
| is_active | BOOLEAN | Active model |
| created_at | TIMESTAMPTZ | Training date |

The database stores model metadata.

Model files themselves will be stored separately
in the project's ML artifacts directory.

---

# 10. PREDICTION_LOGS TABLE

Purpose:

Stores prediction execution information
for auditing and troubleshooting.

| Column | Suggested Type | Description |
|---|---|---|
| prediction_log_id | BIGINT | Primary key |
| prediction_id | BIGINT | Prediction reference |
| status | VARCHAR(30) | Execution status |
| execution_time_ms | NUMERIC(12,3) | Execution duration |
| error_message | TEXT | Safe error information |
| created_at | TIMESTAMPTZ | Log timestamp |

Relationship:

- prediction_id references predictions.prediction_id.

Sensitive information must not be written
to application logs.

---

# 11. TABLE RELATIONSHIPS

Initial relationships:

- One user can create many shipments.
- One courier type can be used by many shipments.
- One shipment can have delivery history records.
- One shipment can have multiple predictions.
- One model version can generate many predictions.
- One prediction can have associated execution logs.

Conceptual relationship:

users
  |
  | one-to-many
  v
shipments
  |
  +---- courier_types
  |
  +---- delivery_history
  |
  +---- predictions
             |
             +---- model_versions
             |
             +---- prediction_logs

---

# 12. INDEXING STRATEGY

Potential indexes:

- users.email
- users.role
- shipments.user_id
- shipments.courier_type_id
- shipments.pickup_datetime
- shipments.shipment_status
- delivery_history.shipment_id
- predictions.shipment_id
- predictions.model_version_id
- predictions.created_at
- model_versions.version_name

Indexes will be finalized based on actual query patterns.

---

# 13. DATA INTEGRITY

The implementation must enforce:

- Primary key constraints.
- Foreign key constraints.
- Unique email addresses.
- Unique courier category names.
- Valid role values.
- Valid shipment status values.
- Non-negative delivery duration.
- Non-negative distance when provided.
- Valid prediction interval boundaries.
- Required field validation.

A prediction's upper interval must not be
less than its lower interval.

---

# 14. SECURITY AND ACCESS CONTROL

Customer permissions:

- Create their own shipments.
- View their own shipments.
- View their own predictions.

Administrator permissions:

- Review authorized system information.
- Manage courier categories.
- Record actual delivery information.
- View delivery analytics.
- Review model performance.

Access restrictions must be enforced in the backend.

---

# 15. DATABASE MIGRATIONS

Database schema changes must be managed
through version-controlled migrations.

The application must not depend on manually
changing database tables without documentation.

---

# 16. DOCUMENT CONTROL

Project: Courier Delivery Time Prediction

Document: DATABASE_DESIGN.md

Version: 1.0

Database: PostgreSQL

Status: Initial Database Design

---

END OF DATABASE DESIGN
