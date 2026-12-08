from sqlalchemy import inspect, text
from app.database.session import engine

EXPECTED_TABLES = {
    "users",
    "courier_types",
    "shipments",
    "delivery_history",
    "model_versions",
    "predictions",
    "prediction_logs",
}

inspector = inspect(engine)

print("\n===== DATABASE CONNECTION =====")
with engine.connect() as connection:
    print("Database:", connection.execute(
        text("SELECT current_database()")
    ).scalar())
    print("PostgreSQL:", connection.execute(
        text("SELECT version()")
    ).scalar().split(",")[0])

print("\n===== APPLICATION TABLES =====")
actual_tables = set(inspector.get_table_names()) - {"alembic_version"}

for table in sorted(actual_tables):
    print("PASS:", table)

missing = EXPECTED_TABLES - actual_tables
unexpected = actual_tables - EXPECTED_TABLES

print("\n===== TABLE COUNT =====")
print("Expected:", len(EXPECTED_TABLES))
print("Found:", len(actual_tables))

if missing:
    print("Missing tables:", sorted(missing))

if unexpected:
    print("Unexpected tables:", sorted(unexpected))

print("\n===== COLUMNS AND PRIMARY KEYS =====")
for table in sorted(EXPECTED_TABLES & actual_tables):
    columns = inspector.get_columns(table)
    primary_key = inspector.get_pk_constraint(table)

    print(f"\n{table}")
    print("  Columns:", len(columns))
    print("  Primary key:", primary_key.get("constrained_columns"))

print("\n===== FOREIGN KEYS =====")
foreign_key_count = 0

for table in sorted(EXPECTED_TABLES & actual_tables):
    for fk in inspector.get_foreign_keys(table):
        foreign_key_count += 1
        print(
            f"PASS: {table}.{fk['constrained_columns']} "
            f"-> {fk['referred_table']}.{fk['referred_columns']}"
        )

print("Total foreign keys:", foreign_key_count)

print("\n===== INDEXES =====")
index_count = 0

for table in sorted(EXPECTED_TABLES & actual_tables):
    for index in inspector.get_indexes(table):
        index_count += 1
        print(
            f"{table}: {index['name']} "
            f"(unique={index.get('unique', False)})"
        )

print("Total indexes:", index_count)

print("\n===== CHECK CONSTRAINTS =====")
all_checks = {}

for table in sorted(EXPECTED_TABLES & actual_tables):
    for check in inspector.get_check_constraints(table):
        name = check["name"]
        sqltext = check["sqltext"]
        all_checks[name] = sqltext
        print(f"{table}: {name} -> {sqltext}")

print("\n===== R2 CONSTRAINT VERIFICATION =====")
r2_constraint = all_checks.get("ck_model_versions_r2")
print("Actual constraint:", r2_constraint)

r2_passed = (
    r2_constraint is not None
    and "r2_score IS NULL OR r2_score <= 1" in r2_constraint
)

print("R2 constraint:", "PASS" if r2_passed else "FAIL")

print("\n===== ALEMBIC REVISION =====")
with engine.connect() as connection:
    revision = connection.execute(
        text("SELECT version_num FROM alembic_version")
    ).scalar_one()

print("Applied revision:", revision)

print("\n===== FINAL DATABASE VERIFICATION =====")

checks = {
    "All seven application tables": actual_tables == EXPECTED_TABLES,
    "Seven primary keys": all(
        inspector.get_pk_constraint(table).get("constrained_columns")
        for table in EXPECTED_TABLES & actual_tables
    ),
    "Foreign keys created": foreign_key_count == 6,
    "Indexes created": index_count > 0,
    "R2 constraint correct": r2_passed,
    "Alembic revision correct": revision == "7e9b289cdb4c",
}

for name, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'}: {name}")

if not all(checks.values()):
    raise SystemExit("\nDATABASE VERIFICATION FAILED")

print("\nALL DATABASE SCHEMA CHECKS PASSED")
engine.dispose()
