from sqlalchemy import inspect, text

from app.core.config import settings
from app.database.session import engine


def main():
    inspector = inspect(engine)

    print("\n========== DATABASE TABLES ==========")
    tables = sorted(inspector.get_table_names())

    for table in tables:
        print(f"- {table}")

    print("\n========== COURIER TYPES ==========")

    with engine.connect() as connection:
        courier_rows = connection.execute(
            text("""
                SELECT courier_type_id, name, description, is_active
                FROM courier_types
                ORDER BY courier_type_id
            """)
        ).mappings().all()

        if courier_rows:
            for row in courier_rows:
                print(dict(row))
        else:
            print("No courier types found.")

        print("\n========== MODEL VERSIONS ==========")

        model_rows = connection.execute(
            text("""
                SELECT
                    model_version_id,
                    version_name,
                    algorithm,
                    artifact_path,
                    is_active
                FROM model_versions
                ORDER BY model_version_id
            """)
        ).mappings().all()

        if model_rows:
            for row in model_rows:
                print(dict(row))
        else:
            print("No model versions found.")

        print("\n========== EXISTING RECORD COUNTS ==========")

        for table in (
            "users",
            "shipments",
            "delivery_history",
            "predictions",
            "prediction_logs",
        ):
            if table in tables:
                count = connection.execute(
                    text(f'SELECT COUNT(*) FROM "{table}"')
                ).scalar_one()

                print(f"{table}: {count}")

    print("\n========== SHIPMENT TABLE COLUMNS ==========")

    for column in inspector.get_columns("shipments"):
        print(
            f"{column['name']}: "
            f"type={column['type']}, "
            f"nullable={column['nullable']}, "
            f"default={column.get('default')}"
        )

    print("\n========== MODEL VERSION TABLE COLUMNS ==========")

    for column in inspector.get_columns("model_versions"):
        print(
            f"{column['name']}: "
            f"type={column['type']}, "
            f"nullable={column['nullable']}"
        )

    print("\nDATABASE INSPECTION PASSED")


if __name__ == "__main__":
    main()
