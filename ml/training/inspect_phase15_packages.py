from importlib.metadata import version, PackageNotFoundError

packages = [
    "fastapi",
    "uvicorn",
    "pydantic",
    "pydantic-settings",
    "sqlalchemy",
    "alembic",
    "psycopg",
    "pandas",
    "numpy",
    "scikit-learn",
    "xgboost",
    "shap",
    "joblib",
    "pytest",
    "httpx",
    "PyJWT",
    "pwdlib",
]

for package in packages:
    try:
        print(f"{package}: {version(package)}")
    except PackageNotFoundError:
        print(f"{package}: NOT INSTALLED")
