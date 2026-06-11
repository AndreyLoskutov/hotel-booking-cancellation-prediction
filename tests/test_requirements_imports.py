"""Critical dependency import checks."""

import importlib

CRITICAL_PACKAGES = [
    "joblib",
    "matplotlib",
    "numpy",
    "pandas",
    "pytest",
    "scipy",
    "seaborn",
    "shap",
    "sklearn",
    "statsmodels",
    "streamlit",
    "xgboost",
]


def test_critical_packages_import():
    """Requirements should install every package needed by code, app, and tests."""
    missing = []
    for package in CRITICAL_PACKAGES:
        try:
            importlib.import_module(package)
        except Exception as exc:  # pragma: no cover - diagnostic branch
            missing.append(f"{package}: {exc}")

    assert not missing, "Missing or broken critical imports:\n" + "\n".join(missing)
