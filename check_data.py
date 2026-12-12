import argparse
import hashlib
from math import isclose
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_iris, load_wine


DATA_DIR = Path("data")
EXPECTED_FILES = {
    "base": {"iris.csv"},
    "wine": {"iris.csv", "wine.csv"},
    "iris_features": {"iris.csv"},
    "merged": {"iris.csv", "wine.csv"},
}
AREA_COLUMNS = {
    "sepal_area": ("sepal length (cm)", "sepal width (cm)"),
    "petal_area": ("petal length (cm)", "petal width (cm)"),
}


def check_csv(path, expected_rows, expected_columns, has_areas):
    frame = pd.read_csv(path)

    if any(column.startswith("Unnamed:") for column in frame.columns):
        raise SystemExit(f"{path}: unexpected index column")
    if len(frame) != expected_rows:
        raise SystemExit(f"{path}: expected {expected_rows} rows, got {len(frame)}")
    if list(frame.columns) != expected_columns:
        raise SystemExit(f"{path}: unexpected columns or column order")

    if has_areas:
        for area, (length, width) in AREA_COLUMNS.items():
            expected_values = frame[length] * frame[width]
            matches = all(
                isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
                for actual, expected in zip(frame[area], expected_values, strict=True)
            )
            if not matches:
                raise SystemExit(f"{path}: incorrect values in {area}")

    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"File: {path.as_posix()}")
    print(f"SHA-256: {sha256}")
    print(f"Shape: {frame.shape[0]} rows, {frame.shape[1]} columns")
    print(f"Columns: {', '.join(frame.columns)}")
    print(f"Missing values: {int(frame.isna().sum().sum())}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Check CSVs for practice 3")
    parser.add_argument("mode", choices=EXPECTED_FILES)
    args = parser.parse_args()

    expected_files = EXPECTED_FILES[args.mode]
    actual_files = {path.name for path in DATA_DIR.glob("*.csv")}
    if actual_files != expected_files:
        raise SystemExit(
            f"Expected CSVs: {sorted(expected_files)}. Found: {sorted(actual_files)}"
        )

    iris = load_iris(as_frame=True).frame
    has_areas = args.mode in {"iris_features", "merged"}
    iris_columns = list(iris.columns)
    if has_areas:
        iris_columns.extend(AREA_COLUMNS)
    check_csv(DATA_DIR / "iris.csv", len(iris), iris_columns, has_areas)

    if "wine.csv" in expected_files:
        wine = load_wine(as_frame=True).frame
        check_csv(DATA_DIR / "wine.csv", len(wine), list(wine.columns), False)


if __name__ == "__main__":
    main()