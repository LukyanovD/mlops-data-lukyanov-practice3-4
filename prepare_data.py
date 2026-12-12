import argparse
from pathlib import Path

from sklearn.datasets import load_iris, load_wine


DATA_DIR = Path("data")


def main():
    parser = argparse.ArgumentParser(description="Prepare CSVs for practice 3")
    parser.add_argument("mode", choices=["base", "wine", "iris_features"])
    args = parser.parse_args()

    if args.mode == "wine":
        frame = load_wine(as_frame=True).frame
        output_path = DATA_DIR / "wine.csv"
    else:
        frame = load_iris(as_frame=True).frame
        output_path = DATA_DIR / "iris.csv"

    frame = frame.sort_values(list(frame.columns), kind="stable")

    if args.mode == "iris_features":
        frame["sepal_area"] = (
            frame["sepal length (cm)"] * frame["sepal width (cm)"]
        )
        frame["petal_area"] = (
            frame["petal length (cm)"] * frame["petal width (cm)"]
        )

    DATA_DIR.mkdir(exist_ok=True)
    frame.to_csv(output_path, index=False, lineterminator="\n")
    print(f"Saved {output_path.as_posix()} ({len(frame)} rows)")


if __name__ == "__main__":
    main()