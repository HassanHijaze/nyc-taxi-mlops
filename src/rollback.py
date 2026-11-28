import argparse
import sys

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.train import (
    COLOR,
    MODEL_NAME,
    YEAR,
    build_reference,
    download_data,
    get_production_version,
    load_data,
    preprocess,
    setup_tracking,
    split,
)

REFERENCE_PATH = "data/reference.parquet"


def main():
    parser = argparse.ArgumentParser(
        description="Move the production alias back to an earlier model version."
    )
    parser.add_argument("--version", type=int, required=True, help="model version")
    args = parser.parse_args()

    setup_tracking()
    client = MlflowClient()

    try:
        mv = client.get_model_version(MODEL_NAME, str(args.version))
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        sys.exit(f"Version {args.version} of {MODEL_NAME} does not exist.")

    month = client.get_run(mv.run_id).data.tags.get("month")
    if month is None:
        sys.exit(
            f"Version {args.version} has no 'month' tag; "
            "cannot rebuild the reference data."
        )
    month = int(month)

    # Rebuild the same test set the version was evaluated on, before changing anything
    df = preprocess(load_data(download_data(YEAR, month, COLOR)))
    _, X_test, _, _ = split(df)
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{args.version}")
    reference = build_reference(model, X_test)

    previous = get_production_version(client)
    client.set_registered_model_alias(MODEL_NAME, "production", str(args.version))
    reference.to_parquet(REFERENCE_PATH)

    source = "no production model" if previous is None else f"version {previous}"
    print(
        f"Rolled back production from {source} to version {args.version} "
        f"(trained on {YEAR}-{month:02d})"
    )
    print(f"Rebuilt {REFERENCE_PATH}")
    print("Now run: docker compose up -d --force-recreate api evidently")


if __name__ == "__main__":
    main()
