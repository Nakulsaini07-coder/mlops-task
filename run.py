from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


REQUIRED_CONFIG_FIELDS = {"seed", "window", "version"}
REQUIRED_DATA_COLUMN = "close"


class JobValidationError(Exception):
    """Raised when input data or configuration is invalid."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a rolling-mean signal batch job.")
    parser.add_argument("--input", required=True, help="Path to input OHLCV CSV file.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument("--output", required=True, help="Path to output metrics JSON file.")
    parser.add_argument("--log-file", required=True, help="Path to log file.")
    return parser.parse_args()


def setup_logging(log_file: str) -> None:
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stderr),
        ],
        force=True,
    )


def load_config(config_path: str) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_file():
        raise JobValidationError(f"Config file not found: {config_path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        raise JobValidationError(f"Invalid YAML config: {exc}") from exc
    except OSError as exc:
        raise JobValidationError(f"Unable to read config file: {exc}") from exc

    if not isinstance(config, dict):
        raise JobValidationError("Invalid config structure: expected a YAML mapping.")

    missing_fields = REQUIRED_CONFIG_FIELDS - set(config)
    if missing_fields:
        missing = ", ".join(sorted(missing_fields))
        raise JobValidationError(f"Invalid config: missing required field(s): {missing}")

    seed = config["seed"]
    window = config["window"]
    version = config["version"]

    if not isinstance(seed, int) or isinstance(seed, bool):
        raise JobValidationError("Invalid config: seed must be an integer.")
    if not isinstance(window, int) or isinstance(window, bool) or window <= 0:
        raise JobValidationError("Invalid config: window must be a positive integer.")
    if not isinstance(version, str) or not version.strip():
        raise JobValidationError("Invalid config: version must be a non-empty string.")

    np.random.seed(seed)
    return {"seed": seed, "window": window, "version": version}


def load_dataset(input_path: str) -> pd.DataFrame:
    path = Path(input_path)
    if not path.is_file():
        raise JobValidationError(f"Input file not found: {input_path}")
    if path.stat().st_size == 0:
        raise JobValidationError("Input CSV is empty.")

    try:
        dataframe = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise JobValidationError("Input CSV is empty or has no columns.") from exc
    except pd.errors.ParserError as exc:
        raise JobValidationError(f"Invalid CSV format: {exc}") from exc
    except OSError as exc:
        raise JobValidationError(f"Unable to read input CSV: {exc}") from exc

    dataframe = normalize_quoted_csv_export(dataframe)
    if dataframe.empty:
        raise JobValidationError("Input CSV contains no rows.")
    if REQUIRED_DATA_COLUMN not in dataframe.columns:
        raise JobValidationError("Input CSV is missing required column: close")

    try:
        dataframe[REQUIRED_DATA_COLUMN] = pd.to_numeric(dataframe[REQUIRED_DATA_COLUMN])
    except (TypeError, ValueError) as exc:
        raise JobValidationError("Column 'close' must contain numeric values.") from exc

    if dataframe[REQUIRED_DATA_COLUMN].isna().any():
        raise JobValidationError("Column 'close' contains missing or non-numeric values.")

    return dataframe


def normalize_quoted_csv_export(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Support files where each CSV row was exported as one quoted string."""
    if len(dataframe.columns) != 1:
        return dataframe

    column_name = str(dataframe.columns[0])
    if "," not in column_name:
        return dataframe

    rows = [column_name, *dataframe.iloc[:, 0].astype(str).tolist()]
    parsed_rows = list(csv.reader(rows))
    if not parsed_rows or len(parsed_rows[0]) <= 1:
        return dataframe

    return pd.DataFrame(parsed_rows[1:], columns=parsed_rows[0])


def compute_signals(dataframe: pd.DataFrame, window: int) -> pd.Series:
    rolling_mean = dataframe[REQUIRED_DATA_COLUMN].rolling(window=window).mean()
    valid_rows = rolling_mean.notna()
    signals = (dataframe.loc[valid_rows, REQUIRED_DATA_COLUMN] > rolling_mean.loc[valid_rows]).astype(int)

    if signals.empty:
        raise JobValidationError(
            f"Not enough rows to compute rolling mean with window={window}."
        )

    return signals


def write_metrics(metrics: dict[str, Any], output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(output_path).open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
        file.write("\n")


def build_error_metrics(version: str, error_message: str) -> dict[str, Any]:
    return {
        "version": version,
        "status": "error",
        "error_message": error_message,
    }


def run_job(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    start_time = time.perf_counter()
    version = "unknown"

    logging.info("Job start")
    try:
        config = load_config(args.config)
        version = config["version"]
        logging.info(
            "Config loaded and validated: seed=%s window=%s version=%s",
            config["seed"],
            config["window"],
            config["version"],
        )

        dataframe = load_dataset(args.input)
        logging.info("Rows loaded: %s", len(dataframe))

        logging.info("Computing rolling mean with window=%s", config["window"])
        logging.info("Generating binary signal from close vs rolling mean")
        signals = compute_signals(dataframe, config["window"])

        latency_ms = int((time.perf_counter() - start_time) * 1000)
        metrics = {
            "version": config["version"],
            "rows_processed": int(len(dataframe)),
            "metric": "signal_rate",
            "value": round(float(signals.mean()), 4),
            "latency_ms": latency_ms,
            "seed": config["seed"],
            "status": "success",
        }
        logging.info("Metrics summary: %s", metrics)
        write_metrics(metrics, args.output)
        logging.info("Job end: status=success")
        return metrics, 0

    except Exception as exc:
        error_message = str(exc)
        metrics = build_error_metrics(version, error_message)
        try:
            write_metrics(metrics, args.output)
        except Exception:
            logging.exception("Failed to write error metrics")
        logging.exception("Job failed: %s", error_message)
        logging.info("Job end: status=error")
        return metrics, 1


def main() -> int:
    args = parse_args()
    setup_logging(args.log_file)
    metrics, exit_code = run_job(args)
    print(json.dumps(metrics, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
