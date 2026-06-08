# MLOps Batch Signal Job

Minimal Python batch job for a rolling-mean trading signal pipeline.

## What It Does

- Loads deterministic run settings from `config.yaml`
- Reads OHLCV data from `data.csv`
- Computes a rolling mean over `close`
- Generates `signal = 1` when `close > rolling_mean`, else `0`
- Excludes the first `window - 1` rows from signal computation because their rolling mean is undefined
- Writes machine-readable metrics to `metrics.json`
- Writes detailed logs to `run.log`

## Local Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the job:

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

The final metrics JSON is printed to stdout and also written to `metrics.json`.

## Docker Run

Build:

```bash
docker build -t mlops-task .
```

Run:

```bash
docker run --rm mlops-task
```

The container includes `data.csv` and `config.yaml`, writes `metrics.json` and `run.log`, and prints the final metrics JSON to stdout.

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 62,
  "seed": 42,
  "status": "success"
}
```

## Error Handling

The job writes `metrics.json` even when validation fails. Error metrics use this structure:

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```
