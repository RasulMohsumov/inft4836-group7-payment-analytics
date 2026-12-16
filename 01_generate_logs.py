import csv
import glob
import json
import os
import random

SEED = 42
SAMPLE_EVERY_N = 63  # ~100k rows spread across all 744 hourly steps
os.makedirs("data", exist_ok=True)

# Auto-detect the PaySim CSV in the current folder
csv_files = [f for f in glob.glob("*.csv") if not f.startswith("paysim_")]
if not csv_files:
    raise FileNotFoundError("Put the unzipped PaySim CSV in this folder first!")
INPUT_CSV = csv_files[0]
print(f"Reading PaySim from: {INPUT_CSV}")

rng = random.Random(SEED)

ENDPOINTS = {
    "TRANSFER": "/api/v1/transfer",
    "CASH_OUT": "/api/v1/cashout",
    "PAYMENT": "/api/v1/payment",
    "CASH_IN": "/api/v1/cashin",
    "DEBIT": "/api/v1/debit",
}

ERROR_TYPES = [
    ("GATEWAY_TIMEOUT", 504, "Upstream gateway timed out after 3000ms"),
    ("DB_CONN_ERR", 500, "Database connection pool exhausted"),
    ("AUTH_TOKEN_EXPIRED", 401, "Session token validation failed"),
    ("RATE_LIMIT_EXCEEDED", 429, "Too many requests from client IP"),
]

total_rows = 0
sampled_rows = 0

with open(INPUT_CSV, "r", encoding="utf-8") as fin, \
        open("data/paysim_with_id.csv", "w", newline="", encoding="utf-8") as fout_csv, \
        open("data/gateway_events.jsonl", "w", encoding="utf-8") as fout_json, \
        open("data/service_errors.log", "w", encoding="utf-8") as fout_log:

    reader = csv.DictReader(fin)
    fieldnames = ["tx_id"] + list(reader.fieldnames)
    writer = csv.DictWriter(fout_csv, fieldnames=fieldnames)
    writer.writeheader()

    for idx, row in enumerate(reader):
        total_rows += 1
        tx_id = f"TX_{idx:07d}"
        row["tx_id"] = tx_id
        writer.writerow(row)

        if idx % SAMPLE_EVERY_N == 0:
            sampled_rows += 1
            step = int(row["step"])
            tx_type = row["type"]
            endpoint = ENDPOINTS.get(tx_type, "/api/v1/other")

            # Simulate higher error rate on /transfer and /cashout during peak steps
            base_fail_prob = 0.14 if tx_type in ("TRANSFER", "CASH_OUT") else 0.05
            if step % 24 in (18, 19, 20):  # simulated peak hours
                base_fail_prob += 0.08

            is_error = rng.random() < base_fail_prob
            if is_error:
                err_code, http_status, err_msg = rng.choice(ERROR_TYPES)
                latency_ms = round(rng.uniform(450, 3200), 2)
                log_line = (
                    f"ERROR [step={step}] tx_id={tx_id} endpoint={endpoint} "
                    f"code={err_code} status={http_status} msg=\"{err_msg}\"\n"
                )
            else:
                err_code = "NONE"
                http_status = 200
                latency_ms = round(rng.lognormvariate(4.2, 0.45), 2)
                log_line = (
                    f"INFO [step={step}] tx_id={tx_id} endpoint={endpoint} "
                    f"code=NONE status=200 msg=\"Transaction processed\"\n"
                )

            event = {
                "tx_id": tx_id,
                "step": step,
                "endpoint": endpoint,
                "http_status": http_status,
                "latency_ms": latency_ms,
                "true_error_code": err_code,
            }
            fout_json.write(json.dumps(event) + "\n")
            fout_log.write(log_line)

print(f"Done! Total PaySim rows: {total_rows:,} | Generated log/JSON sample: {sampled_rows:,}")