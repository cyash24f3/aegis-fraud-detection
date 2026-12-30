# Aegis · Transaction fraud risk

A transaction arrives through Redpanda or HTTP. FastAPI builds point-in-time features, estimates fraud probability, returns an approve or review recommendation and stores its explanation. The React dashboard shows the resulting ledger, risk distribution, model comparisons and drift. No payment is executed.

## Render demo

[Deploy to Render](https://render.com/deploy?repo=https://github.com/cyash24f3/aegis-fraud-detection) uses [render.yaml](render.yaml) to create a single free Docker web service in Singapore. For private repositories, give the [Render GitHub app](https://github.com/apps/render/installations/new) access to the repository first. To update an existing service, deploy the new commit from its dashboard.

The image includes an exported XGBoost model, calibration parameters, evaluation metrics and an Evidently report. The Docker build generates 7,043 synthetic transactions and scores them once. The dashboard reads this fixed ledger. **Score transaction** computes a new score and TreeSHAP explanation without saving the submission. Use fictional inputs only. The model comparison reflects the real holdout set, while the drift report compares the synthetic sample with the training reference. For streaming, persistent scoring and live monitoring, use the local stack below.

To test the same image locally, run these commands and open [the demo](http://localhost:18072). The [health endpoint](http://localhost:18072/api/health) returns the packaged model version.

```sh
docker build -t aegis-render -f deployment/render/Dockerfile .
docker run --rm --memory=512m -p 127.0.0.1:18072:10000 aegis-render
```

To refresh the public model, activate a trained XGBoost version locally and run `OMP_NUM_THREADS=1 uv run python -m fraud.demo export`. Review and commit the updated model and both JSON files in `deployment/render` together. Rebuild the image to regenerate the synthetic ledger.

## Run locally

Use Python 3.12 with uv, Docker Compose v2+, curl and Make. On macOS install libomp for the training libraries. Native frontend development and tests use Node 24. The Docker build includes Node. Run from the repository root.

```sh
make demo
```

On a clean checkout this retrieves and verifies the labeled CSV, trains six configurations locally, activates the winning eligible model, builds the CPU serving image and seeds an empty PostgreSQL database. Training needs several GB of free memory. Allow space for a 652 MiB CSV, packages and Docker images. Existing active versions and nonempty databases are reused. Run `make data` if restoring a trained bundle without its CSV.

- [Dashboard](http://localhost:8000) — choose a time window, switch between transaction count, volume and flagged events, then select a chart interval to filter the ledger. Select **Review** to examine flagged payments and open a row for its TreeSHAP drivers. Try **Score transaction** twice using the same entity key to build history.
- [FastAPI docs](http://localhost:8000/docs) and [Prometheus](http://localhost:9090) expose the contract and service metrics.
- [Grafana](http://localhost:3000/d/aegis/aegis-risk-service) uses admin and localdemo by default. Override GRAFANA_PASSWORD and DB_PASSWORD with alphanumeric values in .env before first start. Ports bind to loopback.
- Start the experiment UI with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001`. Open [MLflow](http://localhost:5001) and select ieee-cis.

Run `make stream` to send 100 events over about 25 seconds. The dashboard polls every five seconds. Replay mode with --append assigns fresh IDs and shifts event times after the latest event, preserving spacing. This deliberately reuses example transactions. Plain replay preserves original IDs and timestamps for idempotency checks. The bulk seed uses the final seven days with an extra day of history for warmup. It bypasses HTTP, so it does not contribute to Prometheus decision counters.

`make stop` preserves Docker volumes. `make stack` rebuilds and starts without seeding. For a single-process SQLite demo, stop Compose and use `make local`. SQLite serializes writes in one process. Keep separate databases for replay and real integrations.

## Dataset and experimental design

[IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) contains Vesta e-commerce transactions. The labeled train_transaction.csv has 590,540 rows and 20,663 frauds (3.50%). The competition test file has no public labels. Review the [competition terms](https://www.kaggle.com/competitions/ieee-fraud-detection/rules) before using or sharing the data or derived artifacts. The downloader uses a [pinned public mirror](https://huggingface.co/datasets/aliceczr/ieee-fraud-detection/tree/c908df307713c748cc348e3049369f16333e2b5c) and verifies SHA-256. You can place the original CSV at `data/train_transaction.csv` first. Raw data, database files and model bundles are excluded from source control.

Polars reads an explicit allowlist and sorts by TransactionDT, then TransactionID. Times are relative seconds. Day and time displays are offsets from the dataset origin. USD is a display assumption. The card1, card2 and addr1 tuple is a proxy that may merge or split people. Its value is never a model input. Only provide pseudonymous keys.

| Chronological window | Events | Fraud | Use |
|---|---:|---:|---|
| First 65% | 383,851 | 13,126 | Fit classifiers and train the PyTorch autoencoder on legitimate events |
| Next 10% | 59,054 | 2,437 | Fit a sigmoid calibrator per model |
| Next 10% | 59,054 | 2,017 | Compare average precision and choose cost thresholds |
| Final 15% | 88,581 | 3,083 | Report holdout performance |

Tied timestamps stay in the same window. One shared feature transform uses events in [t − 24h, t) for each proxy. It measures one-hour and daily counts, spending, recency, amount relative to the prior mean and repeated amounts. Earlier unlabeled history carries across windows. IDs, outcomes and opaque precomputed aggregates are excluded. The autoencoder scaler sees legitimate training rows only. Pandas stores a training reference sample for drift. This retrospective experiment assumes labels are mature at fit time. Chargeback arrival times are unavailable, so a production backtest must include label delay.

## Recorded results

[Evaluation JSON](reports/evaluation.json) includes cutoffs, confusion matrices, ten-bin calibration curves, costs and data digest. PR-AUC is reported as average precision. The positive prevalence on the holdout was 3.48%.

| Model | PR-AUC | ROC-AUC | Recall | False-positive rate | Brier | Cost |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | .1564 | .7898 | 60.75% | 19.89% | .03164 | 206,040 |
| LightGBM | .1553 | .7937 | 64.26% | 21.09% | .03170 | 200,340 |
| Random Forest | .1460 | .7885 | 61.53% | 19.41% | .03223 | 201,575 |
| XGBoost without history | .1515 | .7693 | 53.03% | 16.16% | .03163 | 213,890 |
| LightGBM without history | .1574 | .7775 | 56.67% | 17.81% | .03151 | 209,730 |
| Autoencoder | .0449 | .6052 | 37.59% | 26.62% | .04894 | 306,190 |

The full-feature boosted trees support native TreeSHAP and are eligible for serving. XGBoost won on validation AP (.1898 versus .1868). The ablations show history improved ROC-AUC for both trees and had mixed effects on average precision. LightGBM achieved lower holdout cost. The selection rule stayed fixed.

The threshold scan handles tied scores and considers approving everything. With illustrative costs of 5 units per false alarm and 100 per missed fraud, the selected XGBoost cutoff was **5.2443%**. It flagged 18,881 payments including 1,873 frauds and missed 1,210. Roughly nine out of ten reviews were false alarms. Review capacity, actual fraud losses and delayed outcomes need validation before operational use. Dashboard risk bands use 2% and 10% for visualization independently of the decision cutoff.

The [SHAP summary](reports/shap.png) shows a 64-row holdout sample. Training checks native contributions against SHAP TreeExplainer and compares serving probabilities to offline predictions. Contributions add to the raw margin with the base value. A sigmoid calibration step maps that margin to probability. These associations do not establish causation.

## Scoring, reliability and observability

```sh
curl -s http://localhost:8000/api/score -H 'Content-Type: application/json' -d '{
  "id":"example-001", "entity":"demo-card", "ts":15811500,
  "amount":125.50, "network":"visa", "credit":true, "product":"W",
  "address_missing":false, "email":"gmail", "mismatch":false
}'
```

- Redpanda uses the entity as the message key. The consumer commits after a successful score or acknowledged write to transactions.dlq for rejected payloads. Transient errors stop the process for Compose to restart and retry. The demo broker has one partition and one replica.
- PostgreSQL is authoritative. SQLAlchemy acquires transaction-scoped advisory locks for the ID and entity, reads prior events and inserts one immutable decision. Duplicate IDs return the original result. Changed payloads and late events for the same entity return HTTP 409. Redis caches committed responses for an hour. An unavailable cache falls back to SQL. Flush the dedicated cache when restoring a database backup.
- Evidently compares the latest 5,000 feature vectors with a fixed training sample every minute, starting at 200 events. The threshold is 0.10 Jensen–Shannon distance. Inspect drift together with sample size and time coverage. It cannot establish model degradation without labels.
- Grafana shows the rate of new decisions, p95 service time, fraction of drifting features and age of the last successful check. Service time includes database and cache operations. Empty rate panels need fresh traffic.

## Reproduction, promotion and rollback

```sh
make setup
make test
OMP_NUM_THREADS=1 MPLBACKEND=Agg uv run python -m fraud.train --fp 5 --fn 100
uv run python -m fraud.registry
uv run python -m fraud.registry VERSION
```

Replace VERSION with an ID from the list. Training writes a new directory and refreshes the evaluation JSON. Use --activate for immediate promotion. Without it the active version is unchanged. The registry checks the release and atomically replaces the active pointer. Run the same command with the previous version to roll back. The API reloads on its next model lookup. Existing scores retain their original version and threshold. Load only trusted joblib bundles. The MLflow tracking URI defaults to local SQLite and can be overridden with MLFLOW_TRACKING_URI.

[Benchmark JSON](reports/benchmark.json) records 1,000 sequential calls after ten warmups on Apple Silicon. The native model with TreeSHAP measured 962 predictions/s and 1.24 ms p95. The local FastAPI process using Dockerized PostgreSQL and Redis measured 195 requests/s and 8.33 ms p95 for new entities. The HTTP test includes request construction, loopback transport and durable writes. It excludes Kafka, repeated-entity contention and network distance. Measure again under the intended workload to estimate capacity.

```sh
OMP_NUM_THREADS=1 uv run python -m fraud.benchmark
# The HTTP mode inserts real rows. Point it at a disposable API instance.
OMP_NUM_THREADS=1 uv run python -m fraud.benchmark --url http://127.0.0.1:8766 --workers 1
```

## AWS evaluation host

[CloudFormation](deployment/aws.yaml) and [the deployment script](deployment/deploy.sh) provision one billable Ubuntu EC2 instance, an encrypted root volume, a private release bucket and a Session Manager role. This is a single-host evaluation setup. The API has no application authentication. Keep it isolated. Production work includes authenticated ingress, access controls, retention, managed backups, redundant services and a delayed-label feedback pipeline.

With AWS CLI credentials, the Session Manager plugin and an existing internet-routed public subnet, run the following only when authorized to create resources and transfer the trained bundle and reference sample. The release archive excludes raw CSVs. The remote ledger starts empty.

```sh
VPC_ID=vpc-... SUBNET_ID=subnet-... ./deployment/deploy.sh
```

Use the printed SSM forwarding command to access the dashboard. The host allows no inbound connections. To retire the environment, remove release.tar.gz from the bucket named by the Bucket stack output, then delete the aegis-risk stack. This deletes its local database volume. Preserve any required data first.
