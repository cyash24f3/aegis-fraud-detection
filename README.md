# Aegis · Transaction fraud risk

A transaction arrives through Redpanda or HTTP. FastAPI builds strictly causal point-in-time multi-horizon (1h / 24h / 7d / 30d) and cross-entity behavioral features, estimates calibrated fraud probability with XGBoost, returns an approve or review recommendation with exact TreeSHAP drivers, and tracks realized precision/recall over time as delayed chargebacks arrive via `/api/feedback`. No payment is executed.

[Live dashboard](https://cyash24f3-aegis.onrender.com) · [Delayed-label backtest](https://cyash24f3-aegis.onrender.com/#models) · [Realized feedback monitor](https://cyash24f3-aegis.onrender.com/#monitoring) · [API docs](https://cyash24f3-aegis.onrender.com/docs) · [CI](https://github.com/cyash24f3/aegis-fraud-detection/actions/workflows/ci.yml)

![Aegis interactive replay dashboard, TreeSHAP explanation drawer, delayed-label backtest, and realized feedback monitor](docs/aegis-replay-shap.gif)

*Interactive replay stepping through 7 days of transactions with a 5% review budget, opening a flagged transaction's TreeSHAP drivers and delayed chargeback outcome, followed by delayed-label backtests and realized precision/recall monitoring ([static high-res screenshot](docs/aegis-dashboard.png)).*

## Highlights

- **Multi-horizon & cross-entity behavioral features (zero leakage):** Upgraded the deployed online schema from 24 to **52 strictly causal features** (7d/30d entity velocity & spend ratios, burstiness, exact-amount repetition across cards, distinct billing addresses/email domains per card, and distinct cards per address / `(address, email_domain)`), with 100% SQL online/offline parity. On the 88,581-row chronological holdout (IEEE-CIS), holdout **PR-AUC rose from 0.1564 to 0.2556 (+63.4%)**, ROC-AUC from **0.7898 to 0.8134**, Brier score improved from **0.03164 to 0.02965**, and total cost dropped from **206,040 to 188,140**.
- **Delayed-label backtesting (7d / 14d / 30d rolling + 0–90d chargeback maturity study):** Simulates realistic 30–90 day chargeback arrival delays on IEEE-CIS. Demonstrates both walk-forward daily review queues (Precision@5% rises from **19.98% to 30.66%** at 14d delay and **20.46% to 29.09%** at 30d delay) and why naive right-censored training collapses calibration to **0.02×** at 60–90d delay while maturity-aware gap training maintains **1.07–1.15×** calibration and saves **>100,000** in holdout cost.
- **Delayed ground-truth feedback API (`/api/feedback`):** Ingests single or batched delayed outcomes (`chargeback`, `analyst_review`, `customer_dispute`, `cleared`) with idempotency, conflict/override protection, and timestamp causality checks; computes realized precision, recall, FPR, cost, arrival-delay cohorts, and daily realized calibration via `GET /api/feedback/metrics` and Prometheus gauges.
- **Production MLOps stack:** Redpanda at-least-once consumer + dead-letter queue (`transactions.dlq`), PostgreSQL transaction-scoped advisory locks, Redis caching with graceful fallback, native TreeSHAP, MLflow tracking, Evidently drift detection, Prometheus/Grafana, AWS CloudFormation, fault-injection tests, and verified Redpanda load/stress benchmarks.

![Aegis real-time fraud risk overview dashboard](docs/aegis-overview.png)

## Render demo

Choose **Start replay** on Overview. Set the speed from 1 to 100 transactions per second, drag the timeline or pause on a spike. Selecting a chart interval or opening an explanation pauses playback. Change **Review target** to see how validation-selected review budgets affect the chart, ledger, details and preview decisions in this browser. Open any flagged row to inspect its **TreeSHAP prediction drivers** and record a simulated delayed chargeback or analyst clearance live. Exit replay to restore the original policy.

![Aegis transaction details with TreeSHAP prediction drivers](docs/aegis-shap.png)

[Deploy to Render](https://render.com/deploy?repo=https://github.com/cyash24f3/aegis-fraud-detection) uses [render.yaml](render.yaml) to create a single free Docker web service in Singapore. For private repositories, give the [Render GitHub app](https://github.com/apps/render/installations/new) access to the repository first. To update an existing service, deploy the new commit from its dashboard.

The image includes the exported 52-feature XGBoost model, calibration parameters, evaluation metrics, delayed-label backtest reports, and an Evidently drift report. The Docker build generates 7,086 synthetic transactions and 3,115 simulated delayed outcomes once. **Score transaction** computes a live score and TreeSHAP explanation without saving the submission, and **Ingest outcome** previews delayed-label metric updates in memory without mutating the immutable ledger. For streaming, persistent scoring, durable feedback, and live monitoring, use the local stack below.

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

On a clean checkout this retrieves and verifies the labeled CSV, trains all configurations locally, activates the winning eligible model, builds the CPU serving image and seeds an empty PostgreSQL database. Training needs several GB of free memory. Allow space for a 652 MiB CSV, packages and Docker images. Existing active versions and nonempty databases are reused. Run `make data` if restoring a trained bundle without its CSV.

- [Dashboard](http://localhost:8000) — choose a time window, switch between transaction count, volume and flagged events, then select a chart interval to filter the ledger. Select **Review** to examine flagged payments and open a row for its TreeSHAP drivers and delayed outcome controls.
- [Models](http://localhost:8000/#models) — inspect daily review queues across 7d / 14d / 30d label delays, the 0–90 day chargeback maturity study, review capacity curves, model comparisons, and calibration.
- [Monitoring](http://localhost:8000/#monitoring) — inspect realized precision/recall over time from `/api/feedback/metrics`, arrival-delay cohorts, Redpanda load benchmarks, and Evidently feature drift.
- [FastAPI docs](http://localhost:8000/docs) and [Prometheus](http://localhost:9090) expose the contract and service metrics.
- [Grafana](http://localhost:3000/d/aegis/aegis-risk-service) uses `admin` and `localdemo` by default. Override `GRAFANA_PASSWORD` and `DB_PASSWORD` with alphanumeric values in `.env` before first start. Ports bind to loopback.
- Start the experiment UI with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001`. Open [MLflow](http://localhost:5001) and select `ieee-cis`.

Run `make stream` to send 100 events over about 25 seconds. The dashboard polls every five seconds. Replay mode with `--append` assigns fresh IDs and shifts event times after the latest event, preserving spacing. Plain replay preserves original IDs and timestamps for idempotency checks. The bulk seed uses the final seven days with 30 extra days of history for warmup.

`make stop` preserves Docker volumes. `make stack` rebuilds and starts without seeding. For a single-process SQLite demo, stop Compose and use `make local`.

## Dataset and experimental design

[IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) contains Vesta e-commerce transactions. The labeled `train_transaction.csv` has 590,540 rows and 20,663 frauds (3.50%). The competition test file has no public labels. Review the [competition terms](https://www.kaggle.com/competitions/ieee-fraud-detection/rules) before using or sharing the data or derived artifacts. The downloader uses a [pinned public mirror](https://huggingface.co/datasets/aliceczr/ieee-fraud-detection/tree/c908df307713c748cc348e3049369f16333e2b5c) and verifies SHA-256. Raw data, database files and model bundles are excluded from source control.

Polars reads an explicit allowlist and sorts by `TransactionDT`, then `TransactionID`. Opaque precomputed aggregates (`C*`, `D*`, `M*`, `V*`) and device-linkage tables remain strictly excluded. Every deployed feature is computed causally from strictly prior events (`s < t`, excluding ties) with exact parity between offline training (`fraud.features.matrix`) and online SQL queries (`fraud.store.Store`):

- **Base (18):** amount, cents fraction, cyclical hour (`sin`/`cos`), card type, address missing flag, email category/mismatch, card network, product code.
- **24-hour entity history (6):** 1h/24h counts, 24h spend, recency (`gap_minutes`), amount ratio vs 24h mean, exact amount repeats on `entity` (`card1-card2-addr1`).
- **Multi-horizon 7d / 30d entity history (10):** 7d/30d counts and spend, 30d amount ratio, 24h-vs-30d burstiness ratio, 30d gap hours, 7d/30d `(entity, amount)` repetition, and entity share of 7d exact-amount volume.
- **Cross-entity signals (18):** 24h/7d/30d exact-amount velocity, recency, and distinct cards sharing that exact amount; 7d/30d card velocity (`card1-card2`), recency, distinct billing addresses, distinct email domains, and distinct products per card; distinct cards per billing address (7d/30d), address card density, distinct cards per `(address, email_domain)` (7d/30d), and email-domain card density.

| Chronological window | Events | Fraud | Use |
|---|---:|---:|---|
| First 65% | 383,851 | 13,126 | Fit classifiers and train the PyTorch autoencoder on legitimate events |
| Next 10% | 59,054 | 2,437 | Fit a sigmoid calibrator per model |
| Next 10% | 59,054 | 2,017 | Compare models and choose cost thresholds |
| Final 15% | 88,581 | 3,083 | Report chronological holdout performance |

## Recorded results

[Evaluation JSON](reports/evaluation.json) includes cutoffs, confusion matrices, ten-bin calibration curves, costs and data digest. PR-AUC is reported as average precision. The positive prevalence on the holdout was 3.48%.

| Model | Features | Val AP | Holdout PR-AUC | ROC-AUC | Recall | FPR | Brier | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost (52f)** | **52** | **.2460** | **.2556** | **.8134** | **64.61%** | **18.49%** | **.02965** | **188,140** |
| LightGBM (52f) | 52 | .2461 | .2255 | .8111 | 68.41% | 22.05% | .03074 | 191,645 |
| Random Forest (52f) | 52 | .2423 | .2277 | .8002 | 63.02% | 18.96% | .03103 | 195,065 |
| XGBoost (24h baseline) | 24 | .1898 | .1564 | .7898 | 60.75% | 19.89% | .03164 | 206,040 |
| LightGBM (24h baseline) | 24 | .1868 | .1553 | .7937 | 64.26% | 21.09% | .03170 | 200,340 |
| XGBoost without history | 18 | .1705 | .1515 | .7693 | 53.03% | 16.16% | .03163 | 213,890 |
| Autoencoder | 52 | .0499 | .0412 | .5706 | 12.36% | 9.13% | .04678 | 309,220 |

Validation cost selection (`--objective cost`) chose **XGBoost (52f)** (validation cost `125,880` vs `125,945` for LightGBM) with a cost-optimal cutoff of **4.9157%** at 5 units per false alarm and 100 per missed fraud. Adding the 28 multi-horizon and cross-entity features lifted holdout PR-AUC by **+63.4% relative** (`0.1564` → `0.2556`) and reduced holdout cost by **17,900** while catching 119 more frauds with 1,200 fewer false alarms. Because the 28 additional features were engineered after evaluating the 24-feature baseline on this split, the multi-fold walk-forward backtests below (passing all 5/5 folds at 7d/14d and 3/3 folds at 30d) serve as the primary out-of-sample validation.

The [SHAP summary](reports/shap.png) confirms that cross-entity and multi-horizon signals (`card_distinct_addrs_30d`, `addr_distinct_cards_7d`, `amount_distinct_cards_24h`, `amount_gap_hours`, `email_card_density_7d`, `addr_email_distinct_cards_30d`) are among the strongest global drivers. Training asserts exact numerical parity between native XGBoost TreeSHAP and `shap.TreeExplainer`.

## Delayed-label backtesting & 30–90 day chargeback maturity

Real fraud chargebacks arrive 30–90 days after authorization. Aegis evaluates delayed labels two ways:

### 1. Chargeback maturity delay study (0–90 days)

Run `make maturity` to reproduce [reports/maturity.json](reports/maturity.json). Deploying on Day 152 and evaluating on the 88,581-row chronological holdout (3,083 frauds), we compare **maturity-aware gap training** (excluding the immature `[deploy − delay, deploy)` window) against **naive right-censored training** (training up to `deploy` where in-flight chargebacks still appear as `isFraud = 0`):

| Chargeback delay | Naive censored frauds | Mature PR-AUC | Naive PR-AUC | Mature cal. ratio | Naive cal. ratio | Mature cost | Naive cost |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 days | 0 (0.0%) | .1920 | .1920 | 1.21× | 1.21× | 184,595 | 184,595 |
| 14 days | 706 (5.5%) | .2283 | .1920 | 1.23× | 0.56× | 184,875 | 203,400 |
| 30 days | 1,593 (12.4%) | .2269 | .2261 | 1.23× | 0.15× | 189,710 | 289,660 |
| 60 days | 3,627 (28.2%) | .2261 | .2000 | 1.07× | 0.02× | 194,300 | 308,100 |
| 90 days | 5,713 (44.5%) | .2233 | .1846 | 1.15× | 0.02× | 201,830 | 308,300 |

Calibration ratio is `mean(predicted_risk) / actual_fraud_rate` (1.00× is unbiased). Under a 60–90 day chargeback window, naive retraining silently underestimates fraud probability by ~50× (`0.02×` calibration ratio) and misses virtually every fraud at the operating threshold, whereas maturity-aware gap training stays calibrated (`1.07–1.15×`) and saves **>106,000** in holdout cost.

### 2. Walk-forward daily review queues (7d / 14d / 30d label delay)

Run `make backtest` to reproduce [reports/rolling-7d.json](reports/rolling-7d.json), [reports/rolling.json](reports/rolling.json) (14d), and [reports/rolling-30d.json](reports/rolling-30d.json) (30d). Every fold trains on 60 mature days, calibrates on 10 mature days, waits the full label delay before 14 test days, and enforces identical daily top-K review limits (5% budget shown below):

| Delay | Folds (Rows) | 24h baseline (24f) P@5% / AP | 7d/30d + cross-entity (52f) P@5% / AP | + Delayed outcomes (61f) P@5% / AP | Gate |
|---:|---|---:|---:|---:|---|
| 7 days | 5 × 14d (206,284) | 20.48% / .1529 | 26.16% / .2738 | **31.60% / .3480** | Passed (5/5) |
| 14 days | 5 × 14d (206,284) | 19.98% / .1543 | 25.82% / .2600 | **30.66% / .3359** | Passed (5/5) |
| 30 days | 3 × 14d (121,164) | 20.46% / .1646 | 25.81% / .2652 | **29.09% / .3013** | Passed (3/3) |

Scheduled batch retraining (`make retrain`, `make queue`, `make watch-ranker`) enforces the multi-fold promotion gate, verifies model checksum & numerical reproduction before atomic promotion, and supports one-command rollback (`python -m fraud.retrain rollback`).

## Delayed-label feedback API

Ingest delayed ground-truth outcomes as chargebacks or analyst decisions arrive, and query realized precision/recall over time:

```sh
# 1. Score a transaction
curl -s http://localhost:8000/api/score -H 'Content-Type: application/json' -d '{
  "id":"example-001", "entity":"demo-card", "card":"card-001", "address":"315",
  "email_domain":"gmail.com", "ts":15811500, "amount":125.50,
  "network":"visa", "credit":true, "product":"W",
  "address_missing":false, "email":"gmail", "mismatch":false
}'

# 2. Record a delayed chargeback arriving 45 days later
curl -s http://localhost:8000/api/feedback -H 'Content-Type: application/json' -d '{
  "id":"example-001", "fraud":true, "reported_ts":19699500, "source":"chargeback"
}'

# 3. Query realized precision, recall, calibration, and arrival-delay cohorts over time
curl -s http://localhost:8000/api/feedback/metrics
```

- `POST /api/feedback` (single) and `POST /api/feedback/batch` (up to 500 items) validate that the transaction exists (`404`), that `reported_ts >= tx.ts` (`422`), are idempotent on identical repeats, and return `409` on conflicting outcomes unless `override: true` (e.g., upgrading an earlier analyst clearance to a later confirmed chargeback).
- `GET /api/transactions/{id}` automatically attaches any recorded `feedback` outcome alongside the immutable decision and TreeSHAP contributions.
- `GET /api/feedback/metrics` returns overall realized precision, recall, FPR, cost, predicted vs realized fraud rate, median/p95 arrival delay in days, breakdown by source and arrival cohort (`0-7d`, `7-30d`, `30-60d`, `60-90d+`), and a daily time series.
- Prometheus exports `risk_feedback_total`, `risk_realized_precision`, `risk_realized_recall`, and `risk_feedback_median_delay_days`.

## Scoring, reliability and observability

- **Redpanda streaming:** Uses `entity` as the message key. The consumer commits offsets only after a durable score or acknowledged write to `transactions.dlq` for rejected payloads. Transient errors exit so Compose restarts and replays safely. Local Redpanda benchmarks (`make load-test`, `make stress-test`) measured **80.0 tx/s** at **16.4 ms p95** producer-to-commit latency (`reports/stream-load.json`) and **239.3 tx/s** sustained under 240 tx/s stress (`reports/stream-stress.json`).
- **PostgreSQL & Redis:** PostgreSQL is authoritative. SQLAlchemy acquires transaction-scoped advisory locks for ID and entity, reads strictly prior 30-day multi-horizon and cross-entity windows via indexed SQL aggregations, and inserts one immutable decision. Duplicate IDs return the original result; changed payloads and late events for the same entity return HTTP 409. Redis caches committed responses for an hour and degrades cleanly to SQL if unavailable.
- **Evidently drift & Grafana:** Evidently compares the latest 5,000 52-feature vectors against the training reference sample every minute using Jensen–Shannon distance (threshold 0.10). Grafana displays decision rate, p95 latency, drift share, and realized feedback metrics.

## Automated verification

GitHub Actions runs the frontend tests and production build plus backend lint, tests, and Compose validation on pushes to `main` and pull requests. Run `make test` for local checks and `make integration` for Docker fault-injection tests (pausing Redis mid-request, injecting HTTP 503 after PostgreSQL commit to verify exactly-once consumer replay and DLQ routing, and running live Redpanda stream load).

## Reproduction, promotion and rollback

```sh
make setup
make test
OMP_NUM_THREADS=1 MPLBACKEND=Agg uv run python -m fraud.train --objective cost --fp 5 --fn 100 --activate
make maturity
make backtest
uv run python -m fraud.registry
uv run python -m fraud.registry VERSION
```

## AWS evaluation host

[CloudFormation](deployment/aws.yaml) and [the deployment script](deployment/deploy.sh) provision one billable Ubuntu EC2 instance, an encrypted root volume, a private release bucket and a Session Manager role with no inbound public ports. Run only when authorized to create AWS resources:

```sh
VPC_ID=vpc-... SUBNET_ID=subnet-... ./deployment/deploy.sh
```
