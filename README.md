# CICIDS2017 Ranked-Attention Intrusion Detection MLOps

Implementation for Assignment 02 only; the research manuscript is deliberately not included.

## Data and reproducibility

- Primary dataset citation: I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,” ICISSP, 2018, pp. 108–116, https://doi.org/10.5220/0006639801080116.
- Primary source: Canadian Institute for Cybersecurity, https://www.unb.ca/cic/datasets/ids-2017.html
- Acquired from the public eight-CSV mirror: https://huggingface.co/datasets/c01dsnap/CIC-IDS2017 (publisher download form required registration).
- Original size and locally recorded SHA-256 are in `data/raw_manifest.json`. The original CSVs are not bundled because they total approximately 885 MB. No executable malware or packet payloads are used.
- All eight files, 2,830,743 rows, 15 classes. The original labels are retained; the Web Attack encoding is normalized.
- Explicitly exclude destination port and any identifier/IP/timestamp columns, convert numeric data, mark infinity as missing, and de-duplicate normalized feature rows before splitting. Remove all rows with conflicting labels for the same feature fingerprint. The float32 hash is an operational deduplication definition, not byte-identical original CSV comparison.
- Cleaned dataset: 2,199,163 flows (15 classes). Train: 1,539,414; validation: 329,874; test: 329,875. Stratification is seeded (42); one-record rounding is unavoidable. Test and validation retain naturally imbalanced classes.
- Train-only class-stratified ranking sample, nonconstant screening, mutual information ranking, near-redundancy screening (absolute correlation 0.995), top 16 features. Fit median imputation and signed-log mean/std using training data only; clip standardized values at +/-12. Save all transforms.
- This is a stratified flow-level split, not an unseen-day or unseen-network evaluation. Similar flows from one capture may still occur across partitions; cross-capture generalization remains future work. Rare classes have very few test examples, particularly Heartbleed and SQL Injection. Accuracy alone should not be treated as sufficient.

## Supplied architecture

`figures/supplied_architecture.pdf` is the user's reference. The model uses per-feature linear embeddings, a learned CLS token, two pre-norm transformer blocks, two attention heads, residual connections, and tanh gated linear units (GLU). Tokens are sorted by train-only feature importance. A feature attends to itself and higher-ranked features; the CLS token attends all features. The final CLS embedding is mapped to 15 logits. Feature count, hidden width and layer count are explicitly set in `params.yaml`. This is a concrete implementation of the diagram, not a claim of a novel published algorithm.

Models compared under the same preprocessing and focal-loss protocol:
1. ANN: two dense hidden layers.
2. Unmasked transformer: attention-mask ablation.
3. Ranked transformer: given architecture.

Training uses rotating capped per-class batches, class-weighted focal loss with gamma 2, AdamW, gradient clipping and fixed seeds. Every training record is exposed by the end of eight epochs; the best intermediate checkpoint may precede full coverage. Per-epoch validation uses a fixed class-stratified validation subset to reduce CPU cost; full natural-distribution validation selects the deployment champion by macro-F1. Fixed checkpoints are benchmarked on the whole test partition without test-driven selection.

## Installation and run

Python 3.12, CPU PyTorch 2.6.0+cpu. A complete run needs roughly 4–6 GB RAM plus disk space for raw data, DVC cache and processed arrays. Use a GPU-supported reimplementation only after confirming comparable settings.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
python -m pip install -r requirements.txt
# If unpacked without .git, initialize your own repo or clone git-history.bundle.
python -m src.acquire --download
python -m dvc add data/raw
python -m dvc repro --force
python -m pytest -q
python -m scripts.demo_monitor
python -m scripts.plots
python -m scripts.feature_analysis
python -m scripts.smoke_api
```

### Train immediately with the separately delivered processed split archive

Extract `CICIDS2017_Processed_70_15_15.zip` into the project root. It contains the exact disjoint training/validation/test arrays and train-fitted transform. Then run:

```bash
mkdir -p data/raw
cp data/raw_manifest.json data/raw/manifest.json
python -m scripts.relocate_tracking
python -m src.train
python -m src.evaluate
bash scripts/finalize.sh
```

This bypasses raw acquisition/preprocessing. To regenerate the splits, use the full raw-data/DVC route above instead.

Or place all eight original mirror CSVs in `data/raw/`, then run `python -m src.acquire` (exact known mirror file sizes checked). Existing runs/checkpoints/metrics and fitted preprocessor are included separately from regenerable input and split arrays. Do not use previously reported test results to tune future models; use a new external holdout or nested procedure.

## MLflow

The tracking SQLite database and run artifacts are included. If moved to a different path, run `python -m scripts.relocate_tracking` to adapt local artifact paths, then:

```bash
mlflow ui --backend-store-uri sqlite:///tracking.db --host 127.0.0.1 --port 5000
```

## Local deployment
```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000/docs. The default service uses the validation champion; to serve the supplied ranked-attention model explicitly, prefix the command with `CIC_MODEL=ranked`. The included monitoring reference is for the validation champion. The API requires the exact selected raw feature names from /schema, returns predicted class/confidence/hash, and accepts outcome feedback through /feedback. The local model is checked against its saved SHA-256. Treat outputs as decision-support, not autonomous blocking.

Docker definition (build and run on a host with Docker):
```bash
docker build -t cicids-ids .
docker run --rm -p 127.0.0.1:8000:8000 cicids-ids
```
The service is a local demonstration, not a hardened production security service. Add authentication, access controls, limits, durable logs and secure deployment controls before real release.

## Monitoring

`python -m scripts.demo_monitor` replays a random test subsample and a separately labeled simulated feature shift. The original labels are retained. PSI alerts and feedback-based degradation are heuristic demonstrations, not verified production observations. The selected model's release hash isolates predictions. No automatic retraining is performed.

## Git, DVC and CI/CD

- The original local Git history contains the full-data DVC pointer and two tagged sample-data versions (1,000 and 2,000 genuine flow rows) used exclusively for the versioning demonstration. Real local version restore logs are included in evidence/. The public repository publishes the implementation snapshot.
- DVC automates prepare/train/evaluate and a local remote is configured. To push to a different remote, set your own location; original data is regenerated by the acquisition script. The full DVC cache is bulky and not committed to GitHub. The separate implementation ZIP includes the tiny version-demo cache and original Git history.
- `.github/workflows/mlops.yml` runs automated tests on pushes to main and pull requests, and trains, tests both deployment releases, and packages the Docker image on main pushes or manual workflow dispatch. The image is delivered as an Actions artifact from this public repository, not a continuously running production service.
- The evidence files from local execution are explicitly labeled as local. The GitHub Actions tab provides independent remote execution status and downloadable release artifacts.

## Measured run and limitations

The plain ANN ranked highest on full validation, so it is the default deployment model. The provided semi-permeable-attention architecture was implemented, trained, evaluated and retained as a selectable release; it did not outperform the ANN in this run. See metrics/test_comparison.csv and metrics/ranked_test.json. All 15 classes are preserved, but the very rare classes have wide uncertainty. Further scientific work requires an external/capture-disjoint evaluation and model improvements validated without looking repeatedly at the test set.

The initial DVC training invocation completed all three neural runs, but a concurrent workspace lock check interfered with final stage bookkeeping. The existing measured outputs were committed with DVC, evaluation ran successfully, and a second DVC reproduction confirmed all stages were up to date. The logs are kept rather than hidden. Local API smoke tests passed for both model releases. An optional browser screenshot attempt failed because the Chromium executable was unavailable; real HTTP logs and MLflow metadata are included instead.

## Published pre-trained checkpoints

The `pretrained/` directory contains the three local measured model checkpoints, their registry, fitted preprocessing and monitoring metadata. To run the API without training again:

```bash
mkdir -p artifacts data/processed
cp pretrained/*.pt pretrained/model_registry.json pretrained/selected.json pretrained/monitor_reference.json artifacts/
cp pretrained/preprocessor.json data/processed/
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

The Actions workflow re-trains its own models, independently of these checkpoint files. The original local DVC sample snapshots can be regenerated from the first 1,000 records of the Monday and Tuesday CSV files; the public Git history records the v1 and v2 dataset pointers.
