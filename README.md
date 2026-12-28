# Visionbench

A single-user CPU benchmark for small grayscale digit classifiers. Run experiments, compare accuracy with per-image latency, drill into mistakes and reproduce an export in a fresh process. Two UCI datasets ship with the project. The application uses NumPy, Python's standard library and browser-native JavaScript. All evaluation runs locally.

## Run in the cloud workspace

Tested on Linux with CPython 3.12.14 and NumPy 2.3.5. The worker uses POSIX file locking. From the extracted project root, install the dependency if needed and start the server.

```sh
python -m pip install -r requirements.txt
python server.py
```

Open **http://127.0.0.1:8765** in the same environment. An empty database triggers one real Optdigits run. Use `--empty` to skip that run, `--port 8766` to choose a different port, or `--state /tmp/my-lab` to isolate data. The server binds only to loopback. Use a trusted, private workspace. This service has no authentication, quota management or public deployment safeguards.

### Try a controlled experiment

1. Open **New experiment**. Choose Semeion and all methods. Set training to 50%, seed to 101 and timing passes to 3. The seed selects training rows within each label. At 100% the seed has no effect. Both datasets keep their held-out rows fixed.
2. Click **Run experiment**. Open a nonzero orange confusion cell. Select an image to see how the three classifiers handled it. Clear the cell and compare errors by label or ink density. The inspector and matrix use the selected model.
3. Choose **Export JSON**. Expand **Run details & fingerprints** to download the matching dataset manifest. Click **Rerun** to reuse the configuration. A default cached repeat with all methods should show eight hits and three fresh timing stages. **Edit as new run** can force recomputation.
4. In **Datasets**, import a manifest. Validation runs before the configuration dialog opens. Importing an identical file is idempotent. To create a distinct valid example from the included data, run the snippet below and upload the resulting file.

```sh
python - <<'PY'
import json
from pathlib import Path
m = json.loads(Path("data/optdigits.json").read_bytes())
m["name"] = "Optdigits 600"
m["split"] += " · first 600 training images"
m["train"] = m["train"][:600]
Path("/tmp/opt600.json").write_text(json.dumps(m))
PY
```

### Replay an export

```sh
python replay.py evidence/optdigits.json data/optdigits.json
python replay.py evidence/semeion.json data/semeion.json
```

Substitute the downloaded report and manifest paths in that order. Replay builds a new in-memory cache, checks the dataset identity, compares the training IDs, target labels, predictions, metrics, slices and model digests, and recalculates stored timing percentiles. New timings vary. A runtime change can alter floating-point weights and fingerprints. Replay flags that case and still requires matching predictions and metrics.

## Recorded results

These two [raw reports](evidence/) came from the live API on a shared AMD EPYC 9V74 Linux cloud CPU, x86-64, scipy-openblas 0.3.30, one requested BLAS thread. Each uses the full training split, seed 42 and three complete timing passes. Rounding is for display only.

| Dataset | Method | Accuracy | Errors | Median µs | p95 µs | Parameter bytes |
|---|---|---:|---:|---:|---:|---:|
| Optdigits | Centroid | 89.37% | 191/1,797 | 4.87 | 7.53 | 5,280 |
| Optdigits | 1-NN | 97.89% | 38/1,797 | 41.72 | 120.40 | 2,018,544 |
| Optdigits | HOG + ridge | 96.61% | 61/1,797 | 71.83 | 296.93 | 26,080 |
| Semeion | Centroid | 81.50% | 59/319 | 5.42 | 13.07 | 20,640 |
| Semeion | 1-NN | 89.66% | 33/319 | 39.81 | 119.70 | 2,629,536 |
| Semeion | HOG + ridge | 94.36% | 18/319 | 85.41 | 272.71 | 26,080 |

On Optdigits, 1-NN reduced errors substantially at the cost of storing the training set. Eight of its 38 errors were eights read as ones. HOG + ridge used about 1.3% of the 1-NN parameter bytes there, though extracting gradients increased latency. Semeion reversed their accuracy ordering. Its 319-image test sample is small and may share writers with training. Avoid pooling these results or generalizing them to camera images.

## Protocol and primary methods

* **Nearest centroid** is the baseline. Normalize bytes by 255, flatten, average training vectors per label and choose the nearest mean under squared Euclidean distance.
* **1-nearest neighbor** stores the training matrix, labels and squared norms. It scores every reference by its squared norm minus twice the query dot product. The query norm cancels. Exact score ties go to the first reference in source order. See [Cover & Hart, 1967](https://isl.stanford.edu/~cover/papers/transIT/0021cove.pdf).
* **HOG + ridge** uses a small-image adaptation of [Dalal & Triggs, 2005](https://people.eecs.berkeley.edu/~efros/courses/AP06/Papers/dalal-cvpr-05.pdf). Finite differences yield unsigned orientations with linear interpolation between nine bins. A 4×4 cell grid uses hard spatial assignment. Nine overlapping 2×2-cell blocks receive L2 normalization, producing 324 features. Solve centered least squares for one-hot targets with a fixed identity penalty and unpenalized intercept. Pick the largest score. See [Hoerl & Kennard, 1970](https://doi.org/10.1080/00401706.1970.10488634) for the ridge estimator. These choices are fixed, with no hyperparameter search.
* **Evaluation** counts correct predictions and averages per-class recall equally. Confusion rows are actual digits and columns are predictions, indexed from 0 to 9. Ink groups split the image-wide mean byte at training tertiles, assigning equal values to the upper group. Empty groups have zero support. Slices overlap across label and ink group. Inspection of test errors can bias further model selection. Use new untouched data for a subsequent confirmatory claim.
* **Timing** uses a monotonic nanosecond counter around extraction plus prediction for one in-memory image, after up to 16 warmup calls. The order follows the manifest. All timed outputs must match evaluation. The reported percentiles pool all calls for each method. Disk reads, fitting, metrics and HTTP are excluded. Python overhead, scheduling and contention remain. Methods run sequentially in configuration order. These measurements describe one host and do not establish statistical significance.

## Manifests and persistence

See [dataset credits, CC BY 4.0 licenses and archive verification](data/README.md). A vb-1 document has exactly these fields.

| Field | Accepted value |
|---|---|
| schema | `vb-1` |
| name, source, credit, split | Printable strings up to 48, 300, 450 and 220 characters respectively. Record provenance, changes and the actual holdout policy. |
| license | `CC-BY-4.0` or `CC0-1.0`. Use public data you have permission to process. The application checks the declaration only. |
| side | 8 or 16 |
| train, test | Ordered arrays of pairs `[digit, hex]`, at most 5,000 train and 2,000 test. Labels are integers 0–9. Lowercase hex encodes one grayscale byte per pixel in row-major order, bright ink on dark background. |

The upload and canonical JSON must each fit in 5,000,000 bytes. Both splits must cover the same two or more classes. Exact duplicate images anywhere are rejected. The validator cannot detect related images, writer overlap or incorrect labels. Row IDs are zero-based within the split. Every dataset is identified by SHA-256 of compact, key-sorted ASCII-escaped JSON, including attribution, row order and split.

* `engine.py` extracts stateless features by split. Fitting sees only selected training rows. Feature matrices are shared by the two pixel methods. The selection digest covers the sorted little-endian int64 training indices. Each model ID hashes the method specification, runtime and SHA-256 of the fitted NumPy archive. The runtime includes a digest of engine and dataset code. Batch inputs, feature digests, method, selection and model IDs enter the relevant cache keys. Parameters stay in SQLite. Exports contain hashes and per-image results.
* `jobs.py` owns one worker, an in-memory queue and a SQLite WAL database in `.state/`. Each stage atomically stores a checksummed NumPy archive. Reads disallow pickle and rebuild damaged entries. Evaluation caches predictions. Metrics and fresh timing are recomputed. Budget disk for new datasets, subsets and runs. State persists until the operator removes it.
* Stop with Ctrl+C. Canceling is cooperative between batches or stages. A running linear solve must finish first. Queued work can be canceled immediately. On restart, unfinished runs become interrupted. Resume starts a new attempt on the same run, reusing verified checkpoints with the original cache policy. An explicit fresh run recomputes every stage on resume. Failed runs keep their error and configuration. Fix the cause before resuming. Completed results are immutable.
* `server.py` exposes GET `/api/state`, `/api/datasets/{sha256}` and `/api/runs/{id}`. POST JSON with header `X-Benchmark: 1` to `/api/datasets` for a manifest, `/api/runs` for the exact report config or `/api/runs/{id}/cancel` and `/api/runs/{id}/resume` with an empty object. Poll state until complete, then download the report. The server serves only named assets and data. It never fetches a source URL provided in an uploaded manifest.

## Test

```sh
(cd data && sha256sum -c SHA256SUMS)
python -m unittest discover -s tests -v
python -m pip install -r requirements-browser.txt
python tests/browser.py
```

The browser test uses Chromium on PATH or an existing Playwright Chromium install. It starts a real loopback server in temporary storage and covers diagnostics, downloads, malformed and valid imports, four viewport widths, cache reuse, cancellation, process termination, restart, resume and history. The unit suite exercises failure injection, cache corruption, selection, leakage, replay and report mutations. No runtime network downloads are required once dependencies are present.
