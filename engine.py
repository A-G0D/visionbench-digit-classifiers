"""Single-sample vision benchmark and content-addressed stage cache."""
import os
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import io
from pathlib import Path
import platform
import time
import numpy as np
from datasets import encode, fingerprint, require

METHODS = {
    "centroid": {"name": "Nearest centroid", "feature": "pixels", "rule": "Euclidean class mean"},
    "neighbor": {"name": "1-nearest neighbor", "feature": "pixels", "rule": "Euclidean, first tie"},
    "ridge": {"name": "HOG + ridge", "feature": "hog", "rule": "Centered one-hot ridge, λ = 1"},
}
BLAS = np.__config__.show(mode="dicts").get("Build Dependencies", {}).get("blas", {})
ENV = dict(blas={key: BLAS.get(key, "unknown") for key in ("name", "version")},
           python=platform.python_version(), numpy=np.__version__, machine=platform.machine(),
           os=platform.system(), threads=1,
           engine=fingerprint(Path(__file__).read_bytes() + Path(__file__).with_name('datasets.py').read_bytes()))


def settings(d):
    require(set(d) == {"dataset", "methods", "seed", "percent", "passes", "fresh"}, "Missing or unknown run options.")
    require(type(d["dataset"]) is str, "Invalid dataset.")
    methods = d["methods"]
    require(type(methods) is list and 1 <= len(methods) <= len(METHODS)
            and all(type(v) is str and v in METHODS for v in methods) and len(set(methods)) == len(methods),
            "Choose one or more distinct methods.")
    for key, lo, hi in (("seed", 0, 999999), ("percent", 1, 100), ("passes", 1, 10)):
        require(type(d[key]) is int and lo <= d[key] <= hi, f"{key} must be an integer from {lo} to {hi}.")
    require(type(d["fresh"]) is bool, "Invalid cache policy.")
    return d


def unpack(rows, side):
    image = np.frombuffer(b"".join(bytes.fromhex(p[1]) for p in rows), dtype="u1")
    return image.reshape(-1, side, side), np.array([p[0] for p in rows], dtype="<i8")


def subset(y, percent, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for c in np.unique(y):
        ids = np.flatnonzero(y == c)
        selected.extend(rng.permutation(ids)[:max(1, round(len(ids)*percent/100))])
    return np.array(sorted(selected), dtype="<i8")


def features(images, kind):
    """Vectorize over samples. HOG uses four cells along each axis and 9 unsigned bins."""
    n, h, w = images.shape
    x = images.astype("f8") / 255
    if kind == "pixels":
        return x.reshape(n, -1)
    gy, gx = np.gradient(x, axis=(1, 2))
    angle = np.arctan2(gy, gx) * (9 / np.pi) % 9
    low = angle.astype(int)
    weight = angle - low
    yy, xx = np.indices((h, w))
    cell = (yy * 4 // h) * 4 + (xx * 4 // w)
    offset = (cell + np.arange(n)[:, None, None]*16) * 9
    magnitude = np.hypot(gx, gy)

    def vote(bin_id, fraction):
        return np.bincount((offset + bin_id % 9).ravel(), (magnitude * fraction).ravel(), minlength=n*144)

    hist = (vote(low, 1-weight) + vote(low+1, weight)).reshape(n, 4, 4, 9)
    blocks = np.lib.stride_tricks.sliding_window_view(hist, (2, 2), axis=(1, 2)).reshape(n, 9, 36)
    blocks /= np.sqrt((blocks**2).sum(2, keepdims=True) + 1e-10)
    return blocks.reshape(n, -1)


def fit(method, x, y):
    classes = np.unique(y)
    if method == "ridge":
        mean = x.mean(0)
        z = x - mean
        target = (classes == y[:, None]).astype("f8")
        bias = target.mean(0)
        w = np.linalg.solve(z.T @ z + np.eye(x.shape[1]), z.T @ (target - bias))
        return dict(labels=classes, w=w, b=bias - mean @ w)
    if method == "centroid":
        x = np.stack([x[y == c].mean(0) for c in classes])
        y = classes
    return dict(labels=y, refs=x, norms=(x*x).sum(1))


def predict(model, row):
    if "w" in model:
        i = np.argmax(row @ model["w"] + model["b"])
    else:
        i = np.argmin(model["norms"] - 2*(model["refs"] @ row))
    return int(model["labels"][i])


def measure(model, kind, images, truth, passes, check):
    def infer(i):
        return predict(model, features(images[i:i+1], kind)[0])
    for i in range(min(16, len(images))):
        infer(i)
    times = []
    for rep in range(passes):
        for i in range(len(images)):
            if i % 64 == 0:
                check()
            start = time.perf_counter_ns()
            out = infer(i)
            times.append(time.perf_counter_ns() - start)
            require(out == truth[i], "Live inference disagrees with the evaluation. Retry a fresh run.")
    p50, p95 = np.percentile(times, (50, 95)) / 1000
    return {"p50": float(p50), "p95": float(p95), "samples": len(times), "unit": "µs", "raw_ns": times}


def metrics(y, predicted, ink):
    classes = np.unique(y)
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (y, predicted), 1)
    ok = y == predicted
    slices = []
    for label in classes:
        mask = y == label
        slices.append(dict(label=str(label), count=int(mask.sum()), errors=int((mask & ~ok).sum())))
    macro = np.mean([1 - s["errors"]/s["count"] for s in slices])
    for name, mask in (("Light", ink == 0), ("Medium", ink == 1), ("Heavy", ink == 2)):
        slices.append(dict(label=name, count=int(mask.sum()), errors=int((mask & ~ok).sum())))
    return dict(accuracy=float(ok.mean()), recall=float(macro), errors=int((~ok).sum()),
                confusion=cm.tolist(), slices=slices, predictions=predicted.tolist())


def packed(arrays):
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


class Stages:
    def __init__(self, db, fresh, progress, check, total):
        self.db, self.fresh = db, fresh
        self.progress, self.check, self.total = progress, check, total
        self.log = []

    def begin(self, title):
        self.check()
        self.progress(title, len(self.log), self.total)
        return time.perf_counter()

    def end(self, title, started, status, **details):
        self.log.append(dict(stage=title, status=status, ms=round((time.perf_counter()-started)*1000, 3), **details))
        self.check()

    def cache(self, title, key, compute):
        start = self.begin(title)
        key = fingerprint(encode([ENV, key]))
        row = None if self.fresh else self.db.execute("SELECT digest,body FROM cache WHERE id=?", (key,)).fetchone()
        if row and fingerprint(row[1]) == row[0]:
            digest, body = row
            with np.load(io.BytesIO(body), allow_pickle=False) as arrays:
                result = dict(arrays)
            status = "hit"
        else:
            result = compute()
            body = packed(result)
            digest = fingerprint(body)
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO cache VALUES(?,?,?)", (key, digest, body))
            status = "repaired" if row else "computed"
        self.end(title, start, status, key=key, sha256=digest)
        return result, digest


def execute(db, meta, data, cfg, progress, check):
    train, y = unpack(data["train"], data["side"])
    test, expected = unpack(data["test"], data["side"])
    selected = subset(y, cfg["percent"], cfg["seed"])
    selection = fingerprint(selected.tobytes())
    thresholds = np.quantile(train[selected].mean((1, 2)), [1/3, 2/3])
    ink = np.digitize(test.mean((1, 2)), thresholds)
    kinds = list(dict.fromkeys(METHODS[m]["feature"] for m in cfg["methods"]))
    stages = Stages(db, cfg["fresh"], progress, check, len(kinds) + 3*len(cfg["methods"]))
    outputs = {}
    matrices = {}

    def extract(kind):
        def chunks(images):
            for i in range(0, len(images), 128):
                check()
                yield features(images[i:i+128], kind)
        return dict(train=np.vstack(list(chunks(train))), test=np.vstack(list(chunks(test))))

    for method in cfg["methods"]:
        spec = METHODS[method]
        kind, name = spec["feature"], spec["name"]
        if kind not in matrices:
            matrices[kind] = stages.cache("Extract · " + kind, ["extract", meta["id"], kind], lambda: extract(kind))
        matrix, feature_id = matrices[kind]
        model, digest = stages.cache("Fit · " + name, ["fit", meta["id"], feature_id, selection, method],
                                     lambda: fit(method, matrix["train"][selected], y[selected]))
        model_id = fingerprint(encode([spec, ENV, digest]))

        def evaluate():
            predictions = []
            for i, row in enumerate(matrix["test"]):
                if i % 64 == 0:
                    check()
                predictions.append(predict(model, row))
            return {"predicted": np.array(predictions)}

        ev, _ = stages.cache("Evaluate · " + name, ["evaluate", meta["id"], feature_id, model_id], evaluate)
        report = metrics(expected, ev["predicted"], ink)
        title = "Time · " + name
        start = stages.begin(title)
        timing = measure(model, kind, test, ev["predicted"], cfg["passes"], check)
        stages.end(title, start, "measured")
        outputs[method] = dict(**report, timing=timing, model=model_id, weights=digest, spec=spec,
                               dimensions=matrix["test"].shape[1], bytes=sum(a.nbytes for a in model.values()))
    return dict(schema="report-1", dataset=meta, runtime=ENV, config=cfg, train_ids=selected.tolist(),
                selection=selection, expected=expected.tolist(), ink=ink.tolist(), thresholds=thresholds.tolist(),
                models=outputs, stages=stages.log)
