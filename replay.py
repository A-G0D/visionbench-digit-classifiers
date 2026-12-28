"""Replay a dashboard export and compare the deterministic parts of the evaluation."""
import argparse
import json
from pathlib import Path
import sqlite3

import engine
import numpy as np
from datasets import parse, validate, require


def replay(report, manifest):
    cfg = engine.settings(report["config"])
    meta, _ = validate(manifest)
    require(meta == report["dataset"] and meta["id"] == cfg["dataset"], "Manifest mismatch.")
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE cache(id PRIMARY KEY, digest, body)")
        candidate = engine.execute(db, meta, manifest, cfg, lambda *_: None, lambda: None)
    exact_runtime = candidate["runtime"] == report["runtime"]
    for field in ("selection", "expected", "train_ids", "thresholds", "ink"):
        require(candidate[field] == report[field], f"Mismatch in {field}.")
    require(set(candidate["models"]) == set(report["models"]), "Method mismatch.")
    fingerprints = True
    for key, model in candidate["models"].items():
        stored = report["models"][key]
        for field in ("predictions", "accuracy", "errors", "confusion", "slices", "recall"):
            require(model[field] == stored[field], f"Mismatch in {key} {field}.")
        timing = stored["timing"]
        samples = timing["raw_ns"]
        require(len(samples) == timing["samples"] == meta["test"] * cfg["passes"], "Missing timings.")
        require([timing["p50"],timing["p95"]] == (np.percentile(samples,[50,95])/1000).tolist(),
                "Stored percentiles disagree with timing trace.")
        if stored["model"] != model["model"] or stored["weights"] != model["weights"]:
            fingerprints = False
        print(f'{key:10} {model["accuracy"]:.2%} · median {model["timing"]["p50"]:.2f} µs · {model["model"]}')
    require(fingerprints or not exact_runtime, "Model fingerprint mismatch on matching runtime.")
    print("Predictions, metrics, slices and stored timing summaries verified.")
    print("Model fingerprints match." if fingerprints else "Runtime differs. Model fingerprints differ.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("report", type=Path)
    cli.add_argument("manifest", type=Path)
    args = cli.parse_args()
    replay(json.loads(args.report.read_bytes()), parse(args.manifest.read_bytes()))
