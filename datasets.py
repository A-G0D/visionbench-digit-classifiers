"""Portable grayscale manifests. No path resolution, archive extraction or remote fetch on import."""
from hashlib import sha256
import json
import re

LIMIT = 5_000_000
LICENSES = {"CC-BY-4.0", "CC0-1.0"}
FIELDS = {"schema", "name", "source", "credit", "license", "split", "side", "train", "test"}


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def fingerprint(blob):
    return sha256(blob).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse(raw):
    require(len(raw) <= LIMIT, "File exceeds 5 MB.")
    try:
        obj = json.loads(raw.decode("utf8"))
    except (ValueError, RecursionError):
        raise ValueError("Expected a UTF-8 JSON document.") from None
    require(isinstance(obj, dict), "Expected a JSON object.")
    return obj


def validate(m):
    require(set(m) == FIELDS and m.get("schema") == "vb-1", "Expected a complete vb-1 manifest.")
    for key, length in (("name", 48), ("credit", 450), ("source", 300), ("split", 220)):
        v = m[key]
        require(type(v) is str and 0 < len(v) <= length and v.isprintable() and v.strip() == v,
                f"Invalid {key}. Supply 1–{length} printable characters.")
    require(type(m["license"]) is str and m["license"] in LICENSES, "Use CC-BY-4.0 or CC0-1.0.")
    side = m["side"]
    require(type(side) is int and side in (8, 16), "Images must be 8×8 or 16×16.")
    seen, labels = set(), []
    for split, limit in (("train", 5000), ("test", 2000)):
        rows = m[split]
        require(type(rows) is list and 2 <= len(rows) <= limit, f"Expected 2–{limit} {split} rows.")
        classes = set()
        for i, row in enumerate(rows):
            where = f"{split} row {i}"
            require(type(row) is list and len(row) == 2, f"Invalid pair at {where}.")
            y, value = row
            require(type(y) is int and 0 <= y <= 9, f"Expected digit 0–9 at {where}.")
            require(type(value) is str and len(value) == side*side*2 and re.fullmatch('[a-f0-9]+', value),
                    f"Invalid lowercase hex pixels at {where}.")
            require(value not in seen, f"Duplicate image at {where}. Check for split leakage.")
            seen.add(value)
            classes.add(y)
        labels.append(classes)
    require(labels[0] == labels[1] and len(labels[0]) >= 2, "Both splits must contain the same two or more classes.")
    body = encode(m)
    require(len(body) <= LIMIT, "Canonical manifest exceeds 5 MB.")
    meta = {key: m[key] for key in FIELDS - {"train", "test"}}
    meta.update(id=fingerprint(body), train=len(m["train"]), test=len(m["test"]), classes=sorted(labels[0]))
    return meta, body
