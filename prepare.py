"""Regenerate compact vb-1 files from pinned archives downloaded from UCI."""
from pathlib import Path
import sys
import io
import zipfile
import numpy as np
from datasets import validate, fingerprint, require

OUT = Path(__file__).parent / "data"


def pack(x, y):
    return [[int(label), row.tobytes().hex()] for row, label in zip(x, y, strict=True)]


def save(filename, **fields):
    fields["credit"] += " https://creativecommons.org/licenses/by/4.0/"
    meta, body = validate(dict(schema="vb-1", license="CC-BY-4.0", **fields))
    print(filename, meta["id"], meta["train"], meta["test"])
    (OUT / (filename + ".json")).write_bytes(body)


def archive(path, digest):
    blob = Path(path).read_bytes()
    require(fingerprint(blob) == digest, "UCI archive digest mismatch. Review source before rebuilding.")
    return zipfile.ZipFile(io.BytesIO(blob))


def optical(file):
    with archive(file, "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0") as z:
        def rows(member):
            a = np.loadtxt(z.open(member), delimiter=",", dtype=int)
            require(a.shape[1] == 65 and np.all((0 <= a) & (a <= 16)), "Unexpected Optdigits values")
            return pack(np.rint(a[:, :-1] * 255 / 16).astype("u1"), a[:, -1])

        save("optdigits", name="Optdigits", side=8, train=rows("optdigits.tra"), test=rows("optdigits.tes"),
             split="Official writer split · 30 train writers, 13 unseen test writers",
             credit="E. Alpaydin & C. Kaynak (1998). Optical Recognition of Handwritten Digits. UCI. Counts scaled to bytes.",
             source="https://doi.org/10.24432/C50P49")


def semeion(file):
    with archive(file, "6fb091394714cddda5751d4e1c2781ab094e7cf15de07917fb40e581f19efc75") as z:
        a = np.loadtxt(z.open("semeion.data"))
    require(a.shape == (1593, 266) and np.all((a == 0) | (a == 1)) and
            np.all(a[:, 256:].sum(1) == 1), "Unexpected Semeion values")
    y = a[:, 256:].argmax(1)
    x = (255 * a[:, :256]).astype("u1")
    rng = np.random.default_rng(178)
    hold = np.zeros(len(y), dtype=bool)
    for c in range(10):
        indices = rng.permutation(np.flatnonzero(y == c))
        hold[indices[:round(len(indices) / 5)]] = True
    save("semeion", name="Semeion", side=16, train=pack(x[~hold], y[~hold]), test=pack(x[hold], y[hold]),
         split="Stratified 80/20 · seed 178 · writers may overlap",
         credit="Tattile & Semeion Research Center (Rome), Semeion Handwritten Digit (1998). UCI. Binary to bytes, labels decoded, split added.",
         source="https://doi.org/10.24432/C5SC8V")


if __name__ == "__main__":
    optical(sys.argv[1])
    semeion(sys.argv[2])
