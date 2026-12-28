# Data provenance

Both transformed files retain [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Keep credits, license links and changes with copies. No endorsement implied.

* [UCI 80](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) · E. Alpaydin & C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49). Official train and test order preserved, 4×4 block counts mapped from 0–16 to 0–255 with nearest-even rounding.
* [UCI 178](https://archive.ics.uci.edu/dataset/178/semeion+handwritten+digit) · Tattile, Mairano (Brescia), Italy and Semeion Research Center, Rome, Italy (1998), [Semeion Handwritten Digit](https://doi.org/10.24432/C5SC8V). One-hot labels decoded in 0–9 order. Binary pixels mapped to 0 and 255. NumPy PCG64 seed 178 selects round(n/5) test rows per digit from a permutation in ascending class order. Order within each split follows the source. No writer IDs, so this measures within-collection recognition.

Optional rebuild from the project root, with pinned NumPy installed. The converter verifies both archive SHA-256 digests before reading named members.

```sh
curl -fLsS https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip -o /tmp/opt.zip
curl -fLsS https://archive.ics.uci.edu/static/public/178/semeion+handwritten+digit.zip -o /tmp/sem.zip
python prepare.py /tmp/opt.zip /tmp/sem.zip
(cd data && sha256sum -c SHA256SUMS)
```
