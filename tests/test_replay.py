import json
import unittest
from pathlib import Path
from unittest.mock import patch
from replay import replay


class ExportAudit(unittest.TestCase):
    @patch("builtins.print")
    def test_reference_replay(self, _):
        for name in ("optdigits", "semeion"):
            report = json.loads(Path(f"evidence/{name}.json").read_bytes())
            data = json.loads(Path(f"data/{name}.json").read_bytes())
            replay(report, data)

    @patch("builtins.print")
    def test_reject_mutations(self, _):
        r = json.loads(Path("evidence/semeion.json").read_bytes())
        data = json.loads(Path("data/semeion.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "Manifest mismatch"):
            replay(r, data | {"name": "renamed"})
        r["models"]["centroid"]["predictions"][0] = -1
        with self.assertRaisesRegex(ValueError, "Mismatch in centroid predictions"):
            replay(r, data)
