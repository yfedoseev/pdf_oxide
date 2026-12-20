"""The speed-claim gate's threshold and README logic, without either library.

python3 -m unittest scripts/test_check_speed_claim.py
"""

import importlib.util
import json
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("check_speed_claim", HERE / "check_speed_claim.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class Threshold(unittest.TestCase):
    def test_a_median_at_the_floor_meets_the_claim(self):
        measured, floor, met = gate.verdict([0.85, 0.85, 0.85], 1.0, 0.15)
        self.assertAlmostEqual(floor, 0.85)
        self.assertTrue(met)

    def test_a_median_below_the_floor_does_not(self):
        _, _, met = gate.verdict([0.9, 1.0, 4.0], 5.0, 0.15)
        self.assertFalse(met, "a 1.0x median does not support a 5x claim")

    def test_no_measurement_never_meets_a_claim(self):
        measured, _, met = gate.verdict([], 1.0, 0.15)
        self.assertIsNone(measured)
        self.assertFalse(met)


class ColdTime(unittest.TestCase):
    def test_non_utf8_output_does_not_crash_the_measurement(self):
        bad = "import sys; sys.stdout.buffer.write(b'\\xa3 junk\\n0.5\\n')"
        real_run = gate.subprocess.run

        def run(cmd, **kw):
            return real_run([cmd[0], "-I", "-c", bad], **kw)

        gate.subprocess.run = run
        try:
            self.assertEqual(gate.cold_time("pdf_oxide", "x.pdf"), 0.5)
        finally:
            gate.subprocess.run = real_run


class Readme(unittest.TestCase):
    def test_a_claim_the_readme_no_longer_quotes_fails(self):
        claims = json.loads((HERE.parent / "benchmarks" / "speed_claims.json").read_text())
        self.assertEqual(
            gate.readme_failures(claims, "nothing about speed"),
            [
                f"{c['id']}: README.md no longer says {c['readme']!r}; update the claims file with it"
                for c in claims["claims"]
            ],
        )
        quoted = " ".join(c["readme"] for c in claims["claims"])
        self.assertEqual(gate.readme_failures(claims, quoted), [])


class UnlistedClaims(unittest.TestCase):
    def test_a_ratio_the_readme_states_without_a_claim_fails(self):
        claims = {"claims": [{"id": "x", "readme": "2× faster than PyMuPDF there"}]}
        self.assertEqual(gate.unlisted_ratios(claims, "It is 2× faster than PyMuPDF there."), [])
        self.assertEqual(
            gate.unlisted_ratios(
                claims, "It is 2× faster than PyMuPDF there, and 9× faster than PyMuPDF here."
            ),
            ["9× faster than PyMuPDF"],
        )


if __name__ == "__main__":
    unittest.main()
