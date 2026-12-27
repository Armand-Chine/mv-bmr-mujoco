"""Offline checks for the archived interception study. No simulator is required."""

import unittest
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import analyze


ROOT = Path(__file__).resolve().parent


class InterceptionTest(unittest.TestCase):
    data = ROOT / "early.csv"

    def test_means_and_plot_are_current(self):
        groups = analyze.load(self.data)
        means = {name: mean(values.values()) for name, values in groups.items()}
        self.assertAlmostEqual(means["Racket only"], 147.39, places=2)
        self.assertAlmostEqual(means["Shuttle + racket"], 31.61, places=2)
        figure = self.data.with_name("inputs.svg").read_text(encoding="utf-8")
        self.assertEqual(analyze.chart(means), figure)

    def test_partial_sweeps_are_rejected(self):
        rows = self.data.read_text(encoding="utf-8").splitlines()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "partial.csv"
            path.write_text("\n".join(rows[:-1]), encoding="utf-8")
            with self.assertRaises(ValueError):
                analyze.load(path)


if __name__ == "__main__":
    unittest.main()
