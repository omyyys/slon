from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import bench
from uci import Engine


class BenchmarkTests(unittest.TestCase):
    def test_suite(self):
        cases = bench.positions(bench.HERE / "positions.txt")
        self.assertEqual(len(cases), 30)
        with Engine() as engine:
            for position in cases:
                result, elapsed = bench.search(engine, position, 2)
                self.assertEqual(result[2], 2)
                self.assertGreater(elapsed, 0)

            with self.assertRaisesRegex(ValueError, "illegal move"):
                bench.search(engine, "startpos moves e2e5", 2)

    def test_repeated_search(self):
        cases = {"startpos": "opening"}
        with Engine() as engine, redirect_stdout(io.StringIO()):
            results = bench.measure([engine], cases, 4, 2)

        with TemporaryDirectory() as folder:
            path = Path(folder) / "results.csv"
            bench.save(path, ["test"], cases, results)
            with path.open() as output:
                rows = list(csv.DictReader(output))
        self.assertEqual([row["round"] for row in rows], ["1", "2"])
        self.assertEqual(rows[0]["nodes"], rows[1]["nodes"])

    def test_comparison(self):
        cases = {"startpos": "opening"}
        before = {"startpos": (("e2e4", "cp 30", 4, 100), [1, 2, 20])}
        after = {"startpos": (("e2e4", "cp 30", 4, 100), [1, 1, 1])}
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(bench.report(cases, [before, after]), 0)
            self.assertIn("+100.0%", output.getvalue())
            after["startpos"] = (("e2e4", "cp 30", 4, 101), [1])
            self.assertEqual(bench.report(cases, [before, after]), 1)

    def test_unstable_search(self):
        engine = Mock()
        with patch("bench.search", side_effect=[None, (("a",), 1), (("b",), 1)]):
            with self.assertRaisesRegex(ValueError, "changed result"), redirect_stdout(io.StringIO()):
                bench.measure([engine], {"startpos": "opening"}, 4, 2)


if __name__ == "__main__":
    unittest.main()
