"""bench/check_runs.py fails on a missing runner, key, Rust run or input, on
a count mismatch, past --max-ratio of Rust, and past the committed baseline's
ratio by more than the tolerance."""

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("check_runs", ROOT / "bench" / "check_runs.py")
check_runs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check_runs)


def run(language, scale=1.0, **over):
    r = {
        "language": language,
        "fixture": "dense.pdf",
        "textLen": 100,
        "wordCount": 10,
        "charCount": 50,
        "lineCount": 3,
        "tableCount": 1,
        "renderBytes": 1000,
        "extractWordsNs": int(1000 * scale),
        "extractCharsNs": int(2000 * scale),
        "extractLinesNs": int(3000 * scale),
        "extractTablesNs": int(4000 * scale),
        "renderPage0Ns": int(5000 * scale),
    }
    r.update(over)
    return r


def check(runs, *args, baseline=None):
    text = "".join(json.dumps(r) + "\n" for r in runs)
    argv = list(args)
    with tempfile.TemporaryDirectory() as d:
        if baseline is not None:
            path = Path(d) / "baseline.json"
            path.write_text(json.dumps(baseline))
            argv += ["--baseline", str(path)]
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = check_runs.main(argv, io.StringIO(text))
    return code, err.getvalue()


class CheckRunsTest(unittest.TestCase):
    def test_agreeing_runs_within_the_ratio_pass(self):
        code, _ = check([run("rust"), run("go", 1.5)], "--expect", "rust,go")
        self.assertEqual(code, 0)

    def test_no_input_fails(self):
        code, err = check([], "--expect", "rust")
        self.assertEqual(code, 1)
        self.assertIn("no runs", err)

    def test_a_missing_runner_fails(self):
        code, err = check([run("rust")], "--expect", "rust,go")
        self.assertEqual(code, 1)
        self.assertIn("go", err)

    def test_a_missing_rust_run_fails(self):
        code, err = check([run("go")], "--expect", "go")
        self.assertEqual(code, 1)
        self.assertIn("rust", err)

    def test_a_missing_timing_key_fails(self):
        r = run("go")
        del r["extractCharsNs"]
        code, err = check([run("rust"), r], "--expect", "rust,go")
        self.assertEqual(code, 1)
        self.assertIn("extractCharsNs", err)

    def test_a_render_may_be_missing_only_where_allowed(self):
        r = run("python")
        del r["renderPage0Ns"]
        del r["renderBytes"]
        code, _ = check([run("rust"), r], "--expect", "rust,python", "--no-render", "python")
        self.assertEqual(code, 0)
        code, err = check([run("rust"), r], "--expect", "rust,python")
        self.assertEqual(code, 1)
        self.assertIn("renderPage0Ns", err)

    def test_a_count_mismatch_fails(self):
        code, err = check([run("rust"), run("go", wordCount=9)], "--expect", "rust,go")
        self.assertEqual(code, 1)
        self.assertIn("wordCount", err)

    def test_past_the_max_ratio_fails(self):
        code, err = check([run("rust"), run("go", 5.0)], "--expect", "rust,go", "--max-ratio", "4")
        self.assertEqual(code, 1)
        self.assertIn("rust", err)

    def test_past_the_baseline_by_more_than_the_tolerance_fails(self):
        baseline = {
            "go": {
                "extractWordsNs": 1.2,
                "extractCharsNs": 1.2,
                "extractLinesNs": 1.2,
                "extractTablesNs": 1.2,
                "renderPage0Ns": 1.2,
            }
        }
        code, _ = check(
            [run("rust"), run("go", 1.5)],
            "--expect",
            "rust,go",
            "--tolerance",
            "0.5",
            baseline=baseline,
        )
        self.assertEqual(code, 0)
        code, err = check(
            [run("rust"), run("go", 2.0)],
            "--expect",
            "rust,go",
            "--tolerance",
            "0.5",
            baseline=baseline,
        )
        self.assertEqual(code, 1)
        self.assertIn("baseline", err)

    def test_writing_a_baseline_from_failing_runs_fails_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "baseline.json"
            text = json.dumps(run("rust")) + "\n" + json.dumps(run("go", wordCount=9)) + "\n"
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                code = check_runs.main(
                    ["--expect", "rust,go", "--write-baseline", str(out)], io.StringIO(text)
                )
            self.assertEqual(code, 1)
            self.assertIn("wordCount", err.getvalue())
            self.assertFalse(out.exists())

    def test_writing_a_baseline_from_agreeing_runs_writes_their_ratios(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "baseline.json"
            text = json.dumps(run("rust")) + "\n" + json.dumps(run("go", 1.5)) + "\n"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = check_runs.main(
                    ["--expect", "rust,go", "--write-baseline", str(out)], io.StringIO(text)
                )
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out.read_text())["go"]["extractWordsNs"], 1.5)

    def test_a_language_without_a_baseline_fails_when_one_is_given(self):
        code, err = check([run("rust"), run("go")], "--expect", "rust,go", baseline={})
        self.assertEqual(code, 1)
        self.assertIn("baseline", err)


if __name__ == "__main__":
    unittest.main()
