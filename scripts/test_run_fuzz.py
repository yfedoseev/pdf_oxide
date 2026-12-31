"""The fuzz runner's verdicts, on made-up target output.

python3 -m unittest scripts/test_run_fuzz.py
"""

import importlib.util
import re
import unittest
from pathlib import Path
from unittest import mock

import yaml


ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("run_fuzz", ROOT / "tools/run_fuzz.py")
fuzz = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fuzz)

PANIC = (
    "thread '<unnamed>' (1) panicked at {}:\nindex out of bounds\nSUMMARY: libFuzzer: deadly signal"
)


def ran(milliseconds):
    return 0, f"Executed x in {milliseconds} ms"


def verdict(*results):
    results = iter(results)
    return fuzz.failure(lambda: next(results))


class Toolchain(unittest.TestCase):
    """The nightly of one named day, so that a new one fails no fuzz job."""

    def test_the_fuzz_jobs_install_the_nightly_the_runner_builds_with(self):
        self.assertRegex(fuzz.TOOLCHAIN, r"^nightly-\d{4}-\d{2}-\d{2}$")
        path = ROOT / ".github/workflows/quality.yml"
        jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
        installed = {
            name: [
                step["with"].get("toolchain")
                for step in job["steps"]
                if "setup-rust-toolchain" in step.get("uses", "")
            ]
            for name, job in jobs.items()
            if any("tools/run_fuzz.py" in step.get("run", "") for step in job.get("steps", []))
        }
        self.assertEqual(installed, {"fuzz": [fuzz.TOOLCHAIN], "fuzz-fips": [fuzz.TOOLCHAIN]})
        for name in ("fuzz/README.md", "fuzz/Cargo.toml"):
            named = set(re.findall(r"cargo \+(\S+)", (ROOT / name).read_text(encoding="utf-8")))
            self.assertEqual(named, {fuzz.TOOLCHAIN}, name)
        with mock.patch.object(fuzz.subprocess, "run") as run:
            fuzz.build("tree", ["--features", "x"])
        command = ["cargo", f"+{fuzz.TOOLCHAIN}", "fuzz", "build", "--features", "x"]
        self.assertEqual(run.call_args_list, [mock.call(command, cwd="tree", check=True)])

    def test_the_c_code_of_a_fips_build_goes_without_the_sanitizer(self):
        features = ["--no-default-features", "--features", "fips"]
        with (
            mock.patch.dict(fuzz.os.environ, {"CFLAGS": "-O1", "PATH": "/bin"}, clear=True),
            mock.patch.object(fuzz.subprocess, "run") as run,
        ):
            fuzz.build("tree", features)
        command = ["cargo", f"+{fuzz.TOOLCHAIN}", "fuzz", "build", *features]
        env = {
            "CFLAGS": "-O1 -fno-sanitize=address",
            "CXXFLAGS": "-fno-sanitize=address",
            "PATH": "/bin",
        }
        self.assertEqual(run.call_args_list, [mock.call(command, cwd="tree", check=True, env=env)])


class Verdicts(unittest.TestCase):
    def test_an_input_that_runs_quickly_passes(self):
        self.assertIsNone(verdict(ran(3)))

    def test_a_panic_is_named_by_its_place(self):
        why = verdict((77, PANIC.format("src/a.rs:5:1")))
        self.assertIn("src/a.rs:5:1", why)
        self.assertIn("index out of bounds", why)

    def test_a_sanitizer_report_and_a_silent_death_are_failures(self):
        report = "SUMMARY: AddressSanitizer: stack-overflow"
        self.assertIn("stack-overflow", verdict((77, report)))
        self.assertEqual(verdict((-9, "")), "exit status -9")

    def test_one_slow_run_on_a_busy_machine_is_not_a_finding(self):
        self.assertIsNone(verdict(ran(9000), ran(900)))
        self.assertIsNone(verdict((70, "SUMMARY: libFuzzer: timeout"), ran(900)))

    def test_an_input_slow_three_times_is_a_finding(self):
        self.assertEqual(verdict(ran(9000), ran(7000), ran(8000)), "takes 7.0 s")
        self.assertEqual(verdict(ran(2600), ran(2700), ran(2800)), "takes 2.6 s")
        timeout = (70, "SUMMARY: libFuzzer: timeout")
        self.assertEqual(verdict(timeout, timeout, timeout), "runs past the time limit")

    def test_a_target_that_ran_nothing_is_a_failure(self):
        self.assertIsNotNone(verdict((0, "")))


class Base(unittest.TestCase):
    def split(self, why, base):
        new, old = fuzz.split_by_base([("t", "p", why)], lambda _t, _p: base)
        return len(new), len(old)

    def test_a_failure_the_base_does_not_have_is_new(self):
        self.assertEqual(self.split("panic at src/a.rs:5:1 x", None), (1, 0))

    def test_the_same_failure_in_the_base_is_old_though_its_line_moved(self):
        self.assertEqual(self.split("panic at src/a.rs:5:1 x", "panic at src/a.rs:9:1 x"), (0, 1))
        self.assertEqual(self.split("takes 6.0 s", "runs past the time limit"), (0, 1))

    def test_a_different_failure_in_the_base_does_not_excuse_it(self):
        self.assertEqual(self.split("panic at src/a.rs:5:1 x", "takes 6.0 s"), (1, 0))
        self.assertEqual(self.split("panic at src/a.rs:5:1 x", "panic at src/b.rs:5:1 x"), (1, 0))


class Targets(unittest.TestCase):
    def test_every_target_of_the_crate_is_run_from_seeds_that_exist(self):
        names = {p.stem for p in (ROOT / "fuzz/fuzz_targets").glob("fuzz_*.rs")}
        self.assertEqual(set(fuzz.TARGETS), names)
        for seeds in filter(None, fuzz.TARGETS.values()):
            self.assertTrue(any((ROOT / seeds).iterdir()), seeds)

    def test_every_regression_input_belongs_to_a_target(self):
        kept = list((ROOT / "fuzz/regressions").glob("*/*"))
        self.assertTrue(kept)
        for path in kept:
            self.assertIn(path.parent.name, fuzz.TARGETS)


if __name__ == "__main__":
    unittest.main()
