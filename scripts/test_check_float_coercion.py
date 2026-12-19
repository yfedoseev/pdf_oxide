"""The float-coercion lint, on synthetic Elixir and Zig lines.

python3 -m unittest scripts/test_check_float_coercion.py
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "check_float_coercion", HERE / "check_float_coercion.py"
)
lint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lint)


def findings(binding, source):
    suffix = ".ex" if binding == "elixir" else ".zig"
    patterns = lint.ELIXIR if binding == "elixir" else lint.ZIG
    with tempfile.TemporaryDirectory() as tmp:
        lint.ROOT = Path(tmp)
        path = Path(tmp) / f"sample{suffix}"
        path.write_text(source, encoding="utf-8")
        return lint.scan(path, binding, patterns)


class Elixir(unittest.TestCase):
    def assert_rejected(self, line):
        self.assertTrue(findings("elixir", line + "\n"), f"not rejected: {line}")

    def assert_accepted(self, line):
        self.assertEqual(findings("elixir", line + "\n"), [], f"rejected: {line}")

    def test_the_idiom_is_accepted(self):
        self.assert_accepted("Native.f(ref, x * 1.0, y * 1.0)")
        self.assert_accepted("Enum.map(list, &(&1 * 1.0))")

    def test_division_by_one_is_rejected_with_or_without_spaces(self):
        for line in ("f(x / 1)", "f(x/1)", "f(x / 1.0)", "f(x / 1.00)", "f(g(x) / 1)"):
            self.assert_rejected(line)

    def test_the_other_coercions_are_rejected(self):
        for line in (
            "f(Kernel./(x, 1))",
            "f(:erlang.float(x))",
            "f(x + 0.0)",
            "f(1.0 * x)",
            "f(x * 1.00)",
            "f(x*1.0)",
        ):
            self.assert_rejected(line)

    def test_an_interpolation_is_code(self):
        self.assert_rejected('IO.puts("width #{w / 1}")')

    def test_strings_comments_and_heredocs_are_prose(self):
        self.assert_accepted('IO.puts("ratio x / 1")')
        self.assert_accepted("# divide by x / 1 here")
        self.assert_accepted('@doc """\nCall extract/1 or x / 1.\n"""\ndef f, do: 1')

    def test_a_capture_is_not_a_division(self):
        self.assert_accepted("Enum.map(xs, &String.trim/1)")
        self.assert_accepted("Enum.map(xs, &trim/1)")


class Zig(unittest.TestCase):
    def test_arithmetic_coercion_and_old_builtins_are_rejected(self):
        for line in (
            "const a = x * 1.0;",
            "const a = 1.0 * x;",
            "const a = x + 0.0;",
            "const a = @intToFloat(f32, n);",
            "const a = @floatToInt(i32, f);",
        ):
            self.assertTrue(findings("zig", line + "\n"), f"not rejected: {line}")

    def test_the_builtins_are_accepted(self):
        for line in ("const a: f32 = @floatFromInt(n);", "const b: f32 = @floatCast(x); // * 1.0"):
            self.assertEqual(findings("zig", line + "\n"), [], f"rejected: {line}")


if __name__ == "__main__":
    unittest.main()
