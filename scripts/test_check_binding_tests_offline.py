"""No binding's test step downloads the OCR models.

A test that calls `prefetch_models` fetches them from the internet, and fails or
stalls with the network. The step gives such a call a model directory that
cannot be made instead, so it crosses the binding and returns its error at once.
The download itself is tested by `tests/test_prefetch_models.rs`.
"""

import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
# Where each binding's tests are, and the actions that run them.
TESTS = {
    "cpp/tests": ["test-cpp"],
    "csharp": ["test-csharp"],
    "clojure/test": ["test-clojure"],
    "dart/test": ["test-dart"],
    "elixir/test": ["test-elixir"],
    "go": ["test-go"],
    "java/src/test": ["test-java"],
    "js/tests": ["test-nodejs"],
    "julia/test": ["test-julia"],
    "kotlin/src/test": ["test-kotlin"],
    "objc/tests": ["test-objc"],
    "php/tests": ["test-php"],
    "r/inst/tinytest": ["test-r", "test-r-cran"],
    "ruby/spec": ["test-ruby"],
    "scala/src/test": ["test-scala"],
    "swift/Tests": ["test-swift"],
}
CALL = re.compile(
    r"(?<![\w.])(?:\w+(?:\.|::| ))?\[?(?:pdf_)?prefetch_?models\s*[(:]", re.IGNORECASE
)
SUFFIXES = {".cpp", ".cs", ".clj", ".dart", ".exs", ".go", ".java", ".mjs", ".js", ".jl"}
SUFFIXES |= {".kt", ".m", ".php", ".R", ".rb", ".scala", ".swift"}


def calls_prefetch(folder):
    return any(
        CALL.search(path.read_text(encoding="utf-8", errors="replace"))
        for path in folder.rglob("*")
        if path.suffix in SUFFIXES
        and path.is_file()
        and "node_modules" not in path.parts
        and (path.suffix != ".cs" or "Tests" in str(path))
        and (path.suffix != ".go" or path.name.endswith("_test.go"))
    )


class BindingTestsOffline(unittest.TestCase):
    def test_folders_exist(self):
        for folder in TESTS:
            self.assertTrue((ROOT / folder).is_dir(), folder)

    def test_a_step_that_can_download_models_is_kept_from_it(self):
        callers = [folder for folder in TESTS if calls_prefetch(ROOT / folder)]
        self.assertIn("elixir/test", callers)
        for folder in callers:
            for action in TESTS[folder]:
                text = (ROOT / ".github/actions" / action / "action.yml").read_text()
                self.assertRegex(text, r"PDF_OXIDE_MODEL_DIR[:=] ?/dev/null/models", action)


if __name__ == "__main__":
    unittest.main()
