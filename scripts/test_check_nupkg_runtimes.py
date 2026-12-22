"""The NuGet runtime check, on synthetic packages.

python3 -m unittest scripts/test_check_nupkg_runtimes.py
"""

import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "check_nupkg_runtimes", HERE / "check_nupkg_runtimes.py"
)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def package(names, directory, file="x.0.1.nupkg"):
    with zipfile.ZipFile(Path(directory) / file, "w") as z:
        for name in names:
            z.writestr(name, b"x")


class NupkgRuntimes(unittest.TestCase):
    def test_a_package_with_every_runtime_passes(self):
        with tempfile.TemporaryDirectory() as d:
            package(gate.RUNTIME_LIBRARIES, d)
            self.assertEqual(gate.main(["", d]), 0)

    def test_a_missing_runtime_is_named(self):
        names = [n for n in gate.RUNTIME_LIBRARIES if "osx-arm64" not in n]
        self.assertEqual(
            gate.missing_libraries(names), ["runtimes/osx-arm64/native/libpdf_oxide.dylib"]
        )
        with tempfile.TemporaryDirectory() as d:
            package(names, d)
            self.assertEqual(gate.main(["", d]), 1)

    def test_no_package_or_two_fail(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(gate.main(["", d]), 1)
            package(gate.RUNTIME_LIBRARIES, d, "a.nupkg")
            package(gate.RUNTIME_LIBRARIES, d, "b.nupkg")
            self.assertEqual(gate.main(["", d]), 1)


if __name__ == "__main__":
    unittest.main()
