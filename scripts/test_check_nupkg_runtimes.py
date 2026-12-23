"""The NuGet runtime check, on synthetic packages, and where the FIPS package's
libraries are staged.

python3 -m unittest scripts/test_check_nupkg_runtimes.py
"""

import importlib.util
import re
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

import yaml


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

    def test_only_the_named_runtimes_are_asked_for(self):
        with tempfile.TemporaryDirectory() as d:
            package(["runtimes/linux-x64/native/libpdf_oxide.so"], d)
            self.assertEqual(gate.main(["", d, "linux-x64"]), 0)
            self.assertEqual(gate.main(["", d, "linux-x64", "win-x64"]), 1)
            with self.assertRaises(SystemExit):
                gate.main(["", d, "linux-x86"])


class FipsPackage(unittest.TestCase):
    def test_the_csproj_packs_the_libraries_where_they_are_staged(self):
        root = HERE.parent
        workflow = (root / ".github/workflows/fips-packages.yml").read_text()
        jobs = yaml.safe_load(workflow)["jobs"]
        steps = {s.get("name"): s for s in jobs["build-fips-nuget-pack"]["steps"]}
        runtimes = re.findall(r"\b(?:linux|osx|win)-\w+", steps["Pack"]["run"])
        built = set(re.findall(r"^ +rid: (\S+)$", workflow, re.MULTILINE))
        self.assertEqual(set(runtimes), built)
        csproj = (root / "csharp/PdfOxide/PdfOxide.csproj").read_text()
        packed_from = {
            Path(to).parent.name: source
            for source, to in re.findall(
                r'Include="\.\./\.\./(target/[^"]+)" Pack="true" PackagePath="([^"]+)"', csproj
            )
        }
        with tempfile.TemporaryDirectory() as d:
            for library in gate.libraries_of(runtimes):
                _, runtime, native, name = library.split("/")
                staging = Path(
                    d,
                    "csharp/PdfOxide/runtimes-staging",
                    f"pdf_oxide_fips-nuget-runtime-{runtime}",
                    native,
                )
                staging.mkdir(parents=True)
                (staging / name).write_text(runtime)
            subprocess.run(
                ["bash", "-c", steps["Stage native libraries for NuGet"]["run"]], cwd=d, check=True
            )
            for runtime in runtimes:
                self.assertEqual(Path(d, packed_from[runtime]).read_text(), runtime)


if __name__ == "__main__":
    unittest.main()
