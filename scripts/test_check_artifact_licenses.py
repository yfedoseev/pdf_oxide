"""The artifact license check, on synthetic archives.

python3 -m unittest scripts/test_check_artifact_licenses.py
"""

import importlib.util
import io
import tarfile
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "check_artifact_licenses", HERE / "check_artifact_licenses.py"
)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

MIT = b"Permission is hereby granted, free of charge, to any person"
APACHE = b"Apache License\nVersion 2.0"


def tarball(files, mode="w:xz"):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode=mode) as t:
        for name, body in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(body)
            t.addfile(info, io.BytesIO(body))
    return buf.getvalue()


def member(name, body):
    header = f"{name:<16}{0:<12}{0:<6}{0:<6}{'100644':<8}{len(body):<10}`\n".encode()
    return header + body + (b"\n" if len(body) % 2 else b"")


def deb(files):
    return b"!<arch>\n" + member("debian-binary", b"2.0\n") + member("data.tar.xz", tarball(files))


class ArtifactLicenses(unittest.TestCase):
    def run_gate(self, name, data):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / name).write_bytes(data)
            return gate.main([d])

    def test_a_deb_with_both_texts_passes(self):
        files = {"./usr/share/doc/x/LICENSE-MIT": MIT, "./usr/share/doc/x/LICENSE-APACHE": APACHE}
        self.assertEqual(self.run_gate("x.deb", deb(files)), 0)

    def test_a_deb_with_only_a_binary_fails(self):
        self.assertEqual(self.run_gate("x.deb", deb({"./usr/bin/x": b"\x7fELF"})), 1)

    def test_a_tarball_with_both_texts_passes(self):
        files = {"LICENSE-MIT": MIT, "LICENSE-APACHE": APACHE}
        self.assertEqual(self.run_gate("x.tar.gz", tarball(files, "w:gz")), 0)

    def test_a_tarball_with_only_a_binary_fails(self):
        self.assertEqual(self.run_gate("x.tar.gz", tarball({"bin": b"x"}, "w:gz")), 1)


if __name__ == "__main__":
    unittest.main()
