"""A library linked against too new a glibc is found, in an archive too.

python3 -m unittest scripts/test_check_glibc_floor.py
"""

import importlib.util
import io
import re
import struct
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

import yaml


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("floor", HERE / "check_glibc_floor.py")
floor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(floor)


def elf(version):
    """A minimal ELF file whose one version requirement is `version` of libc.so.6."""
    names = b"\0libc.so.6\0" + version.encode() + b"\0"
    need = struct.pack("<HHIII", 1, 1, 1, 16, 0) + struct.pack("<IHHII", 0, 0, 2, 11, 0)
    sections = b"\0.dynstr\0.gnu.version_r\0.shstrtab\0"
    at_names, at_need = 64, 64 + len(names)
    at_sections = at_need + len(need)
    at_headers = at_sections + len(sections)

    def header(name, kind, offset, size, link=0, info=0):
        return struct.pack("<IIQQQQIIQQ", name, kind, 0, 0, offset, size, link, info, 1, 0)

    headers = (
        header(0, 0, 0, 0)
        + header(1, 3, at_names, len(names))
        + header(9, 0x6FFFFFFE, at_need, len(need), link=1, info=1)
        + header(24, 3, at_sections, len(sections))
    )
    ident = b"\x7fELF\x02\x01\x01" + bytes(9)
    first = struct.pack("<HHIQQQIHHHHHH", 3, 62, 1, 0, 0, at_headers, 0, 64, 0, 0, 64, 4, 3)
    return ident + first + names + need + sections + headers


def tar(name, data):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as t:
        entry = tarfile.TarInfo(name)
        entry.size = len(data)
        t.addfile(entry, io.BytesIO(data))
    return out.getvalue()


def zipped(name, data):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr(name, data)
    return out.getvalue()


def deb(data):
    body = tar("./usr/bin/tool", data)
    entry = lambda name, body: (  # noqa: E731
        f"{name:<16}{'0':<12}{'0':<6}{'0':<6}{'100644':<8}{len(body):<10}`\n".encode()
        + body
        + b"\n" * (len(body) % 2)
    )
    return b"!<arch>\n" + entry("debian-binary", b"2.0\n") + entry("data.tar.gz", body)


class Floor(unittest.TestCase):
    def found(self, name, data):
        with tempfile.TemporaryDirectory() as scratch:
            (Path(scratch) / name).write_bytes(data)
            return floor.check([scratch])

    def test_the_newest_version_asked_for_is_compared_as_a_number(self):
        for version, fits in (("2.4", True), ("2.35", True), ("2.36", False), ("2.100", False)):
            read, problems = self.found("lib.so", elf(f"GLIBC_{version}"))
            self.assertEqual((read, problems == []), (1, fits), version)

    def test_a_library_in_an_archive_is_read(self):
        library = elf("GLIBC_2.43")
        for name, data in (
            ("a.tar.gz", tar("lib.so", library)),
            ("a.nupkg", zipped("runtimes/lib.so", library)),
            ("a.gem", tar("data.tar.gz", tar("ext/lib.so", library))),
            ("a.deb", deb(library)),
        ):
            read, problems = self.found(name, data)
            self.assertEqual((read, len(problems)), (1, 1), name)

    def test_nothing_to_read_is_a_failure(self):
        with tempfile.TemporaryDirectory() as scratch:
            (Path(scratch) / "notes.txt").write_text("GLIBC_2.43")
            with self.assertRaises(SystemExit):
                floor.main([scratch])

    def test_what_the_release_links_for_linux_it_links_on_a_fixed_machine(self):
        """Except in the build containers of the wheels, whose glibc is older."""
        rows = 0
        for file, runner in (("release.yml", "os"), ("fips-packages.yml", "runs-on")):
            jobs = yaml.safe_load((HERE.parent / ".github/workflows" / file).read_text())["jobs"]
            for name, job in jobs.items():
                include = ((job.get("strategy") or {}).get("matrix") or {}).get("include") or []
                if "python" in name or "gems" in name:
                    continue
                for row in include:
                    target = str(row.get("target") or row.get("triple"))
                    if re.search(r"linux.*gnu", target):
                        rows += 1
                        self.assertRegex(row[runner], r"^ubuntu-22\.04", f"{file}: {name} {target}")
        self.assertGreaterEqual(rows, 10)


if __name__ == "__main__":
    unittest.main()
