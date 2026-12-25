"""A MinGW library that breaks when Windows moves it is found.

python3 -m unittest scripts/test_check_mingw_library.py
"""

import importlib.util
import struct
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("mingw", HERE / "check_mingw_library.py")
mingw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mingw)

DIR64, HIGHLOW = 10, 3


def dll(*kinds):
    """A 64-bit DLL with nothing but one base relocation of each of `kinds`."""
    entries = b"".join(struct.pack("<H", kind << 12 | 8 * n) for n, kind in enumerate(kinds))
    relocations = struct.pack("<II", 0x1000, 8 + len(entries)) + entries
    directories = [(0, 0)] * 16
    directories[5] = (0x2000, len(relocations))
    optional = struct.pack("<H110x", 0x20B)
    optional += b"".join(struct.pack("<II", *directory) for directory in directories)
    head = b"MZ".ljust(0x3C, b"\0") + struct.pack("<I", 0x40) + b"PE\0\0"
    head += struct.pack("<HH12xHH", 0x8664, 1, len(optional), 0x2022) + optional
    at = len(head) + 40
    head += b".reloc\0\0" + struct.pack("<4I", len(relocations), 0x2000, len(relocations), at)
    return head.ljust(at, b"\0") + relocations


def coff(*sections, big=False):
    """An object file with empty sections of these names and one symbol."""
    head_size, symbol_size = (56, 20) if big else (20, 18)
    symbols = head_size + 40 * len(sections)
    if big:
        head = struct.pack("<HHHH36xIII", 0, 0xFFFF, 2, 0x8664, len(sections), symbols, 1)
    else:
        head = struct.pack("<HH4xII4x", 0x8664, len(sections), symbols, 1)
    strings = b""
    for name in sections:
        if len(name) > 8:
            at = 4 + len(strings)
            strings += name + b"\0"
            name = b"/%d" % at
        head += name.ljust(40, b"\0")
    return head + bytes(symbol_size) + struct.pack("<I", 4 + len(strings)) + strings


def archive(*members):
    data = b"!<arch>\n"
    for member in members:
        data += b"a.o/".ljust(48) + f"{len(member):<10}`\n".encode() + member
        data += b"\n" * (len(member) % 2)
    return data


class ChecksMingwLibraries(unittest.TestCase):
    def test_a_dll_whose_thread_local_offsets_would_move_is_refused(self):
        self.assertIsNone(mingw.problem("a.dll", dll(DIR64, DIR64)))
        self.assertIn("1 32-bit", mingw.problem("a.dll", dll(DIR64, HIGHLOW, DIR64)))

    def test_a_static_library_with_thread_local_data_is_refused(self):
        plain, local = coff(b".text"), coff(b".text", b".tls$")
        self.assertIsNone(mingw.problem("a.a", archive(plain, plain)))
        self.assertIn("1 of 2", mingw.problem("a.a", archive(plain, local)))
        self.assertIn("1 of 1", mingw.problem("a.a", archive(coff(b".tls$x", big=True))))

    def test_a_long_section_name_is_read_in_full(self):
        for big in (False, True):
            plain = coff(b".text$_ZN1a1bE", b".text", big=big)
            local = coff(b".text$_ZN1a1bE", b".tls$$_ZN1a1cE", big=big)
            self.assertIsNone(mingw.problem("a.a", archive(plain)))
            self.assertIn("1 of 1", mingw.problem("a.a", archive(local)))

    def test_a_relocation_block_without_a_size_is_refused(self):
        data = dll(DIR64, HIGHLOW)
        size = data.rindex(struct.pack("<I", 12))
        with self.assertRaises(ValueError):
            mingw.problem("a.dll", data[:size] + bytes(4) + data[size + 4 :])

    def test_a_file_that_holds_nothing_to_check_is_refused(self):
        self.assertIsNotNone(mingw.problem("a.a", archive(b"names of members")))
        for name in ("a.dll", "a.a"):
            with self.assertRaises((ValueError, struct.error)):
                mingw.problem(name, b"\x7fELF".ljust(100, b"\0"))

    def test_an_unreadable_file_fails_the_check(self):
        self.assertEqual(mingw.main([__file__]), 1)
        self.assertEqual(mingw.main([]), 2)


if __name__ == "__main__":
    unittest.main()
