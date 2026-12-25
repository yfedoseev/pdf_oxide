#!/usr/bin/env python3
"""The MinGW libraries of a release work with the linkers people have.

    check_mingw_library.py FILE [FILE ...]

GNU ld before binutils 2.44 takes an offset into thread-local storage for an
address: it lists it to be corrected when Windows moves the DLL, and the first
use of the variable then reads somewhere else. Rust uses thread-local storage
of this kind for `x86_64-pc-windows-gnu` from 1.101 on, so the library is
built with an earlier Rust. This fails when

- a DLL has a 32-bit address to correct, which 64-bit code never needs and
  only this fault leaves behind;
- a static library has thread-local data, which whoever links it with an
  earlier GNU ld would find broken.
"""

import struct
import sys
from pathlib import Path


HIGHLOW = 3


def moved_32_bit_addresses(dll):
    """How many 32-bit addresses the base relocations of a 64-bit DLL correct."""
    header = struct.unpack_from("<I", dll, 0x3C)[0]
    if dll[header : header + 4] != b"PE\0\0":
        raise ValueError("not a DLL")
    sections, optional_size = struct.unpack_from("<2xH12xH", dll, header + 4)
    optional = header + 24
    if struct.unpack_from("<H", dll, optional)[0] != 0x20B:
        raise ValueError("not a 64-bit DLL")
    # The base relocation table is the sixth data directory.
    address, size = struct.unpack_from("<II", dll, optional + 112 + 5 * 8)
    for at in range(optional + optional_size, optional + optional_size + 40 * sections, 40):
        virtual_size, virtual, raw_size, raw = struct.unpack_from("<4I", dll, at + 8)
        if virtual <= address < virtual + max(virtual_size, raw_size):
            at, end = raw + address - virtual, raw + address - virtual + size
            break
    else:
        raise ValueError("no base relocations")
    found = 0
    while at + 8 <= end:
        block = struct.unpack_from("<I", dll, at + 4)[0]
        if block < 8:
            if any(dll[at:end]):
                raise ValueError("a block of base relocations has no size")
            break
        entries = struct.unpack_from(f"<{(block - 8) // 2}H", dll, at + 8)
        found += sum(entry >> 12 == HIGHLOW for entry in entries)
        at += block
    return found


def section_names(member, headers, count, strings):
    """The names of the sections of an object file, long ones in full."""
    for at in range(headers, headers + 40 * count, 40):
        name = member[at : at + 8].rstrip(b"\0")
        if name.startswith(b"/"):
            # A name of more than eight bytes: "/" and where it stands in the
            # string table, which follows the symbols.
            begin = strings + int(name[1:])
            name = member[begin : member.index(b"\0", begin)]
        yield name


def thread_local_members(archive):
    """How many objects of a static library hold thread-local data, and how many it has."""
    if archive[:8] != b"!<arch>\n":
        raise ValueError("not a static library")
    at, objects, found = 8, 0, 0
    while at + 60 <= len(archive):
        size = int(archive[at + 48 : at + 58])
        member = archive[at + 60 : at + 60 + size]
        at += 60 + size + size % 2
        if member[:2] == b"\x64\x86":
            count, symbols, of_symbols, optional = struct.unpack_from("<2xH4xIIH", member)
            headers, strings = 20 + optional, symbols + 18 * of_symbols
        elif member[:6] == b"\0\0\xff\xff\x02\0":
            # An object with more than 65,279 sections.
            count, symbols, of_symbols = struct.unpack_from("<III", member, 44)
            headers, strings = 56, symbols + 20 * of_symbols
        else:
            continue
        objects += 1
        names = section_names(member, headers, count, strings)
        found += any(name.startswith(b".tls") for name in names)
    return found, objects


def problem(name, data):
    """What is wrong with the library `data`, or None."""
    if name.endswith(".dll"):
        found = moved_32_bit_addresses(data)
        if found:
            return f"{found} 32-bit addresses are corrected when Windows moves the DLL"
        return None
    found, objects = thread_local_members(data)
    if not objects:
        return "it has no 64-bit Windows object"
    if found:
        return f"{found} of {objects} objects hold thread-local data"
    return None


def main(paths):
    if not paths:
        print(__doc__, file=sys.stderr)
        return 2
    failed = False
    for path in map(Path, paths):
        try:
            wrong = problem(path.name, path.read_bytes())
        except (ValueError, struct.error) as error:
            wrong = str(error)
        print(f"{path}: {wrong or 'ok'}")
        failed |= wrong is not None
    if failed:
        print("Build x86_64-pc-windows-gnu with Rust 1.100.1 (see the text of this script).")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
