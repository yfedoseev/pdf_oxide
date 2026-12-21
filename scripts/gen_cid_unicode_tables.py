#!/usr/bin/env python3
"""Generate src/fonts/cid_mappings/adobe_*.rs and adobe_*.bin from Adobe's CID-to-Unicode CMaps.

ISO 32000-1:2008 §9.10.2 maps a CID of a registered Adobe character
collection to Unicode through the collection's `Adobe-<Ordering>-UCS2` CMap.
Those CMaps are published by Adobe (BSD-3-Clause) at

    https://github.com/adobe-type-tools/mapping-resources-pdf  (pdf2unicode/)

and are the primary source here. A collection's newest supplement can be
newer than its UCS2 CMap (Adobe-GB1-6 against the Supplement 5 UCS2 file);
for a CID the UCS2 CMap does not map, the inverse of the collection's
`Uni*-UTF32-H` CMap from

    https://github.com/adobe-type-tools/cmap-resources  (Adobe-*/CMap/)

fills it in, only where that inverse names exactly one code point.

A CID whose value is a sequence of code points (a base character and a
variation selector, a jamo cluster) is kept as the sequence.

Usage: gen_cid_unicode_tables.py <dir holding the CMap files>
"""

import os
import re
import sys


COLLECTIONS = [
    # (ordering, module, UTF-32 CMap or None, description)
    ("Japan1", "adobe_japan1", "UniJIS-UTF32-H", "Japanese"),
    ("GB1", "adobe_gb1", "UniGB-UTF32-H", "Simplified Chinese"),
    ("CNS1", "adobe_cns1", "UniCNS-UTF32-H", "Traditional Chinese"),
    ("Korea1", "adobe_korea1", "UniKS-UTF32-H", "Korean"),
    ("KR", "adobe_kr", None, "Korean, the successor of Adobe-Korea1"),
]


def utf16_to_code_points(hexstr):
    data = bytes.fromhex(hexstr)
    units = [int.from_bytes(data[i : i + 2], "big") for i in range(0, len(data), 2)]
    out, i = [], 0
    while i < len(units):
        u = units[i]
        if 0xD800 <= u < 0xDC00 and i + 1 < len(units):
            out.append(0x10000 + ((u - 0xD800) << 10) + (units[i + 1] - 0xDC00))
            i += 2
        else:
            out.append(u)
            i += 1
    return tuple(out)


def header_value(text, key):
    m = re.search(r"/" + key + r"\s+([\d.]+)\s+def", text)
    return m.group(1) if m else "?"


def read_ucs2(path):
    """CID -> tuple of code points, from a bfchar/bfrange CMap."""
    with open(path, encoding="latin-1") as f:
        text = f.read()
    table = {}
    for block in re.findall(r"beginbfchar(.*?)endbfchar", text, re.S):
        for cid, dst in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block):
            table[int(cid, 16)] = utf16_to_code_points(dst)
    for block in re.findall(r"beginbfrange(.*?)endbfrange", text, re.S):
        for line in block.strip().splitlines():
            m = re.match(r"\s*<(\w+)>\s*<(\w+)>\s*(.*)", line)
            if not m:
                continue
            lo, hi, rest = int(m.group(1), 16), int(m.group(2), 16), m.group(3).strip()
            if rest.startswith("["):
                for k, dst in enumerate(re.findall(r"<(\w+)>", rest)):
                    table[lo + k] = utf16_to_code_points(dst)
            else:
                base = utf16_to_code_points(rest.strip("<>"))
                for k in range(hi - lo + 1):
                    table[lo + k] = base[:-1] + (base[-1] + k,)
    return table, header_value(text, "Supplement"), header_value(text, "CMapVersion")


def read_utf32_inverse(path):
    """CID -> list of code points that a cidchar/cidrange CMap sends to it."""
    with open(path, encoding="latin-1") as f:
        text = f.read()
    inverse = {}
    for block in re.findall(r"begincidchar(.*?)endcidchar", text, re.S):
        for code, cid in re.findall(r"<(\w+)>\s+(\d+)", block):
            inverse.setdefault(int(cid), []).append(int(code, 16))
    for block in re.findall(r"begincidrange(.*?)endcidrange", text, re.S):
        for lo, hi, cid in re.findall(r"<(\w+)>\s*<(\w+)>\s+(\d+)", block):
            for k in range(int(hi, 16) - int(lo, 16) + 1):
                inverse.setdefault(int(cid) + k, []).append(int(lo, 16) + k)
    return inverse, header_value(text, "Supplement"), header_value(text, "CMapVersion")


def hexcp(c):
    return f"0x{c:04X}"


def read_tables(src_dir, ordering, utf32):
    """(CID -> one code point, CID -> sequence, source text, CIDs filled from UTF-32)."""
    table, supplement, version = read_ucs2(os.path.join(src_dir, f"Adobe-{ordering}-UCS2"))
    source = f"`Adobe-{ordering}-UCS2` (Supplement {supplement}, CMapVersion {version})"
    filled = 0
    if utf32:
        inverse, sup32, ver32 = read_utf32_inverse(os.path.join(src_dir, utf32))
        for cid, cps in inverse.items():
            if cid not in table and len(set(cps)) == 1:
                table[cid] = (cps[0],)
                filled += 1
        if filled:
            source += (
                f",\n//! with {filled} CIDs it does not map taken from `{utf32}` "
                f"(Supplement {sup32}, CMapVersion {ver32})"
            )
    single = {c: v[0] for c, v in table.items() if len(v) == 1}
    multi = {c: v for c, v in table.items() if len(v) > 1}
    return single, multi, source, filled


def varint(n):
    out = bytearray()
    while n >= 0x80:
        out.append(n & 0x7F | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def zigzag(n):
    return n * 2 if n >= 0 else -n * 2 - 1


def encode(single, multi):
    """The table as LEB128 varints, read by `cid_mappings/table.rs`.

    The one-code-point entries, then the sequences, each in ascending CID order:
    a count, then per entry the CID as a delta from the previous one and, for
    a single code point, the code point as a zigzag delta from the previous
    one; for a sequence its length and code points.
    """
    out = bytearray(varint(len(single)))
    prev_cid = prev_cp = 0
    for cid in sorted(single):
        out += varint(cid - prev_cid) + varint(zigzag(single[cid] - prev_cp))
        prev_cid, prev_cp = cid, single[cid]
    out += varint(len(multi))
    prev_cid = 0
    for cid in sorted(multi):
        out += varint(cid - prev_cid) + varint(len(multi[cid]))
        for cp in multi[cid]:
            out += varint(cp)
        prev_cid = cid
    return bytes(out)


def write_module(ordering, module, description, single, multi, source):
    table = {**single, **multi}
    max_cid = max(table)
    out = [
        f"//! Adobe-{ordering} ({description}) CID to Unicode mappings.",
        "//!",
        "//! Generated by `scripts/gen_cid_unicode_tables.py` from Adobe's",
        f"//! {source}.",
        "//! Do not edit by hand; regenerate from the Adobe files instead.",
        "//!",
        f"//! {len(table)} CIDs: {len(single)} map to one code point, {len(multi)} to a sequence.",
        "",
        "use super::table::Table;",
        "use std::sync::OnceLock;",
        "",
        f"/// The highest CID the Adobe-{ordering} table maps.",
        f"pub(super) const MAX_{ordering.upper()}_CID: u16 = {max_cid};",
        "",
        f'static {ordering.upper()}_BYTES: &[u8] = include_bytes!("{module}.bin");',
        "",
        "fn table() -> &'static Table {",
        "    static TABLE: OnceLock<Table> = OnceLock::new();",
        f"    TABLE.get_or_init(|| Table::decode({ordering.upper()}_BYTES))",
        "}",
        "",
        "/// Every `(CID, code point)` pair of the one-code-point entries.",
        "pub(super) fn entries() -> impl Iterator<Item = (u16, u32)> {",
        "    table().entries()",
        "}",
        "",
        "/// The Unicode value of a CID, as the code points it maps to.",
        "pub(super) fn lookup(cid: u16) -> Option<super::CidUnicode> {",
        "    table().lookup(cid)",
        "}",
        "",
        "/// The number of entries in both maps.",
        "#[cfg(test)]",
        "pub(super) fn len() -> usize {",
        "    table().len()",
        "}",
    ]
    base = os.path.join("src", "fonts", "cid_mappings", module)
    with open(base + ".rs", "w") as f:
        f.write("\n".join(out) + "\n")
    with open(base + ".bin", "wb") as f:
        f.write(encode(single, multi))


def generate(src_dir, ordering, module, utf32, description):
    single, multi, source, filled = read_tables(src_dir, ordering, utf32)
    write_module(ordering, module, description, single, multi, source)
    print(
        f"{module}: {len(single) + len(multi)} CIDs ({len(single)} single, {len(multi)} "
        f"sequences, {filled} from UTF-32), max CID {max(list(single) + list(multi))}"
    )


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    for args in COLLECTIONS:
        generate(sys.argv[1], *args)


if __name__ == "__main__":
    main()
