#!/usr/bin/env python3
"""Generate the predefined CMap table (ISO 32000-1:2008 §9.7.5.2, Table 118).

Reads Adobe's CMap files from a checkout of
https://github.com/adobe-type-tools/cmap-resources (BSD-3-Clause) and writes
`src/fonts/predefined_cmaps.bin.br`, read by `src/fonts/predefined_cmap.rs`.

    python3 scripts/gen_predefined_cmaps.py /path/to/cmap-resources

Each CMap keeps its own mappings and names the CMap it `usecmap`s, as the
files do; a vertical CMap is the handful of codes it changes over its
horizontal parent. Within one file a later mapping replaces an earlier one
for the same code (the file is a PostScript program run in order), so each
file's mappings are flattened code by code and then re-packed into runs.

Format, all integers little-endian:

    b"PCMAP\\x01"
    u16 cmap_count
    per CMap:
        u8  name_len, name bytes
        u8  ordering (0 Japan1, 1 GB1, 2 CNS1, 3 Korea1)
        u8  supplement
        u8  wmode
        u16 parent index (usecmap), 0xFFFF for none
        u8  codespace_count, per range: u8 n_bytes, u32 low, u32 high
        u16 notdef_count,    per range: u8 n_bytes, u32 low, u8 high_last, u16 cid
        u32 run_offset, u32 run_count   (into the run section, in records)
    run section, records of 8 bytes sorted by (n_bytes, low):
        u32 low, u8 high_last, u8 n_bytes, u16 cid

A run maps `low ..= low with its last byte replaced by high_last` to
consecutive CIDs from `cid`; Adobe's ranges never cross their last byte.
"""

import re
import struct
import sys
from pathlib import Path


# Table 118, in its order.
TABLE_118 = [
    "GB-EUC-H",
    "GB-EUC-V",
    "GBpc-EUC-H",
    "GBpc-EUC-V",
    "GBK-EUC-H",
    "GBK-EUC-V",
    "GBKp-EUC-H",
    "GBKp-EUC-V",
    "GBK2K-H",
    "GBK2K-V",
    "UniGB-UCS2-H",
    "UniGB-UCS2-V",
    "UniGB-UTF16-H",
    "UniGB-UTF16-V",
    "B5pc-H",
    "B5pc-V",
    "HKscs-B5-H",
    "HKscs-B5-V",
    "ETen-B5-H",
    "ETen-B5-V",
    "ETenms-B5-H",
    "ETenms-B5-V",
    "CNS-EUC-H",
    "CNS-EUC-V",
    "UniCNS-UCS2-H",
    "UniCNS-UCS2-V",
    "UniCNS-UTF16-H",
    "UniCNS-UTF16-V",
    "83pv-RKSJ-H",
    "90ms-RKSJ-H",
    "90ms-RKSJ-V",
    "90msp-RKSJ-H",
    "90msp-RKSJ-V",
    "90pv-RKSJ-H",
    "Add-RKSJ-H",
    "Add-RKSJ-V",
    "EUC-H",
    "EUC-V",
    "Ext-RKSJ-H",
    "Ext-RKSJ-V",
    "H",
    "V",
    "UniJIS-UCS2-H",
    "UniJIS-UCS2-V",
    "UniJIS-UCS2-HW-H",
    "UniJIS-UCS2-HW-V",
    "UniJIS-UTF16-H",
    "UniJIS-UTF16-V",
    "KSC-EUC-H",
    "KSC-EUC-V",
    "KSCms-UHC-H",
    "KSCms-UHC-V",
    "KSCms-UHC-HW-H",
    "KSCms-UHC-HW-V",
    "KSCpc-EUC-H",
    "UniKS-UCS2-H",
    "UniKS-UCS2-V",
    "UniKS-UTF16-H",
    "UniKS-UTF16-V",
]

ORDERINGS = ["Japan1", "GB1", "CNS1", "Korea1"]
HEX = r"<([0-9a-fA-F]+)>"


def find(root: Path, name: str) -> Path:
    hits = list(root.glob(f"Adobe-*/CMap/{name}"))
    if len(hits) != 1:
        sys.exit(f"{name}: expected one file, found {hits}")
    return hits[0]


def blocks(text: str, op: str):
    return re.findall(rf"begin{op}(.*?)end{op}", text, re.S)


def parse(path: Path):
    text = path.read_text(encoding="latin-1")
    ros = re.search(r"/Registry \((\w+)\).*?/Ordering \((\w+)\).*?/Supplement (\d+)", text, re.S)
    assert ros and ros.group(1) == "Adobe", path
    wmode = re.search(r"/WMode (\d)", text)
    parents = re.findall(r"/(\S+)\s+usecmap", text)
    assert len(parents) <= 1, path
    codespace = []
    for blk in blocks(text, "codespacerange"):
        for lo, hi in re.findall(rf"{HEX}\s*{HEX}", blk):
            assert len(lo) == len(hi)
            codespace.append((len(lo) // 2, int(lo, 16), int(hi, 16)))
    notdef = []
    for blk in blocks(text, "notdefrange"):
        for lo, hi, cid in re.findall(rf"{HEX}\s*{HEX}\s*(\d+)", blk):
            assert len(lo) == len(hi) and lo[:-2] == hi[:-2], (path, lo, hi)
            notdef.append((len(lo) // 2, int(lo, 16), int(hi[-2:], 16), int(cid)))
    for blk in blocks(text, "notdefchar"):
        for code, cid in re.findall(rf"{HEX}\s*(\d+)", blk):
            notdef.append((len(code) // 2, int(code, 16), int(code[-2:], 16), int(cid)))
    # Mappings in file order: ranges and single codes interleave as the file
    # gives them, and a later one wins.
    mapping = {}
    for m in re.finditer(r"begincid(range|char)(.*?)endcid\1", text, re.S):
        if m.group(1) == "range":
            for lo, hi, cid in re.findall(rf"{HEX}\s*{HEX}\s*(\d+)", m.group(2)):
                assert len(lo) == len(hi) and lo[:-2] == hi[:-2], (path, lo, hi)
                n, a, b = len(lo) // 2, int(lo, 16), int(hi, 16)
                for k, code in enumerate(range(a, b + 1)):
                    mapping[(n, code)] = int(cid) + k
        else:
            for code, cid in re.findall(rf"{HEX}\s*(\d+)", m.group(2)):
                mapping[(len(code) // 2, int(code, 16))] = int(cid)
    # The reader keys a code by its value; the codespaces keep the lengths
    # apart, so no two lengths may share a value.
    values = [code for (_, code) in mapping]
    assert len(values) == len(set(values)), f"{path}: a code value at two lengths"
    return {
        "ordering": ORDERINGS.index(ros.group(2)),
        "supplement": int(ros.group(3)),
        "wmode": int(wmode.group(1)) if wmode else 0,
        "parent": parents[0] if parents else None,
        "codespace": codespace,
        "notdef": notdef,
        "mapping": mapping,
    }


def runs(mapping):
    """Pack {(n, code): cid} into runs that stay within one last-byte row."""
    out = []
    for n, code in sorted(mapping):
        cid = mapping[(n, code)]
        if out:
            pn, plo, plast, pcid = out[-1]
            prev = (plo & ~0xFF) | plast
            if (
                pn == n
                and code == prev + 1
                and code >> 8 == plo >> 8
                and cid == pcid + (code - plo)
            ):
                out[-1] = (pn, plo, code & 0xFF, pcid)
                continue
        out.append((n, code, code & 0xFF, cid))
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1])
    cmaps = {name: parse(find(root, name)) for name in TABLE_118}
    for name, c in cmaps.items():
        if c["parent"] is not None and c["parent"] not in cmaps:
            sys.exit(f"{name} uses {c['parent']}, which is not in Table 118")
    index = {name: i for i, name in enumerate(TABLE_118)}
    head = bytearray(b"PCMAP\x01")
    head += struct.pack("<H", len(TABLE_118))
    body = bytearray()
    total = 0
    for name in TABLE_118:
        c = cmaps[name]
        r = runs(c["mapping"])
        head += struct.pack("<B", len(name)) + name.encode()
        head += struct.pack("<BBB", c["ordering"], c["supplement"], c["wmode"])
        head += struct.pack("<H", index[c["parent"]] if c["parent"] else 0xFFFF)
        head += struct.pack("<B", len(c["codespace"]))
        for n, lo, hi in c["codespace"]:
            head += struct.pack("<BII", n, lo, hi)
        head += struct.pack("<H", len(c["notdef"]))
        for n, lo, last, cid in c["notdef"]:
            head += struct.pack("<BIBH", n, lo, last, cid)
        head += struct.pack("<II", total, len(r))
        for n, lo, last, cid in r:
            body += struct.pack("<IBBH", lo, last, n, cid)
        total += len(r)
        print(
            f"{name:18} {ORDERINGS[c['ordering']]}-{c['supplement']} wmode={c['wmode']} "
            f"parent={c['parent']} codes={len(c['mapping'])} runs={len(r)}",
            file=sys.stderr,
        )
    import brotli  # pip install brotli

    raw = bytes(head + body)
    out = Path(__file__).resolve().parent.parent / "src/fonts/predefined_cmaps.bin.br"
    out.write_bytes(brotli.compress(raw, quality=11, lgwin=24))
    print(
        f"wrote {out}: {len(raw)} bytes, Brotli-compressed, {total} runs",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
