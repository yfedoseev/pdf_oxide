#!/usr/bin/env python3
"""Write the committed fuzz seed corpus: small synthetic PDFs, one construct each.

A fuzz run that starts from an empty corpus spends its budget rediscovering
the `%PDF` header, the xref table and the object syntax before it reaches a
content stream. These seeds start it past that: each is a valid document
built here from scratch (no third-party file), reaching a different part of
the reader.

    python3 tools/gen_fuzz_seeds.py      # rewrites fuzz/seeds/* and fuzz/seeds_raw/*

`fuzz/seeds/` holds the PDFs every page-level target starts from;
`fuzz/seeds_raw/<target>/` holds inputs for the targets that read something
other than a PDF (`fuzz_image_decoders`, `fuzz_encryption`).
"""

import hashlib
import os
import struct
import zlib


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "fuzz", "seeds")
RAW_OUT = os.path.join(ROOT, "fuzz", "seeds_raw")


def pdf(objects, trailer_extra=b"", version=b"1.7"):
    """A PDF with a classic xref table; `objects` are bodies for 1..n."""
    out = bytearray(b"%PDF-" + version + b"\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R %s>>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        trailer_extra,
        xref,
    )
    return bytes(out)


def flate(data):
    """`data` as a zlib stream of stored deflate blocks (RFC 1950, RFC 1951 §3.2.4).

    A compressor's output depends on the zlib build that ran it, so seeds
    compressed on one machine differ byte for byte from the same seeds made on
    another, and CI's check that the committed seeds match this generator could
    not hold. Stored blocks are fixed by the format: every machine writes the
    same bytes, and a reader still inflates them through FlateDecode.
    """
    out = bytearray(b"\x78\x01")
    blocks = [data[i : i + 0xFFFF] for i in range(0, len(data), 0xFFFF)] or [b""]
    for n, block in enumerate(blocks):
        out.append(1 if n == len(blocks) - 1 else 0)
        out += struct.pack("<HH", len(block), len(block) ^ 0xFFFF)
        out += block
    out += struct.pack(">I", zlib.adler32(data))
    return bytes(out)


def stream(dictionary, data, compress=False):
    if compress:
        data = flate(data)
        dictionary += b" /Filter /FlateDecode"
    return b"<< %s /Length %d >>\nstream\n" % (dictionary, len(data)) + data + b"\nendstream"


FONT = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"


def text_page():
    content = b"BT /F1 12 Tf 72 720 Td (Hello, world.) Tj 0 -14 Td [(Ker) -250 (ning)] TJ ET"
    return pdf(
        [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
            FONT,
            stream(b"", content, compress=True),
        ]
    )


def two_pages_outline_labels_struct():
    def page(contents, mcid):
        return (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /StructParents %d "
            b"/Resources << /Font << /F1 5 0 R >> >> /Contents %d 0 R >>" % (mcid, contents)
        )

    def content(text):
        return b"/P << /MCID 0 >> BDC BT /F1 14 Tf 72 700 Td (" + text + b") Tj ET EMC"

    return pdf(
        [
            b"<< /Type /Catalog /Pages 2 0 R /Outlines 8 0 R /MarkInfo << /Marked true >> "
            b"/StructTreeRoot 11 0 R /PageLabels << /Nums [0 << /S /r >> 1 << /S /D /St 1 >>] >> "
            b"/PageMode /UseOutlines /Lang (en-US) >>",
            b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
            page(6, 0),
            page(7, 1),
            FONT,
            stream(b"", content(b"First page")),
            stream(b"", content(b"Second page")),
            b"<< /Type /Outlines /First 9 0 R /Last 10 0 R /Count 2 >>",
            b"<< /Title (Chapter 1) /Parent 8 0 R /Next 10 0 R /Dest [3 0 R /XYZ 0 792 0] >>",
            b"<< /Title (Chapter 2) /Parent 8 0 R /Prev 9 0 R /Dest [4 0 R /Fit] /C [1 0 0] /F 2 >>",
            b"<< /Type /StructTreeRoot /K [12 0 R 13 0 R] /ParentTree 14 0 R >>",
            b"<< /Type /StructElem /S /P /P 11 0 R /Pg 3 0 R /K 0 >>",
            b"<< /Type /StructElem /S /P /P 11 0 R /Pg 4 0 R /K 0 >>",
            b"<< /Nums [0 [12 0 R] 1 [13 0 R]] >>",
        ]
    )


def object_stream_and_xref_stream():
    """PDF 1.5 cross-reference stream, objects packed in an object stream."""
    header = b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n"
    packed = [
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        FONT,
    ]
    numbers, bodies, offset = [], b"", 0
    for number, body in zip((2, 3, 4), packed, strict=False):
        numbers.append(b"%d %d" % (number, offset))
        bodies += body + b"\n"
        offset += len(body) + 1
    index = b" ".join(numbers) + b"\n"
    objstm = stream(b"/Type /ObjStm /N 3 /First %d" % len(index), index + bodies, compress=True)
    content = stream(b"", b"BT /F1 24 Tf 20 150 Td (Packed) Tj ET")

    out = bytearray(header)
    offsets = {}
    for number, body in ((1, b"<< /Type /Catalog /Pages 2 0 R >>"), (5, content), (6, objstm)):
        offsets[number] = len(out)
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref_offset = len(out)
    rows = [b"\x00" + (0).to_bytes(4, "big") + b"\xff\xff"]
    rows.append(b"\x01" + offsets[1].to_bytes(4, "big") + b"\x00\x00")
    for i in range(3):
        rows.append(b"\x02" + (6).to_bytes(4, "big") + i.to_bytes(2, "big"))
    rows.append(b"\x01" + offsets[5].to_bytes(4, "big") + b"\x00\x00")
    rows.append(b"\x01" + offsets[6].to_bytes(4, "big") + b"\x00\x00")
    rows.append(b"\x01" + xref_offset.to_bytes(4, "big") + b"\x00\x00")
    out += (
        b"7 0 obj\n"
        + stream(b"/Type /XRef /Size 8 /W [1 4 2] /Root 1 0 R", b"".join(rows), compress=True)
        + b"\nendobj\nstartxref\n%d\n%%%%EOF\n" % xref_offset
    )
    return bytes(out)


def image_and_vector_page():
    pixels = bytes(
        channel for y in range(8) for x in range(8) for channel in (x * 32 % 256, y * 32 % 256, 128)
    )
    content = (
        b"q 0.2 0.4 0.8 rg 50 50 200 100 re f Q "
        b"q 1 0 0 RG 4 w 50 200 m 250 260 l S Q "
        b"q 100 0 0 100 300 300 cm /Im1 Do Q"
    )
    return pdf(
        [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /XObject << /Im1 4 0 R >> >> /Contents 5 0 R "
            b"/Annots [6 0 R] >>",
            stream(
                b"/Type /XObject /Subtype /Image /Width 8 /Height 8 "
                b"/ColorSpace /DeviceRGB /BitsPerComponent 8",
                pixels,
                compress=True,
            ),
            stream(b"", content),
            b"<< /Type /Annot /Subtype /Link /Rect [50 50 250 150] "
            b"/A << /S /URI /URI (https://example.com/) >> >>",
        ]
    )


def signature_field():
    """A signature field whose /Contents is a placeholder, with a /ByteRange."""
    contents = b"<" + b"30" + b"0" * 126 + b">"
    return pdf(
        [
            b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] /SigFlags 3 >> >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [4 0 R] >>",
            b"<< /Type /Annot /Subtype /Widget /FT /Sig /T (Signature1) /Rect [0 0 0 0] "
            b"/P 3 0 R /V 5 0 R >>",
            b"<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached "
            b"/ByteRange [0 100 300 50] /Contents " + contents + b" /M (D:20240101000000Z) >>",
        ]
    )


def xmp_metadata_and_info():
    xmp = (
        b'<?xpacket begin="\xef\xbb\xbf" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
        b'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        b'<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/">'
        b'<dc:title><rdf:Alt><rdf:li xml:lang="x-default">Seed &amp; title</rdf:li>'
        b"</rdf:Alt></dc:title></rdf:Description></rdf:RDF></x:xmpmeta>"
        b'<?xpacket end="w"?>'
    )
    return pdf(
        [
            b"<< /Type /Catalog /Pages 2 0 R /Metadata 4 0 R "
            b"/OCProperties << /OCGs [5 0 R] /D << /OFF [5 0 R] >> >> >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>",
            stream(b"/Type /Metadata /Subtype /XML", xmp),
            b"<< /Type /OCG /Name (Hidden layer) >>",
            b"<< /Title (Seed \\(escaped\\)) /Author <FEFF00410042> "
            b"/CreationDate (D:20240101120000+01'00') >>",
        ],
        trailer_extra=b"/Info 6 0 R ",
    )


# --- Image filters -------------------------------------------------------
#
# Each image seed carries a tiny bitstream that decodes to a known picture,
# so a fuzz run starts inside the decoder rather than at the filter name, and
# `tests/test_fuzz_seeds_reach_their_decoders.rs` can check that it does.
# The 8 x 8 test picture used by the bi-level codecs: every row is two white
# pixels, four black, two white.


def image_page(images, width=8, height=8):
    """One page drawing each image XObject in a 100 x 100 square, left to right."""
    names = b" ".join(b"/Im%d %d 0 R" % (i, 4 + i) for i in range(len(images)))
    content = b" ".join(
        b"q 100 0 0 100 %d 100 cm /Im%d Do Q" % (50 + 150 * i, i) for i in range(len(images))
    )
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /XObject << " + names + b" >> >> /Contents %d 0 R >>" % (4 + len(images)),
    ]
    for dictionary, data in images:
        objects.append(
            stream(
                b"/Type /XObject /Subtype /Image /Width %d /Height %d " % (width, height)
                + dictionary,
                data,
            )
        )
    objects.append(stream(b"", content))
    return pdf(objects)


def segment(number, kind, data):
    """A JBIG2 segment (T.88 7.2): one-byte page association, no referred-to segments."""
    return struct.pack(">IBBBI", number, kind, 0, 1, len(data)) + data


# The two-white, four-black, two-white rows as a T.6 (Group 4 / MMR) stream:
# horizontal mode (white 2, black 4) then V0 for the first row, three V0 codes
# for each row after it. Exactly 32 bits.
G4_BARS = bytes([0x2E, 0xFF, 0xFF, 0xFF])

# The same rows as T.4 one-dimensional (Modified Huffman) codes: white 2
# `0111`, black 4 `011`, white 2 `0111` per row, no EOL, padded with zeros.
G3_BARS = int("01110110111" * 8 + "0" * 8, 2).to_bytes(12, "big")[:11]


def ccitt_images():
    """A Group 4 and a Group 3 (one-dimensional) CCITTFaxDecode image.

    `/BlackIs1` is left false, so the filter writes black runs as 0 bits,
    which `/DeviceGray` paints black (Table 11).
    """

    def parms(k):
        return (
            b"/ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /CCITTFaxDecode "
            b"/DecodeParms << /K %d /Columns 8 /Rows 8 >>" % k
        )

    return image_page([(parms(-1), G4_BARS), (parms(0), G3_BARS)])


JBIG2_PAGE_INFO = segment(0, 48, struct.pack(">IIIIBH", 8, 8, 0, 0, 0, 0))
JBIG2_REGION = struct.pack(">IIIIB", 8, 8, 0, 0, 0)
# An immediate generic region, MMR-coded: the bars again.
JBIG2_MMR = segment(1, 38, JBIG2_REGION + b"\x01" + G4_BARS)
# GBTEMPLATE 0 with its four nominal adaptive pixels; any bytes are a valid
# arithmetic-coded payload, these end with the 0xFFAC marker.
JBIG2_ARITHMETIC = segment(
    1,
    38,
    JBIG2_REGION
    + b"\x00"
    + bytes([3, 0xFF, 0xFD, 0xFF, 2, 0xFE, 0xFE, 0xFE])
    + bytes([0x5A, 0xC3, 0x0F, 0x96, 0xFF, 0xAC]),
)


def jbig2_images():
    """Two embedded JBIG2 streams: an MMR generic region and an arithmetic-coded one."""
    mmr = JBIG2_PAGE_INFO + JBIG2_MMR
    arithmetic = JBIG2_PAGE_INFO + JBIG2_ARITHMETIC
    parms = b"/ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /JBIG2Decode"
    return image_page([(parms, mmr), (parms, arithmetic)])


def dct_grey():
    """A baseline JPEG: one 8 x 8 grey block whose only coefficient is DC 64 (grey 136)."""

    def marker(code, payload):
        return bytes([0xFF, code]) + struct.pack(">H", len(payload) + 2) + payload

    quant = bytes([0]) + bytes([64] + [1] * 63)
    frame = struct.pack(">BHHB", 8, 8, 8, 1) + bytes([1, 0x11, 0])

    def one_code(table, symbol):
        return bytes([table, 1] + [0] * 15 + [symbol])

    scan = bytes([1, 1, 0x00, 0, 63, 0])
    # DC: code `0` = category 1, value bit `1` (+1); AC: code `0` = EOB.
    entropy = bytes([0b01011111])
    jpeg = (
        b"\xff\xd8"
        + marker(0xDB, quant)
        + marker(0xC0, frame)
        + marker(0xC4, one_code(0x00, 1))
        + marker(0xC4, one_code(0x10, 0))
        + marker(0xDA, scan)
        + entropy
        + b"\xff\xd9"
    )
    return jpeg


def dct_image():
    return image_page(
        [(b"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /DCTDecode", dct_grey())]
    )


def jpx_grey():
    """A raw J2K codestream: one 8-bit component, one tile, one empty packet (grey 128)."""

    def marker(code, payload):
        return bytes([0xFF, code]) + struct.pack(">H", len(payload) + 2) + payload

    siz = struct.pack(">HIIIIIIIIH", 0, 8, 8, 0, 0, 8, 8, 0, 0, 1) + bytes([7, 1, 1])
    # No wavelet levels, 64 x 64 code blocks, the reversible 5/3 transform.
    cod = bytes([0, 0]) + struct.pack(">H", 1) + bytes([0, 0, 4, 4, 0, 1])
    qcd = bytes([0x40, 8 << 3])
    packet = b"\x00"  # a zero-length packet: every coefficient is zero
    tile_part_length = 12 + 2 + len(packet)
    sot = marker(0x90, struct.pack(">HIBB", 0, tile_part_length, 0, 1))
    codestream = (
        b"\xff\x4f"
        + marker(0x51, siz)
        + marker(0x52, cod)
        + marker(0x5C, qcd)
        + sot
        + b"\xff\x93"
        + packet
        + b"\xff\xd9"
    )
    return codestream


def jpx_image():
    return image_page(
        [(b"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /JPXDecode", jpx_grey())]
    )


# --- Standard security handler -------------------------------------------
#
# Encrypted seeds with an empty user password (so the reader opens them
# without one) and the owner password `owner`, at each revision a reader
# meets: R2 (RC4, 40-bit), R3 (RC4, 128-bit), R4 (AESV2) and R6 (AESV3).
# The algorithms are ISO 32000-1 §7.6.3.3 and ISO 32000-2 §7.6.4.3.4; the
# ciphers are written out here because the standard library has none.

PAD = bytes.fromhex("28BF4E5E4E758A4164004E56FFFA01082E2E00B6D0683E802F0CA9FE6453697A")
FILE_ID = bytes(range(16))
OWNER_PASSWORD = b"owner"
PERMISSIONS = -4


def rc4(key, data):
    box = list(range(256))
    j = 0
    for i in range(256):
        j = (j + box[i] + key[i % len(key)]) % 256
        box[i], box[j] = box[j], box[i]
    out = bytearray()
    i = j = 0
    for byte in data:
        i = (i + 1) % 256
        j = (j + box[i]) % 256
        box[i], box[j] = box[j], box[i]
        out.append(byte ^ box[(box[i] + box[j]) % 256])
    return bytes(out)


def _aes_sbox():
    box, p, q = [0] * 256, 1, 1
    while True:
        p ^= (p << 1) ^ (0x1B if p & 0x80 else 0)
        p &= 0xFF
        q ^= q << 1
        q ^= q << 2
        q ^= q << 4
        q &= 0xFF
        if q & 0x80:
            q ^= 0x09

        def rotl(x, s):
            return ((x << s) | (x >> (8 - s))) & 0xFF

        box[p] = q ^ rotl(q, 1) ^ rotl(q, 2) ^ rotl(q, 3) ^ rotl(q, 4) ^ 0x63
        if p == 1:
            break
    box[0] = 0x63
    return box


SBOX = _aes_sbox()


def _xtime(x):
    return ((x << 1) ^ 0x1B) & 0xFF if x & 0x80 else x << 1


def _aes_round_keys(key):
    nk = len(key) // 4
    rounds = nk + 6
    words = [list(key[4 * i : 4 * i + 4]) for i in range(nk)]
    rcon = 1
    for i in range(nk, 4 * (rounds + 1)):
        word = list(words[i - 1])
        if i % nk == 0:
            word = [SBOX[b] for b in word[1:] + word[:1]]
            word[0] ^= rcon
            rcon = _xtime(rcon)
        elif nk > 6 and i % nk == 4:
            word = [SBOX[b] for b in word]
        words.append([a ^ b for a, b in zip(words[i - nk], word, strict=False)])
    return [sum(words[4 * r : 4 * r + 4], []) for r in range(rounds + 1)]


def aes_block(round_keys, block):
    state = [a ^ b for a, b in zip(block, round_keys[0], strict=False)]
    for r in range(1, len(round_keys)):
        state = [SBOX[b] for b in state]
        state = [state[(i + 4 * (i % 4)) % 16] for i in range(16)]  # ShiftRows
        if r != len(round_keys) - 1:
            mixed = []
            for c in range(4):
                a = state[4 * c : 4 * c + 4]
                t = a[0] ^ a[1] ^ a[2] ^ a[3]
                mixed += [a[i] ^ t ^ _xtime(a[i] ^ a[(i + 1) % 4]) for i in range(4)]
            state = mixed
        state = [a ^ b for a, b in zip(state, round_keys[r], strict=False)]
    return bytes(state)


def aes_cbc(key, iv, data, pad=True):
    if pad:
        n = 16 - len(data) % 16
        data += bytes([n]) * n
    round_keys, out, previous = _aes_round_keys(key), b"", iv
    for i in range(0, len(data), 16):
        previous = aes_block(
            round_keys, bytes(a ^ b for a, b in zip(data[i : i + 16], previous, strict=False))
        )
        out += previous
    return out


def _md5(data):
    return hashlib.md5(data).digest()


def legacy_security(revision):
    """O, U and the file key for R2-R4 (Algorithms 2, 3, 4 and 5)."""
    n = 5 if revision == 2 else 16
    digest = _md5((OWNER_PASSWORD + PAD)[:32])
    if revision >= 3:
        for _ in range(50):
            digest = _md5(digest[:n])
    owner = rc4(digest[:n], PAD)
    if revision >= 3:
        for i in range(1, 20):
            owner = rc4(bytes(b ^ i for b in digest[:n]), owner)
    key = _md5(PAD + owner + struct.pack("<i", PERMISSIONS) + FILE_ID)
    if revision >= 3:
        for _ in range(50):
            key = _md5(key[:n])
    key = key[:n]
    if revision == 2:
        user = rc4(key, PAD)
    else:
        user = rc4(key, _md5(PAD + FILE_ID))
        for i in range(1, 20):
            user = rc4(bytes(b ^ i for b in key), user)
        user += bytes(16)
    return owner, user, key


def r6_hash(password, salt, user_key=b""):
    """ISO 32000-2 Algorithm 2.B."""
    k = hashlib.sha256(password + salt + user_key).digest()
    i = 0
    while True:
        e = aes_cbc(k[:16], k[16:32], (password + k + user_key) * 64, pad=False)
        k = (hashlib.sha256, hashlib.sha384, hashlib.sha512)[int.from_bytes(e[:16], "big") % 3](
            e
        ).digest()
        i += 1
        if i >= 64 and e[-1] <= i - 32:
            return k[:32]


def r6_security():
    """U, UE, O, OE, Perms and the file key for R6 (Algorithms 8, 9 and 10)."""
    key = bytes(range(0x40, 0x60))
    user_salts = b"uvsaltXX" + b"uksaltXX"
    user = r6_hash(b"", user_salts[:8]) + user_salts
    user_key = aes_cbc(r6_hash(b"", user_salts[8:]), bytes(16), key, pad=False)
    owner_salts = b"ovsaltXX" + b"oksaltXX"
    owner = r6_hash(OWNER_PASSWORD, owner_salts[:8], user) + owner_salts
    owner_key = aes_cbc(r6_hash(OWNER_PASSWORD, owner_salts[8:], user), bytes(16), key, pad=False)
    perms = struct.pack("<i", PERMISSIONS) + b"\xff\xff\xff\xffTadb" + b"seed"
    perms = aes_cbc(key, bytes(16), perms, pad=False)
    return user, user_key, owner, owner_key, perms, key


def encrypted_document(revision):
    """Text page plus an /Info title, every string and stream encrypted."""

    def hexed(data):
        return b"<" + data.hex().encode() + b">"

    if revision == 6:
        user, user_key, owner, owner_key, perms, key = r6_security()
        encrypt = (
            b"<< /Filter /Standard /V 5 /R 6 /Length 256 /P %d "
            b"/CF << /StdCF << /CFM /AESV3 /AuthEvent /DocOpen /Length 32 >> >> "
            b"/StmF /StdCF /StrF /StdCF /O %s /U %s /OE %s /UE %s /Perms %s >>"
            % (
                PERMISSIONS,
                hexed(owner),
                hexed(user),
                hexed(owner_key),
                hexed(user_key),
                hexed(perms),
            )
        )

        def object_key(number):
            return key
    else:
        owner, user, key = legacy_security(revision)
        if revision == 4:
            encrypt = (
                b"<< /Filter /Standard /V 4 /R 4 /Length 128 /P %d "
                b"/CF << /StdCF << /CFM /AESV2 /AuthEvent /DocOpen /Length 16 >> >> "
                b"/StmF /StdCF /StrF /StdCF /O %s /U %s >>"
                % (PERMISSIONS, hexed(owner), hexed(user))
            )
        else:
            encrypt = b"<< /Filter /Standard /V %d /R %d /Length %d /P %d /O %s /U %s >>" % (
                1 if revision == 2 else 2,
                revision,
                40 if revision == 2 else 128,
                PERMISSIONS,
                hexed(owner),
                hexed(user),
            )
        salt = b"sAlT" if revision == 4 else b""

        def object_key(number):
            return _md5(key + struct.pack("<I", number)[:3] + b"\0\0" + salt)[
                : min(len(key) + 5, 16)
            ]

    def cipher(number, data):
        if revision >= 4:
            iv = bytes((number * 17 + i) % 256 for i in range(16))
            return iv + aes_cbc(object_key(number), iv, data)
        return rc4(object_key(number), data)

    content = flate(b"BT /F1 12 Tf 72 720 Td (Encrypted text.) Tj ET")
    sealed = cipher(5, content)
    return pdf(
        [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
            FONT,
            b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(sealed)
            + sealed
            + b"\nendstream",
            b"<< /Title " + hexed(cipher(6, b"Encrypted title")) + b" >>",
            encrypt,
        ],
        trailer_extra=b"/Info 6 0 R /Encrypt 7 0 R /ID [%s %s] " % (hexed(FILE_ID), hexed(FILE_ID)),
    )


SEEDS = {
    "text_page.pdf": text_page,
    "two_pages_outline_labels_struct.pdf": two_pages_outline_labels_struct,
    "object_stream_and_xref_stream.pdf": object_stream_and_xref_stream,
    "image_and_vector_page.pdf": image_and_vector_page,
    "signature_field.pdf": signature_field,
    "xmp_metadata_and_info.pdf": xmp_metadata_and_info,
    "ccitt_group4_and_group3_images.pdf": ccitt_images,
    "jbig2_mmr_and_arithmetic_images.pdf": jbig2_images,
    "dct_image.pdf": dct_image,
    "jpx_image.pdf": jpx_image,
    "encrypted_rc4_40_r2.pdf": lambda: encrypted_document(2),
    "encrypted_rc4_128_r3.pdf": lambda: encrypted_document(3),
    "encrypted_aesv2_r4.pdf": lambda: encrypted_document(4),
    "encrypted_aesv3_r6.pdf": lambda: encrypted_document(6),
}


# Seeds for the targets whose input is not a PDF, by target. The layouts are
# documented at the top of each target's source.


def image_decoder_seeds():
    """`fuzz_image_decoders`: filter, width - 1, height - 1, parameters, stream."""

    def header(kind, parameters):
        return bytes([kind, 7, 7, parameters])

    return {
        "dct_grey.bin": header(0, 0) + dct_grey(),
        "ccitt_group4_bars.bin": header(1, 0b00) + G4_BARS,
        "ccitt_group3_bars.bin": header(1, 0b01) + G3_BARS,
        "jbig2_mmr_bars.bin": header(2, 0) + JBIG2_PAGE_INFO + JBIG2_MMR,
        "jbig2_arithmetic.bin": header(2, 0) + JBIG2_PAGE_INFO + JBIG2_ARITHMETIC,
        # The page information segment goes to the globals stream.
        "jbig2_with_globals.bin": header(3, len(JBIG2_PAGE_INFO)) + JBIG2_PAGE_INFO + JBIG2_MMR,
        "jpx_grey.bin": header(4, 1) + jpx_grey(),
    }


def encryption_seeds():
    """`fuzz_encryption`: a password against a committed seed, or a whole dictionary."""
    # Even first byte: (byte >> 1) picks R2, R3, R4 or R6; the rest is the password.
    seeds = {}
    for index, revision in enumerate((2, 3, 4, 6)):
        seeds[f"r{revision}_empty_password.bin"] = bytes([index << 1])
        seeds[f"r{revision}_owner_password.bin"] = bytes([index << 1]) + OWNER_PASSWORD
    r6 = bytes([3 << 1])
    # SASLprep (RFC 4013): a soft hyphen maps to nothing, so this is `owner`;
    # a compatibility character normalises (NFKC); a control character is
    # prohibited; right-to-left text mixed with left-to-right is refused; a
    # byte string that is not UTF-8 is used as it is; a long password is
    # truncated to 127 bytes.
    seeds["r6_soft_hyphen_owner.bin"] = r6 + "ow\u00adner".encode()
    seeds["r6_nfkc_roman_numeral.bin"] = r6 + "\u2168".encode()
    seeds["r6_prohibited_control.bin"] = r6 + b"pass\x07word"
    seeds["r6_mixed_direction.bin"] = r6 + "\u05d0a\u05d1".encode()
    seeds["r6_not_utf8.bin"] = r6 + b"\xff\xfe\xfd"
    seeds["r6_long_password.bin"] = r6 + "\u00e9".encode() * 100

    # Odd first byte: V, R, Length / 8, -P - 1, crypt filter method, then
    # O, U, OE, UE, Perms, the file ID and the password as length-prefixed
    # strings, then ciphertext.
    def dictionary(v, r, length, method, strings, password, ciphertext):
        out = bytes([1, v, r, length, -PERMISSIONS - 1, method])
        for value in strings + [FILE_ID, password]:
            out += bytes([len(value)]) + value
        return out + ciphertext

    owner, user, _ = legacy_security(4)
    seeds["dictionary_aesv2_r4.bin"] = dictionary(
        4, 4, 16, 2, [owner, user, b"", b"", b""], b"", bytes(range(32))
    )
    user, user_key, owner, owner_key, perms, _ = r6_security()
    seeds["dictionary_aesv3_r6.bin"] = dictionary(
        5, 6, 32, 3, [owner, user, owner_key, user_key, perms], b"", bytes(range(48))
    )
    return seeds


RAW_SEEDS = {
    "fuzz_image_decoders": image_decoder_seeds,
    "fuzz_encryption": encryption_seeds,
}


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, build in SEEDS.items():
        with open(os.path.join(OUT, name), "wb") as f:
            f.write(build())
    print(f"wrote {len(SEEDS)} seeds to {os.path.relpath(OUT, ROOT)}")
    for target, build in RAW_SEEDS.items():
        directory = os.path.join(RAW_OUT, target)
        os.makedirs(directory, exist_ok=True)
        seeds = build()
        for name, data in seeds.items():
            with open(os.path.join(directory, name), "wb") as f:
                f.write(data)
        print(f"wrote {len(seeds)} seeds to {os.path.relpath(directory, ROOT)}")


if __name__ == "__main__":
    main()
