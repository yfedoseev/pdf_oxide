# Specifications in this directory

`pdf.md` is **ISO 32000-1:2008 (PDF 1.7)**, and it is the only specification
vendored here. It is what the cite-the-clause rule in `CONTRIBUTING.md` means:
a fix to PDF 1.7 behaviour quotes the sentence it relies on from this file.

ISO 32000-2:2020 (PDF 2.0) is not vendored. The PDF Association distributes it
at no charge, but its licence does not let it be redistributed in this
repository. A fix to behaviour that exists only in PDF 2.0 therefore cannot
quote an in-repo clause, and it carries this evidence instead:

1. the ISO 32000-2:2020 clause number, stated as such (`ISO 32000-2:2020
   §7.6.4.3.4`), never a bare `§` that a reader would look up in `pdf.md`;
2. the sentence relied on, quoted in the PR description rather than in the
   code, from a copy the contributor actually read;
3. where the same rule is also in ISO 32000-1, the ISO 32000-1 clause instead —
   PDF 2.0 restates most of PDF 1.7, and a clause a reader can open beats one
   they cannot.

## Where the code cites ISO 32000-2

Audited when this file was written (45 citations in `src/`):

| what is cited | sites | status |
|---|---|---|
| AES-256 key derivation, revisions 5 and 6: Algorithms 2.A, 2.B, 8, 9, 11 (§7.6.4.3–7.6.4.4) | `encryption/algorithms.rs`, `encryption/{handler,mod,write_handler}.rs`, `editor/document_editor.rs` | **Load-bearing, PDF 2.0 only** (also Adobe Extension Level 3). No in-repo clause exists. |
| Document Security Store, `/VRI`, document timestamps (§12.8.4.3, §12.8.5) | `signatures/pades/*`, `signatures/{mod,sign_bytes}.rs`, `ffi.rs`, `python.rs`, `wasm.rs` | **Load-bearing, PDF 2.0 only** (with ETSI EN 319 142-1). |
| `Redaction` artifact tags | `redaction/options.rs` | PDF 2.0 only. |
| Predefined CIDFonts / CMaps a processor must support (§9.7.5.2) | `fonts/*`, `rendering/text_rasterizer.rs` | The predefined CMaps are ISO 32000-1 §9.7.5.2 too (`pdf.md` "Predefined CMaps"); the "shall support" wording cited is PDF 2.0's. |
| Indexed images take `BitsPerComponent` 1, 2, 4 or 8 (§8.9.5.1) | `extractors/images.rs` | PDF 2.0's statement; ISO 32000-1's Table 89 lists the values without the Indexed restriction in that form. |
| Text strings, PDFDocEncoding or UTF-16BE (§7.9.2) | `object.rs`, `writer/object_serializer.rs` | Re-anchored to ISO 32000-1 §7.9.2.2, which says the same. |
| Transparency, rendering references (§11.4) | `rendering/sidecar.rs`, `rendering/resolution/mod.rs` | Cited alongside ISO 32000-1 §11.4, which carries the rule. |
| BrotliDecode | `decoders/brotli.rs` | **Miscited**: Brotli is not a standard filter of ISO 32000-2:2020 as published; it is a later extension. Corrected in the module doc. |
| "Object streams shall not be encrypted" (§7.6.3) | `document.rs` (three sites) | **Wrong**: ISO 32000-1 §7.6.1 says the opposite — strings inside a compressed object stream are not encrypted separately *because the stream itself is encrypted*; only the cross-reference stream is exempt (§7.5.8.2). `load_compressed_object` already follows §7.5.7; the three sites that still repeat the wrong rule are tracked as a defect of their own. |
