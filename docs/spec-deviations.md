# Deliberate departures from ISO 32000-1

pdf_oxide follows ISO 32000-1:2008 (`docs/spec/pdf.md`). In the few places listed here it knowingly does something other than the literal text of the standard. Each entry gives:
- the clause and what it says;
- what the library does instead, and why;
- the option that changes it, if any;
- the code and the tests that pin the behaviour.

`tests/test_spec_deviations_point_at_real_code.rs` checks that every file and test named here exists. So when the code moves, this document has to move with it.

Add an entry whenever a new departure is confirmed. Each entry must point at code and a test.

---

## 1. DeviceCMYK to RGB

- **Clause:** §10.3.5 (informative). It gives the conversion `red = 1.0 − min(1.0, cyan + black)`, and likewise for green and blue.
- **What the library does:** `cmyk_to_rgb` in `src/color/mod.rs` interpolates between the measured colours of the process inks (the corners of the CMYK cube). So 100 % K is the ink's near-black `#231F20`, not `#000000`, and 100 % cyan is the cyan ink, not `#00FFFF`. This applies to fills, strokes, text, shadings and images whenever no colour management module is in use.
- **Why:** the formula treats the inks as ideal subtractive primaries. Rendered against a swatch set, it misses printed colour by a wide margin, while the process-ink model is within 1/255 across the gamut. MuPDF, pdfium and poppler also use ink-based conversions rather than the formula.
- **Option:** none. There is no switch to the formula.
- **Tests:**
  - `test_full_cyan_is_the_process_ink_in_a_fill_and_an_image` and `test_full_black_is_the_process_ink_in_a_fill_and_an_image` (`tests/test_device_cmyk_is_one_process_ink_model_everywhere.rs`);
  - `test_cmyk_black_is_the_measured_ink_corner_not_rgb_zero` (`tests/test_cmyk_forward_and_inverse_move_together.rs`).

## 2. A luminosity soft mask whose group paints nothing

- **Clause:** §11.6.5.2. The mask's group is composited over its `/BC` backdrop, black by default, so a group that paints nothing yields a mask of zero and hides the masked content entirely.
- **What the library does:** the renderer discards such a mask and reports that it did, so the content is drawn unmasked (`src/rendering/page_renderer.rs`).
- **Why:** a mask that hides everything is a producer's mistake far more often than an intent, and MuPDF, pdfium, poppler and Ghostscript discard it the same way. The report makes the decision visible.
- **Option:** `RenderOptions::strict_soft_masks = true` applies the mask literally. Either way, a discarded mask is reported.
- **Tests:** `test_an_empty_group_is_discarded_and_reported`, `test_strict_rendering_applies_the_empty_mask` and `test_a_black_group_masks_and_is_not_reported` (`tests/test_empty_luminosity_mask_is_reported.rs`).

## 3. A free cross-reference entry whose object is still in the file

- **Clauses:** §7.5.4: a free entry gives the generation the object number takes next. §7.3.10: a reference to an object that is not defined is the null object.
- **What the library does:**
  - In a file with a single revision, an object marked free while its `N G obj` body is still present is read as damage to the table. `PdfDocument::load_object` (`src/document.rs`) recovers the body, first from a scan of the file, then from the object streams (`recover_from_object_streams`).
  - An object that an incremental update frees is null, as the clauses say.
  - A redaction of a page drawn with an object read in this way is refused: another reader takes the object for null and may show the text elsewhere (`refuse_reading_past_the_table`, `src/editor/document_editor.rs`).
- **Why:** §7.5.6 lets a reader reconstruct a damaged cross-reference table, and a single table that marks a present object free is the usual shape of such damage. An update that frees an object is a deletion, and the deleted object stays deleted.
- **Option:** none.
- **Tests:**
  - `test_a_free_entry_with_its_body_still_present_is_recovered` (`tests/test_a_free_entry_with_its_body_still_present_is_recovered.rs`);
  - `test_an_object_freed_for_good_is_null` and `test_an_object_freed_to_a_later_generation_is_null` (`tests/test_freed_object_is_null.rs`).
