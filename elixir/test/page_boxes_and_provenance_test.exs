defmodule PdfOxidePageBoxesAndProvenanceTest do
  # An open document reads each page's boundary boxes without an editor, and a
  # page element says how its text was mapped to Unicode.
  use ExUnit.Case, async: true

  @provenances ~w(to_unicode encoding predefined_cmap embedded_cmap actual_text fallback)

  setup do
    {:ok, pdf} = PdfOxide.from_markdown("# Boxes\n\nBody.\n")
    {:ok, bytes} = PdfOxide.to_bytes(pdf)
    {:ok, doc} = PdfOxide.open_from_bytes(bytes)
    {:ok, doc: doc}
  end

  test "every page box reads as a Bbox and defaults to the media box", %{doc: doc} do
    assert {:ok, %PdfOxide.Bbox{width: w, height: h} = media} = PdfOxide.media_box(doc, 0)
    assert w > 0 and h > 0
    assert {:ok, ^media} = PdfOxide.crop_box(doc, 0)
    assert {:ok, ^media} = PdfOxide.art_box(doc, 0)
    assert {:ok, ^media} = PdfOxide.bleed_box(doc, 0)
    assert {:ok, ^media} = PdfOxide.trim_box(doc, 0)
  end

  test "a page box of a page the document lacks is an error", %{doc: doc} do
    assert {:error, _} = PdfOxide.media_box(doc, 99)
    assert_raise ArgumentError, fn -> PdfOxide.trim_box(doc, -1) end
  end

  test "an element carries its Unicode provenance", %{doc: doc} do
    assert {:ok, elems} = PdfOxide.page_elements(doc, 0)
    assert {:ok, prov} = PdfOxide.element_provenance(elems, 0)
    assert prov in @provenances
    PdfOxide.element_list_close(elems)
  end
end
