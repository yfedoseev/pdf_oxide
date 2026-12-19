defmodule PdfOxidePageImageHandlesTest do
  # The images a page paints are listed with their size and placement without
  # decoding them. Surface only: the reading is tested in Rust.
  use ExUnit.Case, async: true

  @fixture Path.expand("../../tests/fixtures/image_placements.pdf", __DIR__)

  test "page image handles list the painted images" do
    assert {:ok, doc} = PdfOxide.open(@fixture)
    assert {:ok, [first, turned, inline]} = PdfOxide.page_image_handles(doc, 0)
    assert %PdfOxide.ImageHandle{width: 16, height: 16, bits_per_component: 8} = first
    assert first.colorspace == "DeviceGray"
    assert first.matrix == [200.0, 0.0, 0.0, 100.0, 50.0, 60.0]
    assert first.bbox == %PdfOxide.Bbox{x: 50.0, y: 60.0, width: 200.0, height: 100.0}
    assert turned.rotation == 90
    refute first.inline
    assert inline.inline
    assert {:error, _} = PdfOxide.page_image_handles(doc, 9)
  end
end
