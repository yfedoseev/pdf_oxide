defmodule PdfOxideBangVariantsTest do
  use ExUnit.Case, async: true

  @fixture Path.expand("../../tests/fixtures/hello_structure.pdf", __DIR__)

  test "a bang variant returns the value the plain one wraps" do
    doc = PdfOxide.open!(@fixture)
    assert %PdfOxide.Document{} = doc
    assert PdfOxide.page_count!(doc) >= 1
    assert PdfOxide.extract_text!(doc, 0) =~ "Hello"
    assert PdfOxide.to_markdown!(doc, 0) =~ "Hello"
    assert [%PdfOxide.Word{text: "Hello"} | _] = PdfOxide.extract_words!(doc, 0)
    assert %PdfOxide.RenderedImage{} = PdfOxide.render_page!(doc, 0)
  end

  test "a bang variant raises PdfOxide.Error naming the operation and the code" do
    doc = PdfOxide.open!(@fixture)
    error = assert_raise PdfOxide.Error, fn -> PdfOxide.extract_text!(doc, 99) end
    assert error.op == "extract_text"
    assert is_integer(error.code) and error.code != 0
    assert Exception.message(error) =~ "extract_text"
  end

  test "a page that does not exist is an error, never an empty result" do
    {:ok, doc} = PdfOxide.open(@fixture)
    assert {:error, code} = PdfOxide.extract_text(doc, 99)
    assert is_integer(code) and code != 0
    assert {:error, ^code} = PdfOxide.to_markdown(doc, 99)
    assert {:error, ^code} = PdfOxide.to_plain_text(doc, 99)
    assert {:error, ^code} = PdfOxide.to_html(doc, 99)
  end

  test "opening a missing file with the bang variant raises" do
    error = assert_raise PdfOxide.Error, fn -> PdfOxide.open!("/no/such/dir/x.pdf") end
    assert error.op == "open"
  end

  test "the builders have bang variants too" do
    pdf = PdfOxide.from_markdown!("# Title\n\nBody\n")
    assert <<"%PDF", _::binary>> = PdfOxide.to_bytes!(pdf)
  end
end
