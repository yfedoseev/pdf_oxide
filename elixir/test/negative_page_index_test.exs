defmodule PdfOxideNegativePageIndexTest do
  # A page index is 0-based and never negative: a document read with a
  # negative index is an argument error, as an editor call's is, not a read
  # the library is left to refuse.
  use ExUnit.Case, async: true

  setup do
    {:ok, pdf} = PdfOxide.from_text("negative page index")
    {:ok, bytes} = PdfOxide.to_bytes(pdf)
    {:ok, doc} = PdfOxide.open_from_bytes(bytes)
    {:ok, doc: doc}
  end

  test "text reads refuse a negative page index", %{doc: doc} do
    assert_raise ArgumentError, fn -> PdfOxide.extract_text(doc, -1) end
    assert_raise ArgumentError, fn -> PdfOxide.to_markdown(doc, -1) end
  end

  test "element reads refuse a negative page index", %{doc: doc} do
    assert_raise ArgumentError, fn -> PdfOxide.extract_chars(doc, -1) end
  end

  test "page zero still reads", %{doc: doc} do
    assert {:ok, text} = PdfOxide.extract_text(doc, 0)
    assert text =~ "negative"
  end
end
