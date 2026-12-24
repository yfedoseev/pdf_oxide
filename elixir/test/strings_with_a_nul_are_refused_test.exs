defmodule PdfOxideStringsWithANulAreRefusedTest do
  # The core reads a string up to its first NUL. One with a NUL inside raises
  # ArgumentError: passed on, a password would be cut short (to nothing, when
  # it starts with the NUL) and a path would name another file.
  use ExUnit.Case, async: true

  setup do
    {:ok, pdf} = PdfOxide.from_text("private text")
    {:ok, bytes} = PdfOxide.to_bytes(pdf)
    {:ok, pdf: pdf, bytes: bytes}
  end

  test "an encryption password", %{bytes: bytes} do
    {:ok, editor} = PdfOxide.open_editor_from_bytes(bytes)

    assert_raise ArgumentError, fn ->
      PdfOxide.editor_save_encrypted_to_bytes(editor, <<0, "secret">>, "owner")
    end

    assert_raise ArgumentError, fn ->
      PdfOxide.editor_save_encrypted_to_bytes(editor, "user", <<"ow", 0, "ner">>)
    end

    PdfOxide.close(editor)
  end

  test "a path, and nothing is written", %{pdf: pdf} do
    path = Path.join(System.tmp_dir!(), "nul_#{System.unique_integer([:positive])}.pdf")
    assert_raise ArgumentError, fn -> PdfOxide.save(pdf, path <> <<0>> <> ".txt") end
    assert_raise ArgumentError, fn -> PdfOxide.open(path <> <<0>> <> ".txt") end
    refute File.exists?(path)
  end

  test "an optional string, which may still be absent" do
    {:ok, builder} = PdfOxide.builder()
    {:ok, page} = PdfOxide.builder_letter_page(builder)

    assert_raise ArgumentError, fn ->
      PdfOxide.page_text_field(page, "name", 10, 10, 50, 20, <<"a", 0, "b">>)
    end

    assert :ok = PdfOxide.page_text_field(page, "name", 10, 10, 50, 20)
    assert :ok = PdfOxide.page_text_field(page, "other", 10, 40, 50, 20, nil)
  end

  test "but not bytes, which have a length", %{bytes: bytes} do
    assert {:ok, doc} = PdfOxide.open_from_bytes(bytes <> <<"\n%", 0, "\n">>)
    assert {:ok, text} = PdfOxide.extract_text(doc, 0)
    assert text =~ "private text"
  end
end
