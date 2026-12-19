defmodule PdfOxideLayersInksAndLibraryVersionTest do
  # A document's layers and a page's inks read as lists of names, and the
  # binding reports the version of the native library it is linked against.
  # Surface only: the semantics are tested in Rust.
  use ExUnit.Case, async: true

  setup do
    {:ok, pdf} = PdfOxide.from_markdown("# Layers\n\nBody.\n")
    {:ok, bytes} = PdfOxide.to_bytes(pdf)
    {:ok, doc} = PdfOxide.open_from_bytes(bytes)
    {:ok, doc: doc}
  end

  test "a document without optional content has no layers", %{doc: doc} do
    assert {:ok, []} = PdfOxide.layers(doc)
  end

  test "a page painted in process colours names no inks", %{doc: doc} do
    assert {:ok, []} = PdfOxide.page_inks(doc, 0)
    assert {:error, _} = PdfOxide.page_inks(doc, 99)
  end

  test "the library version is the package's version" do
    assert {:ok, version} = PdfOxide.library_version()
    assert version == to_string(Application.spec(:pdf_oxide, :vsn))
  end
end
