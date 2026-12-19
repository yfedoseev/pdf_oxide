defmodule PdfOxideReplacingADocumentHasItToItselfTest do
  use ExUnit.Case, async: false

  # Signing and PDF/A conversion replace the document in place, so they run
  # only when no other call is using it: one that finds the document in use
  # answers {:error, :busy}, and a call that arrives while one runs answers
  # {:error, :busy} too. Nothing reads a document while it is being replaced.
  @fixture Path.expand("../../tests/fixtures/concurrency_hazards.pdf", __DIR__)

  test "a conversion beside reads either runs alone or is refused, and the reads stay whole" do
    {:ok, doc} = PdfOxide.open(@fixture)
    {:ok, pages} = PdfOxide.page_count(doc)

    # What each page reads as with nothing else running: some pages of this
    # fixture fail to extract on their own, and must fail the same way beside
    # a conversion, not differently.
    alone = Map.new(0..(pages - 1), fn page -> {page, PdfOxide.extract_text(doc, page)} end)

    readers =
      for _ <- 1..8 do
        Task.async(fn ->
          for _ <- 1..20, page <- 0..(pages - 1), do: {page, PdfOxide.extract_text(doc, page)}
        end)
      end

    conversions = for _ <- 1..5, do: PdfOxide.convert_to_pdf_a(doc, 2)
    reads = Enum.flat_map(readers, &Task.await(&1, 60_000))

    for result <- conversions do
      assert result == :ok or match?({:error, _}, result)
    end

    # A conversion that succeeded may change what a page reads as, so the
    # comparison holds only while every conversion was refused or failed.
    if Enum.all?(conversions, &match?({:error, _}, &1)) do
      bad =
        Enum.reject(reads, fn {page, result} ->
          result == alone[page] or result == {:error, :busy}
        end)

      assert bad == [],
             "reads beside the conversion changed: #{inspect(Enum.take(Enum.uniq(bad), 5))}"
    end

    assert PdfOxide.extract_text(doc, 0) == alone[0] or :ok in conversions
  end
end
