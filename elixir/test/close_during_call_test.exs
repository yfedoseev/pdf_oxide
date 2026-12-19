defmodule PdfOxideCloseDuringCallTest do
  use ExUnit.Case, async: false

  # A close on one scheduler while dirty NIFs on others still read the same
  # handle must not free it under them: the readers either finish their call or
  # see a closed handle (ArgumentError), and the VM keeps running.
  @fixture Path.expand("../../tests/fixtures/concurrency_hazards.pdf", __DIR__)

  # The fixture keeps a page-tree slot whose page is missing, and that page
  # reads as an error on every call; the readers cycle over the pages that
  # read, so any other error is a call the close broke.
  defp readable_pages(doc, pages) do
    Enum.filter(0..(pages - 1), fn page -> match?({:ok, _}, PdfOxide.extract_text(doc, page)) end)
  end

  defp read_until_closed(doc, pages) do
    Stream.cycle(pages)
    |> Enum.each(fn page -> {:ok, _} = PdfOxide.extract_text(doc, page) end)
  rescue
    ArgumentError -> :closed
  end

  test "closing a document that other processes are reading leaves them a closed handle" do
    for _round <- 1..20 do
      {:ok, doc} = PdfOxide.open(@fixture)
      {:ok, count} = PdfOxide.page_count(doc)
      pages = readable_pages(doc, count)
      assert length(pages) > 1
      readers = for _ <- 1..4, do: Task.async(fn -> read_until_closed(doc, pages) end)
      Process.sleep(2)
      assert PdfOxide.close(doc) == :ok
      for reader <- readers, do: assert(Task.await(reader, 60_000) == :closed)
      assert PdfOxide.close(doc) == :ok
    end
  end

  test "a closed document refuses every later call" do
    {:ok, doc} = PdfOxide.open(@fixture)
    assert PdfOxide.close(doc) == :ok
    assert_raise ArgumentError, fn -> PdfOxide.extract_text(doc, 0) end
    assert_raise ArgumentError, fn -> PdfOxide.page_count(doc) end
  end
end
