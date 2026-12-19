defmodule PdfOxideConcurrentReadsTest do
  use ExUnit.Case, async: false

  # The binding contract's concurrent-reads parity test: many processes read
  # every page of ONE handle and must get, page by page, what one process gets.
  @fixture Path.expand("../../tests/fixtures/concurrency_hazards.pdf", __DIR__)

  test "many processes reading one document read what one process reads" do
    {:ok, doc} = PdfOxide.open(@fixture)
    {:ok, pages} = PdfOxide.page_count(doc)
    assert pages > 1

    serial = for page <- 0..(pages - 1), do: PdfOxide.extract_text(doc, page)

    concurrent =
      1..8
      |> Task.async_stream(
        fn _ -> for page <- 0..(pages - 1), do: PdfOxide.extract_text(doc, page) end,
        max_concurrency: 8,
        timeout: 60_000,
        ordered: true
      )
      |> Enum.map(fn {:ok, reads} -> reads end)

    for reads <- concurrent, do: assert(reads == serial)
  end

  test "a document read from other processes is the same whether pages come in order or reversed" do
    {:ok, doc} = PdfOxide.open(@fixture)
    {:ok, pages} = PdfOxide.page_count(doc)
    in_order = for page <- 0..(pages - 1), do: PdfOxide.extract_text(doc, page)

    reversed =
      (pages - 1)..0//-1
      |> Task.async_stream(fn page -> {page, PdfOxide.extract_text(doc, page)} end,
        max_concurrency: 8,
        timeout: 60_000
      )
      |> Enum.map(fn {:ok, read} -> read end)
      |> Enum.sort()
      |> Enum.map(&elem(&1, 1))

    assert reversed == in_order
  end
end
