defmodule PdfOxideListReadsCarryEveryFieldTest do
  # The word, character, line and table reads (one native call per list)
  # carry every field with the values a two-line page draws. That each field
  # is the value the per-field C getter gives is tested on the C ABI, in Rust,
  # and against the getters in the bindings whose tests can call C.
  use ExUnit.Case, async: true

  @content "BT /F1 12 Tf 20 150 Td (Alpha Beta) Tj ET " <>
             "BT /F1 9 Tf 0 1 -1 0 200 40 Tm (Gamma) Tj ET"

  defp two_line_pdf do
    objects = [
      "<</Type/Catalog/Pages 2 0 R>>",
      "<</Type/Pages/Kids[3 0 R]/Count 1>>",
      "<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]" <>
        "/Resources<</Font<</F1 4 0 R>>>>/Contents 5 0 R>>",
      "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
      "<</Length #{byte_size(@content)}>>\nstream\n#{@content}\nendstream"
    ]

    {body, offsets} =
      objects
      |> Enum.with_index(1)
      |> Enum.reduce({"%PDF-1.7\n", []}, fn {obj, n}, {acc, offs} ->
        {acc <> "#{n} 0 obj\n#{obj}\nendobj\n", [byte_size(acc) | offs]}
      end)

    xref = byte_size(body)

    entries =
      offsets
      |> Enum.reverse()
      |> Enum.map_join(fn o -> String.pad_leading("#{o}", 10, "0") <> " 00000 n \n" end)

    body <>
      "xref\n0 #{length(objects) + 1}\n0000000000 65535 f \n" <>
      entries <>
      "trailer<</Size #{length(objects) + 1}/Root 1 0 R>>\nstartxref\n#{xref}\n%%EOF"
  end

  setup do
    {:ok, doc} = PdfOxide.open_from_bytes(two_line_pdf())
    {:ok, doc: doc}
  end

  test "words carry every field, in order", %{doc: doc} do
    assert {:ok, words} = PdfOxide.extract_words(doc, 0)
    assert Enum.map(words, & &1.text) == ["Alpha", "Beta", "Gamma"]

    for w <- words do
      assert w.font_name == "Helvetica"
      assert w.bbox.width > 0 and w.bbox.height > 0
      assert is_boolean(w.bold)
    end

    assert hd(words).font_size == 12.0
    assert Enum.at(words, 0).sequence < Enum.at(words, 2).sequence
    assert Enum.at(words, 2).rotation_degrees != 0.0
    assert {:ok, in_rect} = PdfOxide.extract_words_in_rect(doc, 0, 0, 0, 300, 200)
    assert Enum.map(in_rect, & &1.text) == Enum.map(words, & &1.text)
  end

  test "characters carry every field and spell the words", %{doc: doc} do
    assert {:ok, chars} = PdfOxide.extract_chars(doc, 0)

    letters =
      chars
      |> Enum.reject(& &1.synthetic)
      |> Enum.map(&<<&1.character::utf8>>)
      |> Enum.reject(&(String.trim(&1) == ""))
      |> Enum.sort()

    assert letters == "AlphaBetaGamma" |> String.graphemes() |> Enum.sort()

    for c <- chars do
      assert c.font_name == "Helvetica"
      assert length(c.matrix) == 6
      assert length(c.color) == 3
      assert c.stroke_color == nil or length(c.stroke_color) == 3
      assert c.render_mode in 0..7
    end

    a = Enum.find(chars, &(&1.character == ?A))
    assert a.font_size == 12.0 and a.ascent > 0 and a.rendered_advance > 0
  end

  test "lines carry their text, box and word count", %{doc: doc} do
    assert {:ok, lines} = PdfOxide.extract_text_lines(doc, 0)
    first = Enum.find(lines, &(&1.text == "Alpha Beta"))
    assert first.word_count == 2 and first.bbox.width > 0
  end

  test "a page without a table reads no tables", %{doc: doc} do
    assert {:ok, []} = PdfOxide.extract_tables(doc, 0)
    assert {:ok, []} = PdfOxide.extract_tables_in_rect(doc, 0, 0, 0, 300, 200)
  end
end
