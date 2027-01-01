defmodule PdfOxide.ReadsOptionsAndTextOrderTest do
  # The document and page reads, the conversion options, the content-stream
  # text order and the declared font metrics are reachable from Elixir.
  # Surface only: each function exists, answers in its shape on the shared
  # synthetic fixture, and one value round-trips; semantics are tested in Rust.
  use ExUnit.Case, async: true

  @fixture Path.expand("../../tests/fixtures/read_surface.pdf", __DIR__)

  defp shape(nil), do: :null
  defp shape(v) when is_map(v), do: :object
  defp shape(v) when is_list(v), do: :array
  defp shape(v) when is_number(v), do: :number
  defp shape(v) when is_binary(v), do: :string

  setup do
    {:ok, doc} = PdfOxide.open(@fixture)
    on_exit(fn -> PdfOxide.close(doc) end)
    {:ok, doc: doc}
  end

  test "every document and page read answers in its shape", %{doc: doc} do
    for {f, want} <- [
          effective_metadata: :object,
          file_identifier: :array,
          optional_content: :null,
          document_additional_actions: :array,
          signature_field_constraints: :array,
          pdf_extensions: :array,
          collection_items: :array,
          alternate_presentations: :array,
          related_files: :array,
          document_javascript: :array,
          web_capture: :null,
          associated_files: :array,
          piece_info: :array
        ] do
      assert {:ok, v} = apply(PdfOxide, f, [doc])
      assert shape(v) == want, "#{f}"
    end

    for {f, want} <- [
          page_xmp_metadata: :null,
          page_thumbnail: :null,
          page_transition: :object,
          page_user_unit: :number,
          page_tab_order: :string,
          page_display_duration: :number,
          page_last_modified: :object,
          page_font_descriptors: :array,
          page_viewports: :array,
          separation_info: :null,
          page_box_color_info: :null,
          page_additional_actions: :array,
          three_d: :array,
          rich_media: :array,
          associated_files: :array,
          piece_info: :array
        ] do
      assert {:ok, v} = apply(PdfOxide, f, [doc, 0])
      assert shape(v) == want, "#{f}"
    end

    assert {:ok, [%{"name" => "Intro"} | _]} = PdfOxide.name_tree(doc, "Dests")
    assert {:ok, nil} = PdfOxide.structure_element_by_id(doc, "no-such-id")
    assert {:ok, [%{"application" => "SyntheticApp"} | _]} = PdfOxide.piece_info(doc)
    assert {:error, _} = PdfOxide.name_tree(doc, "NoSuchTree")
    assert {:ok, %{"title" => "Read surface"}} = PdfOxide.effective_metadata(doc)
    assert {:ok, 2.0} = PdfOxide.page_user_unit(doc, 0)
    assert {:ok, "Structure"} = PdfOxide.page_tab_order(doc, 0)
  end

  test "conversions take options and refuse an unknown one", %{doc: doc} do
    off = %{include_artifacts: false}
    assert {:ok, plain} = PdfOxide.convert_with_options(doc, :plain_text, 0, %{})
    assert plain =~ "Running header"

    for kind <- [:markdown, :html, :plain_text], page <- [0, nil] do
      assert {:ok, out} = PdfOxide.convert_with_options(doc, kind, page, off)
      refute out =~ "Running header"
      assert out =~ "Ledger"
    end

    assert {:error, _} = PdfOxide.convert_with_options(doc, :html, 0, %{include_artefacts: false})

    # A negative page is refused, not read as every page.
    for kind <- [:markdown, :html, :plain_text] do
      assert_raise FunctionClauseError, fn ->
        PdfOxide.convert_with_options(doc, kind, -1, %{})
      end
    end
  end

  test "spans and chars come in content-stream order with their metrics", %{doc: doc} do
    assert {:ok, spans} = PdfOxide.page_spans(doc, 0, reading_order: :content_stream)
    texts = Enum.map(spans, & &1["text"])
    assert Enum.filter(texts, &(&1 in ~w(tail Title Bo dy))) == ~w(tail Title Bo dy)
    seqs = Enum.map(spans, & &1["sequence"])
    assert seqs == Enum.sort(seqs)

    assert {:ok, chars} = PdfOxide.extract_chars(doc, 0, reading_order: :content_stream)
    assert Enum.map(chars, & &1.sequence) == Enum.sort(Enum.map(chars, & &1.sequence))

    assert_raise ArgumentError, fn ->
      PdfOxide.extract_chars(doc, 0, reading_order: :column_aware)
    end

    assert {:ok, all} = PdfOxide.extract_chars(doc, 0)
    l = Enum.find(all, &(&1.character == ?L))
    assert_in_delta l.font_ascent, 0.8, 1.0e-4
    assert_in_delta l.font_descent, -0.2, 1.0e-4
    assert l.rendered_advance > 0
    assert length(l.matrix) == 6
    assert length(l.color) == 3
    assert Enum.all?(l.color, &(&1 >= 0 and &1 <= 1))
    assert l.stroke_color == nil or length(l.stroke_color) == 3
    assert l.render_mode in 0..7
    assert PdfOxide.Char.visible?(l) == l.render_mode not in [3, 7]
  end

  test "the characters are read without /ToUnicode when asked" do
    path = Path.expand("../../tests/fixtures/to_unicode_one_letter_off.pdf", __DIR__)
    {:ok, doc} = PdfOxide.open(path)
    on_exit(fn -> PdfOxide.close(doc) end)

    read = fn options ->
      {:ok, chars} = PdfOxide.extract_chars(doc, 0, options)
      chars |> Enum.map(& &1.character) |> List.to_string()
    end

    assert read.([]) == "tbu"
    assert read.(use_to_unicode: false) == "sat"

    assert_raise ArgumentError, fn ->
      PdfOxide.extract_chars(doc, 0, use_to_unicode: nil)
    end
  end
end
