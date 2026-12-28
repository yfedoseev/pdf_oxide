# The document and page reads, the conversion options, the content-stream
# text order and the declared font metrics are reachable from Julia. Surface
# only: each function exists, answers in its shape on the shared synthetic
# fixture, and one value round-trips; semantics are tested in Rust.
using Test
using PdfOxide

const READ_SURFACE = joinpath(@__DIR__, "..", "..", "tests", "fixtures", "read_surface.pdf")

shape(v) =
    v === nothing ? :null :
    v isa AbstractDict ? :object :
    v isa AbstractVector ? :array :
    v isa Number ? :number : v isa AbstractString ? :string : :other

@testset "document and page reads answer in their shape" begin
    doc = open_document(READ_SURFACE)
    for (f, want) in (
        (get_effective_metadata, :object),
        (get_file_identifier, :array),
        (get_optional_content, :null),
        (get_document_additional_actions, :array),
        (get_signature_field_constraints, :array),
        (get_pdf_extensions, :array),
        (get_collection_items, :array),
        (get_alternate_presentations, :array),
        (get_related_files, :array),
        (get_document_javascript, :array),
        (get_web_capture, :null),
        (get_associated_files, :array),
        (get_piece_info, :array),
    )
        @test shape(f(doc)) == want
    end
    for (f, want) in (
        (get_page_xmp_metadata, :null),
        (get_page_thumbnail, :null),
        (get_page_transition, :object),
        (get_page_user_unit, :number),
        (get_page_tab_order, :string),
        (get_page_display_duration, :number),
        (get_page_last_modified, :object),
        (get_page_font_descriptors, :array),
        (get_page_viewports, :array),
        (get_separation_info, :null),
        (get_page_box_color_info, :null),
        (get_page_additional_actions, :array),
        (get_three_d, :array),
        (get_rich_media, :array),
        (get_associated_files, :array),
        (get_piece_info, :array),
    )
        @test shape(f(doc, 0)) == want
    end
    @test get_name_tree(doc, "Dests")[1]["name"] == "Intro"
    @test get_structure_element_by_id(doc, "no-such-id") === nothing
    @test get_piece_info(doc)[1]["application"] == "SyntheticApp"
    @test_throws PdfOxideError get_name_tree(doc, "NoSuchTree")
    # The reads round-trip the fixture's values.
    @test get_effective_metadata(doc)["title"] == "Read surface"
    @test get_page_user_unit(doc, 0) == 2.0
    @test get_page_tab_order(doc, 0) == "Structure"
end

@testset "conversions take options and refuse an unknown one" begin
    doc = open_document(READ_SURFACE)
    off = Dict("include_artifacts" => false)
    @test occursin("Running header", to_plain_text_with_options(doc, 0, Dict{String,Any}()))
    for out in (
        to_markdown_with_options(doc, 0, off),
        to_html_with_options(doc, 0, off),
        to_plain_text_with_options(doc, 0, off),
        to_markdown_all_with_options(doc, off),
        to_html_all_with_options(doc, off),
        to_plain_text_all_with_options(doc, off),
    )
        @test !occursin("Running header", out)
        @test occursin("Ledger", out)
    end
    @test_throws PdfOxideError to_html_with_options(
        doc,
        0,
        Dict("include_artefacts" => false),
    )
end

@testset "spans and chars in content-stream order with their metrics" begin
    doc = open_document(READ_SURFACE)
    spans = page_spans(doc, 0; reading_order = :content_stream)
    @test filter(t -> t in ("tail", "Title", "Bo", "dy"), [s["text"] for s in spans]) == ["tail", "Title", "Bo", "dy"]
    seq = [s["sequence"] for s in spans]
    @test issorted(seq)
    chars = extract_char_metrics(doc, 0; reading_order = :content_stream)
    @test issorted([c.sequence for c in chars])
    @test_throws ArgumentError extract_char_metrics(doc, 0; reading_order = :column_aware)
    l = first(filter(c -> c.character == UInt32('L'), extract_char_metrics(doc, 0)))
    @test isapprox(l.font_ascent, 0.8; atol = 1e-4)
    @test isapprox(l.font_descent, -0.2; atol = 1e-4)
    @test l.rendered_advance > 0
    @test length(l.matrix) == 6
    @test length(l.color) == 3
    @test all(v -> 0 <= v <= 1, l.color)
    @test l.stroke_color === nothing || length(l.stroke_color) == 3
    @test l.render_mode <= 7
end

@testset "characters are read without /ToUnicode when asked" begin
    doc = open_document(joinpath(dirname(READ_SURFACE), "to_unicode_one_letter_off.pdf"))
    read(; options...) =
        join(Char(c.character) for c in extract_char_metrics(doc, 0; options...))
    @test read() == "tbu"
    @test read(use_to_unicode = false) == "sat"
end
