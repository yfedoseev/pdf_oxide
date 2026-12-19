# The word, character, line and table reads (one native call per list)
# answer, field for field, what the per-field C getters answer on the same
# page; the record structs have the C layout; and a table cell past the end of
# its row reads as empty.

using PdfOxide
using Test

const LIB = PdfOxide.LIB
const Libdl = PdfOxide.Libdl
const FIXTURES = joinpath(@__DIR__, "..", "..", "tests", "fixtures")
const ABSENT = Ref(0)

_take(p::Ptr{UInt8}) =
    p == C_NULL ? "" :
    (s = unsafe_string(p); ccall((:free_string, LIB), Cvoid, (Ptr{UInt8},), p); s)

function _bbox(sym::Symbol, list, i)
    fn = Libdl.dlsym(Libdl.dlopen(LIB), sym)
    x, y, w, h = Ref{Float32}(0), Ref{Float32}(0), Ref{Float32}(0), Ref{Float32}(0)
    c = Ref{Int32}(0)
    ccall(
        fn,
        Cvoid,
        (
            Ptr{Cvoid},
            Int32,
            Ref{Float32},
            Ref{Float32},
            Ref{Float32},
            Ref{Float32},
            Ref{Int32},
        ),
        list,
        Int32(i),
        x,
        y,
        w,
        h,
        c,
    )
    Bbox(Float64(x[]), Float64(y[]), Float64(w[]), Float64(h[]))
end

function check_page(path, page)
    d = open_document(path)
    raw = PdfOxide._doc(d)
    c = Ref{Int32}(0)

    words = extract_words(d, page)
    wl = ccall(
        (:pdf_document_extract_words, LIB),
        Ptr{Cvoid},
        (Ptr{Cvoid}, Int32, Ref{Int32}),
        raw,
        page,
        c,
    )
    @test length(words) == ccall((:pdf_oxide_word_count, LIB), Int32, (Ptr{Cvoid},), wl)
    for (k, w) in enumerate(words)
        i = Int32(k - 1)
        @test w.text == _take(
            ccall(
                (:pdf_oxide_word_get_text, LIB),
                Ptr{UInt8},
                (Ptr{Cvoid}, Int32, Ref{Int32}),
                wl,
                i,
                c,
            ),
        )
        @test w.font_name == _take(
            ccall(
                (:pdf_oxide_word_get_font_name, LIB),
                Ptr{UInt8},
                (Ptr{Cvoid}, Int32, Ref{Int32}),
                wl,
                i,
                c,
            ),
        )
        @test w.bbox == _bbox(:pdf_oxide_word_get_bbox, wl, i)
        @test w.font_size == Float64(
            ccall(
                (:pdf_oxide_word_get_font_size, LIB),
                Float32,
                (Ptr{Cvoid}, Int32, Ref{Int32}),
                wl,
                i,
                c,
            ),
        )
        @test w.bold == ccall(
            (:pdf_oxide_word_is_bold, LIB),
            Bool,
            (Ptr{Cvoid}, Int32, Ref{Int32}),
            wl,
            i,
            c,
        )
        @test w.sequence == ccall(
            (:pdf_oxide_word_get_sequence, LIB),
            Int64,
            (Ptr{Cvoid}, Int32, Ref{Int32}),
            wl,
            i,
            c,
        )
        @test w.rotation_degrees == Float64(
            ccall(
                (:pdf_oxide_word_get_rotation, LIB),
                Float32,
                (Ptr{Cvoid}, Int32, Ref{Int32}),
                wl,
                i,
                c,
            ),
        )
    end
    ccall((:pdf_oxide_word_list_free, LIB), Cvoid, (Ptr{Cvoid},), wl)

    chars = extract_char_metrics(d, page)
    cl = ccall(
        (:pdf_document_extract_chars_with_reading_order, LIB),
        Ptr{Cvoid},
        (Ptr{Cvoid}, Int32, Int32, Ref{Int32}),
        raw,
        page,
        0,
        c,
    )
    @test length(chars) == ccall((:pdf_oxide_char_count, LIB), Int32, (Ptr{Cvoid},), cl)
    for (k, ch) in enumerate(chars)
        i = Int32(k - 1)
        @test ch.character == ccall(
            (:pdf_oxide_char_get_char, LIB),
            UInt32,
            (Ptr{Cvoid}, Int32, Ref{Int32}),
            cl,
            i,
            c,
        )
        @test ch.bbox == _bbox(:pdf_oxide_char_get_bbox, cl, i)
        @test ch.ascent == Float64(
            ccall(
                (:pdf_oxide_char_get_ascent, LIB),
                Float32,
                (Ptr{Cvoid}, Int32, Ref{Int32}),
                cl,
                i,
                c,
            ),
        )
        @test ch.descent == Float64(
            ccall(
                (:pdf_oxide_char_get_descent, LIB),
                Float32,
                (Ptr{Cvoid}, Int32, Ref{Int32}),
                cl,
                i,
                c,
            ),
        )
        @test ch.rendered_advance == Float64(
            ccall(
                (:pdf_oxide_char_get_rendered_advance, LIB),
                Float32,
                (Ptr{Cvoid}, Int32, Ref{Int32}),
                cl,
                i,
                c,
            ),
        )
        @test ch.sequence == ccall(
            (:pdf_oxide_char_get_sequence, LIB),
            UInt64,
            (Ptr{Cvoid}, Int32, Ref{Int32}),
            cl,
            i,
            c,
        )
        m = zeros(Float32, 6)
        has_m = ccall(
            (:pdf_oxide_char_get_matrix, LIB),
            Bool,
            (Ptr{Cvoid}, Int32, Ptr{Float32}, Ref{Int32}),
            cl,
            i,
            m,
            c,
        )
        @test ch.matrix == (has_m ? Float64.(m) : nothing)
        rgb = zeros(Float32, 3)
        ccall(
            (:pdf_oxide_char_get_color, LIB),
            Bool,
            (Ptr{Cvoid}, Int32, Ptr{Float32}, Ref{Int32}),
            cl,
            i,
            rgb,
            c,
        )
        @test ch.color == Float64.(rgb)
        has_s = ccall(
            (:pdf_oxide_char_get_stroke_color, LIB),
            Bool,
            (Ptr{Cvoid}, Int32, Ptr{Float32}, Ref{Int32}),
            cl,
            i,
            rgb,
            c,
        )
        @test ch.stroke_color == (has_s ? Float64.(rgb) : nothing)
        @test ch.render_mode == ccall(
            (:pdf_oxide_char_get_render_mode, LIB),
            UInt8,
            (Ptr{Cvoid}, Int32, Ref{Int32}),
            cl,
            i,
            c,
        )
    end
    plain = extract_chars(d, page)
    for (k, ch) in enumerate(plain)
        i = Int32(k - 1)
        @test ch.font_name == _take(
            ccall(
                (:pdf_oxide_char_get_font_name, LIB),
                Ptr{UInt8},
                (Ptr{Cvoid}, Int32, Ref{Int32}),
                cl,
                i,
                c,
            ),
        )
        @test ch.font_size == Float64(
            ccall(
                (:pdf_oxide_char_get_font_size, LIB),
                Float32,
                (Ptr{Cvoid}, Int32, Ref{Int32}),
                cl,
                i,
                c,
            ),
        )
        @test ch.synthetic == ccall(
            (:pdf_oxide_char_get_synthetic, LIB),
            Bool,
            (Ptr{Cvoid}, Int32, Ref{Int32}),
            cl,
            i,
            c,
        )
    end
    ccall((:pdf_oxide_char_list_free, LIB), Cvoid, (Ptr{Cvoid},), cl)

    lines = extract_text_lines(d, page)
    ll = ccall(
        (:pdf_document_extract_text_lines, LIB),
        Ptr{Cvoid},
        (Ptr{Cvoid}, Int32, Ref{Int32}),
        raw,
        page,
        c,
    )
    @test length(lines) == ccall((:pdf_oxide_line_count, LIB), Int32, (Ptr{Cvoid},), ll)
    for (k, l) in enumerate(lines)
        i = Int32(k - 1)
        @test l.text == _take(
            ccall(
                (:pdf_oxide_line_get_text, LIB),
                Ptr{UInt8},
                (Ptr{Cvoid}, Int32, Ref{Int32}),
                ll,
                i,
                c,
            ),
        )
        @test l.bbox == _bbox(:pdf_oxide_line_get_bbox, ll, i)
        @test l.word_count == ccall(
            (:pdf_oxide_line_get_word_count, LIB),
            Int32,
            (Ptr{Cvoid}, Int32, Ref{Int32}),
            ll,
            i,
            c,
        )
    end
    ccall((:pdf_oxide_line_list_free, LIB), Cvoid, (Ptr{Cvoid},), ll)

    tables = extract_tables(d, page)
    tl = ccall(
        (:pdf_document_extract_tables, LIB),
        Ptr{Cvoid},
        (Ptr{Cvoid}, Int32, Ref{Int32}),
        raw,
        page,
        c,
    )
    @test length(tables) == ccall((:pdf_oxide_table_count, LIB), Int32, (Ptr{Cvoid},), tl)
    for (k, t) in enumerate(tables)
        i = Int32(k - 1)
        @test t.has_header == ccall(
            (:pdf_oxide_table_has_header, LIB),
            Bool,
            (Ptr{Cvoid}, Int32, Ref{Int32}),
            tl,
            i,
            c,
        )
        for r = 0:(t.row_count-1), col = 0:(t.col_count-1)
            c[] = 0
            p = ccall(
                (:pdf_oxide_table_get_cell_text, LIB),
                Ptr{UInt8},
                (Ptr{Cvoid}, Int32, Int32, Int32, Ref{Int32}),
                tl,
                i,
                Int32(r),
                Int32(col),
                c,
            )
            if p == C_NULL
                # A cell past the end of a short row: the getter answers code
                # 6, the list read an empty cell.
                @test c[] == 6
                @test cell(t, r, col) == ""
                ABSENT[] += 1
            else
                @test cell(t, r, col) == _take(p)
            end
        end
    end
    ccall((:pdf_oxide_table_list_free, LIB), Cvoid, (Ptr{Cvoid},), tl)
    return tables
end

@testset "list reads match the per-field getters" begin
    check_page(joinpath(FIXTURES, "read_surface.pdf"), 0)
    @test !isempty(check_page(joinpath(FIXTURES, "multi_column_table.pdf"), 0))
    # A merged cell leaves its row short of the table's columns.
    check_page(joinpath(FIXTURES, "merged_cell_table.pdf"), 0)
    @test ABSENT[] == 2

    # The record structs have the C layout the library writes (the sizes
    # are a 64-bit process's: 8-byte pointers).
    Sys.WORD_SIZE == 64 && @test sizeof(PdfOxide._StrRec) == 16
    Sys.WORD_SIZE == 64 &&
        @test sizeof(PdfOxide._WordRec) == 72 && fieldoffset(PdfOxide._WordRec, 10) == 64
    Sys.WORD_SIZE == 64 &&
        @test sizeof(PdfOxide._CharRec) == 128 && fieldoffset(PdfOxide._CharRec, 22) == 121
    Sys.WORD_SIZE == 64 &&
        @test sizeof(PdfOxide._LineRec) == 40 && fieldoffset(PdfOxide._LineRec, 6) == 32
    Sys.WORD_SIZE == 64 &&
        @test sizeof(PdfOxide._TableRec) == 24 && fieldoffset(PdfOxide._TableRec, 4) == 16

    # A table cell past the end of its row reads as empty, in every binding.
    @test PdfOxide._borrowed_string(PdfOxide._StrRec(C_NULL, 0), "cell") == ""
end
