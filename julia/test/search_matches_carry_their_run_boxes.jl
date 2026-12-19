# A search match carries the box of each text run it touches and whether
# those boxes were measured; a PDF/X result lists its warnings and the rules
# it did not check. Surface only: the measuring is tested in Rust.

using PdfOxide
using Test

@testset "search matches carry their run boxes" begin
    p = from_text("One Two\nThree Four")
    doc = open_from_bytes(to_bytes(p))
    hits = search_all(doc, "Two Three", true)
    @test length(hits) == 1
    m = hits[1]
    @test length(m.span_boxes) == 2
    for b in m.span_boxes
        @test b.width > 0
        @test b.x >= m.bbox.x - 0.01
        @test b.x + b.width <= m.bbox.x + m.bbox.width + 0.01
    end
    @test m.bbox_from_glyphs

    x = validate_pdf_x(doc, 2)
    @test warnings(x) isa Vector{String}
    rules = unchecked_rules(x)
    @test !isempty(rules)
    @test all(!isempty, rules)
end
