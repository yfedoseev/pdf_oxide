# PDF/A warnings are read through their own accessor: one message per counted
# warning, never the validator's error messages relabelled.
using Test
using PdfOxide

@testset "PDF/A warnings are not error messages" begin
    doc = open_from_bytes(to_bytes(from_markdown("# Heading\n\nBody text.\n")))
    r = validate_pdf_a(doc, 0)
    w = warnings(r)
    @test w isa Vector{String}
    @test length(w) == pdf_a_warning_count(r)
    @test isempty(intersect(w, errors(r)))
    close!(r)
    close!(doc)
end
