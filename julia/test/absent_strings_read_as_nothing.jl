# A value the document does not have is read as `nothing`, not as an error:
# the C ABI returns null with code 0 for an absent string, and a link
# annotation has no /Contents and no /T.

using PdfOxide
using Test

@testset "absent strings read as nothing" begin
    b = DocumentBuilder()
    pg = a4_page(b)
    font(pg, "Helvetica", 12.0f0)
    at(pg, 72, 720)
    text(pg, "A link")
    link_url(pg, "https://example.com/")
    done(pg)
    bytes = build(b)
    close!(b)

    doc = open_from_bytes(bytes)
    annotations = page_annotations(doc, 0)
    @test length(annotations) == 1
    @test annotations[1].content === nothing
    @test annotations[1].author === nothing
    @test text_annotation_icon_name(doc, 0, 0) === nothing
end
