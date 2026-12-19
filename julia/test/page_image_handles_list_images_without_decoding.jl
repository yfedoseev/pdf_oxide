# The images a page paints are listed with their size and placement without
# decoding them. Surface only: the reading is tested in Rust.

using PdfOxide
using Test

@testset "page image handles list the painted images" begin
    doc = open_document(
        joinpath(@__DIR__, "..", "..", "tests", "fixtures", "image_placements.pdf"),
    )
    got = page_image_handles(doc, 0)
    @test length(got) == 3
    first = got[1]
    @test first.width == 16 && first.height == 16
    @test first.colorspace == "DeviceGray"
    @test first.bitsPerComponent == 8
    @test first.matrix == (200.0, 0.0, 0.0, 100.0, 50.0, 60.0)
    @test (first.bbox.x, first.bbox.y, first.bbox.width, first.bbox.height) ==
          (50.0, 60.0, 200.0, 100.0)
    @test got[2].rotation == 90
    @test !first.isInline
    @test got[3].isInline
    @test_throws PdfOxideError page_image_handles(doc, 9)
    close!(doc)
end
