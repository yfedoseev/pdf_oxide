# An open document reads each page's boundary boxes without an editor, and a
# builder registers the named destination a page's link names.

using PdfOxide
using Test

@testset "page boxes and named destinations" begin
    b = DocumentBuilder()
    pg = a4_page(b)
    font(pg, "Helvetica", 12.0f0)
    at(pg, 72, 720)
    text(pg, "Go to the start.")
    link_named(pg, "start")
    done(pg)
    named_destination(b, "start", 0)
    bytes = build(b)
    close!(b)
    @test occursin("/Dests", String(copy(bytes)))

    doc = open_from_bytes(bytes)
    media = page_get_media_box(doc, 0)
    @test media.width > 0 && media.height > 0
    for box in (
        page_get_crop_box(doc, 0),
        page_get_art_box(doc, 0),
        page_get_bleed_box(doc, 0),
        page_get_trim_box(doc, 0),
    )
        @test (box.x, box.y, box.width, box.height) ==
              (media.x, media.y, media.width, media.height)
    end
    @test_throws PdfOxideError page_get_media_box(doc, 99)
    close!(doc)

    # A link to a destination nobody registered fails the build.
    b2 = DocumentBuilder()
    pg2 = a4_page(b2)
    font(pg2, "Helvetica", 12.0f0)
    at(pg2, 72, 720)
    text(pg2, "Dead link.")
    link_named(pg2, "nowhere")
    done(pg2)
    @test_throws PdfOxideError build(b2)
    close!(b2)
end
