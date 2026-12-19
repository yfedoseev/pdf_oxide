# Structured diagnostics as native records.
#
# The C ABI hands warnings across as a JSON array because JSON is the right WIRE
# format — it is the frozen contract, and fields can be added without touching a
# C signature. It is the wrong API format: returning the string would push the
# parsing burden onto every Julia script.
#
# The release-safety property is the unknown category. Rust's WarningCategory is
# #[non_exhaustive] and gains variants in minor releases, so `category` is a
# String and not an @enum — an @enum would have no instance for the first unseen
# token, which is exactly the minor-release breakage this issue prevents.
#
# These drive parse_warnings directly rather than a live document, so they need
# no native library and can feed a category that does not exist yet.

using PdfOxide
using Test

@testset "structured warnings" begin
    @testset "an unknown category parses verbatim" begin
        got = PdfOxide.parse_warnings("""
            [{"category":"a_category_from_a_future_release",
              "page":3,
              "message":"something new happened",
              "spec_section":"9.9.9"}]
        """)
        @test length(got) == 1
        @test got[1].category == "a_category_from_a_future_release"
        @test got[1].page == 3
        @test got[1].category isa String
    end

    @testset "returns records, not a string" begin
        got = PdfOxide.parse_warnings("""
            [{"category":"spec_violation",
              "page":0,
              "message":"SPEC VIOLATION: No newline after stream keyword",
              "spec_section":"7.3.8.1"}]
        """)
        @test got isa Vector{PdfOxide.Warning}
        @test got[1].category == "spec_violation"
        @test got[1].page == 0
        @test got[1].spec_section == "7.3.8.1"
        @test !PdfOxide.is_document_scoped(got[1])
    end

    # `nothing` and `0` are different answers: a document-scoped warning (xref
    # recovery, trailer parse) has no page at all, which is why the field is a
    # Union{Int,Nothing} rather than an Int defaulting to zero.
    @testset "a document-scoped warning has no page" begin
        got = PdfOxide.parse_warnings("""
            [{"category":"xref_recovery","page":null,
              "message":"Xref table corrupt; reconstructing","spec_section":null}]
        """)
        @test got[1].page === nothing
        @test got[1].spec_section === nothing
        @test PdfOxide.is_document_scoped(got[1])
    end

    # A clean document is the common case; every "nothing to report" shape must
    # be an empty vector, or callers learn to wrap the call in a try.
    @testset "every empty payload is no warnings, not an error" begin
        for raw in ("", "[]", "null")
            got = PdfOxide.parse_warnings(raw)
            @test got isa Vector{PdfOxide.Warning}
            @test isempty(got)
        end
    end

    # Forward compatibility in the other direction: new FIELDS are ignored too.
    @testset "unknown fields are ignored" begin
        got = PdfOxide.parse_warnings("""
            [{"category":"font","page":1,"message":"m","spec_section":null,
              "severity":"advisory","introduced_in":"0.4.0"}]
        """)
        @test length(got) == 1
        @test got[1].category == "font"
        @test got[1].page == 1
    end

    # Without this, every permissive case above could be satisfied by a parse
    # that never fails and returns nothing.
    @testset "a malformed payload throws" begin
        @test_throws Exception PdfOxide.parse_warnings("""[{"category":""")
        @test_throws ArgumentError PdfOxide.parse_warnings("""{"category":"font"}""")
    end

    @testset "order and per-entry pages survive" begin
        got = PdfOxide.parse_warnings("""
            [{"category":"type3_font","page":0,"message":"a","spec_section":null},
             {"category":"encryption","page":2,"message":"b","spec_section":null},
             {"category":"font","page":null,"message":"c","spec_section":null}]
        """)
        @test length(got) == 3
        @test [w.message for w in got] == ["a", "b", "c"]
        @test got[2].page == 2
        @test got[3].page === nothing
    end

    # WarningCategory is #[serde(rename_all = "snake_case")] on the Rust side, so
    # a prettified name would compare unequal against every real warning.
    @testset "the known tokens are the wire spellings" begin
        @test "spec_violation" in PdfOxide.WARNING_CATEGORIES
        @test "to_unicode_missing" in PdfOxide.WARNING_CATEGORIES
        @test "operator_cap_exceeded" in PdfOxide.WARNING_CATEGORIES
        @test all(c -> c isa String, PdfOxide.WARNING_CATEGORIES)
    end

    # Log output must not invent a page for a warning that has none.
    @testset "show omits the page when there is none" begin
        paged = PdfOxide.Warning("font", 4, "m", nothing)
        scoped = PdfOxide.Warning("xref_recovery", nothing, "m", nothing)
        @test occursin("p4", sprint(show, paged))
        @test sprint(show, scoped) == "[xref_recovery] m"
    end
end
