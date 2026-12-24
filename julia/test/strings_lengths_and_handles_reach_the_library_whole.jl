# Strings that are not `String`s reach the library as rooted copies, every
# array a table or radio group passes holds the count it claims, and every
# handle type passes itself to a ccall, so the collector cannot free a handle
# or a string copy while the library reads it.

using PdfOxide
using Test

# A string whose conversion to `String` runs the collector: an unrooted copy of
# the previous element would be freed by the time the library reads it.
struct CollectingString <: AbstractString
    s::String
end
Base.ncodeunits(c::CollectingString) = ncodeunits(c.s)
Base.codeunit(c::CollectingString) = UInt8
Base.codeunit(c::CollectingString, i::Int) = codeunit(c.s, i)
Base.isvalid(c::CollectingString, i::Int) = isvalid(c.s, i)
Base.iterate(c::CollectingString, i::Int = 1) = iterate(c.s, i)
Base.String(c::CollectingString) = (GC.gc(); String(collect(codeunits(c.s))))

function page_text(build_page)
    b = DocumentBuilder()
    p = page(b, 612, 792)
    build_page(p)
    done(p)
    doc = open_from_bytes(build(b))
    return extract_text(doc, 0)
end

@testset "strings, lengths and handles reach the library whole" begin
    @testset "strings that are not Strings reach the library intact" begin
        tokens = ["Alpha111", "Bravo222", "Charl333", "Delta444"]
        text = page_text() do p
            streaming_table_begin(
                p,
                CollectingString.(tokens),
                fill(120.0, 4),
                zeros(Int, 4),
                false,
            )
            streaming_table_push_row(p, CollectingString.(reverse(tokens)))
            streaming_table_finish(p)
        end
        for t in tokens
            @test occursin(t, text)
        end
        words = split("Echo5555 Foxt6666")
        text = page_text() do p
            streaming_table_begin(p, words, [150.0, 150.0], [0, 0], false)
            streaming_table_push_row(p, words)
            streaming_table_finish(p)
        end
        @test occursin("Echo5555", text) && occursin("Foxt6666", text)
    end

    # The collector does not reliably reuse a freed copy, so a lost string
    # cannot be shown on demand; the defect class is pinned instead. Every
    # C-string array goes through the helper, whose pointers point into the
    # copies it returns for the caller to preserve.
    @testset "C-string arrays are built from rooted copies" begin
        source = read(joinpath(pkgdir(PdfOxide), "src", "PdfOxide.jl"), String)
        @test !occursin(r"unsafe_convert\(Cstring,\s*Base\.cconvert\(Cstring", source)
        parts = split("one two three")
        rooted, pointers = PdfOxide._cstring_array(parts)
        @test all(r -> r isa String, rooted)
        @test [pointer(r) for r in rooted] == [Ptr{UInt8}(p) for p in pointers]
        @test [unsafe_string(p) for p in pointers] == ["one", "two", "three"]
    end

    # The library reads a string up to its first NUL.
    @testset "a string with a NUL inside is refused" begin
        @test_throws ArgumentError from_text("cut\0here")
        @test_throws ArgumentError PdfOxide._cstring_array(["one", "t\0wo"])
        source = read(joinpath(pkgdir(PdfOxide), "src", "PdfOxide.jl"), String)
        @test !occursin(r"Cstring\(pointer\(", source)
    end

    @testset "arrays must hold the count they claim" begin
        b = DocumentBuilder()
        p = page(b, 612, 792)
        @test_throws ArgumentError table(p, 2, [100.0], [0, 0], 1, ["a" "b"], false)
        @test_throws ArgumentError table(p, 2, [100.0, 100.0], [0, 0], 2, ["a" "b"], false)
        @test_throws ArgumentError streaming_table_begin(
            p,
            ["A", "B"],
            [100.0],
            [0, 0],
            false,
        )
        @test_throws ArgumentError streaming_table_begin_v2(
            p,
            ["A", "B"],
            [100.0, 100.0],
            [0],
            false,
            0,
            0,
            0,
            0,
            0,
        )
        @test_throws ArgumentError radio_group(
            p,
            "choice",
            ["x", "y"],
            [10.0],
            [10.0, 30.0],
            [10.0, 10.0],
            [10.0, 10.0],
        )
        streaming_table_begin(p, ["A", "B"], [100.0, 100.0], [0, 0], false)
        @test_throws ArgumentError streaming_table_push_row_v2(p, ["p", "q"], [1])
        @test_throws ArgumentError streaming_table_push_row_v2(p, ["p", "q"], [1, 0])
        streaming_table_finish(p)
        table(p, 2, [120.0, 120.0], [0, 0], 1, ["Left cell" "Right cell"], false)
        done(p)
        text = extract_text(open_from_bytes(build(b)), 0)
        @test occursin("Left cell", text) && occursin("Right cell", text)
    end

    @testset "every handle type passes itself to a ccall" begin
        handle_types = [
            T for
            T in (getproperty(PdfOxide, n) for n in names(PdfOxide; all = true)) if
            T isa DataType &&
                ismutabletype(T) &&
                hasfield(T, :handle) &&
                fieldtype(T, :handle) == Ptr{Cvoid}
        ]
        @test length(handle_types) >= 19
        for T in handle_types
            @test which(Base.cconvert, (Type{Ptr{Cvoid}}, T)).module === PdfOxide
            @test which(Base.unsafe_convert, (Type{Ptr{Cvoid}}, T)).module === PdfOxide
        end
    end
end
