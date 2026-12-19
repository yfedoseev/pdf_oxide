# open_with_password refuses a password that opens the document with neither
# its user nor its owner password: PdfOxideError with code 1, never a
# document that is still locked.

using PdfOxide
using Test

@testset "a wrong password is refused" begin
    locked = joinpath(@__DIR__, "..", "..", "tests", "fixtures", "password_locked.pdf")
    err = try
        open_with_password(locked, "wrong")
        nothing
    catch e
        e
    end
    @test err isa PdfOxideError
    @test err.code == 1
    doc = open_with_password(locked, "user-secret")
    @test occursin("Behind a password", extract_text(doc, 0))
end
