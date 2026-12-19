# A document prepared for signing is signed into its own empty signature
# field by name; a field the document does not have throws PdfOxideError.

using PdfOxide
using Test

@testset "signing into an existing signature field" begin
    fixtures = joinpath(@__DIR__, "..", "..", "tests", "fixtures")
    pdf = read(joinpath(fixtures, "empty_signature_field.pdf"))
    cert = certificate_load_from_bytes(
        read(joinpath(fixtures, "test_signing.p12")),
        "testpass",
    )

    @testset "signing into the named field round-trips" begin
        signed = sign_bytes_into_field(pdf, cert, "Approval"; reason = "Approved")
        @test signed isa Vector{UInt8}
        doc = open_from_bytes(signed)
        @test get_signature_count(doc) == 1
    end

    @testset "a field the document does not have throws" begin
        @test_throws PdfOxideError sign_bytes_into_field(pdf, cert, "Missing")
    end
end
