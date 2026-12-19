# The loader refuses a native library whose version is not this package's: a
# development build exported in PDF_OXIDE_LIB_PATH or PDF_OXIDE_LIB_DIR, or a
# stale system copy, does not match the functions the package binds.
using Test

@testset "a library of another version is refused" begin
    expected = string(PdfOxide._package_version())
    msg = PdfOxide._version_mismatch("0.3.70", "/opt/dev/libpdf_oxide.so")
    @test msg !== nothing
    @test occursin("0.3.70", msg)
    @test occursin(expected, msg)
    @test occursin("/opt/dev/libpdf_oxide.so", msg)
    @test PdfOxide._version_mismatch(expected, "/x.so") === nothing
end
