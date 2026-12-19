# Run by `Pkg.add` / `Pkg.build`: install the verified native library for
# this package version (see src/install.jl). A failure fails the build with
# the reason; set PDF_OXIDE_SKIP_DOWNLOAD=1 to provide the library yourself
# (PDF_OXIDE_LIB_PATH / PDF_OXIDE_LIB_DIR).
include(joinpath(@__DIR__, "..", "src", "install.jl"))

if get(ENV, "PDF_OXIDE_SKIP_DOWNLOAD", "") == "1"
    @info "PDF_OXIDE_SKIP_DOWNLOAD=1: not installing the pdf_oxide native library"
else
    path = install_native_library()
    @info "pdf_oxide native library installed" path
end
