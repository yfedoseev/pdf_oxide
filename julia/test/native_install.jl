# The package carries no native library. `Pkg.add` / `Pkg.build` runs
# deps/build.jl, which downloads the library for this package's version,
# checks it against the release's checksum manifest and installs it where the
# loader looks; loading the package without any library fails at once with
# the command that fixes it, rather than at the first ccall.
#
# The release is a local `file://` directory laid out like a GitHub Release,
# built the way the release workflow builds it: a tarball holding just the
# library, and a manifest written by scripts/generate_native_manifest.py.

using Test
import JSON

const _PKG_DIR = dirname(@__DIR__)
const _REPO_DIR = dirname(_PKG_DIR)
const _JULIA = Base.julia_cmd()

_tag() = "v" * string(Base.VersionNumber(PdfOxide._package_version()))

_lib_name() =
    Sys.isapple() ? "libpdf_oxide.dylib" :
    Sys.iswindows() ? "pdf_oxide.dll" : "libpdf_oxide.so"

function _platform_key()
    arm = Sys.ARCH in (:aarch64, :arm64)
    Sys.isapple() && return arm ? "darwin-arm64" : "darwin-x86_64"
    Sys.iswindows() && return "windows-x64"
    return arm ? "linux-aarch64" : "linux-x86_64"
end

# The library this checkout built, found the way the loader's variables say.
function _built_library()
    p = get(ENV, "PDF_OXIDE_LIB_PATH", "")
    !isempty(p) && isfile(p) && return p
    d = get(ENV, "PDF_OXIDE_LIB_DIR", "")
    !isempty(d) && isfile(joinpath(d, _lib_name())) && return joinpath(d, _lib_name())
    return PdfOxide.LIB
end

function _make_release(root; library, manifest = true)
    dir = joinpath(root, _tag())
    mkpath(dir)
    stage = mktempdir()
    cp(library, joinpath(stage, _lib_name()))
    archive = joinpath(dir, "libpdf_oxide-$(_tag())-$(_platform_key()).tar.gz")
    run(`tar -czf $archive -C $stage $(_lib_name())`)
    if manifest
        gen = joinpath(_REPO_DIR, "scripts", "generate_native_manifest.py")
        run(`python3 $gen --version $(_tag()) --dir $dir --platforms $(_platform_key())`)
    end
    return (
        base_url = "file://" * root,
        dir = dir,
        manifest = joinpath(dir, "native-manifest.json"),
    )
end

# Run julia in a child process with the loader's variables removed, so only an
# installed library can be found. Returns (exit code, combined output).
function _julia(code; project, env = Pair{String,Any}[], dir = pwd())
    out = IOBuffer()
    cleared = [
        "PDF_OXIDE_LIB_PATH" => nothing,
        "PDF_OXIDE_LIB_DIR" => nothing,
        "LD_LIBRARY_PATH" => nothing,
        "DYLD_LIBRARY_PATH" => nothing,
        "PDF_OXIDE_SKIP_DOWNLOAD" => nothing,
        "JULIA_PKG_OFFLINE" => "true",
        # `Pkg.test` runs the suite with a load path of its test sandbox;
        # the child has a project of its own and takes the default load path,
        # which holds the standard library (Pkg) on every Julia version.
        "JULIA_LOAD_PATH" => nothing,
    ]
    proc = withenv(cleared..., env...) do
        run(
            pipeline(
                ignorestatus(Cmd(`$_JULIA --project=$project -e $code`; dir = dir));
                stdout = out,
                stderr = out,
            ),
        )
    end
    return proc.exitcode, String(take!(out))
end

@testset "native library install" begin
    library = _built_library()
    have_library = isfile(library)

    @testset "install verifies the archive and the loader finds it" begin
        if !have_library
            @test_skip "no built cdylib: set PDF_OXIDE_LIB_DIR"
        else
            root = mktempdir()
            rel = _make_release(root; library = library)
            cache = joinpath(root, "cache")
            consumer = joinpath(root, "consumer")
            mkpath(consumer)
            env = [
                "PDF_OXIDE_NATIVE_BASE_URL" => rel.base_url,
                "PDF_OXIDE_CACHE_DIR" => cache,
            ]
            rc, out = _julia(
                "using Pkg; Pkg.develop(path=$(repr(_PKG_DIR))); Pkg.build(\"PdfOxide\")";
                project = consumer,
                env = env,
            )
            @test rc == 0
            rc == 0 || println(out)
            installed = joinpath(
                cache,
                string(PdfOxide._package_version()),
                _platform_key(),
                _lib_name(),
            )
            @test isfile(installed)
            rc, out = _julia(
                "using PdfOxide; print(\"loaded \", length(to_bytes(from_markdown(\"# x\"))))";
                project = consumer,
                env = ["PDF_OXIDE_CACHE_DIR" => cache],
            )
            @test rc == 0
            @test occursin("loaded", out)
            rc == 0 || println(out)
        end
    end

    @testset "install refuses what it cannot verify" begin
        if !have_library
            @test_skip "no built cdylib: set PDF_OXIDE_LIB_DIR"
        else
            installed(cache) = joinpath(
                cache,
                string(PdfOxide._package_version()),
                _platform_key(),
                _lib_name(),
            )

            # No manifest in the release.
            root = mktempdir()
            rel = _make_release(root; library = library, manifest = false)
            cache = joinpath(root, "cache")
            err = try
                PdfOxide.install_native_library(base_url = rel.base_url, cache_dir = cache)
                nothing
            catch e
                e
            end
            @test err isa ErrorException
            @test err !== nothing &&
                  occursin("native-manifest.json", sprint(showerror, err))
            @test !isfile(installed(cache))

            # A checksum that does not match.
            root = mktempdir()
            rel = _make_release(root; library = library)
            m = JSON.parsefile(rel.manifest)
            m["platforms"][_platform_key()]["sha256"] = repeat("0", 64)
            write(rel.manifest, JSON.json(m))
            cache = joinpath(root, "cache")
            err = try
                PdfOxide.install_native_library(base_url = rel.base_url, cache_dir = cache)
                nothing
            catch e
                e
            end
            @test err isa ErrorException
            @test err !== nothing &&
                  occursin("checksum mismatch", lowercase(sprint(showerror, err)))
            @test !isfile(installed(cache))

            # A manifest published for another version.
            root = mktempdir()
            rel = _make_release(root; library = library)
            m = JSON.parsefile(rel.manifest)
            m["version"] = "v0.0.1"
            write(rel.manifest, JSON.json(m))
            cache = joinpath(root, "cache")
            err = try
                PdfOxide.install_native_library(base_url = rel.base_url, cache_dir = cache)
                nothing
            catch e
                e
            end
            @test err isa ErrorException
            @test err !== nothing && occursin("v0.0.1", sprint(showerror, err))
            @test !isfile(installed(cache))
        end
    end

    @testset "loading without a library names the command that installs it" begin
        # The package in a checkout with nothing built in it: the loader looks
        # in the checkout the package is in, and this one may hold a build.
        checkout = mktempdir()
        package = joinpath(checkout, "julia")
        cp(_PKG_DIR, package)
        load(dir) = _julia(
            "using PdfOxide; print(\"loaded \", PdfOxide.LIB)";
            project = package,
            env = ["PDF_OXIDE_CACHE_DIR" => mktempdir()],
            dir = dir,
        )
        rc, out = load(pwd())
        @test rc != 0
        @test occursin("Pkg.build(\"PdfOxide\")", out)

        # Libraries where a relative path would find them.
        started_in = joinpath(mktempdir(), "folder")
        for dir in (started_in, dirname(started_in))
            planted = joinpath(dir, "target", "release", _lib_name())
            mkpath(dirname(planted))
            write(planted, "planted")
        end
        rc, out = load(started_in)
        @test rc != 0
        @test occursin("Pkg.build(\"PdfOxide\")", out)

        if !have_library
            @test_skip "no built cdylib: set PDF_OXIDE_LIB_DIR"
        else
            built = joinpath(checkout, "target", "release", _lib_name())
            mkpath(dirname(built))
            cp(library, built)
            rc, out = load(started_in)
            @test rc == 0
            @test occursin("loaded", out)
        end
    end
end
