# Download, verify and install the native `libpdf_oxide` library for this
# package's version. Included by the PdfOxide module and by deps/build.jl,
# which `Pkg.add` / `Pkg.build` runs, so a consuming project gets the library
# at install time.
#
# The archive `libpdf_oxide-v<version>-<platform>.tar.gz` and the checksum
# manifest `native-manifest.json` come from the GitHub Release of this
# version (the release workflow writes the manifest from the archives it
# uploads). The archive is installed only if its SHA-256 matches the manifest
# entry for this platform and the manifest is for this version; anything else
# is an error and leaves nothing installed. There is no way to skip the check.

import Downloads
import JSON
import SHA
import TOML

const _NATIVE_BASE_URL = "https://github.com/yfedoseev/pdf_oxide/releases/download"
const _MANIFEST_NAME = "native-manifest.json"

"""This package's version, read from its Project.toml."""
_package_version() =
    VersionNumber(TOML.parsefile(joinpath(@__DIR__, "..", "Project.toml"))["version"])

_lib_name() =
    Sys.isapple() ? "libpdf_oxide.dylib" :
    Sys.iswindows() ? "pdf_oxide.dll" : "libpdf_oxide.so"

"""The release platform key for this host, or `nothing` when none ships."""
function _platform_key()
    arm = Sys.ARCH in (:aarch64, :arm64)
    x64 = Sys.ARCH === :x86_64
    Sys.islinux() && return arm ? "linux-aarch64" : x64 ? "linux-x86_64" : nothing
    Sys.isapple() && return arm ? "darwin-arm64" : x64 ? "darwin-x86_64" : nothing
    Sys.iswindows() && return x64 ? "windows-x64" : nothing
    return nothing
end

"""Root of the install cache: `PDF_OXIDE_CACHE_DIR`, else `<depot>/pdf_oxide`."""
function native_cache_root()
    root = get(ENV, "PDF_OXIDE_CACHE_DIR", "")
    return isempty(root) ? joinpath(first(DEPOT_PATH), "pdf_oxide") : root
end

"""Where the installer puts the library for this version, or `nothing`."""
function installed_library_path(; cache_dir::AbstractString = native_cache_root())
    key = _platform_key()
    key === nothing && return nothing
    return joinpath(cache_dir, string(_package_version()), key, _lib_name())
end

# Remove the userinfo and the query/fragment of every URL in `text`, so a
# mirror URL carrying a password or token never reaches output or an error.
function _scrub_secrets(text::AbstractString)
    text = replace(text, r"\b([a-zA-Z][a-zA-Z0-9+.-]*://)[^/\s@]*@" => s"\1")
    return replace(text, r"\b([a-zA-Z][a-zA-Z0-9+.-]*://[^\s?#]*)[?#]\S*" => s"\1")
end

_install_error(msg) = error("pdf_oxide: " * _scrub_secrets(msg))

function _fetch(url::AbstractString, dest::AbstractString)
    m = match(r"^([a-zA-Z][a-zA-Z0-9+.-]*)://", url)
    scheme = m === nothing ? "" : lowercase(m.captures[1])
    scheme in ("https", "file") ||
        _install_error("refusing to download over $(scheme): $url")
    try
        # Every redirect stays on https (libcurl's default also allows http).
        downloader = Downloads.Downloader()
        downloader.easy_hook =
            (easy, info) -> Downloads.Curl.setopt(
                easy,
                Downloads.Curl.CURLOPT_REDIR_PROTOCOLS,
                Downloads.Curl.CURLPROTO_HTTPS,
            )
        Downloads.download(url, dest; downloader = downloader)
    catch e
        e isa InterruptException && rethrow()
        return false
    end
    return isfile(dest) && filesize(dest) > 0
end

"""
    install_native_library(; base_url, cache_dir) -> path

Download, verify and install the native library for this package's version;
return its path. `base_url` defaults to `PDF_OXIDE_NATIVE_BASE_URL`, else the
project's GitHub Releases; assets are fetched from `<base_url>/v<version>/`.
Throws an `ErrorException` saying why when the library cannot be downloaded
or verified.
"""
function install_native_library(;
    base_url::AbstractString = get(ENV, "PDF_OXIDE_NATIVE_BASE_URL", ""),
    cache_dir::AbstractString = native_cache_root(),
)
    key = _platform_key()
    key === nothing && _install_error(
        "no prebuilt library ships for $(Sys.KERNEL) $(Sys.ARCH); build libpdf_oxide " *
        "from source and set PDF_OXIDE_LIB_PATH",
    )
    target = installed_library_path(; cache_dir = cache_dir)
    isfile(target) && return target
    base = rstrip(isempty(base_url) ? _NATIVE_BASE_URL : base_url, '/')
    tag = "v" * string(_package_version())
    libname = _lib_name()

    work = mktempdir()
    try
        manifest_url = "$base/$tag/$_MANIFEST_NAME"
        manifest_path = joinpath(work, _MANIFEST_NAME)
        _fetch(manifest_url, manifest_path) || _install_error(
            "could not download the checksum manifest $_MANIFEST_NAME from $manifest_url; " *
            "the native library cannot be verified, so it is not installed",
        )
        manifest = try
            JSON.parsefile(manifest_path)
        catch
            _install_error("$_MANIFEST_NAME from $manifest_url is not valid JSON")
        end
        (
            manifest isa AbstractDict &&
            get(manifest, "platforms", nothing) isa AbstractDict
        ) || _install_error("$_MANIFEST_NAME from $manifest_url has no `platforms` table")
        published = get(manifest, "version", nothing)
        published == tag || _install_error(
            "$_MANIFEST_NAME from $manifest_url is for $(something(published, "(no version)")), not $tag",
        )
        entry = get(manifest["platforms"], key, nothing)
        entry isa AbstractDict ||
            _install_error("$_MANIFEST_NAME for $tag has no entry for $key")
        expected_file = "libpdf_oxide-$tag-$key.tar.gz"
        get(entry, "file", nothing) == expected_file ||
            _install_error("$_MANIFEST_NAME entry for $key does not name $expected_file")
        sha = get(entry, "sha256", nothing)
        (sha isa AbstractString && occursin(r"^[0-9a-f]{64}$", sha)) || _install_error(
            "$_MANIFEST_NAME entry for $key has no valid sha256 (want 64 lowercase hex digits)",
        )

        archive_url = "$base/$tag/$expected_file"
        archive = joinpath(work, "archive.tar.gz")
        _fetch(archive_url, archive) || _install_error("download failed: $archive_url")
        actual = bytes2hex(open(SHA.sha256, archive))
        actual == sha || _install_error(
            "checksum mismatch for $expected_file — refusing to install.\n" *
            "  expected $sha\n  got      $actual",
        )

        stage = joinpath(work, "stage")
        mkpath(stage)
        # Extract only the library; nothing else in the archive is written.
        ok = success(pipeline(`tar -xzf $archive -C $stage $libname`; stderr = devnull))
        extracted = joinpath(stage, libname)
        (ok && isfile(extracted) && !islink(extracted)) ||
            _install_error("archive $expected_file does not contain $libname")
        mkpath(dirname(target))
        partial = target * ".partial"
        cp(extracted, partial; force = true)
        mv(partial, target; force = true)
        return target
    finally
        rm(work; recursive = true, force = true)
    end
end
