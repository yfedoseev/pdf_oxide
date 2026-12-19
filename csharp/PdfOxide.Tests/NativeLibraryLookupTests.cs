using System;
using System.Collections.Generic;
using System.IO;
using PdfOxide.Internal;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>
    /// The loader looks for the native library where every binding looks:
    /// PDF_OXIDE_LIB_PATH (the file), then PDF_OXIDE_LIB_DIR (a directory
    /// holding it), then the package's runtimes folder and the system. Only the
    /// lookup runs here, against a given environment; nothing is loaded.
    /// </summary>
    public sealed class NativeLibraryLookupTests : IDisposable
    {
        private readonly string _dir = Path.Combine(Path.GetTempPath(), "pdf_oxide_lookup_" + Guid.NewGuid().ToString("N"));

        public NativeLibraryLookupTests() => Directory.CreateDirectory(_dir);

        public void Dispose() => Directory.Delete(_dir, recursive: true);

        private string Touch(string name)
        {
            var path = Path.Combine(_dir, name);
            File.WriteAllBytes(path, Array.Empty<byte>());
            return path;
        }

        private static Func<string, string?> Env(Dictionary<string, string> vars) =>
            name => vars.TryGetValue(name, out var v) ? v : null;

        [Fact]
        public void TheLibraryPathVariableNamesTheFileLoaded()
        {
            var lib = Touch("custom-name.so");
            var env = Env(new() { ["PDF_OXIDE_LIB_PATH"] = lib });
            Assert.Equal(lib, NativeLibraryLoader.LibraryFromEnvironment(env));
        }

        [Fact]
        public void ALibraryPathThatDoesNotExistFailsNamingIt()
        {
            var env = Env(new() { ["PDF_OXIDE_LIB_PATH"] = Path.Combine(_dir, "absent.so") });
            var e = Assert.Throws<DllNotFoundException>(() => NativeLibraryLoader.LibraryFromEnvironment(env));
            Assert.Contains("PDF_OXIDE_LIB_PATH", e.Message);
        }

        [Fact]
        public void TheLibraryDirVariableNamesTheDirectoryLookedIn()
        {
            var lib = Touch(NativeLibraryLoader.PlatformLibraryName());
            var env = Env(new() { ["PDF_OXIDE_LIB_DIR"] = _dir });
            Assert.Equal(lib, NativeLibraryLoader.LibraryFromEnvironment(env));
        }

        [Fact]
        public void TheLibraryPathWinsOverTheLibraryDir()
        {
            Touch(NativeLibraryLoader.PlatformLibraryName());
            var lib = Touch("chosen.so");
            var env = Env(new() { ["PDF_OXIDE_LIB_DIR"] = _dir, ["PDF_OXIDE_LIB_PATH"] = lib });
            Assert.Equal(lib, NativeLibraryLoader.LibraryFromEnvironment(env));
        }

        [Fact]
        public void NeitherVariableLeavesTheDefaultSearch()
        {
            Assert.Null(NativeLibraryLoader.LibraryFromEnvironment(Env(new())));
        }

        [Fact]
        public void ALibraryOfAnotherVersionIsRefusedNamingBoth()
        {
            var expected = NativeLibraryLoader.BindingVersion();
            var msg = NativeLibraryLoader.VersionMismatch("0.3.70", "/opt/dev/libpdf_oxide.so");
            Assert.NotNull(msg);
            Assert.Contains("0.3.70", msg);
            Assert.Contains(expected, msg);
            Assert.Contains("/opt/dev/libpdf_oxide.so", msg);
            Assert.Null(NativeLibraryLoader.VersionMismatch(expected, "/x.so"));
        }

        [Fact]
        public void TheResolverIsInstalledBeforeTheFirstNativeCall()
        {
            System.Runtime.CompilerServices.RuntimeHelpers.RunClassConstructor(typeof(NativeMethods).TypeHandle);
            Assert.True(NativeLibraryLoader.IsRegistered);
        }

        [Fact]
        public void ALibraryDirWithoutTheLibraryFallsThrough()
        {
            var env = Env(new() { ["PDF_OXIDE_LIB_DIR"] = _dir });
            Assert.Null(NativeLibraryLoader.LibraryFromEnvironment(env));
        }

        [Fact]
        public void ALibraryPathThatIsADirectoryFailsNamingIt()
        {
            var env = Env(new() { ["PDF_OXIDE_LIB_PATH"] = _dir });
            var e = Assert.Throws<DllNotFoundException>(() => NativeLibraryLoader.LibraryFromEnvironment(env));
            Assert.Contains("PDF_OXIDE_LIB_PATH", e.Message);
        }
    }
}
