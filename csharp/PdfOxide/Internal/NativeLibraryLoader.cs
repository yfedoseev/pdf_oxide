using System;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace PdfOxide.Internal
{
    /// <summary>
    /// Finds the native pdf_oxide library where every binding looks for it:
    /// <c>PDF_OXIDE_LIB_PATH</c> (the file), then <c>PDF_OXIDE_LIB_DIR</c> (a
    /// directory holding it), then the package's <c>runtimes/</c> folder and
    /// the system search path (the runtime's default probing). A library whose
    /// <c>pdf_oxide_version()</c> is not this package's version is refused.
    /// </summary>
    internal static class NativeLibraryLoader
    {
        private const string LibName = "pdf_oxide";
        private static int _registered;

        /// <summary>Whether the resolver is installed.</summary>
        internal static bool IsRegistered => System.Threading.Volatile.Read(ref _registered) != 0;

        /// <summary>
        /// Installs the resolver for this assembly's imports of the library.
        /// Called once, before the first native call.
        /// </summary>
        internal static void Register()
        {
            if (System.Threading.Interlocked.Exchange(ref _registered, 1) != 0)
            {
                return;
            }
            NativeLibrary.SetDllImportResolver(typeof(NativeLibraryLoader).Assembly, Resolve);
        }

        private static IntPtr Resolve(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
        {
            if (libraryName != LibName)
            {
                return IntPtr.Zero;
            }
            var path = LibraryFromEnvironment(Environment.GetEnvironmentVariable);
            IntPtr handle;
            if (path is not null)
            {
                handle = NativeLibrary.Load(path);
            }
            else if (!NativeLibrary.TryLoad(libraryName, assembly, searchPath, out handle))
            {
                // Not found: the runtime reports DllNotFoundException as usual.
                return IntPtr.Zero;
            }
            var mismatch = VersionMismatch(LoadedVersion(handle), path ?? libraryName);
            if (mismatch is not null)
            {
                NativeLibrary.Free(handle);
                throw new DllNotFoundException(mismatch);
            }
            return handle;
        }

        /// <summary>This package's version, without build metadata.</summary>
        internal static string BindingVersion()
        {
            var attr = typeof(NativeLibraryLoader).Assembly
                .GetCustomAttribute<AssemblyInformationalVersionAttribute>();
            var version = attr?.InformationalVersion
                ?? typeof(NativeLibraryLoader).Assembly.GetName().Version?.ToString(3)
                ?? "(unknown)";
            var plus = version.IndexOf('+');
            return plus < 0 ? version : version.Substring(0, plus);
        }

        private static unsafe string LoadedVersion(IntPtr handle)
        {
            if (!NativeLibrary.TryGetExport(handle, "pdf_oxide_version", out var versionFn)
                || !NativeLibrary.TryGetExport(handle, "free_string", out var freeFn))
            {
                return "(no pdf_oxide_version export)";
            }
            var ptr = ((delegate* unmanaged[Cdecl]<IntPtr>)versionFn)();
            if (ptr == IntPtr.Zero)
            {
                return "(unknown)";
            }
            var version = Marshal.PtrToStringUTF8(ptr) ?? "(unknown)";
            ((delegate* unmanaged[Cdecl]<IntPtr, void>)freeFn)(ptr);
            return version;
        }

        /// <summary>
        /// Why the library at <paramref name="path"/> cannot be used with this
        /// package, or <c>null</c>. A library of another version (an exported
        /// development build in PDF_OXIDE_LIB_PATH or PDF_OXIDE_LIB_DIR, a stale
        /// system copy) does not match the functions this package imports.
        /// </summary>
        internal static string? VersionMismatch(string loaded, string path)
        {
            var expected = BindingVersion();
            if (loaded == expected)
            {
                return null;
            }
            return $"The pdf_oxide native library at {path} is version {loaded}, but this package is version "
                + $"{expected}. Point PDF_OXIDE_LIB_PATH or PDF_OXIDE_LIB_DIR at a {expected} library, "
                + "or unset them to use the one the package ships.";
        }

        /// <summary>The library's file name on this platform.</summary>
        internal static string PlatformLibraryName()
        {
            if (OperatingSystem.IsWindows())
            {
                return "pdf_oxide.dll";
            }
            return OperatingSystem.IsMacOS() ? "libpdf_oxide.dylib" : "libpdf_oxide.so";
        }

        /// <summary>
        /// The library the environment names, or <c>null</c> when it names none.
        /// </summary>
        /// <exception cref="DllNotFoundException">
        /// <c>PDF_OXIDE_LIB_PATH</c> names a file that does not exist.
        /// </exception>
        internal static string? LibraryFromEnvironment(Func<string, string?> env)
        {
            var path = env("PDF_OXIDE_LIB_PATH");
            if (!string.IsNullOrEmpty(path))
            {
                if (Directory.Exists(path))
                {
                    throw new DllNotFoundException(
                        $"PDF_OXIDE_LIB_PATH is set to {path}, which is a directory; name the library file, "
                        + "or set PDF_OXIDE_LIB_DIR to the directory.");
                }
                if (!File.Exists(path))
                {
                    throw new DllNotFoundException($"PDF_OXIDE_LIB_PATH is set to {path}, which does not exist.");
                }
                return path;
            }
            var dir = env("PDF_OXIDE_LIB_DIR");
            if (!string.IsNullOrEmpty(dir))
            {
                var candidate = Path.Combine(dir, PlatformLibraryName());
                if (File.Exists(candidate))
                {
                    return candidate;
                }
            }
            return null;
        }
    }
}
