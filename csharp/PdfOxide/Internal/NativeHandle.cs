using System;
using Microsoft.Win32.SafeHandles;

namespace PdfOxide.Internal
{
    /// <summary>
    /// Safe handle wrapper for native Rust pointers with automatic cleanup.
    /// Uses SafeHandle for guaranteed resource cleanup and thread safety.
    /// </summary>
    /// <remarks>
    /// This class ensures that native resources are properly released even if an exception occurs.
    /// It is derived from SafeHandleZeroOrMinusOneIsInvalid which treats zero and -1 as invalid handles.
    /// </remarks>
    public sealed class NativeHandle : SafeHandleZeroOrMinusOneIsInvalid
    {
        private readonly Action<IntPtr>? _finalizer;

        /// <summary>
        /// Initializes a new instance of the <see cref="NativeHandle"/> class.
        /// </summary>
        /// <remarks>
        /// This constructor creates an invalid handle that can be set later.
        /// </remarks>
        public NativeHandle() : base(true)
        {
        }

        /// <summary>
        /// Initializes a new instance of the <see cref="NativeHandle"/> class with a handle and finalizer.
        /// </summary>
        /// <param name="handle">The native pointer.</param>
        /// <param name="finalizer">The cleanup action to call when the handle is released.</param>
        /// <exception cref="ArgumentNullException">Thrown if <paramref name="finalizer"/> is null.</exception>
        public NativeHandle(IntPtr handle, Action<IntPtr> finalizer) : base(true)
        {
            _finalizer = finalizer ?? throw new ArgumentNullException(nameof(finalizer));
            SetHandle(handle);
        }

        /// <summary>
        /// This handle, owning its pointer with <paramref name="free"/>: a handle the
        /// marshaller built for an import's result has no free function, so disposing it
        /// (or its finalizer) freed nothing. Its pointer moves to a new handle that frees
        /// it with <paramref name="free"/>, and this one is left invalid, so the pointer is
        /// freed exactly once. A handle that already frees its pointer, or holds none, is
        /// returned as it is.
        /// </summary>
        internal NativeHandle Owning(Action<IntPtr> free)
        {
            ArgumentNullException.ThrowIfNull(free);
            if (_finalizer != null || IsInvalid || IsClosed)
            {
                return this;
            }
            var owned = new NativeHandle(handle, free);
            SetHandleAsInvalid();
            ReleasesForTests.Owned();
            return owned;
        }

        /// <summary>
        /// The pointer, held for the length of a native call: the handle is not released
        /// (by its finalizer or a concurrent Dispose) until the returned lease is
        /// disposed, so a raw pointer passed to the native side stays valid for the call.
        /// </summary>
        internal Lease LeasePointer() => new Lease(this);

        /// <summary>A reference held on a <see cref="NativeHandle"/>; disposing it releases it.</summary>
        internal readonly struct Lease : IDisposable
        {
            private readonly NativeHandle _owner;
            private readonly bool _added;

            internal Lease(NativeHandle owner)
            {
                ObjectDisposedException.ThrowIf(owner.IsInvalid || owner.IsClosed, owner);
                _owner = owner;
                bool added = false;
                owner.DangerousAddRef(ref added);
                _added = added;
            }

            /// <summary>The pointer, valid until this lease is disposed.</summary>
            internal IntPtr Ptr => _owner.DangerousGetHandle();

            public void Dispose()
            {
                if (_added)
                {
                    _owner.DangerousRelease();
                }
            }
        }

        /// <summary>
        /// Gets the underlying pointer value.
        /// </summary>
        /// <value>The native pointer.</value>
        /// <exception cref="ObjectDisposedException">Thrown if the handle has been disposed.</exception>
        public IntPtr Ptr
        {
            get
            {
                ObjectDisposedException.ThrowIf(IsInvalid || IsClosed, this);
                return handle;
            }
        }

        /// <summary>
        /// Gets the raw underlying pointer value without lifetime checks.
        /// Useful for comparing against <see cref="IntPtr.Zero"/> and passing to free functions.
        /// </summary>
        /// <value>The native pointer, or <see cref="IntPtr.Zero"/> if invalid.</value>
        public IntPtr Value => handle;

        /// <summary>
        /// Releases the native handle.
        /// </summary>
        /// <returns>True if the handle was successfully released, false otherwise.</returns>
        protected override bool ReleaseHandle()
        {
            if (!IsInvalid && _finalizer != null)
            {
                try
                {
                    _finalizer(handle);
                    ReleasesForTests.Released();
                }
                catch
                {
                    // Suppress finalizer exceptions but still report the handle as
                    // released — returning false from ReleaseHandle causes the runtime
                    // to retry finalization, which would loop forever for a finalizer
                    // that always throws.
                }
            }
            return true;
        }
    }

    /// <summary>
    /// Counts the native pointers handed to an owning handle and freed by one, so a test
    /// can see a dispose free its pointer.
    /// </summary>
    internal static class ReleasesForTests
    {
        private static long _owned;
        private static long _released;

        internal static long OwnedCount => System.Threading.Interlocked.Read(ref _owned);

        internal static long ReleasedCount => System.Threading.Interlocked.Read(ref _released);

        internal static void Owned() => System.Threading.Interlocked.Increment(ref _owned);

        internal static void Released() => System.Threading.Interlocked.Increment(ref _released);
    }
}
