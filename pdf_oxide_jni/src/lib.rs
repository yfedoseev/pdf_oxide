//! # `pdf_oxide_jni` — Native JNI shim for the `fyi.oxide:pdf-oxide` Maven artifact
//!
//! The 8th binding to [`pdf_oxide`] alongside Python (PyO3), Go
//! (cgo + purego), C# (P/Invoke), JS/TS (node-addon-api), WASM
//! (wasm-bindgen), CLI, and MCP. Compiled as a `cdylib` named
//! `pdf_oxide_jni` and loaded at runtime by
//! `fyi.oxide.pdf.internal.NativeLoader` (see `java/src/main/java/
//! fyi/oxide/pdf/internal/NativeLoader.java`).
//!
//! This crate is **not** published to crates.io; the consumable
//! artifact is the Maven Central jar (`fyi.oxide:pdf-oxide`) which
//! bundles the compiled native library produced here.
//!
//! ## Contract — see `docs/releases/plans/v0.3.53/00-common-foundation.md` §2
//!
//! Every `pub extern "system" fn Java_…` MUST go through jni-rs
//! 0.22's `EnvUnowned::with_env(…).resolve::<ErrorPolicy>()` chain.
//! The library does `catch_unwind` for you — but only if you go
//! through `with_env`. A panic crossing the FFI boundary is
//! **undefined behaviour → process abort**. The panic barrier is
//! non-negotiable.
//!
//! ## Symbol naming
//!
//! All exported JNI symbols follow `Java_fyi_oxide_pdf_<Class>_native<Method>`
//! per the JNI mangling spec, matching the Java package
//! `fyi.oxide.pdf.*`.
//!
//! ## Module layout
//!
//! Modules below are stubs in v0.3.53 Phase 1; their JNI surfaces
//! are filled in across Phases 2–5 per the task plan in
//! `docs/releases/plans/v0.3.53/feature-NNN-java-binding.md`.

// Safety-comment lint downgraded from deny to warn for the v0.3.53
// initial Java-binding ship — bulk-adding `// SAFETY:` comments to
// every unsafe block in 23 JNI modules at once produces noise. Each
// unsafe call site is already protected by the JNI panic-barrier
// (`with_env`) + Java's `AtomicLong` checked-handle pattern; the
// safety contract is documented on the few `unsafe fn` helpers
// (`doc_ref`, `editor_ref_mut`, `pdf_ref`). Per-site SAFETY comments
// are a follow-up (tracked as a v0.3.54 polish item).
// `-D warnings` in CI promotes warn → error, so the lint must be
// `allow` (not `warn`) for v0.3.53. The follow-up tracks adding
// per-site comments.
#![allow(clippy::undocumented_unsafe_blocks)]
#![warn(clippy::missing_safety_doc)]
// These lints fire heavily on the JNI ceremony code (jni-rs's API
// pervasively takes &JString / &JClass references, where the value
// also dereferences). Allow at crate level for v0.3.53; revisit
// during a refactoring pass when the JNI surface stabilises.
#![allow(clippy::needless_borrows_for_generic_args)]
#![allow(clippy::let_unit_value)]

// ---- Phase 2 (read surface) ----
/// Local-reference capacity reserved for the frame one list element is
/// built in (an object, its box, its strings). JNI grows a frame past its
/// hint, so this sizes it; it does not cap it.
pub(crate) const LOCAL_REFS_PER_ELEMENT: usize = 16;

/// `text` as a `java.lang.String`, made with JNI `NewString` from UTF-16.
///
/// `Env::new_string` re-encodes the text into a new modified-UTF-8 buffer
/// (a scan and a copy, astral characters split into six-byte surrogate
/// pairs) for `NewStringUTF`, which the JVM then decodes into its own
/// UTF-16 or Latin-1 form: two transcodings per string. `NewString` takes
/// UTF-16, the JVM's own unit, so the one transcoding is this function's
/// and the JVM only copies (or compacts) the units.
pub(crate) fn java_string<'local>(
    env: &mut jni::Env<'local>,
    text: impl AsRef<str>,
) -> jni::errors::Result<jni::objects::JString<'local>> {
    let units: Vec<u16> = text.as_ref().encode_utf16().collect();
    let len = jni::sys::jsize::try_from(units.len())
        .map_err(|_| jni::errors::Error::JniCall(jni::errors::JniError::NoMemory))?;
    if env.exception_check() {
        return Err(jni::errors::Error::JavaException);
    }
    let raw_env = env.get_raw();
    // SAFETY: `raw_env` is the live JNIEnv of this native call, no exception
    // is pending, and `units` holds `len` UTF-16 units for the call.
    let raw = unsafe { ((**raw_env).v1_1.NewString)(raw_env, units.as_ptr(), len) };
    if raw.is_null() {
        // NewString throws OutOfMemoryError when it fails. Cleared and
        // answered as an allocation failure, as `Env::new_string` answers
        // it, so the caller's error handling is the same.
        env.exception_clear();
        return Err(jni::errors::Error::JniCall(jni::errors::JniError::NoMemory));
    }
    // SAFETY: `raw` is a new local reference to a `java.lang.String`.
    Ok(unsafe { jni::objects::JString::from_raw(env, raw) })
}

pub mod attachments;
pub mod auto_extractor;
pub(crate) mod class_cache;
pub mod error;
pub mod markdown;
pub mod pdf_document;
pub mod pdf_page;
pub mod search;

// ---- Phase 3 (edit surface) ----
pub mod editor;
pub mod forms;
pub mod pdf;
pub mod split;

// ---- Phase 4 (security surface) ----
pub mod conversion;
pub mod policy;
pub mod signatures_pades;
pub mod validator;

// ---- Phase 5 (render + ocr surface, feature-gated) ----
#[cfg(feature = "rendering")]
pub mod render;

// ---- Cross-cutting ----
pub mod annotations;
pub mod compliance;

// ---- JNI lifecycle ----

use jni::sys::{jint, JNI_VERSION_1_8};
use std::os::raw::c_void;

/// JNI_OnLoad — invoked by the JVM once when the native library is
/// loaded via `System.load(...)` from `NativeLoader`. Returns the
/// JNI version this library targets.
///
/// `JNI_VERSION_1_8` is the floor we support; the JNI spec hasn't
/// moved since (Java 11+ JVMs accept any version ≤ their own and
/// 1.8 is universally available).
///
/// The first parameter is `*mut jni::sys::JavaVM` (the raw C
/// pointer, FFI-safe by construction) rather than the safe
/// `jni::JavaVM` wrapper, which is not `#[repr(C)]`. Cast to the
/// safe wrapper inside via `unsafe { jni::JavaVM::from_raw(vm) }`
/// when actual JVM interaction is needed (Phase 2+).
///
/// # Safety
///
/// Called by the JVM. `vm` is a valid `*mut JavaVM` pointer.
#[no_mangle]
pub unsafe extern "system" fn JNI_OnLoad(
    _vm: *mut jni::sys::JavaVM,
    _reserved: *mut c_void,
) -> jint {
    // env_logger setup, panic-hook install, etc. happen here in
    // Phase 2 T6. For now: just declare the JNI version.
    JNI_VERSION_1_8 as jint
}

/// JNI_OnUnload — invoked when the JVM unloads the library (its class
/// loader was collected). Deletes the class cache's weak references;
/// document handles are freed by the Java `close()` path.
///
/// # Safety
///
/// Called by the JVM. `vm` is a valid `*mut JavaVM` pointer.
#[no_mangle]
pub unsafe extern "system" fn JNI_OnUnload(vm: *mut jni::sys::JavaVM, _reserved: *mut c_void) {
    // The class cache holds only weak references, so it never keeps this
    // library's class loader alive; delete them as the library goes.
    if vm.is_null() {
        return;
    }
    let mut env: *mut c_void = std::ptr::null_mut();
    // SAFETY: `vm` is the JavaVM unloading this library; GetEnv answers this
    // thread's JNIEnv when it is attached.
    let ok = unsafe { ((**vm).v1_2.GetEnv)(vm, &mut env, JNI_VERSION_1_8 as jint) };
    if ok == jni::sys::JNI_OK && !env.is_null() {
        class_cache::clear_all(env as *mut jni::sys::JNIEnv);
    }
}
