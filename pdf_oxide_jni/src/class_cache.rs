//! The classes, methods and enum constants the list builders use, looked up
//! once instead of on every call.
//!
//! A list read began with up to six `FindClass`/`GetMethodID` lookups, and
//! an enum constant was read by name (`GetStaticFieldID`) for every item.
//! Each class is now kept as a **weak** global reference beside the IDs
//! resolved from it. A weak reference does not keep the class, or the class
//! loader that defined it, alive: an application server that undeploys the
//! application can collect its loader and unload this library, and a
//! redeploy loads it again. A strong global reference would pin the loader,
//! and the redeploy would fail with `UnsatisfiedLinkError: ... already
//! loaded in another classloader`.
//!
//! Each use makes a local reference from the weak one. When that fails
//! (the class was collected: its loader is gone and the library was loaded
//! again into the same process image) the entry is resolved again from the
//! caller's class loader, IDs included, since IDs die with their class.
//! `JNI_OnUnload` deletes every weak reference.

use std::sync::RwLock;

use jni::errors::{Error, JniError, Result};
use jni::objects::{JClass, JMethodID, JObject, JStaticFieldID};
use jni::signature::{JavaType, RuntimeFieldSignature, RuntimeMethodSignature};
use jni::strings::JNIString;
use jni::sys::jweak;

/// What a builder needs from one class: its name, the methods it calls
/// (`(name, signature)`, constructors named `<init>`) and the static fields
/// it reads (enum constants).
pub(crate) struct Spec {
    class: &'static str,
    methods: &'static [(&'static str, &'static str)],
    statics: &'static [(&'static str, &'static str)],
}

/// A class resolved for this call: a local reference, and the IDs in the
/// order its [`Spec`] lists them.
pub(crate) struct Resolved<'local> {
    pub(crate) class: JClass<'local>,
    pub(crate) methods: Vec<JMethodID>,
    statics: Vec<JStaticFieldID>,
}

impl<'local> Resolved<'local> {
    /// The static object fields the [`Spec`] lists (enum constants), in its
    /// order, read once for this call.
    pub(crate) fn constants(&self, env: &mut jni::Env<'local>) -> Result<Vec<JObject<'local>>> {
        let mut out = Vec::with_capacity(self.statics.len());
        for field in &self.statics {
            // SAFETY: `field` is a static field of `self.class` whose
            // signature (an object type) the `Spec` declared and
            // `GetStaticFieldID` checked.
            let value =
                unsafe { env.get_static_field_unchecked(&self.class, *field, JavaType::Object)? };
            out.push(value.l()?);
        }
        Ok(out)
    }
}

/// A resolved class kept between calls.
struct Entry {
    class: jweak,
    methods: Vec<JMethodID>,
    statics: Vec<JStaticFieldID>,
}

// SAFETY: a weak global reference is valid on every thread of the VM, and
// the IDs are plain VM identifiers (`JMethodID`/`JStaticFieldID` are
// `Send + Sync`). Nothing writes through `class`.
unsafe impl Send for Entry {}
// SAFETY: as for `Send`.
unsafe impl Sync for Entry {}

/// One class's cache slot.
pub(crate) struct Slot {
    spec: Spec,
    entry: RwLock<Option<Entry>>,
}

impl Slot {
    const fn new(spec: Spec) -> Self {
        Self {
            spec,
            entry: RwLock::new(None),
        }
    }

    /// The class and its IDs, from the cache while its class is loaded,
    /// else looked up (from the caller's class loader) and kept.
    pub(crate) fn get<'local>(
        &'static self,
        env: &mut jni::Env<'local>,
    ) -> Result<Resolved<'local>> {
        {
            let entry = self.entry.read().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = entry.as_ref() {
                if let Some(class) = local_from_weak(env, entry.class)? {
                    return Ok(Resolved {
                        class,
                        methods: entry.methods.clone(),
                        statics: entry.statics.clone(),
                    });
                }
            }
        }
        let class = env.find_class(JNIString::from(self.spec.class))?;
        let mut methods = Vec::with_capacity(self.spec.methods.len());
        for (name, sig) in self.spec.methods {
            let sig = RuntimeMethodSignature::from_str(sig)?;
            methods.push(env.get_method_id(
                &class,
                JNIString::from(*name),
                sig.method_signature(),
            )?);
        }
        let mut statics = Vec::with_capacity(self.spec.statics.len());
        for (name, sig) in self.spec.statics {
            let sig = RuntimeFieldSignature::from_str(sig)?;
            statics.push(env.get_static_field_id(
                &class,
                JNIString::from(*name),
                sig.field_signature(),
            )?);
        }
        let weak = new_weak(env, &class)?;
        let mut entry = self.entry.write().unwrap_or_else(|e| e.into_inner());
        if let Some(old) = entry.take() {
            delete_weak(env.get_raw(), old.class);
        }
        *entry = Some(Entry {
            class: weak,
            methods: methods.clone(),
            statics: statics.clone(),
        });
        Ok(Resolved {
            class,
            methods,
            statics,
        })
    }

    /// Forget the class, deleting its weak reference.
    fn clear(&self, raw_env: *mut jni::sys::JNIEnv) {
        let mut entry = self.entry.write().unwrap_or_else(|e| e.into_inner());
        if let Some(old) = entry.take() {
            delete_weak(raw_env, old.class);
        }
    }
}

/// A weak global reference to `class`.
fn new_weak(env: &mut jni::Env<'_>, class: &JClass<'_>) -> Result<jweak> {
    let raw_env = env.get_raw();
    // SAFETY: `raw_env` is the live JNIEnv of this call and `class` a valid
    // local reference.
    let weak = unsafe { ((**raw_env).v1_2.NewWeakGlobalRef)(raw_env, class.as_raw()) };
    if weak.is_null() {
        env.exception_clear();
        return Err(Error::JniCall(JniError::NoMemory));
    }
    Ok(weak)
}

/// Delete `weak`, made by [`new_weak`] and no longer stored anywhere.
fn delete_weak(raw_env: *mut jni::sys::JNIEnv, weak: jweak) {
    if raw_env.is_null() || weak.is_null() {
        return;
    }
    // SAFETY: `raw_env` is a live JNIEnv of the calling thread and `weak` a
    // weak global reference this module made.
    unsafe { ((**raw_env).v1_2.DeleteWeakGlobalRef)(raw_env, weak) };
}

/// A local reference to the class `weak` names, or `None` once the class has
/// been collected.
fn local_from_weak<'local>(
    env: &mut jni::Env<'local>,
    weak: jweak,
) -> Result<Option<JClass<'local>>> {
    let raw_env = env.get_raw();
    // SAFETY: `weak` is a live weak reference; NewLocalRef answers null when
    // its object has been collected.
    let local = unsafe { ((**raw_env).v1_2.NewLocalRef)(raw_env, weak) };
    if local.is_null() {
        if env.exception_check() {
            return Err(Error::JavaException);
        }
        return Ok(None);
    }
    // SAFETY: `local` is a new local reference to a `java.lang.Class`.
    Ok(Some(unsafe { JClass::from_raw(env, local) }))
}

macro_rules! slots {
    ($($slot:ident => $class:literal, methods [$(($m:literal, $ms:literal)),* $(,)?], statics [$(($f:literal, $fs:literal)),* $(,)?];)*) => {
        $(pub(crate) static $slot: Slot = Slot::new(Spec {
            class: $class,
            methods: &[$(($m, $ms)),*],
            statics: &[$(($f, $fs)),*],
        });)*
        static ALL: &[&Slot] = &[$(&$slot),*];
    };
}

slots! {
    ARRAY_LIST => "java/util/ArrayList",
        methods [("<init>", "(I)V"), ("add", "(Ljava/lang/Object;)Z")], statics [];
    BBOX => "fyi/oxide/pdf/geometry/BBox",
        methods [("<init>", "(DDDD)V")], statics [];
    TEXT_WORD => "fyi/oxide/pdf/text/TextWord",
        methods [("<init>", "(Ljava/lang/String;Lfyi/oxide/pdf/geometry/BBox;FJF)V")], statics [];
    TEXT_LINE => "fyi/oxide/pdf/text/TextLine",
        methods [("<init>", "(Ljava/lang/String;Lfyi/oxide/pdf/geometry/BBox;Ljava/util/List;)V")], statics [];
    TEXT_CHAR => "fyi/oxide/pdf/text/TextChar",
        methods [("<init>", "(ILfyi/oxide/pdf/geometry/BBox;FZ)V")], statics [];
    TABLE => "fyi/oxide/pdf/table/Table",
        methods [("<init>", "(Lfyi/oxide/pdf/geometry/BBox;IILjava/util/List;)V")], statics [];
    TABLE_CELL => "fyi/oxide/pdf/table/TableCell",
        methods [("<init>", "(Ljava/lang/String;Lfyi/oxide/pdf/geometry/BBox;IIII)V")], statics [];
    EXTRACTED_IMAGE => "fyi/oxide/pdf/image/ExtractedImage",
        methods [("<init>", "([BLfyi/oxide/pdf/image/ImageFormat;Lfyi/oxide/pdf/geometry/BBox;II)V")],
        statics [];
    IMAGE_FORMAT => "fyi/oxide/pdf/image/ImageFormat",
        methods [],
        statics [
            ("JPEG", "Lfyi/oxide/pdf/image/ImageFormat;"),
            ("RAW", "Lfyi/oxide/pdf/image/ImageFormat;"),
        ];
    SEARCH_MATCH => "fyi/oxide/pdf/search/SearchMatch",
        methods [("<init>", "(ILfyi/oxide/pdf/geometry/BBox;Ljava/lang/String;Ljava/util/List;Z)V")], statics [];
    FORM_FIELD => "fyi/oxide/pdf/form/FormField",
        methods [("<init>", "(Ljava/lang/String;Lfyi/oxide/pdf/form/FormFieldType;Ljava/lang/String;Lfyi/oxide/pdf/geometry/BBox;I)V")],
        statics [];
    FORM_FIELD_TYPE => "fyi/oxide/pdf/form/FormFieldType",
        methods [],
        statics [
            ("TEXT", "Lfyi/oxide/pdf/form/FormFieldType;"),
            ("CHECKBOX", "Lfyi/oxide/pdf/form/FormFieldType;"),
            ("CHOICE", "Lfyi/oxide/pdf/form/FormFieldType;"),
            ("SIGNATURE", "Lfyi/oxide/pdf/form/FormFieldType;"),
        ];
    ANNOTATION => "fyi/oxide/pdf/annotation/Annotation",
        methods [("<init>", "(Lfyi/oxide/pdf/annotation/AnnotationType;ILfyi/oxide/pdf/geometry/BBox;Ljava/lang/String;Ljava/lang/String;)V")],
        statics [];
    ANNOTATION_TYPE => "fyi/oxide/pdf/annotation/AnnotationType",
        methods [],
        statics [
            ("TEXT", "Lfyi/oxide/pdf/annotation/AnnotationType;"),
            ("LINK", "Lfyi/oxide/pdf/annotation/AnnotationType;"),
            ("FREE_TEXT", "Lfyi/oxide/pdf/annotation/AnnotationType;"),
            ("LINE", "Lfyi/oxide/pdf/annotation/AnnotationType;"),
            ("SQUARE", "Lfyi/oxide/pdf/annotation/AnnotationType;"),
            ("CIRCLE", "Lfyi/oxide/pdf/annotation/AnnotationType;"),
            ("HIGHLIGHT", "Lfyi/oxide/pdf/annotation/AnnotationType;"),
            ("UNDERLINE", "Lfyi/oxide/pdf/annotation/AnnotationType;"),
            ("SQUIGGLY", "Lfyi/oxide/pdf/annotation/AnnotationType;"),
            ("STRIKEOUT", "Lfyi/oxide/pdf/annotation/AnnotationType;"),
            ("STAMP", "Lfyi/oxide/pdf/annotation/AnnotationType;"),
            ("FILE_ATTACHMENT", "Lfyi/oxide/pdf/annotation/AnnotationType;"),
            ("OTHER", "Lfyi/oxide/pdf/annotation/AnnotationType;"),
        ];
    ACTION_TYPE => "fyi/oxide/pdf/compliance/ActionType",
        methods [],
        statics [
            ("ADDED_XMP_METADATA", "Lfyi/oxide/pdf/compliance/ActionType;"),
            ("ADDED_PDFA_IDENTIFICATION", "Lfyi/oxide/pdf/compliance/ActionType;"),
            ("EMBEDDED_FONT", "Lfyi/oxide/pdf/compliance/ActionType;"),
            ("ADDED_OUTPUT_INTENT", "Lfyi/oxide/pdf/compliance/ActionType;"),
            ("REMOVED_JAVASCRIPT", "Lfyi/oxide/pdf/compliance/ActionType;"),
            ("REMOVED_ENCRYPTION", "Lfyi/oxide/pdf/compliance/ActionType;"),
            ("FLATTENED_TRANSPARENCY", "Lfyi/oxide/pdf/compliance/ActionType;"),
            ("REMOVED_EMBEDDED_FILES", "Lfyi/oxide/pdf/compliance/ActionType;"),
            ("ADDED_STRUCTURE", "Lfyi/oxide/pdf/compliance/ActionType;"),
            ("FIXED_ANNOTATION", "Lfyi/oxide/pdf/compliance/ActionType;"),
            ("ADDED_LANGUAGE", "Lfyi/oxide/pdf/compliance/ActionType;"),
            ("WROTE_EARLIER_PDF_VERSION", "Lfyi/oxide/pdf/compliance/ActionType;"),
            ("REMOVED_ALTERNATE_PRESENTATIONS", "Lfyi/oxide/pdf/compliance/ActionType;"),
        ];
    CONVERSION_ACTION => "fyi/oxide/pdf/compliance/ConversionAction",
        methods [("<init>", "(Lfyi/oxide/pdf/compliance/ActionType;Ljava/lang/String;Ljava/lang/String;)V")],
        statics [];
    CONVERSION_ERROR => "fyi/oxide/pdf/compliance/ConversionError",
        methods [("<init>", "(Ljava/lang/String;Ljava/lang/String;)V")], statics [];
    CONVERSION_RESULT => "fyi/oxide/pdf/compliance/ConversionResult",
        methods [("<init>", "(ZLfyi/oxide/pdf/compliance/PdfALevel;[BLjava/util/List;Ljava/util/List;)V")],
        statics [];
}

/// Delete every weak reference: the library is being unloaded.
pub(crate) fn clear_all(raw_env: *mut jni::sys::JNIEnv) {
    for slot in ALL {
        slot.clear(raw_env);
    }
}
