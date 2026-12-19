//! JNI surface for `fyi.oxide.pdf.PdfPage.annotations()` — read
//! annotations for a page as `List<Annotation>`.

use crate::LOCAL_REFS_PER_ELEMENT;
use jni::errors::{Error as JniError, ThrowRuntimeExAndDefault};
use jni::objects::{JClass, JObject};
use jni::sys::{jint, jlong};
use jni::EnvUnowned;
use pdf_oxide::annotation_types::AnnotationSubtype;
use pdf_oxide::annotations::LinkAction;
use pdf_oxide::PdfDocument;

use crate::error::throw_pdf;

/// SAFETY: see [`crate::pdf_document::doc_ref`].
#[inline]
unsafe fn doc_ref<'h>(handle: jlong) -> Result<&'h PdfDocument, JniError> {
    // Checked in every build: a `debug_assert!` compiled out of the shipped
    // release library, which then dereferenced a zero handle.
    if handle == 0 {
        return Err(JniError::NullPtr("annotations handle"));
    }
    // SAFETY: caller upholds the unsafe fn contract — handle was checked by the JNI panic-barrier and Java's checked-handle pattern guarantees non-null + valid lifetime.
    Ok(unsafe { &*(handle as *const PdfDocument) })
}

/// `Java_fyi_oxide_pdf_PdfPage_nativeAnnotations` — extract page
/// annotations as `ArrayList<Annotation>`.
#[no_mangle]
pub extern "system" fn Java_fyi_oxide_pdf_PdfPage_nativeAnnotations<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    page_index: jint,
) -> JObject<'local> {
    env.with_env(|env| -> Result<JObject<'local>, JniError> {
        // SAFETY: handle checked by JNI panic-barrier; Java's AtomicLong checkHandle guarantees non-null + valid pointer.
        let doc = unsafe { doc_ref(handle) }?;
        match doc.get_annotations(page_index as usize) {
            Ok(annots) => build_annotation_list(env, &annots, page_index),
            Err(e) => {
                throw_pdf(env, &e)?;
                Ok(JObject::null())
            },
        }
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// The position of `subtype`'s `AnnotationType` constant in
/// [`crate::class_cache::ANNOTATION_TYPE`]'s list.
fn type_index(subtype: AnnotationSubtype) -> usize {
    match subtype {
        AnnotationSubtype::Text => 0,
        AnnotationSubtype::Link => 1,
        AnnotationSubtype::FreeText => 2,
        AnnotationSubtype::Line => 3,
        AnnotationSubtype::Square => 4,
        AnnotationSubtype::Circle => 5,
        AnnotationSubtype::Highlight => 6,
        AnnotationSubtype::Underline => 7,
        AnnotationSubtype::Squiggly => 8,
        AnnotationSubtype::StrikeOut => 9,
        AnnotationSubtype::Stamp => 10,
        AnnotationSubtype::FileAttachment => 11,
        _ => 12,
    }
}

fn build_annotation_list<'local>(
    env: &mut jni::Env<'local>,
    annots: &[pdf_oxide::annotations::Annotation],
    page_index: jint,
) -> Result<JObject<'local>, JniError> {
    let array_list = crate::class_cache::ARRAY_LIST.get(env)?;
    let (list_class, list_ctor, list_add) =
        (&array_list.class, array_list.methods[0], array_list.methods[1]);
    let an_cached = crate::class_cache::ANNOTATION.get(env)?;
    let (an_class, an_ctor) = (&an_cached.class, an_cached.methods[0]);
    // Every AnnotationType constant once, in the order `type_index` counts.
    let types = crate::class_cache::ANNOTATION_TYPE
        .get(env)?
        .constants(env)?;
    let bbox_cached = crate::class_cache::BBOX.get(env)?;
    let (bbox_class, bbox_ctor) = (&bbox_cached.class, bbox_cached.methods[0]);

    let list = unsafe {
        env.new_object_unchecked(
            list_class,
            list_ctor,
            &[jni::sys::jvalue {
                i: annots.len() as i32,
            }],
        )?
    };

    for a in annots {
        // Each element in its own local frame, freed when it is built: the
        // references an element creates would otherwise live until the
        // native call returns, and a dense page overflows the JVM's table.
        env.with_local_frame(LOCAL_REFS_PER_ELEMENT, |env| -> Result<(), JniError> {
            let type_obj = &types[type_index(a.subtype_enum)];

            // BBox (zero-rect when /Rect is missing).
            let r = a.rect.unwrap_or([0.0, 0.0, 0.0, 0.0]);
            let bbox = unsafe {
                env.new_object_unchecked(
                    bbox_class,
                    bbox_ctor,
                    &[
                        jni::sys::jvalue { d: r[0] },
                        jni::sys::jvalue { d: r[1] },
                        jni::sys::jvalue { d: r[2] },
                        jni::sys::jvalue { d: r[3] },
                    ],
                )?
            };

            let contents_obj: JObject = match &a.contents {
                Some(s) => crate::java_string(env, s)?.into(),
                None => JObject::null(),
            };

            // URI from LinkAction::Uri if present.
            let uri_str: Option<String> = match &a.action {
                Some(LinkAction::Uri(u)) => Some(u.clone()),
                _ => None,
            };
            let uri_obj: JObject = match &uri_str {
                Some(s) => crate::java_string(env, s)?.into(),
                None => JObject::null(),
            };

            let an_obj = unsafe {
                env.new_object_unchecked(
                    an_class,
                    an_ctor,
                    &[
                        jni::sys::jvalue {
                            l: type_obj.as_raw(),
                        },
                        jni::sys::jvalue { i: page_index },
                        jni::sys::jvalue { l: bbox.as_raw() },
                        jni::sys::jvalue {
                            l: contents_obj.as_raw(),
                        },
                        jni::sys::jvalue {
                            l: uri_obj.as_raw(),
                        },
                    ],
                )?
            };
            unsafe {
                env.call_method_unchecked(
                    &list,
                    list_add,
                    jni::signature::ReturnType::Primitive(jni::signature::Primitive::Boolean),
                    &[jni::sys::jvalue { l: an_obj.as_raw() }],
                )?;
            }
            Ok(())
        })?;
    }
    Ok(list)
}
