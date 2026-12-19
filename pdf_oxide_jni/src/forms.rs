//! JNI surface for `fyi.oxide.pdf.PdfDocument.formFields()` — read
//! the document's AcroForm fields as `List<FormField>`.

use crate::LOCAL_REFS_PER_ELEMENT;
use jni::errors::{Error as JniError, ThrowRuntimeExAndDefault};
use jni::objects::{JClass, JObject};
use jni::sys::jlong;
use jni::EnvUnowned;
use pdf_oxide::extractors::forms::{FieldType, FieldValue, FormExtractor};
use pdf_oxide::PdfDocument;

use crate::error::throw_pdf;

/// SAFETY: see [`crate::pdf_document::doc_ref`].
#[inline]
unsafe fn doc_ref<'h>(handle: jlong) -> Result<&'h PdfDocument, JniError> {
    // Checked in every build: a `debug_assert!` compiled out of the shipped
    // release library, which then dereferenced a zero handle.
    if handle == 0 {
        return Err(JniError::NullPtr("forms handle"));
    }
    // SAFETY: caller upholds the unsafe fn contract — handle was checked by the JNI panic-barrier and Java's checked-handle pattern guarantees non-null + valid lifetime.
    Ok(unsafe { &*(handle as *const PdfDocument) })
}

/// `Java_fyi_oxide_pdf_PdfDocument_nativeFormFields` — extract all
/// AcroForm fields. Returns `ArrayList<FormField>`. v0.3.53
/// limitation: pdf_oxide's form extractor doesn't expose per-field
/// page index, so each FormField's `pageIndex` is -1 (unknown).
#[no_mangle]
pub extern "system" fn Java_fyi_oxide_pdf_PdfDocument_nativeFormFields<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
) -> JObject<'local> {
    env.with_env(|env| -> Result<JObject<'local>, JniError> {
        // SAFETY: handle checked by JNI panic-barrier; Java's AtomicLong checkHandle guarantees non-null + valid pointer.
        let doc = unsafe { doc_ref(handle) }?;
        match FormExtractor::extract_fields(doc) {
            Ok(fields) => build_form_field_list(env, &fields),
            Err(e) => {
                throw_pdf(env, &e)?;
                Ok(JObject::null())
            },
        }
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

fn build_form_field_list<'local>(
    env: &mut jni::Env<'local>,
    fields: &[pdf_oxide::extractors::forms::FormField],
) -> Result<JObject<'local>, JniError> {
    let array_list = crate::class_cache::ARRAY_LIST.get(env)?;
    let (list_class, list_ctor, list_add) =
        (&array_list.class, array_list.methods[0], array_list.methods[1]);
    let ff_cached = crate::class_cache::FORM_FIELD.get(env)?;
    let (ff_class, ff_ctor) = (&ff_cached.class, ff_cached.methods[0]);
    let bbox_cached = crate::class_cache::BBOX.get(env)?;
    let (bbox_class, bbox_ctor) = (&bbox_cached.class, bbox_cached.methods[0]);

    let field_types = crate::class_cache::FORM_FIELD_TYPE
        .get(env)?
        .constants(env)?;
    let (ft_text, ft_checkbox, ft_choice, ft_signature) =
        (&field_types[0], &field_types[1], &field_types[2], &field_types[3]);

    let list = unsafe {
        env.new_object_unchecked(
            list_class,
            list_ctor,
            &[jni::sys::jvalue {
                i: fields.len() as i32,
            }],
        )?
    };

    for f in fields {
        // Each element in its own local frame, freed when it is built: the
        // references an element creates would otherwise live until the
        // native call returns, and a dense page overflows the JVM's table.
        env.with_local_frame(LOCAL_REFS_PER_ELEMENT, |env| -> Result<(), JniError> {
            // Map Rust FieldType → Java FormFieldType. Button → CHECKBOX
            // for v0.3.53 (richer button/checkbox/radio split needs /Ff
            // bit-2 inspection — follow-up).
            let ft_ref = match &f.field_type {
                FieldType::Button => ft_checkbox,
                FieldType::Text => ft_text,
                FieldType::Choice => ft_choice,
                FieldType::Signature => ft_signature,
                FieldType::Unknown(_) => ft_text,
            };

            // Map Rust FieldValue → Optional<String> (null on Java side).
            let val_opt: Option<String> = match &f.value {
                FieldValue::Text(s) | FieldValue::Name(s) => Some(s.clone()),
                FieldValue::Boolean(b) => Some(b.to_string()),
                FieldValue::Array(v) => Some(v.join(",")),
                FieldValue::None => None,
            };
            let val_ref: JObject = match &val_opt {
                Some(s) => crate::java_string(env, s)?.into(),
                None => JObject::null(),
            };

            let bbox_obj: JObject = match f.bounds {
                Some([x0, y0, x1, y1]) => unsafe {
                    env.new_object_unchecked(
                        bbox_class,
                        bbox_ctor,
                        &[
                            jni::sys::jvalue { d: x0 },
                            jni::sys::jvalue { d: y0 },
                            jni::sys::jvalue { d: x1 },
                            jni::sys::jvalue { d: y1 },
                        ],
                    )?
                },
                None => JObject::null(),
            };

            let name = crate::java_string(env, &f.full_name)?;
            let ff_obj = unsafe {
                env.new_object_unchecked(
                    ff_class,
                    ff_ctor,
                    &[
                        jni::sys::jvalue { l: name.as_raw() },
                        jni::sys::jvalue { l: ft_ref.as_raw() },
                        jni::sys::jvalue {
                            l: val_ref.as_raw(),
                        },
                        jni::sys::jvalue {
                            l: bbox_obj.as_raw(),
                        },
                        jni::sys::jvalue { i: -1 }, // page index unknown
                    ],
                )?
            };
            unsafe {
                env.call_method_unchecked(
                    &list,
                    list_add,
                    jni::signature::ReturnType::Primitive(jni::signature::Primitive::Boolean),
                    &[jni::sys::jvalue { l: ff_obj.as_raw() }],
                )?;
            }
            Ok(())
        })?;
    }
    Ok(list)
}
