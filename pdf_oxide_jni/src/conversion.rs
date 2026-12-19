//! JNI surface for `fyi.oxide.pdf.PdfAConverter` — static bytes-in/
//! bytes-out PDF/A conversion, wrapping
//! `pdf_oxide::compliance::convert_to_pdf_a`.

use crate::LOCAL_REFS_PER_ELEMENT;
use jni::errors::{Error as JniError, ThrowRuntimeExAndDefault};
use jni::objects::{JByteArray, JClass, JObject};
use jni::strings::JNIString;
use jni::sys::jint;
use jni::EnvUnowned;
use pdf_oxide::compliance::{convert_to_pdf_a, ActionType, ConversionResult, PdfALevel};
use pdf_oxide::PdfDocument;

use crate::error::throw_pdf;

fn level_from_ordinal(ordinal: jint) -> Option<PdfALevel> {
    match ordinal {
        0 => Some(PdfALevel::A1b),
        1 => Some(PdfALevel::A1a),
        2 => Some(PdfALevel::A2b),
        3 => Some(PdfALevel::A2a),
        4 => Some(PdfALevel::A2u),
        5 => Some(PdfALevel::A3b),
        6 => Some(PdfALevel::A3a),
        7 => Some(PdfALevel::A3u),
        _ => None,
    }
}

/// `Java_fyi_oxide_pdf_PdfAConverter_nativeConvert` — convert `pdf` to
/// the PDF/A level identified by `level_ordinal`, returning a fully
/// populated `fyi.oxide.pdf.compliance.ConversionResult`. `level` is
/// the Java-side `PdfALevel` enum constant the caller already holds
/// (the Java caller filters out PDF/A-4 before reaching here); it is
/// embedded into the result unchanged rather than reconstructed from
/// the ordinal.
#[no_mangle]
pub extern "system" fn Java_fyi_oxide_pdf_PdfAConverter_nativeConvert<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    pdf_bytes: JByteArray<'local>,
    level_ordinal: jint,
    level: JObject<'local>,
) -> JObject<'local> {
    env.with_env(|env| -> Result<JObject<'local>, JniError> {
        let Some(pdf_level) = level_from_ordinal(level_ordinal) else {
            let cls = JNIString::from("java/lang/IllegalArgumentException");
            let msg = JNIString::from(format!("unknown PdfALevel ordinal {}", level_ordinal));
            env.throw_new(&cls, &msg)?;
            return Ok(JObject::null());
        };

        let pdf: Vec<u8> = env.convert_byte_array(&pdf_bytes)?;
        let mut doc = match PdfDocument::from_bytes(pdf) {
            Ok(d) => d,
            Err(e) => {
                throw_pdf(env, &e)?;
                return Ok(JObject::null());
            },
        };

        match convert_to_pdf_a(&mut doc, pdf_level)
            .and_then(|result| Ok((doc.source_bytes()?, result)))
        {
            Ok((bytes, result)) => build_conversion_result(env, &bytes, &result, &level),
            Err(e) => {
                throw_pdf(env, &e)?;
                Ok(JObject::null())
            },
        }
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

fn build_conversion_result<'local>(
    env: &mut jni::Env<'local>,
    converted_pdf: &[u8],
    result: &ConversionResult,
    level: &JObject<'local>,
) -> Result<JObject<'local>, JniError> {
    let array_list = crate::class_cache::ARRAY_LIST.get(env)?;
    let (list_class, list_ctor, list_add) =
        (&array_list.class, array_list.methods[0], array_list.methods[1]);
    // Every ActionType constant once, in the order the match below reads.
    let action_types = crate::class_cache::ACTION_TYPE.get(env)?.constants(env)?;
    let action_cached = crate::class_cache::CONVERSION_ACTION.get(env)?;
    let (action_class, action_ctor) = (&action_cached.class, action_cached.methods[0]);
    let error_cached = crate::class_cache::CONVERSION_ERROR.get(env)?;
    let (error_class, error_ctor) = (&error_cached.class, error_cached.methods[0]);

    let actions_list = unsafe {
        env.new_object_unchecked(
            list_class,
            list_ctor,
            &[jni::sys::jvalue {
                i: result.actions.len() as i32,
            }],
        )?
    };
    for action in &result.actions {
        // Each element in its own local frame, freed when it is built: the
        // references an element creates would otherwise live until the
        // native call returns, and a dense page overflows the JVM's table.
        env.with_local_frame(LOCAL_REFS_PER_ELEMENT, |env| -> Result<(), JniError> {
            let action_type_obj = &action_types[match action.action_type {
                ActionType::AddedXmpMetadata => 0,
                ActionType::AddedPdfaIdentification => 1,
                ActionType::EmbeddedFont => 2,
                ActionType::AddedOutputIntent => 3,
                ActionType::RemovedJavaScript => 4,
                ActionType::RemovedEncryption => 5,
                ActionType::FlattenedTransparency => 6,
                ActionType::RemovedEmbeddedFiles => 7,
                ActionType::AddedStructure => 8,
                ActionType::FixedAnnotation => 9,
                ActionType::AddedLanguage => 10,
                ActionType::WroteEarlierPdfVersion => 11,
                ActionType::RemovedAlternatePresentations => 12,
            }];
            let description = crate::java_string(env, &action.description)?;
            let fixed_error_code: JObject = match action.fixed_error {
                Some(code) => crate::java_string(env, code.to_string())?.into(),
                None => JObject::null(),
            };
            let action_obj = unsafe {
                env.new_object_unchecked(
                    action_class,
                    action_ctor,
                    &[
                        jni::sys::jvalue {
                            l: action_type_obj.as_raw(),
                        },
                        jni::sys::jvalue {
                            l: description.as_raw(),
                        },
                        jni::sys::jvalue {
                            l: fixed_error_code.as_raw(),
                        },
                    ],
                )?
            };
            unsafe {
                env.call_method_unchecked(
                    &actions_list,
                    list_add,
                    jni::signature::ReturnType::Primitive(jni::signature::Primitive::Boolean),
                    &[jni::sys::jvalue {
                        l: action_obj.as_raw(),
                    }],
                )?;
            }
            Ok(())
        })?;
    }

    let errors_list = unsafe {
        env.new_object_unchecked(
            list_class,
            list_ctor,
            &[jni::sys::jvalue {
                i: result.errors.len() as i32,
            }],
        )?
    };
    for error in &result.errors {
        // Each element in its own local frame, freed when it is built: the
        // references an element creates would otherwise live until the
        // native call returns, and a dense page overflows the JVM's table.
        env.with_local_frame(LOCAL_REFS_PER_ELEMENT, |env| -> Result<(), JniError> {
            let error_code = crate::java_string(env, error.error_code.to_string())?;
            let reason = crate::java_string(env, &error.reason)?;
            let error_obj = unsafe {
                env.new_object_unchecked(
                    error_class,
                    error_ctor,
                    &[
                        jni::sys::jvalue {
                            l: error_code.as_raw(),
                        },
                        jni::sys::jvalue { l: reason.as_raw() },
                    ],
                )?
            };
            unsafe {
                env.call_method_unchecked(
                    &errors_list,
                    list_add,
                    jni::signature::ReturnType::Primitive(jni::signature::Primitive::Boolean),
                    &[jni::sys::jvalue {
                        l: error_obj.as_raw(),
                    }],
                )?;
            }
            Ok(())
        })?;
    }

    let converted_bytes = env.byte_array_from_slice(converted_pdf)?;

    let result_cached = crate::class_cache::CONVERSION_RESULT.get(env)?;
    let (result_class, result_ctor) = (&result_cached.class, result_cached.methods[0]);
    let result_obj = unsafe {
        env.new_object_unchecked(
            result_class,
            result_ctor,
            &[
                jni::sys::jvalue {
                    z: result.success as jni::sys::jboolean,
                },
                jni::sys::jvalue { l: level.as_raw() },
                jni::sys::jvalue {
                    l: converted_bytes.as_raw(),
                },
                jni::sys::jvalue {
                    l: actions_list.as_raw(),
                },
                jni::sys::jvalue {
                    l: errors_list.as_raw(),
                },
            ],
        )?
    };
    Ok(result_obj)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinal_maps_only_pdf_a_1_2_3_levels() {
        assert_eq!(level_from_ordinal(0), Some(PdfALevel::A1b));
        assert_eq!(level_from_ordinal(7), Some(PdfALevel::A3u));
        assert_eq!(level_from_ordinal(8), None);
        assert_eq!(level_from_ordinal(-1), None);
    }
}
