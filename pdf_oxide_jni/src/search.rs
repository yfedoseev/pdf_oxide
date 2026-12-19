//! JNI surface for `fyi.oxide.pdf.PdfDocument.search` — text search
//! across the document. Returns `List<SearchMatch>` with the page
//! index, bbox, and matched text for each hit.

use crate::LOCAL_REFS_PER_ELEMENT;
use jni::errors::{Error as JniError, ThrowRuntimeExAndDefault};
use jni::objects::{JClass, JObject, JString};
use jni::sys::{jboolean, jint, jlong, JNI_TRUE};
use jni::EnvUnowned;
use pdf_oxide::search::{SearchOptions, TextSearcher};
use pdf_oxide::PdfDocument;

use crate::error::throw_pdf;

/// SAFETY: see [`crate::pdf_document::doc_ref`].
#[inline]
unsafe fn doc_ref<'h>(handle: jlong) -> Result<&'h PdfDocument, JniError> {
    // Checked in every build: a `debug_assert!` compiled out of the shipped
    // release library, which then dereferenced a zero handle.
    if handle == 0 {
        return Err(JniError::NullPtr("search handle"));
    }
    // SAFETY: caller upholds the unsafe fn contract — handle was checked by the JNI panic-barrier and Java's checked-handle pattern guarantees non-null + valid lifetime.
    Ok(unsafe { &*(handle as *const PdfDocument) })
}

/// `nativeSearch` — search for a pattern across the document; returns
/// `ArrayList<SearchMatch>`. Each match is (pageIndex, bbox, text).
///
/// `literal=true` treats the pattern as literal text (escapes regex
/// metacharacters); `literal=false` uses the pattern as a regex.
#[no_mangle]
pub extern "system" fn Java_fyi_oxide_pdf_PdfDocument_nativeSearch<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    pattern: JString<'local>,
    case_insensitive: jboolean,
    literal: jboolean,
    whole_word: jboolean,
    max_results: jint,
) -> JObject<'local> {
    env.with_env(|env| -> Result<JObject<'local>, JniError> {
        // SAFETY: handle checked by JNI panic-barrier; Java's AtomicLong checkHandle guarantees non-null + valid pointer.
        let doc = unsafe { doc_ref(handle) }?;
        let pat: String = pattern.try_to_string(env)?;
        let opts = SearchOptions {
            case_insensitive: case_insensitive == JNI_TRUE,
            literal: literal == JNI_TRUE,
            whole_word: whole_word == JNI_TRUE,
            max_results: if max_results <= 0 {
                0
            } else {
                max_results as usize
            },
            page_range: None,
        };
        match TextSearcher::search(doc, &pat, &opts) {
            Ok(results) => build_search_match_list(env, &results),
            Err(e) => {
                throw_pdf(env, &e)?;
                Ok(JObject::null())
            },
        }
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// `nativePrepareSearch` — build the search index for every page up
/// front, instead of the lazy per-page build `nativeSearch` otherwise
/// does on first use.
///
/// # Safety
///
/// JVM-invoked. `handle` must be a valid `PdfDocument` pointer.
#[no_mangle]
pub extern "system" fn Java_fyi_oxide_pdf_PdfDocument_nativePrepareSearch<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
) {
    let _ = env
        .with_env(|env| -> Result<(), JniError> {
            // SAFETY: handle checked by JNI panic-barrier; Java's AtomicLong checkHandle guarantees non-null + valid pointer.
            let doc = unsafe { doc_ref(handle) }?;
            if let Err(e) = doc.prepare_search() {
                throw_pdf(env, &e)?;
            }
            Ok(())
        })
        .resolve::<ThrowRuntimeExAndDefault>();
}

/// `nativeClearSearchIndex` — drop the cached search index, if any,
/// freeing its memory. `nativeSearch` rebuilds it lazily on next use.
///
/// # Safety
///
/// JVM-invoked. `handle` must be a valid `PdfDocument` pointer.
#[no_mangle]
pub extern "system" fn Java_fyi_oxide_pdf_PdfDocument_nativeClearSearchIndex<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
) {
    let _ = env
        .with_env(|_env| -> Result<(), JniError> {
            // SAFETY: handle checked by JNI panic-barrier; Java's AtomicLong checkHandle guarantees non-null + valid pointer.
            let doc = unsafe { doc_ref(handle) }?;
            doc.clear_search_index();
            Ok(())
        })
        .resolve::<ThrowRuntimeExAndDefault>();
}

fn build_search_match_list<'local>(
    env: &mut jni::Env<'local>,
    results: &[pdf_oxide::search::SearchResult],
) -> Result<JObject<'local>, JniError> {
    let array_list = crate::class_cache::ARRAY_LIST.get(env)?;
    let (list_class, list_ctor, list_add) =
        (&array_list.class, array_list.methods[0], array_list.methods[1]);
    let sm_cached = crate::class_cache::SEARCH_MATCH.get(env)?;
    let (sm_class, sm_ctor) = (&sm_cached.class, sm_cached.methods[0]);
    let bbox_cached = crate::class_cache::BBOX.get(env)?;
    let (bbox_class, bbox_ctor) = (&bbox_cached.class, bbox_cached.methods[0]);

    let list = unsafe {
        env.new_object_unchecked(
            list_class,
            list_ctor,
            &[jni::sys::jvalue {
                i: results.len() as i32,
            }],
        )?
    };

    for r in results {
        // Each element in its own local frame, freed when it is built: the
        // references an element creates would otherwise live until the
        // native call returns, and a dense page overflows the JVM's table.
        env.with_local_frame(LOCAL_REFS_PER_ELEMENT, |env| -> Result<(), JniError> {
            let bbox = unsafe {
                env.new_object_unchecked(
                    bbox_class,
                    bbox_ctor,
                    &[
                        jni::sys::jvalue { d: r.bbox.x as f64 },
                        jni::sys::jvalue { d: r.bbox.y as f64 },
                        jni::sys::jvalue {
                            d: (r.bbox.x + r.bbox.width) as f64,
                        },
                        jni::sys::jvalue {
                            d: (r.bbox.y + r.bbox.height) as f64,
                        },
                    ],
                )?
            };
            let text = crate::java_string(env, &r.text)?;
            // One box per text run the match touches (one per line).
            let boxes = unsafe {
                env.new_object_unchecked(
                    list_class,
                    list_ctor,
                    &[jni::sys::jvalue {
                        i: r.span_boxes.len() as i32,
                    }],
                )?
            };
            for b in &r.span_boxes {
                let jb = unsafe {
                    env.new_object_unchecked(
                        bbox_class,
                        bbox_ctor,
                        &[
                            jni::sys::jvalue { d: b.x as f64 },
                            jni::sys::jvalue { d: b.y as f64 },
                            jni::sys::jvalue {
                                d: (b.x + b.width) as f64,
                            },
                            jni::sys::jvalue {
                                d: (b.y + b.height) as f64,
                            },
                        ],
                    )?
                };
                unsafe {
                    env.call_method_unchecked(
                        &boxes,
                        list_add,
                        jni::signature::ReturnType::Primitive(jni::signature::Primitive::Boolean),
                        &[jni::sys::jvalue { l: jb.as_raw() }],
                    )?;
                }
                // The list holds the box; its local reference is not needed.
                env.delete_local_ref(jb);
            }
            let sm = unsafe {
                env.new_object_unchecked(
                    sm_class,
                    sm_ctor,
                    &[
                        jni::sys::jvalue { i: r.page as i32 },
                        jni::sys::jvalue { l: bbox.as_raw() },
                        jni::sys::jvalue { l: text.as_raw() },
                        jni::sys::jvalue { l: boxes.as_raw() },
                        jni::sys::jvalue {
                            z: r.bbox_from_glyphs as jni::sys::jboolean,
                        },
                    ],
                )?
            };
            unsafe {
                env.call_method_unchecked(
                    &list,
                    list_add,
                    jni::signature::ReturnType::Primitive(jni::signature::Primitive::Boolean),
                    &[jni::sys::jvalue { l: sm.as_raw() }],
                )?;
            }
            Ok(())
        })?;
    }
    Ok(list)
}
