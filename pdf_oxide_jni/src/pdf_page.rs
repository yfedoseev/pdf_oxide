//! JNI surface for `fyi.oxide.pdf.PdfPage`.
//!
//! Lightweight per-page accessors that delegate into the parent
//! [`pdf_oxide::PdfDocument`]. The Java side keeps no native handle
//! of its own — it borrows the parent's, so closing the parent
//! invalidates all pages (the per-call `requireHandleForCallers()`
//! check on the Java side handles that).

use crate::LOCAL_REFS_PER_ELEMENT;
use jni::errors::{Error as JniError, ThrowRuntimeExAndDefault};
use jni::objects::{JClass, JObject};
use jni::sys::{jboolean, jdoubleArray, jint, jlong, JNI_TRUE};
use jni::EnvUnowned;
use pdf_oxide::page_read_options::CharReadOptions;
use pdf_oxide::PdfDocument;

use crate::error::throw_pdf;

/// SAFETY: see [`crate::pdf_document::doc_ref`].
#[inline]
unsafe fn doc_ref<'h>(handle: jlong) -> Result<&'h PdfDocument, JniError> {
    // Checked in every build: a `debug_assert!` compiled out of the shipped
    // release library, which then dereferenced a zero handle.
    if handle == 0 {
        return Err(JniError::NullPtr("PdfPage handle"));
    }
    // SAFETY: caller upholds the unsafe fn contract — handle was checked by the JNI panic-barrier and Java's checked-handle pattern guarantees non-null + valid lifetime.
    Ok(unsafe { &*(handle as *const PdfDocument) })
}

/// `Java_fyi_oxide_pdf_PdfPage_nativeReadBBox` — read media-box or
/// crop-box as a fresh `double[4]` of `(x0, y0, x1, y1)`.
///
/// `is_media` selects the media box; otherwise the crop box, which the core
/// defaults to the media box when the page has none.
#[no_mangle]
pub extern "system" fn Java_fyi_oxide_pdf_PdfPage_nativeReadBBox<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    page_index: jint,
    is_media: jboolean,
) -> jdoubleArray {
    env.with_env(|env| -> Result<jdoubleArray, JniError> {
        // SAFETY: handle checked by JNI panic-barrier; Java's AtomicLong checkHandle guarantees non-null + valid pointer.
        let doc = unsafe { doc_ref(handle) }?;
        let name = if is_media { "MediaBox" } else { "CropBox" };
        match doc.get_page_boundary_box(page_index as usize, name) {
            Ok((x0, y0, x1, y1)) => {
                let arr = env.new_double_array(4)?;
                let buf: [f64; 4] = [x0 as f64, y0 as f64, x1 as f64, y1 as f64];
                // jni 0.22: set_double_array_region is deprecated in favour of
                // the JDoubleArray-method form.
                arr.set_region(env, 0, &buf)?;
                Ok(arr.into_raw())
            },
            Err(e) => {
                throw_pdf(env, &e)?;
                Ok(std::ptr::null_mut())
            },
        }
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// `Java_fyi_oxide_pdf_PdfPage_nativeTextInRect` — extract text
/// within a rectangle of the page (PDF user-space coordinates).
#[no_mangle]
pub extern "system" fn Java_fyi_oxide_pdf_PdfPage_nativeTextInRect<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    page_index: jint,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
) -> jni::objects::JString<'local> {
    env.with_env(|env| -> Result<jni::objects::JString<'local>, JniError> {
        // SAFETY: handle checked by JNI panic-barrier; Java's AtomicLong checkHandle guarantees non-null + valid pointer.
        let doc = unsafe { doc_ref(handle) }?;
        // Java BBox is (x0,y0,x1,y1); Rust Rect is (x, y, w, h).
        let rect = pdf_oxide::geometry::Rect {
            x: x0 as f32,
            y: y0 as f32,
            width: (x1 - x0) as f32,
            height: (y1 - y0) as f32,
        };
        match doc.extract_text_in_rect(
            page_index as usize,
            rect,
            pdf_oxide::layout::RectFilterMode::Intersects,
        ) {
            Ok(s) => Ok(crate::java_string(env, s)?),
            Err(e) => {
                throw_pdf(env, &e)?;
                Ok(jni::objects::JString::default())
            },
        }
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// `Java_fyi_oxide_pdf_PdfPage_nativeRotation` — page rotation in
/// degrees (0, 90, 180, 270).
#[no_mangle]
pub extern "system" fn Java_fyi_oxide_pdf_PdfPage_nativeRotation<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    page_index: jint,
) -> jint {
    env.with_env(|env| -> Result<jint, JniError> {
        // SAFETY: handle checked by JNI panic-barrier; Java's AtomicLong checkHandle guarantees non-null + valid pointer.
        let doc = unsafe { doc_ref(handle) }?;
        match doc.get_page_rotation(page_index as usize) {
            Ok(r) => Ok(r as jint),
            Err(e) => {
                throw_pdf(env, &e)?;
                Ok(0)
            },
        }
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// `nativeWords` — extract words for a page as a Java
/// `ArrayList<TextWord>`. Each word is constructed via the Java
/// `TextWord(String, BBox, float, long, float)` constructor + `BBox(double,
/// double, double, double)` constructor.
#[no_mangle]
pub extern "system" fn Java_fyi_oxide_pdf_PdfPage_nativeWords<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    page_index: jint,
) -> JObject<'local> {
    env.with_env(|env| -> Result<JObject<'local>, JniError> {
        // SAFETY: handle checked by JNI panic-barrier; Java's AtomicLong checkHandle guarantees non-null + valid pointer.
        let doc = unsafe { doc_ref(handle) }?;
        match doc.extract_words(page_index as usize) {
            Ok(words) => build_text_word_list(env, &words),
            Err(e) => {
                throw_pdf(env, &e)?;
                Ok(JObject::null())
            },
        }
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// Construct an `ArrayList<TextWord>` from a slice of pdf_oxide Words.
fn build_text_word_list<'local>(
    env: &mut jni::Env<'local>,
    words: &[pdf_oxide::layout::Word],
) -> Result<JObject<'local>, JniError> {
    let array_list = crate::class_cache::ARRAY_LIST.get(env)?;
    let (list_class, list_ctor, list_add) =
        (&array_list.class, array_list.methods[0], array_list.methods[1]);
    let textword_cached = crate::class_cache::TEXT_WORD.get(env)?;
    let (textword_class, textword_ctor) = (&textword_cached.class, textword_cached.methods[0]);
    let bbox_cached = crate::class_cache::BBOX.get(env)?;
    let (bbox_class, bbox_ctor) = (&bbox_cached.class, bbox_cached.methods[0]);

    let list = unsafe {
        env.new_object_unchecked(
            list_class,
            list_ctor,
            &[jni::sys::jvalue {
                i: words.len() as i32,
            }],
        )?
    };

    for w in words {
        // Each element in its own local frame, freed when it is built: the
        // references an element creates would otherwise live until the
        // native call returns, and a dense page overflows the JVM's table.
        env.with_local_frame(LOCAL_REFS_PER_ELEMENT, |env| -> Result<(), JniError> {
            // Rust Rect is (x, y, width, height); convert to BBox (x0, y0, x1, y1).
            let bbox = unsafe {
                env.new_object_unchecked(
                    bbox_class,
                    bbox_ctor,
                    &[
                        jni::sys::jvalue { d: w.bbox.x as f64 },
                        jni::sys::jvalue { d: w.bbox.y as f64 },
                        jni::sys::jvalue {
                            d: (w.bbox.x + w.bbox.width) as f64,
                        },
                        jni::sys::jvalue {
                            d: (w.bbox.y + w.bbox.height) as f64,
                        },
                    ],
                )?
            };
            let text = crate::java_string(env, &w.text)?;
            let tw = unsafe {
                env.new_object_unchecked(
                    textword_class,
                    textword_ctor,
                    &[
                        jni::sys::jvalue { l: text.as_raw() },
                        jni::sys::jvalue { l: bbox.as_raw() },
                        jni::sys::jvalue { f: 1.0_f32 },
                        jni::sys::jvalue {
                            j: w.sequence as i64,
                        },
                        jni::sys::jvalue {
                            f: w.rotation_degrees,
                        },
                    ],
                )?
            };
            unsafe {
                env.call_method_unchecked(
                    &list,
                    list_add,
                    jni::signature::ReturnType::Primitive(jni::signature::Primitive::Boolean),
                    &[jni::sys::jvalue { l: tw.as_raw() }],
                )?;
            }
            Ok(())
        })?;
    }
    Ok(list)
}

/// `nativeLines` — extract text lines as `ArrayList<TextLine>`.
/// Each line carries a nested `List<TextWord>` of its constituent
/// words.
#[no_mangle]
pub extern "system" fn Java_fyi_oxide_pdf_PdfPage_nativeLines<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    page_index: jint,
) -> JObject<'local> {
    env.with_env(|env| -> Result<JObject<'local>, JniError> {
        // SAFETY: handle checked by JNI panic-barrier; Java's AtomicLong checkHandle guarantees non-null + valid pointer.
        let doc = unsafe { doc_ref(handle) }?;
        match doc.extract_text_lines(page_index as usize) {
            Ok(lines) => build_text_line_list(env, &lines),
            Err(e) => {
                throw_pdf(env, &e)?;
                Ok(JObject::null())
            },
        }
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// Construct `ArrayList<TextLine>` with nested `List<TextWord>` per line.
fn build_text_line_list<'local>(
    env: &mut jni::Env<'local>,
    lines: &[pdf_oxide::layout::TextLine],
) -> Result<JObject<'local>, JniError> {
    let array_list = crate::class_cache::ARRAY_LIST.get(env)?;
    let (list_class, list_ctor, list_add) =
        (&array_list.class, array_list.methods[0], array_list.methods[1]);
    let tl_cached = crate::class_cache::TEXT_LINE.get(env)?;
    let (tl_class, tl_ctor) = (&tl_cached.class, tl_cached.methods[0]);
    let bbox_cached = crate::class_cache::BBOX.get(env)?;
    let (bbox_class, bbox_ctor) = (&bbox_cached.class, bbox_cached.methods[0]);

    let list = unsafe {
        env.new_object_unchecked(
            list_class,
            list_ctor,
            &[jni::sys::jvalue {
                i: lines.len() as i32,
            }],
        )?
    };
    for line in lines {
        // Each element in its own local frame, freed when it is built: the
        // references an element creates would otherwise live until the
        // native call returns, and a dense page overflows the JVM's table.
        env.with_local_frame(LOCAL_REFS_PER_ELEMENT, |env| -> Result<(), JniError> {
            let words_list = build_text_word_list(env, &line.words)?;
            let bbox = unsafe {
                env.new_object_unchecked(
                    bbox_class,
                    bbox_ctor,
                    &[
                        jni::sys::jvalue {
                            d: line.bbox.x as f64,
                        },
                        jni::sys::jvalue {
                            d: line.bbox.y as f64,
                        },
                        jni::sys::jvalue {
                            d: (line.bbox.x + line.bbox.width) as f64,
                        },
                        jni::sys::jvalue {
                            d: (line.bbox.y + line.bbox.height) as f64,
                        },
                    ],
                )?
            };
            let text = crate::java_string(env, &line.text)?;
            let tl = unsafe {
                env.new_object_unchecked(
                    tl_class,
                    tl_ctor,
                    &[
                        jni::sys::jvalue { l: text.as_raw() },
                        jni::sys::jvalue { l: bbox.as_raw() },
                        jni::sys::jvalue {
                            l: words_list.as_raw(),
                        },
                    ],
                )?
            };
            unsafe {
                env.call_method_unchecked(
                    &list,
                    list_add,
                    jni::signature::ReturnType::Primitive(jni::signature::Primitive::Boolean),
                    &[jni::sys::jvalue { l: tl.as_raw() }],
                )?;
            }
            Ok(())
        })?;
    }
    Ok(list)
}

/// How the characters are read: with `use_to_unicode` false, without the
/// fonts' `/ToUnicode`.
fn char_options(use_to_unicode: jboolean) -> CharReadOptions {
    CharReadOptions::default().with_use_to_unicode(use_to_unicode == JNI_TRUE)
}

/// `nativeCharsWithOptions` — extract characters for a page as a Java
/// `ArrayList<TextChar>`. Each char is (codepoint, BBox, confidence, synthetic).
#[no_mangle]
pub extern "system" fn Java_fyi_oxide_pdf_PdfPage_nativeCharsWithOptions<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    page_index: jint,
    use_to_unicode: jboolean,
) -> JObject<'local> {
    env.with_env(|env| -> Result<JObject<'local>, JniError> {
        // SAFETY: handle checked by JNI panic-barrier; Java's AtomicLong checkHandle guarantees non-null + valid pointer.
        let doc = unsafe { doc_ref(handle) }?;
        match doc.extract_chars_with_options(page_index as usize, char_options(use_to_unicode)) {
            Ok(chars) => build_text_char_list(env, &chars),
            Err(e) => {
                throw_pdf(env, &e)?;
                Ok(JObject::null())
            },
        }
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// The reading order `order` names (`fyi.oxide.pdf.text.ReadingOrder`'s
/// ordinal): 0 top to bottom, 1 column aware, 2 structure, 3 content stream.
fn reading_order(order: jint) -> Result<pdf_oxide::document::ReadingOrder, pdf_oxide::Error> {
    use pdf_oxide::document::ReadingOrder;
    match order {
        0 => Ok(ReadingOrder::TopToBottom),
        1 => Ok(ReadingOrder::ColumnAware),
        2 => Ok(ReadingOrder::Structure),
        3 => Ok(ReadingOrder::ContentStream),
        other => Err(pdf_oxide::Error::InvalidOperation(format!("unknown reading order {other}"))),
    }
}

fn page_of(page_index: jint) -> Result<usize, pdf_oxide::Error> {
    usize::try_from(page_index).map_err(|_| {
        pdf_oxide::Error::InvalidOperation(format!("page index {page_index} is negative"))
    })
}

fn json_string<'local>(
    env: &mut jni::Env<'local>,
    json: Result<String, pdf_oxide::Error>,
) -> Result<jni::objects::JString<'local>, JniError> {
    match json {
        Ok(json) => Ok(crate::java_string(env, json)?),
        Err(e) => {
            throw_pdf(env, &e)?;
            Ok(jni::objects::JString::default())
        },
    }
}

fn encoding_error(e: serde_json::Error) -> pdf_oxide::Error {
    pdf_oxide::Error::InvalidOperation(format!("JSON encoding failed: {e}"))
}

/// `nativeCharsJsonWithOptions` — the page's characters as the JSON of `TextChar`
/// (box, font, metrics, `sequence`, `font_ascent`, `font_descent`, ...), in
/// `order`: top to bottom (0) or content stream (3, sorted by `sequence`);
/// another order is an error.
#[no_mangle]
pub extern "system" fn Java_fyi_oxide_pdf_PdfPage_nativeCharsJsonWithOptions<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    page_index: jint,
    order: jint,
    use_to_unicode: jboolean,
) -> jni::objects::JString<'local> {
    env.with_env(|env| -> Result<jni::objects::JString<'local>, JniError> {
        // SAFETY: handle checked by JNI panic-barrier; Java's AtomicLong checkHandle guarantees non-null + valid pointer.
        let doc = unsafe { doc_ref(handle) }?;
        let json = page_of(page_index).and_then(|page| {
            let in_stream_order = match order {
                0 => false,
                3 => true,
                other => {
                    return Err(pdf_oxide::Error::InvalidOperation(format!(
                        "characters have no reading order {other}"
                    )))
                },
            };
            let mut chars = doc.extract_chars_with_options(page, char_options(use_to_unicode))?;
            if in_stream_order {
                chars.sort_by_key(|c| c.sequence);
            }
            serde_json::to_string(&chars).map_err(encoding_error)
        });
        json_string(env, json)
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// `nativeSpansJson` — the page's text spans as the JSON of `TextSpan`
/// (text, box, font, `sequence`, ...) in `order`; content stream (3) gives
/// one span per text run, unmerged, in drawing order.
#[no_mangle]
pub extern "system" fn Java_fyi_oxide_pdf_PdfPage_nativeSpansJson<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    page_index: jint,
    order: jint,
) -> jni::objects::JString<'local> {
    env.with_env(|env| -> Result<jni::objects::JString<'local>, JniError> {
        // SAFETY: handle checked by JNI panic-barrier; Java's AtomicLong checkHandle guarantees non-null + valid pointer.
        let doc = unsafe { doc_ref(handle) }?;
        let json = page_of(page_index).and_then(|page| {
            let spans = doc.extract_spans_with_reading_order(page, reading_order(order)?)?;
            serde_json::to_string(&spans).map_err(encoding_error)
        });
        json_string(env, json)
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// `nativeTables` — extract tables for a page as `ArrayList<Table>`.
/// Each Java Table carries a flat List<TableCell> with explicit row/
/// column indices; pdf_oxide's nested rows-of-cells structure is
/// flattened here.
#[no_mangle]
pub extern "system" fn Java_fyi_oxide_pdf_PdfPage_nativeTables<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    page_index: jint,
) -> JObject<'local> {
    env.with_env(|env| -> Result<JObject<'local>, JniError> {
        // SAFETY: handle checked by JNI panic-barrier; Java's AtomicLong checkHandle guarantees non-null + valid pointer.
        let doc = unsafe { doc_ref(handle) }?;
        match doc.extract_tables(page_index as usize) {
            Ok(tables) => build_table_list(env, &tables),
            Err(e) => {
                throw_pdf(env, &e)?;
                Ok(JObject::null())
            },
        }
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

fn build_table_list<'local>(
    env: &mut jni::Env<'local>,
    tables: &[pdf_oxide::structure::table_extractor::Table],
) -> Result<JObject<'local>, JniError> {
    let array_list = crate::class_cache::ARRAY_LIST.get(env)?;
    let (list_class, list_ctor, list_add) =
        (&array_list.class, array_list.methods[0], array_list.methods[1]);
    let t_cached = crate::class_cache::TABLE.get(env)?;
    let (t_class, t_ctor) = (&t_cached.class, t_cached.methods[0]);
    let tc_cached = crate::class_cache::TABLE_CELL.get(env)?;
    let (tc_class, tc_ctor) = (&tc_cached.class, tc_cached.methods[0]);
    let bbox_cached = crate::class_cache::BBOX.get(env)?;
    let (bbox_class, bbox_ctor) = (&bbox_cached.class, bbox_cached.methods[0]);

    let outer = unsafe {
        env.new_object_unchecked(
            list_class,
            list_ctor,
            &[jni::sys::jvalue {
                i: tables.len() as i32,
            }],
        )?
    };

    for table in tables {
        // Each element in its own local frame, freed when it is built: the
        // references an element creates would otherwise live until the
        // native call returns, and a dense page overflows the JVM's table.
        env.with_local_frame(LOCAL_REFS_PER_ELEMENT, |env| -> Result<(), JniError> {
            // Build the flat cells list with explicit row/col indices.
            let total_cells: usize = table.rows.iter().map(|r| r.cells.len()).sum();
            let cells_list = unsafe {
                env.new_object_unchecked(
                    list_class,
                    list_ctor,
                    &[jni::sys::jvalue {
                        i: total_cells as i32,
                    }],
                )?
            };
            for (row_idx, row) in table.rows.iter().enumerate() {
                for (col_idx, cell) in row.cells.iter().enumerate() {
                    // Each element in its own local frame, freed when it is built: the
                    // references an element creates would otherwise live until the
                    // native call returns, and a dense page overflows the JVM's table.
                    env.with_local_frame(LOCAL_REFS_PER_ELEMENT, |env| -> Result<(), JniError> {
                        let cell_bbox = match cell.bbox {
                            Some(r) => unsafe {
                                env.new_object_unchecked(
                                    bbox_class,
                                    bbox_ctor,
                                    &[
                                        jni::sys::jvalue { d: r.x as f64 },
                                        jni::sys::jvalue { d: r.y as f64 },
                                        jni::sys::jvalue {
                                            d: (r.x + r.width) as f64,
                                        },
                                        jni::sys::jvalue {
                                            d: (r.y + r.height) as f64,
                                        },
                                    ],
                                )?
                            },
                            None => unsafe {
                                env.new_object_unchecked(
                                    bbox_class,
                                    bbox_ctor,
                                    &[
                                        jni::sys::jvalue { d: 0.0 },
                                        jni::sys::jvalue { d: 0.0 },
                                        jni::sys::jvalue { d: 0.0 },
                                        jni::sys::jvalue { d: 0.0 },
                                    ],
                                )?
                            },
                        };
                        let text = crate::java_string(env, &cell.text)?;
                        let tc = unsafe {
                            env.new_object_unchecked(
                                tc_class,
                                tc_ctor,
                                &[
                                    jni::sys::jvalue { l: text.as_raw() },
                                    jni::sys::jvalue {
                                        l: cell_bbox.as_raw(),
                                    },
                                    jni::sys::jvalue { i: row_idx as i32 },
                                    jni::sys::jvalue { i: col_idx as i32 },
                                    jni::sys::jvalue {
                                        i: cell.rowspan as i32,
                                    },
                                    jni::sys::jvalue {
                                        i: cell.colspan as i32,
                                    },
                                ],
                            )?
                        };
                        unsafe {
                            env.call_method_unchecked(
                                &cells_list,
                                list_add,
                                jni::signature::ReturnType::Primitive(
                                    jni::signature::Primitive::Boolean,
                                ),
                                &[jni::sys::jvalue { l: tc.as_raw() }],
                            )?;
                        }
                        Ok(())
                    })?;
                }
            }

            let table_bbox = match table.bbox {
                Some(r) => unsafe {
                    env.new_object_unchecked(
                        bbox_class,
                        bbox_ctor,
                        &[
                            jni::sys::jvalue { d: r.x as f64 },
                            jni::sys::jvalue { d: r.y as f64 },
                            jni::sys::jvalue {
                                d: (r.x + r.width) as f64,
                            },
                            jni::sys::jvalue {
                                d: (r.y + r.height) as f64,
                            },
                        ],
                    )?
                },
                None => unsafe {
                    env.new_object_unchecked(
                        bbox_class,
                        bbox_ctor,
                        &[
                            jni::sys::jvalue { d: 0.0 },
                            jni::sys::jvalue { d: 0.0 },
                            jni::sys::jvalue { d: 0.0 },
                            jni::sys::jvalue { d: 0.0 },
                        ],
                    )?
                },
            };
            let t_obj = unsafe {
                env.new_object_unchecked(
                    t_class,
                    t_ctor,
                    &[
                        jni::sys::jvalue {
                            l: table_bbox.as_raw(),
                        },
                        jni::sys::jvalue {
                            i: table.rows.len() as i32,
                        },
                        jni::sys::jvalue {
                            i: table.col_count as i32,
                        },
                        jni::sys::jvalue {
                            l: cells_list.as_raw(),
                        },
                    ],
                )?
            };
            unsafe {
                env.call_method_unchecked(
                    &outer,
                    list_add,
                    jni::signature::ReturnType::Primitive(jni::signature::Primitive::Boolean),
                    &[jni::sys::jvalue { l: t_obj.as_raw() }],
                )?;
            }
            Ok(())
        })?;
    }
    Ok(outer)
}

/// `nativeImages` — extract raster images for a page as a Java
/// `ArrayList<ExtractedImage>`. Each image is (bytes, format, bbox,
/// width, height). Bytes are the encoded stream (JPEG) or the raw
/// pixel buffer (RAW format).
#[no_mangle]
pub extern "system" fn Java_fyi_oxide_pdf_PdfPage_nativeImages<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    page_index: jint,
) -> JObject<'local> {
    env.with_env(|env| -> Result<JObject<'local>, JniError> {
        // SAFETY: handle checked by JNI panic-barrier; Java's AtomicLong checkHandle guarantees non-null + valid pointer.
        let doc = unsafe { doc_ref(handle) }?;
        match doc.extract_images(page_index as usize) {
            Ok(imgs) => build_extracted_image_list(env, &imgs),
            Err(e) => {
                throw_pdf(env, &e)?;
                Ok(JObject::null())
            },
        }
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// Numbers `nativeImageHandles` packs per image: width, height, bits per
/// component, rotation, the box (x, y, width, height), the six matrix
/// entries, and 1 for an inline image or 0.
const IMAGE_HANDLE_FIELDS: usize = 15;

/// `nativeImageHandles` — the images a page paints, read without decoding
/// any of them, as an `Object[2]`: a `double[]` of [`IMAGE_HANDLE_FIELDS`]
/// numbers per image and a `String[]` of their colour spaces.
#[no_mangle]
pub extern "system" fn Java_fyi_oxide_pdf_PdfPage_nativeImageHandles<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    page_index: jint,
) -> jni::sys::jobjectArray {
    env.with_env(|env| -> Result<jni::sys::jobjectArray, JniError> {
        // SAFETY: handle checked by JNI panic-barrier; Java's AtomicLong checkHandle guarantees non-null + valid pointer.
        let doc = unsafe { doc_ref(handle) }?;
        let handles = match doc.page_image_handles(page_index as usize) {
            Ok(h) => h,
            Err(e) => {
                throw_pdf(env, &e)?;
                return Ok(std::ptr::null_mut());
            },
        };
        let mut numbers = Vec::with_capacity(handles.len() * IMAGE_HANDLE_FIELDS);
        for h in &handles {
            numbers.extend_from_slice(&[
                f64::from(h.width),
                f64::from(h.height),
                f64::from(h.bits_per_component),
                f64::from(h.rotation_degrees as i32),
                f64::from(h.bbox.x),
                f64::from(h.bbox.y),
                f64::from(h.bbox.width),
                f64::from(h.bbox.height),
            ]);
            numbers.extend(h.matrix().iter().map(|v| f64::from(*v)));
            numbers.push(if h.is_inline { 1.0 } else { 0.0 });
        }
        let packed = env.new_double_array(numbers.len())?;
        packed.set_region(env, 0, &numbers)?;
        let string_class = env.find_class(&jni::strings::JNIString::from("java/lang/String"))?;
        let spaces = env.new_object_array(handles.len() as i32, &string_class, JObject::null())?;
        for (i, h) in handles.iter().enumerate() {
            env.with_local_frame(LOCAL_REFS_PER_ELEMENT, |env| -> Result<(), JniError> {
                let name = crate::java_string(env, format!("{:?}", h.color_space))?;
                spaces.set_element(env, i, &name)?;
                Ok(())
            })?;
        }
        let object_class = env.find_class(&jni::strings::JNIString::from("java/lang/Object"))?;
        let out = env.new_object_array(2, &object_class, JObject::null())?;
        out.set_element(env, 0, &packed)?;
        out.set_element(env, 1, &spaces)?;
        Ok(out.into_raw())
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

/// Construct an `ArrayList<ExtractedImage>` from a slice of PdfImages.
fn build_extracted_image_list<'local>(
    env: &mut jni::Env<'local>,
    imgs: &[pdf_oxide::extractors::PdfImage],
) -> Result<JObject<'local>, JniError> {
    let array_list = crate::class_cache::ARRAY_LIST.get(env)?;
    let (list_class, list_ctor, list_add) =
        (&array_list.class, array_list.methods[0], array_list.methods[1]);
    let img_cached = crate::class_cache::EXTRACTED_IMAGE.get(env)?;
    let (img_class, img_ctor) = (&img_cached.class, img_cached.methods[0]);
    let bbox_cached = crate::class_cache::BBOX.get(env)?;
    let (bbox_class, bbox_ctor) = (&bbox_cached.class, bbox_cached.methods[0]);
    let formats = crate::class_cache::IMAGE_FORMAT.get(env)?.constants(env)?;
    let (fmt_jpeg, fmt_raw) = (&formats[0], &formats[1]);

    let list = unsafe {
        env.new_object_unchecked(
            list_class,
            list_ctor,
            &[jni::sys::jvalue {
                i: imgs.len() as i32,
            }],
        )?
    };
    for img in imgs {
        // Each element in its own local frame, freed when it is built: the
        // references an element creates would otherwise live until the
        // native call returns, and a dense page overflows the JVM's table.
        env.with_local_frame(LOCAL_REFS_PER_ELEMENT, |env| -> Result<(), JniError> {
            let (bytes_arr, fmt_ref) = match img.data() {
                pdf_oxide::extractors::ImageData::Jpeg(bs) => {
                    (env.byte_array_from_slice(bs)?, fmt_jpeg)
                },
                pdf_oxide::extractors::ImageData::Raw { pixels, .. } => {
                    (env.byte_array_from_slice(pixels)?, fmt_raw)
                },
            };
            let (x0, y0, x1, y1) = match img.bbox() {
                Some(r) => {
                    (r.x as f64, r.y as f64, (r.x + r.width) as f64, (r.y + r.height) as f64)
                },
                None => (0.0, 0.0, 0.0, 0.0),
            };
            let bbox = unsafe {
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
            };
            let img_obj = unsafe {
                env.new_object_unchecked(
                    img_class,
                    img_ctor,
                    &[
                        jni::sys::jvalue {
                            l: bytes_arr.as_raw(),
                        },
                        jni::sys::jvalue {
                            l: fmt_ref.as_raw(),
                        },
                        jni::sys::jvalue { l: bbox.as_raw() },
                        jni::sys::jvalue {
                            i: img.width() as i32,
                        },
                        jni::sys::jvalue {
                            i: img.height() as i32,
                        },
                    ],
                )?
            };
            unsafe {
                env.call_method_unchecked(
                    &list,
                    list_add,
                    jni::signature::ReturnType::Primitive(jni::signature::Primitive::Boolean),
                    &[jni::sys::jvalue {
                        l: img_obj.as_raw(),
                    }],
                )?;
            }
            Ok(())
        })?;
    }
    Ok(list)
}

/// Construct an `ArrayList<TextChar>` from a slice of pdf_oxide TextChars.
fn build_text_char_list<'local>(
    env: &mut jni::Env<'local>,
    chars: &[pdf_oxide::layout::TextChar],
) -> Result<JObject<'local>, JniError> {
    let array_list = crate::class_cache::ARRAY_LIST.get(env)?;
    let (list_class, list_ctor, list_add) =
        (&array_list.class, array_list.methods[0], array_list.methods[1]);
    let tc_cached = crate::class_cache::TEXT_CHAR.get(env)?;
    let (tc_class, tc_ctor) = (&tc_cached.class, tc_cached.methods[0]);
    let bbox_cached = crate::class_cache::BBOX.get(env)?;
    let (bbox_class, bbox_ctor) = (&bbox_cached.class, bbox_cached.methods[0]);

    let list = unsafe {
        env.new_object_unchecked(
            list_class,
            list_ctor,
            &[jni::sys::jvalue {
                i: chars.len() as i32,
            }],
        )?
    };
    for c in chars {
        // Each element in its own local frame, freed when it is built: the
        // references an element creates would otherwise live until the
        // native call returns, and a dense page overflows the JVM's table.
        env.with_local_frame(LOCAL_REFS_PER_ELEMENT, |env| -> Result<(), JniError> {
            let bbox = unsafe {
                env.new_object_unchecked(
                    bbox_class,
                    bbox_ctor,
                    &[
                        jni::sys::jvalue { d: c.bbox.x as f64 },
                        jni::sys::jvalue { d: c.bbox.y as f64 },
                        jni::sys::jvalue {
                            d: (c.bbox.x + c.bbox.width) as f64,
                        },
                        jni::sys::jvalue {
                            d: (c.bbox.y + c.bbox.height) as f64,
                        },
                    ],
                )?
            };
            let tc = unsafe {
                env.new_object_unchecked(
                    tc_class,
                    tc_ctor,
                    &[
                        jni::sys::jvalue { i: c.char as i32 },
                        jni::sys::jvalue { l: bbox.as_raw() },
                        jni::sys::jvalue { f: 1.0_f32 },
                        jni::sys::jvalue { z: c.synthetic },
                    ],
                )?
            };
            unsafe {
                env.call_method_unchecked(
                    &list,
                    list_add,
                    jni::signature::ReturnType::Primitive(jni::signature::Primitive::Boolean),
                    &[jni::sys::jvalue { l: tc.as_raw() }],
                )?;
            }
            Ok(())
        })?;
    }
    Ok(list)
}

// Silence unused warning until the rotation guard is wired.
#[allow(dead_code)]
const _: jboolean = JNI_TRUE;
