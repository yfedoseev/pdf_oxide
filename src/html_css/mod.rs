//! HTML + CSS → PDF rendering pipeline.
//!
//! This module ships a pure-Rust, MIT/Apache-only pipeline that
//! takes an HTML document plus optional CSS and produces a paginated
//! PDF. The architecture mirrors a small browser:
//!
//! ```text
//!   HTML ─► css::tokenizer ─┐                  ─► layout::box_tree ─►
//!   CSS  ─► css::tokenizer ─┴► css::parser ─►            cascade ─►
//!                              css::selectors ─►   layout::inline ─►
//!                              css::cascade   ─►   layout::flex_grid_glue ─►
//!                                                         ▼
//!                                                     paginate ─►
//!                                                         ▼
//!                                                       paint ─►
//!                                                         ▼
//!                                              pdf_oxide::writer
//! ```
//!
//! The sub-modules:
//!
//! - [`css`] — tokenizer, parser, selectors,
//!   cascade, calc/var, property parsing,
//!   at-rules, counters/pseudo-elements.
//! - `html` — tokenizer + DOM.
//! - `layout` — box tree, inline formatting, Taffy glue, floats, margin
//!   collapsing, multi-column, tables.
//! - `paginate` — fragmentation, `@page`, page-break-*.
//! - `paint` — display list → ContentStreamBuilder.

pub mod css;
pub mod generated_content;
pub mod html;
pub mod layout;
pub mod paginate;
pub mod paint;

/// Stack for one HTML/CSS conversion. Box-tree construction, layout and
/// paint each recurse once per nesting level; at [`html::dom::MAX_DOM_DEPTH`]
/// that needs more than the 2 MiB a thread is often given (a Rust test
/// thread, a cgo thread, many pools), and a stack overflow aborts the host
/// process. The pages are reserved, not committed, until used.
#[cfg(not(target_arch = "wasm32"))]
const PIPELINE_STACK_BYTES: usize = 64 * 1024 * 1024;

/// Run `convert` on a thread with a stack of known size, whatever stack
/// the caller has — as rustc runs its deepest passes. The structured
/// warnings it raises are thread-local, so they are handed back to the
/// calling thread's sink. On wasm32 there are no threads: it runs inline.
pub(crate) fn with_pipeline_stack<T: Send>(
    convert: impl FnOnce() -> crate::Result<T> + Send,
) -> crate::Result<T> {
    #[cfg(target_arch = "wasm32")]
    {
        convert()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use crate::extractors::warnings::{drain_global_warnings, push_global_warning};
        std::thread::scope(|scope| {
            let worker = std::thread::Builder::new()
                .name("pdf_oxide-html".into())
                .stack_size(PIPELINE_STACK_BYTES)
                .spawn_scoped(scope, || {
                    let result = convert();
                    (result, drain_global_warnings())
                })
                .map_err(crate::error::Error::Io)?;
            match worker.join() {
                Ok((result, warnings)) => {
                    for warning in warnings {
                        push_global_warning(warning);
                    }
                    result
                },
                Err(panic) => std::panic::resume_unwind(panic),
            }
        })
    }
}
