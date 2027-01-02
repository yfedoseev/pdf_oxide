//! PDF content stream parsing and execution.
//!
//! This module handles parsing and processing of PDF content streams,
//! which contain sequences of operators that define page appearance.
//!
//! Phase 4

pub(crate) mod ext_gstate;
pub mod graphics_state;
pub(crate) mod isolation;
mod matrix_stack;
pub mod operators;
pub mod parser;

pub use graphics_state::{GraphicsState, GraphicsStateStack, Matrix};
pub use operators::{Operator, TextElement};
pub use parser::parse_and_execute_text_only;
pub use parser::parse_content_stream;
pub use parser::parse_content_stream_images_only;
pub use parser::parse_content_stream_paths_only;
#[allow(deprecated)]
pub use parser::parse_content_stream_text_only;
pub use parser::parse_content_stream_with_inline_image_colour_spaces;
pub use parser::with_inline_image_colour_spaces;
