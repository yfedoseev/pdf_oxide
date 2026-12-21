//! The resolution context, re-exported from [`crate::color::space`], where the
//! colour-space engine that both the renderer and text-colour reporting use
//! lives.

pub(crate) use crate::color::space::{IccTransformCache, ResolutionContext, TintProgramCache};

#[cfg(test)]
#[path = "_tests/context__tests.rs"]
mod tests;
