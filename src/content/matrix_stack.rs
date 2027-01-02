//! The current transformation matrix in a content stream (ISO 32000-1:2008 §8.3.4, §8.4.2).

use super::{Matrix, Operator};

/// The matrix in force, and those that `q` has saved.
pub(crate) struct MatrixStack {
    current: Matrix,
    saved: Vec<Matrix>,
}

impl MatrixStack {
    pub(crate) fn new(start: Matrix) -> Self {
        Self {
            current: start,
            saved: Vec::new(),
        }
    }

    /// How many `q` are open.
    pub(crate) fn depth(&self) -> usize {
        self.saved.len()
    }

    /// The matrix in force once every open `q` has got its `Q`.
    pub(crate) fn outermost(&self) -> Matrix {
        self.saved.first().copied().unwrap_or(self.current)
    }

    /// Carry out `operator` when it is `q`, `Q` or `cm`.
    pub(crate) fn apply(&mut self, operator: &Operator) {
        match *operator {
            Operator::SaveState => self.saved.push(self.current),
            // A `Q` without its `q` restores nothing.
            Operator::RestoreState => self.current = self.saved.pop().unwrap_or(self.current),
            // The new matrix comes before the one in force.
            Operator::Cm { a, b, c, d, e, f } => {
                self.current = Matrix { a, b, c, d, e, f }.multiply(&self.current);
            },
            _ => {},
        }
    }
}
