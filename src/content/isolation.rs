//! What goes around the content of a page so that it changes nothing for what is drawn after it.

use super::matrix_stack::MatrixStack;
use super::parser::{
    for_each_wanted_operator, may_pass_operator_bound, passes_operator_bound, ContentEnd,
};
use super::{Matrix, Operator};

/// The operators to put before and after a content stream.
///
/// A content stream should end in the graphics state it began in (ISO 32000-1:2008 §8.4.2), and
/// not every one does: its `q` and `Q` need not match, and a `cm` may stand outside of them. It can
/// also end within marked content, which may be hidden, within a text object or within a path.
#[derive(Debug, PartialEq)]
pub(crate) struct Isolation {
    pub(crate) begin: Vec<u8>,
    pub(crate) end: Vec<u8>,
    /// How many bytes of the content to keep. One that ends within a string, an array, a
    /// dictionary or an inline image would take in whatever comes after it, and draws nothing
    /// with the operands this one is among.
    pub(crate) kept: usize,
    /// Whether the content can still hide or move what is drawn after it.
    pub(crate) is_unsure: bool,
    /// Whether the content leaves anything behind: without, neither is needed.
    pub(crate) leaves_something: bool,
}

/// The operators that set the colours, the line and the text state back to their initial values
/// (§8.4.1, Table 52; §9.3.1, Table 104).
const INITIAL_STATE: &[u8] = b"0 g 0 G 1 w 0 J 0 j 10 M [] 0 d 0 Tc 0 Tw 100 Tz 0 TL 0 Ts 0 Tr\n";

impl Isolation {
    pub(crate) fn of(content: &[u8]) -> Self {
        let mut kept = content;
        loop {
            let mut left = LeftOpen::default();
            let end = for_each_wanted_operator(kept, leaves_something, |op| left.read(&op));
            if let ContentEnd::WithinOperand(at) = end {
                kept = &kept[..at];
                continue;
            }
            let mut isolation = left.isolation(kept.len());
            isolation.leaves_something |= kept.len() < content.len();
            isolation.is_unsure |= end != ContentEnd::Whole || isolation.is_too_long(kept);
            return isolation;
        }
    }

    /// Whether what is drawn over `content` can come after the last operator that is read.
    fn is_too_long(&self, content: &[u8]) -> bool {
        /// More operators than an overlay usually has.
        const DRAWN_OVER: usize = 10_000;
        // The shortest operator is two bytes long with the white space after it.
        let added = self.begin.len() + self.end.len() + 2 * DRAWN_OVER;
        may_pass_operator_bound(content.len() + added)
            && passes_operator_bound(&self.between(content, &b"n\n".repeat(DRAWN_OVER)))
    }

    /// The content that is kept with `after` drawn over it.
    pub(crate) fn between(&self, content: &[u8], after: &[u8]) -> Vec<u8> {
        [&self.begin, &content[..self.kept], &self.end, after].concat()
    }
}

/// Whether the operator of this name can leave something behind. The others paint, or move within
/// a text object, and need not be read.
fn leaves_something(operator: &[u8]) -> bool {
    !matches!(
        operator,
        b"Tj" | b"TJ" | b"'" | b"Td" | b"Tm" | b"T*" | b"Do" | b"sh" | b"MP" | b"DP"
    )
}

const END_TEXT: &[u8] = b"ET\n";
const END_MARKED_CONTENT: &[u8] = b"EMC\n";

/// What a content stream has left open so far.
struct LeftOpen {
    matrices: MatrixStack,
    is_in_path: bool,
    is_in_text: bool,
    /// The operators that end the text object and the marked content that are open, the innermost
    /// one last.
    unended: Vec<&'static [u8]>,
    /// How many `Q` had no `q`.
    unmatched: usize,
    /// Whether the graphics state was changed with no `q` open.
    has_changed_state: bool,
    /// Whether that set a clip, or something that no operator sets back.
    has_hiding_state: bool,
    /// Whether a `Q` without its `q` came after such a change. It is passed over, but with a `q`
    /// for it before the content it would restore the state from before the change.
    has_restored_changes: bool,
}

impl Default for LeftOpen {
    fn default() -> Self {
        Self {
            matrices: MatrixStack::new(Matrix::identity()),
            is_in_path: false,
            is_in_text: false,
            unended: Vec::new(),
            unmatched: 0,
            has_changed_state: false,
            has_hiding_state: false,
            has_restored_changes: false,
        }
    }
}

impl LeftOpen {
    /// What goes around a content of `kept` bytes that left this open.
    fn isolation(&self, kept: usize) -> Isolation {
        let leaves_something = self.is_in_path
            || self.has_changed_state
            || !self.unended.is_empty()
            || self.matrices.depth() > 0;
        let mut end = b"\n".to_vec();
        if self.is_in_path {
            end.extend_from_slice(b"n\n");
        }
        for operator in self.unended.iter().rev() {
            end.extend_from_slice(operator);
        }
        end.extend(b"Q\n".repeat(self.matrices.depth()));
        if !self.has_restored_changes {
            end.extend_from_slice(b"Q\n");
            return Isolation {
                begin: b"q\n".repeat(self.unmatched + 1),
                end,
                kept,
                is_unsure: false,
                leaves_something,
            };
        }
        let outside = self.matrices.outermost();
        let is_undone = match undoing(&outside) {
            _ if outside == Matrix::identity() => true,
            Some(undoing) => {
                end.extend_from_slice(undoing.as_bytes());
                true
            },
            None => false,
        };
        end.extend_from_slice(INITIAL_STATE);
        Isolation {
            begin: Vec::new(),
            end,
            kept,
            is_unsure: !is_undone || self.has_hiding_state,
            leaves_something,
        }
    }

    fn read(&mut self, operator: &Operator) {
        use Operator::*;
        let is_outside = self.matrices.depth() == 0;
        self.matrices.apply(operator);
        match operator {
            SaveState => {},
            RestoreState if is_outside => {
                self.unmatched += 1;
                self.has_restored_changes |= self.has_changed_state;
            },
            RestoreState => {},
            BeginText if self.is_in_text => {},
            BeginText => {
                self.is_in_text = true;
                self.unended.push(END_TEXT);
            },
            EndText if self.is_in_text => {
                self.is_in_text = false;
                self.close(END_TEXT);
            },
            BeginMarkedContent { .. } | BeginMarkedContentDict { .. } => {
                self.unended.push(END_MARKED_CONTENT);
            },
            EndMarkedContent => self.close(END_MARKED_CONTENT),
            MoveTo { .. }
            | LineTo { .. }
            | CurveTo { .. }
            | CurveToV { .. }
            | CurveToY { .. }
            | ClosePath
            | Rectangle { .. } => self.is_in_path = true,
            Stroke
            | Fill
            | FillEvenOdd
            | CloseAndStroke
            | CloseFillStroke
            | FillStroke
            | FillStrokeEvenOdd
            | CloseFillStrokeEvenOdd
            | EndPath => self.is_in_path = false,
            // The text rendering modes from 4 on clip (§9.3.6, Table 106).
            ClipNonZero | ClipEvenOdd | SetExtGState { .. } | Tr { render: 4.. } => {
                self.has_changed_state |= is_outside;
                self.has_hiding_state |= is_outside;
            },
            EndText
            | Tj { .. }
            | TJ { .. }
            | Quote { .. }
            | Td { .. }
            | Tm { .. }
            | TStar
            | Do { .. }
            | PaintShading { .. }
            | InlineImage { .. }
            | MarkedContentPoint { .. }
            | MarkedContentPointDict { .. }
            | BeginCompatibility
            | EndCompatibility
            | Other { .. } => {},
            _ => self.has_changed_state |= is_outside,
        }
    }

    /// Forget the innermost `end` that is still to come.
    fn close(&mut self, end: &[u8]) {
        if let Some(innermost) = self.unended.iter().rposition(|unended| *unended == end) {
            self.unended.remove(innermost);
        }
    }
}

/// The `cm` that leads from the coordinate system `matrix` back to the one it was set in, if
/// there is one.
fn undoing(matrix: &Matrix) -> Option<String> {
    let [a, b, c, d, e, f] =
        [matrix.a, matrix.b, matrix.c, matrix.d, matrix.e, matrix.f].map(f64::from);
    let determinant = a * d - b * c;
    // Adding 0 leaves no "-0".
    let inverse =
        [d, -b, -c, a, c * f - d * e, b * e - a * f].map(|entry| entry / determinant + 0.0);
    if !inverse.iter().all(|entry| (*entry as f32).is_finite()) {
        return None;
    }
    let [a, b, c, d, e, f] = inverse;
    Some(format!("{a} {b} {c} {d} {e} {f} cm\n"))
}

#[cfg(test)]
#[path = "_tests/isolation__tests.rs"]
mod tests;
