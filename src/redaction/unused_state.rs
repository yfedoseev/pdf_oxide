//! Takes out of a content stream what only prepared the showing of text that is no
//! longer there.
//!
//! A file may give each glyph a move, or a saved state with a matrix, of its own.
//! Where the glyphs are removed and those stay, they say how many glyphs there were
//! and how wide each was. What nothing is drawn by is therefore dropped: a saved
//! state with nothing drawn in it, be it clipped to where the text was, a text object
//! with no text, and a move or a setting that another replaces before anything is
//! drawn.

use crate::content::graphics_state::Matrix;
use crate::content::operators::Operator;
use std::mem::discriminant;

/// The most operators looked back at. A longer run of operators that draw nothing
/// loses only what is near its end.
const MOST_PENDING: usize = 256;

/// The stream `operators` without the operators nothing is drawn by.
///
/// Marked-content operators stay: they carry the structure of the page (§14.6).
pub(super) fn without_unused_state(operators: Vec<Operator>) -> Vec<Operator> {
    let mut stream = Stream {
        kept: Vec::with_capacity(operators.len()),
        ..Stream::default()
    };
    for operator in operators {
        stream.push(operator);
    }
    stream.kept
}

/// What is kept of a stream read so far.
#[derive(Default)]
struct Stream {
    kept: Vec<Operator>,
    /// How many of them something is drawn by: those after are still pending.
    used: usize,
    is_in_text: bool,
    /// The path being made: where it begins in `kept`, and what `used` was there.
    path: Option<(usize, usize)>,
}

fn is_move(operator: &Operator) -> bool {
    matches!(operator, Operator::Td { .. } | Operator::Tm { .. } | Operator::TStar)
}

fn is_mark(operator: &Operator) -> bool {
    matches!(
        operator,
        Operator::BeginMarkedContent { .. }
            | Operator::BeginMarkedContentDict { .. }
            | Operator::EndMarkedContent
    )
}

/// Whether the operator sets one parameter of the text state whole.
fn is_text_setting(operator: &Operator) -> bool {
    matches!(
        operator,
        Operator::Tf { .. }
            | Operator::Tc { .. }
            | Operator::Tw { .. }
            | Operator::Tz { .. }
            | Operator::TL { .. }
            | Operator::Ts { .. }
            | Operator::Tr { .. }
    )
}

fn is_graphics_setting(operator: &Operator) -> bool {
    operator.is_color_setting()
        || matches!(
            operator,
            Operator::SetLineWidth { .. }
                | Operator::SetLineCap { .. }
                | Operator::SetLineJoin { .. }
                | Operator::SetMiterLimit { .. }
                | Operator::SetDash { .. }
                | Operator::SetRenderingIntent { .. }
                | Operator::SetFlatness { .. }
                | Operator::SetExtGState { .. }
        )
}

/// Whether the operator paints the path before it, which ends it (§8.5.3).
fn paints_path(operator: &Operator) -> bool {
    matches!(
        operator,
        Operator::Stroke
            | Operator::CloseAndStroke
            | Operator::Fill
            | Operator::FillEvenOdd
            | Operator::FillStroke
            | Operator::FillStrokeEvenOdd
            | Operator::CloseFillStroke
            | Operator::CloseFillStrokeEvenOdd
    )
}

/// Whether the operator only makes a path, or a clip of it (§8.5.2, §8.5.4). A clip
/// limits what is drawn until the state is restored, and nothing else.
fn is_path_or_clip(operator: &Operator) -> bool {
    matches!(
        operator,
        Operator::MoveTo { .. }
            | Operator::LineTo { .. }
            | Operator::CurveTo { .. }
            | Operator::CurveToV { .. }
            | Operator::CurveToY { .. }
            | Operator::ClosePath
            | Operator::Rectangle { .. }
            | Operator::ClipNonZero
            | Operator::ClipEvenOdd
            | Operator::EndPath
    )
}

impl Stream {
    fn push(&mut self, operator: Operator) {
        self.look_back_less();
        match operator {
            // A saved state in a text object, which the format does not allow
            // (§8.4.2, Figure 9), is left as it is.
            Operator::SaveState if !self.is_in_text => self.kept.push(operator),
            Operator::RestoreState if !self.is_in_text => {
                match self.last_pending(|o| matches!(o, Operator::SaveState)) {
                    Some(save) => self.drop_from(save, |o| !is_mark(o)),
                    None => {
                        self.drop_from(self.used, |o| !is_mark(o));
                        self.draw(operator);
                    },
                }
            },
            Operator::Cm { a, b, c, d, e, f } if !self.is_in_text => {
                self.change_matrix(Matrix { a, b, c, d, e, f });
            },
            Operator::BeginText if !self.is_in_text => {
                self.is_in_text = true;
                self.kept.push(operator);
            },
            Operator::EndText if self.is_in_text => {
                self.is_in_text = false;
                match self.last_pending(|o| matches!(o, Operator::BeginText)) {
                    Some(begin) => {
                        self.drop_from(begin, |o| is_move(o) || matches!(o, Operator::BeginText));
                    },
                    None => {
                        self.drop_from(self.used, is_move);
                        self.draw(operator);
                    },
                }
            },
            Operator::Tm { .. } if self.is_in_text => {
                self.drop_from(self.used, is_move);
                self.kept.push(operator);
            },
            Operator::Td { tx, ty } if self.is_in_text => self.next_line(tx, ty),
            // Sets the leading, then moves (Table 108).
            Operator::TD { tx, ty } if self.is_in_text => {
                self.push(Operator::TL { leading: -ty });
                self.next_line(tx, ty);
            },
            Operator::TStar if self.is_in_text => self.kept.push(operator),
            _ if is_text_setting(&operator) => {
                let kind = discriminant(&operator);
                // A move to the next line is by the leading before it.
                let reads_leading = matches!(operator, Operator::TL { .. });
                let before = self.last_pending(|o| {
                    discriminant(o) == kind
                        || matches!(o, Operator::SaveState)
                        || (reads_leading && matches!(o, Operator::TStar))
                });
                self.replace(before.filter(|&i| discriminant(&self.kept[i]) == kind), operator);
            },
            _ if is_graphics_setting(&operator) => {
                // The same setting made again leaves the first without effect,
                // whatever was set between them.
                let before =
                    self.last_pending(|o| *o == operator || matches!(o, Operator::SaveState));
                self.replace(before.filter(|&i| self.kept[i] == operator), operator);
            },
            _ if is_mark(&operator) => self.kept.push(operator),
            _ if is_path_or_clip(&operator) && !self.is_in_text => self.add_to_path(operator),
            _ => {
                if paints_path(&operator) {
                    self.path = None;
                }
                self.draw(operator);
            },
        }
    }

    /// Leaves no more than [`MOST_PENDING`] operators pending, and of a path all or
    /// none: a part of one would be painted with the next path.
    fn look_back_less(&mut self) {
        let least = self.kept.len().saturating_sub(MOST_PENDING);
        if least <= self.used {
            return;
        }
        let is_in_path = |o: &Operator| is_path_or_clip(o) && !matches!(o, Operator::EndPath);
        self.used = least;
        while self.used < self.kept.len() && is_in_path(&self.kept[self.used - 1]) {
            self.used += 1;
        }
    }

    /// Keeps `operator` of a path. Until the path ends it counts as drawn; ended
    /// without being painted, it is only a clip, which is pending like what stands
    /// before it.
    fn add_to_path(&mut self, operator: Operator) {
        let ends = matches!(operator, Operator::EndPath);
        let (begins, used) = *self.path.get_or_insert((self.kept.len(), self.used));
        self.draw(operator);
        if ends {
            self.path = None;
            let path = &self.kept[begins..];
            if path.len() <= MOST_PENDING && path.iter().all(is_path_or_clip) {
                self.used = used;
            }
        }
    }

    /// Keeps `operator`, and with it all before it.
    fn draw(&mut self, operator: Operator) {
        self.kept.push(operator);
        self.used = self.kept.len();
    }

    fn last_pending(&self, is_sought: impl Fn(&Operator) -> bool) -> Option<usize> {
        let pending = self.kept[self.used..].iter().rposition(is_sought)?;
        Some(self.used + pending)
    }

    /// Drops the operators from `first` on that are `unused`.
    fn drop_from(&mut self, first: usize, unused: impl Fn(&Operator) -> bool) {
        let tail = self.kept.split_off(first);
        self.kept.extend(tail.into_iter().filter(|o| !unused(o)));
    }

    /// Keeps `operator`, which makes the one at `before` needless.
    fn replace(&mut self, before: Option<usize>, operator: Operator) {
        if let Some(before) = before {
            self.kept.remove(before);
        }
        self.kept.push(operator);
    }

    /// Moves the text line, together with a move right before it.
    fn next_line(&mut self, tx: f32, ty: f32) {
        let before = self.last_pending(|o| is_move(o) || matches!(o, Operator::BeginText));
        match before.map(|i| &mut self.kept[i]) {
            Some(Operator::Td { tx: x, ty: y }) => {
                *x += tx;
                *y += ty;
            },
            _ => self.kept.push(Operator::Td { tx, ty }),
        }
    }

    /// Changes the matrix, together with a change right before it where one of
    /// them only moves.
    fn change_matrix(&mut self, new: Matrix) {
        // A path, and a soft mask of a graphics state dictionary, are placed by the
        // matrix they are made under (§8.5.2.1, §11.6.5.2).
        let before = self.last_pending(|o| {
            matches!(o, Operator::Cm { .. } | Operator::SaveState | Operator::SetExtGState { .. })
                || is_path_or_clip(o)
        });
        let only_moves = |m: &Matrix| (m.a, m.b, m.c, m.d) == (1.0, 0.0, 0.0, 1.0);
        let mut joined = new;
        if let Some(i) = before {
            if let Operator::Cm { a, b, c, d, e, f } = self.kept[i] {
                let old = Matrix { a, b, c, d, e, f };
                if only_moves(&old) || only_moves(&new) {
                    joined = new.multiply(&old);
                    self.kept.remove(i);
                }
            }
        }
        let Matrix { a, b, c, d, e, f } = joined;
        self.kept.push(Operator::Cm { a, b, c, d, e, f });
    }
}

/// What is drawn between a `q` and its `Q`.
#[derive(Default)]
struct Level {
    /// The one change of the matrix.
    matrix: Option<usize>,
    /// The text matrices that place its text.
    places: Vec<usize>,
    /// Something is drawn that no text matrix of it places.
    draws_more: bool,
    /// Something other than `places` stands under `matrix`.
    is_mixed: bool,
}

impl Level {
    fn draw(&mut self) {
        self.draws_more = true;
        self.is_mixed |= self.matrix.is_some();
    }
}

/// Where a saved state changes the matrix for text alone, and all of it is placed by
/// text matrices, puts the offset of the change into those.
///
/// A file may place each word by a matrix of its own. Where the word is moved, as
/// what follows removed text is, the change of the matrix would still tell where it
/// had been.
pub(super) fn place_by_text_matrix(operators: &mut [Operator]) {
    let mut levels: Vec<Level> = vec![Level::default()];
    let mut is_in_text = false;
    let mut is_placed = false;
    for at in 0..operators.len() {
        let Some(level) = levels.last_mut() else {
            return;
        };
        match &operators[at] {
            Operator::SaveState => levels.push(Level::default()),
            Operator::RestoreState => {
                let ended = levels.pop().unwrap_or_default();
                let around = match levels.last_mut() {
                    Some(around) => around,
                    None => {
                        levels.push(Level::default());
                        continue;
                    },
                };
                match ended.matrix {
                    Some(matrix) if !ended.is_mixed => {
                        take_offset(operators, matrix, &ended.places);
                        around.draw();
                    },
                    Some(_) => around.draw(),
                    None => {
                        around.places.extend(ended.places);
                        if ended.draws_more {
                            around.draw();
                        }
                    },
                }
            },
            Operator::Cm { .. } => {
                level.is_mixed |= level.matrix.is_some() || !level.places.is_empty() || is_in_text;
                level.matrix = Some(at);
            },
            Operator::BeginText => (is_in_text, is_placed) = (true, false),
            Operator::EndText => is_in_text = false,
            Operator::Tm { .. } if is_in_text => {
                is_placed = true;
                level.places.push(at);
            },
            Operator::SetExtGState { .. } => level.is_mixed |= level.matrix.is_some(),
            Operator::Td { .. }
            | Operator::TD { .. }
            | Operator::TStar
            | Operator::Tj { .. }
            | Operator::TJ { .. }
            | Operator::Quote { .. }
            | Operator::DoubleQuote { .. }
                if is_in_text && is_placed => {},
            other if is_text_setting(other) || is_graphics_setting(other) || is_mark(other) => {},
            _ => level.draw(),
        }
    }
}

/// Moves the offset of the matrix at `matrix` into the text matrices at `places`,
/// which stand under it.
fn take_offset(operators: &mut [Operator], matrix: usize, places: &[usize]) {
    let Operator::Cm { a, b, c, d, e, f } = operators[matrix] else {
        return;
    };
    let turned = Matrix {
        a,
        b,
        c,
        d,
        e: 0.0,
        f: 0.0,
    };
    let Some(back) = super::image_prune::invert_affine(&turned) else {
        return;
    };
    let offset = back.transform_point(e, f);
    for &place in places {
        if let Operator::Tm { a, b, c, d, e, f } = &mut operators[place] {
            let at = Matrix {
                a: *a,
                b: *b,
                c: *c,
                d: *d,
                e: *e + offset.x,
                f: *f + offset.y,
            };
            let at = super::text_engine::settled(at, &turned);
            (*e, *f) = (at.e, at.f);
        }
    }
    if let Operator::Cm { e, f, .. } = &mut operators[matrix] {
        (*e, *f) = (0.0, 0.0);
    }
}

#[cfg(test)]
#[path = "_tests/unused_state__tests.rs"]
mod tests;
