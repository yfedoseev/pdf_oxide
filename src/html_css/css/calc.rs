//! `calc()` / `min()` / `max()` / `clamp()` evaluator.
//!
//! Turns the body of a `calc(...)` (or sibling math function) — a
//! `Vec<ComponentValue>` produced by the parser — into an
//! [`Expr`] tree, and evaluates it to a single resolved px length
//! given a [`Context`] that supplies em / rem / vw / vh / % bases.
//!
//! Property parsing consumes this when a length-bearing
//! property has a `Function { name: "calc", body }` value:
//!
//! ```ignore
//! use pdf_oxide::html_css::css::calc::{evaluate_function, Context};
//! let ctx = Context { parent_px: 600.0, font_size_px: 16.0,
//!                     root_font_size_px: 16.0, viewport_w_px: 1024.0,
//!                     viewport_h_px: 768.0 };
//! let px = evaluate_function("calc", &body, &ctx)?;  // → 580.0
//! ```
//!
//! The current implementation supports the units listed in [`Unit`], the four basic
//! operators, parentheses, `min(a, b, ...)`, `max(a, b, ...)`, and
//! `clamp(min, val, max)`. Constants (`pi`, `e`, `infinity`) and
//! advanced math functions (`sin`, `mod`, `round`, …) are deferred —
//! they parse cleanly via the existing component-value tree but
//! evaluate to a `Err(EvalError::UnsupportedFunction)`.

use std::cell::Cell;
use thiserror::Error;

use super::parser::ComponentValue;
use super::tokenizer::Token;

// ─────────────────────────────────────────────────────────────────────
// Public API
// ─────────────────────────────────────────────────────────────────────

/// Layout context required to resolve relative CSS lengths to px.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Context {
    /// Containing block's resolved width (or height — caller picks
    /// based on which axis the property lives on) in px. Drives `%`
    /// resolution.
    pub parent_px: f32,
    /// Element's own resolved `font-size` in px. Drives `em`.
    pub font_size_px: f32,
    /// Root element's resolved `font-size` in px. Drives `rem`.
    pub root_font_size_px: f32,
    /// Viewport width in px — drives `vw`/`vmin`/`vmax`.
    pub viewport_w_px: f32,
    /// Viewport height in px — drives `vh`/`vmin`/`vmax`.
    pub viewport_h_px: f32,
}

impl Default for Context {
    fn default() -> Self {
        // Sensible defaults for unit tests + cases where no DOM
        // context exists yet.
        Self {
            parent_px: 0.0,
            font_size_px: 16.0,
            root_font_size_px: 16.0,
            viewport_w_px: 1024.0,
            viewport_h_px: 768.0,
        }
    }
}

/// CSS length unit understood by the evaluator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    /// Already in px — no conversion needed.
    Px,
    /// `pt` = 4/3 px (CSS reference pixel @ 96 dpi).
    Pt,
    /// `pc` = 16 px.
    Pc,
    /// `in` = 96 px.
    In,
    /// `cm` = 96/2.54 px.
    Cm,
    /// `mm` = `cm`/10.
    Mm,
    /// `Q` = `mm`/4 (quarter-millimetre).
    Q,
    /// `em` = element's font-size.
    Em,
    /// `rem` = root font-size.
    Rem,
    /// `ex` ≈ 0.5em (DejaVu-style approximation; no per-font ex height
    /// here, refine once the typed length supports per-font
    /// metrics).
    Ex,
    /// `ch` ≈ 0.5em (rough; same caveat as `ex`).
    Ch,
    /// `vw` = viewport width %.
    Vw,
    /// `vh` = viewport height %.
    Vh,
    /// `vmin` = min(vw, vh).
    Vmin,
    /// `vmax` = max(vw, vh).
    Vmax,
    /// Percentage of `parent_px`.
    Percent,
    /// Unitless number — only valid in multipliers/divisors and as
    /// `line-height`. The evaluator returns its raw value when used
    /// as a length, callers decide if that's an error.
    None,
}

impl Unit {
    /// Convert this unit to px given a context.
    pub fn to_px(self, value: f32, ctx: &Context) -> f32 {
        match self {
            Unit::Px => value,
            Unit::Pt => value * (4.0 / 3.0),
            Unit::Pc => value * 16.0,
            Unit::In => value * 96.0,
            Unit::Cm => value * (96.0 / 2.54),
            Unit::Mm => value * (96.0 / 25.4),
            Unit::Q => value * (96.0 / 25.4 / 4.0),
            Unit::Em => value * ctx.font_size_px,
            Unit::Rem => value * ctx.root_font_size_px,
            // Ex / Ch are font-relative; without font metrics, the spec
            // permits a 0.5em fallback for Ex and 0.5em for Ch.
            Unit::Ex | Unit::Ch => value * ctx.font_size_px * 0.5,
            Unit::Vw => value * ctx.viewport_w_px / 100.0,
            Unit::Vh => value * ctx.viewport_h_px / 100.0,
            Unit::Vmin => value * ctx.viewport_w_px.min(ctx.viewport_h_px) / 100.0,
            Unit::Vmax => value * ctx.viewport_w_px.max(ctx.viewport_h_px) / 100.0,
            Unit::Percent => value * ctx.parent_px / 100.0,
            Unit::None => value,
        }
    }

    /// Look up by lowercase unit string. Returns `None` for an
    /// unknown unit.
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.to_ascii_lowercase().as_str() {
            "px" => Self::Px,
            "pt" => Self::Pt,
            "pc" => Self::Pc,
            "in" => Self::In,
            "cm" => Self::Cm,
            "mm" => Self::Mm,
            "q" => Self::Q,
            "em" => Self::Em,
            "rem" => Self::Rem,
            "ex" => Self::Ex,
            "ch" => Self::Ch,
            "vw" => Self::Vw,
            "vh" => Self::Vh,
            "vmin" => Self::Vmin,
            "vmax" => Self::Vmax,
            _ => return None,
        })
    }
}

/// Calc expression tree.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// A numeric literal with a unit.
    Number(f32, Unit),
    /// `a + b`.
    Add(Box<Expr>, Box<Expr>),
    /// `a - b`.
    Sub(Box<Expr>, Box<Expr>),
    /// `a * b`.
    Mul(Box<Expr>, Box<Expr>),
    /// `a / b`.
    Div(Box<Expr>, Box<Expr>),
    /// `min(a, b, ...)`.
    Min(Vec<Expr>),
    /// `max(a, b, ...)`.
    Max(Vec<Expr>),
    /// `clamp(low, val, high)`.
    Clamp(Box<Expr>, Box<Expr>, Box<Expr>),
    /// `calc(...)` nested.
    Calc(Box<Expr>),
}

/// Errors from parse + evaluate phases.
#[derive(Debug, Error, PartialEq)]
pub enum EvalError {
    /// Empty expression body.
    #[error("empty calc() body")]
    Empty,
    /// Unrecognised token in a place we expected an operand or
    /// operator.
    #[error("unexpected token in calc()")]
    UnexpectedToken,
    /// Unknown unit (e.g. `12foo`).
    #[error("unknown unit: {0}")]
    UnknownUnit(String),
    /// Division by zero.
    #[error("division by zero in calc()")]
    DivByZero,
    /// `clamp(a, b, c)` requires exactly three arguments.
    #[error("clamp() requires three arguments, got {0}")]
    ClampArity(usize),
    /// Function name we know about but don't yet evaluate (e.g.
    /// `sin`, `mod`).
    #[error("unsupported math function: {0}")]
    UnsupportedFunction(String),
    /// Parser couldn't balance brackets / saw EOF mid-expression.
    #[error("malformed calc() expression")]
    Malformed,
}

/// Top-level: resolve a math-function call (`calc`, `min`, `max`,
/// `clamp`) given its body component-values and a context, returning
/// a final px value.
pub fn evaluate_function(
    name: &str,
    body: &[ComponentValue<'_>],
    ctx: &Context,
) -> Result<f32, EvalError> {
    let expr = match name.to_ascii_lowercase().as_str() {
        "calc" => parse_expr(body)?,
        "min" => Expr::Min(parse_arg_list(body, &Cell::new(MAX_OPERANDS))?),
        "max" => Expr::Max(parse_arg_list(body, &Cell::new(MAX_OPERANDS))?),
        "clamp" => {
            let mut args = parse_arg_list(body, &Cell::new(MAX_OPERANDS))?;
            if args.len() != 3 {
                return Err(EvalError::ClampArity(args.len()));
            }
            let high = args.pop().unwrap();
            let val = args.pop().unwrap();
            let low = args.pop().unwrap();
            Expr::Clamp(Box::new(low), Box::new(val), Box::new(high))
        },
        other => return Err(EvalError::UnsupportedFunction(other.to_string())),
    };
    evaluate(&expr, ctx)
}

/// Evaluate an [`Expr`] tree.
pub fn evaluate(expr: &Expr, ctx: &Context) -> Result<f32, EvalError> {
    match expr {
        Expr::Number(v, u) => Ok(u.to_px(*v, ctx)),
        Expr::Add(a, b) => Ok(evaluate(a, ctx)? + evaluate(b, ctx)?),
        Expr::Sub(a, b) => Ok(evaluate(a, ctx)? - evaluate(b, ctx)?),
        Expr::Mul(a, b) => Ok(evaluate(a, ctx)? * evaluate(b, ctx)?),
        Expr::Div(a, b) => {
            let denom = evaluate(b, ctx)?;
            if denom == 0.0 {
                Err(EvalError::DivByZero)
            } else {
                Ok(evaluate(a, ctx)? / denom)
            }
        },
        Expr::Min(items) => {
            let mut acc = f32::INFINITY;
            for it in items {
                let v = evaluate(it, ctx)?;
                if v < acc {
                    acc = v;
                }
            }
            Ok(acc)
        },
        Expr::Max(items) => {
            let mut acc = f32::NEG_INFINITY;
            for it in items {
                let v = evaluate(it, ctx)?;
                if v > acc {
                    acc = v;
                }
            }
            Ok(acc)
        },
        Expr::Clamp(low, val, high) => {
            let l = evaluate(low, ctx)?;
            let v = evaluate(val, ctx)?;
            let h = evaluate(high, ctx)?;
            // The low bound wins over a lower high one (CSS Values 4, 10.3);
            // `f32::clamp` panics on such bounds.
            Ok(l.max(v.min(h)))
        },
        Expr::Calc(inner) => evaluate(inner, ctx),
    }
}

// ─────────────────────────────────────────────────────────────────────
// Parser — Pratt-style precedence climbing over component values
// ─────────────────────────────────────────────────────────────────────

/// Parse the body of a `calc(...)` into an expression tree.
pub fn parse_expr(body: &[ComponentValue<'_>]) -> Result<Expr, EvalError> {
    parse_within(body, &Cell::new(MAX_OPERANDS))
}

/// How many operands an expression may have, those of the expressions within
/// it included. The tree is walked recursively and may be as deep as it has
/// operands.
const MAX_OPERANDS: usize = 4096;

/// [`parse_expr`], with `operands` left of [`MAX_OPERANDS`].
fn parse_within(body: &[ComponentValue<'_>], operands: &Cell<usize>) -> Result<Expr, EvalError> {
    let mut p = ExprParser {
        cvs: body,
        pos: 0,
        operands,
    };
    let expr = p.parse_add_sub()?;
    p.expect_end()?;
    Ok(expr)
}

/// Parse a comma-separated list of expressions (for `min`/`max`/`clamp`).
fn parse_arg_list(
    body: &[ComponentValue<'_>],
    operands: &Cell<usize>,
) -> Result<Vec<Expr>, EvalError> {
    if body.is_empty() {
        return Err(EvalError::Empty);
    }
    let mut args = Vec::new();
    for chunk in split_top_level_commas(body) {
        args.push(parse_within(chunk, operands)?);
    }
    Ok(args)
}

struct ExprParser<'a, 'i> {
    cvs: &'a [ComponentValue<'i>],
    pos: usize,
    operands: &'a Cell<usize>,
}

impl<'a, 'i> ExprParser<'a, 'i> {
    fn peek(&self) -> Option<&ComponentValue<'i>> {
        self.cvs.get(self.pos)
    }

    fn bump(&mut self) -> Option<&'a ComponentValue<'i>> {
        let r = self.cvs.get(self.pos);
        self.pos += 1;
        r
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(ComponentValue::Token(Token::Whitespace))) {
            self.pos += 1;
        }
    }

    fn expect_end(&mut self) -> Result<(), EvalError> {
        self.skip_ws();
        if self.pos < self.cvs.len() {
            Err(EvalError::Malformed)
        } else {
            Ok(())
        }
    }

    /// + / - precedence (lowest).
    fn parse_add_sub(&mut self) -> Result<Expr, EvalError> {
        self.skip_ws();
        let mut left = self.parse_mul_div()?;
        loop {
            self.skip_ws();
            let op = match self.peek() {
                Some(ComponentValue::Token(Token::Delim('+'))) => {
                    self.bump();
                    self.skip_ws();
                    Some(true)
                },
                Some(ComponentValue::Token(Token::Delim('-'))) => {
                    self.bump();
                    self.skip_ws();
                    Some(false)
                },
                _ => None,
            };
            let Some(is_add) = op else { break };
            let right = self.parse_mul_div()?;
            left = if is_add {
                Expr::Add(Box::new(left), Box::new(right))
            } else {
                Expr::Sub(Box::new(left), Box::new(right))
            };
        }
        Ok(left)
    }

    /// * / / precedence (higher).
    fn parse_mul_div(&mut self) -> Result<Expr, EvalError> {
        self.skip_ws();
        let mut left = self.parse_atom()?;
        loop {
            self.skip_ws();
            let op = match self.peek() {
                Some(ComponentValue::Token(Token::Delim('*'))) => {
                    self.bump();
                    self.skip_ws();
                    Some(true)
                },
                Some(ComponentValue::Token(Token::Delim('/'))) => {
                    self.bump();
                    self.skip_ws();
                    Some(false)
                },
                _ => None,
            };
            let Some(is_mul) = op else { break };
            let right = self.parse_atom()?;
            left = if is_mul {
                Expr::Mul(Box::new(left), Box::new(right))
            } else {
                Expr::Div(Box::new(left), Box::new(right))
            };
        }
        Ok(left)
    }

    /// Atom: number, dimension, percentage, parens, or nested
    /// calc/min/max/clamp.
    fn parse_atom(&mut self) -> Result<Expr, EvalError> {
        let left = self.operands.get().checked_sub(1);
        self.operands.set(left.ok_or(EvalError::Malformed)?);
        self.skip_ws();
        let mut cv = self.bump().ok_or(EvalError::Empty)?;
        let mut negative = false;
        while let ComponentValue::Token(Token::Delim(sign @ ('+' | '-'))) = cv {
            negative ^= *sign == '-';
            self.skip_ws();
            cv = self.bump().ok_or(EvalError::Empty)?;
        }
        let atom = self.parse_unsigned(cv)?;
        Ok(if negative {
            Expr::Sub(Box::new(Expr::Number(0.0, Unit::None)), Box::new(atom))
        } else {
            atom
        })
    }

    fn parse_unsigned(&self, cv: &ComponentValue<'i>) -> Result<Expr, EvalError> {
        match cv {
            ComponentValue::Token(Token::Number(n)) => Ok(Expr::Number(n.value as f32, Unit::None)),
            ComponentValue::Token(Token::Dimension { value, unit }) => {
                let u =
                    Unit::parse(unit).ok_or_else(|| EvalError::UnknownUnit(unit.to_string()))?;
                Ok(Expr::Number(value.value as f32, u))
            },
            ComponentValue::Token(Token::Percentage(n)) => {
                Ok(Expr::Number(n.value as f32, Unit::Percent))
            },
            ComponentValue::Parens(body) => parse_within(body, self.operands),
            ComponentValue::Function { name, body } => {
                let lower = name.to_ascii_lowercase();
                match lower.as_str() {
                    "calc" => {
                        let inner = parse_within(body, self.operands)?;
                        Ok(Expr::Calc(Box::new(inner)))
                    },
                    "min" => Ok(Expr::Min(parse_arg_list(body, self.operands)?)),
                    "max" => Ok(Expr::Max(parse_arg_list(body, self.operands)?)),
                    "clamp" => {
                        let mut args = parse_arg_list(body, self.operands)?;
                        if args.len() != 3 {
                            return Err(EvalError::ClampArity(args.len()));
                        }
                        let high = args.pop().unwrap();
                        let val = args.pop().unwrap();
                        let low = args.pop().unwrap();
                        Ok(Expr::Clamp(Box::new(low), Box::new(val), Box::new(high)))
                    },
                    _ => Err(EvalError::UnsupportedFunction(lower)),
                }
            },
            _ => Err(EvalError::UnexpectedToken),
        }
    }
}

fn split_top_level_commas<'a, 'i>(cvs: &'a [ComponentValue<'i>]) -> Vec<&'a [ComponentValue<'i>]> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, cv) in cvs.iter().enumerate() {
        if matches!(cv, ComponentValue::Token(Token::Comma)) {
            out.push(&cvs[start..i]);
            start = i + 1;
        }
    }
    out.push(&cvs[start..]);
    out
}

// ─────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[path = "_tests/calc__tests.rs"]
mod tests;
