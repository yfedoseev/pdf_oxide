//! ISO 32000-1:2008 §7.10.5.1 — a type 4 function's outputs are counted by
//! `/Range`, and a stack that does not match it is an error in the file.
//!
//! The clause, at `docs/spec/pdf.md:7264`:
//!
//! > The **Domain** and **Range** entries shall both be required. The input
//! > variables shall constitute the initial operand stack; **the items remaining
//! > on the operand stack after execution of the function shall be the output
//! > variables. It shall be an error for the number of remaining operands to
//! > differ from the number of output variables specified by Range** or for any
//! > of them to be objects other than numbers.
//!
//! So the whole remaining stack is the output, read bottom-first: a 6-in 4-out
//! DeviceN tint transform pushes C, M, Y, K in that order, and bottom-to-top is
//! `/Range` order. The evaluator was already right about that.
//!
//! What was missing is the count check. `evaluate_clamped` is handed `/Range`
//! and silently returned however many values the program happened to leave, so
//! a calculator that left scratch below its result had that scratch read as its
//! first colour components — a silent wrong colour on every type-4 path, with no
//! diagnostic.
//!
//! Two cases, and they are not the same:
//!
//! * **Too few** operands cannot be repaired. There is no value to report for
//!   the missing component, so this is the error the clause names.
//! * **Too many** is also an error in the file, but a reader that rejects the
//!   page shows nothing where every other reader shows a colour. Poppler takes
//!   the **top** `n`, which is the sound recovery: a program computes its result
//!   last, so the top of the stack is the answer and anything below it is
//!   scratch. Recovering that way turns a silent wrong colour into a right one.
//!
//! A function whose `/Range` is unknown to the caller (an empty slice here)
//! keeps the old behaviour, because there is nothing to check against.

use pdf_oxide::functions::{evaluate_type4_clamped, Program};

/// `/Range` for an *n*-out function, every component 0..1.
fn range(n: usize) -> Vec<[f64; 2]> {
    vec![[0.0, 1.0]; n]
}

const ONE_IN: &[[f64; 2]] = &[[0.0, 1.0]];

#[test]
fn test_program_leaving_exactly_range_many_values_is_unchanged() {
    // The positive control. `{ dup dup dup }` on one input leaves four copies,
    // and a 4-out /Range accepts them in stack order.
    let out = evaluate_type4_clamped(b"{ dup dup dup }", &[0.25], ONE_IN, &range(4))
        .expect("a matching stack is not an error");
    assert_eq!(out, vec![0.25, 0.25, 0.25, 0.25]);
}

#[test]
fn test_outputs_are_read_bottom_first() {
    // The order the clause implies and that a DeviceN tint transform relies on:
    // a program pushing C, M, Y, K in that order leaves them bottom-to-top, and
    // that is /Range order. Distinct values, so a reversed reader fails.
    let out = evaluate_type4_clamped(b"{ pop 0.1 0.2 0.3 0.4 }", &[0.0], ONE_IN, &range(4))
        .expect("a matching stack is not an error");
    assert_eq!(out.len(), 4);
    assert!((out[0] - 0.1).abs() < 1e-6, "first output is the deepest: {out:?}");
    assert!((out[3] - 0.4).abs() < 1e-6, "last output is the top: {out:?}");
}

#[test]
fn test_scratch_left_below_the_result_does_not_become_the_colour() {
    // The defect. `{ 0.9 0.9 exch pop ... }` style programs leave working
    // values behind; here the program leaves two scratch values and then its
    // two real outputs. With /Range naming 2 outputs, the answer is the top
    // two — 0.3 and 0.4 — not the scratch 0.1 and 0.2.
    let out = evaluate_type4_clamped(b"{ pop 0.1 0.2 0.3 0.4 }", &[0.0], ONE_IN, &range(2))
        .expect("a longer stack is recovered, not rejected");
    assert_eq!(out.len(), 2, "/Range names two outputs, so two come back");
    assert!(
        (out[0] - 0.3).abs() < 1e-6 && (out[1] - 0.4).abs() < 1e-6,
        "the top two values are the result; 0.1 and 0.2 are scratch below it. \
         Got {out:?}"
    );
}

#[test]
fn test_program_leaving_too_few_values_is_an_error() {
    // §7.10.5.1: "It shall be an error for the number of remaining operands to
    // differ from the number of output variables specified by Range." Too few
    // cannot be recovered — there is no value to report for the missing
    // component — so this is the case that must fail loudly rather than hand
    // back a short vector the caller then indexes.
    let err = evaluate_type4_clamped(b"{ pop 0.5 }", &[0.0], ONE_IN, &range(4));
    assert!(
        err.is_err(),
        "a 4-out /Range with one value left on the stack must be an error, \
         got {err:?}"
    );
}

#[test]
fn test_empty_range_leaves_the_stack_alone() {
    // The caller that does not know /Range passes an empty slice. There is
    // nothing to check against, so the old behaviour stands — this is what
    // keeps the change from turning unknown-arity callers into errors.
    let out = evaluate_type4_clamped(b"{ pop 0.1 0.2 0.3 }", &[0.0], ONE_IN, &[])
        .expect("an unknown /Range is not an error");
    assert_eq!(out.len(), 3);
}

#[test]
fn test_uncounted_evaluator_still_returns_the_whole_stack() {
    // `Program::evaluate` has no /Range to consult, so it keeps returning
    // everything. The count check belongs where the count is known.
    let prog = Program::compile(b"{ pop 0.1 0.2 0.3 }").expect("compiles");
    assert_eq!(prog.evaluate(&[0.0]).expect("evaluates").len(), 3);
}

#[test]
fn test_recovered_outputs_are_still_clamped_to_range() {
    // The two features must compose: take the top n, then clamp each to its own
    // /Range bound. A fix that returned early would skip the clamp.
    let out =
        evaluate_type4_clamped(b"{ pop 5 5 0.5 2 }", &[0.0], ONE_IN, &[[0.0, 1.0], [0.0, 1.0]])
            .expect("a longer stack is recovered");
    assert_eq!(out, vec![0.5, 1.0], "top two, then clamped: {out:?}");
}
