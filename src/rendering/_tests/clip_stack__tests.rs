use super::super::page_buffers::PageBuffersScope;
use super::*;
use tiny_skia::{PathBuilder, Rect};

const SIDE: (u32, u32) = (8, 8);

fn rect(x: f32, y: f32, width: f32, height: f32) -> Path {
    PathBuilder::from_rect(Rect::from_xywh(x, y, width, height).unwrap())
}

fn narrow(clips: &mut ClipStack, path: &Path) {
    clips.narrow(path, FillRule::Winding, Transform::identity(), SIDE, product_rounded);
}

/// The pixels of a mask of `SIDE` that show what is painted, all of them wholly.
fn shown(mask: &Mask) -> Vec<(usize, usize)> {
    let marked = mask
        .data()
        .iter()
        .enumerate()
        .filter(|(_, &level)| level > 0);
    let marked = marked.map(|(at, &level)| {
        assert_eq!(level, 255);
        (at % 8, at / 8)
    });
    marked.collect()
}

/// A mask no state has any more is the next one and shows nothing of the last clip; that
/// of a saved state stays as it is.
#[test]
fn test_a_mask_no_state_has_is_used_for_the_next_clip() {
    let _page = PageBuffersScope::begin();
    let mut clips = ClipStack::new(None);
    narrow(&mut clips, &rect(0.0, 0.0, 8.0, 2.0));
    let outer = clips.current().unwrap().data().as_ptr();
    clips.save();
    narrow(&mut clips, &rect(1.0, 1.0, 1.0, 5.0));
    let inner = clips.current().unwrap().data().as_ptr();
    assert_ne!(outer, inner);
    assert_eq!(shown(clips.mask().unwrap()), [(1, 1)]);
    assert!(clips.restore());
    let first_rows: Vec<_> = (0..16).map(|at| (at % 8, at / 8)).collect();
    assert_eq!(shown(clips.mask().unwrap()), first_rows);

    narrow(&mut clips, &rect(6.0, 0.0, 1.0, 1.0));
    assert_eq!(clips.current().unwrap().data().as_ptr(), inner);
    assert_eq!(shown(clips.mask().unwrap()), [(6, 0)]);
    assert!(!clips.restore());
}

/// The masks of a stack that ends are given back, one that someone else has is not.
#[test]
fn test_a_mask_someone_else_has_is_not_used_again() {
    let _page = PageBuffersScope::begin();
    let mut clips = ClipStack::new(None);
    narrow(&mut clips, &rect(0.0, 0.0, 2.0, 1.0));
    let held = Arc::clone(clips.current().unwrap());
    narrow(&mut clips, &rect(1.0, 0.0, 2.0, 1.0));
    assert_eq!(shown(&held), [(0, 0), (1, 0)]);
    assert_eq!(shown(clips.mask().unwrap()), [(1, 0)]);
    let last = clips.current().unwrap().data().as_ptr();
    clips.save();
    drop(clips);
    let next = clear_mask(8, 8).unwrap();
    assert_eq!((next.data().as_ptr(), next.data()), (last, &[0; 64][..]));
}

/// Text narrows the clip to its glyphs within it; text that leaves no mark does not.
#[test]
fn test_a_clip_is_narrowed_to_text_that_has_outlines() {
    let mut clips = ClipStack::new(None);
    clips.narrow_to_text(Pixmap::new(8, 8).unwrap(), (0.0, 8.0), 1);
    assert!(clips.current().is_none());
    for (pixels, expected) in [
        ([(3, 3), (4, 3), (4, 4)], vec![(3, 3), (4, 3), (4, 4)]),
        ([(2, 3), (4, 3), (4, 4)], vec![(4, 3), (4, 4)]),
    ] {
        let mut glyphs = Pixmap::new(8, 8).unwrap();
        for (x, y) in pixels {
            glyphs.data_mut()[(y * 8 + x) * 4 + 3] = 255;
        }
        clips.narrow_to_text(glyphs, (3.0, 5.0), 1);
        assert_eq!(shown(clips.mask().unwrap()), expected);
    }
}

/// Text clips of states nested past the depth that masks are kept for show nothing, and
/// are reported once.
#[test]
fn test_text_clips_nested_too_deep_show_nothing() {
    crate::extractors::warnings::drain_global_warnings();
    let mut clips = ClipStack::new(None);
    for _ in 0..2 {
        let mut glyphs = Pixmap::new(8, 8).unwrap();
        glyphs.data_mut()[3] = 255;
        clips.narrow_to_text(glyphs, (0.0, 1.0), 1_000_000_000);
        assert_eq!(clips.mask().unwrap().data(), [0; 64]);
    }
    assert_eq!(crate::extractors::warnings::drain_global_warnings().len(), 1);
}
