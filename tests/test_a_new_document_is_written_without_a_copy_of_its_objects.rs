//! Writing a new document moves each object to the file: none is copied
//! first, and a name that needs no escape is written as it stands.

use pdf_oxide::geometry::Rect;
use pdf_oxide::writer::PdfWriter;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// The allocations made to write a page of `count` text fields.
fn allocations_to_write(count: usize) -> usize {
    let mut writer = PdfWriter::new();
    let mut page = writer.add_page(612.0, 792.0);
    for i in 0..count {
        page.text_field(format!("field{i}"), Rect::new(72.0, i as f32, 100.0, 15.0));
    }
    let before = ALLOCATIONS.get();
    writer.finish().expect("write");
    ALLOCATIONS.get() - before
}

#[test]
fn test_a_field_costs_few_allocations_to_write() {
    let (few, many) = (allocations_to_write(16), allocations_to_write(144));
    let each = (many - few) / 128;
    // 64 today; a copy of the objects and an escape per name took 229.
    assert!(each <= 120, "{each} allocations to write one field");
}
