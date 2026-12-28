//! A global allocator that can zero memory as it is freed.
//!
//! A conversation passes through many buffers: requests, token lists,
//! activations, messages. Freeing one leaves its bytes in the process until
//! something else reuses them. A stage that promises to forget turns zeroing on
//! instead of overwriting each buffer by hand.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicBool, Ordering},
};

/// Smaller blocks hold too little of a conversation to be worth the time.
const MIN_BYTES: usize = 256;

static ZERO_FREED: AtomicBool = AtomicBool::new(false);

/// Zero every sizable block freed from now on, for the rest of the process.
/// Without effect unless [`ZeroingAllocator`] is the global allocator.
pub fn zero_freed_memory() {
    ZERO_FREED.store(true, Ordering::Relaxed);
}

/// The system allocator, zeroing freed blocks once [`zero_freed_memory`] ran.
pub struct ZeroingAllocator;

fn zeroes(size: usize) -> bool {
    size >= MIN_BYTES && ZERO_FREED.load(Ordering::Relaxed)
}

// SAFETY: every block comes from and returns to `System` with its own layout.
unsafe impl GlobalAlloc for ZeroingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract is `System`'s.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract is `System`'s.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        if zeroes(layout.size()) {
            // SAFETY: the block is live and `layout.size()` bytes long.
            unsafe { block.write_bytes(0, layout.size()) };
            // The compiler may drop writes to memory that is freed next.
            std::hint::black_box(block);
        }
        // SAFETY: the caller's contract is `System`'s.
        unsafe { System.dealloc(block, layout) }
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if !zeroes(layout.size()) {
            // SAFETY: the caller's contract is `System`'s.
            return unsafe { System.realloc(block, layout, new_size) };
        }
        // `System` may move the block and free the old one unzeroed.
        // SAFETY: `new_size` is valid for this alignment by the caller's contract.
        let new_layout = unsafe { Layout::from_size_align_unchecked(new_size, layout.align()) };
        // SAFETY: `new_size` is not zero by the caller's contract.
        let moved = unsafe { System.alloc(new_layout) };
        if !moved.is_null() {
            // SAFETY: both blocks are live, distinct and at least this long.
            unsafe { block.copy_to_nonoverlapping(moved, layout.size().min(new_size)) };
            // SAFETY: the old block is live and no longer used.
            unsafe { self.dealloc(block, layout) };
        }
        moved
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_grown_or_shrunk_block_keeps_its_contents() {
        zero_freed_memory();
        let layout = Layout::from_size_align(1024, 64).unwrap();
        // SAFETY: each block is used within its size and freed once with its layout.
        unsafe {
            let block = ZeroingAllocator.alloc(layout);
            assert!(!block.is_null());
            block.write_bytes(7, 1024);
            let grown = ZeroingAllocator.realloc(block, layout, 4096);
            assert!(!grown.is_null() && grown.addr().is_multiple_of(64));
            assert!((0..1024).all(|at| *grown.add(at) == 7));
            let layout = Layout::from_size_align(4096, 64).unwrap();
            let shrunk = ZeroingAllocator.realloc(grown, layout, 512);
            assert!((0..512).all(|at| *shrunk.add(at) == 7));
            ZeroingAllocator.dealloc(shrunk, Layout::from_size_align(512, 64).unwrap());
        }
    }
}
