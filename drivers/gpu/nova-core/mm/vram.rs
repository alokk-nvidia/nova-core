// SPDX-License-Identifier: GPL-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

//! VRAM allocation.

use core::ops::Range;

use kernel::{
    gpu::buddy::{
        AllocatedBlocks,
        GpuBuddy,
        GpuBuddyAllocFlags,
        GpuBuddyAllocMode, //
    },
    prelude::*,
    ptr::{
        Alignable,
        Alignment, //
    }, //
};

use super::PAGE_SIZE;

/// A physically contiguous VRAM allocation.
///
/// # Invariants
///
/// `range.start <= range.end`.
#[pin_data]
pub(crate) struct VramBlock {
    #[pin]
    _blocks: AllocatedBlocks,
    range: Range<u64>,
}

impl VramBlock {
    /// Creates an initializer for an exact byte range relative to the buddy allocator's base.
    ///
    /// Range and alignment validation run when the initializer executes, before reserving VRAM.
    pub(crate) fn new(
        buddy: &GpuBuddy,
        range: Range<u64>,
        align: Alignment,
    ) -> impl PinInit<Self, Error> {
        const PAGE_SIZE_ALIGN: Alignment = Alignment::new::<PAGE_SIZE>();

        let align = if align > PAGE_SIZE_ALIGN {
            align
        } else {
            PAGE_SIZE_ALIGN
        };
        let base = buddy.base_offset();
        // Preparing this initializer retains the allocator without reserving VRAM. Inverted
        // ranges use a zero size here and are rejected before the initializer can run.
        let blocks = buddy.alloc_blocks(
            GpuBuddyAllocMode::Range(range.clone()),
            range.end.saturating_sub(range.start),
            align,
            GpuBuddyAllocFlags::default(),
        );

        pin_init::pin_init_scope(move || {
            if range.start > range.end {
                return Err(EINVAL);
            }
            let start = base.checked_add(range.start).ok_or(EOVERFLOW)?;
            let end = base.checked_add(range.end).ok_or(EOVERFLOW)?;
            if start.align_down(align) != start {
                return Err(EINVAL);
            }

            Ok(try_pin_init!(Self {
                _blocks <- blocks,
                // INVARIANT: `range.start <= range.end` was checked above.
                range: start..end,
            }))
        })
    }

    /// Returns the absolute physical VRAM byte range, including the buddy allocator's base offset.
    pub(crate) const fn range(&self) -> &Range<u64> {
        &self.range
    }
}
