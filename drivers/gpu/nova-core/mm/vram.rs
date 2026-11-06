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

/// Rebases the nonempty range `rel`, relative to the start of `base`, onto `base`.
///
/// Returns `EINVAL` if `rel` is empty or does not fit within `base`.
fn rebase(base: &Range<u64>, rel: Range<u64>) -> Result<Range<u64>> {
    let start = base.start.checked_add(rel.start).ok_or(EINVAL)?;
    let end = base.start.checked_add(rel.end).ok_or(EINVAL)?;

    // Check that the rebased range on not empty and fits within `base`.
    if start >= end || end > base.end {
        return Err(EINVAL);
    }

    Ok(start..end)
}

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

    /// Creates a byte range relative to this allocation, borrowing its backing storage.
    pub(crate) fn region(&self, range: Range<u64>) -> Result<VramRegion<'_>> {
        Ok(VramRegion {
            backing: self,
            // INVARIANT: `rebase` returns a nonempty range.
            range: rebase(&self.range, range)?,
        })
    }
}

/// A byte range borrowing its backing VRAM allocation.
///
/// # Invariants
///
/// `range.start < range.end`, and `range` lies within the range of `backing`.
#[derive(Clone)]
pub(crate) struct VramRegion<'a> {
    backing: &'a VramBlock,
    range: Range<u64>,
}

#[expect(dead_code)]
impl VramRegion<'_> {
    /// Returns the range covered by this region.
    pub(crate) const fn range(&self) -> &Range<u64> {
        &self.range
    }

    /// Returns the length of this region in bytes.
    pub(crate) const fn len(&self) -> u64 {
        self.range.end - self.range.start
    }

    /// Creates a nonempty subregion relative to this view's start.
    pub(crate) fn subregion(&self, range: Range<u64>) -> Result<Self> {
        Ok(Self {
            backing: self.backing,
            // INVARIANT: `rebase` returns a nonempty range.
            range: rebase(&self.range, range)?,
        })
    }
}
