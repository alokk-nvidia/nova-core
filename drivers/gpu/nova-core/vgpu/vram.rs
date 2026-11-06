// SPDX-License-Identifier: GPL-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

//! VRAM slot allocation for vGPU instances.

use kernel::{
    prelude::*,
    ptr::{
        Alignable,
        Alignment, //
    },
    sizes::SizeConstants, //
};

use crate::mm::{
    vram::{
        VramBlock,
        VramRegion, //
    },
    GpuMm, //
};

const VRAM_SLOT_MIN_ALIGN: Alignment = Alignment::SZ_4K;

/// Describes the VRAM layout used by vGPU instances.
#[derive(PartialEq)]
pub(super) struct VgpuVramLayout {
    // Firmware ID of the vGPU type this layout was built for.
    type_id: u32,
    // Maximum number of slots with this layout.
    max_slots: u32,
    // Size of the framebuffer for a vGPU instance.
    fb_size: u64,
    // Size of heap for a vGPU instance.
    heap_size: u64,
    // Alignment of the framebuffer for vGPU instances.
    fb_align: Alignment,
}

#[expect(dead_code)]
impl VgpuVramLayout {
    pub(super) fn new(
        type_id: u32,
        max_slots: u32,
        fb_size: u64,
        heap_size: u64,
        fb_align: u64,
    ) -> Result<Self> {
        if max_slots == 0 || fb_size == 0 || heap_size == 0 {
            return Err(EINVAL);
        }

        let fb_align = usize::try_from(fb_align).map_err(|_| EINVAL)?;
        let fb_align = if fb_align == 0 {
            VRAM_SLOT_MIN_ALIGN
        } else {
            Alignment::new_checked(fb_align)
                .ok_or(EINVAL)?
                .max(VRAM_SLOT_MIN_ALIGN)
        };

        if fb_size.align_down(fb_align) != fb_size
            || heap_size.align_down(VRAM_SLOT_MIN_ALIGN) != heap_size
        {
            return Err(EINVAL);
        }

        Ok(Self {
            type_id,
            max_slots,
            fb_size,
            heap_size,
            fb_align,
        })
    }

    pub(super) fn max_slots(&self) -> u32 {
        self.max_slots
    }
}

/// A description of a VRAM slot.
///
/// All device accesses and mappings of its regions must end before dropping the slot.
#[must_use]
#[expect(dead_code)]
pub(super) struct VgpuVramSlot<'pool> {
    /// Framebuffer VRAM region.
    pub(super) fbmem: VramRegion<'pool>,
    /// Management heap VRAM region.
    pub(super) mgmt_heap: VramRegion<'pool>,
    /// Index of this slot.
    pub(super) index: u32,
}

/// A pool of VRAM slots, split according to a [`VgpuVramLayout`].
#[pin_data]
pub(super) struct VgpuVramSlotPool {
    #[pin]
    backing: VramBlock,
    layout: VgpuVramLayout,
    fb_region_size: u64,
}

#[expect(dead_code)]
impl VgpuVramSlotPool {
    /// Reserve the VRAM for all possible slots of `layout`, and returns a [`VgpuVramSlotPool`] that
    /// can provide these slots.
    pub(super) fn new(mm: &GpuMm<'_>, layout: VgpuVramLayout) -> impl PinInit<Self, Error> {
        let max_slots = u64::from(layout.max_slots);
        // Keep guest VRAM slots contiguous so each starts at `fb_align`;
        // interleaving page-aligned heaps could misalign later slots.
        let sizes = layout
            .fb_size
            .checked_mul(max_slots)
            .zip(layout.heap_size.checked_mul(max_slots))
            .and_then(|(fb, heap)| fb.checked_add(heap).map(|total| (fb, total)));

        // Retain the allocator without borrowing `mm` or reserving VRAM. Overflow uses an empty
        // placeholder; the initializer reports the error before attempting the allocation.
        let pool_size = sizes.map_or(0, |(_, total)| total);
        let backing = mm.alloc_vram_range(0..pool_size, VRAM_SLOT_MIN_ALIGN);
        pin_init::pin_init_scope(move || {
            let (fb_region_size, _) = sizes.ok_or(EINVAL)?;
            let fb_align = layout.fb_align;

            Ok(try_pin_init!(Self {
                backing <- backing,
                layout,
                fb_region_size,
                _: {
                    let start = backing.range().start;
                    if start.align_down(fb_align) != start {
                        Err::<(), Error>(EINVAL)?;
                    }
                },
            }))
        })
    }

    pub(super) fn max_slots(&self) -> u32 {
        self.layout.max_slots()
    }

    /// Returns `true` if `layout` is identical to the layout used by this pool.
    pub(super) fn matches_layout(&self, layout: &VgpuVramLayout) -> bool {
        &self.layout == layout
    }

    /// Returns the VRAM slot corresponding to `index`, or `EINVAL` if `index` is not a valid slot
    /// index for the pool's layout.
    pub(super) fn slot(&self, index: u32) -> Result<VgpuVramSlot<'_>> {
        if index >= self.layout.max_slots {
            return Err(EINVAL);
        }

        let fb_size = self.layout.fb_size;
        let fb_offset = fb_size.checked_mul(index.into()).ok_or(EINVAL)?;
        let fb_end = fb_offset.checked_add(fb_size).ok_or(EINVAL)?;

        let heap_size = self.layout.heap_size;
        let heap_slot_offset = heap_size.checked_mul(index.into()).ok_or(EINVAL)?;
        let heap_offset = self
            .fb_region_size
            .checked_add(heap_slot_offset)
            .ok_or(EINVAL)?;
        let heap_end = heap_offset.checked_add(heap_size).ok_or(EINVAL)?;

        let fbmem = self.backing.region(fb_offset..fb_end)?;
        let mgmt_heap = self.backing.region(heap_offset..heap_end)?;

        Ok(VgpuVramSlot {
            fbmem,
            mgmt_heap,
            index,
        })
    }
}
