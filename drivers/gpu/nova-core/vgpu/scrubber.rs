// SPDX-License-Identifier: GPL-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

//! Per-VM CeUtils guest VRAM scrubbing.

use kernel::{
    device,
    io::{
        io_read,
        Mmio, //
    },
    prelude::*,
    time::{
        delay::fsleep,
        Delta,
        Instant,
        Monotonic, //
    }, //
};

use crate::{
    gsp::cmdq::Cmdq,
    mm::{
        bar_user::BarUser,
        vmm::MapPagesError,
        vram::VramRegion,
        GpuMm,
        Pfn,
        VramAddress, //
    },
    vgpu::instance::Gfid, //
};

use super::commands::{
    self,
    CeUtilsAllocError,
    CeUtilsScrubError, //
};

// Semaphore layout from OpenRM `channel_utils.h`.
const NV_CEUTILS_SEMA_PAGE_MAGIC: u32 = 0xce5e_5ea0;

#[repr(C)]
struct CeUtilsSemaphoreHeader {
    magic: u32,
    payload: u32,
}

static_assert!(size_of::<CeUtilsSemaphoreHeader>() == 8);

const SCRUB_REQUEST_SIZE: u64 = 4 * 1024 * 1024 * 1024;

// Host timeout policy; not a firmware ABI value.
const SCRUB_TIMEOUT: Delta = Delta::from_secs(5);

/// A firmware-owned per-VM CeUtils allocation.
///
/// Submitted scrubs must complete before releasing this allocation or its VRAM.
pub(super) struct CeUtils {
    gfid: Gfid,
    semaphore_address: u64,
}

impl CeUtils {
    pub(super) fn allocate(
        dev: &device::Device<device::Bound>,
        cmdq: &Cmdq<'_>,
        gfid: Gfid,
        chid: u32,
    ) -> core::result::Result<Self, CeUtilsAllocError> {
        let semaphore_address = commands::alloc_ceutils(dev, cmdq, gfid, chid)?;
        Ok(Self {
            gfid,
            semaphore_address,
        })
    }

    /// Scrub the complete guest VRAM and wait for semaphore completion.
    pub(super) fn scrub_guest_fb(
        &self,
        dev: &device::Device<device::Bound>,
        cmdq: &Cmdq<'_>,
        bar_user: &BarUser<'_>,
        mm: &GpuMm<'_>,
        fb: &VramRegion<'_>,
    ) -> Result<(), CeUtilsScrubError> {
        // Set up the completion check before any scrub can be in flight.
        let pfn = Pfn::from(VramAddress::from_raw(self.semaphore_address));
        let semaphore_map = bar_user
            .map_with_error_stage(mm, &[pfn], false)
            .map_err(|error| match error {
                MapPagesError::PrepareFailed(error) => CeUtilsScrubError::SafeToRelease(error),
                MapPagesError::ExecuteFailed(error) => CeUtilsScrubError::MustRetain(error),
            })?;

        let result = (|| {
            let semaphore = semaphore_map
                .view::<CeUtilsSemaphoreHeader>(0)
                .map_err(CeUtilsScrubError::SafeToRelease)?;

            let magic = io_read!(semaphore, .magic);
            if magic != NV_CEUTILS_SEMA_PAGE_MAGIC {
                dev_warn!(
                    dev,
                    "bad CeUtils semaphore magic {:#x}, expected {:#x}\n",
                    magic,
                    NV_CEUTILS_SEMA_PAGE_MAGIC,
                );
                return Err(CeUtilsScrubError::SafeToRelease(EIO));
            }

            let mut offset = fb.range().start;
            let end = fb.range().end;
            while offset < end {
                let size = core::cmp::min(SCRUB_REQUEST_SIZE, end - offset);
                let work_id = commands::submit_ceutils_scrub(dev, cmdq, self.gfid, offset, size)?;
                wait_scrub_complete(dev, semaphore, work_id)
                    .map_err(CeUtilsScrubError::MustRetain)?;
                offset = offset
                    .checked_add(size)
                    .ok_or(CeUtilsScrubError::SafeToRelease(EOVERFLOW))?;
            }
            Ok(())
        })();

        let cleanup = semaphore_map.release(mm);
        match (result, cleanup) {
            (result, Ok(())) => result,
            (Ok(()), Err(error)) => Err(CeUtilsScrubError::MustRetain(error)),
            (Err(error), Err(cleanup_error)) => {
                let error = Error::from(error);
                dev_err!(
                    dev,
                    "failed to release semaphore BAR1 mapping after error {:?}: {:?}\n",
                    error,
                    cleanup_error,
                );
                Err(CeUtilsScrubError::MustRetain(error))
            }
        }
    }
}

/// Wait for a submitted scrub using an already mapped CeUtils semaphore.
fn wait_scrub_complete(
    dev: &device::Device<device::Bound>,
    semaphore: Mmio<'_, CeUtilsSemaphoreHeader>,
    work_id: u32,
) -> Result {
    let start = Instant::<Monotonic>::now();
    loop {
        let value = io_read!(semaphore, .payload);
        if value.wrapping_sub(work_id) < 0x8000_0000 {
            dev_dbg!(
                dev,
                "scrub completed after {:?}: semaphore={:#x}, target={:#x}\n",
                start.elapsed(),
                value,
                work_id,
            );
            return Ok(());
        }

        if start.elapsed() >= SCRUB_TIMEOUT {
            dev_warn!(
                dev,
                "scrub timed out: semaphore={:#x}, target={:#x}\n",
                value,
                work_id,
            );
            return Err(ETIMEDOUT);
        }
        fsleep(Delta::from_millis(1));
    }
}
