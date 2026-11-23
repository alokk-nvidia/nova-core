// SPDX-License-Identifier: GPL-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

use core::num::{
    NonZero,
    NonZeroUsize, //
};

use kernel::{
    device,
    prelude::*,
    ptr::Alignment,
    sizes::SizeConstants,
    time::{
        delay::fsleep,
        Delta,
        Instant,
        Monotonic, //
    }, //
};

use crate::{
    gpu::channel::ChannelIdReservation,
    gsp::{
        cmdq::Cmdq,
        commands::FifoEngineList, //
    },
    mm::GpuMm, //
    num::FromSafeCast,
};

use super::{
    commands::send_bootload,
    fw::commands::{
        encode_vgpu_bootload,
        BootloadInfo,
        ChannelMapEntry,
        VgpuProperties, //
    },
    gsp_plugin_comm::CommBufferRegion,
    vram::{
        VgpuVramLayout,
        VgpuVramSlot,
        VgpuVramSlotPool, //
    },
    Dbdf,
    VgpuManagerInner, //
};

/// Ready limit used by `vmiopd_negotiate_cpu_gsp_version()` for the same marker.
const PLUGIN_READY_TIMEOUT: Delta = Delta::from_secs(10);

/// Per-engine channel budget reserved by the full SR-IOV plugin.
///
/// The supported GB20x path keeps firmware's non-heavy default, which uses
/// `PLUGIN_ALLOCATED_CHANNELS_PER_ENGINE` rather than the heavy-mode budget.
const PLUGIN_CHANNELS_PER_ENGINE: u32 = 3;

/// Build the typed channel mapping from the GSP FIFO engine list.
fn channel_mapping(
    fifo_engine_list: &FifoEngineList,
    chid_offset: u32,
) -> Result<KVVec<ChannelMapEntry>> {
    let mut mapping = KVVec::new();
    for &gmc_id in fifo_engine_list.gmc_ids() {
        // CAST: The mask leaves only the low 16 bits of the GMC engine ID.
        let engine_type = (gmc_id & u32::from(u16::MAX)) as u16;
        // CAST: Shifting a `u32` by 16 leaves at most 16 bits.
        let index = (gmc_id >> u16::BITS) as u16;
        mapping.push(
            ChannelMapEntry::new(engine_type, index, chid_offset),
            GFP_KERNEL,
        )?;
    }
    Ok(mapping)
}

fn wait_plugin_ready(dev: &device::Device, comm: &CommBufferRegion<'_, '_, '_>) -> Result {
    let start = Instant::<Monotonic>::now();

    loop {
        if comm.is_plugin_ready()? {
            dev_dbg!(dev, "vGPU plugin ready after {:?}\n", start.elapsed());
            return Ok(());
        }
        if start.elapsed() >= PLUGIN_READY_TIMEOUT {
            return Err(ETIMEDOUT);
        }
        fsleep(Delta::from_millis(1));
    }
}

/// Guest Function ID validated against one device's total number of VFs.
///
/// GFID 0 is reserved for the PF; VFs start at 1. Keeping the nonzero `u16`
/// preserves the PCI SR-IOV range when forming a plugin doorbell handle.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Gfid(NonZero<u16>);

impl Gfid {
    /// Validates an external GFID for a device supporting `total_vfs` VFs.
    #[expect(dead_code)]
    pub(super) fn new(gfid: u32, total_vfs: NonZero<u16>) -> Result<Self> {
        let gfid = u16::try_from(gfid).map_err(|_| EINVAL)?;
        let gfid = NonZero::new(gfid).ok_or(EINVAL)?;

        if gfid > total_vfs {
            Err(EINVAL)
        } else {
            Ok(Self(gfid))
        }
    }

    pub(super) const fn get(self) -> u16 {
        self.0.get()
    }
}

/// Resource requirements for one vGPU type.
struct VgpuType {
    vgpu_type_id: u32,
    max_instance: u32,
    fb_length: u64,
    gsp_heap_size: u64,
}

impl From<&VgpuProperties> for VgpuType {
    fn from(properties: &VgpuProperties) -> Self {
        Self {
            vgpu_type_id: properties.type_id,
            max_instance: properties.max_instance,
            fb_length: properties.fb_length,
            gsp_heap_size: properties.gsp_heap_size,
        }
    }
}

/// A vGPU instance and the resources reserved for it.
struct VgpuInstance<'pool, 'gpu> {
    gfid: Gfid,
    dbdf: Dbdf,
    vgpu_type: VgpuType,
    vm_pid: u32,
    num_plugin_channels: u32,
    comm: CommBufferRegion<'pool, 'gpu, 'gpu>,
    // Unmap the communication region before returning its slot and channel IDs.
    vram_slot: VgpuVramSlot<'pool>,
    chids: ChannelIdReservation<'gpu>,
}

impl<'gpu> VgpuInstance<'_, 'gpu> {
    #[expect(dead_code)]
    fn activate(&mut self, vgpu: &VgpuManagerInner<'gpu>) -> Result {
        let dev = vgpu.dev;
        self.bootload(dev, vgpu.cmdq, &vgpu.fifo_engine_list)?;

        Ok(())
    }

    /// Bootload the GSP vGPU plugin and wait for its BAR1 ready indication.
    fn bootload(
        &mut self,
        dev: &device::Device,
        cmdq: &Cmdq<'_>,
        fifo_engine_list: &FifoEngineList,
    ) -> Result {
        let fb = &self.vram_slot.fbmem;
        let mgmt = &self.vram_slot.mgmt_heap;
        let logs = self.comm.plugin_logs()?;

        let payload = encode_vgpu_bootload(BootloadInfo {
            dbdf: self.dbdf,
            gfid: u32::from(self.gfid.get()),
            vgpu_type: self.vgpu_type.vgpu_type_id,
            vm_pid: self.vm_pid,
            num_channels: u32::try_from(self.chids.len()).map_err(|_| EOVERFLOW)?,
            num_plugin_channels: self.num_plugin_channels,
            channel_mapping: channel_mapping(
                fifo_engine_list,
                u32::try_from(self.chids.start).map_err(|_| EOVERFLOW)?,
            )?,
            guest_fb: fb,
            plugin_heap: mgmt,
            ctrl_buffer_offset: 0,
            init_log: &logs.init,
            vgpu_log: &logs.vgpu,
            kernel_log: &logs.kernel,
        })?;

        dev_dbg!(
            dev,
            "bootload: gfid={} sending {} typed NVKV bytes\n",
            self.gfid.get(),
            payload.len() * size_of::<u64>(),
        );

        self.comm.clear_plugin_ready()?;
        send_bootload(dev, cmdq, &payload)?;

        wait_plugin_ready(dev, &self.comm)?;

        dev_dbg!(dev, "bootload: gfid={} plugin ready\n", self.gfid.get());
        Ok(())
    }
}

/// Identity and firmware profile used to allocate an instance.
pub(super) struct InstanceInfo {
    gfid: Gfid,
    dbdf: Dbdf,
    vgpu_type: VgpuType,
    vm_pid: u32,
}

#[expect(dead_code)]
impl InstanceInfo {
    pub(super) fn new(gfid: Gfid, dbdf: Dbdf, properties: &VgpuProperties, vm_pid: u32) -> Self {
        Self {
            gfid,
            dbdf,
            vgpu_type: VgpuType::from(properties),
            vm_pid,
        }
    }
}

/// Instance registry and cached VRAM pool for one physical GPU.
pub(super) struct VgpuInstances<'gpu> {
    pool: Option<Pin<KBox<VgpuInstancePool<'gpu>>>>,
}

/// Instances borrow the pool, and are destroyed before its backing allocation.
#[pin_data]
struct VgpuInstancePool<'gpu> {
    // Preserve the pool lifetime when inserting new borrowed regions into the registry.
    #[uses('pool: invariant)]
    registry: InstanceRegistry<'pool, 'gpu>,
    #[pin]
    pool: VgpuVramSlotPool,
}

impl<'gpu> VgpuInstancePool<'gpu> {
    fn new(mm: &GpuMm<'_>, layout: VgpuVramLayout) -> Result<impl PinInit<Self, Error>> {
        let pool = VgpuVramSlotPool::new(mm, layout)?;
        Ok(try_pin_init!(Self {
            pool <- pool,
            registry: InstanceRegistry {
                instances: KVec::new(),
                pool: pool.get_ref(),
            },
        }))
    }
}

#[expect(dead_code)]
impl<'gpu> VgpuInstances<'gpu> {
    pub(super) const fn new() -> Self {
        Self { pool: None }
    }

    fn create_instance(&mut self, vgpu: &VgpuManagerInner<'gpu>, info: InstanceInfo) -> Result {
        let layout = VgpuVramLayout::new(
            info.vgpu_type.vgpu_type_id,
            info.vgpu_type.max_instance,
            info.vgpu_type.fb_length,
            info.vgpu_type.gsp_heap_size,
            vgpu.vmmu_segment_size,
        )?;
        let replace = match self.pool.as_ref() {
            Some(pool) => pool.as_ref().with_project_ref(|this| {
                if this.pool.matches_layout(layout) {
                    Ok(false)
                } else if this.registry.instances.is_empty() {
                    Ok(true)
                } else {
                    Err(EBUSY)
                }
            })?,
            None => true,
        };
        if replace {
            // Release the old reservation only after all its borrowers are gone.
            self.pool = None;
            self.pool = Some(vgpu.mm.with_locked(|mm| {
                KBox::pin_init(VgpuInstancePool::new(mm, layout)?, GFP_KERNEL)
            })?);
        }
        self.pool
            .as_mut()
            .ok_or(EIO)?
            .as_mut()
            .with_project(|this| this.registry.create_instance(vgpu, info))
    }

    fn destroy_instance(&mut self, gfid: Gfid) -> Result {
        self.pool
            .as_mut()
            .ok_or(ENOENT)?
            .as_mut()
            .with_project(|this| this.registry.destroy_instance(gfid))
    }
}

/// Registry of instances borrowing one layout's pool.
struct InstanceRegistry<'pool, 'gpu> {
    instances: KVec<VgpuInstance<'pool, 'gpu>>,
    pool: &'pool VgpuVramSlotPool,
}

impl<'pool, 'gpu> InstanceRegistry<'pool, 'gpu> {
    fn alloc_vram_slot(&self) -> Result<VgpuVramSlot<'pool>> {
        let index = (0..self.pool.max_slots())
            .find(|i| !self.instances.iter().any(|inst| inst.vram_slot.index == *i))
            .ok_or(ENOSPC)?;
        self.pool.slot(index)
    }

    /// Creates and returns a [`VgpuInstance`].
    fn allocate_instance(
        &mut self,
        vgpu: &VgpuManagerInner<'gpu>,
        info: InstanceInfo,
    ) -> Result<VgpuInstance<'pool, 'gpu>> {
        let InstanceInfo {
            gfid,
            dbdf,
            vgpu_type,
            vm_pid,
        } = info;

        let instance_exists = self
            .instances
            .iter()
            .any(|instance| instance.gfid == gfid || instance.dbdf == dbdf);
        if instance_exists {
            return Err(EEXIST);
        }

        let type_id = vgpu_type.vgpu_type_id;
        let num_type_instances = self
            .instances
            .iter()
            .filter(|instance| instance.vgpu_type.vgpu_type_id == type_id)
            .count();
        if num_type_instances >= usize::from_safe_cast(vgpu_type.max_instance) {
            return Err(ENOSPC);
        }

        let channels_per_instance = vgpu
            .total_channels
            .checked_div(vgpu_type.max_instance)
            .map(usize::from_safe_cast)
            .and_then(NonZeroUsize::new)
            .ok_or(EINVAL)?;
        let chids = vgpu
            .chid_pool
            .reserve_ids(channels_per_instance, Alignment::SZ_1)?;

        let vram_slot = self.alloc_vram_slot()?;
        let comm = CommBufferRegion::new(vgpu.bar_user, vgpu.mm, &vram_slot.mgmt_heap)?;

        Ok(VgpuInstance {
            gfid,
            dbdf,
            vgpu_type,
            vm_pid,
            num_plugin_channels: PLUGIN_CHANNELS_PER_ENGINE,
            comm,
            vram_slot,
            chids,
        })
    }

    /// Remove an instance and release its channel and VRAM reservations.
    fn destroy_instance(&mut self, gfid: Gfid) -> Result {
        let instance_index = self
            .instances
            .iter()
            .position(|instance| instance.gfid == gfid)
            .ok_or(ENOENT)?;
        let instance = self.instances.remove(instance_index).map_err(|_| EIO)?;
        drop(instance);
        Ok(())
    }

    /// Allocate, register, and activate a vGPU instance.
    ///
    /// Keep the registry locked through creation or rollback so duplicate checks and
    /// type limits remain stable. MM and BAR-user locks are acquired only within
    /// individual memory operations, in that order.
    fn create_instance(&mut self, vgpu: &VgpuManagerInner<'gpu>, info: InstanceInfo) -> Result {
        // Reserve capacity before acquiring resources so registration cannot allocate.
        self.instances.reserve(1, GFP_KERNEL)?;

        let mut instance = self.allocate_instance(vgpu, info)?;
        let result = instance.activate(vgpu);

        // Register live instances, and failed ones whose resources firmware may still own.
        self.instances
            .push_within_capacity(instance)
            .map_err(|_| EIO)?;

        result
    }
}

impl VgpuManagerInner<'_> {
    #[expect(dead_code)]
    fn create_instance(&self, info: InstanceInfo) -> Result {
        self.instances.lock().create_instance(self, info)
    }
}
