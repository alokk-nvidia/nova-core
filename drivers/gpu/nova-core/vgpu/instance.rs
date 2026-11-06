// SPDX-License-Identifier: GPL-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

use core::num::{
    NonZero,
    NonZeroUsize, //
};

use kernel::{
    device,
    io::poll::read_poll_timeout,
    prelude::*,
    ptr::Alignment,
    sizes::SizeConstants,
    time::{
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
    commands::{
        free_ceutils,
        negotiate_plugin_version,
        reset_plugin,
        send_bootload,
        send_cleanup,
        send_plugin_config,
        send_shutdown,
        set_plugin_bme,
        BootloadError,
        CeUtilsAllocError, //
    },
    fw::commands::{
        encode_plugin_config_params,
        encode_vgpu_bootload,
        BootloadInfo,
        ChannelMapEntry,
        VgpuProperties, //
    },
    gsp_plugin_comm::CommBufferRegion,
    gsp_plugin_rpc::PluginRpc,
    scrubber::CeUtils,
    vram::{
        VgpuVramLayout,
        VgpuVramSlot,
        VgpuVramSlotPool, //
    },
    Dbdf,
    VgpuManager,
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

fn wait_plugin_ready(dev: &device::Device, comm: &CommBufferRegion<'_, '_>) -> Result {
    let start = Instant::<Monotonic>::now();

    read_poll_timeout(
        || comm.is_plugin_ready(),
        |ready| *ready,
        Delta::from_millis(1),
        PLUGIN_READY_TIMEOUT,
    )?;

    dev_dbg!(dev, "vGPU plugin ready after {:?}\n", start.elapsed());
    Ok(())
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
struct VgpuInstance<'block, 'res> {
    gfid: Gfid,
    dbdf: Dbdf,
    vgpu_type: VgpuType,
    vm_pid: u32,
    num_plugin_channels: u32,
    plugin_rpc: PluginRpc<'block, 'res>,
    // Unmap the communication region before returning its slot and channel IDs.
    vram_slot: VgpuVramSlot<'block>,
    chids: ChannelIdReservation<'res>,
    ceutils: Option<CeUtils>,
    active: bool,
    needs_teardown: bool,
    /// An uncertain or failed operation retains resources until device removal.
    failure: Option<Error>,
}

impl<'res> VgpuInstance<'_, 'res> {
    fn initialize(&mut self, vgpu: &VgpuManagerInner<'res>) -> Result {
        let ceutils_chid =
            u32::try_from(self.chids.end.checked_sub(1).ok_or(EINVAL)?).map_err(|_| EOVERFLOW)?;
        let ceutils = match CeUtils::allocate(vgpu.dev, vgpu.cmdq, self.gfid, ceutils_chid) {
            Ok(ceutils) => ceutils,
            Err(CeUtilsAllocError::NotOwned(error)) => return Err(error),
            Err(CeUtilsAllocError::MayOwn(error)) => {
                self.failure = Some(error);
                dev_err!(vgpu.dev, "CeUtils allocation failed: {:?}\n", error);
                return Err(error);
            }
        };

        let result = ceutils.scrub_guest_fb(
            vgpu.dev,
            vgpu.cmdq,
            vgpu.bar_user,
            vgpu.mm,
            &self.vram_slot.fbmem,
        );
        self.ceutils = Some(ceutils);
        if let Err(error) = result {
            // A failed wait does not establish that the submitted scrub has stopped.
            self.failure = Some(error);
        }
        result
    }

    fn activate(&mut self, vgpu: &VgpuManagerInner<'res>) -> Result {
        let dev = vgpu.dev;
        self.bootload(dev, vgpu.cmdq, vgpu.fifo_engine_list)?;
        self.plugin_rpc.init_rpc()?;
        negotiate_plugin_version(dev, &mut self.plugin_rpc)?;
        self.configure_plugin(dev)?;
        set_plugin_bme(dev, &mut self.plugin_rpc, true)?;

        self.active = true;
        Ok(())
    }

    /// Tear down once, retaining all remaining resources if an operation fails.
    fn teardown(&mut self, vgpu: &VgpuManagerInner<'res>) -> Result {
        if let Some(error) = self.failure {
            return Err(error);
        }
        let result = (|| {
            self.shutdown(vgpu.dev, vgpu.cmdq)?;
            if let Some(ceutils) = self.ceutils.as_ref() {
                ceutils.scrub_guest_fb(
                    vgpu.dev,
                    vgpu.cmdq,
                    vgpu.bar_user,
                    vgpu.mm,
                    &self.vram_slot.fbmem,
                )?;
                free_ceutils(vgpu.dev, vgpu.cmdq, self.gfid)?;
                self.ceutils = None;
            }
            if self.needs_teardown {
                send_cleanup(vgpu.dev, vgpu.cmdq, self.gfid)?;
                self.needs_teardown = false;
            }
            self.plugin_rpc.unmap()
        })();
        if let Err(error) = result {
            self.failure = Some(error);
        }
        result
    }

    /// Returns the channel count available to the vGPU, excluding the CeUtils ID.
    fn guest_channel_count(&self) -> Result<u32> {
        let count = self.chids.len().checked_sub(1).ok_or(EINVAL)?;
        u32::try_from(count).map_err(|_| EOVERFLOW)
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
        let logs = self.plugin_rpc.comm().plugin_logs()?;

        let payload = encode_vgpu_bootload(BootloadInfo {
            dbdf: self.dbdf,
            gfid: u32::from(self.gfid.get()),
            vgpu_type: self.vgpu_type.vgpu_type_id,
            vm_pid: self.vm_pid,
            num_channels: self.guest_channel_count()?,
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

        self.plugin_rpc.comm().clear_plugin_ready()?;
        let result = send_bootload(dev, cmdq, &payload);
        self.needs_teardown = !matches!(&result, Err(BootloadError::NotOwned(_)));
        result.map_err(BootloadError::into_error)?;

        wait_plugin_ready(dev, self.plugin_rpc.comm())?;

        dev_dbg!(dev, "bootload: gfid={} plugin ready\n", self.gfid.get());
        Ok(())
    }

    fn configure_plugin(&mut self, dev: &device::Device) -> Result {
        let config = encode_plugin_config_params(
            [0; 16],
            self.dbdf,
            self.vgpu_type.vgpu_type_id,
            self.vm_pid,
            self.guest_channel_count()?,
            self.num_plugin_channels,
        )?;

        send_plugin_config(dev, &mut self.plugin_rpc, &config)
    }

    /// Stop the plugin when firmware may own instance resources.
    fn shutdown(&mut self, dev: &device::Device, cmdq: &Cmdq<'_>) -> Result {
        if self.needs_teardown {
            send_shutdown(dev, cmdq, self.gfid)?;
            dev_dbg!(dev, "shutdown: gfid={} stopped\n", self.gfid.get());
        }
        self.active = false;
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
pub(super) struct VgpuInstances<'a> {
    pool: Option<Pin<KBox<VgpuInstancePool<'a>>>>,
}

/// Instances borrow the pool, and are destroyed before its backing allocation.
#[pin_data]
struct VgpuInstancePool<'a> {
    // Preserve the pool lifetime when inserting new borrowed regions into the registry.
    #[uses('pool: invariant)]
    registry: InstanceRegistry<'pool, 'a>,
    #[pin]
    pool: VgpuVramSlotPool,
}

impl<'a> VgpuInstancePool<'a> {
    fn new(mm: &GpuMm<'_>, layout: VgpuVramLayout) -> impl PinInit<Self, Error> {
        let pool = VgpuVramSlotPool::new(mm, layout);
        try_pin_init!(Self {
            pool <- pool,
            registry: InstanceRegistry {
                instances: KVec::new(),
                pool: pool.get_ref(),
            },
        })
    }
}

impl<'a> VgpuInstances<'a> {
    pub(super) const fn new() -> Self {
        Self { pool: None }
    }

    fn create_instance(&mut self, vgpu: &VgpuManagerInner<'a>, info: InstanceInfo) -> Result {
        let layout = VgpuVramLayout::new(
            info.vgpu_type.vgpu_type_id,
            info.vgpu_type.max_instance,
            info.vgpu_type.fb_length,
            info.vgpu_type.gsp_heap_size,
            vgpu.vmmu_segment_size,
        )?;
        let replace = match self.pool.as_ref() {
            Some(pool) => pool.as_ref().with_project_ref(|this| {
                if this.pool.matches_layout(&layout) {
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
            self.pool =
                Some(vgpu.mm.with_locked(|mm| {
                    KBox::pin_init(VgpuInstancePool::new(mm, layout), GFP_KERNEL)
                })?);
        }
        self.pool
            .as_mut()
            .ok_or(EIO)?
            .as_mut()
            .with_project(|this| this.registry.create_instance(vgpu, info))
    }

    fn destroy_instance(&mut self, vgpu: &VgpuManagerInner<'a>, gfid: Gfid) -> Result {
        self.pool
            .as_mut()
            .ok_or(ENOENT)?
            .as_mut()
            .with_project(|this| this.registry.destroy_instance(vgpu, gfid))
    }

    fn reset_instance(&mut self, vgpu: &VgpuManagerInner<'a>, gfid: Gfid) -> Result {
        self.pool
            .as_mut()
            .ok_or(ENOENT)?
            .as_mut()
            .with_project(|this| this.registry.reset_instance(vgpu, gfid))
    }

    pub(super) fn release_all(&mut self, vgpu: &VgpuManagerInner<'a>) {
        if let Some(pool) = self.pool.as_mut() {
            pool.as_mut()
                .with_project(|this| this.registry.release_all(vgpu));
        }
    }
}

/// Registry of instances borrowing one layout's pool.
struct InstanceRegistry<'pool, 'res> {
    instances: KVec<VgpuInstance<'pool, 'res>>,
    pool: &'pool VgpuVramSlotPool,
}

impl<'pool, 'res> InstanceRegistry<'pool, 'res> {
    fn alloc_vram_slot(&self) -> Result<VgpuVramSlot<'pool>> {
        let index = (0..self.pool.max_slots())
            .find(|i| !self.instances.iter().any(|inst| inst.vram_slot.index == *i))
            .ok_or(ENOSPC)?;
        self.pool.slot(index)
    }

    /// Creates and returns a [`VgpuInstance`].
    fn allocate_instance(
        &mut self,
        vgpu: &VgpuManagerInner<'res>,
        info: InstanceInfo,
    ) -> Result<VgpuInstance<'pool, 'res>> {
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
        if channels_per_instance <= cv!(1) {
            return Err(EINVAL);
        }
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
            plugin_rpc: PluginRpc::new(comm, vgpu.bar, gfid),
            vram_slot,
            chids,
            ceutils: None,
            active: false,
            needs_teardown: false,
            failure: None,
        })
    }

    /// Remove an instance only after firmware and mapping teardown have succeeded.
    fn destroy_instance(&mut self, vgpu: &VgpuManagerInner<'res>, gfid: Gfid) -> Result {
        let instance_index = self
            .instances
            .iter()
            .position(|instance| instance.gfid == gfid)
            .ok_or(ENOENT)?;
        let instance = self.instances.get_mut(instance_index).ok_or(EIO)?;
        instance.teardown(vgpu)?;

        let instance = self.instances.remove(instance_index).map_err(|_| EIO)?;
        drop(instance);
        Ok(())
    }

    /// Release the registry while the manager's MM and firmware dependencies remain available.
    pub(super) fn release_all(&mut self, vgpu: &VgpuManagerInner<'res>) {
        for instance in &mut self.instances {
            // Failed operations retain their resources until this final device removal.
            // Do not resubmit commands whose firmware outcome was uncertain.
            if instance.failure.is_none() {
                if let Err(error) = instance.teardown(vgpu) {
                    dev_err!(
                        vgpu.dev,
                        "vGPU teardown failed for gfid={}: {:?}\n",
                        instance.gfid.get(),
                        error,
                    );
                    if error == ETIMEDOUT {
                        return;
                    }
                }
            }
        }
        self.instances.clear();
    }

    /// Allocate, register, and activate a vGPU instance.
    ///
    /// Keep the registry locked through creation or rollback so duplicate checks and
    /// type limits remain stable. MM and BAR-user locks are acquired only within
    /// individual memory operations, in that order.
    fn create_instance(&mut self, vgpu: &VgpuManagerInner<'res>, info: InstanceInfo) -> Result {
        // Reserve capacity before acquiring resources so registration cannot allocate.
        self.instances.reserve(1, GFP_KERNEL)?;

        let mut instance = self.allocate_instance(vgpu, info)?;
        let result = instance
            .initialize(vgpu)
            .and_then(|()| instance.activate(vgpu));

        if result.is_err() {
            match instance.teardown(vgpu) {
                // Firmware owns nothing anymore; drop the instance to release its resources.
                Ok(()) => return result,
                Err(error) => dev_err!(
                    vgpu.dev,
                    "vGPU creation could not release gfid={}: {:?}; resources retained\n",
                    instance.gfid.get(),
                    error,
                ),
            }
        }

        // Register live instances, and failed ones whose resources firmware may still own.
        self.instances
            .push_within_capacity(instance)
            .map_err(|_| EIO)?;

        result
    }

    fn reset_instance(&mut self, vgpu: &VgpuManagerInner<'res>, gfid: Gfid) -> Result {
        let instance = self
            .instances
            .iter_mut()
            .find(|instance| instance.gfid == gfid)
            .ok_or(ENOENT)?;
        if instance.failure.is_some() || !instance.active {
            return Err(EBUSY);
        }

        let result = (|| {
            reset_plugin(vgpu.dev, &mut instance.plugin_rpc)?;
            instance.ceutils.as_ref().ok_or(EINVAL)?.scrub_guest_fb(
                vgpu.dev,
                vgpu.cmdq,
                vgpu.bar_user,
                vgpu.mm,
                &instance.vram_slot.fbmem,
            )
        })();
        if let Err(error) = result {
            instance.failure = Some(error);
            instance.active = false;
        }
        result
    }
}

impl VgpuManager<'_> {
    /// Allocate, register, and activate a vGPU instance.
    pub(super) fn create_instance(&self, info: InstanceInfo) -> Result {
        self.with_inner(|inner| inner.create_instance(info))
    }

    pub(super) fn close_instance(&self, gfid: Gfid) -> Result {
        self.with_inner(|inner| inner.close_instance(gfid))
    }

    pub(super) fn reset_instance(&self, gfid: Gfid) -> Result {
        self.with_inner(|inner| inner.reset_instance(gfid))
    }
}

impl VgpuManagerInner<'_> {
    fn create_instance(&self, info: InstanceInfo) -> Result {
        self.instances.lock().create_instance(self, info)
    }

    fn close_instance(&self, gfid: Gfid) -> Result {
        self.instances.lock().destroy_instance(self, gfid)
    }

    fn reset_instance(&self, gfid: Gfid) -> Result {
        self.instances.lock().reset_instance(self, gfid)
    }
}
