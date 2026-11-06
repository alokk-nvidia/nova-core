// SPDX-License-Identifier: GPL-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

use core::num::{
    NonZero,
    NonZeroUsize, //
};

use kernel::{
    device,
    io::poll::read_poll_timeout,
    new_mutex,
    num::casts::FromSafeCast,
    prelude::*,
    ptr::Alignment,
    sizes::SizeConstants,
    sync::{
        Arc,
        Mutex, //
    },
    time::{
        Delta,
        Instant,
        Monotonic, //
    },
    types::ScopeGuard, //
};

use crate::{
    gpu::channel::ChannelIdReservation,
    gsp::{
        cmdq::Cmdq,
        commands::FifoEngineList, //
    },
    mm::GpuMm, //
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
        CeUtilsAllocError,
        CeUtilsScrubError, //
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
        match result {
            Ok(()) => Ok(()),
            Err(CeUtilsScrubError::SafeToRelease(error)) => Err(error),
            Err(CeUtilsScrubError::MustRetain(error)) => {
                self.failure = Some(error);
                Err(error)
            }
        }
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
                // Scrub on teardown if the plugin may have used the framebuffer.
                if self.needs_teardown {
                    ceutils.scrub_guest_fb(
                        vgpu.dev,
                        vgpu.cmdq,
                        vgpu.bar_user,
                        vgpu.mm,
                        &self.vram_slot.fbmem,
                    )?;
                }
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

    fn reset(&mut self, vgpu: &VgpuManagerInner<'res>) -> Result {
        if self.failure.is_some() || !self.active {
            return Err(EBUSY);
        }

        let result = (|| {
            reset_plugin(vgpu.dev, &mut self.plugin_rpc)?;
            self.ceutils.as_ref().ok_or(EINVAL)?.scrub_guest_fb(
                vgpu.dev,
                vgpu.cmdq,
                vgpu.bar_user,
                vgpu.mm,
                &self.vram_slot.fbmem,
            )?;
            Ok(())
        })();
        if let Err(error) = result {
            self.failure = Some(error);
            self.active = false;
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
            channel_mapping: &channel_mapping(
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

/// Cached VRAM pool and count of lifecycle calls using it on one physical GPU.
pub(super) struct VgpuInstances<'a> {
    pool: Option<Arc<VgpuInstancePool<'a>>>,
    in_flight: usize,
}

/// Instances borrow the pool, and are destroyed before its backing allocation.
#[pin_data]
struct VgpuInstancePool<'a> {
    #[pin]
    #[uses('pool: invariant)]
    registry: Mutex<InstanceRegistry<'pool, 'a>>,
    #[pin]
    pool: VgpuVramSlotPool,
}

impl<'a> VgpuInstancePool<'a> {
    fn new(mm: &GpuMm<'_>, layout: VgpuVramLayout) -> impl PinInit<Self, Error> {
        let pool = VgpuVramSlotPool::new(mm, layout);
        try_pin_init!(Self {
            pool <- pool,
            registry <- new_mutex!(
                InstanceRegistry {
                    instances: KVec::new(),
                    pool: pool.get_ref(),
                },
                "nova-core::vgpu-registry",
            ),
        })
    }

    fn with_registry_ref<R>(
        this: &Arc<Self>,
        f: impl for<'pool> FnOnce(&Mutex<InstanceRegistry<'pool, 'a>>) -> R,
    ) -> R {
        // SAFETY: The allocation owned by a kernel `Arc` is always pinned.
        let this = unsafe { Pin::new_unchecked(&**this) };
        this.with_project_ref(|this| f(this.registry.get_ref()))
    }
}

impl<'a> VgpuInstances<'a> {
    pub(super) const fn new() -> Self {
        Self {
            pool: None,
            in_flight: 0,
        }
    }

    fn select_pool(&mut self, vgpu: &VgpuManagerInner<'a>, layout: VgpuVramLayout) -> Result {
        if let Some(pool) = self.pool.as_ref() {
            if pool.pool.matches_layout(&layout) {
                return Ok(());
            }
            if self.in_flight != 0
                || VgpuInstancePool::with_registry_ref(pool, |registry| {
                    !registry.lock().instances.is_empty()
                })
            {
                return Err(EBUSY);
            }
        }

        // Release the old fixed-range reservation before allocating a different layout.
        self.pool = None;
        self.pool = Some(Arc::pin_init(
            VgpuInstancePool::new(vgpu.mm, layout),
            GFP_KERNEL,
        )?);
        Ok(())
    }
}

/// Resources claimed under the registry lock before beginning hardware setup.
struct ReservedInstance<'pool, 'res> {
    info: InstanceInfo,
    vram_slot: VgpuVramSlot<'pool>,
    chids: ChannelIdReservation<'res>,
}

impl<'pool, 'res> ReservedInstance<'pool, 'res> {
    fn map(self, vgpu: &VgpuManagerInner<'res>) -> Result<VgpuInstance<'pool, 'res>> {
        let Self {
            info,
            vram_slot,
            chids,
        } = self;
        let comm = CommBufferRegion::new(vgpu.bar_user, vgpu.mm, &vram_slot.mgmt_heap)?;

        Ok(VgpuInstance {
            gfid: info.gfid,
            dbdf: info.dbdf,
            vgpu_type: info.vgpu_type,
            vm_pid: info.vm_pid,
            num_plugin_channels: PLUGIN_CHANNELS_PER_ENGINE,
            plugin_rpc: PluginRpc::new(comm, vgpu.bar, info.gfid),
            vram_slot,
            chids,
            ceutils: None,
            active: false,
            needs_teardown: false,
            failure: None,
        })
    }
}

type InstanceHandle<'pool, 'res> = Arc<Mutex<Option<VgpuInstance<'pool, 'res>>>>;

/// Keys and reservations visible while the VF is busy with a lifecycle operation.
struct InstanceEntry<'pool, 'res> {
    gfid: Gfid,
    dbdf: Dbdf,
    type_id: u32,
    slot_index: u32,
    handle: InstanceHandle<'pool, 'res>,
}

/// Registry of instances borrowing one layout's pool.
struct InstanceRegistry<'pool, 'res> {
    instances: KVec<InstanceEntry<'pool, 'res>>,
    pool: &'pool VgpuVramSlotPool,
}

impl<'pool, 'res> InstanceRegistry<'pool, 'res> {
    fn alloc_vram_slot(&self) -> Result<VgpuVramSlot<'pool>> {
        let index = (0..self.pool.max_slots())
            .find(|i| !self.instances.iter().any(|entry| entry.slot_index == *i))
            .ok_or(ENOSPC)?;
        self.pool.slot(index)
    }

    fn reserve_instance(
        &mut self,
        vgpu: &VgpuManagerInner<'res>,
        info: InstanceInfo,
        handle: InstanceHandle<'pool, 'res>,
    ) -> Result<ReservedInstance<'pool, 'res>> {
        let gfid = info.gfid;
        let dbdf = info.dbdf;
        let type_id = info.vgpu_type.vgpu_type_id;
        let max_instance = info.vgpu_type.max_instance;
        let instance_exists = self
            .instances
            .iter()
            .any(|entry| entry.gfid == gfid || entry.dbdf == dbdf);
        if instance_exists {
            return Err(EEXIST);
        }

        let num_type_instances = self
            .instances
            .iter()
            .filter(|entry| entry.type_id == type_id)
            .count();
        if num_type_instances >= usize::from_safe_cast(max_instance) {
            return Err(ENOSPC);
        }

        let channels_per_instance = vgpu
            .total_channels
            .checked_div(max_instance)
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
        self.instances.push(
            InstanceEntry {
                gfid,
                dbdf,
                type_id,
                slot_index: vram_slot.index,
                handle,
            },
            GFP_KERNEL,
        )?;

        Ok(ReservedInstance {
            info,
            vram_slot,
            chids,
        })
    }

    fn lookup(&self, gfid: Gfid) -> Result<InstanceHandle<'pool, 'res>> {
        self.instances
            .iter()
            .find(|entry| entry.gfid == gfid)
            .map(|entry| entry.handle.clone())
            .ok_or(ENOENT)
    }

    fn remove(&mut self, gfid: Gfid) -> Result {
        let index = self
            .instances
            .iter()
            .position(|entry| entry.gfid == gfid)
            .ok_or(ENOENT)?;
        self.instances.remove(index).map_err(|_| EIO)?;
        Ok(())
    }

    /// Release the registry while the manager's MM and firmware dependencies remain available.
    fn release_all(registry: &Mutex<Self>, vgpu: &VgpuManagerInner<'res>) {
        let mut instances = core::mem::take(&mut registry.lock().instances);
        for entry in &instances {
            let mut state = entry.handle.lock();
            let Some(instance) = Option::as_mut(&mut state) else {
                continue;
            };
            // Failed operations may still own hardware resources. Do not retry them.
            if instance.failure.is_none() {
                if let Err(error) = instance.teardown(vgpu) {
                    dev_err!(
                        vgpu.dev,
                        "vGPU teardown failed for gfid={}: {:?}\n",
                        instance.gfid.get(),
                        error,
                    );
                }
            }
        }
        instances.clear();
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

impl<'res> VgpuManagerInner<'res> {
    fn with_instance_registry(
        &self,
        layout: Option<VgpuVramLayout>,
        f: impl for<'pool> FnOnce(&Mutex<InstanceRegistry<'pool, 'res>>) -> Result,
    ) -> Result {
        let pool = {
            let mut instances = self.instances.lock();
            if let Some(layout) = layout {
                instances.select_pool(self, layout)?;
            }
            let pool = instances.pool.as_ref().ok_or(ENOENT)?.clone();
            instances.in_flight += 1;
            ScopeGuard::new_with_data(pool, |pool| {
                // Drop this reference before allowing the cache to replace the pool.
                drop(pool);
                self.instances.lock().in_flight -= 1;
            })
        };
        VgpuInstancePool::with_registry_ref(&pool, f)
    }

    fn create_instance(&self, info: InstanceInfo) -> Result {
        let layout = VgpuVramLayout::new(
            info.vgpu_type.vgpu_type_id,
            info.vgpu_type.max_instance,
            info.vgpu_type.fb_length,
            info.vgpu_type.gsp_heap_size,
            self.vmmu_segment_size,
        )?;
        self.with_instance_registry(Some(layout), |registry| {
            let gfid = info.gfid;
            let handle = Arc::pin_init(new_mutex!(None, "nova-core::vgpu-instance"), GFP_KERNEL)?;
            // Lock before publishing the entry, so same-VF requests wait for creation to finish.
            let mut state = handle.lock();
            let reservation = registry
                .lock()
                .reserve_instance(self, info, handle.clone())?;
            let result = reservation.map(self).and_then(|mut instance| {
                let result = instance
                    .initialize(self)
                    .and_then(|()| instance.activate(self));

                if result.is_err() {
                    match instance.teardown(self) {
                        Ok(()) => return result,
                        Err(error) => dev_err!(
                            self.dev,
                            "vGPU creation could not release gfid={}: {:?}; resources retained\n",
                            gfid.get(),
                            error,
                        ),
                    }
                }

                *state = Some(instance);
                result
            });

            // Keep the entry empty for any caller holding a cloned handle after rollback.
            if state.is_none() {
                drop(state);
                registry.lock().remove(gfid)?;
            }
            result
        })
    }

    fn close_instance(&self, gfid: Gfid) -> Result {
        self.with_instance_registry(None, |registry| {
            let handle = registry.lock().lookup(gfid)?;
            let mut state = handle.lock();
            Option::as_mut(&mut state).ok_or(ENOENT)?.teardown(self)?;
            *state = None;
            drop(state);
            registry.lock().remove(gfid)
        })
    }

    fn reset_instance(&self, gfid: Gfid) -> Result {
        self.with_instance_registry(None, |registry| {
            let handle = registry.lock().lookup(gfid)?;
            let mut state = handle.lock();
            Option::as_mut(&mut state).ok_or(ENOENT)?.reset(self)
        })
    }

    pub(super) fn release_instances(&self) {
        // VF callbacks borrow the manager and have finished by the time its destructor runs.
        let pool = self.instances.lock().pool.take();
        if let Some(pool) = pool {
            VgpuInstancePool::with_registry_ref(&pool, |registry| {
                InstanceRegistry::release_all(registry, self);
            });
        }
    }
}
