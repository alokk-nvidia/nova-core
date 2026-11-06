// SPDX-License-Identifier: GPL-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

//! GSP plugin RPC.
//!
//! ```text
//! Host (PluginRpc)       Shared RPC buffer (VRAM)       GSP plugin
//!       |                           |                       |
//!       |-- BAR1: payload --------->| Message               |
//!       |-- BAR1: type, sequence -->| Control               |
//!       |                           |                       |
//!       |-- BAR0: VF doorbell ----------------------------->|
//!       |                           |<-- read request ------|
//!       |                           |                       | process RPC
//!       |                           |<-- completion --------|
//!       |-- poll processed seq ---->| Response              |
//!       |<-- matching seq, status --|                       |
//! ```

use kernel::{
    device,
    io::poll::read_poll_timeout,
    num::casts::usize_as_u64,
    prelude::*,
    time::{
        Delta,
        Instant,
        Monotonic, //
    },
    transmute::AsBytes, //
};

use crate::{
    driver::Bar0,
    regs::NV_VIRTUAL_FUNCTION_PRIV_DOORBELL, //
};

use super::{
    fw::{
        RpcMessage,
        RpcResponse, //
    },
    gsp_plugin_comm::CommBufferRegion,
    instance::Gfid, //
};

/// BAR1-backed channel used to communicate with one GSP plugin.
pub(super) struct PluginRpc<'pool, 'gpu> {
    comm: CommBufferRegion<'pool, 'gpu>,
    bar0: Bar0<'gpu>,
    gfid: Gfid,
    message_sequence: u32,
}

impl<'pool, 'gpu> PluginRpc<'pool, 'gpu> {
    pub(super) fn new(comm: CommBufferRegion<'pool, 'gpu>, bar0: Bar0<'gpu>, gfid: Gfid) -> Self {
        Self {
            comm,
            bar0,
            gfid,
            message_sequence: 0,
        }
    }

    pub(super) fn comm(&self) -> &CommBufferRegion<'pool, 'gpu> {
        &self.comm
    }

    /// Initialize the control and response buffers for the first RPC.
    pub(super) fn init_rpc(&mut self) -> Result {
        self.comm.initialize()?;
        self.message_sequence = 0;
        Ok(())
    }

    fn next_sequence(&self) -> u32 {
        let sequence = self.message_sequence.wrapping_add(1);
        if sequence == 0 {
            1
        } else {
            sequence
        }
    }

    /// Write one RPC message, ring the VF doorbell, and wait for its response.
    pub(super) fn rpc_call(
        &mut self,
        dev: &device::Device,
        message_type: RpcMessage,
        data: &[u8],
    ) -> Result {
        let sequence = self.next_sequence();
        self.comm.submit(message_type, sequence, data)?;
        self.message_sequence = sequence;

        dev_dbg!(
            dev,
            "vGPU RPC: gfid={} type={} bytes={} sequence={}\n",
            self.gfid.get(),
            // CAST: `RpcMessage` has a `u32` representation.
            message_type as u32,
            data.len(),
            sequence,
        );

        NV_VIRTUAL_FUNCTION_PRIV_DOORBELL::ring_gsp_plugin(self.bar0, self.gfid.get());
        self.wait_response(dev, sequence)
    }

    /// Send an NVKV stream prefixed by its word count.
    pub(super) fn rpc_call_nvkv(
        &mut self,
        dev: &device::Device,
        message_type: RpcMessage,
        encoded: &[u64],
    ) -> Result {
        let word_count = usize_as_u64(encoded.len());
        let mut payload = KVec::new();
        payload.extend_from_slice(&word_count.to_le_bytes(), GFP_KERNEL)?;
        payload.extend_from_slice(AsBytes::as_bytes(encoded), GFP_KERNEL)?;

        self.rpc_call(dev, message_type, &payload)
    }

    fn wait_response(&self, dev: &device::Device, expected_sequence: u32) -> Result {
        let start = Instant::<Monotonic>::now();
        let mut last_sequence = None;

        let response = read_poll_timeout(
            || self.comm.response(expected_sequence),
            |response| match *response {
                RpcResponse::Complete { .. } => true,
                RpcResponse::Pending { sequence } => {
                    last_sequence = Some(sequence);
                    false
                }
            },
            Delta::from_millis(1),
            Delta::from_secs(120),
        )
        .inspect_err(|error| {
            if let Some(sequence) = last_sequence.filter(|_| *error == ETIMEDOUT) {
                dev_dbg!(
                    dev,
                    "vGPU RPC: sequence {} timed out; last response was {}\n",
                    expected_sequence,
                    sequence,
                );
            }
        })?;

        let RpcResponse::Complete { status } = response else {
            unreachable!();
        };

        if status != 0 {
            dev_dbg!(
                dev,
                "vGPU RPC: sequence {} failed with status {}\n",
                expected_sequence,
                status,
            );
            return Err(EIO);
        }

        dev_dbg!(
            dev,
            "vGPU RPC: sequence {} completed after {:?}\n",
            expected_sequence,
            start.elapsed(),
        );
        Ok(())
    }

    /// Release the BAR1 mapping.
    pub(super) fn unmap(&mut self) -> Result {
        self.comm.unmap()
    }
}
