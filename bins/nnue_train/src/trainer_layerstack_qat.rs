use super::*;

#[cfg(all(test, feature = "native"))]
#[path = "trainer_layerstack_qat_tests.rs"]
mod tests;

/// Layer 1 runs `qat_dense_wide_sorted` over the bucket-sorted rows of its forward. Other wide
/// layers (`inputs >= QAT_DENSE_WIDE_INPUTS`) run `qat_dense_wide`: one warp per row and group of
/// `QAT_DENSE_WIDE_GROUP` outputs, so each input row is read once per group instead of once per
/// output. A narrow layer 2 runs `qat_dense_tile`, and the single output of layer 3 one warp of
/// `qat_dense` per row.
#[cfg(feature = "native")]
const QAT_DENSE_WIDE_INPUTS: usize = 256;
#[cfg(feature = "native")]
const QAT_DENSE_WIDE_GROUP: usize = 8;

#[cfg(feature = "native")]
pub(super) struct QatWorkspace {
    pub(super) weights: Vec<DeviceBuffer<f32>>,
    pub(super) raw: Vec<DeviceBuffer<i32>>,
    pub(super) l1_inputs: DeviceBuffer<i8>,
    l1_weights: DeviceBuffer<i8>,
    pub(super) l2_weights: DeviceBuffer<i8>,
}

#[cfg(feature = "native")]
fn qat_dense_threads(batch: usize, inputs: usize, outputs: usize) -> Result<usize, &'static str> {
    // `qat_dense_wide` accumulates the dot product in a 32-bit int (see the kernel).
    if inputs > 131_072 {
        return Err("dense QAT supports at most 131072 inputs per layer");
    }
    let per_row = if inputs >= QAT_DENSE_WIDE_INPUTS {
        outputs.div_ceil(QAT_DENSE_WIDE_GROUP).checked_mul(32)
    } else if outputs == 1 {
        // `qat_dense` splits a single-output row across one warp.
        Some(32)
    } else {
        Some(outputs)
    };
    per_row
        .and_then(|n| n.checked_mul(batch))
        .filter(|&n| u32::try_from(n).is_ok())
        .ok_or("dense QAT launch exceeds the supported u32 thread count")
}

#[cfg(feature = "native")]
fn qat_dense_tile_applies(inputs: usize, outputs: usize) -> bool {
    inputs < QAT_DENSE_WIDE_INPUTS && (2..=256).contains(&outputs)
}

/// Whole rows per block, at most the 16 rows of the kernel's shared input tile.
#[cfg(feature = "native")]
fn cfg_qat_dense_tile(batch: usize, outputs: usize) -> LaunchConfig {
    let rows = (256 / outputs).min(16);
    LaunchConfig {
        grid_dim: (batch.div_ceil(rows) as u32, 1, 1),
        block_dim: ((rows * outputs) as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl GpuTrainer {
    #[cfg(feature = "native")]
    pub(super) fn qat_workspace(&self) -> &QatWorkspace {
        self.qat_workspace
            .as_ref()
            .expect("dense QAT workspace is prepared")
    }

    #[cfg(feature = "native")]
    pub(super) fn qat_activations(
        &self,
        layer: u32,
        batch: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let raw = &self.qat_workspace().raw;
        // SAFETY: each kernel writes only the live batch prefix of its dimensioned workspace.
        unsafe {
            match layer {
                0 => {
                    cuda_launch! {
                        kernel: qat_activation, stream: self.stream, module: self.module,
                        config: cfg_1d(batch * self.ws.ft_out),
                        args: [slice_mut(self.ws.combined_sorted), (batch * self.ws.ft_out) as u32]
                    }
                }?,
                1 => {
                    cuda_launch! {
                        kernel: qat_l1_activation, stream: self.stream, module: self.module,
                        config: cfg_1d(batch * (self.ws.l1_out - 1)),
                        args: [slice(raw[0]), slice(self.ws.l1_total), slice_mut(self.ws.l1_main),
                            slice_mut(self.ws.l2_pre), slice_mut(self.ws.l2_input),
                            batch as u32, self.ws.l1_out as u32, L1_SQR_SCALE]
                    }
                }?,
                2 => {
                    cuda_launch! {
                        kernel: qat_relu_activation, stream: self.stream, module: self.module,
                        config: cfg_1d(batch * self.ws.l2_out),
                        args: [slice(raw[1]), slice_mut(self.ws.l2_acted), (batch * self.ws.l2_out) as u32]
                    }
                }?,
                3 => {
                    cuda_launch! {
                        kernel: qat_output, stream: self.stream, module: self.module,
                        config: cfg_1d(batch),
                        args: [slice(raw[0]), slice(raw[2]), slice_mut(self.ws.net_output), batch as u32, self.ws.l1_out as u32]
                    }
                }?,
                _ => unreachable!(),
            }
        }
        Ok(())
    }

    #[cfg(feature = "native")]
    pub(super) fn dense_concat_qat_activations(
        &self,
        batch: usize,
        l2_out: usize,
        output: &DeviceBuffer<f32>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let raw = &self.qat_workspace().raw;
        // SAFETY: the integer affine outputs and the activation destination cover the live rows.
        unsafe {
            cuda_launch! {
                kernel: dense_concat_qat_activations, stream: self.stream, module: self.module,
                config: cfg_1d(batch * 2 * (self.ws.l1_out + l2_out)),
                args: [slice(raw[0]), slice(raw[1]), slice_mut(output),
                    batch as u32, self.ws.l1_out as u32, l2_out as u32]
            }
        }?;
        Ok(())
    }

    #[cfg(feature = "native")]
    pub(super) fn dense_concat_qat_output(
        &self,
        batch: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let raw = &self.qat_workspace().raw;
        // SAFETY: each L1 row has two skip values and each output row is unique.
        unsafe {
            cuda_launch! {
                kernel: dense_concat_qat_output, stream: self.stream, module: self.module,
                config: cfg_1d(batch),
                args: [slice(raw[0]), slice(raw[2]), slice_mut(self.ws.net_output),
                    batch as u32, self.ws.l1_out as u32]
            }
        }?;
        Ok(())
    }

    pub(crate) fn qat_active(&self) -> bool {
        self.qat_mode.active(self.qat_warmup_steps, self.step_count)
    }

    pub(crate) fn configure_qat(
        &mut self,
        mode: Option<crate::qat::QatMode>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(mode) = mode {
            self.qat_mode = mode;
        }
        if self.qat_mode == crate::qat::QatMode::Off {
            return Ok(());
        }
        if !cfg!(feature = "native") {
            return Err("dense QAT requires the native backend; cuda-oxide and oxide-parity are unsupported".into());
        }
        if self.stack_shared_delta.is_some() || self.psqt.is_some() {
            return Err("dense QAT does not support PSQT or L2/L3 shared-delta".into());
        }
        Ok(())
    }

    #[cfg(feature = "native")]
    pub(super) fn qat_swap(&mut self) {
        let workspace = self
            .qat_workspace
            .as_mut()
            .expect("dense QAT workspace is prepared");
        for (weight, scratch) in [
            &mut self.l1_w,
            &mut self.l1_b,
            &mut self.l1_shared_weight,
            &mut self.l1_shared_bias,
            &mut self.l2_w,
            &mut self.l2_b,
            &mut self.l3_w,
            &mut self.l3_b,
        ]
        .into_iter()
        .zip(&mut workspace.weights)
        {
            std::mem::swap(weight, scratch);
        }
    }

    #[cfg(feature = "native")]
    pub(super) fn qat_prepare(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let weights = [
            &self.l1_w,
            &self.l1_b,
            &self.l1_shared_weight,
            &self.l1_shared_bias,
            &self.l2_w,
            &self.l2_b,
            &self.l3_w,
            &self.l3_b,
        ];
        if self.qat_workspace.is_none() {
            let scratch_weights = weights
                .iter()
                .map(|w| DeviceBuffer::zeroed(&self.stream, w.len()))
                .collect::<Result<_, _>>()?;
            let raw = [
                self.ws.l1_total.len(),
                self.ws.l2_dense_out.len(),
                self.ws.l3_out.len(),
            ]
            .into_iter()
            .map(|n| DeviceBuffer::zeroed(&self.stream, n))
            .collect::<Result<_, _>>()?;
            self.qat_workspace = Some(QatWorkspace {
                l1_inputs: DeviceBuffer::zeroed(&self.stream, self.ws.combined_sorted.len())?,
                l1_weights: DeviceBuffer::zeroed(&self.stream, self.l1_w.len())?,
                l2_weights: DeviceBuffer::zeroed(&self.stream, self.l2_w.len())?,
                weights: scratch_weights,
                raw,
            });
        }
        let scratch_weights = &self.qat_workspace().weights;
        for (i, weight) in weights.into_iter().enumerate() {
            if i == 2 || i == 3 {
                memset_zero(&self.stream, &scratch_weights[i])?;
                continue;
            }
            let shared = if i == 1 {
                &self.l1_shared_bias
            } else {
                &self.l1_shared_weight
            };
            let bytes = if i == 4 {
                &self.qat_workspace().l2_weights
            } else {
                &self.qat_workspace().l1_weights
            };
            // SAFETY: same-length scratch, weights and (for L1 / L2 weights) byte copies; shared indices follow L1's input-major layout.
            unsafe {
                cuda_launch! {
                    kernel: qat_weight, stream: self.stream, module: self.module,
                    config: cfg_1d(weight.len()),
                    args: [slice(weight), slice(shared), slice_mut(scratch_weights[i]),
                        slice_mut(bytes),
                        self.ws.ft_out as u32, self.ws.l1_out as u32, (i < 2) as u32, (i % 2 == 1) as u32,
                        (i == 0 || i == 4) as u32]
                }
            }?;
        }
        self.qat_swap();
        Ok(())
    }

    #[cfg(feature = "native")]
    pub(super) fn qat_dense_forward(
        &self,
        layer: u32,
        batch: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let workspace = self.qat_workspace();
        if layer == 1 {
            qat_dense_threads(batch, self.ws.ft_out, self.ws.l1_out)?;
            return self.qat_dense_l1_sorted(batch, &self.ws.l1_total, &workspace.raw[0]);
        }
        // After qat_swap, the workspace holds the original masters (including nonzero shared bias).
        // Quantize those biases directly to integers: an f32 dequantize/requantize round trip
        // cannot preserve every i32 bias. The live quantized biases serve the floating kernels only.
        let (input, w, bias, output, inputs, outputs) = match layer {
            2 => (
                &self.ws.l2_input,
                &self.l2_w,
                &workspace.weights[5],
                &self.ws.l2_dense_out,
                self.ws.l2_in(),
                self.ws.l2_out,
            ),
            3 => (
                &self.ws.l2_acted,
                &self.l3_w,
                &workspace.weights[7],
                &self.ws.l3_out,
                self.ws.l3_in(),
                1,
            ),
            _ => unreachable!(),
        };
        let threads = qat_dense_threads(batch, inputs, outputs)?;
        if layer == 2 && qat_dense_tile_applies(inputs, outputs) {
            // SAFETY: the byte copy matches the L2 weight and the outputs cover `batch` rows.
            unsafe {
                cuda_launch! {
                    kernel: qat_dense_tile, stream: self.stream, module: self.module,
                    config: cfg_qat_dense_tile(batch, outputs),
                    args: [slice(input), slice(workspace.l2_weights), slice(bias), slice(self.ws.bucket_idx_dev),
                        slice(output), slice(workspace.raw[1]), batch as u32, inputs as u32, outputs as u32]
                }
            }?;
            return Ok(());
        }
        // SAFETY: workspace and weight dimensions match the selected layer; batch buckets were validated.
        unsafe {
            if inputs >= QAT_DENSE_WIDE_INPUTS {
                cuda_launch! {
                    kernel: qat_dense_wide, stream: self.stream, module: self.module,
                    config: cfg_1d(threads),
                    args: [slice(input), slice(w), slice(bias), slice(workspace.weights[3]), slice(self.ws.bucket_idx_dev), slice_mut(output), slice_mut(workspace.raw[(layer - 1) as usize]),
                        batch as u32, inputs as u32, outputs as u32, (layer == 1) as u32]
                }
            } else {
                cuda_launch! {
                    kernel: qat_dense, stream: self.stream, module: self.module,
                    config: cfg_1d(threads),
                    args: [slice(input), slice(w), slice(bias), slice(workspace.weights[3]), slice(self.ws.bucket_idx_dev), slice_mut(output), slice_mut(workspace.raw[(layer - 1) as usize]),
                        batch as u32, inputs as u32, outputs as u32, (layer == 1) as u32]
                }
            }
        }?;
        Ok(())
    }

    /// The STE consumes both outputs in original row order despite the bucket-sorted inputs.
    #[cfg(feature = "native")]
    pub(super) fn qat_dense_l1_sorted(
        &self,
        batch: usize,
        output: &DeviceBuffer<f32>,
        raw: &DeviceBuffer<i32>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let padded_b = padded_sort_batch(batch, self.num_buckets);
        let workspace = self.qat_workspace();
        let weights = &workspace.weights;
        let (inputs, outputs) = (self.ws.ft_out, self.ws.l1_out);
        debug_assert!(padded_b.is_multiple_of(16));
        // SAFETY: the i8 buffers match the padded FT and bucket-major L1 shapes, the sorted bucket and
        // permutation arrays `padded_b` entries, and `output` / `raw` `batch * l1_out` entries;
        // every non-padding permutation entry is a row below `batch`.
        unsafe {
            cuda_launch! {
                kernel: qat_dense_wide_sorted, stream: self.stream, module: self.module,
                config: LaunchConfig {
                    grid_dim: ((padded_b / 16) as u32, outputs.div_ceil(16) as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                args: [slice(workspace.l1_inputs), slice(workspace.l1_weights),
                    slice(weights[1]),
                    slice(weights[3]), slice(self.ws.bucket_idx_sorted_dev),
                    slice(self.ws.bucket_perm_dev), slice(output), slice(raw),
                    inputs as u32, outputs as u32, 1u32]
            }
        }?;
        Ok(())
    }
}
