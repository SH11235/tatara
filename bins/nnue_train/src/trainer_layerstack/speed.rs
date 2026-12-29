use super::*;
use crate::fast_paths::{self, FastPath, FastPathSettings};
use nnue_train::experiment::SpeedOptions;

/// Number of squared-norm parts per position: one per perspective and column tile of
/// `ft_post_grad_from_l1`.
fn norm_parts_per_position(ft_out: usize) -> usize {
    2 * (ft_out / 2).div_ceil(FT_POST_FROM_L1_COLUMNS_PER_BLOCK)
}

/// Rows per chunk of `l1_weight_grad_from_levels`, as a power of two. Each chunk adds its sums
/// to every cell of one bucket's gradient, so small chunks spend their time on those atomics.
const L1_LEVELS_GRAD_ROW_SHIFT: u32 = 8;
const L1_LEVELS_GRAD_BLOCK: usize = 128;

/// One block per 512 input columns, row chunk and tile of 16 outputs.
fn l1_levels_grad_config(ft_out: usize, chunks: usize, l1_out: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (
            ft_out.div_ceil(4 * L1_LEVELS_GRAD_BLOCK) as u32,
            chunks as u32,
            l1_out.div_ceil(16) as u32,
        ),
        block_dim: (L1_LEVELS_GRAD_BLOCK as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Rows per block of the fused layer stack tail, as a shift. Its shared arrays hold up to 64 L2
/// outputs, and at this block size they exceed 48 KiB from 96 L1 outputs on.
const FUSED_TAIL_ROW_SHIFT: u32 = 6;

/// Conditions of the speed options that a configuration does not meet.
#[derive(Debug)]
struct UnmetConditions(Vec<String>);

impl std::fmt::Display for UnmetConditions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0.as_slice() {
            [condition] => f.write_str(condition),
            all => write!(
                f,
                "{} unmet conditions of the speed options:\n- {}",
                all.len(),
                all.join("\n- ")
            ),
        }
    }
}

impl std::error::Error for UnmetConditions {}

/// Fails with the messages of all conditions that are false.
pub(super) fn reject_unmet(conditions: &[(bool, &str)]) -> Result<(), Box<dyn std::error::Error>> {
    let unmet: Vec<String> = conditions
        .iter()
        .filter(|(met, _)| !met)
        .map(|(_, message)| message.to_string())
        .collect();
    if unmet.is_empty() {
        Ok(())
    } else {
        Err(UnmetConditions(unmet).into())
    }
}

/// Moves the conditions that an option does not meet to `unmet` and continues without the
/// option. Other errors, such as a failed GPU allocation, are returned.
fn collect_unmet<T: Default>(
    unmet: &mut Vec<String>,
    result: Result<T, Box<dyn std::error::Error>>,
) -> Result<T, Box<dyn std::error::Error>> {
    result.or_else(|e| {
        unmet.extend(e.downcast::<UnmetConditions>()?.0);
        Ok(T::default())
    })
}

const DENSE_TENSORS: usize = 9;

/// Weight groups sharing one L2 norm: element `position` of group `g` is at
/// `g * pitch + position * stride`.
#[derive(Clone, Copy)]
pub(super) struct NormShape {
    pub(super) groups: usize,
    pub(super) pitch: usize,
    pub(super) stride: usize,
    pub(super) length: usize,
}

/// Kernel parameter; must match `DenseOptimizerTensor` in `native_kernels.cu`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct DenseOptimizerTensor {
    weight: u64,
    momentum: u64,
    velocity: u64,
    gradient: u64,
    slow: u64,
    groups: u32,
    pitch: u32,
    stride: u32,
    length: u32,
    chunks: u32,
    partial_begin: u32,
    norm_begin: u32,
    element_begin: u32,
    elements: u32,
    learning_rate: f32,
    decay: f32,
    min_weight: f32,
    max_weight: f32,
    padding: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DenseOptimizerBatch {
    tensors: [DenseOptimizerTensor; DENSE_TENSORS],
}

const _: () = assert!(std::mem::size_of::<DenseOptimizerTensor>() == 96);
const _: () = assert!(std::mem::offset_of!(DenseOptimizerTensor, groups) == 40);
const _: () = assert!(std::mem::offset_of!(DenseOptimizerTensor, learning_rate) == 76);
const _: () = assert!(std::mem::size_of::<DenseOptimizerBatch>() == 864);

impl DenseOptimizerTensor {
    pub(super) fn new(
        group: &UniformOptimGroup<'_>,
        shape: NormShape,
        learning_rate: f32,
        decay: f32,
    ) -> Self {
        debug_assert_eq!(shape.groups * shape.length, group.n, "{}", group.label);
        Self {
            weight: group.weight.cu_deviceptr(),
            momentum: group.m.cu_deviceptr(),
            velocity: group.v.cu_deviceptr(),
            gradient: group.grad.cu_deviceptr(),
            slow: group.slow.cu_deviceptr(),
            groups: shape.groups as u32,
            pitch: shape.pitch as u32,
            stride: shape.stride as u32,
            length: shape.length as u32,
            chunks: cfg_norm_loss_reduce(shape.groups, shape.length).grid_dim.1,
            elements: group.n as u32,
            learning_rate,
            decay,
            min_weight: group.clamp_min,
            max_weight: group.clamp_max,
            ..Default::default()
        }
    }
}

/// Assigns each tensor its range of partial sums, norms and elements, and returns the totals.
fn lay_out_dense_tensors(tensors: &mut [DenseOptimizerTensor]) -> (usize, usize, usize) {
    let (mut partials, mut norms, mut elements) = (0, 0, 0);
    for t in tensors {
        (t.partial_begin, t.norm_begin, t.element_begin) = (partials, norms, elements);
        partials += t.groups * t.chunks;
        norms += t.groups;
        elements += t.elements;
    }
    (partials as usize, norms as usize, elements as usize)
}

/// Hyperparameters shared by every tensor of one step.
#[derive(Clone, Copy)]
pub(super) struct DenseOptimizerStep {
    pub(super) norm_factor: Option<f32>,
    pub(super) norm_learning_rate: f32,
    pub(super) step_size: f32,
    pub(super) denom: i32,
    pub(super) beta1: f32,
    pub(super) beta2: f32,
    pub(super) eps: f32,
    pub(super) lookahead: bool,
}

/// Work buffers of the batched update of the non-FT weights and the biases.
pub(super) struct DenseOptimizerScratch {
    partials: DeviceBuffer<f32>,
    norms: DeviceBuffer<f32>,
}

impl DenseOptimizerScratch {
    fn new(stream: &CudaStream, groups: usize) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self {
            partials: DeviceBuffer::zeroed(stream, groups * 64)?,
            norms: DeviceBuffer::zeroed(stream, groups)?,
        })
    }

    pub(super) fn launch(
        &mut self,
        stream: &CudaStream,
        module: &CudaModule,
        mut tensors: [DenseOptimizerTensor; DENSE_TENSORS],
        step: DenseOptimizerStep,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (partials, norms, elements) = lay_out_dense_tensors(&mut tensors);
        if partials > self.partials.len() || norms > self.norms.len() {
            return Err("dense optimizer scratch is smaller than the weight groups".into());
        }
        let batch = DenseOptimizerBatch { tensors };
        if step.norm_factor.is_some() {
            // SAFETY: the tensor pointers and shapes describe live allocations of the trainer,
            // and the checks above bound every partial sum and norm index.
            unsafe {
                cuda_launch! {
                    kernel: dense_optimizer_norm_partials, stream: stream, module: module,
                    config: cfg_1d(partials),
                    args: [batch, slice_mut(self.partials)]
                }
            }?;
            // SAFETY: as above.
            unsafe {
                cuda_launch! {
                    kernel: dense_optimizer_norm_finalize, stream: stream, module: module,
                    config: cfg_1d(norms),
                    args: [batch, slice(self.partials), slice_mut(self.norms)]
                }
            }?;
        }
        let flags = u32::from(step.norm_factor.is_some()) | u32::from(step.lookahead) << 1;
        // SAFETY: each thread updates one element of one tensor, and all norms are finished.
        unsafe {
            cuda_launch! {
                kernel: dense_optimizer_step, stream: stream, module: module,
                config: cfg_1d(elements),
                args: [batch, slice(self.norms), step.norm_factor.unwrap_or(0.0),
                       step.norm_learning_rate, EPS, step.step_size, step.denom, step.beta1,
                       step.beta2, step.eps, RANGER_ALPHA, flags]
            }
        }?;
        Ok(())
    }
}

impl GpuTrainer {
    /// Whether this step runs the fused layer stack tail. Forward-only steps need no gradients,
    /// and the kernel handles neither unquantized steps nor rows without a bucket.
    pub(super) fn fused_tail_applies(&self, batch: &BatchData, options: &StepOptions) -> bool {
        self.speed.fuse_layerstack_tail
            && self.qat_active()
            && !options.validate
            && !options.forward_output
            && batch
                .bucket_idx
                .iter()
                .all(|&g| (0..self.num_buckets as i32).contains(&g))
    }

    /// Computes everything between the raw L1 output and `dl1_total`, including the loss and
    /// the L2 and L3 gradients. Requires the L1 forward pass of this step.
    pub(super) fn launch_fused_tail(
        &self,
        context: &StepContext<'_>,
        per_pos_norm: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        for gradient in [
            &self.l2_w_grad,
            &self.l2_b_grad,
            &self.l3_w_grad,
            &self.l3_b_grad,
        ] {
            memset_zero(&self.stream, gradient)?;
        }
        let qat = self.qat_workspace();
        let wdl = context.wdl_lambda;
        let (win_rate_model, scale, in_scaling, in_offset, target_offset, target_scaling) =
            match context.loss {
                LossKind::Sigmoid { scale } => (0_u32, scale, 1.0_f32, 0.0_f32, 0.0_f32, 1.0_f32),
                LossKind::Wrm {
                    nnue2score,
                    in_scaling,
                    in_offset,
                    target_offset,
                    target_scaling,
                    ..
                } => (
                    1,
                    nnue2score,
                    in_scaling,
                    in_offset,
                    target_offset,
                    target_scaling,
                ),
            };
        // Bucket starts are rounded down to whole chunks, so each bucket can add one.
        let chunks = ((context.padded_b as u32) >> FUSED_TAIL_ROW_SHIFT) + self.num_buckets as u32;
        let config = LaunchConfig {
            grid_dim: (chunks, 1, 1),
            block_dim: (4 << FUSED_TAIL_ROW_SHIFT, 1, 1),
            shared_mem_bytes: 0,
        };
        let extended = context.loss.wrm_extended();
        let (pow_exp, qp_asymmetry, weight_boost_w1, weight_boost_w2) = match context.loss {
            LossKind::Wrm {
                pow_exp,
                qp_asymmetry,
                weight_boost_w1,
                weight_boost_w2,
                ..
            } => (pow_exp, qp_asymmetry, weight_boost_w1, weight_boost_w2),
            LossKind::Sigmoid { .. } => (2.0, 0.0, 0.0, 0.0),
        };
        if extended {
            self.launch_wrm_weight_sum(context.loss, context.b)?;
        }
        macro_rules! launch {
            ([$($args:tt)*], [$($extension:tt)*]) => {
                match (context.l1_out, extended) {
                    (16, false) => cuda_launch! {
                        kernel: layerstack_fused_tail_qat, stream: self.stream,
                        module: self.module, config: config, args: [$($args)*]
                    }?,
                    (32, false) => cuda_launch! {
                        kernel: layerstack_fused_tail_qat_32, stream: self.stream,
                        module: self.module, config: config, args: [$($args)*]
                    }?,
                    (48, false) => cuda_launch! {
                        kernel: layerstack_fused_tail_qat_48, stream: self.stream,
                        module: self.module, config: config, args: [$($args)*]
                    }?,
                    (64, false) => cuda_launch! {
                        kernel: layerstack_fused_tail_qat_64, stream: self.stream,
                        module: self.module, config: config, args: [$($args)*]
                    }?,
                    (80, false) => cuda_launch! {
                        kernel: layerstack_fused_tail_qat_80, stream: self.stream,
                        module: self.module, config: config, args: [$($args)*]
                    }?,
                    (16, true) => cuda_launch! {
                        kernel: layerstack_fused_tail_qat_extended_loss, stream: self.stream,
                        module: self.module, config: config, args: [$($args)*, $($extension)*]
                    }?,
                    (32, true) => cuda_launch! {
                        kernel: layerstack_fused_tail_qat_32_extended_loss, stream: self.stream,
                        module: self.module, config: config, args: [$($args)*, $($extension)*]
                    }?,
                    (48, true) => cuda_launch! {
                        kernel: layerstack_fused_tail_qat_48_extended_loss, stream: self.stream,
                        module: self.module, config: config, args: [$($args)*, $($extension)*]
                    }?,
                    (64, true) => cuda_launch! {
                        kernel: layerstack_fused_tail_qat_64_extended_loss, stream: self.stream,
                        module: self.module, config: config, args: [$($args)*, $($extension)*]
                    }?,
                    (80, true) => cuda_launch! {
                        kernel: layerstack_fused_tail_qat_80_extended_loss, stream: self.stream,
                        module: self.module, config: config, args: [$($args)*, $($extension)*]
                    }?,
                    (outputs, _) => {
                        return Err(format!("no fused layer stack tail for {outputs} L1 outputs").into());
                    }
                }
            };
        }
        // SAFETY: the kernel matches the L1 size, and `configure_speed` limits L2 to 64 outputs.
        // Every row has a bucket, so each one is written by the four threads that own it; all
        // other writes are atomic. The biases are the unquantized masters that `qat_swap` leaves
        // in the workspace. The weight sum of an extended loss is finished.
        unsafe {
            launch!(
                [
                    slice(qat.raw[0]),
                    slice(qat.l2_weights),
                    slice(qat.weights[5]),
                    slice(self.l3_w),
                    slice(qat.weights[7]),
                    slice(self.ws.bucket_perm_dev),
                    slice(self.ws.bucket_offsets_dev),
                    slice(self.ws.bucket_counts_dev),
                    slice(self.ws.score_dev),
                    slice(self.ws.wdl_dev),
                    slice(self.ws.net_output),
                    slice(self.ws.dy_net_output),
                    slice(self.loss_acc),
                    slice(self.ws.dl1_total),
                    slice(self.l2_w_grad),
                    slice(self.l2_b_grad),
                    slice(self.l3_w_grad),
                    slice(self.l3_b_grad),
                    context.l2_out as u32,
                    self.num_buckets as u32,
                    L1_SQR_SCALE,
                    per_pos_norm,
                    wdl.lambda,
                    wdl.sample_std,
                    wdl.sample_key,
                    wdl.clamp as u32,
                    self.wdl_ignore_draws as u32,
                    win_rate_model,
                    scale,
                    in_scaling,
                    in_offset,
                    target_offset,
                    target_scaling
                ],
                [
                    pow_exp,
                    qp_asymmetry,
                    weight_boost_w1,
                    weight_boost_w2,
                    slice(self.weight_sum_acc),
                    context.b_u32
                ]
            )
        }
        Ok(())
    }

    /// Whether this step's FT forward sums integer weight levels and its L1 reads integer
    /// activations. Both conditions can start partway through a run, but are fixed in a step.
    fn integer_ft_post(&self) -> bool {
        self.partial_forward == PartialForward::ColumnTileI8 && self.qat_active()
    }

    /// Whether this step's FT activation gradient leaves out the shared L1 weights. The backward
    /// pass reads the QAT weight copy, whose shared part is folded into the buckets and zeroed,
    /// only on steps where QAT is active.
    pub(super) fn skips_zero_shared(&self) -> bool {
        self.speed.l1_skip_zero_shared && self.qat_active()
    }

    /// Whether this step computes the FT sums together with the L1 inputs.
    pub(super) fn fused_ft_post(&self) -> bool {
        self.speed.fuse_ft_forward_post && self.integer_ft_post()
    }

    /// Whether `ft_*_out_h` hold byte activations, bias included, in this step.
    pub(super) fn u8_activation(&self) -> bool {
        self.speed.ft_u8_activation && self.integer_ft_post()
    }

    /// FT activation backward for byte activations and an L1 input gradient held in
    /// `dcombined_from_l1*`.
    pub(super) fn launch_ft_post_grad_u8(
        &mut self,
        b: usize,
        dft_scale: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let ws = &self.ws;
        let rows = ws.ft_out;
        for (offset, output, gradient) in [
            (0, &ws.ft_stm_out_h, &ws.dft_stm_out_h),
            (rows / 2, &ws.ft_nstm_out_h, &ws.dft_nstm_out_h),
        ] {
            let output = output.as_ref().expect("FP16 FT output");
            let gradient = gradient.as_ref().expect("FP16 FT gradient");
            // SAFETY: the byte activations of this step fill half of the FP16 output, and each
            // thread owns two cells of the gradient.
            unsafe {
                cuda_launch! {
                    kernel: ft_post_perspective_grad_fused_u8, stream: self.stream, module: self.module,
                    config: cfg_1d(b * rows / 2),
                    args: [slice(ws.dcombined_from_l1), slice(ws.dcombined_from_l1_shared),
                           slice(output), slice(gradient), slice(self.ft_b_grad),
                           slice(self.fp16_clamp_counter), b as u32, rows as u32, offset as u32,
                           rows as u32, self.ft_post_scale(), dft_scale]
                }
            }?;
        }
        self.fp16_clamp_elems_written = self
            .fp16_clamp_elems_written
            .saturating_add(2 * b as u64 * rows as u64);
        Ok(())
    }

    /// FT forward and activation product of both perspectives. The forward order and the bucket
    /// sort of this batch must be built.
    pub(super) fn launch_ft_forward_post(
        &self,
        batch: usize,
        write_combined: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let rows = self.ws.ft_out;
        let config = ft_column_config(batch, ft_column_tiles(rows / 2, 8));
        let weights = self.partial_ft_w_h.as_ref().expect("FT weight levels");
        let bias = self.ft_b_qat.as_ref().expect("quantized FT bias");
        for (perspective, indices, output) in [
            (0, &self.ws.stm_idx_dev, &self.ws.ft_stm_out_h),
            (1, &self.ws.nstm_idx_dev, &self.ws.ft_nstm_out_h),
        ] {
            let output = output.as_ref().expect("FP16 FT output");
            let batch_order =
                batch as u64 | (((perspective * batch) as u64) << 32) | self.ft_piece_limits(batch);
            let combined_offset = (perspective * rows / 2) as u32;
            macro_rules! launch {
                ($args:tt) => {
                    if self.u8_activation() {
                        cuda_launch! {
                            kernel: partial_ft_forward_post_column_tile_i8_u8,
                            stream: self.stream, module: self.module, config: config, args: $args
                        }
                    } else {
                        cuda_launch! {
                            kernel: partial_ft_forward_post_column_tile_i8,
                            stream: self.stream, module: self.module, config: config, args: $args
                        }
                    }
                };
            }
            // SAFETY: the integer forward requires half widths divisible by eight, so no thread
            // crosses a half. The order and the inverse permutation map each position to its
            // own output and sorted row. Byte activations fill half of the FP16 output.
            unsafe {
                launch!([
                    slice(weights),
                    slice(indices),
                    slice(self.ws.nnz_dev),
                    slice(output),
                    slice(self.partial_ft_shape),
                    batch_order,
                    slice(self.ws.ft_order),
                    slice(bias),
                    slice(self.ws.bucket_inverse_perm_dev),
                    slice(self.ws.combined_sorted),
                    slice(self.qat_workspace().l1_inputs),
                    combined_offset,
                    u32::from(write_combined)
                ])
            }?;
        }
        Ok(())
    }

    /// Whether this step's L1 weight gradient reads the integer L1 inputs, which leaves their
    /// floating copy without a reader. The shared L1 GEMM still needs that copy, padding
    /// included, when some position belongs to no bucket.
    pub(super) fn l1_grad_from_levels(&self, shared_from_buckets: bool) -> bool {
        self.speed.l1_grad_from_levels && shared_from_buckets && self.qat_active()
    }

    /// Adds this step's L1 weight gradient to the zeroed `l1_w_grad`.
    pub(super) fn launch_l1_weight_grad_from_levels(
        &self,
        padded_batch: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (ft_out, l1_out) = (self.ws.ft_out, self.ws.l1_out);
        // The end offset is bounded by `padded_batch`, including alignment gaps.
        let chunks = (padded_batch >> L1_LEVELS_GRAD_ROW_SHIFT) + self.num_buckets;
        let config = l1_levels_grad_config(ft_out, chunks, l1_out);
        // SAFETY: the forward sort filled the offsets, counts and real rows of the levels, and the
        // gradient rows were sorted by the same permutation. FT widths are multiples of four, so
        // each thread's columns stay in a row.
        unsafe {
            if l1_out == 16 {
                cuda_launch! {
                    kernel: l1_weight_grad_from_levels, stream: self.stream, module: self.module,
                    config: config,
                    args: [slice(self.qat_workspace().l1_inputs), slice(self.ws.dl1_total_sorted),
                           slice(self.ws.bucket_offsets_dev), slice(self.ws.bucket_counts_dev),
                           slice(self.l1_w_grad), L1_LEVELS_GRAD_ROW_SHIFT, ft_out as u32,
                           self.num_buckets as u32]
                }
            } else {
                cuda_launch! {
                    kernel: l1_weight_grad_from_levels_tiled, stream: self.stream, module: self.module,
                    config: config,
                    args: [slice(self.qat_workspace().l1_inputs), slice(self.ws.dl1_total_sorted),
                           slice(self.ws.bucket_offsets_dev), slice(self.ws.bucket_counts_dev),
                           slice(self.l1_w_grad), L1_LEVELS_GRAD_ROW_SHIFT, ft_out as u32,
                           self.num_buckets as u32, l1_out as u32]
                }
            }
        }?;
        Ok(())
    }

    fn fast_path_settings(&self) -> FastPathSettings {
        FastPathSettings {
            dense_qat: self.qat_mode == crate::qat::QatMode::Dense,
            ft_fp16_out: self.ft_fp16_out,
            ft_i8_clamp: self.ft_i8_clamp,
            sampled: self.sampling.is_some(),
            l1_shared_from_buckets: self.l1_effective_params.is_some(),
            freeze_ft: self.freeze_ft,
            king_aux: self.king_aux_weight != 0.0,
            head: self.ws.head,
            l1_out: self.ws.l1_out,
            l2_out: self.ws.l2_out,
            ft_out: self.ws.ft_out,
            sampled_fp16_gradient: self.sampled_fp16_gradient_supported(),
            fused_ft_optimizer: self.precision_diagnostic.is_none()
                && self.ft_fused_optimizer_applies(self.step_count + 1),
            interleaved_gather: self.partial_gather.is_interleaved()
                || self.auto_separate_gather.is_some(),
        }
    }

    /// The error message of an unmet requirement of a requested fast path.
    fn unmet_message(path: FastPath, settings: &FastPathSettings) -> Option<String> {
        let requirement = path.unmet_requirement(settings)?;
        Some(format!("{} requires {requirement}", path.flag()))
    }

    /// Fails with the unmet requirement of `path`, if there is one.
    pub(super) fn reject_unmet_path(
        &self,
        path: FastPath,
    ) -> Result<(), Box<dyn std::error::Error>> {
        match Self::unmet_message(path, &self.fast_path_settings()) {
            Some(message) => Err(UnmetConditions(vec![message]).into()),
            None => Ok(()),
        }
    }

    /// Adds the fast paths of `--gpu-fast-paths` that apply to this configuration to `options`.
    /// Call in the same place as [`Self::configure_speed`]. `ft_qat_start` is the superbatch of
    /// `--ft-weight-qat-start-sb`, and `turned_off` the paths that the command line turns off.
    pub(crate) fn expand_fast_paths(
        &self,
        options: SpeedOptions,
        ft_qat_start: Option<u64>,
        batches_per_superbatch: usize,
        turned_off: &[FastPath],
    ) -> fast_paths::Expansion {
        let qat_starts = fast_paths::QatStarts {
            dense_warmup: self.qat_warmup_steps,
            ft_superbatch: ft_qat_start,
            batches_per_superbatch: batches_per_superbatch as u64,
        };
        fast_paths::expand(options, &self.fast_path_settings(), qat_starts, turned_off)
    }

    /// Enables the training speed options. Call after QAT, FT sampling, the integer FT forward,
    /// the king auxiliary loss and FT freezing are configured. An error lists every unmet
    /// condition, and leaves the options to be configured again.
    pub(crate) fn configure_speed(
        &mut self,
        options: SpeedOptions,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let rows = self.ws.ft_out;
        let settings = self.fast_path_settings();
        let unmet_paths = |paths: &[FastPath]| -> Vec<String> {
            paths
                .iter()
                .filter(|path| path.requested(&options))
                .filter_map(|path| Self::unmet_message(*path, &settings))
                .collect()
        };
        let mut unmet = unmet_paths(&[
            FastPath::L1SkipZeroShared,
            FastPath::FtGradKeepNormInPost,
            FastPath::BatchDenseOptimizer,
            FastPath::FuseFtForwardPost,
            FastPath::FtU8Activation,
            FastPath::L1GradFromLevels,
            FastPath::FuseLayerstackTail,
        ]);
        // Free the buffers of an earlier configuration before allocating new ones.
        self.kept_rows = None;
        self.ft_norm_parts = None;
        self.dense_rows = None;
        self.int8_gradient = None;
        self.lazy_moments = None;
        self.dense_optimizer = options
            .batch_dense_optimizer
            .then(|| {
                let stacks = self.num_buckets * (self.ws.l1_out + self.ws.l2_out + 1);
                let shared_and_biases = self.ws.l1_out + 5;
                DenseOptimizerScratch::new(&self.stream, stacks + shared_and_biases)
            })
            .transpose()?;
        self.kept_rows =
            collect_unmet(&mut unmet, self.new_kept_rows(options.ft_grad_keep_from_l1))?;
        self.ft_norm_parts = (options.ft_grad_keep_norm_in_post && !options.ft_grad_keep_from_l1)
            .then(|| {
                DeviceBuffer::zeroed(
                    &self.stream,
                    self.ws.len_batch * norm_parts_per_position(rows),
                )
            })
            .transpose()?;
        self.dense_rows = collect_unmet(
            &mut unmet,
            self.new_dense_rows(options.ft_dense_rows.unwrap_or(0)),
        )?;
        self.fit_gather_to_int8(options.ft_grad_gather_i8)?;
        self.int8_gradient = collect_unmet(
            &mut unmet,
            self.new_int8_gradient(options.ft_grad_gather_i8),
        )?;
        self.idle_ft_interval = None;
        self.ft_interval = collect_unmet(
            &mut unmet,
            self.new_ft_interval(options.ft_update_interval.as_ref()),
        )?;
        self.lazy_moments = collect_unmet(
            &mut unmet,
            self.new_ft_lazy_moments(options.ft_lazy_moments),
        )?;
        if !unmet.is_empty() {
            return Err(UnmetConditions(unmet).into());
        }
        self.mark_ft_moment_rows(true)?;
        if self.input_ring.waits_block() != options.blocking_gpu_wait {
            let ctx = self.stream.context();
            self.input_ring
                .set_blocking_waits(ctx, options.blocking_gpu_wait)?;
            self.loss_ring
                .set_blocking_waits(ctx, options.blocking_gpu_wait)?;
        }
        if let Some(schedule) = &options.ft_update_interval {
            self.set_ft_interval(schedule.at(1));
        }
        self.speed = options;
        Ok(())
    }

    /// Enables the options of `expansion`. If GPU memory runs out, leaves out the fast paths that
    /// need the most of it, one after another, and returns what is left.
    pub(crate) fn configure_fast_paths(
        &mut self,
        mut expansion: fast_paths::Expansion,
    ) -> Result<fast_paths::Expansion, Box<dyn std::error::Error>> {
        /// Room for what training allocates later, such as the workspace of cuBLAS.
        const SPARE_BYTES: usize = 256 << 20;
        loop {
            let configured = self
                .configure_speed(expansion.options.clone())
                .and_then(|()| {
                    if expansion.can_save_memory() {
                        DeviceBuffer::<u8>::zeroed(&self.stream, SPARE_BYTES)?;
                    }
                    Ok(())
                });
            match configured {
                Err(e) if gpu_runtime::is_out_of_memory(e.as_ref()) && expansion.save_memory() => {}
                result => return result.map(|()| expansion),
            }
        }
    }

    /// Notes on requested options that do not act on every step of a run of `steps` optimizer
    /// updates that starts at superbatch `start_superbatch`. Call after FT weight QAT is set up.
    pub(crate) fn speed_option_notes(&self, start_superbatch: u64, steps: u64) -> Vec<String> {
        let o = &self.speed;
        let settings = self.fast_path_settings();
        let inactive = |path: FastPath| path.inactive_reason(&settings, o);
        let mut notes: Vec<String> = FastPath::ALL
            .into_iter()
            .filter(|path| path.requested(o))
            .filter_map(|path| {
                let reason = inactive(path)?;
                Some(format!(
                    "{} is inactive for the whole run: {reason}",
                    path.flag()
                ))
            })
            .collect();
        let warmup = self.qat_warmup_steps.filter(|_| !self.qat_active());
        let ft_start = self.ft_weight_qat_start_sb.filter(|&start| {
            self.partial_forward != PartialForward::ColumnTileI8 && start > start_superbatch
        });
        let fast_path = |path: FastPath| path.requested(o) && inactive(path).is_none();
        for (requested, flag, needs_ft_qat) in [
            (
                fast_path(FastPath::L1SkipZeroShared),
                FastPath::L1SkipZeroShared.flag(),
                false,
            ),
            (
                fast_path(FastPath::L1GradFromLevels),
                FastPath::L1GradFromLevels.flag(),
                false,
            ),
            (
                fast_path(FastPath::FuseLayerstackTail),
                FastPath::FuseLayerstackTail.flag(),
                false,
            ),
            (
                fast_path(FastPath::FuseFtForwardPost),
                FastPath::FuseFtForwardPost.flag(),
                true,
            ),
            (o.ft_u8_activation, "--ft-u8-activation", true),
        ] {
            if !requested {
                continue;
            }
            if let Some(warmup) = warmup.filter(|&n| n >= self.step_count + steps) {
                notes.push(format!(
                    "{flag} is inactive for the whole run: dense QAT starts after {warmup} \
                     optimizer updates, and the run ends at {}",
                    self.step_count + steps
                ));
                continue;
            }
            let mut starts = Vec::new();
            if let Some(warmup) = warmup {
                starts.push(format!("dense QAT starts after {warmup} optimizer updates"));
            }
            if let Some(start) = ft_start.filter(|_| needs_ft_qat) {
                starts.push(format!("FT weight QAT starts at superbatch {start}"));
            }
            if !starts.is_empty() {
                notes.push(format!(
                    "{flag} becomes active once {}",
                    starts.join(" and ")
                ));
            }
        }
        notes
    }

    /// Squared-norm parts written by this step's FT activation gradient. The king auxiliary
    /// loss changes that gradient afterwards, so its norm has to be read back instead.
    pub(super) fn inline_ft_norm_parts(&self) -> Option<(&DeviceBuffer<f32>, u32)> {
        self.ft_norm_parts
            .as_ref()
            .filter(|_| self.king_aux_weight == 0.0)
            .map(|parts| (parts, norm_parts_per_position(self.ws.ft_out) as u32))
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use nnue_train::init::LayerInit;
    use shogi_features::{FeatureSet, ThreatProfile};

    pub(in crate::trainer_layerstack) const BATCH: usize = 64;
    pub(in crate::trainer_layerstack) const FT_OUT: usize = 512;
    type NamedTensors = Vec<(&'static str, Vec<f32>)>;

    #[derive(Clone, Copy, Debug)]
    pub(in crate::trainer_layerstack) struct Shape {
        ft_out: usize,
        l1_out: usize,
        /// `None` for a feature set without Threat.
        threat_width: Option<usize>,
        packed: bool,
    }

    pub(in crate::trainer_layerstack) const fn shape(
        ft_out: usize,
        l1_out: usize,
        threat_width: usize,
    ) -> Shape {
        Shape {
            ft_out,
            l1_out,
            threat_width: Some(threat_width),
            packed: true,
        }
    }

    /// The packed row layout without Threat rows.
    pub(in crate::trainer_layerstack) const fn piece_shape(ft_out: usize, l1_out: usize) -> Shape {
        Shape {
            ft_out,
            l1_out,
            threat_width: None,
            packed: true,
        }
    }

    fn trainer(
        ctx: &std::sync::Arc<CudaContext>,
    ) -> Result<GpuTrainer, Box<dyn std::error::Error>> {
        trainer_with(
            ctx,
            shape(FT_OUT, 16, 64),
            &LayerStackInit::default_uniform(),
        )
    }

    fn trainer_with(
        ctx: &std::sync::Arc<CudaContext>,
        shape: Shape,
        init: &LayerStackInit,
    ) -> Result<GpuTrainer, Box<dyn std::error::Error>> {
        let mut spec = FeatureSet::HalfKaHmMerged.spec();
        if shape.packed {
            spec = spec.with_packed_rows().with_ft_factorize();
        }
        if let Some(width) = shape.threat_width {
            spec = spec
                .with_threat_profile(ThreatProfile::StepAttacker)
                .with_threat_width(width);
            if width.is_multiple_of(8) {
                spec = spec.with_threat_square_factorize();
            }
        }
        let head = if shape.l1_out.is_multiple_of(16) {
            LayerStackHead::DenseConcat
        } else {
            LayerStackHead::SplitSkip
        };
        let mut t = GpuTrainer::new(
            ctx,
            BATCH,
            shape.ft_out,
            shape.l1_out,
            64,
            head,
            4,
            BucketMode::ProgressKpAbs,
            PrecisionFlags {
                tf32: true,
                ft_fp16: true,
                ft_fp16_out: true,
                fp16_opt_state: true,
                ft_state_host: false,
            },
            spec,
            OptimizerKind::Ranger,
            OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
            None,
            None,
            init,
        )?;
        t.set_skip_optimizer_for_test(true);
        let shared: Vec<f32> = (0..t.l1_shared_weight.len())
            .map(|i| ((i % 23) as f32 - 11.0) * 0.004)
            .collect();
        t.l1_shared_weight.copy_from_host(&t.stream, &shared)?;
        Ok(t)
    }

    fn batch(t: &GpuTrainer) -> BatchDataOwned {
        let mut batch = BatchData::smoke_dummy(BATCH, t.feature_set);
        for (i, bucket) in batch.bucket_idx.iter_mut().enumerate() {
            *bucket = [3, 0, 2, 0, 1][i % 5];
        }
        for (i, score) in batch.score.iter_mut().enumerate() {
            *score = i as f32 * 31.0 - 900.0;
        }
        batch
    }

    pub(in crate::trainer_layerstack) const LOSS: LossKind =
        LossKind::Sigmoid { scale: 1.0 / 600.0 };

    /// The integer FT forward and dense QAT, with weights large enough to reach both ends of
    /// the FT clamp.
    pub(in crate::trainer_layerstack) fn integer_trainer(
        ctx: &std::sync::Arc<CudaContext>,
        shape: Shape,
    ) -> Result<GpuTrainer, Box<dyn std::error::Error>> {
        let mut t = dense_qat_trainer(ctx, shape, FtQa::Qa255)?;
        t.ft_weight_clamp_i8 = true;
        t.threat_weight_clamp_i8 = shape.threat_width.is_some();
        t.configure_ft_i8(true)?;
        t.enable_ft_weight_qat()?;
        t.sync_ft_forward_weights()?;
        Ok(t)
    }

    /// Dense QAT behind a floating FT forward, with the same weights.
    fn dense_qat_trainer(
        ctx: &std::sync::Arc<CudaContext>,
        shape: Shape,
        ft_qa: FtQa,
    ) -> Result<GpuTrainer, Box<dyn std::error::Error>> {
        let init = LayerStackInit {
            ft_w: LayerInit::uniform_abs(0.04, 41),
            ft_b: LayerInit::uniform_abs(1.0, 43),
            l1_w: LayerInit::uniform_abs(0.2, 47),
            ..LayerStackInit::default_uniform()
        };
        let mut t = trainer_with(ctx, shape, &init)?;
        t.ft_qa = ft_qa;
        t.configure_qat(Some(crate::qat::QatMode::Dense))?;
        t.configure_ft_sampling(0.5_f32, 7)?;
        t.enable_l1_shared_from_buckets()?;
        t.sync_ft_forward_weights()?;
        Ok(t)
    }

    /// `batch` with uneven feature counts, including a position without features.
    pub(in crate::trainer_layerstack) fn uneven_batch(t: &GpuTrainer) -> BatchDataOwned {
        let mut batch = batch(t);
        let stride = t.feature_set.max_active();
        for (i, nnz) in batch.nnz.iter_mut().enumerate() {
            *nnz = (i * 7 % (stride + 1)) as i32;
            for side in [&mut batch.stm_indices, &mut batch.nstm_indices] {
                side[i * stride..][*nnz as usize..stride].fill(-1);
            }
        }
        batch
    }

    /// Adds a term to a sum and to the sum of magnitudes that bounds its rounding error.
    fn add_term(cell: &mut [f64; 2], term: f64) {
        cell[0] += term;
        cell[1] += term.abs();
    }

    /// Compares sums over the rows of a bucket. The bucket sort does not fix the order of rows
    /// within a bucket, so two steps can round them differently.
    fn assert_same_sums(got: &[f32], want: &[f32], name: &str) {
        let largest = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        assert!(largest > 0.0, "{name}: no gradient");
        assert_eq!(got.len(), want.len());
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            assert!((a - b).abs() <= 1e-5 * largest, "{name}[{i}]: {a} {b}");
        }
    }

    /// The f16 activations of both perspectives, position-major.
    fn ft_output(t: &GpuTrainer) -> Result<Vec<f16>, Box<dyn std::error::Error>> {
        let mut values = Vec::new();
        for side in [&t.ws.ft_stm_out_h, &t.ws.ft_nstm_out_h] {
            let side = side.as_ref().unwrap().to_host_vec(&t.stream)?;
            values.extend_from_slice(&side[..BATCH * t.ws.ft_out]);
        }
        Ok(values)
    }

    /// Integer L1 inputs and their floating copies for the real rows, in position order.
    fn l1_inputs(t: &GpuTrainer) -> Result<(Vec<i8>, Vec<f32>), Box<dyn std::error::Error>> {
        let ft_out = t.ws.ft_out;
        let levels = t.qat_workspace().l1_inputs.to_host_vec(&t.stream)?;
        let floats = t.ws.combined_sorted.to_host_vec(&t.stream)?;
        let inverse = t.ws.bucket_inverse_perm_dev.to_host_vec(&t.stream)?;
        let rows = || inverse[..BATCH].iter().map(|&row| row as usize * ft_out);
        Ok((
            rows()
                .flat_map(|at| &levels[at..][..ft_out])
                .copied()
                .collect(),
            rows()
                .flat_map(|at| &floats[at..][..ft_out])
                .copied()
                .collect(),
        ))
    }

    /// `ft_output` read as the byte activations of the same allocations.
    fn ft_output_bytes(t: &GpuTrainer) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let len = BATCH * t.ws.ft_out;
        Ok(ft_output(t)?
            .chunks_exact(len)
            .flat_map(|side| {
                side[..len / 2]
                    .iter()
                    .flat_map(|v| v.to_bits().to_le_bytes())
            })
            .collect())
    }

    /// The first `positions` positions of `batch`.
    pub(in crate::trainer_layerstack) fn shortened(
        mut batch: BatchDataOwned,
        positions: usize,
    ) -> BatchDataOwned {
        let stride = batch.stm_indices.len() / batch.n_pos;
        batch.n_pos = positions;
        batch.stm_indices.truncate(positions * stride);
        batch.nstm_indices.truncate(positions * stride);
        batch.nnz.truncate(positions);
        batch.bucket_idx.truncate(positions);
        batch.score.truncate(positions);
        batch.wdl.truncate(positions);
        batch
    }

    #[test]
    fn u8_activation_matches_integer_reference() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(6)?;
        for shape in [
            shape(1536, 16, 512),
            shape(512, 16, 512),
            shape(640, 8, 64),
            shape(512, 32, 64),
            shape(640, 48, 64),
            shape(512, 64, 64),
            shape(512, 80, 64),
            piece_shape(1536, 16),
            piece_shape(2304, 32),
        ] {
            let mut t = integer_trainer(&ctx, shape)?;
            for positions in [BATCH, 48] {
                let batch = shortened(uneven_batch(&t), positions);
                check_u8_activation(&mut t, &batch)
                    .map_err(|e| format!("{shape:?} {positions}: {e}"))?;
            }
        }
        Ok(())
    }

    fn check_u8_activation(
        t: &mut GpuTrainer,
        batch: &BatchDataOwned,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (rows, l1_out) = (t.ws.ft_out, t.ws.l1_out);
        let positions = batch.n_pos;
        // Cells of a position in the batch, among the `BATCH` rows that the buffers hold.
        let real = |i: usize| i / rows % BATCH < positions;
        let l1_inputs = |t: &GpuTrainer| -> Result<_, Box<dyn std::error::Error>> {
            let inverse = t.ws.bucket_inverse_perm_dev.to_host_vec(&t.stream)?;
            let levels = t.qat_workspace().l1_inputs.to_host_vec(&t.stream)?;
            let floats = t.ws.combined_sorted.to_host_vec(&t.stream)?;
            let at = |p: usize| inverse[p] as usize * rows..(inverse[p] as usize + 1) * rows;
            let of = |p| (levels[at(p)].to_vec(), floats[at(p)].to_vec());
            Ok((0..positions).map(of).collect::<Vec<_>>())
        };
        t.configure_speed(SpeedOptions::default())?;
        t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?;
        assert!(!t.u8_activation());
        let bias = t.ft_b_qat.as_ref().unwrap().to_host_vec(&t.stream)?;
        // The sums are small enough for f16 to identify them.
        let sums: Vec<i32> = ft_output(t)?
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let bias = (bias[i % rows] * 255.0).round_ties_even();
                (((*v as f32) * 255.0).round_ties_even() + bias) as i32
            })
            .collect();
        for level in [-1, 0, 1, 254, 255, 256] {
            assert!(sums.contains(&level), "no activation at {level}");
        }
        let q: Vec<i32> = sums.iter().map(|&s| s.clamp(0, 255)).collect();
        let inputs = l1_inputs(t)?;
        let output = t.validate(&batch.as_ref(), 0.0, LOSS)?.net_output;
        let fused = l1_input_gradient_fused(l1_out);
        let bytes = SpeedOptions {
            ft_u8_activation: true,
            ..Default::default()
        };
        let mut bits: Option<Vec<u16>> = None;
        for options in [
            bytes.clone(),
            SpeedOptions {
                fuse_ft_forward_post: true,
                l1_skip_zero_shared: true,
                ..bytes.clone()
            },
            SpeedOptions {
                ft_grad_keep_norm_in_post: fused,
                l1_grad_from_levels: true,
                ft_dense_rows: Some(128),
                ..bytes.clone()
            },
            SpeedOptions {
                l1_skip_zero_shared: true,
                ft_grad_keep_norm_in_post: fused,
                l1_grad_from_levels: true,
                fuse_ft_forward_post: true,
                ft_dense_rows: Some(128),
                ft_update_interval: Some(3.into()),
                ..bytes.clone()
            },
        ] {
            t.configure_speed(options.clone())?;
            t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?;
            assert!(t.u8_activation());
            assert_eq!(t.fused_ft_post(), options.fuse_ft_forward_post);
            let got = ft_output_bytes(t)?;
            assert!((0..q.len()).all(|i| !real(i) || i32::from(got[i]) == q[i]));
            for ((got, got_floats), (want, want_floats)) in l1_inputs(t)?.iter().zip(&inputs) {
                assert!(got == want);
                assert!(options.l1_grad_from_levels || got_floats == want_floats);
            }
            let got = gradient_bits(t)?;
            assert!(bits.get_or_insert(got.clone()) == &got);
            if options.ft_grad_keep_norm_in_post && positions == BATCH {
                assert!(check_inline_norm(t)?);
            }
            assert_eq!(t.validate(&batch.as_ref(), 0.0, LOSS)?.net_output, output);
            t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?;
        }

        t.qat_prepare()?;
        let dy = t.l1_input_gradient_for_test(positions);
        t.qat_swap();
        let dy = dy?;
        let scale = t.ft_post_scale();
        let gradient_scale = FT_DFT_FP16_BASE_SCALE * positions as f32;
        let half = rows / 2;
        let mut expected_bias = vec![0.0_f64; rows];
        let mut nonzero = 0;
        for (i, &got) in bits.unwrap().iter().enumerate().filter(|(i, _)| real(*i)) {
            let (side, column) = (i / (BATCH * rows), i % rows);
            let partner = if column < half { i + half } else { i - half };
            let dy = dy[i / rows % BATCH * rows + side * half + column % half];
            let gradient = if (1..255).contains(&q[i]) {
                dy * (q[partner] as f32 / 255.0) * scale
            } else {
                0.0
            };
            expected_bias[column] += f64::from(gradient);
            let expected = (gradient * gradient_scale) as f16;
            nonzero += usize::from(expected != 0.0);
            assert!(
                expected.to_bits().abs_diff(got) <= 1,
                "gradient {i}: {expected:?} {:?}",
                f16::from_bits(got)
            );
        }
        assert!(nonzero > rows);
        let actual = t.ft_b_grad.to_host_vec(&t.stream)?;
        for (a, b) in actual.iter().zip(expected_bias) {
            assert!((f64::from(*a) - b).abs() <= 1e-6, "bias {a} {b}");
        }

        t.set_freeze_ft(true);
        t.configure_speed(bytes)?;
        t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?;
        t.set_freeze_ft(false);
        let got = ft_output_bytes(t)?;
        assert!((0..q.len()).all(|i| !real(i) || i32::from(got[i]) == q[i]));
        Ok(())
    }

    pub(in crate::trainer_layerstack) fn gradient_bits(
        t: &GpuTrainer,
    ) -> Result<Vec<u16>, Box<dyn std::error::Error>> {
        let mut bits = Vec::new();
        for side in [&t.ws.dft_stm_out_h, &t.ws.dft_nstm_out_h] {
            let values = side.as_ref().unwrap().to_host_vec(&t.stream)?;
            bits.extend(values[..BATCH * t.ws.ft_out].iter().map(|v| v.to_bits()));
        }
        Ok(bits)
    }

    /// Compares the norms from this step's inline parts with those read back from the gradient
    /// and with a sum in double precision. Returns whether the step wrote the parts.
    fn check_inline_norm(t: &GpuTrainer) -> Result<bool, Box<dyn std::error::Error>> {
        let Some((parts, stride)) = t.inline_ft_norm_parts() else {
            return Ok(false);
        };
        let ft_out = t.ws.ft_out;
        let inline = DeviceBuffer::<f32>::zeroed(&t.stream, BATCH)?;
        let read_back = DeviceBuffer::<f32>::zeroed(&t.stream, BATCH)?;
        // SAFETY: the parts and both gradients hold `BATCH` rows of this trainer's width.
        unsafe {
            cuda_launch! {
                kernel: ft_sampling_norm_finish, stream: t.stream, module: t.module,
                config: cfg_1d(BATCH), args: [slice(parts), slice(inline), BATCH as u32, stride]
            }?;
            cuda_launch! {
                kernel: ft_sampling_norm, stream: t.stream, module: t.module,
                config: LaunchConfig {
                    grid_dim: (BATCH.div_ceil(8) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                args: [slice(t.ws.dft_stm_out_h.as_ref().unwrap()),
                       slice(t.ws.dft_nstm_out_h.as_ref().unwrap()),
                       slice(read_back), BATCH as u32, ft_out as u32, 1_u32]
            }?;
        }
        let bits = gradient_bits(t)?;
        let (inline, read_back) = (
            inline.to_host_vec(&t.stream)?,
            read_back.to_host_vec(&t.stream)?,
        );
        assert!(inline.iter().any(|&v| v > 0.0));
        for i in 0..BATCH {
            let square: f64 = [i, i + BATCH]
                .into_iter()
                .flat_map(|row| &bits[row * ft_out..][..ft_out])
                .map(|&v| f64::from(f16::from_bits(v)).powi(2))
                .sum();
            let expected = square.sqrt();
            for norm in [inline[i], read_back[i]] {
                assert!(
                    (f64::from(norm) - expected).abs() <= 1e-6 * expected,
                    "norm {i}: {norm} {expected}"
                );
            }
        }
        Ok(true)
    }

    #[test]
    fn fused_ft_forward_post_matches_separate_bits() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(6)?;
        for (shape, freeze_ft) in [
            (shape(1536, 16, 512), false),
            (shape(1536, 16, 1536), false),
            (shape(1024, 16, 1024), false),
            (shape(640, 8, 64), false),
            (shape(512, 32, 64), true),
            (piece_shape(1536, 16), false),
            (piece_shape(2304, 32), false),
        ] {
            let mut t = integer_trainer(&ctx, shape)?;
            t.set_freeze_ft(freeze_ft);
            let mut batch = uneven_batch(&t);
            // An unused slot among the counted ones, which must not reach the bias of the sums.
            let position = batch.nnz.iter().position(|&nnz| nnz > 2).unwrap();
            let slot = position * t.feature_set.max_active() + 1;
            batch.stm_indices[slot] = -1;
            batch.nstm_indices[slot] = -1;
            for l1_grad_from_levels in [false, true] {
                let mut results = Vec::new();
                let mut l1_gradients = Vec::new();
                for fuse_ft_forward_post in [false, true] {
                    t.configure_speed(SpeedOptions {
                        l1_grad_from_levels,
                        fuse_ft_forward_post,
                        ..Default::default()
                    })?;
                    for side in [&t.ws.ft_stm_out_h, &t.ws.ft_nstm_out_h] {
                        memset_zero(&t.stream, side.as_ref().unwrap())?;
                    }
                    if let Some(workspace) = &t.qat_workspace {
                        memset_zero(&t.stream, &workspace.l1_inputs)?;
                    }
                    memset_zero(&t.stream, &t.ws.combined_sorted)?;
                    t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?;
                    let output: Vec<u16> = ft_output(&t)?.iter().map(|v| v.to_bits()).collect();
                    let (levels, floats) = l1_inputs(&t)?;
                    assert!(levels.iter().any(|&v| v > 100));
                    assert!(levels.contains(&0));
                    assert_eq!(floats.iter().all(|&v| v == 0.0), l1_grad_from_levels);
                    let gradient = gradient_bits(&t)?;
                    assert_eq!(gradient.iter().all(|&v| v == 0), freeze_ft);
                    l1_gradients.push(t.l1_w_grad.to_host_vec(&t.stream)?);
                    let validated = t.validate(&batch.as_ref(), 0.0, LOSS)?.net_output;
                    results.push((output, levels, floats, gradient, validated));
                }
                let name = format!("{shape:?} levels {l1_grad_from_levels}");
                assert!(results[0] == results[1], "{name}");
                assert_same_sums(&l1_gradients[1], &l1_gradients[0], &name);
            }
        }
        Ok(())
    }

    /// All speed options except --ft-dense-rows and --ft-update-interval together: a run that
    /// starts before either QAT resumes bit for bit.
    #[test]
    fn speed_options_resume_across_qat_start() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        for shape in [shape(FT_OUT, 16, 64), piece_shape(FT_OUT, 16)] {
            check_resume_across_qat_start(&ctx, shape)?;
        }
        Ok(())
    }

    fn check_resume_across_qat_start(
        ctx: &std::sync::Arc<CudaContext>,
        shape: Shape,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let create = || -> Result<GpuTrainer, Box<dyn std::error::Error>> {
            let mut t = trainer_with(ctx, shape, &LayerStackInit::default_uniform())?;
            t.set_skip_optimizer_for_test(false);
            t.ft_qa = FtQa::Qa255;
            t.ft_weight_clamp_i8 = true;
            t.threat_weight_clamp_i8 = shape.threat_width.is_some();
            t.ft_weight_clamp_i8_interval = Some(1);
            t.configure_qat(Some(crate::qat::QatMode::Dense))?;
            t.qat_warmup_steps = Some(1);
            t.configure_ft_sampling(0.5_f32, 7)?;
            t.configure_ft_i8(true)?;
            t.enable_l1_shared_from_buckets()?;
            t.configure_speed(SpeedOptions {
                l1_skip_zero_shared: true,
                ft_grad_keep_norm_in_post: true,
                l1_grad_from_levels: true,
                fuse_ft_forward_post: true,
                fuse_layerstack_tail: true,
                batch_dense_optimizer: true,
                ft_u8_activation: true,
                ..Default::default()
            })?;
            t.ft_weight_qat_start_sb = Some(2);
            Ok(t)
        };
        let mut t = create()?;
        // Identical positions keep the sums independent of the order of atomic updates.
        let mut batch = BatchData::smoke_dummy(BATCH, t.feature_set);
        batch.score.fill(500.0);
        batch.nnz.fill(4);
        let base = ft_interval::tests::second_block(t.feature_set);
        for side in [&mut batch.stm_indices, &mut batch.nstm_indices] {
            side.fill(-1);
            for row in side.chunks_exact_mut(t.feature_set.max_active()) {
                row[..4].copy_from_slice(&[0, 1, base, base + 1]);
            }
        }
        t.sync_ft_forward_weights()?;
        t.begin_ft_qat_superbatch(1)?;
        for (qat, step) in [(false, 0), (true, 1)] {
            assert_eq!((t.qat_active(), t.step_count), (qat, step));
            assert!(!t.fused_ft_post() && !t.u8_activation());
            assert_eq!(t.skips_zero_shared(), qat);
            assert!(t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?.is_finite());
        }
        let path =
            std::env::temp_dir().join(format!("tatara-speed-options-{}.ckpt", std::process::id()));
        t.save_raw_checkpoint(
            &path,
            1,
            &nnue_train::trainer::CheckpointProducer::run_id_only("speed-options"),
            None,
        )?;
        type State = (
            Vec<u32>,
            crate::trainer_layerstack::LayerStackRawCheckpointState,
        );
        let finish = |t: &mut GpuTrainer| -> Result<State, Box<dyn std::error::Error>> {
            t.begin_ft_qat_superbatch(2)?;
            assert!(t.fused_ft_post() && t.u8_activation());
            for _ in 0..2 {
                assert!(t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?.is_finite());
            }
            let output = t.validate(&batch.as_ref(), 0.0, LOSS)?.net_output;
            Ok((
                output.into_iter().map(f32::to_bits).collect(),
                t.raw_checkpoint_state_to_host()?,
            ))
        };
        let expected = finish(&mut t)?;
        drop(t);
        let mut resumed = create()?;
        resumed.load_raw_checkpoint(&path, false)?;
        std::fs::remove_file(path)?;
        resumed.sync_ft_forward_weights()?;
        assert!(finish(&mut resumed)? == expected);
        Ok(())
    }

    #[test]
    fn l1_grad_from_levels_matches_f64() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
        for l1_out in [16, 15, 48] {
            check_l1_grad_from_levels(integer_trainer(&ctx, shape(FT_OUT, l1_out, 64))?)?;
        }
        let without_threat = Shape {
            ft_out: 640,
            l1_out: 32,
            threat_width: None,
            packed: false,
        };
        check_l1_grad_from_levels(dense_qat_trainer(&ctx, without_threat, FtQa::Qa127)?)
    }

    fn check_l1_grad_from_levels(mut t: GpuTrainer) -> Result<(), Box<dyn std::error::Error>> {
        let (ft_out, l1_out) = (t.ws.ft_out, t.ws.l1_out);
        let valid = uneven_batch(&t);
        let mut invalid = uneven_batch(&t);
        invalid.bucket_idx[5] = -1;
        invalid.bucket_idx[9] = t.num_buckets as i32;
        let mut single = uneven_batch(&t);
        single.bucket_idx.fill(2);
        t.qat_warmup_steps = Some(1);
        // Steps that write the floating copy again must also clear its padding again.
        for (batch, qat) in [
            (&valid, true),
            (&invalid, false),
            (&valid, true),
            (&single, true),
            (&valid, false),
        ] {
            let mut results = Vec::new();
            for l1_grad_from_levels in [false, true] {
                t.configure_speed(SpeedOptions {
                    l1_grad_from_levels,
                    ..Default::default()
                })?;
                let stale = vec![f32::NAN; t.ws.combined_sorted.len()];
                t.ws.combined_sorted.copy_from_host(&t.stream, &stale)?;
                t.step_count = u64::from(qat);
                t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?;
                let floats = t.ws.combined_sorted.to_host_vec(&t.stream)?;
                let skipped = l1_grad_from_levels && qat;
                assert_eq!(floats.iter().all(|v| v.is_nan()), skipped);
                results.push((
                    t.l1_w_grad.to_host_vec(&t.stream)?,
                    t.l1_shared_weight_grad.to_host_vec(&t.stream)?,
                    gradient_bits(&t)?,
                ));
            }
            assert_eq!(results[0].2, results[1].2);
            if !qat {
                assert_same_sums(&results[1].0, &results[0].0, "bucket weight");
                assert_same_sums(&results[1].1, &results[0].1, "shared weight");
                continue;
            }
            let levels = t.qat_workspace().l1_inputs.to_host_vec(&t.stream)?;
            let dl1 = t.ws.dl1_total_sorted.to_host_vec(&t.stream)?;
            let buckets = t.ws.bucket_idx_sorted_dev.to_host_vec(&t.stream)?;
            let permutation = t.ws.bucket_perm_dev.to_host_vec(&t.stream)?;
            let mut expected = vec![[0.0_f64; 2]; t.l1_w_grad.len()];
            for (row, &bucket) in buckets.iter().enumerate() {
                if permutation[row] < 0 {
                    continue;
                }
                for o in 0..l1_out {
                    let base = (bucket as usize * l1_out + o) * ft_out;
                    let g = f64::from(dl1[row * l1_out + o]);
                    for i in 0..ft_out {
                        add_term(
                            &mut expected[base + i],
                            g * f64::from(levels[row * ft_out + i]) / 127.0,
                        );
                    }
                }
            }
            assert!(expected.iter().any(|cell| cell[0] != 0.0));
            for (i, (&actual, &[expected, magnitude])) in
                results[1].0.iter().zip(&expected).enumerate()
            {
                let error = (f64::from(actual) - expected).abs();
                assert!(
                    error <= 1e-6 * magnitude,
                    "{ft_out}x{l1_out} cell {i}: {actual} {expected}"
                );
            }
        }
        Ok(())
    }

    /// Buckets longer than one chunk, and lengths that end inside a tile. Padding rows hold NaN.
    #[test]
    fn l1_grad_from_levels_covers_long_buckets() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
        let t = trainer(&ctx)?;
        for l1_out in [16, 15] {
            check_long_buckets(&t, l1_out)?;
        }
        Ok(())
    }

    fn check_long_buckets(t: &GpuTrainer, l1_out: usize) -> Result<(), Box<dyn std::error::Error>> {
        const WIDTH: usize = 1536;
        const COUNTS: [usize; 5] = [600, 0, 65, 257, 1];
        let mut offsets = vec![0_u32];
        for count in COUNTS {
            offsets.push(offsets[offsets.len() - 1] + count.next_multiple_of(4) as u32);
        }
        let rows = *offsets.last().unwrap() as usize;
        let levels: Vec<i8> = (0..rows * WIDTH)
            .map(|i| (i * 7919 % 251 % 128) as i8)
            .collect();
        let mut gradients = vec![f32::NAN; rows * l1_out];
        let mut expected = vec![[0.0_f64; 2]; COUNTS.len() * l1_out * WIDTH];
        for (bucket, count) in COUNTS.into_iter().enumerate() {
            for row in offsets[bucket] as usize..offsets[bucket] as usize + count {
                for o in 0..l1_out {
                    let g = ((row * l1_out + o) * 37 % 101) as f32 / 50.0 - 1.0;
                    gradients[row * l1_out + o] = g;
                    let base = (bucket * l1_out + o) * WIDTH;
                    for (cell, &level) in expected[base..][..WIDTH]
                        .iter_mut()
                        .zip(&levels[row * WIDTH..][..WIDTH])
                    {
                        add_term(cell, f64::from(g) * f64::from(level) / 127.0);
                    }
                }
            }
        }
        let levels = DeviceBuffer::from_host(&t.stream, &levels)?;
        let gradients = DeviceBuffer::from_host(&t.stream, &gradients)?;
        let counts = DeviceBuffer::from_host(&t.stream, &COUNTS.map(|c| c as u32))?;
        let starts = DeviceBuffer::from_host(&t.stream, &offsets)?;
        let output = DeviceBuffer::<f32>::zeroed(&t.stream, expected.len())?;
        let chunks = (rows >> L1_LEVELS_GRAD_ROW_SHIFT) + COUNTS.len();
        let config = l1_levels_grad_config(WIDTH, chunks, l1_out);
        // SAFETY: the buffers above have the shapes the kernels read, and `rows` bounds every
        // bucket end.
        unsafe {
            if l1_out == 16 {
                cuda_launch! {
                    kernel: l1_weight_grad_from_levels, stream: t.stream, module: t.module,
                    config: config,
                    args: [slice(levels), slice(gradients), slice(starts), slice(counts),
                           slice(output), L1_LEVELS_GRAD_ROW_SHIFT, WIDTH as u32,
                           COUNTS.len() as u32]
                }
            } else {
                cuda_launch! {
                    kernel: l1_weight_grad_from_levels_tiled, stream: t.stream, module: t.module,
                    config: config,
                    args: [slice(levels), slice(gradients), slice(starts), slice(counts),
                           slice(output), L1_LEVELS_GRAD_ROW_SHIFT, WIDTH as u32,
                           COUNTS.len() as u32, l1_out as u32]
                }
            }
        }?;
        for (i, (actual, [expected, magnitude])) in output
            .to_host_vec(&t.stream)?
            .into_iter()
            .zip(expected)
            .enumerate()
        {
            let error = (f64::from(actual) - expected).abs();
            assert!(error <= 1e-6 * magnitude, "cell {i}: {actual} {expected}");
        }
        Ok(())
    }

    #[test]
    fn ft_post_grad_variants_match_the_full_kernel() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
        for shape in [
            shape(512, 16, 64),
            shape(512, 15, 64),
            shape(1152, 40, 64),
            Shape {
                ft_out: 640,
                l1_out: 64,
                threat_width: None,
                packed: false,
            },
        ] {
            check_ft_post_grad_variants(&ctx, shape).map_err(|e| format!("{shape:?}: {e}"))?;
        }
        Ok(())
    }

    fn check_ft_post_grad_variants(
        ctx: &std::sync::Arc<CudaContext>,
        shape: Shape,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut t = trainer_with(ctx, shape, &LayerStackInit::default_uniform())?;
        t.configure_qat(Some(crate::qat::QatMode::Dense))?;
        t.qat_warmup_steps = Some(1);
        t.configure_ft_sampling(0.5_f32, 7)?;
        t.sync_ft_forward_weights()?;
        let batch = batch(&t);
        for step in [0, 1] {
            let mut reference: Option<(Vec<u16>, Vec<f32>)> = None;
            for (l1_skip_zero_shared, ft_grad_keep_norm_in_post) in
                [(false, false), (true, false), (false, true), (true, true)]
            {
                t.configure_speed(SpeedOptions {
                    l1_skip_zero_shared,
                    ft_grad_keep_norm_in_post,
                    ..Default::default()
                })?;
                t.step_count = step;
                assert_eq!(t.qat_active(), step == 1);
                assert_eq!(t.skips_zero_shared(), l1_skip_zero_shared && step == 1);
                t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?;
                let bits = gradient_bits(&t)?;
                let bias = t.ft_b_grad.to_host_vec(&t.stream)?;
                let name =
                    format!("{shape:?} {step} {l1_skip_zero_shared} {ft_grad_keep_norm_in_post}");
                let (expected, expected_bias) =
                    reference.get_or_insert((bits.clone(), bias.clone()));
                assert!(&bits == expected, "{name}");
                assert!(bits.iter().any(|&v| v & 0x7fff != 0));
                for (a, b) in bias.iter().zip(expected_bias) {
                    assert!((a - *b).abs() <= 1e-6, "{name}: bias {a} != {b}");
                }
                assert_eq!(check_inline_norm(&t)?, ft_grad_keep_norm_in_post);
            }
        }
        Ok(())
    }

    /// Distinct learning rates and weight decays per group, large enough that a wrong one moves a
    /// weight by much more than rounding does.
    fn distinct_optim_groups() -> OptimGroupConfig {
        OptimGroupConfig::resolve(
            0.0,
            Some(0.2),
            Some(0.4),
            Some(0.6),
            Some(1.5),
            Some(2.0),
            Some(3.0),
        )
        .with_l1_lr_mult(Some(2.5))
        .with_l1_shared_weight_decay(Some(0.8))
    }

    type OptimizerState = Vec<(&'static str, [Vec<f32>; 4])>;

    /// Weights, moments and slow weights before and after three optimizer steps past the RAdam
    /// warm-up, the second of which is a lookahead step. Gradients are fixed values, so runs of
    /// the same configuration get the same input bits.
    fn run_optimizer(
        ctx: &std::sync::Arc<CudaContext>,
        shared_and_psqt: bool,
        norm_loss: Option<f32>,
        freeze_ft: bool,
        batch_dense_optimizer: bool,
    ) -> Result<[OptimizerState; 2], Box<dyn std::error::Error>> {
        let weights = |seed| LayerInit::uniform_abs(0.8, seed);
        let init = LayerStackInit {
            ft_w: LayerInit::uniform_abs(0.04, 3),
            ft_b: weights(5),
            l1_w: weights(7),
            l1_b: weights(11),
            l1_shared_weight: weights(13),
            l1_shared_bias: weights(17),
            l2_w: weights(19),
            l2_b: weights(23),
            l3_w: weights(29),
            l3_b: weights(31),
            ..LayerStackInit::default_uniform()
        };
        let spec = FeatureSet::HalfKaHmMerged.spec();
        let (head, l1, l2, buckets) = if shared_and_psqt {
            (LayerStackHead::SplitSkip, 15, 32, 5)
        } else {
            (LayerStackHead::DenseConcat, 32, 64, 3)
        };
        let psqt: Vec<f32> = (0..spec.ft_in() * buckets)
            .map(|i| (i % 29) as f32 * 0.05 - 0.7)
            .collect();
        let mut t = GpuTrainer::new(
            ctx,
            BATCH,
            128,
            l1,
            l2,
            head,
            buckets,
            BucketMode::ProgressKpAbs,
            PrecisionFlags::default(),
            spec,
            OptimizerKind::Ranger,
            distinct_optim_groups(),
            norm_loss,
            shared_and_psqt.then_some(&psqt[..]),
            &init,
        )?;
        if shared_and_psqt {
            t.enable_stack_shared_delta()?;
            let fill =
                |n: usize| -> Vec<f32> { (0..n).map(|i| (i % 13) as f32 * 0.05 - 0.27).collect() };
            let (l2_in, l3_in) = (t.ws.l2_in(), t.ws.l3_in());
            t.set_stack_shared_delta_for_test(
                &fill(l2 * l2_in),
                &fill(l2),
                &fill(l3_in),
                &fill(1),
            )?;
        }
        t.initialize_lookahead_from_master()?;
        t.set_freeze_ft(freeze_ft);
        t.configure_speed(SpeedOptions {
            batch_dense_optimizer,
            ..Default::default()
        })?;
        t.sync_ft_forward_weights()?;
        let state = |t: &GpuTrainer| -> Result<OptimizerState, Box<dyn std::error::Error>> {
            t.raw_ckpt_group_sources()
                .iter()
                .filter(|group| group.name != "ft_w")
                .map(|group| {
                    let (w, m, v, slow) = group.to_host(&t.stream)?;
                    Ok((group.name, [w, m, v, slow].map(|field| field.to_vec())))
                })
                .collect()
        };
        let before = state(&t)?;
        t.step_count = 167 * RANGER_K - 2;
        let batch = BatchData::smoke_dummy(BATCH, spec);
        for step in 0..3 {
            t.set_skip_optimizer_for_test(true);
            t.step(&batch.as_ref(), 1e-2, 0.0, LOSS)?;
            let mut gradients = vec![
                &mut t.ft_b_grad,
                &mut t.l1_w_grad,
                &mut t.l1_b_grad,
                &mut t.l1_shared_weight_grad,
                &mut t.l1_shared_bias_grad,
                &mut t.l2_w_grad,
                &mut t.l2_b_grad,
                &mut t.l3_w_grad,
                &mut t.l3_b_grad,
            ];
            if let Some(psqt) = &mut t.psqt {
                gradients.push(&mut psqt.w_grad);
            }
            if let Some(shared) = &mut t.stack_shared_delta {
                for layer in [&mut shared.l2, &mut shared.l3] {
                    gradients.extend([&mut layer.w_grad, &mut layer.b_grad]);
                }
            }
            for (tensor, gradient) in gradients.into_iter().enumerate() {
                let values: Vec<f32> = (0..gradient.len())
                    .map(|i| ((i * 31 + tensor * 7 + step * 5) % 17) as f32 * 1e-3 - 7e-3)
                    .collect();
                gradient.copy_from_host(&t.stream, &values)?;
            }
            let mut start = std::time::Instant::now();
            let batch = batch.as_ref();
            let mut context = StepContext::new(
                &t,
                &batch,
                StepOptions {
                    lr: 1e-2,
                    wdl_lambda: WdlBlend::default(),
                    loss: LOSS,
                    validate: false,
                    forward_output: false,
                    profile_step: false,
                    prof_t0: &mut start,
                },
            )?;
            t.optimizer_step(&mut context)?;
        }
        assert_eq!(t.dense_optimizer.is_some(), batch_dense_optimizer);
        if let Some(scratch) = &t.dense_optimizer {
            let norms = scratch.norms.to_host_vec(&t.stream)?;
            assert_eq!(norms.iter().any(|&n| n != 0.0), norm_loss.is_some());
        }
        Ok([before, state(&t)?])
    }

    #[test]
    fn batched_dense_optimizer_matches_separate_updates() -> Result<(), Box<dyn std::error::Error>>
    {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
        for (shared_and_psqt, norm_loss, freeze_ft) in [
            (false, None, false),
            (true, Some(0.1), false),
            (true, Some(0.1), true),
        ] {
            let run = |batched| run_optimizer(&ctx, shared_and_psqt, norm_loss, freeze_ft, batched);
            let [initial, separate] = run(false)?;
            let [_, batched] = run(true)?;
            // PSQT adds one tensor, and the shared L2 and L3 parts add four.
            assert_eq!(separate.len(), if shared_and_psqt { 14 } else { 9 });
            for (((name, start), (_, a)), (_, b)) in initial.iter().zip(&separate).zip(&batched) {
                let case = format!("{shared_and_psqt} {norm_loss:?} {freeze_ft} {name}");
                let frozen = freeze_ft && matches!(*name, "ft_b" | "psqt_w");
                let movement = |w: &[f32]| {
                    w.iter()
                        .zip(&start[0])
                        .fold(0.0_f32, |m, (w, s)| m.max((w - s).abs()))
                };
                if frozen {
                    assert_eq!((movement(&a[0]), movement(&b[0])), (0.0, 0.0), "{case}");
                    continue;
                }
                let moved = movement(&a[0]);
                assert!(moved > 1e-4 && movement(&b[0]) > 1e-4, "{case}: {moved}");
                // The moments depend on the gradients alone.
                assert!(a[1] == b[1] && a[2] == b[2], "{case}: moments");
                for field in [0, 3] {
                    for (i, (&x, &y)) in a[field].iter().zip(&b[field]).enumerate() {
                        let limit = 1e-5 * moved + 4.0 * f32::EPSILON * x.abs();
                        assert!((x - y).abs() <= limit, "{case}[{field}][{i}]: {x} {y}");
                    }
                }
            }
        }
        Ok(())
    }

    /// Reads the gradients and weights that a step changes, apart from the FT weight table.
    fn trained_state(t: &GpuTrainer) -> Result<NamedTensors, Box<dyn std::error::Error>> {
        let mut state = Vec::new();
        for (name, buffer) in [
            ("ft_b gradient", &t.ft_b_grad),
            ("l1_w gradient", &t.l1_w_grad),
            ("l1_b gradient", &t.l1_b_grad),
            ("l1_shared_weight gradient", &t.l1_shared_weight_grad),
            ("l1_shared_bias gradient", &t.l1_shared_bias_grad),
            ("l2_w gradient", &t.l2_w_grad),
            ("l2_b gradient", &t.l2_b_grad),
            ("l3_w gradient", &t.l3_w_grad),
            ("l3_b gradient", &t.l3_b_grad),
            ("ft_w", &t.ft_w),
            ("ft_b", &t.ft_b),
            ("l1_w", &t.l1_w),
            ("l1_b", &t.l1_b),
            ("l1_shared_weight", &t.l1_shared_weight),
            ("l1_shared_bias", &t.l1_shared_bias),
            ("l2_w", &t.l2_w),
            ("l2_b", &t.l2_b),
            ("l3_w", &t.l3_w),
            ("l3_b", &t.l3_b),
        ] {
            state.push((name, buffer.to_host_vec(&t.stream)?));
        }
        // The fused optimizer reads the FT weight gradient only in the rows of this batch.
        let active = t.ws.ft_active_rows.to_host_vec(&t.stream)?;
        let gradient = t.ft_w_grad.to_host_vec(&t.stream)?;
        let (ft_out, base) = (t.ws.ft_out, t.feature_set.base_ft_in());
        let width = t.feature_set.threat_width(ft_out);
        let (pieces, threats) = gradient.split_at(base * ft_out);
        for (name, rows, width, active) in [
            ("piece ft_w gradient", pieces, ft_out, &active[..base]),
            ("Threat ft_w gradient", threats, width, &active[base..]),
        ] {
            if active.is_empty() {
                continue;
            }
            let mut read = vec![0.0; active.len() * width];
            for row in (0..active.len()).filter(|&row| active[row] != 0) {
                let cells = row * width..(row + 1) * width;
                read[cells.clone()].copy_from_slice(&rows[cells]);
            }
            state.push((name, read));
        }
        Ok(state)
    }

    /// All speed options except --ft-dense-rows and --ft-update-interval together against the
    /// same run without them. A third run adds --ft-dense-rows. The options replace products that
    /// may round their inputs to TF32, so the reference takes the FP32 ones.
    #[test]
    fn speed_options_together_match_the_default_run() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(6)?;
        check_speed_options_together(&ctx, shape(512, 16, 64))?;
        check_speed_options_together(&ctx, shape(640, 32, 64))?;
        check_speed_options_together(&ctx, piece_shape(512, 16))
    }

    fn check_speed_options_together(
        ctx: &std::sync::Arc<CudaContext>,
        shape: Shape,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let together = SpeedOptions {
            l1_skip_zero_shared: true,
            ft_grad_keep_norm_in_post: true,
            batch_dense_optimizer: true,
            l1_grad_from_levels: true,
            fuse_ft_forward_post: true,
            fuse_layerstack_tail: true,
            ..Default::default()
        };
        let mut trainers = Vec::new();
        for options in [
            SpeedOptions::default(),
            together.clone(),
            SpeedOptions {
                ft_dense_rows: Some(128),
                ..together
            },
        ] {
            let mut t = integer_trainer(ctx, shape)?;
            t.set_skip_optimizer_for_test(false);
            t.optim_groups = distinct_optim_groups();
            t.norm_loss_factor = Some(0.1);
            t.norm_scratch = DeviceBuffer::zeroed(&t.stream, shape.ft_out)?;
            // Weights of several quantization levels carry gradients through every layer.
            for (weights, period) in [(&mut t.l2_w, 19), (&mut t.l3_w, 17)] {
                let values: Vec<f32> = (0..weights.len())
                    .map(|i| (i * 7 % period) as f32 * 0.03 - 0.25)
                    .collect();
                weights.copy_from_host(&t.stream, &values)?;
            }
            t.initialize_lookahead_from_master()?;
            t.tf32 = !trainers.is_empty();
            t.configure_speed(options)?;
            trainers.push(t);
        }
        let initial = trained_state(&trainers[0])?;
        let full = uneven_batch(&trainers[0]);
        let mut other = uneven_batch(&trainers[0]);
        for (i, bucket) in other.bucket_idx.iter_mut().enumerate() {
            *bucket = [1, 1, 1, 3, 1, 0, 1][i % 7];
            other.score[i] = 700.0 - i as f32 * 23.0;
        }
        // The buffers after the first 48 rows keep the values of the preceding batch.
        let short = shortened(uneven_batch(&trainers[0]), 48);
        let loss = crate::arch::SMOKE_LOSS_WRM;
        for (step, batch) in [&full, &other, &short].into_iter().enumerate() {
            let mut results = Vec::new();
            for (enabled, t) in trainers.iter_mut().enumerate() {
                let applies = t.fused_tail_applies(
                    &batch.as_ref(),
                    &StepOptions {
                        lr: 0.0,
                        wdl_lambda: WdlBlend::default(),
                        loss,
                        validate: false,
                        forward_output: false,
                        profile_step: false,
                        prof_t0: &mut std::time::Instant::now(),
                    },
                );
                assert_eq!((applies, t.fused_ft_post()), (enabled > 0, enabled > 0));
                assert_eq!(t.inline_ft_norm_parts().is_some(), enabled > 0);
                assert_eq!(t.skips_zero_shared(), enabled > 0);
                assert_eq!(t.dense_optimizer.is_some(), enabled > 0);
                t.step(&batch.as_ref(), 1e-3, 0.3, loss)?;
                assert_eq!(t.dense_rows.is_some(), enabled == 2);
                if let Some(dense) = &t.dense_rows {
                    let rest = dense.lists[0].to_host_vec(&t.stream)?;
                    let moved = batch.stm_indices.iter().zip(&rest);
                    assert!(moved.filter(|&(&f, &rest)| f >= 0 && rest < 0).count() > 0);
                }
                let mean = t.loss_acc.to_host_vec(&t.stream)?[0];
                let factors = t
                    .sampling
                    .as_ref()
                    .unwrap()
                    .gather_factors_for_test(&t.stream, batch.n_pos)?;
                let state = trained_state(t)?;
                let validated = t.validate(&full.as_ref(), 0.3, loss)?;
                results.push((mean, factors, state, validated));
            }
            let (expected, others) = results.split_first().unwrap();
            // The matrix product rounds the sampling factors to FP16.
            for ((run, tolerance), actual) in [("together", 1e-4), ("with dense rows", 2e-3)]
                .into_iter()
                .zip(others)
            {
                let case = format!("{shape:?} {run} step {step}");
                assert!(expected.0 > 0.0);
                assert!((expected.0 - actual.0).abs() <= 1e-6 * expected.0, "{case}");
                assert!(expected.1.contains(&0.0) && expected.1.iter().any(|&f| f > 0.0));
                for (a, b) in expected.1.iter().zip(&actual.1) {
                    assert!((a - b).abs() <= 1e-5 * a, "{case} factor {a} {b}");
                }
                for (i, ((name, a), (_, b))) in expected.2.iter().zip(&actual.2).enumerate() {
                    let size = |values: &[f32]| values.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
                    // Gradients compare with their largest cell, weights with their movement.
                    let scale = if name.ends_with("gradient") {
                        size(a)
                    } else {
                        let moved: Vec<f32> =
                            a.iter().zip(&initial[i].1).map(|(w, s)| w - s).collect();
                        size(&moved)
                    };
                    assert!(scale > 0.0, "{case} {name}");
                    for (j, (x, y)) in a.iter().zip(b).enumerate() {
                        assert!(
                            (x - y).abs() <= tolerance * scale + 4.0 * f32::EPSILON * x.abs(),
                            "{case} {name}[{j}]: {x} {y} {scale}"
                        );
                    }
                }
                let (a, b) = (&expected.3, &actual.3);
                assert!((a.loss - b.loss).abs() <= 1e-5 * a.loss, "{case}");
                assert_eq!(b.net_output.len(), BATCH);
                for (x, y) in a.net_output.iter().zip(&b.net_output) {
                    assert!((x - y).abs() <= 1e-3, "{case}: output {x} {y}");
                }
            }
        }
        Ok(())
    }

    const TAIL_BATCH: usize = 1024;

    /// (L1 outputs, L2 outputs, buckets)
    type TailShape = (usize, usize, usize);

    fn tail_trainer(
        ctx: &std::sync::Arc<CudaContext>,
        (l1, l2, buckets): TailShape,
    ) -> Result<GpuTrainer, Box<dyn std::error::Error>> {
        let mut t = GpuTrainer::new(
            ctx,
            TAIL_BATCH,
            128,
            l1,
            l2,
            LayerStackHead::DenseConcat,
            buckets,
            BucketMode::ProgressKpAbs,
            PrecisionFlags::default(),
            FeatureSet::HalfKp.spec(),
            OptimizerKind::RAdam,
            OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
            None,
            None,
            &LayerStackInit::default_uniform(),
        )?;
        let mut weights = t.to_layerstack_weights()?;
        weights.ft_b.fill(0.5);
        // Biases spread the outputs over the zero, linear and saturated ranges.
        for (i, value) in weights.l1_b.iter_mut().enumerate() {
            *value = (2 * (i as i32 % 8) - 7) as f32 / 6.0;
        }
        for (i, value) in weights.l2_b.iter_mut().enumerate() {
            *value = (2 * (i as i32 % 9) - 7) as f32 / 7.0;
        }
        for (i, value) in weights.l3_w.iter_mut().enumerate() {
            *value = (i as i32 % 13 - 6) as f32 / 64.0;
        }
        for (i, value) in weights.l3_b.iter_mut().enumerate() {
            *value = 0.033 * i as f32;
        }
        t.load_layerstack_weights(&weights)?;
        t.configure_qat(Some(crate::qat::QatMode::Dense))?;
        t.sync_ft_forward_weights()?;
        Ok(t)
    }

    /// With 16 buckets, bucket 0 and most others are empty or smaller than a block, and bucket 7
    /// spans several blocks. Fewer buckets wrap around. The rows of a bucket are scattered over
    /// the batch.
    fn tail_batch(buckets: usize) -> BatchDataOwned {
        let mut batch = BatchData::smoke_dummy(TAIL_BATCH, FeatureSet::HalfKp.spec());
        for i in 0..TAIL_BATCH {
            let k = i * 389 % TAIL_BATCH;
            batch.bucket_idx[i] = match k {
                0..5 => 1,
                5..70 => 2,
                70..133 => 4,
                133..611 => 7,
                611..612 => 9,
                _ => 10 + (k % 6) as i32,
            } % buckets as i32;
            batch.score[i] = (i * 37 % 4001) as f32 - 2000.0;
            batch.wdl[i] = [0.0, 0.5, 1.0, -1.0][i % 4];
        }
        batch
    }

    fn extended_loss() -> LossKind {
        let mut loss = crate::arch::SMOKE_LOSS_WRM;
        if let LossKind::Wrm {
            pow_exp,
            qp_asymmetry,
            weight_boost_w1,
            ..
        } = &mut loss
        {
            (*pow_exp, *qp_asymmetry, *weight_boost_w1) = (2.5, 0.2, 1.5);
        }
        loss
    }

    fn tail_losses() -> [(LossKind, WdlBlend); 3] {
        let jitter = WdlBlend {
            lambda: 0.4,
            sample_std: 0.3,
            sample_key: 0x1234_5678_9abc,
            clamp: true,
        };
        [
            (
                LossKind::Sigmoid { scale: 1.0 / 600.0 },
                WdlBlend::from(0.3),
            ),
            (crate::arch::SMOKE_LOSS_WRM, jitter),
            (extended_loss(), jitter),
        ]
    }

    struct TailResult {
        rows: [Vec<f32>; 3],
        gradients: [Vec<f32>; 4],
        l1_gradient: Vec<f32>,
        loss: f64,
    }

    fn run_tail(
        t: &mut GpuTrainer,
        batch: &BatchDataOwned,
        (loss, wdl): (LossKind, WdlBlend),
        fuse_layerstack_tail: bool,
    ) -> Result<TailResult, Box<dyn std::error::Error>> {
        t.configure_speed(SpeedOptions {
            fuse_layerstack_tail,
            ..Default::default()
        })?;
        for buffer in [
            &mut t.ws.net_output,
            &mut t.ws.dy_net_output,
            &mut t.ws.dl1_total,
            &mut t.ws.dl2_out,
        ] {
            let stale = vec![f32::NAN; buffer.len()];
            buffer.copy_from_host(&t.stream, &stale)?;
        }
        t.step(&batch.as_ref(), 1e-3, wdl, loss)?;
        let read = |buffer: &DeviceBuffer<f32>| buffer.to_host_vec(&t.stream);
        // The fused kernel does not write this intermediate gradient.
        assert_eq!(read(&t.ws.dl2_out)?[0].is_nan(), fuse_layerstack_tail);
        Ok(TailResult {
            rows: [
                read(&t.ws.net_output)?,
                read(&t.ws.dy_net_output)?,
                read(&t.ws.dl1_total)?,
            ],
            gradients: [
                read(&t.l2_w_grad)?,
                read(&t.l2_b_grad)?,
                read(&t.l3_w_grad)?,
                read(&t.l3_b_grad)?,
            ],
            l1_gradient: read(&t.l1_w_grad)?,
            loss: t.loss_acc.to_host_vec(&t.stream)?[0],
        })
    }

    /// Sums the L2 and L3 gradients of the last separate step in double precision. Each cell
    /// holds the sum of the terms and of their magnitudes, which bounds the rounding error.
    fn tail_reference(
        t: &GpuTrainer,
        batch: &BatchDataOwned,
    ) -> Result<Vec<Vec<[f64; 2]>>, Box<dyn std::error::Error>> {
        fn add(cell: &mut [f64; 2], term: f64) {
            cell[0] += term;
            cell[1] += term.abs();
        }
        let mut sums = Vec::new();
        for (layer, outputs) in t
            .l2_l3_weight_grads_to_host_for_test()?
            .iter()
            .zip([t.ws.l2_out, 1])
        {
            let inputs = layer.input.len() / TAIL_BATCH;
            let mut weight = vec![[0.0; 2]; t.num_buckets * outputs * inputs];
            let mut bias = vec![[0.0; 2]; t.num_buckets * outputs];
            for (row, &bucket) in batch.bucket_idx.iter().enumerate() {
                for output in 0..outputs {
                    let cell = bucket as usize * outputs + output;
                    let gradient = f64::from(layer.output_grad[row * outputs + output]);
                    add(&mut bias[cell], gradient);
                    for i in 0..inputs {
                        let input = f64::from(layer.input[row * inputs + i]);
                        add(&mut weight[cell * inputs + i], gradient * input);
                    }
                }
            }
            sums.extend([weight, bias]);
        }
        Ok(sums)
    }

    #[test]
    fn fused_layerstack_tail_matches_separate_kernels() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(2)?;
        for shape in [(16, 64, 16), (32, 32, 9), (80, 64, 16)] {
            let batch = tail_batch(shape.2);
            let mut t = tail_trainer(&ctx, shape)?;
            t.set_skip_optimizer_for_test(true);
            t.wdl_ignore_draws = true;
            for (case, loss) in tail_losses().into_iter().enumerate() {
                let separate = run_tail(&mut t, &batch, loss, false)?;
                let reference = tail_reference(&t, &batch)?;
                let fused = run_tail(&mut t, &batch, loss, true)?;
                let names = ["output", "output gradient", "L1 gradient"];
                for ((name, got), want) in names.iter().zip(&fused.rows).zip(&separate.rows) {
                    for (i, (a, b)) in got.iter().zip(want).enumerate() {
                        assert!(a.is_finite());
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{shape:?} {case} {name}[{i}]: {a} {b}"
                        );
                    }
                }
                let names = ["L2 weight", "L2 bias", "L3 weight", "L3 bias"];
                for (i, name) in names.iter().enumerate() {
                    assert!(reference[i].iter().any(|cell| cell[0] != 0.0), "{name}");
                    for (path, result) in [("separate", &separate), ("fused", &fused)] {
                        assert_eq!(result.gradients[i].len(), reference[i].len());
                        for (cell, (&got, [want, magnitude])) in
                            result.gradients[i].iter().zip(&reference[i]).enumerate()
                        {
                            assert!(
                                (f64::from(got) - want).abs() <= 1e-6 * magnitude,
                                "{path} {shape:?} {case} {name}[{cell}]: {got} {want} {magnitude}"
                            );
                        }
                    }
                }
                let largest = separate
                    .l1_gradient
                    .iter()
                    .fold(0.0_f32, |m, v| m.max(v.abs()));
                assert!(largest > 0.0);
                for (a, b) in fused.l1_gradient.iter().zip(&separate.l1_gradient) {
                    assert!((a - b).abs() <= 1e-5 * largest, "L1 weight: {a} {b}");
                }
                assert!((fused.loss - separate.loss).abs() <= 1e-12 * separate.loss);
                assert!(separate.loss > 0.0);
            }
        }
        Ok(())
    }

    #[test]
    fn gpu_fast_paths_enables_only_options_that_the_trainer_accepts()
    -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
        let requested = |t: &GpuTrainer| FastPath::ALL.map(|path| path.requested(&t.speed));
        let enable = |t: &mut GpuTrainer, ft_start| -> Result<(), Box<dyn std::error::Error>> {
            let expansion = t.expand_fast_paths(SpeedOptions::default(), ft_start, 100, &[]);
            t.configure_speed(expansion.options)
        };
        for (shape, left_out, gather) in [
            (shape(FT_OUT, 16, 64), &[][..]),
            (piece_shape(FT_OUT, 16), &[]),
            (shape(FT_OUT, 24, 64), &[FastPath::FuseLayerstackTail]),
            (shape(FT_OUT, 80, 64), &[FastPath::FtGradKeepNormInPost]),
        ]
        .into_iter()
        .flat_map(|(shape, left_out)| {
            [PartialGather::Tile, PartialGather::Interleaved].map(|g| (shape, left_out, g))
        }) {
            let mut t = integer_trainer(&ctx, shape)?;
            t.force_gather_for_test(gather)?;
            enable(&mut t, None)?;
            let expected = FastPath::ALL.map(|path| {
                path != FastPath::L1SkipZeroShared
                    && (path != FastPath::FtGradGatherI8 || gather.is_interleaved())
                    && !left_out.contains(&path)
            });
            assert_eq!(requested(&t), expected, "{shape:?} {gather:?}");
            assert!(t.speed_option_notes(1, 10).is_empty(), "{shape:?}");
            let batch = batch(&t);
            assert!(t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?.is_finite());
        }
        let mut t = trainer_with(
            &ctx,
            shape(FT_OUT, 16, 64),
            &LayerStackInit::default_uniform(),
        )?;
        enable(&mut t, None)?;
        assert_eq!(
            requested(&t),
            FastPath::ALL.map(|path| matches!(
                path,
                FastPath::BatchDenseOptimizer | FastPath::FtLazyMoments
            ))
        );
        let error = t
            .configure_speed(SpeedOptions {
                l1_skip_zero_shared: true,
                ft_grad_keep_norm_in_post: true,
                batch_dense_optimizer: true,
                fuse_ft_forward_post: true,
                ft_u8_activation: true,
                l1_grad_from_levels: true,
                fuse_layerstack_tail: true,
                ..Default::default()
            })
            .unwrap_err()
            .to_string();
        let flags: Vec<_> = error
            .lines()
            .filter_map(|line| line.strip_prefix("- ")?.split(' ').next())
            .collect();
        assert_eq!(
            flags,
            [
                "--l1-skip-zero-shared",
                "--ft-grad-keep-norm-in-post",
                "--fuse-ft-forward-post",
                "--ft-u8-activation",
                "--l1-grad-from-levels",
                "--fuse-layerstack-tail"
            ]
        );

        let mut t = dense_qat_trainer(&ctx, shape(FT_OUT, 16, 64), FtQa::Qa255)?;
        t.configure_ft_i8(true)?;
        for (ft_start, skips) in [(None, false), (Some(1), false), (Some(2), true)] {
            let options = t
                .expand_fast_paths(SpeedOptions::default(), ft_start, 100, &[])
                .options;
            assert_eq!(options.l1_skip_zero_shared, skips, "{ft_start:?}");
            assert!(options.fuse_ft_forward_post && options.ft_u8_activation);
        }
        Ok(())
    }
}
