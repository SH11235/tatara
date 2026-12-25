use super::*;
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
/// L1 sizes with an instantiation of the fused layer stack tail.
const FUSED_TAIL_L1_OUTPUTS: [usize; 5] = [16, 32, 48, 64, 80];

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
            // SAFETY: the integer forward requires half widths divisible by eight, so no thread
            // crosses a half. The order and the inverse permutation map each position to its
            // own output and sorted row.
            unsafe {
                cuda_launch! {
                    kernel: partial_ft_forward_post_column_tile_i8,
                    stream: self.stream, module: self.module, config: config,
                    args: [slice(weights), slice(indices), slice(self.ws.nnz_dev), slice(output),
                           slice(self.partial_ft_shape), batch_order, slice(self.ws.ft_order),
                           slice(bias), slice(self.ws.bucket_inverse_perm_dev),
                           slice(self.ws.combined_sorted), slice(self.qat_workspace().l1_inputs),
                           combined_offset, u32::from(write_combined)]
                }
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

    /// Enables the training speed options. Call after QAT, FT sampling, the integer FT forward,
    /// the king auxiliary loss and FT freezing are configured. An error lists every unmet
    /// condition, and leaves the options to be configured again.
    pub(crate) fn configure_speed(
        &mut self,
        options: SpeedOptions,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut unmet = Vec::new();
        let sampled = self.sampling.is_some();
        let rows = self.ws.ft_out;
        let l1_out = self.ws.l1_out;
        let dense_qat = self.qat_mode == crate::qat::QatMode::Dense;
        // The separate backward kernels skip the shared product only when the shared gradient
        // comes from the buckets.
        let skips_shared = l1_input_gradient_fused(l1_out) || self.l1_effective_params.is_some();
        if options.l1_skip_zero_shared && !(dense_qat && self.ft_fp16_out && skips_shared) {
            unmet.push(format!("--l1-skip-zero-shared requires --qat dense and --ft-fp16-out, and above {FT_POST_FROM_L1_MAX_OUTPUTS} L1 outputs also --l1-shared-from-buckets true"));
        }
        if options.ft_grad_keep_norm_in_post
            && !(self.ft_fp16_out && sampled && l1_input_gradient_fused(l1_out))
        {
            unmet.push(format!("--ft-grad-keep-norm-in-post requires --ft-grad-keep below 1, --ft-fp16-out and at most {FT_POST_FROM_L1_MAX_OUTPUTS} L1 outputs"));
        }
        if options.fuse_ft_forward_post && !(dense_qat && self.ft_i8_clamp) {
            unmet.push("--fuse-ft-forward-post requires --qat dense and --ft-i8-clamp".into());
        }
        if options.l1_grad_from_levels
            && !(dense_qat && self.ft_fp16_out && self.l1_effective_params.is_some())
        {
            unmet.push("--l1-grad-from-levels requires --qat dense, --ft-fp16-out and --l1-shared-from-buckets true".into());
        }
        if options.fuse_layerstack_tail
            && !(dense_qat
                && self.ws.head == LayerStackHead::DenseConcat
                && FUSED_TAIL_L1_OUTPUTS.contains(&self.ws.l1_out)
                && self.ws.l2_out <= 64)
        {
            unmet.push("--fuse-layerstack-tail requires --qat dense, the dense-concat head, 16, 32, 48, 64 or 80 L1 outputs and at most 64 L2 outputs".into());
        }
        self.dense_optimizer = options
            .batch_dense_optimizer
            .then(|| {
                let stacks = self.num_buckets * (self.ws.l1_out + self.ws.l2_out + 1);
                let shared_and_biases = self.ws.l1_out + 5;
                DenseOptimizerScratch::new(&self.stream, stacks + shared_and_biases)
            })
            .transpose()?;
        self.ft_norm_parts = options
            .ft_grad_keep_norm_in_post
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
        self.ft_interval = collect_unmet(
            &mut unmet,
            self.new_ft_interval(options.ft_update_interval.unwrap_or(1)),
        )?;
        if !unmet.is_empty() {
            return Err(UnmetConditions(unmet).into());
        }
        self.speed = options;
        Ok(())
    }

    /// Notes on requested options that do not act on every step of a run of `steps` optimizer
    /// updates that starts at superbatch `start_superbatch`. Call after FT weight QAT is set up.
    pub(crate) fn speed_option_notes(&self, start_superbatch: u64, steps: u64) -> Vec<String> {
        let o = &self.speed;
        let mut notes = Vec::new();
        if self.freeze_ft {
            for (requested, flag) in [
                (o.l1_skip_zero_shared, "--l1-skip-zero-shared"),
                (o.ft_grad_keep_norm_in_post, "--ft-grad-keep-norm-in-post"),
            ] {
                if requested {
                    notes.push(format!(
                        "{flag} is inactive for the whole run: --freeze-ft computes no FT gradient"
                    ));
                }
            }
        } else if o.ft_grad_keep_norm_in_post && self.king_aux_weight != 0.0 {
            notes.push(
                "--ft-grad-keep-norm-in-post is inactive for the whole run: --king-aux-weight \
                 changes the gradient after its norm would be taken"
                    .into(),
            );
        }
        let fused_input_gradient = l1_input_gradient_fused(self.ws.l1_out);
        if o.l1_skip_zero_shared && !self.freeze_ft && !fused_input_gradient {
            notes.push(format!(
                "--l1-skip-zero-shared is inactive for the whole run: above \
                 {FT_POST_FROM_L1_MAX_OUTPUTS} L1 outputs --l1-shared-from-buckets already skips \
                 the product"
            ));
        }
        let warmup = self.qat_warmup_steps.filter(|_| !self.qat_active());
        let ft_start = self.ft_weight_qat_start_sb.filter(|&start| {
            self.partial_forward != PartialForward::ColumnTileI8 && start > start_superbatch
        });
        for (requested, flag, needs_ft_qat) in [
            (
                o.l1_skip_zero_shared && !self.freeze_ft && fused_input_gradient,
                "--l1-skip-zero-shared",
                false,
            ),
            (o.l1_grad_from_levels, "--l1-grad-from-levels", false),
            (o.fuse_layerstack_tail, "--fuse-layerstack-tail", false),
            (o.fuse_ft_forward_post, "--fuse-ft-forward-post", true),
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
mod tests {
    use super::*;
    use nnue_train::init::LayerInit;
    use shogi_features::{FeatureSet, ThreatProfile};

    const BATCH: usize = 64;
    const FT_OUT: usize = 512;
    type NamedTensors = Vec<(&'static str, Vec<f32>)>;

    #[derive(Clone, Copy, Debug)]
    struct Shape {
        ft_out: usize,
        l1_out: usize,
        /// `None` for a feature set without Threat.
        threat_width: Option<usize>,
    }

    const fn shape(ft_out: usize, l1_out: usize, threat_width: usize) -> Shape {
        Shape {
            ft_out,
            l1_out,
            threat_width: Some(threat_width),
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
        if let Some(width) = shape.threat_width {
            spec = spec
                .with_threat_profile(ThreatProfile::StepAttacker)
                .with_threat_width(width)
                .with_packed_threat()
                .with_ft_factorize();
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

    const LOSS: LossKind = LossKind::Sigmoid { scale: 1.0 / 600.0 };

    /// The integer FT forward and dense QAT, with weights large enough to reach both ends of
    /// the FT clamp.
    fn integer_trainer(
        ctx: &std::sync::Arc<CudaContext>,
        shape: Shape,
    ) -> Result<GpuTrainer, Box<dyn std::error::Error>> {
        let mut t = dense_qat_trainer(ctx, shape, FtQa::Qa255)?;
        t.ft_weight_clamp_i8 = true;
        t.threat_weight_clamp_i8 = true;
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
        t.configure_ft_sampling(0.5, 7)?;
        t.enable_l1_shared_from_buckets()?;
        t.sync_ft_forward_weights()?;
        Ok(t)
    }

    /// `batch` with uneven feature counts, including a position without features.
    fn uneven_batch(t: &GpuTrainer) -> BatchDataOwned {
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

    fn gradient_bits(t: &GpuTrainer) -> Result<Vec<u16>, Box<dyn std::error::Error>> {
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
            (shape(640, 8, 64), false),
            (shape(512, 15, 64), false),
            (shape(512, 32, 64), true),
            (shape(512, 48, 64), false),
            (shape(512, 64, 64), false),
        ] {
            let mut t = integer_trainer(&ctx, shape)?;
            t.set_freeze_ft(freeze_ft);
            let batch = uneven_batch(&t);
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
        let create = || -> Result<GpuTrainer, Box<dyn std::error::Error>> {
            let mut t = trainer(&ctx)?;
            t.set_skip_optimizer_for_test(false);
            t.ft_qa = FtQa::Qa255;
            t.ft_weight_clamp_i8 = true;
            t.threat_weight_clamp_i8 = true;
            t.ft_weight_clamp_i8_interval = Some(1);
            t.configure_qat(Some(crate::qat::QatMode::Dense))?;
            t.qat_warmup_steps = Some(1);
            t.configure_ft_sampling(0.5, 7)?;
            t.configure_ft_i8(true)?;
            t.enable_l1_shared_from_buckets()?;
            t.configure_speed(SpeedOptions {
                l1_skip_zero_shared: true,
                ft_grad_keep_norm_in_post: true,
                l1_grad_from_levels: true,
                fuse_ft_forward_post: true,
                fuse_layerstack_tail: true,
                batch_dense_optimizer: true,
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
        let base = t.feature_set.base_ft_in() as i32;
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
            assert!(!t.fused_ft_post());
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
            assert!(t.fused_ft_post());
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
        for l1_out in [16, 8, 15, 32, 48, 64, 80] {
            check_l1_grad_from_levels(integer_trainer(&ctx, shape(FT_OUT, l1_out, 64))?)?;
        }
        for shape in [
            shape(FT_OUT, 16, 64),
            Shape {
                ft_out: 640,
                l1_out: 32,
                threat_width: None,
            },
        ] {
            check_l1_grad_from_levels(dense_qat_trainer(&ctx, shape, FtQa::Qa127)?)?;
        }
        Ok(())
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
        for l1_out in [16, 15, 48] {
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
            shape(512, 8, 64),
            shape(512, 15, 64),
            shape(512, 32, 64),
            shape(512, 48, 64),
            shape(512, 56, 64),
            shape(512, 64, 64),
            shape(640, 16, 64),
            shape(1152, 40, 64),
            Shape {
                ft_out: 640,
                l1_out: 64,
                threat_width: None,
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
        t.configure_ft_sampling(0.5, 7)?;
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

    /// (label, groups, pitch, stride, length) for `buckets` = 4, `ft_out` = 512, 16 x 64.
    const DENSE_SHAPES: [(&str, usize, usize, usize, usize); 9] = [
        ("ft_b", 1, 0, 1, 512),
        ("l1_w", 64, 512, 1, 512),
        ("l1_b", 1, 0, 1, 64),
        ("l1_shared_weight", 16, 1, 16, 512),
        ("l1_shared_bias", 1, 0, 1, 16),
        ("l2_w", 256, 32, 1, 32),
        ("l2_b", 1, 0, 1, 256),
        ("l3_w", 4, 160, 1, 160),
        ("l3_b", 1, 0, 1, 4),
    ];

    #[test]
    fn batched_dense_optimizer_matches_separate_kernels() -> Result<(), Box<dyn std::error::Error>>
    {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
        let t = trainer(&ctx)?;
        let (stream, module) = (&t.stream, &t.module);
        let mut state = 1_u32;
        let mut random = |scale: f32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1 << 23) as f32 - 1.0) * scale
        };
        for (norm_factor, lookahead, denom, frozen) in [
            (Some(1e-2), true, 1, false),
            (Some(1e-2), false, 0, false),
            (None, true, 1, false),
            (Some(1e-2), true, 1, true),
        ] {
            let mut batched = Vec::new();
            for (_, groups, .., length) in DENSE_SHAPES {
                let mut buffer = |scale: f32, positive: bool| {
                    let values: Vec<f32> = (0..groups * length)
                        .map(|_| random(scale))
                        .map(|v| if positive { v.abs() } else { v })
                        .collect();
                    DeviceBuffer::from_host(stream, &values)
                };
                batched.push([
                    buffer(1.5, false)?,
                    buffer(1e-3, false)?,
                    buffer(1e-6, true)?,
                    buffer(1e-2, false)?,
                    buffer(1.5, false)?,
                ]);
            }
            let mut separate = Vec::new();
            for buffers in &batched {
                let mut copies = Vec::new();
                for b in buffers {
                    copies.push(DeviceBuffer::from_host(stream, &b.to_host_vec(stream)?)?);
                }
                separate.push(copies);
            }
            let initial: Vec<Vec<f32>> = batched
                .iter()
                .map(|b| b[0].to_host_vec(stream))
                .collect::<Result<_, _>>()?;
            let layout = uniform_optim_group_layout(false);
            let rates: Vec<(f32, f32)> = (0..9)
                .map(|i| (1e-3 * (1.0 + i as f32), 0.01 * i as f32))
                .collect();
            let mut tensors = [DenseOptimizerTensor::default(); DENSE_TENSORS];
            for (i, buffers) in batched.iter_mut().enumerate() {
                let (label, groups, pitch, stride, length) = DENSE_SHAPES[i];
                assert_eq!(label, layout[i].0);
                if frozen && label == "ft_b" {
                    continue;
                }
                let [weight, m, v, grad, slow] = buffers;
                let group = UniformOptimGroup {
                    label,
                    kind: layout[i].1,
                    weight,
                    m,
                    v,
                    grad,
                    slow,
                    n: groups * length,
                    clamp_min: layout[i].2,
                    clamp_max: layout[i].3,
                };
                let shape = NormShape {
                    groups,
                    pitch,
                    stride,
                    length,
                };
                tensors[i] = DenseOptimizerTensor::new(&group, shape, rates[i].0, rates[i].1);
            }
            let step = DenseOptimizerStep {
                norm_factor,
                norm_learning_rate: 0.5,
                step_size: 0.7,
                denom,
                beta1: 0.99,
                beta2: 0.999,
                eps: 1e-8,
                lookahead,
            };
            let mut scratch = DenseOptimizerScratch::new(stream, 400)?;
            scratch.launch(stream, module, tensors, step)?;
            lay_out_dense_tensors(&mut tensors);
            let norms = scratch.norms.to_host_vec(stream)?;
            for (i, buffers) in separate.iter_mut().enumerate() {
                let (label, groups, pitch, stride, length) = DENSE_SHAPES[i];
                let n = groups * length;
                if !(frozen && label == "ft_b") {
                    let begin = tensors[i].norm_begin as usize;
                    let group_norms = &norms[begin..begin + groups];
                    let [w, m, v, g, slow] = &mut buffers[..] else {
                        unreachable!()
                    };
                    if let Some(factor) = norm_factor {
                        for (group, &norm) in group_norms.iter().enumerate() {
                            let chunks = length.div_ceil(32).clamp(1, 64);
                            let mut sum = 0.0_f32;
                            for chunk in 0..chunks {
                                let mut part = 0.0_f32;
                                for position in (chunk..length).step_by(chunks) {
                                    let x = initial[i][group * pitch + position * stride];
                                    part = x.mul_add(x, part);
                                }
                                sum += part;
                            }
                            assert_eq!(norm.to_bits(), sum.sqrt().to_bits(), "{label} {group}");
                        }
                        let norms = DeviceBuffer::from_host(stream, group_norms)?;
                        // SAFETY: the shapes describe these test allocations.
                        unsafe {
                            cuda_launch! {
                                kernel: norm_loss_apply, stream: stream, module: module,
                                config: cfg_1d(n),
                                args: [slice_mut(*w), slice(norms), factor, step.norm_learning_rate,
                                       EPS, groups as u32, pitch as u32, stride as u32, length as u32]
                            }
                        }?;
                    }
                    // SAFETY: every buffer holds `n` elements.
                    unsafe {
                        cuda_launch! {
                            kernel: radam_step, stream: stream, module: module, config: cfg_1d(n),
                            args: [slice_mut(*w), slice_mut(*m), slice_mut(*v), slice(*g),
                                   rates[i].0, step.step_size, step.denom, rates[i].1, step.beta1,
                                   step.beta2, step.eps, layout[i].2, layout[i].3, n as u32]
                        }
                    }?;
                    if lookahead {
                        // SAFETY: as above.
                        unsafe {
                            cuda_launch! {
                                kernel: ranger_lookahead_lerp, stream: stream, module: module,
                                config: cfg_1d(n),
                                args: [slice_mut(*w), slice_mut(*slow), RANGER_ALPHA, n as u32]
                            }
                        }?;
                    }
                }
                // Both paths used the same norms. The moments have the same bits, but the compiler
                // may fuse a different multiply with an add in the joined update of a weight.
                for (field, (a, b)) in batched[i].iter().zip(buffers.iter()).enumerate() {
                    let (a, b) = (a.to_host_vec(stream)?, b.to_host_vec(stream)?);
                    for (k, (&a, &b)) in a.iter().zip(&b).enumerate() {
                        let size = if matches!(field, 0 | 4) {
                            b.abs() + initial[i][k].abs()
                        } else {
                            0.0
                        };
                        assert!(
                            a == b || (a - b).abs() <= 2.0 * f32::EPSILON * size,
                            "{label} field {field} element {k}: {a} {b}"
                        );
                    }
                }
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
            (false, Some(0.1), false),
            (false, None, false),
            (false, Some(0.1), true),
            (true, Some(0.1), false),
            (true, None, false),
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
    /// same run without them. A third run adds --ft-dense-rows.
    #[test]
    fn speed_options_together_match_the_default_run() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(6)?;
        for ft_out in [512, 640] {
            for l1_out in [16, 32, 64] {
                check_speed_options_together(&ctx, shape(ft_out, l1_out, 64))?;
            }
        }
        Ok(())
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
            together,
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
        let mut short = uneven_batch(&trainers[0]);
        let stride = trainers[0].feature_set.max_active();
        short.n_pos = 48;
        short.stm_indices.truncate(48 * stride);
        short.nstm_indices.truncate(48 * stride);
        short.nnz.truncate(48);
        short.bucket_idx.truncate(48);
        short.score.truncate(48);
        short.wdl.truncate(48);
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
        fuse_layerstack_tail: bool,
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
        t.configure_speed(SpeedOptions {
            fuse_layerstack_tail,
            ..Default::default()
        })?;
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
        for shape in [
            (16, 64, 16),
            (16, 32, 16),
            (16, 64, 5),
            (32, 64, 16),
            (32, 32, 9),
            (48, 64, 24),
            (48, 32, 16),
            (64, 64, 16),
            (64, 32, 1),
            (80, 64, 16),
            (80, 32, 9),
        ] {
            let batch = tail_batch(shape.2);
            let mut t = tail_trainer(&ctx, shape, false)?;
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
    fn fused_layerstack_tail_runs_only_on_supported_steps() -> Result<(), Box<dyn std::error::Error>>
    {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(2)?;
        const BUCKETS: usize = 16;
        let mut batch = tail_batch(BUCKETS);
        let mut fused = tail_trainer(&ctx, (16, 64, BUCKETS), true)?;
        let mut separate = tail_trainer(&ctx, (16, 64, BUCKETS), false)?;
        let [(sigmoid, _), (wrm, _), (extended, _)] = tail_losses();
        fn applies(t: &GpuTrainer, batch: &BatchDataOwned, loss: LossKind, validate: bool) -> bool {
            t.fused_tail_applies(
                &batch.as_ref(),
                &StepOptions {
                    lr: 0.0,
                    wdl_lambda: WdlBlend::default(),
                    loss,
                    validate,
                    forward_output: false,
                    profile_step: false,
                    prof_t0: &mut std::time::Instant::now(),
                },
            )
        }
        assert!(applies(&fused, &batch, wrm, false));
        assert!(!applies(&separate, &batch, wrm, false));
        assert!(!applies(&fused, &batch, wrm, true));
        assert!(extended.wrm_extended() && applies(&fused, &batch, extended, false));

        for t in [&mut fused, &mut separate] {
            t.qat_warmup_steps = Some(1);
        }
        for step in 0..3 {
            assert_eq!(applies(&fused, &batch, sigmoid, false), step > 0);
            for t in [&mut fused, &mut separate] {
                t.step(&batch.as_ref(), 1e-3, 0.3, sigmoid)?;
            }
        }
        let expected = separate.validate(&batch.as_ref(), 0.3, sigmoid)?;
        let actual = fused.validate(&batch.as_ref(), 0.3, sigmoid)?;
        assert!((actual.loss - expected.loss).abs() <= 1e-3 * expected.loss);
        assert_eq!(actual.net_output.len(), TAIL_BATCH);

        batch.bucket_idx[5] = BUCKETS as i32;
        assert!(!applies(&fused, &batch, sigmoid, false));
        batch.bucket_idx[5] = -1;
        assert!(!applies(&fused, &batch, sigmoid, false));
        Ok(())
    }

    fn shared_input_gradient_is_nonzero(
        t: &GpuTrainer,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        let values = t.ws.dcombined_from_l1_shared.to_host_vec(&t.stream)?;
        Ok(values.iter().any(|&v| v != 0.0))
    }

    #[test]
    fn speed_options_reject_unsupported_configurations() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
        let mut t = trainer(&ctx)?;
        for options in [
            SpeedOptions {
                l1_skip_zero_shared: true,
                ..Default::default()
            },
            SpeedOptions {
                ft_grad_keep_norm_in_post: true,
                ..Default::default()
            },
            SpeedOptions {
                l1_grad_from_levels: true,
                ..Default::default()
            },
            SpeedOptions {
                fuse_ft_forward_post: true,
                ..Default::default()
            },
            SpeedOptions {
                fuse_layerstack_tail: true,
                ..Default::default()
            },
        ] {
            assert!(t.configure_speed(options).is_err());
        }
        let error = t
            .configure_speed(SpeedOptions {
                l1_skip_zero_shared: true,
                ft_grad_keep_norm_in_post: true,
                batch_dense_optimizer: true,
                fuse_layerstack_tail: true,
                ft_dense_rows: Some(100),
                ft_update_interval: Some(4),
                ..Default::default()
            })
            .unwrap_err()
            .to_string();
        for flag in [
            "7 unmet conditions",
            "--l1-skip-zero-shared requires",
            "--ft-grad-keep-norm-in-post requires",
            "--fuse-layerstack-tail requires",
            "--ft-dense-rows requires",
            "--ft-dense-rows must be",
            "--ft-update-interval must be",
            "--ft-update-interval requires",
        ] {
            assert!(error.contains(flag), "{flag}: {error}");
        }
        assert!(!error.contains("--batch-dense-optimizer"), "{error}");

        assert!(t.configure_speed(SpeedOptions::default()).is_ok());
        drop(t);

        // Above 64 L1 outputs the shared product is skipped only with the bucket reduction.
        let skip = SpeedOptions {
            l1_skip_zero_shared: true,
            ..Default::default()
        };
        let mut t = dense_qat_trainer(&ctx, shape(FT_OUT, 80, 64), FtQa::Qa255)?;
        assert!(t.configure_speed(skip).is_ok());
        t.qat_warmup_steps = Some(100);
        let notes = t.speed_option_notes(1, 1000);
        assert_eq!(notes.len(), 1, "{notes:?}");
        assert!(notes[0].contains("--l1-shared-from-buckets already skips"));
        // Before QAT starts the shared weights are not zero, so their product is not either. The
        // step that leaves it out fills the buffer with zeros.
        t.qat_warmup_steps = Some(1);
        let batch = batch(&t);
        let bucket_reduction = t.l1_effective_params.take();
        assert!(bucket_reduction.is_some());
        t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?;
        assert!(shared_input_gradient_is_nonzero(&t)?);
        t.l1_effective_params = bucket_reduction;
        t.step_count = 0;
        assert!(!t.qat_active());
        t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?;
        assert!(!shared_input_gradient_is_nonzero(&t)?);
        assert!(
            t.configure_speed(SpeedOptions {
                ft_grad_keep_norm_in_post: true,
                ..Default::default()
            })
            .is_err()
        );
        t.l1_effective_params = None;
        assert!(t.configure_speed(skip).is_err());
        Ok(())
    }

    #[test]
    fn fused_layerstack_tail_rejects_other_architectures() -> Result<(), Box<dyn std::error::Error>>
    {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(2)?;
        for (head, l1, l2) in [
            (LayerStackHead::SplitSkip, 16, 32),
            (LayerStackHead::DenseConcat, 96, 64),
        ] {
            let mut t = GpuTrainer::new(
                &ctx,
                BATCH,
                128,
                l1,
                l2,
                head,
                4,
                BucketMode::ProgressKpAbs,
                PrecisionFlags::default(),
                FeatureSet::HalfKp.spec(),
                OptimizerKind::RAdam,
                OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
                None,
                None,
                &LayerStackInit::default_uniform(),
            )?;
            t.configure_qat(Some(crate::qat::QatMode::Dense))?;
            let error = t
                .configure_speed(SpeedOptions {
                    fuse_layerstack_tail: true,
                    ..Default::default()
                })
                .unwrap_err()
                .to_string();
            assert!(error.contains("dense-concat head, 16, 32, 48, 64 or 80 L1 outputs"));
        }
        Ok(())
    }

    #[test]
    fn speed_option_notes_name_inactive_and_delayed_options()
    -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
        let mut t = trainer(&ctx)?;
        t.ft_qa = FtQa::Qa255;
        t.configure_qat(Some(crate::qat::QatMode::Dense))?;
        t.configure_ft_sampling(0.5, 7)?;
        t.configure_ft_i8(true)?;
        t.enable_l1_shared_from_buckets()?;
        t.configure_speed(SpeedOptions {
            ft_grad_keep_norm_in_post: true,
            batch_dense_optimizer: true,
            fuse_ft_forward_post: true,
            fuse_layerstack_tail: true,
            ..Default::default()
        })?;
        t.ft_weight_qat_start_sb = Some(5);
        let check = |t: &GpuTrainer, start: u64, steps: u64, expected: &[(&str, &str)]| {
            let notes = t.speed_option_notes(start, steps);
            assert_eq!(notes.len(), expected.len(), "{notes:?}");
            for (note, (flag, text)) in notes.iter().zip(expected) {
                assert!(note.starts_with(flag) && note.contains(text), "{note}");
            }
        };
        let (tail, post) = ("--fuse-layerstack-tail", "--fuse-ft-forward-post");
        check(&t, 5, 1000, &[]);
        check(
            &t,
            1,
            1000,
            &[(post, "FT weight QAT starts at superbatch 5")],
        );
        t.qat_warmup_steps = Some(300);
        let delayed = "becomes active once dense QAT starts after 300 optimizer updates";
        check(&t, 1, 1000, &[(tail, delayed), (post, "and FT weight QAT")]);
        let never = "inactive for the whole run";
        check(&t, 1, 300, &[(tail, never), (post, never)]);
        t.step_count = 300;
        check(&t, 5, 300, &[]);
        t.king_aux_weight = 0.1;
        let norm = "--ft-grad-keep-norm-in-post";
        check(&t, 5, 300, &[(norm, "whole run: --king-aux-weight")]);
        // Freezing the FT stops its gradient, but not the pass that computes its output.
        t.set_freeze_ft(true);
        check(
            &t,
            1,
            300,
            &[
                (norm, "whole run: --freeze-ft"),
                (post, "FT weight QAT starts at superbatch 5"),
            ],
        );
        Ok(())
    }
}
