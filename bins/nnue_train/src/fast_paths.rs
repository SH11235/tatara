//! The speed options that keep the training objective apart from rounding, and their selection by
//! `--gpu-fast-paths`.
use crate::arch::FT_POST_FROM_L1_MAX_OUTPUTS;
use nnue_format::LayerStackHead;
use nnue_train::experiment::SpeedOptions;

/// L1 sizes with an instantiation of the fused layer stack tail.
const FUSED_TAIL_L1_OUTPUTS: [usize; 5] = [16, 32, 48, 64, 80];

/// Largest FT width of the int8 gradient gather.
pub(crate) const INT8_GATHER_MAX_FT_OUT: usize = 8192;

/// `--ft-dense-rows` of a run that leaves the number to `--gpu-fast-paths`.
pub(crate) const SELECTED_DENSE_ROWS: usize = 384;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FastPath {
    FtU8Activation,
    L1SkipZeroShared,
    FtGradKeepNormInPost,
    BatchDenseOptimizer,
    L1GradFromLevels,
    FuseFtForwardPost,
    FuseLayerstackTail,
    FtDenseRows,
    FtLazyMoments,
    FtGradGatherI8,
}

/// Settings of a training run that decide which fast paths it can use.
#[derive(Clone, Debug)]
pub(crate) struct FastPathSettings {
    pub(crate) dense_qat: bool,
    pub(crate) ft_fp16_out: bool,
    pub(crate) ft_i8_clamp: bool,
    /// Whether the FT weight gradient uses a subset of the positions.
    pub(crate) sampled: bool,
    pub(crate) l1_shared_from_buckets: bool,
    pub(crate) freeze_ft: bool,
    pub(crate) king_aux: bool,
    pub(crate) head: LayerStackHead,
    pub(crate) l1_out: usize,
    pub(crate) l2_out: usize,
    pub(crate) ft_out: usize,
    /// Whether the FT gradient sums can read sampled FP16 gradients in words of eight bytes.
    pub(crate) sampled_fp16_gradient: bool,
    /// Whether the FT update runs in the kernel that skips rows without a gradient.
    pub(crate) fused_ft_optimizer: bool,
    /// Whether one gather reads both perspectives, or replaces an automatic choice that does not.
    pub(crate) interleaved_gather: bool,
}

/// When dense QAT and FT weight QAT start, as given in the recipe.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QatStarts {
    /// Optimizer updates before dense QAT (`--qat-warmup-steps`).
    pub(crate) dense_warmup: Option<u64>,
    /// Superbatch of `--ft-weight-qat-start-sb`.
    pub(crate) ft_superbatch: Option<u64>,
    pub(crate) batches_per_superbatch: u64,
}

impl QatStarts {
    /// Whether some updates use dense QAT before FT weight QAT, counting from superbatch 1.
    fn dense_first(self) -> bool {
        let ft_start = self
            .ft_superbatch
            .unwrap_or(1)
            .saturating_sub(1)
            .saturating_mul(self.batches_per_superbatch);
        self.dense_warmup.unwrap_or(0) < ft_start
    }
}

const SAMPLED_FP16_GRADIENT: &str = "--ft-grad-keep below 1, --ft-fp16-out, and --ft-out and --threat-width divisible by 8, without --freeze-ft, --psqt or --precision-steps";

impl FastPath {
    /// `L1SkipZeroShared` depends on whether `FtU8Activation` was selected, so it comes later.
    pub(crate) const ALL: [Self; 10] = [
        Self::FtU8Activation,
        Self::L1SkipZeroShared,
        Self::FtGradKeepNormInPost,
        Self::BatchDenseOptimizer,
        Self::L1GradFromLevels,
        Self::FuseFtForwardPost,
        Self::FuseLayerstackTail,
        Self::FtDenseRows,
        Self::FtLazyMoments,
        Self::FtGradGatherI8,
    ];

    pub(crate) fn flag(self) -> &'static str {
        match self {
            Self::FtU8Activation => "--ft-u8-activation",
            Self::L1SkipZeroShared => "--l1-skip-zero-shared",
            Self::FtGradKeepNormInPost => "--ft-grad-keep-norm-in-post",
            Self::BatchDenseOptimizer => "--batch-dense-optimizer",
            Self::L1GradFromLevels => "--l1-grad-from-levels",
            Self::FuseFtForwardPost => "--fuse-ft-forward-post",
            Self::FuseLayerstackTail => "--fuse-layerstack-tail",
            Self::FtDenseRows => "--ft-dense-rows",
            Self::FtLazyMoments => "--ft-lazy-moments",
            Self::FtGradGatherI8 => "--ft-grad-gather-i8",
        }
    }

    pub(crate) fn requested(self, options: &SpeedOptions) -> bool {
        match self {
            Self::FtU8Activation => options.ft_u8_activation,
            Self::L1SkipZeroShared => options.l1_skip_zero_shared,
            Self::FtGradKeepNormInPost => options.ft_grad_keep_norm_in_post,
            Self::BatchDenseOptimizer => options.batch_dense_optimizer,
            Self::L1GradFromLevels => options.l1_grad_from_levels,
            Self::FuseFtForwardPost => options.fuse_ft_forward_post,
            Self::FuseLayerstackTail => options.fuse_layerstack_tail,
            Self::FtDenseRows => options.ft_dense_rows.is_some(),
            Self::FtLazyMoments => options.ft_lazy_moments,
            Self::FtGradGatherI8 => options.ft_grad_gather_i8,
        }
    }

    fn enable(self, options: &mut SpeedOptions) {
        *match self {
            Self::FtDenseRows => {
                options.ft_dense_rows = Some(SELECTED_DENSE_ROWS);
                return;
            }
            Self::FtU8Activation => &mut options.ft_u8_activation,
            Self::L1SkipZeroShared => &mut options.l1_skip_zero_shared,
            Self::FtGradKeepNormInPost => &mut options.ft_grad_keep_norm_in_post,
            Self::BatchDenseOptimizer => &mut options.batch_dense_optimizer,
            Self::L1GradFromLevels => &mut options.l1_grad_from_levels,
            Self::FuseFtForwardPost => &mut options.fuse_ft_forward_post,
            Self::FuseLayerstackTail => &mut options.fuse_layerstack_tail,
            Self::FtLazyMoments => &mut options.ft_lazy_moments,
            Self::FtGradGatherI8 => &mut options.ft_grad_gather_i8,
        } = true;
    }

    /// The requirements of this path as text, if `s` does not meet them.
    pub(crate) fn unmet_requirement(self, s: &FastPathSettings) -> Option<String> {
        let fused_input_gradient = s.l1_out <= FT_POST_FROM_L1_MAX_OUTPUTS;
        let (met, requirement) = match self {
            Self::FtU8Activation => (
                s.dense_qat && s.ft_i8_clamp && !s.king_aux,
                "--qat dense and --ft-i8-clamp, without --king-aux-weight above 0".into(),
            ),
            // The separate backward kernels skip the shared product only when the shared
            // gradient comes from the buckets.
            Self::L1SkipZeroShared => (
                s.dense_qat && s.ft_fp16_out && (fused_input_gradient || s.l1_shared_from_buckets),
                format!("--qat dense and --ft-fp16-out, and above {FT_POST_FROM_L1_MAX_OUTPUTS} L1 outputs also --l1-shared-from-buckets true"),
            ),
            Self::FtGradKeepNormInPost => (
                s.ft_fp16_out && s.sampled && fused_input_gradient,
                format!("--ft-grad-keep below 1, --ft-fp16-out and at most {FT_POST_FROM_L1_MAX_OUTPUTS} L1 outputs"),
            ),
            Self::BatchDenseOptimizer => return None,
            Self::L1GradFromLevels => (
                s.dense_qat && s.ft_fp16_out && s.l1_shared_from_buckets,
                "--qat dense, --ft-fp16-out and --l1-shared-from-buckets true".into(),
            ),
            Self::FuseFtForwardPost => (
                s.dense_qat && s.ft_i8_clamp,
                "--qat dense and --ft-i8-clamp".into(),
            ),
            Self::FuseLayerstackTail => (
                s.dense_qat
                    && s.head == LayerStackHead::DenseConcat
                    && FUSED_TAIL_L1_OUTPUTS.contains(&s.l1_out)
                    && s.l2_out <= 64,
                "--qat dense, the dense-concat head, 16, 32, 48, 64 or 80 L1 outputs and at most 64 L2 outputs".into(),
            ),
            Self::FtDenseRows => (s.sampled_fp16_gradient, SAMPLED_FP16_GRADIENT.into()),
            Self::FtLazyMoments => (
                s.fused_ft_optimizer,
                "a partial --threat-width divisible by 8, without --freeze-ft, --psqt or --precision-steps".into(),
            ),
            Self::FtGradGatherI8
                if !s.sampled_fp16_gradient || s.ft_out > INT8_GATHER_MAX_FT_OUT =>
            {
                (
                    false,
                    format!("--ft-out up to {INT8_GATHER_MAX_FT_OUT}, {SAMPLED_FP16_GRADIENT}"),
                )
            }
            Self::FtGradGatherI8 => (
                s.interleaved_gather,
                "a gather that reads both perspectives together; leave TATARA_PARTIAL_GATHER at auto, or set it to interleaved or interleaved-tile".into(),
            ),
        };
        (!met).then_some(requirement)
    }

    /// Why this path has no effect in a run that meets its requirements, if it has none.
    pub(crate) fn inactive_reason(
        self,
        s: &FastPathSettings,
        options: &SpeedOptions,
    ) -> Option<String> {
        match self {
            Self::L1SkipZeroShared | Self::FtGradKeepNormInPost if s.freeze_ft => {
                Some("--freeze-ft computes no FT gradient".into())
            }
            Self::FtGradKeepNormInPost if options.ft_grad_keep_from_l1 => {
                Some("--ft-grad-keep-from-l1 chooses the positions without that norm".into())
            }
            Self::FtGradKeepNormInPost if s.king_aux => {
                Some("--king-aux-weight changes the gradient after its norm would be taken".into())
            }
            Self::L1SkipZeroShared if s.l1_out > FT_POST_FROM_L1_MAX_OUTPUTS => Some(format!(
                "above {FT_POST_FROM_L1_MAX_OUTPUTS} L1 outputs --l1-shared-from-buckets already \
                 skips the product"
            )),
            _ => None,
        }
    }

    /// Why `--gpu-fast-paths` leaves this path out, if it does.
    fn left_out_reason(
        self,
        s: &FastPathSettings,
        options: &SpeedOptions,
        qat_starts: QatStarts,
    ) -> Option<String> {
        if let Some(requirement) = self.unmet_requirement(s) {
            return Some(format!("requires {requirement}"));
        }
        self.inactive_reason(s, options).or_else(|| {
            // Byte activations start with the later of the two QATs, so the product is left to
            // skip only when dense QAT starts first.
            (self == Self::L1SkipZeroShared
                && options.ft_u8_activation
                && !qat_starts.dense_first())
            .then(|| "--ft-u8-activation already skips the product".into())
        })
    }
}

/// The outcome of `--gpu-fast-paths` for one run.
#[derive(Debug)]
pub(crate) struct Expansion {
    /// The requested options with the selected fast paths added.
    pub(crate) options: SpeedOptions,
    enabled: Vec<FastPath>,
    given: Vec<FastPath>,
    left_out: Vec<(FastPath, String)>,
}

/// Adds every fast path that can have an effect with these settings to the individually requested
/// options, which stay as they are even if they do not apply. `turned_off` lists the paths that the
/// command line turns off by a value.
///
/// The result is part of the recipe fingerprint, so it must not depend on where a run starts or
/// ends: a resumed run would otherwise be recorded as a fork. Only
/// [`Expansion::save_memory`] depends on the GPU.
pub(crate) fn expand(
    requested: SpeedOptions,
    settings: &FastPathSettings,
    qat_starts: QatStarts,
    turned_off: &[FastPath],
) -> Expansion {
    let mut expansion = Expansion {
        options: requested.clone(),
        enabled: Vec::new(),
        given: Vec::new(),
        left_out: Vec::new(),
    };
    for path in FastPath::ALL {
        if path.requested(&requested) {
            expansion.given.push(path);
        } else if turned_off.contains(&path) {
            let reason = "turned off on the command line".into();
            expansion.left_out.push((path, reason));
        } else if let Some(reason) = path.left_out_reason(settings, &expansion.options, qat_starts)
        {
            expansion.left_out.push((path, reason));
        } else {
            path.enable(&mut expansion.options);
            expansion.enabled.push(path);
        }
    }
    expansion
}

impl Expansion {
    /// The selected paths that need the most GPU memory, in the order in which to give them up.
    const MEMORY_USERS: [FastPath; 2] = [FastPath::FtGradGatherI8, FastPath::FtDenseRows];

    pub(crate) fn can_save_memory(&self) -> bool {
        self.enabled.iter().any(|p| Self::MEMORY_USERS.contains(p))
    }

    /// Gives up one selected path to save GPU memory. Returns false if none is left.
    pub(crate) fn save_memory(&mut self) -> bool {
        let Some(path) = Self::MEMORY_USERS
            .into_iter()
            .find(|path| self.enabled.contains(path))
        else {
            return false;
        };
        match path {
            FastPath::FtDenseRows => self.options.ft_dense_rows = None,
            _ => self.options.ft_grad_gather_i8 = false,
        }
        self.enabled.retain(|&enabled| enabled != path);
        self.left_out
            .push((path, "not enough free GPU memory".into()));
        true
    }

    pub(crate) fn log_lines(&self) -> Vec<String> {
        let name = |path: &FastPath| match (path, self.options.ft_dense_rows) {
            (FastPath::FtDenseRows, Some(rows)) => format!("{} {rows}", path.flag()),
            _ => path.flag().to_string(),
        };
        let list = |paths: &[FastPath]| paths.iter().map(name).collect::<Vec<_>>().join(" ");
        let mut lines = vec![if self.enabled.is_empty() {
            "--gpu-fast-paths enables no further option for this run".to_string()
        } else {
            format!("--gpu-fast-paths enables {}", list(&self.enabled))
        }];
        if !self.given.is_empty() {
            lines.push(format!(
                "--gpu-fast-paths keeps the individually given {}",
                list(&self.given)
            ));
        }
        lines.extend(self.left_out.iter().map(|(path, reason)| {
            format!("--gpu-fast-paths leaves out {}: {reason}", path.flag())
        }));
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use FastPath::*;

    fn all_met() -> FastPathSettings {
        FastPathSettings {
            dense_qat: true,
            ft_fp16_out: true,
            ft_i8_clamp: true,
            sampled: true,
            l1_shared_from_buckets: true,
            freeze_ft: false,
            king_aux: false,
            head: LayerStackHead::DenseConcat,
            l1_out: 16,
            l2_out: 64,
            ft_out: 1536,
            sampled_fp16_gradient: true,
            fused_ft_optimizer: true,
            interleaved_gather: true,
        }
    }

    const FROM_THE_START: QatStarts = QatStarts {
        dense_warmup: None,
        ft_superbatch: None,
        batches_per_superbatch: 100,
    };

    /// Everything but `--l1-skip-zero-shared`, which has no effect with byte activations.
    fn all_options() -> SpeedOptions {
        SpeedOptions {
            ft_u8_activation: true,
            ft_dense_rows: Some(SELECTED_DENSE_ROWS),
            ft_lazy_moments: true,
            ft_grad_gather_i8: true,
            ft_grad_keep_norm_in_post: true,
            batch_dense_optimizer: true,
            l1_grad_from_levels: true,
            fuse_ft_forward_post: true,
            fuse_layerstack_tail: true,
            ..Default::default()
        }
    }

    #[test]
    fn a_run_that_meets_every_requirement_enables_every_effective_option() {
        let expansion = expand(SpeedOptions::default(), &all_met(), FROM_THE_START, &[]);
        assert_eq!(expansion.options, all_options());
        assert_eq!(
            expansion.log_lines(),
            [
                "--gpu-fast-paths enables --ft-u8-activation --ft-grad-keep-norm-in-post \
                 --batch-dense-optimizer --l1-grad-from-levels --fuse-ft-forward-post \
                 --fuse-layerstack-tail --ft-dense-rows 384 --ft-lazy-moments \
                 --ft-grad-gather-i8",
                "--gpu-fast-paths leaves out --l1-skip-zero-shared: --ft-u8-activation already \
                 skips the product"
            ]
        );
    }

    #[test]
    fn unusable_paths_are_left_out_with_their_reason() {
        type Change = fn(&mut FastPathSettings, &mut SpeedOptions, &mut QatStarts);
        const FT_LATER: Option<u64> = Some(2);
        let cases: &[(&str, Change, &[FastPath], &str)] = &[
            (
                "no QAT",
                |s, _, _| s.dense_qat = false,
                &[
                    FtU8Activation,
                    L1SkipZeroShared,
                    L1GradFromLevels,
                    FuseFtForwardPost,
                    FuseLayerstackTail,
                ],
                "requires --qat dense",
            ),
            (
                "FP32 FT output",
                |s, _, _| {
                    (s.ft_fp16_out, s.ft_i8_clamp) = (false, false);
                    s.sampled_fp16_gradient = false;
                },
                &[
                    FtU8Activation,
                    L1SkipZeroShared,
                    FtGradKeepNormInPost,
                    L1GradFromLevels,
                    FuseFtForwardPost,
                    FtDenseRows,
                    FtGradGatherI8,
                ],
                "requires ",
            ),
            (
                "FP16 FT forward",
                |s, _, _| s.ft_i8_clamp = false,
                &[FtU8Activation, FuseFtForwardPost],
                "requires --qat dense and --ft-i8-clamp",
            ),
            (
                "every position",
                |s, _, _| (s.sampled, s.sampled_fp16_gradient) = (false, false),
                &[FtGradKeepNormInPost, FtDenseRows, FtGradGatherI8],
                "--ft-grad-keep below 1",
            ),
            (
                "separate FT update",
                |s, _, _| (s.fused_ft_optimizer, s.sampled_fp16_gradient) = (false, false),
                &[FtDenseRows, FtLazyMoments, FtGradGatherI8],
                "without --freeze-ft, --psqt or --precision-steps",
            ),
            (
                "separate gathers",
                |s, _, _| s.interleaved_gather = false,
                &[FtGradGatherI8],
                "TATARA_PARTIAL_GATHER",
            ),
            (
                "FT 8200",
                |s, _, _| s.ft_out = 8200,
                &[FtGradGatherI8],
                "--ft-out up to 8192",
            ),
            (
                "separate shared gradient",
                |s, _, _| s.l1_shared_from_buckets = false,
                &[L1GradFromLevels],
                "--l1-shared-from-buckets true",
            ),
            (
                "split-skip",
                |s, _, _| s.head = LayerStackHead::SplitSkip,
                &[FuseLayerstackTail],
                "the dense-concat head",
            ),
            (
                "L1 24",
                |s, _, _| s.l1_out = 24,
                &[FuseLayerstackTail],
                "16, 32, 48",
            ),
            (
                "L2 65",
                |s, _, _| s.l2_out = 65,
                &[FuseLayerstackTail],
                "at most 64 L2",
            ),
            (
                "L1 80",
                |s, _, _| s.l1_out = 80,
                &[L1SkipZeroShared, FtGradKeepNormInPost],
                "64 L1 outputs",
            ),
            (
                "frozen FT",
                |s, _, _| s.freeze_ft = true,
                &[L1SkipZeroShared, FtGradKeepNormInPost],
                "--freeze-ft computes no FT gradient",
            ),
            (
                "king auxiliary loss",
                |s, _, _| s.king_aux = true,
                &[FtU8Activation, FtGradKeepNormInPost],
                "--king-aux-weight",
            ),
            (
                "positions from L1",
                |_, o, _| o.ft_grad_keep_from_l1 = true,
                &[FtGradKeepNormInPost],
                "--ft-grad-keep-from-l1",
            ),
            (
                "both QATs from the start",
                |_, _, q| q.ft_superbatch = None,
                &[L1SkipZeroShared],
                "--ft-u8-activation already skips",
            ),
            (
                "given byte activations from the first superbatch",
                |_, o, q| (o.ft_u8_activation, q.ft_superbatch) = (true, Some(1)),
                &[L1SkipZeroShared],
                "--ft-u8-activation already skips",
            ),
            (
                "given byte activations later",
                |_, o, _| o.ft_u8_activation = true,
                &[],
                "",
            ),
            (
                "dense QAT one update before byte activations",
                |_, _, q| q.dense_warmup = Some(99),
                &[],
                "",
            ),
            (
                "both QATs at the same update",
                |_, _, q| q.dense_warmup = Some(100),
                &[L1SkipZeroShared],
                "--ft-u8-activation already skips",
            ),
            (
                "FT weight QAT first",
                |_, _, q| q.dense_warmup = Some(101),
                &[L1SkipZeroShared],
                "--ft-u8-activation already skips",
            ),
        ];
        for (name, change, expected, reason) in cases {
            let (mut settings, mut requested, mut qat_starts) =
                (all_met(), SpeedOptions::default(), FROM_THE_START);
            qat_starts.ft_superbatch = FT_LATER;
            change(&mut settings, &mut requested, &mut qat_starts);
            let expansion = expand(requested.clone(), &settings, qat_starts, &[]);
            let left_out: Vec<_> = expansion.left_out.iter().map(|(path, _)| *path).collect();
            assert_eq!(left_out, *expected, "{name}");
            for (path, got) in &expansion.left_out {
                assert!(got.contains(reason), "{name} {path:?}: {got}");
                assert!(expansion.log_lines().contains(&format!(
                    "--gpu-fast-paths leaves out {}: {got}",
                    path.flag()
                )));
            }
            let mut expected_options = requested;
            for path in FastPath::ALL {
                assert_eq!(
                    path.requested(&expansion.options),
                    !expected.contains(&path)
                );
                if !expected.contains(&path) {
                    path.enable(&mut expected_options);
                }
            }
            assert_eq!(expansion.options, expected_options, "{name}");
        }
    }

    #[test]
    fn individually_given_options_are_kept_even_when_unmet() {
        let mut settings = all_met();
        settings.dense_qat = false;
        settings.sampled = false;
        settings.sampled_fp16_gradient = false;
        settings.fused_ft_optimizer = false;
        let requested = SpeedOptions {
            batch_dense_optimizer: true,
            fuse_layerstack_tail: true,
            ft_dense_rows: Some(128),
            ..Default::default()
        };
        let expansion = expand(requested.clone(), &settings, FROM_THE_START, &[]);
        assert_eq!(expansion.options, requested);
        assert!(FuseLayerstackTail.unmet_requirement(&settings).is_some());
        let lines = expansion.log_lines();
        assert_eq!(
            lines[..2],
            [
                "--gpu-fast-paths enables no further option for this run",
                "--gpu-fast-paths keeps the individually given --batch-dense-optimizer \
                 --fuse-layerstack-tail --ft-dense-rows 128"
            ]
        );
        assert_eq!(lines.len(), 2 + 7);
    }

    #[test]
    fn saving_memory_gives_up_only_selected_paths() {
        let requested = SpeedOptions {
            ft_dense_rows: Some(128),
            ..Default::default()
        };
        for (requested, kept_rows) in [(SpeedOptions::default(), None), (requested, Some(128))] {
            let mut expansion = expand(requested, &all_met(), FROM_THE_START, &[]);
            while expansion.save_memory() {}
            assert!(!expansion.can_save_memory());
            assert!(!expansion.options.ft_grad_gather_i8 && expansion.options.ft_lazy_moments);
            assert_eq!(expansion.options.ft_dense_rows, kept_rows);
            assert!(
                expansion.log_lines().contains(
                    &"--gpu-fast-paths leaves out --ft-grad-gather-i8: not enough free GPU memory"
                        .into()
                )
            );
        }
    }

    #[test]
    fn a_path_that_the_command_line_turns_off_is_left_out() {
        let requested = SpeedOptions::default();
        let expansion = expand(requested, &all_met(), FROM_THE_START, &[FtDenseRows]);
        assert_eq!(expansion.options.ft_dense_rows, None);
        assert!(expansion.options.ft_lazy_moments);
        assert!(expansion.log_lines().contains(
            &"--gpu-fast-paths leaves out --ft-dense-rows: turned off on the command line".into()
        ));
    }
}
