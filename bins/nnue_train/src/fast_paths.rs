//! The speed options that keep the training objective, and their selection by `--gpu-fast-paths`.
use crate::arch::FT_POST_FROM_L1_MAX_OUTPUTS;
use nnue_format::LayerStackHead;
use nnue_train::experiment::SpeedOptions;

/// L1 sizes with an instantiation of the fused layer stack tail.
const FUSED_TAIL_L1_OUTPUTS: [usize; 5] = [16, 32, 48, 64, 80];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FastPath {
    L1SkipZeroShared,
    FtGradKeepNormInPost,
    BatchDenseOptimizer,
    L1GradFromLevels,
    FuseFtForwardPost,
    FuseLayerstackTail,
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

impl FastPath {
    pub(crate) const ALL: [Self; 6] = [
        Self::L1SkipZeroShared,
        Self::FtGradKeepNormInPost,
        Self::BatchDenseOptimizer,
        Self::L1GradFromLevels,
        Self::FuseFtForwardPost,
        Self::FuseLayerstackTail,
    ];

    pub(crate) fn flag(self) -> &'static str {
        match self {
            Self::L1SkipZeroShared => "--l1-skip-zero-shared",
            Self::FtGradKeepNormInPost => "--ft-grad-keep-norm-in-post",
            Self::BatchDenseOptimizer => "--batch-dense-optimizer",
            Self::L1GradFromLevels => "--l1-grad-from-levels",
            Self::FuseFtForwardPost => "--fuse-ft-forward-post",
            Self::FuseLayerstackTail => "--fuse-layerstack-tail",
        }
    }

    pub(crate) fn requested(self, options: &SpeedOptions) -> bool {
        match self {
            Self::L1SkipZeroShared => options.l1_skip_zero_shared,
            Self::FtGradKeepNormInPost => options.ft_grad_keep_norm_in_post,
            Self::BatchDenseOptimizer => options.batch_dense_optimizer,
            Self::L1GradFromLevels => options.l1_grad_from_levels,
            Self::FuseFtForwardPost => options.fuse_ft_forward_post,
            Self::FuseLayerstackTail => options.fuse_layerstack_tail,
        }
    }

    fn enable(self, options: &mut SpeedOptions) {
        *match self {
            Self::L1SkipZeroShared => &mut options.l1_skip_zero_shared,
            Self::FtGradKeepNormInPost => &mut options.ft_grad_keep_norm_in_post,
            Self::BatchDenseOptimizer => &mut options.batch_dense_optimizer,
            Self::L1GradFromLevels => &mut options.l1_grad_from_levels,
            Self::FuseFtForwardPost => &mut options.fuse_ft_forward_post,
            Self::FuseLayerstackTail => &mut options.fuse_layerstack_tail,
        } = true;
    }

    /// The requirements of this path as text, if `s` does not meet them.
    pub(crate) fn unmet_requirement(self, s: &FastPathSettings) -> Option<String> {
        let fused_input_gradient = s.l1_out <= FT_POST_FROM_L1_MAX_OUTPUTS;
        let (met, requirement) = match self {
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
/// options, which stay as they are even if they do not apply.
///
/// The result is part of the recipe fingerprint, so it must not depend on where a run starts or
/// ends: a resumed run would otherwise be recorded as a fork.
pub(crate) fn expand(
    requested: SpeedOptions,
    settings: &FastPathSettings,
    qat_starts: QatStarts,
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
        } else if let Some(reason) = path.left_out_reason(settings, &requested, qat_starts) {
            expansion.left_out.push((path, reason));
        } else {
            path.enable(&mut expansion.options);
            expansion.enabled.push(path);
        }
    }
    expansion
}

impl Expansion {
    pub(crate) fn log_lines(&self) -> Vec<String> {
        let list =
            |paths: &[FastPath]| paths.iter().map(|p| p.flag()).collect::<Vec<_>>().join(" ");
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
        }
    }

    const FROM_THE_START: QatStarts = QatStarts {
        dense_warmup: None,
        ft_superbatch: None,
        batches_per_superbatch: 100,
    };

    fn all_options() -> SpeedOptions {
        SpeedOptions {
            l1_skip_zero_shared: true,
            ft_grad_keep_norm_in_post: true,
            batch_dense_optimizer: true,
            l1_grad_from_levels: true,
            fuse_ft_forward_post: true,
            fuse_layerstack_tail: true,
            ..Default::default()
        }
    }

    #[test]
    fn a_run_that_meets_every_requirement_enables_exactly_the_six_options() {
        let expansion = expand(SpeedOptions::default(), &all_met(), FROM_THE_START);
        assert_eq!(expansion.options, all_options());
        assert_eq!(
            expansion.log_lines(),
            [
                "--gpu-fast-paths enables --l1-skip-zero-shared --ft-grad-keep-norm-in-post \
              --batch-dense-optimizer --l1-grad-from-levels --fuse-ft-forward-post \
              --fuse-layerstack-tail"
            ]
        );
    }

    #[test]
    fn unusable_paths_are_left_out_with_their_reason() {
        type Change = fn(&mut FastPathSettings, &mut SpeedOptions, &mut QatStarts);
        let all_qat = [
            L1SkipZeroShared,
            L1GradFromLevels,
            FuseFtForwardPost,
            FuseLayerstackTail,
        ];
        let cases: &[(&str, Change, &[FastPath], &str)] = &[
            (
                "no QAT",
                |s, _, _| s.dense_qat = false,
                &all_qat,
                "requires --qat dense",
            ),
            (
                "FP32 FT output",
                |s, _, _| (s.ft_fp16_out, s.ft_i8_clamp) = (false, false),
                &[
                    L1SkipZeroShared,
                    FtGradKeepNormInPost,
                    L1GradFromLevels,
                    FuseFtForwardPost,
                ],
                "requires ",
            ),
            (
                "FP16 FT forward",
                |s, _, _| s.ft_i8_clamp = false,
                &[FuseFtForwardPost],
                "requires --qat dense and --ft-i8-clamp",
            ),
            (
                "every position",
                |s, _, _| s.sampled = false,
                &[FtGradKeepNormInPost],
                "requires --ft-grad-keep below 1",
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
                &[FtGradKeepNormInPost],
                "--king-aux-weight",
            ),
            (
                "positions from L1",
                |_, o, _| o.ft_grad_keep_from_l1 = true,
                &[FtGradKeepNormInPost],
                "--ft-grad-keep-from-l1",
            ),
            (
                "byte activations from the start",
                |_, o, _| o.ft_u8_activation = true,
                &[L1SkipZeroShared],
                "--ft-u8-activation already skips",
            ),
            (
                "byte activations from the first superbatch",
                |_, o, q| (o.ft_u8_activation, q.ft_superbatch) = (true, Some(1)),
                &[L1SkipZeroShared],
                "--ft-u8-activation already skips",
            ),
            (
                "byte activations later",
                |_, o, q| (o.ft_u8_activation, q.ft_superbatch) = (true, Some(2)),
                &[],
                "",
            ),
            (
                "dense QAT one update before byte activations",
                |_, o, q| {
                    (o.ft_u8_activation, q.ft_superbatch) = (true, Some(2));
                    q.dense_warmup = Some(99);
                },
                &[],
                "",
            ),
            (
                "both QATs at the same update",
                |_, o, q| {
                    (o.ft_u8_activation, q.ft_superbatch) = (true, Some(2));
                    q.dense_warmup = Some(100);
                },
                &[L1SkipZeroShared],
                "--ft-u8-activation already skips",
            ),
            (
                "FT weight QAT first",
                |_, o, q| {
                    (o.ft_u8_activation, q.ft_superbatch) = (true, Some(2));
                    q.dense_warmup = Some(101);
                },
                &[L1SkipZeroShared],
                "--ft-u8-activation already skips",
            ),
        ];
        for (name, change, expected, reason) in cases {
            let (mut settings, mut requested, mut qat_starts) =
                (all_met(), SpeedOptions::default(), FROM_THE_START);
            change(&mut settings, &mut requested, &mut qat_starts);
            let expansion = expand(requested.clone(), &settings, qat_starts);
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
        let requested = SpeedOptions {
            batch_dense_optimizer: true,
            fuse_layerstack_tail: true,
            ft_dense_rows: Some(128),
            ..Default::default()
        };
        let expansion = expand(requested.clone(), &settings, FROM_THE_START);
        assert_eq!(expansion.options, requested);
        assert!(FuseLayerstackTail.unmet_requirement(&settings).is_some());
        let lines = expansion.log_lines();
        assert_eq!(
            lines[..2],
            [
                "--gpu-fast-paths enables no further option for this run",
                "--gpu-fast-paths keeps the individually given --batch-dense-optimizer \
                 --fuse-layerstack-tail"
            ]
        );
        assert_eq!(lines.len(), 2 + 4);
    }
}
