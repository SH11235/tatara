use std::path::{Path, PathBuf};
use std::str::FromStr;

use clap::{Args, Parser, Subcommand};
#[cfg(feature = "gpu")]
use nnue_format::ArchKind;
use nnue_format::LayerStackHead;
use nnue_train::superbatch_schedule::SuperbatchSchedule;

use crate::arch::*;

fn parse_positive_f32(value: &str) -> Result<f32, String> {
    let parsed = value
        .parse::<f32>()
        .map_err(|_| "the score scale must be a positive finite number".to_string())?;
    if !parsed.is_finite() || parsed <= 0.0 {
        return Err("the score scale must be a positive finite number".to_string());
    }
    Ok(parsed)
}

fn parse_positive_i32(value: &str) -> Result<i32, String> {
    let parsed = value
        .parse::<i32>()
        .map_err(|_| "fv_scale must be an integer greater than zero".to_string())?;
    if parsed <= 0 {
        return Err("fv_scale must be greater than zero".to_string());
    }
    Ok(parsed)
}

fn parse_mix_override<T: FromStr>(value: &str) -> Result<Option<T>, T::Err> {
    if value == "inherit" {
        return Ok(None);
    }
    value.parse().map(Some)
}

fn parse_mix_score_limit<T: FromStr + PartialOrd + From<u8>>(
    value: &str,
) -> Result<Option<T>, String> {
    let limit = parse_mix_override::<T>(value)
        .map_err(|_| "expected a positive integer in range or inherit".to_string())?;
    if limit.as_ref().is_some_and(|limit| *limit <= T::from(0)) {
        return Err("expected a positive integer or inherit".into());
    }
    Ok(limit)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TeacherShuffleBufferMib {
    Auto,
    Explicit(usize),
}

impl FromStr for TeacherShuffleBufferMib {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if value.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        value.parse::<usize>().map(Self::Explicit).map_err(|_| {
            "teacher shuffle buffer must be 'auto' or a non-negative integer MiB value".to_string()
        })
    }
}

impl TeacherShuffleBufferMib {
    /// resolve 済み窓サイズと `--no-teacher-shuffle` から実効 shuffle を決める。
    /// training と loader-digest で判定を一致させるための単一実装。
    pub(crate) fn effective_shuffle(resolved_mib: usize, no_teacher_shuffle: bool) -> bool {
        !no_teacher_shuffle && resolved_mib != 0
    }

    /// 起動ログ用の実効設定の説明文。training と loader-digest で共通に使い、
    /// 同一設定の run が同じ文字列で grep できるようにする。
    pub(crate) fn describe(self, resolved_mib: usize, shuffle: bool, seed: u64) -> String {
        let auto_note = match self {
            Self::Auto => " (auto)",
            Self::Explicit(_) => "",
        };
        if resolved_mib == 0 {
            format!("disabled (direct sequential read){auto_note}")
        } else {
            format!("{resolved_mib} MiB x2{auto_note}, shuffle {shuffle}, seed {seed}")
        }
    }
}

#[cfg(feature = "gpu")]
const AUTO_TEACHER_BUFFER_MAX_MIB: usize = 4096;
#[cfg(feature = "gpu")]
const AUTO_TEACHER_BUFFER_MEMORY_DIVISOR: u64 = 16;

/// `argv` のうち、ファイルパスを値に取る引数 (`PathBuf` の引数) の値を含む位置を返す。
/// `--data x` なら `x` の位置、`--data=x` ならその要素の位置を返す。同じ引数を何度
/// 指定しても、どの指定も拾えるよう値ではなくオプション名で探す。experiment.json の
/// `command_path_args` に書き、nnue-lab が公開時にその引数を伏せるのに使う。
/// 名前で探した位置の値が、clap が `PathBuf` 引数として解釈した値と一致することも確かめる
/// (`-` で始まる値を受け付ける引数があると、`--data` のような要素が別のオプションの値のことがある)。
/// `argv` を解釈できないとき、`--` があるとき、この関数が追えない形の `PathBuf` 引数 (位置引数・
/// 短いオプション・複数の値を取るもの) が定義されているとき、位置の値と clap の解釈が食い違う
/// (同じ global 引数を複数回指定したときも含む) ときは、位置を確実に決められないので `None` を返す。
#[cfg(any(feature = "gpu", test))]
pub(crate) fn path_arg_indices(argv: &[String]) -> Option<Vec<usize>> {
    use clap::CommandFactory;
    let command = Cli::command();
    let matches = command.clone().try_get_matches_from(argv).ok()?;
    let mut options = PathOptions::default();
    collect_path_options(&command, &mut options)?;
    let mut indices = Vec::new();
    let mut previous_takes_path = false;
    for (index, arg) in argv.iter().enumerate().skip(1) {
        if previous_takes_path {
            indices.push(index);
            previous_takes_path = false;
            continue;
        }
        if arg == "--" {
            return None;
        }
        if let Some(long) = arg.strip_prefix("--") {
            match long.split_once('=') {
                Some((name, _)) if options.long.contains(name) => indices.push(index),
                None if options.long.contains(long) => previous_takes_path = true,
                _ => {}
            }
        }
    }
    if previous_takes_path {
        return None;
    }
    let marked: std::collections::BTreeSet<&str> = indices
        .iter()
        .map(|&index| {
            let arg = argv[index].as_str();
            match arg.strip_prefix("--").and_then(|long| long.split_once('=')) {
                Some((_, value)) => value,
                None => arg,
            }
        })
        .collect();
    let mut parsed = Vec::new();
    collect_path_values(&command, &matches, &mut parsed);
    let parsed: std::collections::BTreeSet<&str> = parsed.iter().map(String::as_str).collect();
    (marked == parsed).then_some(indices)
}

/// clap が argv から `PathBuf` 引数として解釈した値を、サブコマンドも含めて集める。
#[cfg(any(feature = "gpu", test))]
fn collect_path_values(
    command: &clap::Command,
    matches: &clap::ArgMatches,
    values: &mut Vec<String>,
) {
    let path_type = clap::builder::ValueParser::path_buf().type_id();
    for arg in command.get_arguments() {
        if arg.get_value_parser().type_id() != path_type {
            continue;
        }
        // 既定値や環境変数から入った値は argv に現れないので数えない。
        let id = arg.get_id().as_str();
        if matches.value_source(id) != Some(clap::parser::ValueSource::CommandLine) {
            continue;
        }
        if let Ok(Some(raw)) = matches.try_get_raw(id) {
            values.extend(raw.map(|value| value.to_string_lossy().into_owned()));
        }
    }
    if let Some((name, sub_matches)) = matches.subcommand()
        && let Some(sub) = command.find_subcommand(name)
    {
        collect_path_values(sub, sub_matches, values);
    }
}

#[cfg(any(feature = "gpu", test))]
#[derive(Default)]
struct PathOptions {
    long: std::collections::HashSet<String>,
}

/// サブコマンドも含め、`PathBuf` を値に取る長いオプションの名前 (別名を含む) を集める。位置引数・
/// 短いオプション・複数の値を取る `PathBuf` 引数は argv 上の位置を名前の直後の 1 要素として
/// 追えない。文字列やパスを値に取り `-` で始まる値も受け付ける引数があると、`--data` のような要素が
/// その値なのかを走査で区別できない (数値の引数なら `--data` は解析に失敗するので区別できる)。
/// どれかが定義されていれば `None` を返す。
#[cfg(any(feature = "gpu", test))]
fn collect_path_options(command: &clap::Command, options: &mut PathOptions) -> Option<()> {
    use clap::builder::ValueParser;
    let path_type = ValueParser::path_buf().type_id();
    let text_types = [
        ValueParser::string().type_id(),
        ValueParser::os_string().type_id(),
        path_type,
    ];
    for arg in command.get_arguments() {
        let takes_text = text_types.contains(&arg.get_value_parser().type_id());
        if arg.is_trailing_var_arg_set() || (arg.is_allow_hyphen_values_set() && takes_text) {
            return None;
        }
        if arg.get_value_parser().type_id() != path_type {
            continue;
        }
        let multiple_values = arg
            .get_num_args()
            .is_some_and(|range| range.max_values() > 1);
        if arg.is_positional()
            || arg.get_short().is_some()
            || !arg.get_all_short_aliases().unwrap_or_default().is_empty()
            || multiple_values
        {
            return None;
        }
        if let Some(long) = arg.get_long() {
            options.long.insert(long.to_string());
        }
        options.long.extend(
            arg.get_all_aliases()
                .unwrap_or_default()
                .into_iter()
                .map(str::to_string),
        );
    }
    for sub in command.get_subcommands() {
        collect_path_options(sub, options)?;
    }
    Some(())
}

/// メモリ量に対する 1 窓の MiB。下限 floor は置かず、2 窓合計が常に総量の 1/8 に
/// 収まるようにする。極小メモリでは 0 (= 直接逐次読み) へ縮退する。
#[cfg(feature = "gpu")]
pub(crate) fn auto_teacher_shuffle_buffer_mib_for_bytes(memory_bytes: u64) -> usize {
    let memory_mib = memory_bytes / (1024 * 1024);
    let per_window_mib = memory_mib / AUTO_TEACHER_BUFFER_MEMORY_DIVISOR;
    usize::try_from(per_window_mib)
        .unwrap_or(usize::MAX)
        .min(AUTO_TEACHER_BUFFER_MAX_MIB)
}

/// 自プロセスの cgroup v2 directory とその mountpoint を解決する。mountinfo の
/// 行形式は `id parent maj:min <root> <mountpoint> ... - <fstype> <source> <opts>`。
/// `/proc/self/cgroup` の v2 パス (`0::<path>`) は cgroup namespace root 相対
/// なので、自 cgroup を包含する mount root を `Path::strip_prefix` (component
/// 境界を見る) で選び、剥がした残りを mountpoint に付け直す。包含する mount が
/// 複数あるときは root が最浅のものを使う (祖先の `memory.max` が最も広く
/// 見える)。v2 エントリ / 包含する cgroup2 mount が無い環境は `None`。
#[cfg(feature = "gpu")]
pub(crate) fn cgroup_v2_self_dir(
    proc_self_mountinfo: &str,
    proc_self_cgroup: &str,
) -> Option<(std::path::PathBuf, std::path::PathBuf)> {
    let cgroup_path = std::path::Path::new(
        proc_self_cgroup
            .lines()
            .find_map(|line| line.strip_prefix("0::"))?,
    );
    let mut best: Option<(std::path::PathBuf, std::path::PathBuf, usize)> = None;
    for line in proc_self_mountinfo.lines() {
        let Some((mount_fields, fs_fields)) = line.split_once(" - ") else {
            continue;
        };
        if fs_fields.split_whitespace().next() != Some("cgroup2") {
            continue;
        }
        let mut fields = mount_fields.split_whitespace();
        let Some(root) = fields.nth(3) else { continue };
        let Some(mountpoint) = fields.next() else {
            continue;
        };
        let root = std::path::Path::new(root);
        let Ok(rel) = cgroup_path.strip_prefix(root) else {
            continue;
        };
        let depth = root.components().count();
        if best.as_ref().is_none_or(|(_, _, d)| depth < *d) {
            let mountpoint = std::path::PathBuf::from(mountpoint);
            let dir = mountpoint.join(rel);
            best = Some((mountpoint, dir, depth));
        }
    }
    best.map(|(mountpoint, dir, _)| (mountpoint, dir))
}

/// 自 cgroup dir から mountpoint までの各祖先の `memory.max` の最小値を返す。
/// sysinfo の `cgroup_limits` は namespace root の固定パスしか読まず nested
/// cgroup (systemd slice 等) の上限を見逃すため自前で解決する。上限なし
/// (`max`) は数値 parse 失敗として skip。数値 limit が無ければ `None`。
#[cfg(feature = "gpu")]
pub(crate) fn cgroup_v2_nested_memory_max(
    mountpoint: &std::path::Path,
    self_dir: &std::path::Path,
) -> Option<u64> {
    let mut dir = self_dir.to_path_buf();
    let mut tightest: Option<u64> = None;
    loop {
        if let Ok(text) = std::fs::read_to_string(dir.join("memory.max"))
            && let Ok(bytes) = text.trim().parse::<u64>()
        {
            tightest = Some(tightest.map_or(bytes, |t| t.min(bytes)));
        }
        if dir == *mountpoint || !dir.pop() {
            break;
        }
    }
    tightest
}

#[cfg(feature = "gpu")]
impl TeacherShuffleBufferMib {
    pub(crate) fn resolve(self) -> usize {
        match self {
            Self::Explicit(mib) => mib,
            Self::Auto => {
                let mut system = sysinfo::System::new();
                system.refresh_memory();
                let host_bytes = system.total_memory();
                let mut effective_bytes = system
                    .cgroup_limits()
                    .map(|limits| limits.total_memory)
                    .filter(|&bytes| bytes > 0)
                    .map_or(host_bytes, |limit| host_bytes.min(limit));
                if let (Ok(mountinfo), Ok(proc_self_cgroup)) = (
                    std::fs::read_to_string("/proc/self/mountinfo"),
                    std::fs::read_to_string("/proc/self/cgroup"),
                ) && let Some((mountpoint, self_dir)) =
                    cgroup_v2_self_dir(&mountinfo, &proc_self_cgroup)
                    && let Some(nested) = cgroup_v2_nested_memory_max(&mountpoint, &self_dir)
                {
                    effective_bytes = effective_bytes.min(nested);
                }
                auto_teacher_shuffle_buffer_mib_for_bytes(effective_bytes)
            }
        }
    }
}

// ===========================================================================
// CLI (clap)
// ===========================================================================

/// Shogi NNUE trainer.
///
/// Pick the NNUE architecture to train with the `layerstack` / `simple`
/// subcommands. Shared options are global arguments and may be placed before or
/// after the subcommand. Passing `--data <PSV|HCPE>` runs the training loop;
/// omitting it runs a GPU smoke test that exercises the forward/backward path.
#[derive(Parser, Debug)]
#[command(name = "nnue-train", about = "Shogi NNUE trainer")]
pub(crate) struct Cli {
    /// Training data file: PSV (`PackedSfenValue`, 40 bytes per position), a compressed
    /// PSV written by `psv-zstd compress` when the extension is `.zst`, or HCPE
    /// (`HuffmanCodedPosAndEval`, 38 bytes per position) when the extension is `.hcpe`.
    /// Compressed and uncompressed PSV files can be combined.
    /// Repeat the flag to train on several files of one format, read in the given
    /// order as one data set. When omitted, runs a GPU smoke test.
    #[arg(long, global = true)]
    pub(crate) data: Vec<PathBuf>,

    /// Additional teacher file, sampled independently of the concatenated --data stream.
    /// Repeat with --mix-rate in matching order. Must use the same record format as --data
    /// (PSV and compressed PSV can be combined).
    /// Uses the stored score unless a mixed-teacher label option is set.
    #[arg(long, global = true,
        conflicts_with_all = ["eval_only", "rescore_input"])]
    pub(crate) mix_data: Vec<PathBuf>,

    /// Expected fraction of training positions from the corresponding --mix-data file.
    /// Each rate must be finite and positive; their sum must be less than 1.
    /// The remaining fraction comes from --data. Pair repeated values in matching order.
    /// Rates apply after reader sampling; worker-side bucket rejection can change observed fractions.
    #[arg(long, global = true)]
    pub(crate) mix_rate: Vec<f64>,

    /// Drop records with absolute score at or above N. Repeat once per --mix-data file,
    /// in matching order. Use inherit or omit the option to inherit --score-drop-abs.
    #[arg(long, global = true, value_name = "N|inherit", value_parser = parse_mix_score_limit::<i32>)]
    pub(crate) mix_score_drop_abs: Vec<Option<i32>>,

    /// Clamp scores to [-N, N] after dropping records. Repeat once per --mix-data file,
    /// in matching order. Use inherit or omit the option to inherit --score-clamp-abs.
    /// If both limits are set for a teacher, the clamp must be below the drop threshold.
    #[arg(long, global = true, value_name = "N|inherit", value_parser = parse_mix_score_limit::<i16>)]
    pub(crate) mix_score_clamp_abs: Vec<Option<i16>>,

    /// Keep unmarked records from each --mix-data file with probability F in [0, 1].
    /// Repeat once per file in matching order. Use inherit or omit the option
    /// to inherit the main sampling filters.
    #[arg(long, global = true, value_name = "F|inherit", value_parser = parse_mix_override::<f64>)]
    pub(crate) mix_keep_rate: Vec<Option<f64>>,

    /// Dual-label selection for each --mix-data file, repeated in matching order.
    /// Omit or use none to disable dual-label selection; inherit requires --dual-label-psv.
    #[arg(long, global = true, value_enum)]
    pub(crate) mix_dual_label_psv: Vec<MixDualLabelPsvArg>,

    /// Score sidecar for each --mix-data file in matching order. Use none for
    /// files without a sidecar. A sidecar conflicts with dual-label selection for that file.
    #[arg(long, global = true, value_name = "PATH|none")]
    pub(crate) mix_score_override: Vec<PathBuf>,

    /// In-check mask for each --mix-data file in matching order, written by the
    /// in-check-mask subcommand. Use none for files without a mask. Requires --skip-in-check.
    #[arg(long, global = true, value_name = "PATH|none")]
    pub(crate) mix_in_check_mask: Vec<PathBuf>,

    /// Seed hashed with the mixed-stream position number to select each teacher.
    /// Teacher selection has no mutable random-generator state.
    #[arg(long, global = true, default_value_t = 0)]
    pub(crate) mix_seed: u64,

    /// PSV or HCPE file for held-out validation. Pass positions that are never used for
    /// a gradient update, separate from the training `--data`. When set, a
    /// forward-only validation pass runs at the end of each superbatch and
    /// reports test_loss (mean held-out loss) and test_accuracy (agreement
    /// between the output sign and the game result) in the training log and
    /// experiment.json. Used for early detection of divergence and overfitting.
    /// Mutually exclusive with `--test-tail-positions`.
    #[arg(long, global = true, conflicts_with = "test_tail_positions")]
    pub(crate) test_data: Option<PathBuf>,

    /// Reserve the last N positions of `--data` as a same-file held-out
    /// validation set: training reads positions in `[0, file_end - N * R)`
    /// and validation reads `[file_end - N * R, file_end)`, where R is the record
    /// size (40 for PSV, 38 for HCPE). Useful when the training data is too large
    /// to split into separate files. Mutually exclusive with `--test-data`.
    /// The whole tail is evaluated unless `--test-positions` sets a smaller limit.
    #[arg(long, global = true, conflicts_with = "test_data")]
    pub(crate) test_tail_positions: Option<u64>,

    /// Maximum positions per held-out validation pass. Omit it to evaluate every
    /// usable position in the chosen source (the whole `--test-data` file or the
    /// whole reserved tail). With a limit, the first usable positions up to the
    /// limit are used. The count is rounded down to a multiple of 16 regardless of
    /// training batch size, and at least 16 usable positions are required. The
    /// held-out set is kept in host memory (about 40 bytes per position) and
    /// features are extracted one batch at a time during evaluation. Used with
    /// --test-data or --test-tail-positions.
    #[arg(long, global = true)]
    pub(crate) test_positions: Option<usize>,

    /// Output directory for checkpoints (writes `{net_id}-{superbatch}.bin`).
    /// Training also reads control.json here unless --control-file overrides it;
    /// a missing control.json is silently ignored.
    #[arg(long, default_value = "checkpoints", global = true)]
    pub(crate) output: PathBuf,

    /// Inference checkpoint format. `yaneuraou` is available only for a
    /// LayerStack trained with `--bucket-mode kingrank9` and writes an SFNN
    /// evaluation file directly.
    #[arg(long, value_enum, default_value_t = OutputFormatArg::Tatara, global = true)]
    pub(crate) output_format: OutputFormatArg,

    /// Network id (used in checkpoint file names).
    #[arg(long, default_value = "rshogi", global = true)]
    pub(crate) net_id: String,

    /// Input feature set. One of: halfkp, halfka-split, halfka-merged,
    /// halfka-hm-split, halfka-hm-merged. Determines the FT input dimension and
    /// the number of active features. The default halfka-hm-merged is
    /// king-symmetric merged HalfKA.
    #[arg(long, default_value = "halfka-hm-merged", global = true)]
    pub(crate) feature_set: String,

    /// `name` field in experiment.json (display name in the experiment-tracking
    /// UI). Defaults to net_id, or `{net_id} (resume @sb{start superbatch})`
    /// when `--resume` is used.
    #[arg(long, global = true)]
    pub(crate) experiment_name: Option<String>,

    /// Number of superbatches to train (runs 1..=superbatches). The default of
    /// 10 is for smoke testing; use a much larger value for real training.
    #[arg(long, default_value_t = 10, global = true)]
    pub(crate) superbatches: usize,

    /// Override the training control file (default: control.json under --output).
    /// target_superbatches is read at each superbatch start and is at least the current
    /// superbatch. Values below the resume start are ignored. Extending beyond the original
    /// --superbatches requires LR and WDL schedules without a horizon. Otherwise the trainer
    /// caps the target at the original --superbatches and warns once per run.
    /// Applied targets are appended to control_history.jsonl and recorded in experiment.json.
    /// Missing files are silently ignored.
    /// pause is read at startup and superbatch ends.
    /// A control-file rewrite after startup with pause=true saves a resumable checkpoint
    /// and exits with code 75, unless training completes at that boundary.
    /// Startup pause=true is ignored; rewrite the file with pause=true to request a pause.
    /// Paths without training output, such as smoke tests, have no default control file.
    #[arg(long, global = true)]
    pub(crate) control_file: Option<PathBuf>,

    /// Number of batches per superbatch.
    #[arg(long, default_value_t = 6104, global = true)]
    pub(crate) batches_per_superbatch: usize,

    /// Number of positions per batch. Affects both GPU throughput and training
    /// dynamics. The default of 16384 is for smoke testing.
    #[arg(long, default_value_t = 16384, global = true)]
    pub(crate) batch_size: usize,

    /// Initial learning rate.
    #[arg(long, default_value_t = 8.75e-4, global = true)]
    pub(crate) lr: f32,

    /// Learning-rate schedule shape. --lr is the starting (or, for one-cycle and
    /// wsd, the peak) rate. One-cycle and wsd can use optimizer updates via
    /// --lr-total-steps.
    ///
    /// - step (default): multiply --lr by --lr-gamma every --lr-step
    ///   superbatches. Bit-identical to the historical behaviour.
    /// - constant: hold --lr for the whole run (--lr-gamma / --lr-step ignored).
    /// - drop: hold --lr, then multiply by --lr-gamma once after --lr-step
    ///   superbatches.
    /// - linear / cosine / exponential: decay from --lr to --lr-final by
    ///   --lr-final-superbatch (defaults to --superbatches), then hold
    ///   --lr-final. exponential requires --lr-final > 0.
    /// - one-cycle: warm up from --lr/--lr-div-factor to the peak --lr over the
    ///   first --lr-warmup-pct of the cycle, then cosine-anneal to
    ///   --lr/--lr-div-factor/--lr-final-div-factor.
    /// - wsd (warmup-stable-decay): rise linearly from --lr/--lr-div-factor to
    ///   --lr over the first --lr-warmup-pct of the horizon, hold --lr, then
    ///   cosine-decay over the last --lr-decay-pct to
    ///   --lr/--lr-div-factor/--lr-final-div-factor. Without --lr-total-steps
    ///   the horizon is --lr-final-superbatch (defaults to --superbatches).
    #[arg(long, value_enum, default_value_t = LrScheduleArg::Step, global = true)]
    pub(crate) lr_schedule: LrScheduleArg,

    /// LR gamma. For --lr-schedule step, multiplies the LR every --lr-step
    /// superbatches; for drop, the one-shot multiplier applied after --lr-step
    /// superbatches. Ignored by the other schedules.
    #[arg(long, default_value_t = 0.992, global = true)]
    pub(crate) lr_gamma: f32,

    /// LR step. For --lr-schedule step, the superbatch interval at which the LR
    /// is multiplied by --lr-gamma; for drop, the superbatch after which the LR
    /// drops once. Ignored by the other schedules.
    #[arg(long, default_value_t = 1, global = true)]
    pub(crate) lr_step: usize,

    /// Final learning rate for the linear / cosine / exponential decay
    /// schedules. The LR decays from --lr to this value by
    /// --lr-final-superbatch and then holds. exponential requires a value > 0
    /// (it interpolates the LR geometrically). Ignored by the other schedules.
    #[arg(long, default_value_t = 1e-5, global = true)]
    pub(crate) lr_final: f32,

    /// Superbatch by which the linear / cosine / exponential decay reaches
    /// --lr-final, or the superbatch horizon of wsd without --lr-total-steps.
    /// When omitted, the horizon is taken from (in priority order): the saved
    /// horizon in a v5+ --resume checkpoint, else --superbatches.
    /// Passing this flag explicitly always wins, even over a resumed
    /// checkpoint's saved horizon. Without --lr-total-steps, one-cycle restores
    /// its saved superbatch horizon over --superbatches. A checkpoint written before v5 (or by a
    /// schedule without a horizon) carries none, so resume falls back to
    /// --superbatches. Ignored by the other schedules.
    #[arg(long, global = true)]
    pub(crate) lr_final_superbatch: Option<usize>,

    /// Warm up the learning rate over the first N batches of the first
    /// superbatch, ramping from a small fraction of the scheduled LR up to it,
    /// on top of any --lr-schedule. Applies to every schedule except one-cycle
    /// and wsd (which carry their own warmup). When omitted, no batch-level
    /// warmup.
    #[arg(long, global = true)]
    pub(crate) lr_warmup_steps: Option<usize>,

    /// one-cycle and wsd: total optimizer updates, independent of --superbatches.
    /// Resume preserves the saved value. An explicit different value is
    /// rejected for one-cycle; for wsd it starts a decay of a different length
    /// from a checkpoint in the stable phase.
    #[arg(long, global = true)]
    pub(crate) lr_total_steps: Option<u64>,

    /// one-cycle and wsd: fraction of the horizon spent warming up from the
    /// initial LR to the peak --lr. Must be in [0.0, 1.0], and below 1.0 for wsd.
    #[arg(long, default_value_t = 0.2, global = true)]
    pub(crate) lr_warmup_pct: f32,

    /// one-cycle and wsd: the initial LR is --lr divided by this factor (the peak
    /// is --lr). Must be >= 1 so the initial LR does not exceed the peak.
    #[arg(long, default_value_t = 25.0, global = true)]
    pub(crate) lr_div_factor: f32,

    /// one-cycle and wsd: the final LR is the initial LR (--lr / --lr-div-factor)
    /// divided by this factor. Must be > 0.
    #[arg(long, default_value_t = 1e4, global = true)]
    pub(crate) lr_final_div_factor: f32,

    /// wsd only: fraction of the horizon at the end spent decaying from the
    /// peak --lr to the final LR. Must be in [0.0, 1.0].
    #[arg(long, default_value_t = 0.25, global = true)]
    pub(crate) lr_decay_pct: f64,

    /// WDL blend lambda (constant and the base of a cosine cycle). Mutually exclusive with the linear-taper
    /// pair `--start-wdl` / `--end-wdl`.
    #[arg(long, default_value_t = 0.0, global = true)]
    pub(crate) wdl: f32,

    /// Start of a linear WDL lambda taper, used at the first superbatch. Requires
    /// `--end-wdl`; the lambda interpolates linearly from `--start-wdl` to
    /// `--end-wdl` across superbatches. Conflicts with `--wdl`.
    #[arg(long, global = true, conflicts_with = "wdl")]
    pub(crate) start_wdl: Option<f32>,

    /// End of a linear WDL lambda taper, reached at the final superbatch. Requires
    /// `--start-wdl`. Conflicts with `--wdl`.
    #[arg(long, global = true, conflicts_with = "wdl")]
    pub(crate) end_wdl: Option<f32>,

    /// Add a cosine cycle around the `--wdl` base. A negative delta is allowed
    /// when the sum of `--wdl` and delta remains in [0, 1].
    #[arg(
        long,
        global = true,
        allow_negative_numbers = true,
        conflicts_with_all = ["start_wdl", "end_wdl"]
    )]
    pub(crate) wdl_cycle_delta: Option<f32>,

    /// Fraction of the cycle horizon used for the warmup.
    #[arg(
        long,
        default_value_t = 0.25,
        global = true,
        requires = "wdl_cycle_delta"
    )]
    pub(crate) wdl_cycle_warmup_pct: f32,

    /// Horizon of the WDL cycle in superbatches; defaults to `--superbatches`.
    #[arg(long, global = true, requires = "wdl_cycle_delta")]
    pub(crate) wdl_schedule_superbatch: Option<usize>,

    /// Train positions whose WDL label is 0.5 (a draw, or a position without a
    /// game result) on the score target only (lambda 0). Genuine draws such as
    /// repetition draws also use the score-only target.
    #[arg(long, global = true)]
    pub(crate) wdl_ignore_draws: bool,

    /// Standard deviation of independent WDL lambda noise per training position.
    #[arg(long, global = true, default_value_t = 0.0, value_name = "STD")]
    pub(crate) wdl_jitter_sample: f32,

    /// Stationary standard deviation of WDL lambda noise shared by a training batch.
    #[arg(long, global = true, default_value_t = 0.0, value_name = "STD")]
    pub(crate) wdl_jitter_batch: f32,

    /// Batch jitter decay in [0, 1). Zero gives independent noise across batches.
    #[arg(long, global = true, default_value_t = 0.0, value_name = "D")]
    pub(crate) wdl_jitter_batch_decay: f64,

    /// Scale both WDL jitter terms by the WDL cycle's cosine coefficient.
    #[arg(long, global = true, requires = "wdl_cycle_delta")]
    pub(crate) wdl_jitter_cycle: bool,

    /// Seed for WDL lambda jitter (default: 0 when jitter is enabled).
    #[arg(long, global = true, value_name = "N")]
    pub(crate) wdl_jitter_seed: Option<u64>,

    /// Fixed WDL lambda for held-out validation. If omitted, validation uses the
    /// training lambda schedule.
    #[arg(long, global = true)]
    pub(crate) validation_wdl: Option<f32>,

    /// Run held-out validation every N superbatches and at the last one. Training does not
    /// change. best_test_loss considers only the validated superbatches.
    #[arg(long, global = true, default_value_t = 1, value_name = "N", value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
    pub(crate) validation_rate: usize,

    /// Score scale for the sigmoid loss (`loss_scale = 1 / scale`). On the
    /// layerstack subcommand this is unused when `--win-rate-model` is set (WRM
    /// loss uses the `--wrm-*` scaling instead). The simple trainer uses it to
    /// derive the exported `fv_scale` when `simple --fv-scale` is omitted and
    /// neither `--init-from` nor a v9+ `--resume` checkpoint supplies a value.
    /// When `simple --fv-scale` is omitted, `--scale` must equal
    /// `--wrm-nnue2score` whether or not weights are loaded.
    #[arg(long, default_value_t = 290.0, global = true)]
    pub(crate) scale: f32,

    /// Write a checkpoint every `save_rate` superbatches (and at the end).
    #[arg(long, default_value_t = 20, global = true)]
    pub(crate) save_rate: usize,

    /// Save a raw checkpoint and loader state every N superbatches between regular saves.
    /// Keep the two highest-numbered pairs in latest-checkpoints/ under --output.
    /// Regular saves are still all kept by default. Requires 1 <= N < --save-rate.
    #[arg(long, global = true, value_name = "N")]
    pub(crate) latest_checkpoint_rate: Option<usize>,

    /// Keep each training position with this probability (0 < R <= 1; default: 1).
    #[arg(long, global = true)]
    pub(crate) keep_rate: Option<f64>,
    /// Discard training PSV records whose game ply is at most this value. HCPE is unsupported.
    #[arg(long, global = true)]
    pub(crate) min_ply: Option<u16>,
    /// Training PSV ply probabilities, e.g. "0:0.025,22:0.05,32:1"; linear between points, constant outside.
    #[arg(long, global = true)]
    pub(crate) ply_keep_curve: Option<nnue_train::sampling::PlyKeepCurve>,
    /// Keep probabilities in bucket order, one per bucket. Uses LayerStack routing by default.
    #[arg(long, global = true, value_delimiter = ',')]
    pub(crate) bucket_keep_rates: Option<Vec<f64>>,
    /// Group positions for thinning by a bucket spec, such as ownking:2/3/7+oppking:2/3/7.
    #[arg(long, global = true)]
    pub(crate) keep_bucket_spec: Option<shogi_features::BucketSpec>,
    /// Thin by game progress using a progress.bin coefficient file.
    #[arg(long, global = true)]
    pub(crate) keep_progress_coeff: Option<PathBuf>,
    /// Number of game-progress buckets for thinning (1–64, default: 8).
    #[arg(long, global = true)]
    pub(crate) keep_num_buckets: Option<usize>,
    /// Log exact reads and survivors by sampling bucket. Independent bucket definitions otherwise only compute a bucket when needed to decide whether to keep a position.
    #[arg(long, global = true)]
    pub(crate) monitor_keep_buckets: bool,
    /// Stateless training sampling seed (default: 0), combined with teacher ID, epoch and physical record index.
    #[arg(long, global = true)]
    pub(crate) skip_seed: Option<u64>,

    /// Exclude positions with `|score| >= score_drop_abs` from the loss.
    #[arg(long, global = true)]
    pub(crate) score_drop_abs: Option<i32>,

    /// Exclude positions where the side-to-move king is in check from all training teachers, including tree samples. Exclusion counts follow score and keep-rate/ply filters and include prefetched epochs. Validation data is unchanged. Normal input restore rejects changes; --resume-input restart and explicit --start-superbatch allow changes. Old checkpoints without a loader sidecar only warn.
    #[arg(long, global = true)]
    pub(crate) skip_in_check: bool,

    /// Precomputed check results for --data, written by the in-check-mask subcommand from the same files in the same order. With --skip-in-check, the marked rows are excluded without decoding every row for check detection; the training stream and the exclusion counts stay the same. The mask depends only on the positions, so it also fits a teacher with the same rows and different scores. Startup checks its size and compares it with rows sampled across the teacher. Requires --skip-in-check.
    #[arg(long, global = true, value_name = "PATH")]
    pub(crate) in_check_mask: Option<PathBuf>,

    /// Exclude rows marked by a bitmap from the primary --data training stream, including tree samples. Bit k (least significant first) of byte j marks physical row 8*j+k across --data files in order. Supply one bit per row, with zero padding in the last byte. Mixed teachers and validation data are unaffected. After score and keep-rate/ply filters, rows marked by the bitmap count toward skipped_by_mask before --skip-in-check and before per-bucket keep rates, so the count can include rows that bucket thinning would also drop. Normal input restore compares the SHA-256 of the whole bitmap, read at startup. Per-teacher counts appear in [sampling] logs and experiment.json results.
    #[arg(long, global = true, value_name = "PATH")]
    pub(crate) skip_mask: Option<PathBuf>,

    /// Saturate the teacher score of surviving positions to `[-N, N]` (applied
    /// after the `--score-drop-abs` filter when set, so e.g. mate stamps are
    /// dropped, not clamped; without that filter they are clamped into range).
    /// Useful to normalise teacher files whose encode variants clip at
    /// different ceilings. Must be in `[1, 32767]`.
    #[arg(long, global = true, value_parser = clap::value_parser!(i16).range(1..))]
    pub(crate) score_clamp_abs: Option<i16>,

    /// Read little-endian i16 scores from a sidecar aligned to the --data records.
    #[arg(long, global = true, requires = "data")]
    pub(crate) score_override: Option<PathBuf>,

    /// Preserve the base `--data` score where the corresponding LSB-first bitmap bit is set.
    #[arg(long, global = true, requires = "score_override")]
    pub(crate) score_override_mask: Option<PathBuf>,

    /// Read the teacher score from the DL label embedded at bytes 34-35 of each `--data`
    /// PSV record. `all` uses it for every record; `gated` preserves the base score when
    /// padding bit 0 is set. This also applies to a same-file tail reserved by
    /// `--test-tail-positions`. An external `--test-data` file is always read unchanged.
    #[arg(
        long,
        global = true,
        value_enum,
        requires = "data",
        conflicts_with_all = ["score_override", "score_override_mask"]
    )]
    pub(crate) dual_label_psv: Option<DualLabelPsvArg>,

    /// Train positions whose PSV padding bit 1 is set on the score term only
    /// (WDL weight 0). Requires PSV training data; records with padding bits other than
    /// bit 0 and bit 1 are rejected, and marked positions must not appear in held-out data.
    #[arg(long, global = true, requires = "data")]
    pub(crate) tree_sample_eval_only: bool,

    /// Keep marked tree samples with probability F in [0, 1] (default: 1).
    /// Marked samples bypass the game-record sampling filters.
    #[arg(
        long,
        global = true,
        value_name = "F",
        requires = "tree_sample_eval_only"
    )]
    pub(crate) tree_sample_accept: Option<f64>,

    /// Primary training teacher only. Apply --decided-accept at or above this absolute
    /// target score, before clamping. With --tree-sample-eval-only, marked samples
    /// are exempt. N is in [1, 32768] (the largest |score| of a PSV record).
    #[arg(long, global = true, value_name = "N", value_parser = clap::value_parser!(i32).range(1..=32768))]
    pub(crate) decided_score: Option<i32>,

    /// Keep eligible primary teacher positions with probability F in [0, 1].
    /// Specify together with --decided-score.
    #[arg(long, global = true, value_name = "F")]
    pub(crate) decided_accept: Option<f64>,

    /// Sample primary PSV training positions by WRM agreement with their game result.
    /// Uses the target score and --wrm-target-offset / --wrm-target-scaling.
    /// Draws, score-only rows, marked tree samples and --mix-data are exempt.
    #[arg(long, global = true)]
    pub(crate) wld_skip: bool,

    /// Inject weights from a quantised NNUE binary before training starts
    /// (pretrained start). Training runs with the FT factorizer disabled.
    /// The optimizer state (m/v/slow/step) is
    /// **reset** — use `--resume` for a true resume (`--init-from` and
    /// `--resume` are mutually exclusive).
    #[arg(long, global = true)]
    pub(crate) init_from: Option<PathBuf>,

    /// Seed randomized weight initialization. With --resume, repeat the original
    /// seed for recipe matching. Weight values come from the checkpoint.
    #[arg(long, global = true, value_name = "u64")]
    pub(crate) init_seed: Option<u64>,

    /// Read only FT (including Threat and PSQT) from --init-from; initialize output
    /// layers with --init-l1/--init-l2/--init-l3. PSQT requires matching bucket
    /// routing recorded in the source net. LayerStack only.
    #[arg(long, global = true, requires = "init_from", conflicts_with_all = ["resume", "eval_only", "rescore_input"])]
    pub(crate) init_ft_only: bool,

    /// Keep FT weights, bias, Threat and PSQT fixed, skipping their backward and
    /// optimizer updates. LayerStack only.
    #[arg(long, global = true)]
    pub(crate) freeze_ft: bool,

    /// Load weights (via --init-from / --resume), evaluate held-out test_loss /
    /// test_accuracy once, and exit without training. Requires held-out data
    /// (--test-tail-positions or --test-data).
    #[arg(long, global = true)]
    pub(crate) eval_only: bool,

    /// Rescore mode: read every record of this PSV in input order, run the
    /// forward pass of the loaded network (via --init-from / --resume), and
    /// write a little-endian i16 score sidecar `<input name>.scores.i16` into
    /// --rescore-output. No training happens; unrelated to --data. Requires
    /// --rescore-output and --rescore-score-scale.
    #[arg(long, global = true)]
    pub(crate) rescore_input: Option<PathBuf>,

    /// Write diagnostic scores from a raw checkpoint to
    /// `<input name>.scores.i16.qat-forward` using the FP32 FT validation path.
    /// Requires --rescore-input and --resume.
    #[arg(long, global = true)]
    pub(crate) rescore_qat_forward: bool,

    /// Output directory for the rescore sidecar, its completion markers, and
    /// the `.meta.json` companion. Used only with --rescore-input.
    #[arg(long, global = true)]
    pub(crate) rescore_output: Option<PathBuf>,

    /// Centipawn conversion for the rescore sidecar: `score = net_output *
    /// this` before rounding and clipping. Must be given explicitly (there is
    /// no safe default; pass the nnue2score value the net generation was
    /// trained with). Used only with --rescore-input.
    #[arg(long, global = true, value_parser = parse_positive_f32)]
    pub(crate) rescore_score_scale: Option<f32>,

    /// Saturate rescore sidecar scores to +/- this value (must be >= 1; 0 or a
    /// negative value would clamp every label to a constant). The default
    /// matches the rshogi rescore_psv default so GPU and CPU sidecars stay
    /// comparable.
    #[arg(long, global = true, default_value_t = 10000,
          value_parser = clap::value_parser!(i16).range(1..))]
    pub(crate) rescore_score_clip: i16,

    /// Zero a subset of the loaded threat FT rows before eval/train, to measure
    /// that subset's eval contribution (threat net + --init-from only). One of:
    /// all | slider-attacker | step-attacker | bigslider-attacker | defense |
    /// attack | same-class | random:<seed>:<dims>.
    #[arg(long, global = true)]
    pub(crate) threat_ablate: Option<String>,

    /// Print a pair-class L2-norm breakdown of the loaded threat FT weights and
    /// exit (no eval; threat net + --init-from only).
    #[arg(long, global = true)]
    pub(crate) threat_norm_dump: bool,

    /// Resume training by restoring weights + optimizer state
    /// (m/v/slow/step) from a raw checkpoint (`{net_id}-{sb}.ckpt`) — a true
    /// resume. Mutually exclusive with `--init-from` (which injects weights only
    /// and resets the optimizer). When `--start-superbatch` is omitted, resumes
    /// from the superbatch recorded in the checkpoint + 1. A v5+ checkpoint also
    /// stores the LR-schedule horizon; on resume the saved horizon is restored
    /// so the LR curve is reproduced independently of --superbatches (see
    /// --lr-final-superbatch for the full precedence). An adjacent .loader.json
    /// restores every teacher's input position, mixing selection counter, and shuffle
    /// window. Missing metadata warns and restarts input. All teacher basenames/sizes,
    /// sampling probabilities, mixing rates/seeds, and other input settings
    /// must match; absolute teacher paths may change. Bucket sampling also checks
    /// bucket mode/count and the progress coefficient file size and SHA-256.
    /// Shuffle windows require the same actual record count per window.
    /// The sidecar format is version 1; unknown versions are rejected.
    /// Delete .loader.json to restart teacher input without restoring positions.
    /// With --start-superbatch, input restarts with a warning.
    /// Keep the sidecar together with the checkpoint.
    #[arg(long, global = true)]
    pub(crate) resume: Option<PathBuf>,

    /// With `--resume`, record in experiment.json whether this run continues the
    /// checkpoint's training (`resume`) or starts a new experiment from it
    /// (`fork`). When omitted, it is `resume` if the net id and the training
    /// recipe match the checkpoint's run, and `fork` otherwise. The recipe is
    /// the training parameters and the training data name, leaving out the
    /// superbatch count (unless a WDL schedule ends at it), the start
    /// superbatch, initialisation, and settings that do not change the
    /// training data or how it is learned (build, backend, threads, the
    /// shuffle window size, external validation data and its WDL, and the LR
    /// gamma / step, which the recorded LR schedule already covers whenever
    /// they apply).
    /// Checkpoints written before this was recorded leave it out unless
    /// this option is given.
    #[arg(long, global = true, requires = "resume")]
    pub(crate) lineage_kind: Option<LineageKindArg>,

    /// How `--resume` treats the teacher input positions saved in the `.loader.json`
    /// next to the checkpoint. `restore` continues reading the teachers where the
    /// checkpoint stopped and fails at startup, listing the differences, when the
    /// teachers or input settings (batch size, shuffle, skipping, mixing, ...) differ
    /// from the saved ones. `restart` keeps the weights and optimizer state but reads
    /// the teachers from the beginning; use it when resuming with changed teachers or
    /// input settings.
    #[arg(long, global = true, value_enum, default_value_t = ResumeInputArg::Restore, requires = "resume")]
    pub(crate) resume_input: ResumeInputArg,

    /// Superbatch number to start training from (1-indexed, inclusive). When
    /// omitted: with `--resume`, the checkpoint's superbatch + 1; otherwise 1.
    /// An error if outside `1 <= N <= --superbatches` (may be set explicitly to
    /// redo past superbatches on resume). With --resume, warns and restarts teacher
    /// input from the beginning instead of restoring input positions.
    #[arg(long, global = true)]
    pub(crate) start_superbatch: Option<usize>,

    /// Keep only the most recent N raw checkpoints (`*.ckpt`) to save disk
    /// space. When omitted, all are kept. Raw state is large (~1.8GB each) and
    /// piles up over long runs, so setting this is recommended. Quantised `.bin`
    /// files (~116MB) are always kept regardless of this setting (inference
    /// artifacts).
    #[arg(long, global = true)]
    pub(crate) keep_checkpoints: Option<usize>,

    /// Use the win-rate-model loss. When set, uses the `loss_wrm` kernel
    /// (applies WRM to both prediction and target); otherwise uses `loss_wdl`
    /// (plain sigmoid-MSE + `--scale`). The learned net-output scale is governed
    /// by `--wrm-nnue2score`; the exported `fv_scale` determines how that output
    /// is converted back to engine scores.
    #[arg(long, global = true)]
    pub(crate) win_rate_model: bool,
    /// In-scaling for the WRM prediction side (default 340). Independent of the
    /// target-side scaling (`--wrm-target-scaling`). Used only when
    /// `--win-rate-model` is set.
    #[arg(long, default_value_t = 340.0, global = true)]
    pub(crate) wrm_in_scaling: f32,
    /// Center offset of the WRM prediction win-rate sigmoid, subtracted from the
    /// scaled net score inside `sigmoid((net*nnue2score - offset)/in_scaling)`
    /// (default 270). Independent of the target-side offset
    /// (`--wrm-target-offset`). Used only when `--win-rate-model` is set.
    #[arg(long, default_value_t = 270.0, global = true)]
    pub(crate) wrm_in_offset: f32,
    /// WRM nnue2score (`scorenet = net_output * --wrm-nnue2score`, default 600).
    /// Used only when `--win-rate-model` is set.
    #[arg(long, default_value_t = 600.0, global = true)]
    pub(crate) wrm_nnue2score: f32,
    /// Offset of the two symmetric WRM target sigmoid terms (default 270).
    /// Used with --win-rate-model or --wld-skip.
    #[arg(long, default_value_t = 270.0, global = true)]
    pub(crate) wrm_target_offset: f32,
    /// Input scale of the WRM target sigmoid (inverse of steepness, default
    /// 380). The defaults 270/380 are tuned for the chess score distribution;
    /// retune them if your score distribution differs. Used with
    /// --win-rate-model or --wld-skip.
    #[arg(long, default_value_t = 380.0, global = true)]
    pub(crate) wrm_target_scaling: f32,
    /// Exponent of the WRM error term `|qf - target|^pow_exp` (default 2.0, plain
    /// squared error). nnue-pytorch uses 2.5. Must be >= 1 (the gradient contains
    /// `|err|^(pow_exp-1)`). Used only when `--win-rate-model` is set; the default
    /// 2.0 keeps the loss kernel on its bit-identical squared-error path.
    #[arg(long, default_value_t = 2.0, global = true)]
    pub(crate) loss_pow_exp: f32,
    /// Asymmetric penalty for overprediction (default 0.0 = symmetric; must be
    /// non-negative). When set, positions where the prediction `qf` exceeds the
    /// target are weighted by `1 + qp_asymmetry`. Used only when
    /// `--win-rate-model` is set.
    #[arg(long, default_value_t = 0.0, global = true)]
    pub(crate) loss_qp_asymmetry: f32,
    /// Weight-boost parameter w1 (default 0.0, must be >= 0). Per-position loss
    /// weight is `1 + (2^w1 - 1) * ((pf-0.5)^2 * pf*(1-pf))^w2`, amplifying
    /// decisive positions; `w1 = 0` gives uniform weight 1 (no boost). The total
    /// loss is then normalised by the sum of weights. Used only when
    /// `--win-rate-model` is set.
    #[arg(long, default_value_t = 0.0, global = true)]
    pub(crate) loss_weight_boost_w1: f32,
    /// Weight-boost parameter w2 (default 0.5, the exponent in the weight
    /// formula, must be >= 0). Has no effect when `--loss-weight-boost-w1` is 0.
    /// Used only when `--win-rate-model` is set.
    #[arg(long, default_value_t = 0.5, global = true)]
    pub(crate) loss_weight_boost_w2: f32,
    /// Optimizer: ranger (RAdam with Lookahead), radam, adamw, or sgd (classical
    /// momentum). A raw checkpoint training resume uses the original optimizer.
    #[arg(long, default_value = "ranger", global = true)]
    pub(crate) optimizer: String,

    /// First-moment decay (beta1) for every optimizer, in [0, 1). When omitted,
    /// each optimizer uses its own default: 0.99 for ranger, 0.9 for radam,
    /// adamw, and sgd (the SGD momentum).
    #[arg(long, global = true)]
    pub(crate) beta1: Option<f32>,

    /// Start SGD from the raw RAdam checkpoint passed to --resume. Keeps the
    /// weights and gradient momentum and starts new learning-rate and input
    /// schedules. The caller must confirm the source run used --optimizer radam.
    #[arg(
        long,
        global = true,
        requires_all = ["resume", "lr", "data"],
        conflicts_with_all = ["start_superbatch", "resume_input", "lineage_kind", "eval_only", "rescore_input"]
    )]
    pub(crate) transfer_radam_momentum: bool,

    /// Weight decay coefficient for the optimizer (AdamW-style decoupled
    /// weight decay). The default 0.0 means no decay. A non-zero value slightly
    /// decays the weights of every weight group toward 0 on each step.
    #[arg(long, default_value_t = 0.0, global = true)]
    pub(crate) weight_decay: f32,
    /// Weight decay override for the FT param group (the feature-transformer
    /// input weights, plus the PSQT shortcut weights when --psqt is set). When
    /// unset, this group uses the global --weight-decay. The optimizer splits
    /// all trainable parameters into param groups — FT (input-side weights),
    /// L1 (the L1/L1 shared weights, which follow the dense group unless
    /// --l1-lr-mult is set), dense (the L2/L3 hidden-layer weights), and bias
    /// (every layer's bias) — each with its own weight decay and learning-rate
    /// multiplier. Leaving every per-group flag unset is bit-identical to the
    /// single --weight-decay path.
    #[arg(long, global = true)]
    pub(crate) ft_weight_decay: Option<f32>,
    /// LayerStack FT quantization scale for training and export (default: 127).
    /// Evaluation of a .bin uses the scale recorded in the file.
    #[arg(long, global = true, value_parser = ["127", "255"], value_name = "127|255")]
    ft_qa: Option<String>,
    /// Clamp merged LayerStack piece FT weights to ±127 divided by the FT scale.
    #[arg(long, global = true)]
    pub(crate) ft_weight_clamp_i8: bool,
    /// Target fraction of positions for native LayerStack FT weight gradients (0.05 to 1).
    /// Samples by gradient norm and divides each kept contribution by its probability.
    /// Uses the teacher shuffle seed. A value of 1 disables sampling. A list such as 0.35,0.5@81
    /// starts with 0.35 and uses 0.5 from superbatch 81 on; all its values must be below 1.
    #[arg(long, global = true, default_value = "1", value_name = "R[,R@SB...]")]
    pub(crate) ft_grad_keep: SuperbatchSchedule<f32>,
    /// Use export-quantized FT weights and bias in the training forward pass.
    /// In a new LayerStack run that quantizes from the first superbatch, the FT bias
    /// starts at 0.1 unless --init-ft-bias is set.
    #[arg(long, global = true)]
    pub(crate) ft_weight_qat: bool,
    /// Clamp merged forward weights to ±127 and sum as integers with --ft-weight-qat at scale 255.
    /// Clips the export copy too. Leaves the FP32 master intact. Requires native LayerStack,
    /// --ft-fp16 and --ft-fp16-out.
    #[arg(long, global = true)]
    pub(crate) ft_i8_clamp: bool,
    /// First superbatch (1-indexed) trained with --ft-weight-qat; earlier superbatches use unquantized FT weights.
    /// Delaying FT quantization can help when small initial weights round to zero at scale 127.
    /// With --rescore-qat-forward, the threshold is compared with the saved superbatch.
    #[arg(long, global = true, value_parser = clap::value_parser!(u64).range(1..))]
    pub(crate) ft_weight_qat_start_sb: Option<u64>,
    /// Clamp merged LayerStack Threat weights to ±127 divided by the FT scale.
    #[arg(long, global = true)]
    pub(crate) threat_weight_clamp_i8: bool,
    /// Optimizer steps between enabled piece FT and Threat clamps. Zero clamps at every superbatch boundary.
    #[arg(long, global = true)]
    pub(crate) ft_weight_clamp_i8_interval: Option<u64>,
    /// Weight decay override for the dense param group (the L1/L1 shared/L2/L3
    /// hidden-layer weights). Unset falls back to the global --weight-decay.
    #[arg(long, global = true)]
    pub(crate) dense_weight_decay: Option<f32>,
    /// Weight decay override for the bias param group (every layer's bias).
    /// Unset falls back to the global --weight-decay. Pass `0` to disable
    /// weight decay on biases (the common deep-learning default; opt-in here so
    /// the no-flag path stays bit-identical).
    #[arg(long, global = true)]
    pub(crate) bias_weight_decay: Option<f32>,
    /// Learning-rate multiplier for the FT param group: this group's per-step
    /// learning rate is the scheduled learning rate times this value. Unset
    /// means 1.0 (no scaling). Note: decoupled weight decay scales with the
    /// effective learning rate, so this multiplier also scales the group's
    /// effective weight decay.
    #[arg(long, global = true)]
    pub(crate) ft_lr_mult: Option<f32>,
    /// Multiply the LayerStack FT learning rate for real piece rows. Shared
    /// virtual rows keep the FT learning rate.
    #[arg(long, global = true)]
    pub(crate) ft_piece_lr_mult: Option<f32>,
    /// Multiply the LayerStack FT learning rate for real Threat rows and for the
    /// shared Threat square rows of --threat-square-factorize. Shared threat-pair
    /// rows use --threat-pair-virtual-lr-mult instead. Requires Threat features.
    #[arg(long, global = true)]
    pub(crate) threat_lr_mult: Option<f32>,
    /// Add training-only shared Threat rows for each attacker/attacked piece pair and
    /// from square, to square and relative offset. They are folded into the real
    /// Threat rows on export, so the network file is unchanged. Requires the native
    /// CUDA backend, the layerstack subcommand with the FT factorizer, --threat-profile
    /// and a Threat width (--threat-width, or --ft-out without it) that is a multiple of 8.
    #[arg(long, global = true)]
    pub(crate) threat_square_factorize: bool,

    /// Share additional piece FT rows within king ranks 1–3 and 4–6. Native LayerStack
    /// and HalfKA_hm-merged only. Requires the FT factorizer, --threat-profile and an --ft-out
    /// divisible by 4. Conflicts with --psqt and --precision-steps.
    #[arg(long, global = true)]
    pub(crate) king_region_factorize: bool,
    /// Weight of the training-only king safety and declaration point regression.
    #[arg(long, global = true, default_value_t = 0.0)]
    pub(crate) king_aux_weight: f32,
    /// Sample the auxiliary-to-main FT gradient norm ratios once per superbatch.
    #[arg(long, global = true)]
    pub(crate) king_aux_stats: bool,
    /// Share piece FT rows by signed offsets from the perspective king. Has the requirements of
    /// --king-region-factorize and cannot be combined with it.
    #[arg(long, global = true)]
    pub(crate) king_relative_factorize: bool,
    /// Multiply the FT learning rate for the shared king-relative piece rows. Defaults to 1.0.
    #[arg(long, global = true)]
    pub(crate) king_relative_virtual_lr_mult: Option<f32>,
    /// Multiply the FT learning rate for the shared king-region piece rows. Defaults to 1.0.
    #[arg(long, global = true)]
    pub(crate) king_region_virtual_lr_mult: Option<f32>,
    /// Multiply the FT learning rate for the shared Threat square rows of
    /// --threat-square-factorize, on top of --threat-lr-mult. Defaults to 0.15.
    #[arg(long, global = true)]
    pub(crate) threat_square_virtual_lr_mult: Option<f32>,
    /// Multiply the FT learning rate for the shared threat-pair rows of the FT
    /// factorizer. Defaults to 1.0.
    #[arg(long, global = true)]
    pub(crate) threat_pair_virtual_lr_mult: Option<f32>,
    /// Learning-rate multiplier for LayerStacks L2 and L3 weights. Also
    /// applies to L1 weights when --l1-lr-mult is unset. Defaults to 1.0.
    #[arg(long, global = true)]
    pub(crate) dense_lr_mult: Option<f32>,
    /// Multiply the scheduled learning rate for L1 weights, including shared L1
    /// weights in LayerStacks. Defaults to the dense multiplier in LayerStacks
    /// and to 1.0 in simple. L1 biases keep their own learning rate. Decoupled
    /// weight decay scales with the resulting learning rate.
    #[arg(long, global = true)]
    pub(crate) l1_lr_mult: Option<f32>,
    /// Weight decay for shared L1 weights only (LayerStack). Defaults to dense decay.
    #[arg(long, global = true)]
    pub(crate) l1_shared_weight_decay: Option<f32>,
    /// Correct AdamW moment estimates using the accumulated optimizer step count.
    #[arg(long, global = true)]
    pub(crate) adam_bias_correction: bool,
    /// Learning-rate multiplier for the bias param group: this group's per-step
    /// learning rate is the scheduled learning rate times this value. Unset
    /// means 1.0.
    #[arg(long, global = true)]
    pub(crate) bias_lr_mult: Option<f32>,
    /// Enable norm loss (per-weight-group L2-norm regularisation, Georgiou et
    /// al. 2021). With the default `false`, the optimizer step is bit-identical
    /// to the baseline. When enabled, each step (just before the optimizer update)
    /// every targeted weight group is nudged so its L2 norm relaxes toward 1
    /// (the oblique manifold): the 2D layer weights per output neuron (FT /
    /// L1 shared / L1 / L2 / L3), the PSQT shortcut weights per output bucket (when
    /// --psqt is enabled), and 1D biases by their whole-tensor norm. Strength
    /// is set by --norm-loss-factor. An opt-in regularizer whose playing-strength
    /// effect must be confirmed by SPRT.
    #[arg(long, global = true)]
    pub(crate) norm_loss: bool,
    /// Norm loss strength (only used when --norm-loss is set). Each step every
    /// targeted weight w is multiplied by
    /// `1 - lr * 2 * factor * (1 - 1 / (||w_group||_2 + eps))`. The default 1e-4
    /// matches the Ranger21 reference.
    #[arg(long, default_value_t = 1e-4, global = true)]
    pub(crate) norm_loss_factor: f32,
    /// Number of dataloader prefetch workers for decoding, feature extraction,
    /// and bucket computation. Training receives batches in input order regardless
    /// of worker completion order. With bucket sampling, workers read numbered raw
    /// chunks under the input lock, then decode and filter outside the lock.
    /// Accepted positions are assembled in chunk order into full batches.
    /// The same number of helper threads reads teacher rows ahead and applies the filters
    /// that do not depend on the bucket.
    /// Held-out validation also decodes with up to this many threads.
    #[arg(long, default_value_t = 16, global = true)]
    pub(crate) threads: usize,
    /// Decompression threads for each compressed teacher file (`.psv.zst`) being read.
    /// They decompress frames ahead of the dataloader. Raise it when a compressed
    /// teacher limits the training speed. Ignored for uncompressed input.
    #[arg(long, default_value_t = nnue_train::zstd_psv::DEFAULT_DECODE_THREADS,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..=64),
        global = true)]
    pub(crate) zstd_decode_threads: usize,
    /// Teacher shuffle window memory in MiB, per window, including record metadata. The default 0 reads the teacher
    /// sequentially without windows (teachers are expected to be pre-shuffled on disk).
    /// A positive value enables double-buffered read-ahead plus per-epoch in-window shuffle;
    /// `auto` sizes the window to 1/16 of total RAM (or the cgroup limit, including nested
    /// cgroup v2 limits), capped at 4096 MiB. Two windows are kept, so window
    /// memory (including record metadata) is approximately twice the resolved value.
    #[arg(long, default_value = "0", global = true)]
    pub(crate) teacher_shuffle_buffer_mib: TeacherShuffleBufferMib,
    /// Keep double-buffered sequential I/O but do not shuffle records within each window.
    /// Takes effect only when --teacher-shuffle-buffer-mib is greater than 0.
    #[arg(long, global = true)]
    pub(crate) no_teacher_shuffle: bool,
    /// Base seed for deterministic per-epoch, per-window teacher-data shuffle.
    /// Also seeds FT gradient sampling, including when teacher shuffling is disabled.
    #[arg(long, default_value_t = 0, global = true)]
    pub(crate) teacher_shuffle_seed: u64,

    /// Fast mode that runs the FT weight (`ft_w`) forward pass through an FP16
    /// mirror. With the default `false`, it is bit-identical to the FP32 path.
    /// `true` halves the weight DRAM bandwidth of `sparse_ft_forward`, but
    /// quantisation error may shift playing strength (an opt-in option for
    /// quick, fast training; default OFF until production quality is confirmed
    /// by SPRT).
    ///
    /// FT weights stay small in practice — small-scale initialization plus
    /// AdamW weight decay keep the master FP32 magnitude orders of magnitude
    /// below the FP16 finite range (`|x| <= 65504`), so the mirror conversion is
    /// not expected to overflow to ±inf under normal training. There is no hard
    /// clamp on FT, so `--ft-fp16` remains an opt-in precision trade-off.
    #[arg(long, global = true)]
    pub(crate) ft_fp16: bool,

    /// Fast mode that keeps the feature transformer (FT) optimizer state in
    /// FP16. With the default `false`, it is bit-identical to the FP32 path.
    ///
    /// The FT is the largest layer in this network, and its optimizer update is
    /// memory-bandwidth bound on the state read/write. Halving the precision of
    /// the state reduces the memory traffic of the optimizer step and raises
    /// training throughput. The state values are extremely small, so they are
    /// multiplied by a fixed factor to bring them into the FP16 usable range
    /// before being stored.
    ///
    /// An independent flag from `--ft-fp16` / `--ft-fp16-out`. Quantisation
    /// error may shift playing strength, so it is default OFF and production
    /// quality is not guaranteed until confirmed by SPRT (an opt-in option for
    /// sanity checks and quick, fast training).
    #[arg(long, global = true)]
    pub(crate) fp16_opt_state: bool,

    /// Shortcut to opt into all four risky speed flags at once. Effectively
    /// turns on `--ft-fp16` / `--fp16-opt-state` / (on the subcommand)
    /// `--ft-fp16-out` / `--tf32` together (OR-combined with the individual
    /// flags; works with both subcommands). All four lower the numerical precision;
    /// for faster GPU code paths use --gpu-fast-paths of the layerstack subcommand.
    ///
    /// Default OFF (all flags OFF gives a pure FP32, bit-identical path). When
    /// set, the effective values are expanded in the startup log
    /// (`[train] --all-optim → ft_fp16=true ft_fp16_out=true fp16_opt_state=true
    /// tf32=true`) to keep experiment.json reproducible. Default OFF because
    /// quantisation / TF32 error may shift playing strength.
    ///
    /// For fine-grained control (turning on only some), do not use this flag;
    /// list the four individual flags instead.
    #[arg(long, global = true)]
    pub(crate) all_optim: bool,

    /// Log the number of FP16 clamp events (`|x| > 65504` cap to `±65504`) in the
    /// FT activation backward kernels (the `--ft-fp16-out` write path) at the end
    /// of every superbatch. Used to gauge how often the loss-scaled gradient
    /// saturates the FP16 finite range — a high rate suggests the loss scale
    /// should be retuned, as systematic clamping caps gradient magnitudes and
    /// can shift playing strength.
    ///
    /// The clamp counter is always active in the FP16 path; this flag only gates
    /// the host-side D2H read and log line (`[fp16-clamp] sb=... clamps=...
    /// delta=... elems=... ratio=...`). With `--ft-fp16-out` off, the counter
    /// stays at zero because the clamp kernels are not launched.
    #[arg(long, global = true)]
    pub(crate) monitor_fp16_clamps: bool,

    /// Observe FT precision at these absolute optimizer steps (1-based, comma-separated).
    /// Requires native CUDA and LayerStack; each record covers one sampled step.
    #[arg(long, global = true, value_delimiter = ',')]
    pub(crate) precision_steps: Vec<u64>,

    /// Fixed uniform FT element sample size, without replacement (maximum 65536).
    #[arg(
        long,
        global = true,
        default_value_t = 1024,
        requires = "precision_steps"
    )]
    pub(crate) precision_samples: usize,

    /// Seed for the fixed FT element sample; independent of training randomness.
    #[arg(
        long,
        global = true,
        default_value_t = 20260913,
        requires = "precision_steps"
    )]
    pub(crate) precision_seed: u64,

    /// Log a histogram of the real active-feature count per position (the value
    /// returned by the feature extractor before `-1` padding) at the end of every
    /// superbatch. Used to check how much of the `max_active` sparse capacity is
    /// actually used and whether any feature set (e.g. with threats appended)
    /// pushes counts toward the cap.
    ///
    /// Each superbatch prints a one-line summary over the cumulative histogram
    /// (`[active-hist] sb=... positions=... mean=... p50=... p90=... p99=...
    /// max=...`); at the end of training the full non-zero histogram is dumped
    /// once (`[active-hist] count[<active>]=<n>`). Off by default: when unset the
    /// dataloader allocates no histogram and runs no counting code on the hot
    /// path. Works for any feature set (threats on or off).
    #[arg(long, global = true)]
    pub(crate) monitor_active_features: bool,

    /// Override the feature-transformer (L0) weight initialiser. Applies to a
    /// fresh run; ignored when `--init-from` / `--resume` loads weights.
    ///
    /// Defaults differ per architecture: `layerstack` initialises the FT with
    /// `uniform:fanin` (half-width `sqrt(1 / fan_in)`), while `simple` uses
    /// `[-0.01, 0.01]` uniform. Every other weight defaults to `[-0.01, 0.01]`
    /// uniform in both architectures.
    ///
    /// Grammar: `zero`, `const:<value>`, `<uniform|normal>:abs:<value>`, or
    /// `<uniform|normal>:fanin[:<gain>[:<effective>]]` where the magnitude is
    /// `sqrt(gain / effective_or_fan_in)` (half-width for uniform, std for
    /// normal). Examples: `uniform:fanin`, `normal:fanin:2:32`
    /// (`sqrt(2/32) = 0.25`), `uniform:abs:0.01`. Applies to the weight only.
    ///
    /// `<uniform|normal>:fanin-per-feature[:<gain>]` (this option only) scales the
    /// piece rows by `sqrt(gain / piece rows)` and the threat rows by
    /// `sqrt(gain / threat rows)`, instead of one magnitude from their combined
    /// count. Without threat features it equals `fanin`.
    #[arg(long, global = true, value_name = "SPEC", value_parser = nnue_train::init::parse_layer_init_spec)]
    pub(crate) init_ft: Option<nnue_train::init::LayerInitOverride>,

    /// Initialise the LayerStack FT bias. Defaults to `const:0.1` in a new run with
    /// `--ft-weight-qat` active from the first superbatch, and to `zero` otherwise.
    /// An explicit value always takes precedence. Units that start with a negative
    /// bias can stay inactive for the whole run, so avoid a zero-centered spread that
    /// is wide relative to the initial weighted sum of the FT inputs.
    /// Same grammar as `--init-ft`, except `fanin-per-feature`.
    #[arg(long, global = true, value_name = "SPEC", value_parser = nnue_train::init::parse_layer_init_spec)]
    pub(crate) init_ft_bias: Option<nnue_train::init::LayerInitOverride>,

    /// Override the L1 weight initialiser. Same grammar as `--init-ft`, except `fanin-per-feature`.
    #[arg(long, global = true, value_name = "SPEC", value_parser = nnue_train::init::parse_layer_init_spec)]
    pub(crate) init_l1: Option<nnue_train::init::LayerInitOverride>,

    /// Override the L1 shared weight initialiser (layerstack only).
    /// Same grammar as `--init-ft`, except `fanin-per-feature`.
    #[arg(long, global = true, value_name = "SPEC", value_parser = nnue_train::init::parse_layer_init_spec)]
    pub(crate) init_l1_shared: Option<nnue_train::init::LayerInitOverride>,

    /// Override the L2 weight initialiser. Same grammar as `--init-ft`, except `fanin-per-feature`.
    #[arg(long, global = true, value_name = "SPEC", value_parser = nnue_train::init::parse_layer_init_spec)]
    pub(crate) init_l2: Option<nnue_train::init::LayerInitOverride>,

    /// Override the L3 (output) weight initialiser. Same grammar as `--init-ft`, except `fanin-per-feature`.
    #[arg(long, global = true, value_name = "SPEC", value_parser = nnue_train::init::parse_layer_init_spec)]
    pub(crate) init_l3: Option<nnue_train::init::LayerInitOverride>,

    /// FT factorizer (training-time virtual features). **Default ON.** Pass
    /// `--no-ft-factorize` to disable. Supported by both the `layerstack` and
    /// `simple` trainers.
    ///
    /// The FT weight table gains virtual piece-input rows for piece values independent
    /// of the king position. Each virtual row accumulates the gradients of
    /// every real row sharing its piece-input ordinal, so rarely visited king-square
    /// cells inherit a sensible shared prior instead of staying near their
    /// initial values. With `--threat-profile`, each attacker/attacked piece
    /// pair also gets a virtual row shared by its Threat rows. The virtual rows
    /// are folded into the real rows when the quantized `.bin` is saved, so the
    /// exported net is identical in shape to a non-factorized net, and inference
    /// engines need no changes.
    ///
    /// The sparse input stream is unchanged (the active-feature count stays
    /// the base value); virtual rows are wired through two dense kernels per
    /// optimizer step (a forward weight fold and a backward gradient
    /// reduction), costing a single-digit percentage of training throughput
    /// and zero inference cost.
    ///
    /// This flag is accepted for explicitness/back-compat but is redundant
    /// with the default. It is auto-disabled (logged at startup) only by
    /// `--init-from` (a quantised `.bin` has no virtual rows to initialise
    /// from); resume across the resulting on/off is rejected (checkpoint
    /// dimensions differ). On the layerstack trainer it coexists with `--psqt`
    /// (the PSQT shortcut rows share the same fold), `--threat-profile`, and
    /// `--effect-bucket`; the `simple` trainer has no such modifiers, so it
    /// always shares one virtual row per piece input.
    #[arg(
        long = "ft-factorize",
        global = true,
        overrides_with = "no_ft_factorize"
    )]
    pub(crate) ft_factorize: bool,

    /// Disable the FT factorizer (it is ON by default; see `--ft-factorize`).
    /// Use this to train the non-factorized network. Only `--init-from`
    /// auto-disables it otherwise.
    #[arg(
        long = "no-ft-factorize",
        global = true,
        overrides_with = "ft_factorize"
    )]
    pub(crate) no_ft_factorize: bool,

    /// Subcommand selecting the NNUE architecture to train (`layerstack` / `simple`).
    #[command(subcommand)]
    pub(crate) arch: ArchCommand,
}

impl Cli {
    pub(crate) fn validate_init_specs(&self) -> Result<(), String> {
        if self.init_ft_bias.is_some() && !matches!(self.arch, ArchCommand::LayerStack(_)) {
            return Err("--init-ft-bias requires the layerstack subcommand".into());
        }
        for (flag, spec) in [
            ("--init-ft-bias", self.init_ft_bias),
            ("--init-l1", self.init_l1),
            ("--init-l1-shared", self.init_l1_shared),
            ("--init-l2", self.init_l2),
            ("--init-l3", self.init_l3),
        ] {
            if spec.is_some_and(|ov| {
                matches!(ov.scale, nnue_train::init::Scale::FanInPerFeature { .. })
            }) {
                return Err(format!(
                    "{flag}: 'fanin-per-feature' applies only to --init-ft"
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn validate_ft_qa(&self) -> Result<(), String> {
        if self.ft_qa.is_some() && !matches!(self.arch, ArchCommand::LayerStack(_)) {
            return Err("--ft-qa requires the layerstack subcommand".into());
        }
        Ok(())
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn ft_qa(&self) -> nnue_format::layerstack_weights::FtQa {
        self.explicit_ft_qa().unwrap_or_default()
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn explicit_ft_qa(&self) -> Option<nnue_format::layerstack_weights::FtQa> {
        use nnue_format::layerstack_weights::FtQa;
        self.ft_qa.as_deref().map(|scale| match scale {
            "255" => FtQa::Qa255,
            _ => FtQa::Qa127,
        })
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn ft_weight_clamp_interval(&self) -> Option<u64> {
        (self.ft_weight_clamp_i8 || self.threat_weight_clamp_i8)
            .then_some(self.ft_weight_clamp_i8_interval.unwrap_or_default())
    }

    /// FT factorizer の実効 ON/OFF (default ON、`--no-ft-factorize` で OFF)。
    /// `--ft-factorize` は back-compat の明示 ON で、`overrides_with` により
    /// command-line 上で後勝ちする。`--init-from` との排他は呼び出し側
    /// (`run_training` / `run_simple_training`) が auto-suppress で解決するため、
    /// ここには含めない (この値は「ユーザーが factorizer を望むか」だけを表す)。
    #[cfg(feature = "gpu")]
    pub(crate) fn ft_factorize_enabled(&self) -> bool {
        !self.no_ft_factorize
    }

    pub(crate) fn score_source(&self) -> Option<nnue_train::dataloader::ScoreSource<&Path>> {
        if let Some(scores) = self.score_override.as_deref() {
            Some(nnue_train::dataloader::ScoreSource::Sidecar {
                scores,
                mask: self.score_override_mask.as_deref(),
            })
        } else {
            self.dual_label_psv.map(|mode| {
                nnue_train::dataloader::ScoreSource::DualLabel(
                    nnue_train::dataloader::DualLabelMode::from(mode),
                )
            })
        }
    }

    pub(crate) fn validate_latest_checkpoint_rate(&self) -> Result<(), String> {
        if let Some(rate) = self.latest_checkpoint_rate {
            if self.eval_only || self.rescore_input.is_some() {
                return Err(
                    "--latest-checkpoint-rate cannot be combined with evaluation-only or rescoring"
                        .into(),
                );
            }
            for (enabled, flag) in [
                (self.threat_norm_dump, "--threat-norm-dump"),
                (self.threat_ablate.is_some(), "--threat-ablate"),
            ] {
                if enabled {
                    return Err(format!(
                        "--latest-checkpoint-rate cannot be combined with {flag}"
                    ));
                }
            }
            if rate == 0 || rate >= self.save_rate {
                return Err(format!(
                    "--latest-checkpoint-rate must be >= 1 and less than --save-rate (got {rate}, save rate {})",
                    self.save_rate
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn validate_data_args(&self, argv: &[String]) -> Result<(), String> {
        for (flag, parsed_count) in [
            ("--data", self.data.len()),
            ("--mix-data", self.mix_data.len()),
            ("--mix-rate", self.mix_rate.len()),
            ("--mix-score-drop-abs", self.mix_score_drop_abs.len()),
            ("--mix-score-clamp-abs", self.mix_score_clamp_abs.len()),
            ("--mix-keep-rate", self.mix_keep_rate.len()),
            ("--mix-dual-label-psv", self.mix_dual_label_psv.len()),
            ("--mix-score-override", self.mix_score_override.len()),
            ("--mix-in-check-mask", self.mix_in_check_mask.len()),
        ] {
            let given = argv
                .iter()
                .skip(1)
                .take_while(|arg| arg.as_str() != "--")
                .filter(|arg| arg.as_str() == flag || arg.starts_with(&format!("{flag}=")))
                .count();
            if given != parsed_count {
                return Err(format!(
                    "{flag} must be given on one side of the subcommand"
                ));
            }
        }
        if self.mix_data.is_empty()
            && argv
                .iter()
                .any(|arg| arg == "--mix-seed" || arg.starts_with("--mix-seed="))
        {
            return Err("--mix-seed requires --mix-data".into());
        }
        Ok(())
    }

    pub(crate) fn mix_sources(&self) -> Vec<nnue_train::dataloader::MixSource> {
        self.mix_data
            .iter()
            .zip(&self.mix_rate)
            .enumerate()
            .map(|(i, (path, rate))| nnue_train::dataloader::MixSource {
                path: path.clone(),
                rate: *rate,
                score_drop_abs: self.mix_score_drop_abs.get(i).copied().flatten(),
                score_clamp_abs: self.mix_score_clamp_abs.get(i).copied().flatten(),
                keep_rate: self.mix_keep_rate.get(i).copied().flatten(),
                score_override: self
                    .mix_score_override
                    .get(i)
                    .filter(|path| path.as_os_str() != "none")
                    .cloned(),
                in_check_mask: self
                    .mix_in_check_mask
                    .get(i)
                    .filter(|path| path.as_os_str() != "none")
                    .cloned(),
                dual_label_psv: match self.mix_dual_label_psv.get(i) {
                    Some(MixDualLabelPsvArg::All) => {
                        Some(nnue_train::dataloader::DualLabelMode::All)
                    }
                    Some(MixDualLabelPsvArg::Gated) => {
                        Some(nnue_train::dataloader::DualLabelMode::Gated)
                    }
                    Some(MixDualLabelPsvArg::Inherit) => self.dual_label_psv.map(Into::into),
                    Some(MixDualLabelPsvArg::None) | None => None,
                },
            })
            .collect()
    }

    /// 主教師・追加教師の順の王手の bitmap の basename。どの教師にも無ければ `None`。
    #[cfg(feature = "gpu")]
    pub(crate) fn in_check_mask_names(&self) -> Option<Vec<Option<String>>> {
        let masks: Vec<_> = std::iter::once(self.in_check_mask.clone())
            .chain(self.mix_sources().into_iter().map(|mix| mix.in_check_mask))
            .map(|mask| mask.as_deref().map(crate::training::file_basename))
            .collect();
        masks.iter().any(Option::is_some).then_some(masks)
    }

    pub(crate) fn wdl_jitter(&self) -> nnue_train::wdl_jitter::WdlJitter {
        nnue_train::wdl_jitter::WdlJitter {
            sample_std: self.wdl_jitter_sample,
            batch_std: self.wdl_jitter_batch,
            batch_decay: self.wdl_jitter_batch_decay,
            cycle: self.wdl_jitter_cycle,
            seed: self.wdl_jitter_seed.unwrap_or_default(),
        }
    }

    pub(crate) fn validate_wdl_jitter(&self) -> Result<(), String> {
        let jitter = self.wdl_jitter();
        for (flag, std) in [
            ("--wdl-jitter-sample", jitter.sample_std),
            ("--wdl-jitter-batch", jitter.batch_std),
        ] {
            if !std.is_finite() || std < 0.0 {
                return Err(format!("{flag} must be finite and >= 0 (got {std})"));
            }
        }
        if !(0.0..1.0).contains(&jitter.batch_decay) {
            return Err("--wdl-jitter-batch-decay must be finite and in [0, 1)".into());
        }
        if jitter.batch_decay != 0.0 && jitter.batch_std == 0.0 {
            return Err("--wdl-jitter-batch-decay requires positive --wdl-jitter-batch".into());
        }
        if !jitter.enabled() {
            for (flag, specified) in [
                ("--wdl-jitter-seed", self.wdl_jitter_seed.is_some()),
                ("--wdl-jitter-cycle", jitter.cycle),
            ] {
                if specified {
                    return Err(format!(
                        "{flag} requires positive --wdl-jitter-sample or --wdl-jitter-batch"
                    ));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn validate_score_sources(&self) -> Result<(), String> {
        // Sampling flags can be split across the subcommand. Check the merged global values.
        if self.keep_bucket_spec.is_some() && self.keep_progress_coeff.is_some() {
            return Err("--keep-bucket-spec conflicts with --keep-progress-coeff".into());
        }
        if self.keep_num_buckets.is_some() && self.keep_progress_coeff.is_none() {
            return Err("--keep-num-buckets requires --keep-progress-coeff".into());
        }
        if self.monitor_keep_buckets && self.bucket_keep_rates.is_none() {
            return Err("--monitor-keep-buckets requires --bucket-keep-rates".into());
        }
        let (compute_bucket, num_buckets) = match &self.arch {
            ArchCommand::LayerStack(args) => (true, args.num_buckets()),
            ArchCommand::LoaderDigest(args) if let Some(spec) = args.routing_bucket_spec => {
                (true, spec.num_buckets())
            }
            _ => (false, 1),
        };
        if self.wld_skip && self.data.is_empty() {
            return Err("--wld-skip requires --data".into());
        }
        let has_ply = !self
            .data
            .iter()
            .any(|path| nnue_train::dataloader::is_hcpe_path(path));
        self.sampling()
            .validate(has_ply, compute_bucket, num_buckets)
            .map_err(|error| error.to_string())?;
        if self.mix_data.len() != self.mix_rate.len() {
            return Err(
                "--mix-data and --mix-rate must be repeated the same number of times".into(),
            );
        }
        for (flag, count) in [
            ("--mix-score-drop-abs", self.mix_score_drop_abs.len()),
            ("--mix-score-clamp-abs", self.mix_score_clamp_abs.len()),
            ("--mix-keep-rate", self.mix_keep_rate.len()),
            ("--mix-dual-label-psv", self.mix_dual_label_psv.len()),
            ("--mix-score-override", self.mix_score_override.len()),
            ("--mix-in-check-mask", self.mix_in_check_mask.len()),
        ] {
            if count != 0 && count != self.mix_data.len() {
                return Err(format!(
                    "{flag} must be given once per --mix-data file (expected {}, got {count})",
                    self.mix_data.len()
                ));
            }
        }
        if !self.skip_in_check
            && (self.in_check_mask.is_some() || !self.mix_in_check_mask.is_empty())
        {
            return Err("--in-check-mask and --mix-in-check-mask require --skip-in-check".into());
        }
        if self.in_check_mask.is_some() && self.data.is_empty() {
            return Err("--in-check-mask requires --data".into());
        }
        if self
            .mix_dual_label_psv
            .contains(&MixDualLabelPsvArg::Inherit)
            && self.dual_label_psv.is_none()
        {
            return Err("--mix-dual-label-psv inherit requires --dual-label-psv".into());
        }
        if !self.mix_data.is_empty() {
            if self.data.is_empty() {
                return Err("--mix-data requires --data".into());
            }
            if self.eval_only || self.rescore_input.is_some() {
                return Err(
                    "--mix-data cannot be combined with evaluation-only or rescoring".into(),
                );
            }
            if !matches!(
                self.arch,
                ArchCommand::LayerStack(_) | ArchCommand::Simple(_) | ArchCommand::LoaderDigest(_)
            ) || self.threat_norm_dump
                || self.threat_ablate.is_some()
            {
                return Err(
                    "--mix-data requires a training run (simple or layerstack) or loader-digest"
                        .into(),
                );
            }
            nnue_train::dataloader::validate_mix_sources(&self.mix_sources())
                .map_err(|error| error.to_string())?;
            let format = nnue_train::dataloader::TeacherFormat::for_path(&self.data[0])
                .map_err(|error| error.to_string())?;
            for path in &self.mix_data {
                if nnue_train::dataloader::TeacherFormat::for_path(path)
                    .map_err(|error| error.to_string())?
                    != format
                {
                    return Err(
                        "--mix-data must use the same format as --data (PSV or HCPE)".into(),
                    );
                }
            }
        }
        if !self.precision_steps.is_empty() {
            if self.freeze_ft {
                return Err("--freeze-ft cannot be combined with --precision-steps".into());
            }
            if !cfg!(feature = "native") || !matches!(self.arch, ArchCommand::LayerStack(_)) {
                return Err("--precision-steps requires native CUDA and LayerStack (cuda-oxide is unsupported)".into());
            }
            if self.precision_steps.contains(&0) || !(1..=65536).contains(&self.precision_samples) {
                return Err(
                    "--precision-steps must be positive; --precision-samples must be in 1..=65536"
                        .into(),
                );
            }
            if self.data.is_empty()
                || self.eval_only
                || self.threat_norm_dump
                || self.rescore_input.is_some()
                || self.threat_ablate.is_some()
            {
                return Err("--precision-steps requires a training run with --data".into());
            }
        }
        if self.tree_sample_eval_only
            && self
                .data
                .iter()
                .any(|path| nnue_train::dataloader::is_hcpe_path(path))
        {
            return Err(
                "--tree-sample-eval-only requires PSV --data; HCPE has no padding mark".into(),
            );
        }
        if self.dual_label_psv.is_some()
            && self
                .data
                .iter()
                .any(|path| nnue_train::dataloader::is_hcpe_path(path))
        {
            return Err(
                "--dual-label-psv requires PSV --data; HCPE has no second score label".to_string(),
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum ResumeInputArg {
    Restore,
    Restart,
}

impl From<ResumeInputArg> for nnue_train::loader_state::ResumeInput {
    fn from(value: ResumeInputArg) -> Self {
        match value {
            ResumeInputArg::Restore => Self::Restore,
            ResumeInputArg::Restart => Self::Restart,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum LineageKindArg {
    Resume,
    Fork,
}

impl From<LineageKindArg> for nnue_train::experiment::LineageKind {
    fn from(value: LineageKindArg) -> Self {
        match value {
            LineageKindArg::Resume => Self::Resume,
            LineageKindArg::Fork => Self::Fork,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum MixDualLabelPsvArg {
    All,
    Gated,
    None,
    Inherit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum DualLabelPsvArg {
    All,
    Gated,
}

impl From<DualLabelPsvArg> for nnue_train::dataloader::DualLabelMode {
    fn from(value: DualLabelPsvArg) -> Self {
        match value {
            DualLabelPsvArg::All => Self::All,
            DualLabelPsvArg::Gated => Self::Gated,
        }
    }
}

/// `--lr-schedule` の選択肢。lib 側 schedule 型への runtime selection。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub(crate) enum LrScheduleArg {
    #[default]
    Step,
    Constant,
    Drop,
    Linear,
    Cosine,
    Exponential,
    #[value(name = "one-cycle")]
    OneCycle,
    Wsd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub(crate) enum OutputFormatArg {
    #[default]
    Tatara,
    Yaneuraou,
}

impl From<OutputFormatArg> for nnue_train::trainer::OutputFormat {
    fn from(value: OutputFormatArg) -> Self {
        match value {
            OutputFormatArg::Tatara => Self::Tatara,
            OutputFormatArg::Yaneuraou => Self::Yaneuraou,
        }
    }
}

/// `--ft-fp16-out` が `--ft-fp16` を要求する制約を **実効値** (`--all-optim` の含意込み)
/// で検証する。`true` を返したら制約違反 = error (FT activation FP16 が ON だが
/// FT weight FP16 が OFF)。
///
/// `--all-optim` は `--ft-fp16` / `--ft-fp16-out` の双方を ON 相当にするため、`--all-optim`
/// が指定されていれば制約は常に満たされる (両 flag が実効 ON)。よって制約違反は
/// 「`--ft-fp16-out` が raw 指定されていて、`--all-optim` も無く、`--ft-fp16` も raw 指定
/// されていない」ときのみ。これにより `--all-optim --ft-fp16-out` (冗長指定) を
/// false-positive reject しない。
#[cfg(feature = "gpu")]
pub(crate) fn ft_fp16_out_missing_ft_fp16(
    ft_fp16_out_raw: bool,
    ft_fp16_raw: bool,
    all_optim: bool,
) -> bool {
    ft_fp16_out_raw && !all_optim && !ft_fp16_raw
}

/// 学習対象の NNUE アーキを選ぶサブコマンド。アーキ固有の引数を持つ。
#[derive(Subcommand, Debug)]
pub(crate) enum ArchCommand {
    /// Print embedded trainer build information as JSON without initializing a GPU.
    BuildInfo,
    /// Bucketed LayerStack architecture (FT → L1 → L2; layer dimensions set by --ft-out / --l1 / --l2).
    #[command(name = "layerstack")]
    LayerStack(Box<LayerstackArgs>),
    /// Simple 4-layer dense architecture (no buckets / PSQT / skip).
    Simple(SimpleArgs),
    /// Run reproducible end-to-end training benchmarks from TOML configuration.
    #[command(name = "bench-pos")]
    BenchPos(BenchPosArgs),
    /// Hash the deterministic CPU dataloader batch stream without initializing a GPU.
    /// Decode workers are pinned to 1 for batch-order determinism (--threads is ignored).
    /// Explicit --teacher-shuffle-buffer-mib / --no-teacher-shuffle / --teacher-shuffle-seed
    /// are honored; the machine-dependent `auto` resolves to 0 (direct sequential reading).
    #[command(name = "loader-digest")]
    LoaderDigest(LoaderDigestArgs),
    /// Write the in-check mask of one teacher, for --in-check-mask or --mix-in-check-mask.
    /// The teacher is the --data files in order; pass each --mix-data teacher as --data in its
    /// own run. Uses --threads workers and no GPU.
    #[command(name = "in-check-mask")]
    InCheckMask(InCheckMaskArgs),
    /// Run the fixed native CUDA throughput benchmark and write a JSON report.
    #[cfg(any(feature = "oxide-parity", feature = "native"))]
    #[command(name = "native-bench")]
    NativeBench(NativeBenchArgs),
}

impl ArchCommand {
    /// サブコマンドに対応する [`ArchKind`]。
    #[cfg(feature = "gpu")]
    pub(crate) fn kind(&self) -> ArchKind {
        match self {
            ArchCommand::LayerStack(_) => ArchKind::LayerStack,
            ArchCommand::Simple(_) => ArchKind::Simple,
            ArchCommand::BuildInfo => panic!("build-info has no training architecture"),
            ArchCommand::BenchPos(_) => {
                unreachable!("bench-pos does not select a training architecture")
            }
            ArchCommand::LoaderDigest(_) => {
                unreachable!("loader-digest does not select a training architecture")
            }
            ArchCommand::InCheckMask(_) => {
                unreachable!("in-check-mask does not select a training architecture")
            }
            #[cfg(any(feature = "oxide-parity", feature = "native"))]
            ArchCommand::NativeBench(_) => {
                unreachable!("native-bench does not select a training architecture")
            }
        }
    }
}

#[derive(Args, Debug)]
pub(crate) struct InCheckMaskArgs {
    /// Mask file to write: one bit per row, least significant bit first, set when the
    /// side-to-move king is in check. An existing file is replaced once the new mask is complete.
    #[arg(long, value_name = "PATH")]
    pub(crate) mask_output: PathBuf,
}

#[derive(Args, Debug)]
pub(crate) struct LoaderDigestArgs {
    /// Number of full batches to include in the digest.
    #[arg(long)]
    pub(crate) batches: usize,
    /// Compute LayerStack routing indices with this bucket spec.
    #[arg(long)]
    pub(crate) routing_bucket_spec: Option<shogi_features::BucketSpec>,
    /// Time batch loading without hashing the features.
    #[arg(long)]
    pub(crate) throughput_only: bool,
}

#[derive(Args, Debug)]
pub(crate) struct BenchPosArgs {
    /// Tracked benchmark profile containing measurement parameters and cases.
    #[arg(long, default_value = "bench-pos.toml")]
    pub(crate) profile: PathBuf,

    /// Gitignored machine-local paths and hardware settings.
    #[arg(long, default_value = "bench-pos.local.toml")]
    pub(crate) local_config: PathBuf,

    /// Run only the named case. Repeat this option to select multiple cases.
    #[arg(long = "case", value_name = "ID")]
    pub(crate) cases: Vec<String>,

    /// Directory receiving JSON reports and per-run logs.
    #[arg(long, default_value = "target/benchmark-results/bench-pos")]
    pub(crate) output_dir: PathBuf,

    /// Permit benchmarking an uncommitted working tree (recorded in JSON).
    #[arg(long)]
    pub(crate) allow_dirty: bool,
}

#[cfg(any(feature = "oxide-parity", feature = "native"))]
#[derive(Args, Debug)]
pub(crate) struct NativeBenchArgs {
    /// Fixed fixture profile. Changing fixture defaults requires a new profile version.
    #[arg(long, value_enum, default_value_t = NativeBenchProfileArg::V1)]
    pub(crate) profile: NativeBenchProfileArg,

    /// Architecture fixture(s) to measure.
    #[arg(long, value_enum, default_value_t = NativeBenchArchitectureArg::All)]
    pub(crate) architecture: NativeBenchArchitectureArg,

    /// Precision configuration(s) to measure.
    #[arg(long, value_enum, default_value_t = NativeBenchPrecisionArg::All)]
    pub(crate) precision: NativeBenchPrecisionArg,

    /// `native-only` runs CUDA C++ alone; `compare` alternates cuda-oxide and CUDA C++.
    #[arg(long, value_enum, default_value_t = NativeBenchModeArg::NativeOnly)]
    pub(crate) mode: NativeBenchModeArg,

    /// Warm-up steps excluded from timing.
    #[arg(long, default_value_t = 3)]
    pub(crate) warmup_steps: usize,

    /// Timed training steps per run.
    #[arg(long, default_value_t = 100)]
    pub(crate) steps: usize,

    /// Independent runs per backend and precision.
    #[arg(long, default_value_t = 3)]
    pub(crate) runs: usize,

    /// CUDA device ordinal.
    #[arg(long, default_value_t = 0)]
    pub(crate) device: usize,

    /// Directory receiving a timestamped JSON report.
    #[arg(long, default_value = "target/benchmark-results/native-cuda")]
    pub(crate) output_dir: PathBuf,

    /// Permit benchmarking an uncommitted working tree (recorded as dirty in JSON).
    #[arg(long)]
    pub(crate) allow_dirty: bool,
}

#[cfg(any(feature = "oxide-parity", feature = "native"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub(crate) enum NativeBenchProfileArg {
    #[default]
    V1,
}

#[cfg(any(feature = "oxide-parity", feature = "native"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub(crate) enum NativeBenchArchitectureArg {
    Layerstack,
    Simple,
    #[default]
    All,
}

#[cfg(any(feature = "oxide-parity", feature = "native"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub(crate) enum NativeBenchPrecisionArg {
    Fp32,
    #[value(name = "all-optim")]
    AllOptim,
    #[default]
    All,
}

#[cfg(any(feature = "oxide-parity", feature = "native"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub(crate) enum NativeBenchModeArg {
    #[default]
    #[value(name = "native-only")]
    NativeOnly,
    Compare,
}

#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub(crate) enum LayerStackHeadArg {
    SplitSkip,
    DenseConcat,
}

impl From<LayerStackHeadArg> for LayerStackHead {
    fn from(value: LayerStackHeadArg) -> Self {
        match value {
            LayerStackHeadArg::SplitSkip => Self::SplitSkip,
            LayerStackHeadArg::DenseConcat => Self::DenseConcat,
        }
    }
}

fn layerstack_head_name(head: LayerStackHead) -> &'static str {
    match head {
        LayerStackHead::SplitSkip => "split-skip",
        LayerStackHead::DenseConcat => "dense-concat",
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FtPairRows {
    Auto,
    Limit(usize),
}

impl std::str::FromStr for FtPairRows {
    type Err = &'static str;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "auto" => Ok(Self::Auto),
            _ => s
                .parse()
                .map(Self::Limit)
                .map_err(|_| "expected auto or a nonnegative integer"),
        }
    }
}

#[cfg(feature = "gpu")]
impl FtPairRows {
    pub(crate) fn supported(
        native: bool,
        frozen: bool,
        fp16_out: bool,
        rows: usize,
        width: usize,
        max_active: usize,
    ) -> bool {
        native
            && !frozen
            && fp16_out
            && width < rows
            && rows.is_multiple_of(4)
            && width.is_multiple_of(4)
            && max_active <= 256
    }

    pub(crate) fn resolve(
        self,
        supported: bool,
        forward_only: bool,
        cache_tile: bool,
    ) -> (usize, &'static str) {
        match self {
            Self::Limit(n) => (n, "explicit limit"),
            Self::Auto if forward_only => (0, "forward only"),
            Self::Auto if !supported => (0, "configuration does not support pairing"),
            Self::Auto if cache_tile => (1000, "tile gather selected for L2 pressure"),
            Self::Auto => (0, "no automatic tile selection due to L2 pressure"),
        }
    }
}

fn parse_update_interval(value: &str) -> Result<SuperbatchSchedule<u64>, String> {
    let schedule: SuperbatchSchedule<u64> = value.parse()?;
    if schedule
        .values()
        .all(|steps| matches!(steps, 1 | 2 | 3 | 6))
    {
        Ok(schedule)
    } else {
        Err("every interval must be 1, 2, 3 or 6".into())
    }
}

/// Native LayerStack options that trade code paths, rounding or update frequency for training speed.
#[derive(Args, Debug, Clone, Default)]
pub(crate) struct SpeedArgs {
    /// Enable every option of this list that applies to the configuration:
    /// --ft-u8-activation, --l1-skip-zero-shared, --ft-grad-keep-norm-in-post,
    /// --batch-dense-optimizer, --l1-grad-from-levels, --fuse-ft-forward-post,
    /// --fuse-layerstack-tail, --ft-dense-rows 384, --ft-lazy-moments and --ft-grad-gather-i8. The
    /// objective, how positions are chosen and the number of updates stay the same, but values are
    /// rounded differently, and --ft-u8-activation and --ft-grad-gather-i8 store them in one byte;
    /// the effect on playing strength has not been tested. An option whose requirements are not
    /// met, or that would have no effect with the other options, is left out instead of causing an
    /// error; the startup log lists the enabled options, and the others with the reason. This is
    /// separate from --all-optim, which lowers the numerical precision; both can be given.
    #[arg(long)]
    pub(crate) gpu_fast_paths: bool,

    /// Skip the shared L1 product in the FT gradient while dense QAT holds the shared weights
    /// at zero. The gradient bits do not change. Requires --qat dense and --ft-fp16-out; steps
    /// before QAT starts use the full product. Above 64 L1 outputs it requires
    /// --l1-shared-from-buckets true, which already skips the product, so it has no effect.
    #[arg(long)]
    pub(crate) l1_skip_zero_shared: bool,

    /// Compute the gradient norm used by --ft-grad-keep while the FT output gradient is written,
    /// instead of reading that gradient again. Only the summation order changes. Requires
    /// --ft-grad-keep below 1, --ft-fp16-out and at most 64 L1 outputs. Has no effect with
    /// --king-aux-weight above 0.
    #[arg(long)]
    pub(crate) ft_grad_keep_norm_in_post: bool,

    /// Update all weights and biases outside the FT weight table in one set of GPU launches.
    /// The summation order of the --norm-loss norms changes, and the last bits of an updated
    /// weight can differ. The PSQT weights of --psqt and the shared parts of --stack-shared-delta
    /// keep separate launches.
    #[arg(long)]
    pub(crate) batch_dense_optimizer: bool,

    /// Compute the L1 weight gradient from the integer L1 inputs in FP32 and stop writing their
    /// FP32 copy. Only the rounding of the gradient changes. Requires --qat dense, --ft-fp16-out
    /// and --l1-shared-from-buckets true. Steps before dense QAT starts, and batches with a
    /// position outside every bucket, use the FP32 copy.
    #[arg(long)]
    pub(crate) l1_grad_from_levels: bool,

    /// Compute the FT sums and the L1 inputs in one pass instead of reading the FT output back.
    /// The values do not change. Requires --qat dense and --ft-i8-clamp; steps before both QATs
    /// start use separate passes.
    #[arg(long)]
    pub(crate) fuse_ft_forward_post: bool,

    /// Compute L2, L3, the loss and their gradients in one GPU kernel. Only the summation order
    /// of the L2 and L3 gradients and of the loss changes, so rounding can differ. Requires
    /// --qat dense, the dense-concat head, 16, 32, 48, 64 or 80 L1 outputs and at most 64
    /// L2 outputs. Validation and steps before QAT starts use the separate kernels.
    #[arg(long)]
    pub(crate) fuse_layerstack_tail: bool,

    /// Sum the FT gradient of about the N most frequent rows with a matrix product instead of the
    /// sparse index (a multiple of 128 up to 4096). Off by default; 0 keeps it off with
    /// --gpu-fast-paths too. The rows are chosen from the first
    /// batch of each superbatch. Only rounding changes: the sampling factors of these rows are
    /// stored in FP16. Requires --ft-grad-keep below 1, --ft-fp16-out, and --ft-out and
    /// --threat-width divisible by 8. Conflicts with --freeze-ft, --psqt and --precision-steps.
    #[arg(long, value_name = "N")]
    pub(crate) ft_dense_rows: Option<usize>,

    /// Round the FT output gradient of each position kept by --ft-grad-keep to int8, with one scale
    /// per 128 FT columns of each position, before the sparse index sums it. Rows summed by --ft-dense-rows keep FP16.
    /// Meant for gradients that do not fit in the L2 cache of the GPU as FP16. Only rounding
    /// changes, but int8 is coarser than FP16. Requires --ft-grad-keep below 1, --ft-fp16-out,
    /// --ft-out up to 8192, and --ft-out and --threat-width divisible by 8. Uses a gather that reads
    /// both perspectives together, so the environment variable TATARA_PARTIAL_GATHER must be unset, auto,
    /// interleaved or interleaved-tile. Conflicts with --freeze-ft, --psqt and --precision-steps.
    #[arg(long)]
    pub(crate) ft_grad_gather_i8: bool,

    /// Do not write the optimizer moments of FT rows without a gradient; decay them by the
    /// elapsed steps when they are read next. Only rounding changes: with --fp16-opt-state the
    /// moments of an idle row are rounded once instead of on every step. Saving a checkpoint
    /// writes the decayed moments. Conflicts with --freeze-ft, --psqt and --precision-steps; a
    /// partial --threat-width must be divisible by 8.
    #[arg(long)]
    pub(crate) ft_lazy_moments: bool,

    /// Update the FT weights only once per K steps (1, 2, 3 or 6; 1 disables), from the sum of
    /// the K gradients. Learning rates, weight decay and norm-loss of the skipped steps are
    /// applied together, and the second moment uses the square of the sum. The FT bias and the
    /// layers after the FT keep their per-step updates. The first few steps of a new run, before
    /// the optimizer uses its variance estimate, and the last step of a superbatch always update.
    /// Changes the training result. Requires --optimizer ranger, --ft-grad-keep below 1,
    /// --ft-fp16, --ft-fp16-out and --ft-factorize. A partial --threat-width must be divisible
    /// by 8. Conflicts with --freeze-ft, --psqt, --precision-steps, --ft-pair-rows and an
    /// --ft-weight-clamp-i8-interval above 0. A list such as 6,3@120 starts with 6 and uses 3
    /// from superbatch 120 on.
    #[arg(long, default_value = "1", value_name = "K[,K@SB...]", value_parser = parse_update_interval)]
    pub(crate) ft_update_interval: SuperbatchSchedule<u64>,

    /// Store the clamped FT activation as one byte in units of 1/255 instead of FP16. The
    /// gradient then stops exactly at the levels 0 and 255 of the exported network, and the
    /// activations it is multiplied by have no FP16 rounding, so the training result changes
    /// slightly. Requires --qat dense and --ft-i8-clamp; steps before both QATs start keep FP16.
    /// Conflicts with --king-aux-weight above 0.
    #[arg(long)]
    pub(crate) ft_u8_activation: bool,

    /// Choose the positions kept by --ft-grad-keep from their L1 gradient, before the FT gradient
    /// is computed, and compute it only for them. Positions are kept in proportion to the norm of
    /// their L1 input gradient, which ignores the FT activation, so the FT weight gradient varies
    /// more than with the default choice. The FT bias gradient then also comes from the kept
    /// positions. Both stay correct on average. Changes the training result. Requires
    /// --ft-grad-keep below 1, --ft-fp16-out and at most 64 L1 outputs. Conflicts with
    /// --king-aux-weight above 0.
    #[arg(long)]
    pub(crate) ft_grad_keep_from_l1: bool,

    /// Put a thread to sleep while it waits for the loss of a step or for an input transfer,
    /// instead of polling, so that other threads can use its CPU core. The training result does
    /// not change. Waking up takes longer, which can slow training down when the GPU steps are
    /// very short.
    #[arg(long)]
    pub(crate) blocking_gpu_wait: bool,
}

impl SpeedArgs {
    /// Whether any speed option is given.
    #[cfg(any(feature = "gpu", test))]
    pub(crate) fn any(&self) -> bool {
        self.gpu_fast_paths || self.options() != Default::default()
    }

    /// The paths that --gpu-fast-paths must leave out because a value turns them off.
    #[cfg(feature = "native")]
    pub(crate) fn turned_off(&self) -> &'static [crate::fast_paths::FastPath] {
        if self.ft_dense_rows == Some(0) {
            &[crate::fast_paths::FastPath::FtDenseRows]
        } else {
            &[]
        }
    }

    /// The individually given options, without those that --gpu-fast-paths adds.
    #[cfg(any(feature = "gpu", test))]
    pub(crate) fn options(&self) -> nnue_train::experiment::SpeedOptions {
        nnue_train::experiment::SpeedOptions {
            l1_skip_zero_shared: self.l1_skip_zero_shared,
            ft_grad_keep_norm_in_post: self.ft_grad_keep_norm_in_post,
            batch_dense_optimizer: self.batch_dense_optimizer,
            l1_grad_from_levels: self.l1_grad_from_levels,
            fuse_ft_forward_post: self.fuse_ft_forward_post,
            fuse_layerstack_tail: self.fuse_layerstack_tail,
            ft_dense_rows: self.ft_dense_rows.filter(|&rows| rows > 0),
            ft_grad_gather_i8: self.ft_grad_gather_i8,
            ft_lazy_moments: self.ft_lazy_moments,
            ft_update_interval: (self.ft_update_interval.constant() != Some(1))
                .then(|| self.ft_update_interval.clone()),
            ft_u8_activation: self.ft_u8_activation,
            ft_grad_keep_from_l1: self.ft_grad_keep_from_l1,
            blocking_gpu_wait: self.blocking_gpu_wait,
        }
    }
}

/// LayerStack アーキ固有の引数。
#[derive(Args, Debug)]
pub(crate) struct LayerstackArgs {
    /// Ranger slow weights for newly initialized layers (default zero). Fast copies
    /// FP32 master weights. Loaded layers and resumed slow weights are preserved.
    #[arg(long, value_parser = ["zero", "fast"])]
    pub(crate) lookahead_init: Option<String>,

    /// Dense head architecture. Required for new training.
    /// With --resume or --eval-only, the saved head is used and any explicit choice must match it.
    #[arg(long, value_enum)]
    pub(crate) layerstack_head: Option<LayerStackHeadArg>,

    /// Dense weight/bias and activation quantization with straight-through gradients.
    /// Omitted: inherit raw checkpoint mode, or off for fresh training.
    #[arg(long, value_enum)]
    pub(crate) qat: Option<crate::qat::QatMode>,

    /// Disable dense QAT for the first N optimizer updates. Requires dense QAT.
    #[arg(long)]
    pub(crate) qat_warmup_steps: Option<u64>,

    /// Evaluation scale written to the LayerStack architecture string. When
    /// omitted, sigmoid loss derives it from `--scale`; WRM loss leaves the
    /// token out so the consuming engine can supply it through its FV_SCALE
    /// option.
    #[arg(long, allow_hyphen_values = true, value_parser = parse_positive_i32)]
    pub(crate) fv_scale: Option<i32>,

    /// Progress coefficient file (`progress.bin`; f64 LE x 125388 = 81
    /// king squares x 1548 KP-abs piece inputs) for progresskpabs and
    /// progresskpabsq16. When omitted in those modes, every position falls in
    /// the middle bucket `floor(N / 2)` (zero weights → `sigmoid(0) = 0.5`;
    /// bucket 4 for the default 8 buckets). Do not specify this option
    /// in kingrank9 mode.
    #[arg(long)]
    pub(crate) progress_coeff: Option<PathBuf>,

    /// Bucket assignment: `progresskpabs` uses the KP-absolute progress model
    /// with an f32 sum; `progresskpabsq16` uses the same model with the
    /// coefficients quantised to `round(w * 65536)` and integer bucket
    /// thresholds, the routing that rshogi's `progresskpabsq16` uses at
    /// inference. The two modes pick different buckets only for positions very
    /// close to a bucket boundary, where the per-coefficient rounding to 1/65536
    /// decides the side.
    /// `spec` uses --bucket-spec without --progress-coeff; the bucket count is inferred.
    /// `kingrank9` uses YaneuraOu KingRank9 and requires exactly 9 buckets. The
    /// deprecated spelling `progress8kpabs` is accepted as an alias of
    /// `progresskpabs` (the digit is not the bucket count; see `--num-buckets`).
    #[arg(long, default_value = "progresskpabs")]
    pub(crate) bucket_mode: String,

    /// One to three position bucket axes joined by +, with the leftmost axis most significant.
    /// At most 64 buckets, e.g. handmajor4+ownking:2/3/7+oppking:2/3/7.
    /// King-rank cuts are increasing integers in [1, 9], measured from each king's home rank.
    /// handmajor3 merges neither/both sides holding a rook or bishop; handmajor4 separates them.
    #[arg(long, required_if_eq("bucket_mode", "spec"))]
    pub(crate) bucket_spec: Option<shogi_features::BucketSpec>,

    /// Output dimension of the FT (feature transformer) per perspective. Must be
    /// a positive multiple of 128. The default value keeps the network
    /// bit-identical to the standard layout and resume-compatible with existing
    /// checkpoints.
    #[arg(long, default_value_t = DEFAULT_FT_OUT)]
    pub(crate) ft_out: usize,

    /// Output dimension of the L1 (per-bucket dense) layer. Specify a value in
    /// [2, 256]. The default keeps the network bit-identical to the standard
    /// layout and resume-compatible with existing checkpoints. The per-bucket
    /// matmul processes the output dimension in 16-wide tiles. Some speed options
    /// support only some widths; startup reports the ones that do not apply.
    #[arg(long, default_value_t = DEFAULT_L1_OUT)]
    pub(crate) l1: usize,

    /// Output dimension of the L2 (per-bucket dense) layer. Specify a value in
    /// [2, 256]; the upper bound is the fixed shared-memory accumulator capacity
    /// of the per-bucket bias-gradient kernel. The default keeps the network
    /// bit-identical to the standard layout and resume-compatible with existing
    /// checkpoints. The L2 / L3 kernels take the output dimension as a runtime
    /// argument, so non-default widths are not penalized.
    #[arg(long, default_value_t = DEFAULT_L2_OUT)]
    pub(crate) l2: usize,

    /// LayerStack output bucket count. In progresskpabs mode, each position is
    /// routed to `min(N-1, floor(p * N))` (progresskpabsq16 uses the same split
    /// in integer logit space) and N must be in `[1, 64]`; the default is 8. In
    /// kingrank9 mode the default is 9 and any other value is rejected.
    /// Resuming or initializing from a 9-bucket checkpoint
    /// in a progress mode needs `--num-buckets 9`; the bucket count is checked
    /// against the checkpoint topology. Some older 9-bucket nets were trained
    /// with `floor(p * 8)` on a 9-slot layout and have an untrained slot 8;
    /// continuing them with `--num-buckets 9` routes the `p in [8/9, 1]` tail to
    /// that slot, which may shift eval there until training catches up.
    #[arg(long = "num-buckets", value_name = "N")]
    num_buckets_arg: Option<usize>,

    /// Apply the existing L1 shared-delta parameterization to L2 and L3. The
    /// shared terms are initialized to zero and folded into each bucket on export, so
    /// the resulting .bin remains compatible with existing LayerStack engines.
    #[arg(long)]
    pub(crate) stack_shared_delta: bool,

    /// Maximum disjoint FT gradient pairs (0 disables). Auto uses 1000 only when
    /// L2 pressure selects tile gather automatically during supported training.
    /// Positive limits require native, unfrozen FT, partial-width Threat, FP16 FT
    /// output, widths divisible by four and at most 256 active features.
    /// Pairs are selected from the first training batch, including on resume.
    /// Only the summation order changes, so rounding can differ.
    #[arg(long, default_value = "auto", value_name = "auto|N")]
    pub(crate) ft_pair_rows: FtPairRows,

    #[command(flatten)]
    pub(crate) speed: SpeedArgs,

    /// Sum bucket gradients for shared L1 and combine weights before TF32 products.
    /// Enabled by default during training. Use --l1-shared-from-buckets=false to
    /// disable. Rounding can differ, especially with TF32.
    #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    pub(crate) l1_shared_from_buckets: Option<bool>,

    /// Opt-in flag to use Ampere+ Tensor Cores in TF32 mode. `true` calls cuBLAS
    /// `cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH)`, rounding the
    /// FP32 Sgemm inputs to 10-bit-mantissa TF32 and running TC mma → FP32
    /// accumulate (~3 significant decimal digits of mantissa; exponent range
    /// same as FP32). With the default `false`, it runs `CUBLAS_DEFAULT_MATH` (a
    /// pure FP32 path, no Tensor Cores).
    ///
    /// Dropping 13 mantissa bits affects the numerics of the `fwd_l1_shared` /
    /// `bwd_l1_shared` Sgemm, so it is conservatively default OFF for quality.
    #[arg(long)]
    pub(crate) tf32: bool,

    /// Also keep the FT activation (the `ft_*_out` forward output and the
    /// `dft_*_out` backward gradient) in FP16. Requires `--ft-fp16` (an
    /// extension stacked on top of the weight FP16 path).
    ///
    /// `ft_*_out` is the output of `sparse_ft_forward`; making it FP16 halves
    /// the bandwidth of the subsequent read + inverse-index gather (`phD`, the
    /// heaviest DRAM read in a step). dft is a tiny value proportional to
    /// `1/batch` from batch normalization, so when made FP16 it is lifted into
    /// the normal range by loss scaling (a factor proportional to batch) before
    /// being stored.
    ///
    /// Split into a separate flag from weight FP16 (`--ft-fp16`) so that SPRT
    /// can isolate the strength impact in two steps:
    /// FP32 → `--ft-fp16` → `--ft-fp16 --ft-fp16-out`. Quantisation error may
    /// shift playing strength, so it is default OFF and production quality is
    /// not guaranteed until confirmed by SPRT.
    #[arg(long)]
    pub(crate) ft_fp16_out: bool,

    /// Keep the FT optimizer state (first and second moments and the Ranger
    /// slow weight) in host-mapped pinned memory instead of device memory.
    /// The optimizer kernels access it over PCIe, so an FT whose state does not
    /// fit in device memory can still be trained, at a lower step rate.
    /// Numerics are unchanged. Native backend only.
    #[arg(long)]
    pub(crate) ft_state_host: bool,

    /// Enable the PSQT (Piece-Square Table) shortcut layer.
    ///
    /// PSQT is a per-feature × per-bucket scalar prior layered in parallel with
    /// the dense `FT -> L1 -> L2 -> L3` path: `net_output +=
    /// 0.5 * (Σ stm_active psqt_w[f, bucket] - Σ nstm_active psqt_w[f, bucket])`.
    /// Stockfish SFNNv10 style — the dense path then only has to learn
    /// non-material structure on top of the material prior carried by PSQT.
    ///
    /// Default OFF for bit-identical compatibility with non-PSQT checkpoints.
    /// When enabled the saved `.bin` carries an extra `PSQT=<num-buckets>,`
    /// token in the arch string plus an i32 PSQT block (scale `QA * QB = 8128`).
    #[arg(long)]
    pub(crate) psqt: bool,

    /// PSQT shortcut weight initialiser: `zeroed` (default) or `material`.
    ///
    /// - `zeroed`: every PSQT weight starts at 0; the dense path absorbs
    ///   material information first and PSQT only picks up the residual
    ///   correction. Known to leave a long plateau early in training.
    /// - `material`: PSQT weights are pre-loaded with centipawn piece values
    ///   divided by `--wrm-nnue2score` (or `--scale` when WRM is off) so the
    ///   shortcut already encodes piece material from step 0. The dense path
    ///   then specialises in non-material structure (positional/tactical
    ///   patterns).
    ///
    /// Requires `--psqt`. Material init additionally requires the loss to know
    /// the centipawn → logit scaling: either use `--win-rate-model` with
    /// `--wrm-in-scaling` (and `--wrm-nnue2score`) set, or use the sigmoid path
    /// where `--scale` provides the conversion factor.
    #[arg(long, value_enum, default_value_t = PsqtInit::Zeroed, requires = "psqt")]
    pub(crate) psqt_init: PsqtInit,

    /// effect bucket FT factorizer sharing mode. `pool-buckets` shares one virtual row
    /// for each piece across effect buckets; `per-bucket` keeps effect buckets
    /// separate.
    #[arg(long = "ft-factorize-effect-bucket-share", value_enum, default_value_t = EffectBucketFactorizeShare::PoolBuckets)]
    pub(crate) ft_factorize_effect_bucket_share: EffectBucketFactorizeShare,

    /// Threat sparse feature profile. One of: off (default), full, same-class,
    /// same-class-major-pawn, step-attacker, full-symdedup, center-symdedup,
    /// compact-symdedup, compact-direct, cross-side. When not `off`, threat edge
    /// features (one piece attacking another) are concatenated after the base
    /// feature transformer inputs, growing the FT input dimension and the
    /// active-feature count. `off` is bit-identical to the base feature set.
    ///
    /// The symdedup profiles drop one direction when two pieces attack each
    /// other, which lowers the active-feature count. `full-symdedup` does this
    /// for pieces of different classes and keeps the input dimension of `full`.
    /// `center-symdedup` also does it for pieces of the same class: it drops the
    /// attack from the piece nearer the board center, comparing file distance
    /// first and then rank distance, and keeps both directions when the
    /// distances are equal. `compact-symdedup` has the same active features as
    /// `center-symdedup` but leaves out input rows that can never be active.
    /// `compact-direct` uses the `compact-symdedup` table without mirroring
    /// Threat squares by king position. The base feature set is unchanged.
    /// Weights cannot be moved between profiles, even at equal dimensions.
    ///
    /// Threat works with the FT factorizer. In that case, the factorizer also
    /// adds one training-only virtual row for each attacker/attacked piece pair
    /// and folds it into the real Threat rows for that pair on export. Threat is
    /// mutually exclusive with `--psqt` (base-only PSQT is not yet validated).
    /// The dimension increase makes higher profiles (full / same-class)
    /// GPU-memory heavy, and the factorizer fold buffer adds roughly one extra
    /// FT-weight matrix — pick a smaller profile or lower `--ft-out` if training
    /// OOMs.
    #[arg(long = "threat-profile", default_value = "off")]
    pub(crate) threat_profile: String,

    /// Split Threat rows by whether the target is defended. Requires --threat-profile cross-side.
    #[arg(long)]
    pub(crate) threat_defended: bool,
    /// Add absolute pin squares to full Threat.
    #[cfg(feature = "king-features")]
    #[arg(long,value_parser=["off","pins"],default_value="off")]
    pub(crate) king_features: String,

    /// Threat accumulator width (positive even number, at most --ft-out). Defaults to --ft-out.
    #[arg(long)]
    pub(crate) threat_width: Option<usize>,

    /// effect bucket feature config. One of: off (default),
    /// 2x2-kingfixed, 2x2-kingbucketed, 3x3-kingfixed,
    /// 3x3-kingbucketed. effect bucket rewrites every base feature row as
    /// `base_index * NB + bucket`, so it is mutually exclusive with
    /// `--threat-profile` and `--psqt`.
    #[arg(long = "effect-bucket", default_value = "off")]
    pub(crate) effect_bucket_config: String,
}

impl LayerstackArgs {
    #[cfg(feature = "gpu")]
    pub(crate) fn use_l1_shared_from_buckets(&self, forward_only: bool) -> bool {
        self.l1_shared_from_buckets.unwrap_or(!forward_only)
    }

    /// `--num-buckets` if given, otherwise the bucket mode's default: kingrank9
    /// has a fixed bucket layout, the progress modes use [`DEFAULT_NUM_BUCKETS`].
    /// An unknown `--bucket-mode` falls back to the progress default; it is
    /// rejected separately by bucket-mode validation.
    pub(crate) fn num_buckets(&self) -> usize {
        self.num_buckets_arg.unwrap_or_else(|| {
            if self.bucket_mode == "spec"
                && let Some(spec) = self.bucket_spec
            {
                return spec.num_buckets();
            }
            match nnue_train::dataloader::BucketMode::parse(&self.bucket_mode) {
                Some((nnue_train::dataloader::BucketMode::KingRank9, _)) => {
                    shogi_features::KINGRANK9_NUM_BUCKETS
                }
                _ => DEFAULT_NUM_BUCKETS,
            }
        })
    }
}

/// PSQT shortcut の初期化方式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum PsqtInit {
    /// Start every PSQT weight at zero (PSQT is initially inert).
    Zeroed,
    /// Pre-load PSQT with centipawn piece values / out_scaling (Material prior).
    Material,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum EffectBucketFactorizeShare {
    PoolBuckets,
    PerBucket,
}

/// Simple 4 層アーキ固有の引数。
#[derive(Args, Debug)]
pub(crate) struct SimpleArgs {
    /// Evaluation scale written to the Simple architecture string. When
    /// omitted, it is derived from `--scale`, except that `--init-from` retains
    /// the input net's value and v9+ raw checkpoints retain their saved value.
    /// When resuming a v8 or earlier checkpoint, repeat this option to preserve
    /// an override; otherwise the value is derived from `--scale`.
    #[arg(long, allow_hyphen_values = true, value_parser = parse_positive_i32)]
    pub(crate) fv_scale: Option<i32>,

    /// Layer-dimension preset (`<l1>x2-<l2>-<l3>`). l1 is the accumulator (FT
    /// output) dimension; l2 / l3 are the hidden-layer dimensions. Each can be
    /// overridden individually with `--l1` / `--l2` / `--l3`.
    #[arg(long, default_value = "256x2-32-32")]
    pub(crate) arch: String,

    /// Accumulator (FT output) dimension. Defaults to the `--arch` preset value.
    #[arg(long)]
    pub(crate) l1: Option<usize>,

    /// Dimension of hidden layer 1. Defaults to the `--arch` preset value.
    #[arg(long)]
    pub(crate) l2: Option<usize>,

    /// Dimension of hidden layer 2. Defaults to the `--arch` preset value.
    #[arg(long)]
    pub(crate) l3: Option<usize>,

    /// FT post-activation function ("crelu" / "screlu" / "pairwise").
    /// "pairwise" multiplies the corresponding indices of the first and second
    /// halves, halving the L1 input dimension (the L1 / L2 dense layers use
    /// CReLU activation).
    #[arg(long, default_value = "crelu")]
    pub(crate) activation: String,

    /// Also keep the FT activation (the `ft_*_out` forward output and the
    /// `dft_*_out` backward gradient) in FP16. Requires the global `--ft-fp16`
    /// (supports crelu / screlu / pairwise).
    ///
    /// `ft_*_out` is the output of `sparse_ft_forward`; making it FP16 halves
    /// the bandwidth of the subsequent read + the `sparse_ft_backward` read. dft
    /// is a tiny value proportional to `1/batch` from batch normalization, so
    /// when made FP16 it is lifted into the normal range by loss scaling
    /// (proportional to batch) before being stored.
    ///
    /// An opt-in option: quantisation error may shift playing strength, so it is
    /// default OFF and production quality is not guaranteed until confirmed by
    /// SPRT.
    #[arg(long)]
    pub(crate) ft_fp16_out: bool,

    /// Opt-in flag to use Ampere+ Tensor Cores in TF32 mode. `true` calls cuBLAS
    /// `cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH)`, rounding the
    /// FP32 inputs of the L1/L2/L3 dense Sgemm to 10-bit-mantissa TF32 and
    /// running TC mma → FP32 accumulate (~3 significant decimal digits of
    /// mantissa; exponent range same as FP32). With the default `false`, it runs
    /// `CUBLAS_DEFAULT_MATH` (a pure FP32 path, no Tensor Cores).
    ///
    /// Dropping 13 mantissa bits affects the numerics of the dense Sgemm, so it
    /// is conservatively default OFF for quality. Same policy as LayerStack
    /// `--tf32` (an opt-in flag with a playing-strength risk).
    #[arg(long)]
    pub(crate) tf32: bool,
}

impl Cli {
    pub(crate) fn sampling(&self) -> nnue_train::sampling::Sampling {
        nnue_train::sampling::Sampling {
            skip_in_check: self.skip_in_check,
            log_enabled: self.keep_rate.is_some()
                || self.min_ply.is_some()
                || self.ply_keep_curve.is_some()
                || self.bucket_keep_rates.is_some()
                || self.skip_seed.is_some()
                || self.tree_sample_accept.is_some()
                || self.decided_score.is_some()
                || self.wld_skip,
            monitor_keep_buckets: self.monitor_keep_buckets,
            keep_rate: self.keep_rate.unwrap_or(1.0),
            tree_sample_accept: self.tree_sample_accept.unwrap_or(1.0),
            decided_score: self.decided_score,
            decided_accept: self.decided_accept,
            wld_skip: self.wld_skip.then_some(nnue_train::sampling::WldSkip {
                target_offset: self.wrm_target_offset,
                target_scaling: self.wrm_target_scaling,
            }),
            min_ply: self.min_ply,
            ply_keep_curve: self
                .ply_keep_curve
                .as_ref()
                .map(|curve| curve.0.clone())
                .unwrap_or_default(),
            bucket_keep_rates: self.bucket_keep_rates.clone(),
            keep_bucket: self
                .keep_bucket_spec
                .map(|spec| nnue_train::sampling::KeepBucket::Spec {
                    spec: spec.to_string(),
                })
                .or_else(|| {
                    self.keep_progress_coeff.as_ref().map(|path| {
                        nnue_train::sampling::KeepBucket::ProgressKpAbs {
                            progress_coeff: path.clone(),
                            num_buckets: self.keep_num_buckets.unwrap_or(8),
                        }
                    })
                }),
            skip_seed: self.skip_seed.unwrap_or(0),
        }
    }
}

impl Cli {
    pub(crate) fn resolve_layerstack_head(&self) -> Result<Option<LayerStackHead>, String> {
        let ArchCommand::LayerStack(args) = &self.arch else {
            return Ok(None);
        };
        let requested = args.layerstack_head.map(LayerStackHead::from);
        let read_only = self.eval_only || self.rescore_input.is_some() || self.threat_norm_dump;
        let (saved, source) = if let Some(path) = &self.resume {
            let head = std::fs::File::open(path)
                .and_then(|file| {
                    nnue_train::raw_checkpoint::read_layerstack_checkpoint_head(
                        std::io::BufReader::new(file),
                    )
                })
                .map_err(|error| {
                    format!(
                        "checkpoint {}",
                        nnue_train::artifact::path_error(path, error)
                    )
                })?;
            (head, "checkpoint")
        } else if read_only {
            let Some(path) = &self.init_from else {
                return Ok(requested);
            };
            let head = std::fs::File::open(path)
                .and_then(|mut file| {
                    nnue_format::layerstack_weights::read_layerstack_arch(&mut file)
                })
                .and_then(|arch| LayerStackHead::from_arch(&arch))
                .map_err(|error| {
                    format!("network {}", nnue_train::artifact::path_error(path, error))
                })?;
            (head, "network")
        } else {
            return requested.map(Some).ok_or_else(|| {
                "new LayerStack training requires --layerstack-head split-skip or --layerstack-head dense-concat"
                    .into()
            });
        };
        if let Some(head) = requested
            && head != saved
        {
            return Err(format!(
                "{source} head '{}' does not match --layerstack-head '{}'",
                layerstack_head_name(saved),
                layerstack_head_name(head)
            ));
        }
        Ok(Some(saved))
    }

    pub(crate) fn resolve_bucket_metadata(&mut self) -> Result<(), String> {
        let ArchCommand::LayerStack(args) = &mut self.arch else {
            return Ok(());
        };
        if let Some(path) = &self.init_from
            && !self.init_ft_only
        {
            let mut file = nnue_train::artifact::open(path).map_err(|e| e.to_string())?;
            let arch = nnue_format::layerstack_weights::read_layerstack_arch(&mut file)
                .map_err(|e| e.to_string())?;
            if let Some(spec) = nnue_format::layerstack_weights::bucket_spec_from_arch(&arch)
                .map_err(|e| e.to_string())?
            {
                if args.bucket_spec.is_some_and(|s| s != spec)
                    || !matches!(args.bucket_mode.as_str(), "spec" | "progresskpabs")
                {
                    return Err("bucket arguments conflict with the net's ls_bucket token".into());
                }
                args.bucket_mode = "spec".into();
                args.bucket_spec = Some(spec);
            } else if args.bucket_mode == "spec" {
                return Err(
                    "net has no ls_bucket token; use --init-ft-only to change its bucket routing"
                        .into(),
                );
            }
        }
        Ok(())
    }
}

pub(crate) fn validate_king_factor_flags(cli: &Cli) -> Result<(), &'static str> {
    if cli.king_relative_factorize && cli.king_region_factorize {
        return Err("--king-relative-factorize and --king-region-factorize are mutually exclusive");
    }
    if cli.king_relative_virtual_lr_mult.is_some() && !cli.king_relative_factorize {
        return Err("--king-relative-virtual-lr-mult requires --king-relative-factorize");
    }
    if cli.king_region_virtual_lr_mult.is_some() && !cli.king_region_factorize {
        return Err("--king-region-virtual-lr-mult requires --king-region-factorize");
    }
    if (cli.king_relative_factorize || cli.king_region_factorize)
        && !matches!(cli.arch, ArchCommand::LayerStack(_))
    {
        return Err("king factorization requires the layerstack subcommand");
    }
    Ok(())
}
