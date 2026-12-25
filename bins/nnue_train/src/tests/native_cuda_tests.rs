use gpu_runtime::CudaContext;
use nnue_format::{SimpleActivation, SimpleId};
use nnue_train::{
    dataloader::BucketMode,
    init::{LayerStackInit, SimpleInit},
    optimizer::OptimizerKind,
    trainer::LossKind,
};
use shogi_features::{EffectBucketConfig, FeatureSet, FtFactorizeMode, ThreatProfile};

use super::gpu_test_context::{test_cuda_context, test_cuda_context_reserving_gib};
#[cfg(feature = "oxide-parity")]
use crate::kernel_module::with_test_native_backend;
#[cfg(feature = "oxide-parity")]
use crate::trainer_simple::SimpleRawCheckpointState;
use crate::{
    arch::{SMOKE_BATCH, SMOKE_LOSS_WRM},
    trainer_common::{BatchData, PrecisionFlags},
    trainer_layerstack::{
        FactorizerVirtualBlock, GpuTrainer as LayerStackGpuTrainer, OptimGroupConfig,
    },
    trainer_simple::SimpleGpuTrainer,
};

// NVCC の FMA による mul-add ごとの丸め差を許容するため、CUDA C++ と cuda-oxide は
// bit 一致ではなくこの相対 tolerance で比較する。
const NATIVE_PARITY_TOLERANCE: f64 = 2.0e-6;
const NATIVE_WEIGHT_ABS_TOLERANCE: f32 = 2.0e-9;
const NATIVE_FIRST_MOMENT_ABS_TOLERANCE: f32 = 2.0e-10;
const NATIVE_SECOND_MOMENT_ABS_TOLERANCE: f32 = 8.0e-12;

#[cfg(feature = "oxide-parity")]
#[derive(Clone, Copy)]
struct StateTolerances {
    weight: f32,
    first_moment: f32,
    second_moment: f32,
}

#[cfg(feature = "oxide-parity")]
const LARGE_BATCH_STATE_TOLERANCES: StateTolerances = StateTolerances {
    weight: 5.0e-8,
    first_moment: 5.0e-7,
    second_moment: 1.0e-8,
};

fn standard_id() -> SimpleId {
    SimpleId {
        feature_set: FeatureSet::HalfKaHmMerged.spec(),
        activation: SimpleActivation::CReLU,
        ft_out: 256,
        l1_out: 32,
        l2_out: 32,
    }
}

fn cuda_launch_symbols(source: &str) -> std::collections::BTreeSet<String> {
    // attribute (`#[...]` の bracket stream) が item を **非 test build で必ず除去する** か。
    // `#[test]` (bare) と `#[cfg(test)]` / `#[cfg(all(test, ...))]` / `#[cfg(any(test))]` は
    // test 専用なので除外する。一方 `#[cfg(not(test))]` (production 専用) や
    // `#[cfg(any(test, feature = "x"))]` (feature 有効な production でも compile) は production
    // launch を含み得るので **除外しない**。誤って production を除外すると native export 検査の
    // 走査から実 launch が漏れる (穴が素通り) ため、判定を誤らない側に倒す。
    #[derive(Clone, Copy, PartialEq)]
    enum Tri {
        True,
        False,
        Unknown,
    }

    fn attribute_marks_test_only(stream: proc_macro2::TokenStream) -> bool {
        let tokens: Vec<proc_macro2::TokenTree> = stream.into_iter().collect();
        // bare `#[test]`。
        if let [proc_macro2::TokenTree::Ident(ident)] = tokens.as_slice() {
            return ident == "test";
        }
        // `#[cfg(<predicate>)]` の predicate を test=false で 3 値評価し、False なら test 専用。
        for window in tokens.windows(2) {
            if let [
                proc_macro2::TokenTree::Ident(ident),
                proc_macro2::TokenTree::Group(group),
            ] = window
                && ident == "cfg"
                && group.delimiter() == proc_macro2::Delimiter::Parenthesis
            {
                return eval_predicate_group(group.stream()) == Tri::False;
            }
        }
        false
    }

    // group の中身を top-level `,` で分割し、各 predicate を評価する。
    fn split_predicates(stream: proc_macro2::TokenStream) -> Vec<Vec<proc_macro2::TokenTree>> {
        let mut parts = vec![Vec::new()];
        for token in stream {
            match &token {
                proc_macro2::TokenTree::Punct(punct) if punct.as_char() == ',' => {
                    parts.push(Vec::new());
                }
                _ => parts.last_mut().unwrap().push(token),
            }
        }
        parts.into_iter().filter(|part| !part.is_empty()).collect()
    }

    // `test` は false、`not` / `all` / `any` を再帰評価、その他 (feature = "x" 等) は Unknown。
    fn eval_predicate(tokens: &[proc_macro2::TokenTree]) -> Tri {
        match tokens {
            [proc_macro2::TokenTree::Ident(ident)] => {
                if ident == "test" {
                    Tri::False
                } else {
                    Tri::Unknown
                }
            }
            [
                proc_macro2::TokenTree::Ident(ident),
                proc_macro2::TokenTree::Group(group),
            ] if group.delimiter() == proc_macro2::Delimiter::Parenthesis => {
                let inner = split_predicates(group.stream());
                if ident == "not" {
                    match inner.as_slice() {
                        [only] => match eval_predicate(only) {
                            Tri::True => Tri::False,
                            Tri::False => Tri::True,
                            Tri::Unknown => Tri::Unknown,
                        },
                        _ => Tri::Unknown,
                    }
                } else if ident == "all" {
                    let mut result = Tri::True;
                    for predicate in &inner {
                        match eval_predicate(predicate) {
                            Tri::False => return Tri::False,
                            Tri::Unknown => result = Tri::Unknown,
                            Tri::True => {}
                        }
                    }
                    result
                } else if ident == "any" {
                    let mut result = Tri::False;
                    for predicate in &inner {
                        match eval_predicate(predicate) {
                            Tri::True => return Tri::True,
                            Tri::Unknown => result = Tri::Unknown,
                            Tri::False => {}
                        }
                    }
                    result
                } else {
                    Tri::Unknown
                }
            }
            _ => Tri::Unknown,
        }
    }

    fn eval_predicate_group(stream: proc_macro2::TokenStream) -> Tri {
        match split_predicates(stream).as_slice() {
            [only] => eval_predicate(only),
            _ => Tri::Unknown,
        }
    }

    fn visit(stream: proc_macro2::TokenStream, symbols: &mut std::collections::BTreeSet<String>) {
        let mut tokens = stream.into_iter().peekable();
        // `#[cfg(test)]` を見たら次に来る item 本体 (brace group) か `;` までを production
        // launch 走査から除外する。inline test module 内の launch を数えないため。
        let mut skip_next_item_body = false;
        while let Some(token) = tokens.next() {
            if skip_next_item_body {
                match token {
                    proc_macro2::TokenTree::Group(group)
                        if group.delimiter() == proc_macro2::Delimiter::Brace =>
                    {
                        skip_next_item_body = false;
                    }
                    proc_macro2::TokenTree::Punct(punct) if punct.as_char() == ';' => {
                        skip_next_item_body = false;
                    }
                    _ => {}
                }
                continue;
            }
            match token {
                proc_macro2::TokenTree::Punct(punct) if punct.as_char() == '#' => {
                    if let Some(proc_macro2::TokenTree::Group(group)) = tokens.peek()
                        && group.delimiter() == proc_macro2::Delimiter::Bracket
                        && attribute_marks_test_only(group.stream())
                    {
                        skip_next_item_body = true;
                        tokens.next();
                    }
                }
                proc_macro2::TokenTree::Ident(ident) if ident == "cuda_launch" => {
                    let is_macro = matches!(
                        tokens.peek(),
                        Some(proc_macro2::TokenTree::Punct(punct)) if punct.as_char() == '!'
                    );
                    if !is_macro {
                        continue;
                    }
                    tokens.next();
                    let Some(proc_macro2::TokenTree::Group(body)) = tokens.next() else {
                        panic!("cuda_launch! must be followed by a delimited macro body");
                    };
                    let mut body_tokens = body.stream().into_iter().peekable();
                    let mut kernel_symbol = None;
                    while let Some(body_token) = body_tokens.next() {
                        let proc_macro2::TokenTree::Ident(field) = body_token else {
                            continue;
                        };
                        if field != "kernel" {
                            continue;
                        }
                        let has_colon = matches!(
                            body_tokens.next(),
                            Some(proc_macro2::TokenTree::Punct(punct)) if punct.as_char() == ':'
                        );
                        if !has_colon {
                            continue;
                        }
                        if let Some(proc_macro2::TokenTree::Ident(symbol)) = body_tokens.next() {
                            kernel_symbol = Some(symbol.to_string());
                        }
                        break;
                    }
                    symbols.insert(
                        kernel_symbol.expect("cuda_launch! must contain `kernel: <identifier>`"),
                    );
                }
                proc_macro2::TokenTree::Group(group) => visit(group.stream(), symbols),
                _ => {}
            }
        }
    }

    let mut symbols = std::collections::BTreeSet::new();
    visit(
        source.parse().expect("Rust source must tokenize"),
        &mut symbols,
    );
    symbols
}

/// source が `cuda_launch!` を実際に **invoke** しているか (macro ident + `!`)。tokenize して
/// 判定するので、コメント / string literal 中の文字列は誤検出しない。tokenize できない source
/// は raw 部分列一致に fallback する (誤検出側に倒し、実 launch を見逃さない)。
fn source_invokes_cuda_launch(source: &str) -> bool {
    fn scan(stream: proc_macro2::TokenStream) -> bool {
        let mut tokens = stream.into_iter().peekable();
        while let Some(token) = tokens.next() {
            match &token {
                proc_macro2::TokenTree::Ident(ident) if ident == "cuda_launch" => {
                    if matches!(
                        tokens.peek(),
                        Some(proc_macro2::TokenTree::Punct(punct)) if punct.as_char() == '!'
                    ) {
                        return true;
                    }
                }
                proc_macro2::TokenTree::Group(group) if scan(group.stream()) => return true,
                _ => {}
            }
        }
        false
    }
    match source.parse::<proc_macro2::TokenStream>() {
        Ok(stream) => scan(stream),
        Err(_) => source.contains("cuda_launch!"),
    }
}

fn production_cuda_launch_symbols() -> std::collections::BTreeSet<String> {
    fn visit(path: &std::path::Path, symbols: &mut std::collections::BTreeSet<String>) {
        for entry in std::fs::read_dir(path).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            if path.is_dir() {
                if path.file_name().and_then(|name| name.to_str()) != Some("tests") {
                    visit(&path, symbols);
                }
            } else if path.extension().and_then(|extension| extension.to_str()) == Some("rs") {
                let source = std::fs::read_to_string(&path).unwrap();
                symbols.extend(cuda_launch_symbols(&source));
            }
        }
    }

    let mut symbols = std::collections::BTreeSet::new();
    visit(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut symbols,
    );
    symbols
}

/// `//` 行コメントと `/* ... */` ブロックコメントを空白へ潰す (改行と string literal は保持)。
/// ブロックコメントは複数行に跨るので、行頭アンカーだけではコメント化された宣言を弾けない。
fn strip_cuda_comments(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut i = 0;
    #[derive(PartialEq)]
    enum State {
        Code,
        Line,
        Block,
        Str,
    }
    let mut state = State::Code;
    while i < bytes.len() {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied();
        match state {
            State::Code => {
                if b == b'/' && next == Some(b'/') {
                    state = State::Line;
                    out.push(' ');
                    out.push(' ');
                    i += 2;
                } else if b == b'/' && next == Some(b'*') {
                    state = State::Block;
                    out.push(' ');
                    out.push(' ');
                    i += 2;
                } else {
                    if b == b'"' {
                        state = State::Str;
                    }
                    out.push(b as char);
                    i += 1;
                }
            }
            State::Str => {
                out.push(b as char);
                if b == b'\\' {
                    if let Some(escaped) = next {
                        out.push(escaped as char);
                        i += 2;
                        continue;
                    }
                } else if b == b'"' {
                    state = State::Code;
                }
                i += 1;
            }
            State::Line => {
                if b == b'\n' {
                    state = State::Code;
                    out.push('\n');
                } else {
                    out.push(' ');
                }
                i += 1;
            }
            State::Block => {
                if b == b'*' && next == Some(b'/') {
                    state = State::Code;
                    out.push(' ');
                    out.push(' ');
                    i += 2;
                } else {
                    out.push(if b == b'\n' { '\n' } else { ' ' });
                    i += 1;
                }
            }
        }
    }
    out
}

/// `native_kernels.cu` の行頭に `extern "C" __global__ [__launch_bounds__(...)] void <name>(`
/// がある export だけを集める。コメントを潰してから行頭マッチするので、`//` / `/* ... */`
/// (複数行含む) でコメント化された宣言は「存在する」と誤判定されない (穴を素通りさせないため)。
fn native_source_exports() -> std::collections::BTreeSet<String> {
    let native = include_str!("../../../../crates/cuda-native-runtime/kernels/native_kernels.cu");
    strip_cuda_comments(native)
        .lines()
        .filter_map(cuda_export_declaration)
        .filter_map(|declaration| declaration.split_once('(').map(|(name, _)| name.to_owned()))
        .collect()
}

/// `extern "C" __global__ ` の後に任意の `__launch_bounds__(...) ` を挟んだ `void ` 以降を返す。
fn cuda_export_declaration(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("extern \"C\" __global__ ")?;
    let rest = match rest.strip_prefix("__launch_bounds__(") {
        Some(bounds) => bounds.split_once(") ")?.1,
        None => rest,
    };
    rest.strip_prefix("void ")
}

fn assert_native_exports(required: &std::collections::BTreeSet<String>) {
    let exported = native_source_exports();
    let missing: Vec<_> = required.difference(&exported).collect();
    assert!(missing.is_empty(), "native CUDA is missing: {missing:?}");
}

#[test]
fn native_inventory_parser_accepts_inline_and_multiline_launches() {
    let source = "cuda_launch! { kernel: inline, stream: s }\n\
                  cuda_launch!(\n  kernel : multiline,\n  stream: s\n);";
    assert_eq!(
        cuda_launch_symbols(source),
        ["inline".to_owned(), "multiline".to_owned()]
            .into_iter()
            .collect()
    );
}

#[test]
fn native_inventory_parser_ignores_comments_and_string_delimiters() {
    let source = r#"
        fn launch() {
            let _ignored = "cuda_launch! { kernel: string_fake, args: [\"]\"] }";
            // cuda_launch! { kernel: line_comment_fake }
            /* cuda_launch![kernel: block_comment_fake] */
            cuda_launch! /* comment with } ] ) */ {
                kernel: comment_separated,
                args: ["}", "]", ")"],
            };
            cuda_launch![
                kernel: bracket_delimited,
                args: [call("}"), nested({ 1 })],
            ];
        }
    "#;
    assert_eq!(
        cuda_launch_symbols(source),
        [
            "bracket_delimited".to_owned(),
            "comment_separated".to_owned()
        ]
        .into_iter()
        .collect()
    );
}

#[test]
#[should_panic(expected = "cuda_launch! must contain `kernel: <identifier>`")]
fn native_inventory_parser_rejects_unrecognized_launches() {
    let _ = cuda_launch_symbols("cuda_launch! { stream: stream, args: [] }");
}

#[test]
fn native_inventory_parser_excludes_only_test_only_launches() {
    let source = r#"
        #[cfg(test)]
        mod tests {
            fn t() { cuda_launch! { kernel: cfg_test_excluded, stream: s } }
        }
        #[cfg(all(test, feature = "x"))]
        fn all_test() { cuda_launch! { kernel: all_test_excluded, stream: s } }
        #[test]
        fn bare_test() { cuda_launch! { kernel: bare_test_excluded, stream: s } }

        #[cfg(not(test))]
        fn prod_only() { cuda_launch! { kernel: not_test_kept, stream: s } }
        #[cfg(any(test, feature = "x"))]
        fn maybe_prod() { cuda_launch! { kernel: any_test_feature_kept, stream: s } }
        fn always() { cuda_launch! { kernel: ungated_kept, stream: s } }
    "#;
    assert_eq!(
        cuda_launch_symbols(source),
        [
            "any_test_feature_kept".to_owned(),
            "not_test_kept".to_owned(),
            "ungated_kept".to_owned(),
        ]
        .into_iter()
        .collect()
    );
}

#[test]
fn every_simple_native_kernel_is_exported() {
    let launch_sources = [
        include_str!("../trainer_simple.rs"),
        include_str!("../ft_factorize_host.rs"),
        include_str!("../trainer_common.rs"),
    ];
    let mut required = std::collections::BTreeSet::new();
    for source in launch_sources {
        required.extend(cuda_launch_symbols(source));
    }
    assert_eq!(required.len(), 50, "Simple kernel inventory changed");
    assert_native_exports(&required);
}

#[test]
fn every_layerstack_native_kernel_is_exported() {
    let launch_sources = [
        include_str!("../trainer_layerstack.rs"),
        include_str!("../trainer_layerstack_pairs.rs"),
        include_str!("../trainer_layerstack/sampling.rs"),
        include_str!("../trainer_layerstack/dense_rows.rs"),
        include_str!("../trainer_layerstack/ft_interval.rs"),
        include_str!("../trainer_layerstack/speed.rs"),
        include_str!("../trainer_layerstack_qat.rs"),
        include_str!("../ft_factorize_host.rs"),
        include_str!("../trainer_common.rs"),
    ];
    let mut required = std::collections::BTreeSet::new();
    for source in launch_sources {
        required.extend(cuda_launch_symbols(source));
    }
    assert_eq!(required.len(), 187, "LayerStack kernel inventory changed");
    assert!(required.contains("clamp_piece_ft_weights"));
    assert!(required.contains("clamp_threat_ft_weights"));
    assert!(required.contains("partial_ft_fold_king_regions"));
    assert!(required.contains("partial_ft_reduce_king_regions"));
    assert!(required.contains("ft_king_aux_gradient"));
    assert_native_exports(&required);
}

#[test]
fn every_production_cuda_launch_is_exported() {
    let required = production_cuda_launch_symbols();
    assert_eq!(required.len(), 205, "production kernel inventory changed");
    assert_native_exports(&required);
}

/// `production_cuda_launch_symbols` は nnue_train crate の `src` だけを走査する。native path
/// を持ち得る production launch が別 crate / 別 binary に移ると、この走査から外れて
/// inventory tripwire も発火しなくなる。workspace 全体を走査し、`cuda_launch!` を含む
/// production source が既知の許可 path 配下だけにあることを固定する。
#[test]
fn cuda_launch_stays_within_known_production_roots() {
    // native trainer が launch する crate。ここ以外に `cuda_launch!` が現れたら、native
    // export 検査 (`every_production_cuda_launch_is_exported`) の走査外になっていないか確認する。
    const NATIVE_LAUNCH_ROOT: &str = "bins/nnue_train/src";
    // `cuda_launch!` を含むが本検査の対象外の既知の場所 (macro 定義本体と example)。
    const NON_NATIVE_LAUNCH_ROOTS: [&str; 1] = ["crates/gpu-runtime"];

    let workspace_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("workspace root is two levels above the crate manifest")
        .to_owned();

    fn visit(path: &std::path::Path, offenders: &mut Vec<String>, root: &std::path::Path) {
        for entry in std::fs::read_dir(path).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                let name = path.file_name().and_then(|name| name.to_str());
                if !matches!(name, Some("target") | Some("tests") | Some(".git")) {
                    visit(&path, offenders, root);
                }
            } else if path.extension().and_then(|extension| extension.to_str()) == Some("rs") {
                let source = std::fs::read_to_string(&path).unwrap();
                // token 走査でコメント / string literal 中の `cuda_launch!` を誤検出しない。
                if !source_invokes_cuda_launch(&source) {
                    continue;
                }
                let relative = path.strip_prefix(root).unwrap_or(&path);
                let relative = relative.to_string_lossy().replace('\\', "/");
                let known = relative.starts_with(NATIVE_LAUNCH_ROOT)
                    || NON_NATIVE_LAUNCH_ROOTS
                        .iter()
                        .any(|allowed| relative.starts_with(allowed));
                if !known {
                    offenders.push(relative);
                }
            }
        }
    }

    let mut offenders = Vec::new();
    visit(&workspace_root, &mut offenders, &workspace_root);
    assert!(
        offenders.is_empty(),
        "cuda_launch! appears outside known roots (update production inventory scan): {offenders:?}"
    );
}

#[derive(Clone, Copy)]
struct LayerStackTestOptions {
    feature_set: shogi_features::FeatureSetSpec,
    ft_out: usize,
    l1_out: usize,
    l2_out: usize,
    num_buckets: usize,
    bucket_mode: BucketMode,
    precision: PrecisionFlags,
    optimizer: OptimizerKind,
    norm_loss_factor: Option<f32>,
    optim_groups: OptimGroupConfig,
    psqt: bool,
}

impl LayerStackTestOptions {
    fn standard() -> Self {
        Self {
            feature_set: FeatureSet::HalfKp.spec(),
            ft_out: 128,
            l1_out: 16,
            l2_out: 32,
            num_buckets: 2,
            bucket_mode: BucketMode::ProgressKpAbs,
            precision: PrecisionFlags::default(),
            optimizer: OptimizerKind::Ranger,
            norm_loss_factor: None,
            optim_groups: OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
            psqt: false,
        }
    }
}

fn create_layerstack_trainer(
    context: &std::sync::Arc<CudaContext>,
    native: bool,
) -> Result<LayerStackGpuTrainer, Box<dyn std::error::Error>> {
    create_layerstack_trainer_with_options(context, native, LayerStackTestOptions::standard())
}

fn create_layerstack_trainer_with_options(
    context: &std::sync::Arc<CudaContext>,
    native: bool,
    options: LayerStackTestOptions,
) -> Result<LayerStackGpuTrainer, Box<dyn std::error::Error>> {
    create_layerstack_trainer_with_batch(context, native, options, SMOKE_BATCH)
}

fn create_layerstack_trainer_with_batch(
    context: &std::sync::Arc<CudaContext>,
    native: bool,
    options: LayerStackTestOptions,
    batch_size: usize,
) -> Result<LayerStackGpuTrainer, Box<dyn std::error::Error>> {
    let psqt_init = options
        .psqt
        .then(|| vec![0.0_f32; options.feature_set.ft_in() * options.num_buckets]);
    let operation = || {
        LayerStackGpuTrainer::new(
            context,
            batch_size,
            options.ft_out,
            options.l1_out,
            options.l2_out,
            nnue_format::LayerStackHead::SplitSkip,
            options.num_buckets,
            options.bucket_mode,
            options.precision,
            options.feature_set,
            options.optimizer,
            options.optim_groups,
            options.norm_loss_factor,
            psqt_init.as_deref(),
            &LayerStackInit::default_uniform(),
        )
    };
    #[cfg(feature = "oxide-parity")]
    return with_test_native_backend(native, operation);
    #[cfg(feature = "native")]
    {
        assert!(native, "native build cannot create a cuda-oxide trainer");
        operation()
    }
}

fn create_layerstack_trainer_forward_only(
    context: &std::sync::Arc<CudaContext>,
    native: bool,
    options: LayerStackTestOptions,
) -> Result<LayerStackGpuTrainer, Box<dyn std::error::Error>> {
    let psqt_init = options
        .psqt
        .then(|| vec![0.0_f32; options.feature_set.ft_in() * options.num_buckets]);
    let operation = || {
        LayerStackGpuTrainer::new_forward_only(
            context,
            SMOKE_BATCH,
            options.ft_out,
            options.l1_out,
            options.l2_out,
            nnue_format::LayerStackHead::SplitSkip,
            options.num_buckets,
            options.bucket_mode,
            options.precision,
            options.feature_set,
            options.optimizer,
            OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
            options.norm_loss_factor,
            psqt_init.as_deref(),
            &LayerStackInit::default_uniform(),
        )
    };
    #[cfg(feature = "oxide-parity")]
    return with_test_native_backend(native, operation);
    #[cfg(feature = "native")]
    {
        assert!(native, "native build cannot create a cuda-oxide trainer");
        operation()
    }
}

/// forward-only trainer は同一重み・同一 batch で学習 trainer の `validate` と
/// bit 一致する (optimizer state / backward workspace の 0-byte 化は forward +
/// loss 経路の数値に影響しない)。学習経路 (`step`) と resume checkpoint 書き出し
/// (`save_raw_checkpoint`) は明示エラー。
#[test]
fn forward_only_validate_matches_training_trainer() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let mut control = create_layerstack_trainer(&context, true)?;
    let initial = control.to_layerstack_weights()?;
    let mut forward_only =
        create_layerstack_trainer_forward_only(&context, true, LayerStackTestOptions::standard())?;
    forward_only.load_layerstack_weights(&initial)?;
    forward_only.sync_ft_forward_weights()?;

    let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, FeatureSet::HalfKp.spec());
    for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
        *bucket = (row % initial.num_buckets) as i32;
    }
    batch.score.fill(150.0);
    batch.wdl.fill(0.7);
    let control_out = control.validate(&batch.as_ref(), 0.5, SMOKE_LOSS_WRM)?;
    let forward_out = forward_only.validate(&batch.as_ref(), 0.5, SMOKE_LOSS_WRM)?;
    assert_eq!(forward_out.loss.to_bits(), control_out.loss.to_bits());
    assert_eq!(
        forward_out.net_output.len(),
        control_out.net_output.len(),
        "net_output length"
    );
    for (i, (f, c)) in forward_out
        .net_output
        .iter()
        .zip(control_out.net_output.iter())
        .enumerate()
    {
        assert_eq!(f.to_bits(), c.to_bits(), "net_output[{i}]");
    }

    let step_err = forward_only
        .step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)
        .expect_err("step must be rejected on a forward-only trainer");
    assert!(step_err.to_string().contains("forward-only"), "{step_err}");

    let ckpt_path = std::env::temp_dir().join(format!(
        "tatara-forward-only-reject-{}.ckpt",
        std::process::id()
    ));
    let save_err = forward_only
        .save_raw_checkpoint(
            &ckpt_path,
            1,
            &nnue_train::trainer::CheckpointProducer::run_id_only("forward-only-test"),
            None,
        )
        .expect_err("save_raw_checkpoint must be rejected on a forward-only trainer");
    assert!(save_err.to_string().contains("forward-only"), "{save_err}");
    Ok(())
}

/// 量子化 .bin を `--init-from` 相当で読み込んだ forward-only trainer が、同じ
/// .bin を読み込んだ学習 trainer の `validate` と bit 一致する
/// (`--eval-only --init-from <bin>` 経路。リスコア基盤の本命入力)。
#[test]
fn forward_only_init_from_quantised_bin_matches_training_trainer()
-> Result<(), Box<dyn std::error::Error>> {
    use nnue_train::trainer::{OutputFormat, TrainerBackend};

    let context = test_cuda_context()?;
    let options = LayerStackTestOptions::standard();
    let mut source = create_layerstack_trainer(&context, true)?;
    let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, FeatureSet::HalfKp.spec());
    for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
        *bucket = (row % options.num_buckets) as i32;
    }
    batch.score.fill(120.0);
    batch.wdl.fill(0.65);
    // 1 step 学習して初期値から動かした重みを量子化 .bin に書く (量子化往復を
    // 含む実 --init-from 入力を作る)。
    let _ = source.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
    let path = std::env::temp_dir().join(format!(
        "tatara-forward-only-initfrom-{}.bin",
        std::process::id()
    ));
    TrainerBackend::save_checkpoint(&mut source, &path, None, OutputFormat::Tatara)?;

    let weights = {
        let mut reader = std::io::BufReader::new(std::fs::File::open(&path)?);
        nnue_format::LayerStackWeights::load_quantised_with_psqt(
            &mut reader,
            options.feature_set,
            options.ft_out,
            options.l1_out,
            options.l2_out,
            options.num_buckets,
            false,
        )?
    };

    let mut control = create_layerstack_trainer(&context, true)?;
    control.load_layerstack_weights(&weights)?;
    control.sync_ft_forward_weights()?;
    let mut forward_only = create_layerstack_trainer_forward_only(&context, true, options)?;
    forward_only.load_layerstack_weights(&weights)?;
    forward_only.sync_ft_forward_weights()?;

    let control_out = control.validate(&batch.as_ref(), 0.25, SMOKE_LOSS_WRM)?;
    let forward_out = forward_only.validate(&batch.as_ref(), 0.25, SMOKE_LOSS_WRM)?;
    assert_eq!(forward_out.loss.to_bits(), control_out.loss.to_bits());
    assert_eq!(forward_out.net_output.len(), control_out.net_output.len());
    for (i, (f, c)) in forward_out
        .net_output
        .iter()
        .zip(control_out.net_output.iter())
        .enumerate()
    {
        assert_eq!(f.to_bits(), c.to_bits(), "net_output[{i}]");
    }
    let _ = std::fs::remove_file(&path);
    Ok(())
}

/// forward-only trainer の `load_raw_checkpoint` は weight のみを載せ (optimizer
/// state は 0-byte のまま)、学習 trainer が書いた checkpoint からの `validate` が
/// 学習 trainer と bit 一致する (`--eval-only --resume` 経路)。
#[test]
fn forward_only_resumes_raw_checkpoint_for_validate() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let mut control = create_layerstack_trainer(&context, true)?;
    let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, FeatureSet::HalfKp.spec());
    for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
        *bucket = (row % 2) as i32;
    }
    batch.score.fill(80.0);
    batch.wdl.fill(0.6);
    // 1 step 学習して optimizer state を非自明にしてから checkpoint を書く。
    let _ = control.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
    let path = std::env::temp_dir().join(format!(
        "tatara-forward-only-resume-{}.ckpt",
        std::process::id()
    ));
    control.save_raw_checkpoint(
        &path,
        1,
        &nnue_train::trainer::CheckpointProducer::run_id_only("forward-only-resume"),
        None,
    )?;

    let mut forward_only =
        create_layerstack_trainer_forward_only(&context, true, LayerStackTestOptions::standard())?;
    let (superbatch, _, _) = forward_only.load_raw_checkpoint(&path, false)?;
    forward_only.sync_ft_forward_weights()?;
    assert_eq!(superbatch, 1);

    let control_out = control.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?;
    let forward_out = forward_only.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?;
    assert_eq!(forward_out.loss.to_bits(), control_out.loss.to_bits());
    let _ = std::fs::remove_file(&path);
    Ok(())
}

/// 同一 options で学習 trainer と forward-only trainer を作り、`prepare` を両方へ
/// 適用した後、同じ batch の `validate` (loss + net_output) が bit 一致することを
/// 検証する共通 helper。重み初期化は決定論的
/// ([`LayerStackInit::default_uniform`]) なので、`prepare` が両者に同じ操作を
/// する限り重みは一致し、差が出るとすれば forward-only の 0-byte 化した buffer に
/// forward / loss 経路が触れている場合に限られる。
type PrepareTrainer<'a> =
    &'a mut dyn FnMut(&mut LayerStackGpuTrainer) -> Result<(), Box<dyn std::error::Error>>;

/// 対照比較で「その構成分岐が実際に出力へ寄与しているか」を判定する helper。
/// 全 position の出力 bit が一致する場合は寄与ゼロ (分岐が空振り) を意味する。
fn assert_outputs_differ(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len());
    assert!(
        a.iter()
            .zip(b.iter())
            .any(|(x, y)| x.to_bits() != y.to_bits()),
        "{what} must change the output (identical outputs mean the branch under \
         test contributes nothing and the parity assertion is vacuous)"
    );
}

/// bit 一致検証の上で、control 側の net_output を返す (構成間の寄与比較用)。
fn assert_forward_only_validate_matches(
    options: LayerStackTestOptions,
    prepare: PrepareTrainer<'_>,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let mut control = create_layerstack_trainer_with_options(&context, true, options)?;
    let mut forward_only = create_layerstack_trainer_forward_only(&context, true, options)?;
    prepare(&mut control)?;
    prepare(&mut forward_only)?;

    let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
    for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
        *bucket = (row % options.num_buckets) as i32;
    }
    batch.score.fill(90.0);
    batch.wdl.fill(0.55);
    let control_out = control.validate(&batch.as_ref(), 0.5, SMOKE_LOSS_WRM)?;
    let forward_out = forward_only.validate(&batch.as_ref(), 0.5, SMOKE_LOSS_WRM)?;
    assert_eq!(
        forward_out.loss.to_bits(),
        control_out.loss.to_bits(),
        "loss must be bit-identical"
    );
    assert_eq!(forward_out.net_output.len(), control_out.net_output.len());
    for (i, (f, c)) in forward_out
        .net_output
        .iter()
        .zip(control_out.net_output.iter())
        .enumerate()
    {
        assert_eq!(f.to_bits(), c.to_bits(), "net_output[{i}]");
    }
    Ok(control_out.net_output)
}

/// FT weight FP16 (`--ft-fp16`) と FT activation FP16 (`--ft-fp16-out`) の
/// forward-only。forward が読む f16 mirror (`ft_w_h`) と forward 側 activation
/// (`ft_*_out_h`) は実長のまま確保され、0-byte 化されるのは backward 側
/// (`dft_*_h`) だけであることの検証。`--fp16-opt-state` は optimizer 専用だが
/// 0-byte の f16 MomentBuf 構築も同時にカバーする。
#[test]
fn forward_only_matches_with_ft_fp16_activation() -> Result<(), Box<dyn std::error::Error>> {
    let with_precision = |ft_fp16_out: bool, fp16_opt_state: bool| {
        let mut options = LayerStackTestOptions::standard();
        options.precision = PrecisionFlags {
            ft_fp16: true,
            ft_fp16_out,
            fp16_opt_state,
            ..PrecisionFlags::default()
        };
        options
    };
    let fp32_out =
        assert_forward_only_validate_matches(LayerStackTestOptions::standard(), &mut |_| Ok(()))?;

    // ft_fp16 (weight の f16 mirror) の寄与: 純 FP32 との比較で分離する。
    let weight_fp16_out =
        assert_forward_only_validate_matches(with_precision(false, false), &mut |_| Ok(()))?;
    assert_outputs_differ(&weight_fp16_out, &fp32_out, "the FP16 weight mirror");

    // ft_fp16_out (FT activation の f16 化) の寄与: ft_fp16 を固定して ON/OFF を
    // 比較する (純 FP32 との比較では weight mirror の差だけで通ってしまう)。
    let act_fp16_out =
        assert_forward_only_validate_matches(with_precision(true, false), &mut |_| Ok(()))?;
    assert_outputs_differ(&act_fp16_out, &weight_fp16_out, "the FP16 activation path");

    // fp16_opt_state は optimizer state の形式のみで forward 出力へは寄与しない
    // 設計 — 0-byte f16 MomentBuf の構築 parity と、出力が変わらないことを固定する。
    let opt_state_out =
        assert_forward_only_validate_matches(with_precision(true, true), &mut |_| Ok(()))?;
    assert_eq!(
        opt_state_out.len(),
        act_fp16_out.len(),
        "fp16_opt_state must not change the output length"
    );
    for (i, (a, b)) in opt_state_out.iter().zip(act_fp16_out.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "fp16_opt_state must not change net_output[{i}]"
        );
    }
    Ok(())
}

/// TF32 (cuBLAS Sgemm の 10-bit 仮数丸め) の forward-only。tf32 は forward の
/// L1 dense を cuBLAS 経路に切り替えるため、`--eval-only --tf32` で到達する。
#[test]
fn forward_only_matches_with_tf32() -> Result<(), Box<dyn std::error::Error>> {
    let fp32_out =
        assert_forward_only_validate_matches(LayerStackTestOptions::standard(), &mut |_| Ok(()))?;
    let mut options = LayerStackTestOptions::standard();
    options.precision = PrecisionFlags {
        tf32: true,
        ..PrecisionFlags::default()
    };
    let tf32_out = assert_forward_only_validate_matches(options, &mut |_| Ok(()))?;
    // TF32 経路が実際に使われている (仮数の丸めで純 FP32 と出力が異なる)。
    assert_outputs_differ(&tf32_out, &fp32_out, "the TF32 forward path");
    Ok(())
}

/// threat feature 有効 net の forward-only と、`--threat-ablate` の実経路
/// (host 側で threat 行を 0 化した重みを `load_layerstack_weights` で注入して
/// 評価する。`--eval-only --threat-ablate` は forward-only trainer で構築される)。
#[test]
fn forward_only_matches_with_threat_features_and_ablation() -> Result<(), Box<dyn std::error::Error>>
{
    let mut options = LayerStackTestOptions::standard();
    options.feature_set = FeatureSet::HalfKp
        .spec()
        .with_threat_profile(ThreatProfile::CrossSide);

    let unablated_out = assert_forward_only_validate_matches(options, &mut |_| Ok(()))?;

    let ft_out = options.ft_out;
    let ablated_out = assert_forward_only_validate_matches(options, &mut |trainer| {
        let mut weights = trainer.to_layerstack_weights()?;
        let stats = crate::threat_ablate::apply(&mut weights, ft_out, "all")
            .map_err(std::io::Error::other)?;
        assert!(stats.zeroed_dims > 0, "ablation must zero threat rows");
        trainer.load_layerstack_weights(&weights)?;
        trainer.sync_ft_forward_weights()?;
        Ok(())
    })?;
    // threat 行が実際に出力へ寄与している (0 化で出力が変わる) — 寄与ゼロだと
    // ablation 経路の bit 一致は何も証明しない。
    assert_outputs_differ(&ablated_out, &unablated_out, "zeroing the threat rows");
    Ok(())
}

/// FT factorizer 系構成の forward-only。量子化 .bin は仮想行を持たないため
/// `load_layerstack_weights` では入れられず、これらの構成が生きるのは
/// `--eval-only --resume <ckpt>` 経路のみ — 学習 trainer が書いた raw ckpt を
/// forward-only へ resume して bit 一致を検証する。variant ごとに fold の配線
/// (threat-pair fold / effect-bucket mode 別の仮想行 indexing / PSQT `w_fold`)
/// が異なるため、到達可能な組合せを全て回す。
#[test]
fn forward_only_matches_with_ft_factorizer_variants_via_ckpt_resume()
-> Result<(), Box<dyn std::error::Error>> {
    let standard = LayerStackTestOptions::standard();
    // 各 variant の寄与対照は、その variant 固有の仮想 block だけを 0 化する
    // (全仮想行を消すと、毎構成で学習される通常 piece 行の寄与だけで出力差が
    // 成立してしまい、variant 固有 fold の空振りを検出できない)。
    let configs: Vec<(&str, LayerStackTestOptions, FactorizerVirtualBlock)> = vec![
        (
            "base-factorized",
            LayerStackTestOptions {
                feature_set: standard.feature_set.with_ft_factorize(),
                ..standard
            },
            FactorizerVirtualBlock::Piece,
        ),
        (
            "threat-factorized",
            LayerStackTestOptions {
                feature_set: standard
                    .feature_set
                    .with_threat_profile(ThreatProfile::CrossSide)
                    .with_ft_factorize(),
                ..standard
            },
            FactorizerVirtualBlock::ThreatPairs,
        ),
        (
            "effect-factorized-pool",
            LayerStackTestOptions {
                feature_set: standard
                    .feature_set
                    .with_effect_bucket_config(EffectBucketConfig::KINGFIXED_2X2)
                    .with_ft_factorize_mode(FtFactorizeMode::PoolEffectBuckets),
                ..standard
            },
            FactorizerVirtualBlock::Piece,
        ),
        (
            "effect-factorized-per-bucket",
            LayerStackTestOptions {
                feature_set: standard
                    .feature_set
                    .with_effect_bucket_config(EffectBucketConfig::KINGFIXED_2X2)
                    .with_ft_factorize_mode(FtFactorizeMode::PerEffectBucket),
                ..standard
            },
            FactorizerVirtualBlock::Piece,
        ),
        (
            "psqt-factorized",
            LayerStackTestOptions {
                feature_set: standard.feature_set.with_ft_factorize(),
                psqt: true,
                ..standard
            },
            FactorizerVirtualBlock::Psqt,
        ),
    ];

    let context = test_cuda_context_reserving_gib(3)?;
    for (name, options, contrast_block) in configs {
        eprintln!("[forward-only] factorizer variant: {name}");
        let mut control = create_layerstack_trainer_with_options(&context, true, options)?;
        let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
        for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
            *bucket = (row % options.num_buckets) as i32;
        }
        batch.score.fill(70.0);
        batch.wdl.fill(0.6);
        // 1 step 学習して仮想行 (と PSQT weight) を初期値から動かしてから ckpt を書く。
        let _ = control.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
        let path = std::env::temp_dir().join(format!(
            "tatara-forward-only-factorize-{name}-{}.ckpt",
            std::process::id()
        ));
        control.save_raw_checkpoint(
            &path,
            1,
            &nnue_train::trainer::CheckpointProducer::run_id_only("forward-only-factorize"),
            None,
        )?;

        let mut forward_only = create_layerstack_trainer_forward_only(&context, true, options)?;
        forward_only.load_raw_checkpoint(&path, false)?;
        forward_only.sync_ft_forward_weights()?;

        let control_out = control.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?;
        let forward_out = forward_only.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?;
        assert_eq!(
            forward_out.loss.to_bits(),
            control_out.loss.to_bits(),
            "{name}: loss must be bit-identical"
        );
        for (i, (f, c)) in forward_out
            .net_output
            .iter()
            .zip(control_out.net_output.iter())
            .enumerate()
        {
            assert_eq!(f.to_bits(), c.to_bits(), "{name}: net_output[{i}]");
        }
        // fold 分岐の寄与を分離する: 同一 checkpoint のまま variant 固有の仮想
        // block だけを 0 化して再 fold した対照と比較する。dense / base 行と
        // 指定外の仮想 block は同一なので、出力差 = その block の fold 寄与
        // そのもの。
        forward_only.zero_factorizer_virtual_block_for_test(contrast_block)?;
        forward_only.sync_ft_forward_weights()?;
        let unfolded_out = forward_only.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?;
        assert_outputs_differ(
            &forward_out.net_output,
            &unfolded_out.net_output,
            "folding the variant-specific virtual block",
        );
        let _ = std::fs::remove_file(&path);
    }
    Ok(())
}

/// PSQT init を明示指定して trainer を作る (builder 既定の全 0 PSQT では寄与が
/// ゼロになり、PSQT forward を省略しても bit 一致が成立してしまうため)。
fn create_layerstack_trainer_custom_psqt(
    context: &std::sync::Arc<CudaContext>,
    native: bool,
    options: LayerStackTestOptions,
    psqt_init: &[f32],
    forward_only: bool,
) -> Result<LayerStackGpuTrainer, Box<dyn std::error::Error>> {
    let constructor = if forward_only {
        LayerStackGpuTrainer::new_forward_only
    } else {
        LayerStackGpuTrainer::new
    };
    let operation = || {
        constructor(
            context,
            SMOKE_BATCH,
            options.ft_out,
            options.l1_out,
            options.l2_out,
            nnue_format::LayerStackHead::SplitSkip,
            options.num_buckets,
            options.bucket_mode,
            options.precision,
            options.feature_set,
            options.optimizer,
            OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
            options.norm_loss_factor,
            Some(psqt_init),
            &LayerStackInit::default_uniform(),
        )
    };
    #[cfg(feature = "oxide-parity")]
    return with_test_native_backend(native, operation);
    #[cfg(feature = "native")]
    {
        assert!(native, "native build cannot create a cuda-oxide trainer");
        operation()
    }
}

/// PSQT shortcut 有効構成の forward-only。非 0・非対称な PSQT weight を使い、
/// (a) forward-only が PSQT 込みの重み load 後も学習 trainer と bit 一致する
/// (b) PSQT が実際に出力へ寄与している (PSQT 無し対照と出力が異なる)
/// の両方を固定する — 全 0 PSQT では (a) が PSQT forward の省略を検出できない。
#[test]
fn forward_only_matches_with_nonzero_psqt_and_psqt_contributes()
-> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let mut options = LayerStackTestOptions::standard();
    options.psqt = true;
    let n = options.feature_set.ft_in() * options.num_buckets;
    let psqt_init: Vec<f32> = (0..n).map(|i| ((i % 97) as f32 - 48.0) * 1.0e-3).collect();

    let mut control =
        create_layerstack_trainer_custom_psqt(&context, true, options, &psqt_init, false)?;
    // forward-only は全 0 PSQT で構築し、control の重み (非 0 psqt_w 込み) を
    // load して比較する — forward-only 側の PSQT weight load 分岐を通す。
    let zeros = vec![0.0_f32; n];
    let mut forward_only =
        create_layerstack_trainer_custom_psqt(&context, true, options, &zeros, true)?;
    let weights = control.to_layerstack_weights()?;
    forward_only.load_layerstack_weights(&weights)?;
    forward_only.sync_ft_forward_weights()?;

    let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
    for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
        *bucket = (row % options.num_buckets) as i32;
    }
    batch.score.fill(90.0);
    batch.wdl.fill(0.55);
    let control_out = control.validate(&batch.as_ref(), 0.5, SMOKE_LOSS_WRM)?;
    let forward_out = forward_only.validate(&batch.as_ref(), 0.5, SMOKE_LOSS_WRM)?;
    assert_eq!(forward_out.loss.to_bits(), control_out.loss.to_bits());
    for (i, (f, c)) in forward_out
        .net_output
        .iter()
        .zip(control_out.net_output.iter())
        .enumerate()
    {
        assert_eq!(f.to_bits(), c.to_bits(), "net_output[{i}]");
    }

    // PSQT が実際に出力へ寄与している: PSQT 無し (他の重みは同一の決定論 init)
    // の対照と出力が異なる。
    let mut no_psqt_options = options;
    no_psqt_options.psqt = false;
    let mut no_psqt = create_layerstack_trainer_with_options(&context, true, no_psqt_options)?;
    let no_psqt_out = no_psqt.validate(&batch.as_ref(), 0.5, SMOKE_LOSS_WRM)?;
    assert_outputs_differ(
        &control_out.net_output,
        &no_psqt_out.net_output,
        "the PSQT shortcut",
    );
    Ok(())
}

/// stack-shared-delta 有効構成の forward-only。shared term の master と forward が
/// 読む folded は実長のまま確保され、両 trainer に同じ shared 値を入れると
/// validate が bit 一致する。
#[test]
fn forward_only_matches_with_stack_shared_delta() -> Result<(), Box<dyn std::error::Error>> {
    let options = LayerStackTestOptions::standard();
    let baseline_out = assert_forward_only_validate_matches(options, &mut |_| Ok(()))?;
    let l2_in = (options.l1_out - 1) * 2;
    let l2_shared = vec![0.25_f32; options.l2_out * l2_in];
    let l2_b_shared = vec![-0.5_f32; options.l2_out];
    let l3_shared = vec![0.75_f32; options.l2_out];
    let l3_b_shared = vec![-1.0_f32];
    let shared_out = assert_forward_only_validate_matches(options, &mut |trainer| {
        trainer.enable_stack_shared_delta()?;
        trainer.set_stack_shared_delta_for_test(&l2_shared, &l2_b_shared, &l3_shared, &l3_b_shared)
    })?;
    // 非 0 の shared term が実際に fold されて出力へ寄与している。
    assert_outputs_differ(&shared_out, &baseline_out, "the stack-shared delta");
    Ok(())
}

#[test]
fn native_validation_matches_with_partial_batch() -> Result<(), Box<dyn std::error::Error>> {
    use nnue_train::{
        dataloader::Batch,
        trainer::{TILED_BATCH_ALIGNMENT, TrainerBackend},
    };

    fn compare(
        trainer: &mut impl TrainerBackend,
        feature_set: shogi_features::FeatureSetSpec,
        loss: LossKind,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let tile = TILED_BATCH_ALIGNMENT;
        let full = 2 * tile;
        let total = 3 * tile;
        let synthetic = BatchData::smoke_dummy(total, feature_set);
        let make_batch = |rows: std::ops::Range<usize>, capacity| {
            let mut batch = Batch::with_capacity(capacity, feature_set);
            batch.n_positions = rows.len();
            let indices = rows.start * batch.max_active..rows.end * batch.max_active;
            batch.stm_indices[..indices.len()]
                .copy_from_slice(&synthetic.stm_indices[indices.clone()]);
            batch.nstm_indices[..indices.len()].copy_from_slice(&synthetic.nstm_indices[indices]);
            batch.nnz[..rows.len()].copy_from_slice(&synthetic.nnz[rows.clone()]);
            // Compact partial Threat expects piece indices before Threat indices.
            for row in batch.stm_indices[..rows.len() * batch.max_active]
                .chunks_exact_mut(batch.max_active)
                .chain(
                    batch.nstm_indices[..rows.len() * batch.max_active]
                        .chunks_exact_mut(batch.max_active),
                )
            {
                row.sort_unstable();
            }
            let buckets: Vec<i32> = rows.clone().map(|row| (row % 2) as i32).collect();
            for (i, row) in rows.enumerate() {
                batch.score[i] = row as f32 * 24.0 - 300.0;
                batch.wdl[i] = (row % 3) as f32 * 0.5;
            }
            (batch, buckets)
        };

        let (batch, buckets) = make_batch(0..total, total);
        let whole = trainer.validate_step(&batch, &buckets, 0.5, loss)?;
        let (batch, buckets) = make_batch(0..full, full);
        let first = trainer.validate_step(&batch, &buckets, 0.5, loss)?;
        let (batch, buckets) = make_batch(full..total, full);
        let last = trainer.validate_step(&batch, &buckets, 0.5, loss)?;

        assert_eq!(whole.net_output.len(), total);
        assert_eq!(first.net_output.len(), full);
        assert_eq!(last.net_output.len(), tile);
        for (expected, actual) in whole
            .net_output
            .iter()
            .zip(first.net_output.iter().chain(&last.net_output))
        {
            assert!(
                (expected - actual).abs() <= 1.0e-6 + 1.0e-5 * expected.abs(),
                "net output: {expected} vs {actual}"
            );
        }
        let split_weight = first.weight_sum + last.weight_sum;
        if loss.wrm_extended() {
            assert!(whole.weight_sum > total as f64);
            assert!(last.weight_sum / tile as f64 > first.weight_sum / full as f64);
        } else {
            assert_eq!(whole.weight_sum, total as f64);
        }
        assert!((whole.weight_sum - split_weight).abs() <= f64::EPSILON * whole.weight_sum);
        let whole_loss = whole.weighted_loss_sum / whole.weight_sum;
        let split_loss = (first.weighted_loss_sum + last.weighted_loss_sum) / split_weight;
        assert!(whole_loss > 0.0);
        assert!(
            (whole_loss - split_loss).abs() <= NATIVE_PARITY_TOLERANCE * whole_loss,
            "loss: {whole_loss} vs {split_loss}"
        );
        Ok(())
    }

    let context = test_cuda_context()?;
    let total = 3 * TILED_BATCH_ALIGNMENT;
    let weighted_loss = LossKind::Wrm {
        nnue2score: 600.0,
        in_scaling: 340.0,
        in_offset: 270.0,
        target_offset: 270.0,
        target_scaling: 380.0,
        pow_exp: 2.5,
        qp_asymmetry: 0.2,
        weight_boost_w1: 1.5,
        weight_boost_w2: 0.75,
    };
    let options = LayerStackTestOptions::standard();
    let mut layerstack = create_layerstack_trainer_with_batch(&context, true, options, total)?;
    compare(&mut layerstack, options.feature_set, SMOKE_LOSS_WRM)?;
    compare(&mut layerstack, options.feature_set, weighted_loss)?;
    #[cfg(feature = "native")]
    {
        layerstack.configure_qat(Some(crate::qat::QatMode::Dense))?;
        compare(&mut layerstack, options.feature_set, SMOKE_LOSS_WRM)?;

        let options = LayerStackTestOptions {
            feature_set: FeatureSet::HalfKaHmMerged
                .spec()
                .with_threat_profile(ThreatProfile::CrossSide)
                .with_threat_width(32),
            precision: PrecisionFlags {
                ft_fp16: true,
                ft_fp16_out: true,
                tf32: true,
                ..PrecisionFlags::default()
            },
            ..options
        };
        let mut trainer = create_layerstack_trainer_with_batch(&context, true, options, total)?;
        compare(&mut trainer, options.feature_set, weighted_loss)?;
    }
    let id = standard_id();
    let mut simple = create_trainer(&context, id, true, total)?;
    compare(&mut simple, id.feature_set, SMOKE_LOSS_WRM)?;
    compare(&mut simple, id.feature_set, weighted_loss)
}

/// rescore driver の end-to-end。forward-only trainer + 実 PSV fixture で:
/// sidecar の行数・値 (validate_step の forward と bit 整合する i16 変換)・
/// `.done` / `.meta.json`・決定論・完了 skip・件数 resume の bit 一致・
/// fingerprint (score_scale) 変更での再生成、を一括で固定する。
#[test]
fn rescore_driver_end_to_end() -> Result<(), Box<dyn std::error::Error>> {
    use nnue_train::rescore::{OrderedPsvLoader, done_marker_path, in_progress_marker_path};
    use nnue_train::trainer::TrainerBackend;

    let context = test_cuda_context()?;
    let options = LayerStackTestOptions::standard();
    let mut trainer = create_layerstack_trainer_forward_only(&context, true, options)?;

    // 300 records の入力 (chunk = SMOKE_BATCH = 16 → 満杯 18 chunk + 端数 12 の
    // padding 経路も通る。trainer の workspace 容量が SMOKE_BATCH のため)。
    let sample = {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("bins/nnue_train has a parent dir")
            .parent()
            .expect("repository root")
            .join("crates/shogi-format/tests/data/sample.psv");
        std::fs::read(path).expect("read sample.psv fixture")
    };
    let base = std::env::temp_dir().join(format!("tatara-rescore-driver-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base)?;
    let input = base.join("in.psv");
    let mut input_bytes = Vec::new();
    for _ in 0..3 {
        input_bytes.extend_from_slice(&sample);
    }
    std::fs::write(&input, &input_bytes)?;
    // net の identity は fingerprint の同一性にだけ使われる (重みは trainer に
    // ロード済み)。--init-from と同じく「読んだ byte 列」から固定する。
    let net = base.join("net.bin");
    let net_bytes = b"fingerprint identity stand-in".to_vec();
    std::fs::write(&net, &net_bytes)?;

    // 未学習の test net は |net_output| が微小 (1e-4 級) のため、production 級の
    // scale (数百〜千) では全ラベルが 0 に丸まり、値の比較が縮退する。テストでは
    // 非 0 ラベルが出る大きさまで scale を上げる。
    let score_scale = 2.0e6_f32;
    let score_clip = 10_000_i16;
    fn make_cfg<'a>(
        input: &'a std::path::Path,
        net: &'a std::path::Path,
        net_bytes: &[u8],
        output_dir: &'a std::path::Path,
        scale: f32,
        score_clip: i16,
        options: LayerStackTestOptions,
    ) -> crate::rescore_driver::RescoreConfig<'a> {
        crate::rescore_driver::RescoreConfig {
            input,
            output_dir,
            score_scale: scale,
            score_clip,
            batch_size: SMOKE_BATCH,
            feature_set: options.feature_set,
            bucket_mode: options.bucket_mode,
            num_buckets: options.num_buckets,
            net: crate::rescore_driver::LoadedArtifact::from_loaded_bytes(net, net_bytes)
                .expect("net identity"),
            weights_source: "init-from-bin",
            arch: crate::training::layerstack_architecture(
                options.ft_out,
                options.l1_out,
                options.l2_out,
                options.num_buckets,
                nnue_format::LayerStackHead::SplitSkip,
            ),
            threat_profile: "off".to_string(),
            effect_bucket: "off".to_string(),
            ft_factorize: "off",
            psqt: false,
            stack_shared_delta: false,
            progress_coeff: None,
            qat_forward: None,
        }
    }

    let dir_a = base.join("a");
    crate::rescore_driver::run_rescore(
        &mut trainer,
        &make_cfg(
            &input,
            &net,
            &net_bytes,
            &dir_a,
            score_scale,
            score_clip,
            options,
        ),
    )?;
    let sidecar_a = dir_a.join("in.psv.scores.i16");
    let bytes_a = std::fs::read(&sidecar_a)?;
    assert_eq!(bytes_a.len(), 300 * 2, "one i16 per input record");
    assert!(
        bytes_a.iter().any(|&byte| byte != 0),
        "labels are all zero; the scale-change contrast below would be vacuous"
    );
    assert!(done_marker_path(&sidecar_a).exists());
    assert!(!in_progress_marker_path(&sidecar_a).exists());
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
        dir_a.join("in.psv.scores.i16.meta.json"),
    )?)?;
    assert_eq!(meta["label_kind"], serde_json::json!("fp32_dequantised"));
    assert_eq!(meta["input_records"], serde_json::json!("300"));
    assert!(meta["net_sha256"].as_str().is_some_and(|s| s.len() == 64));
    assert!(meta["git_commit"].as_str().is_some_and(|s| !s.is_empty()));
    assert_eq!(meta["threat_profile"], serde_json::json!("off"));
    assert_eq!(meta["ft_factorize"], serde_json::json!("off"));

    // 期待値: 同じ chunk 列を validate_step (loss 込み forward) に通した
    // net_output から同式で変換した i16 列。forward_step が loss 手前まで同一の
    // forward であることも同時に固定する。
    let mut expected = Vec::with_capacity(300 * 2);
    let mut reference_loader = OrderedPsvLoader::spawn(
        &input,
        SMOKE_BATCH,
        16,
        2,
        options.bucket_mode,
        options.num_buckets,
        options.feature_set,
        0,
    )?;
    while let Some(chunk) = reference_loader.next_chunk()? {
        let out = TrainerBackend::validate_step(
            &mut trainer,
            &chunk.batch,
            &chunk.buckets,
            0.0,
            SMOKE_LOSS_WRM,
        )?;
        for &value in &out.net_output[..chunk.n_real] {
            let cp = (value * score_scale)
                .round()
                .clamp(-f32::from(score_clip), f32::from(score_clip));
            expected.extend_from_slice(&(cp as i16).to_le_bytes());
        }
        reference_loader.recycle(chunk);
    }
    assert_eq!(bytes_a, expected, "sidecar must match the validate forward");

    // 決定論: 別 dir への 2 回目が bit 一致。
    let dir_b = base.join("b");
    crate::rescore_driver::run_rescore(
        &mut trainer,
        &make_cfg(
            &input,
            &net,
            &net_bytes,
            &dir_b,
            score_scale,
            score_clip,
            options,
        ),
    )?;
    let sidecar_b = dir_b.join("in.psv.scores.i16");
    assert_eq!(std::fs::read(&sidecar_b)?, bytes_a);

    // 完了 skip: 同 dir 再実行で sidecar が変化しない。
    crate::rescore_driver::run_rescore(
        &mut trainer,
        &make_cfg(
            &input,
            &net,
            &net_bytes,
            &dir_a,
            score_scale,
            score_clip,
            options,
        ),
    )?;
    assert_eq!(std::fs::read(&sidecar_a)?, bytes_a);

    // 件数 resume: `.done` の fingerprint text を in-progress に移し、sidecar を
    // 100 records に切り詰めてから再実行 → 一気通貫と bit 一致で `.done` 復帰。
    let fingerprint_text = std::fs::read_to_string(done_marker_path(&sidecar_a))?;
    std::fs::write(in_progress_marker_path(&sidecar_a), &fingerprint_text)?;
    std::fs::remove_file(done_marker_path(&sidecar_a))?;
    std::fs::File::options()
        .write(true)
        .open(&sidecar_a)?
        .set_len(100 * 2)?;
    crate::rescore_driver::run_rescore(
        &mut trainer,
        &make_cfg(
            &input,
            &net,
            &net_bytes,
            &dir_a,
            score_scale,
            score_clip,
            options,
        ),
    )?;
    assert_eq!(std::fs::read(&sidecar_a)?, bytes_a);
    assert!(done_marker_path(&sidecar_a).exists());
    assert!(!in_progress_marker_path(&sidecar_a).exists());

    // fingerprint 変更 (score_scale): 既存 sidecar は再生成され、値が変わる。
    crate::rescore_driver::run_rescore(
        &mut trainer,
        &make_cfg(&input, &net, &net_bytes, &dir_a, 1.0e6, score_clip, options),
    )?;
    let bytes_rescaled = std::fs::read(&sidecar_a)?;
    assert_eq!(bytes_rescaled.len(), 300 * 2);
    assert_ne!(
        bytes_rescaled, bytes_a,
        "a different score scale must change the labels"
    );

    #[cfg(feature = "native")]
    {
        use crate::qat::QatMode;
        use nnue_format::layerstack_weights::FtQa;

        trainer.configure_qat(Some(QatMode::Dense))?;
        trainer.qat_warmup_steps = Some(3);
        trainer.ft_weight_qat_start_sb = Some(2);
        trainer.ft_qa = FtQa::Qa255;
        let mut loader = OrderedPsvLoader::spawn(
            &input,
            SMOKE_BATCH,
            16,
            2,
            options.bucket_mode,
            options.num_buckets,
            options.feature_set,
            0,
        )?;
        let chunk = loader.next_chunk()?.expect("PSV fixture has a batch");
        let assert_forward_bits = |diagnostic: &[f32], validation: &[f32]| {
            assert_eq!(diagnostic.len(), validation.len());
            for (actual, expected) in diagnostic.iter().zip(validation) {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        };
        for (superbatch, updates, dense_active, ft_active) in [
            (1, 1, false, false),
            (2, 2, false, true),
            (2, 3, true, true),
        ] {
            trainer.set_step_count_for_test(updates);
            trainer.begin_superbatch(superbatch)?;
            let qat_state = trainer.rescore_qat_state();
            assert_eq!(qat_state.dense_active, dense_active);
            assert_eq!(qat_state.ft_weight_qat_active, ft_active);
            let validation =
                trainer.validate_step(&chunk.batch, &chunk.buckets, 0.0, SMOKE_LOSS_WRM)?;
            let diagnostic = trainer.forward_step(&chunk.batch, &chunk.buckets)?;
            assert_forward_bits(&diagnostic, &validation.net_output);
        }

        let mut control = create_layerstack_trainer_with_options(&context, true, options)?;
        control.configure_qat(Some(QatMode::Dense))?;
        control.qat_warmup_steps = Some(3);
        control.ft_weight_qat_start_sb = Some(3);
        control.ft_qa = FtQa::Qa255;
        control.set_step_count_for_test(3);
        control.begin_superbatch(2)?;
        let validation =
            control.validate_step(&chunk.batch, &chunk.buckets, 0.0, SMOKE_LOSS_WRM)?;
        let checkpoint = base.join("qat-forward.ckpt");
        control.save_raw_checkpoint(
            &checkpoint,
            2,
            &nnue_train::trainer::CheckpointProducer::run_id_only("rescore-qat-forward"),
            None,
        )?;
        drop(control);

        let mut resumed = create_layerstack_trainer_forward_only(&context, true, options)?;
        resumed.ft_qa = FtQa::Qa255;
        let (saved_sb, _, _) = resumed.load_raw_checkpoint(&checkpoint, false)?;
        assert_eq!(saved_sb, 2);
        resumed.configure_qat(None)?;
        resumed.ft_weight_qat_start_sb = Some(3);
        resumed.sync_ft_forward_weights()?;
        resumed.begin_superbatch(saved_sb)?;
        let state = resumed.rescore_qat_state();
        assert_eq!(state.mode, QatMode::Dense);
        assert_eq!(state.completed_updates, 3);
        assert_eq!(state.warmup_steps, Some(3));
        assert!(state.dense_active);
        assert!(!state.ft_weight_qat_active);
        let diagnostic = resumed.forward_step(&chunk.batch, &chunk.buckets)?;
        assert_forward_bits(&diagnostic, &validation.net_output);

        resumed.ft_weight_qat_start_sb = None;
        resumed.enable_ft_weight_qat()?;
        resumed.sync_ft_forward_weights()?;
        resumed.set_step_count_for_test(0);
        resumed.begin_superbatch(1)?;
        let state = resumed.rescore_qat_state();
        assert!(!state.dense_active);
        assert!(state.ft_weight_qat_active);
        let validation =
            resumed.validate_step(&chunk.batch, &chunk.buckets, 0.0, SMOKE_LOSS_WRM)?;
        let diagnostic = resumed.forward_step(&chunk.batch, &chunk.buckets)?;
        assert_forward_bits(&diagnostic, &validation.net_output);
    }

    let _ = std::fs::remove_dir_all(&base);
    Ok(())
}

#[test]
fn stack_shared_delta_fold_and_folded_export() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let mut trainer = create_layerstack_trainer(&context, true)?;
    let mut bucketed = trainer.to_layerstack_weights()?;
    for (i, value) in bucketed.l2_w.iter_mut().enumerate() {
        *value = i as f32 * 0.01;
    }
    for (i, value) in bucketed.l2_b.iter_mut().enumerate() {
        *value = i as f32 * -0.02;
    }
    for (i, value) in bucketed.l3_w.iter_mut().enumerate() {
        *value = i as f32 * 0.03;
    }
    for (i, value) in bucketed.l3_b.iter_mut().enumerate() {
        *value = i as f32 * -0.04;
    }
    trainer.load_layerstack_weights(&bucketed)?;
    trainer.enable_stack_shared_delta()?;

    let l2_group_len = bucketed.l2_w.len() / bucketed.num_buckets;
    let l2_bias_len = bucketed.l2_b.len() / bucketed.num_buckets;
    let l3_group_len = bucketed.l3_w.len() / bucketed.num_buckets;
    let l2_shared = vec![0.25; l2_group_len];
    let l2_b_shared = vec![-0.5; l2_bias_len];
    let l3_shared = vec![0.75; l3_group_len];
    let l3_b_shared = vec![-1.0];
    trainer.set_stack_shared_delta_for_test(&l2_shared, &l2_b_shared, &l3_shared, &l3_b_shared)?;

    let raw = trainer.raw_checkpoint_state_to_host()?;
    assert_eq!(raw.1.len(), 14);
    assert_eq!(raw.1[10].0, "l2_shared_weight");
    assert_eq!(raw.1[13].0, "l3_shared_bias");

    let folded = trainer.to_layerstack_weights()?;
    for bucket in 0..bucketed.num_buckets {
        for (i, shared_value) in l2_shared.iter().enumerate() {
            let index = bucket * l2_group_len + i;
            assert_eq!(folded.l2_w[index], bucketed.l2_w[index] + shared_value);
        }
        for (i, shared_value) in l2_b_shared.iter().enumerate() {
            let index = bucket * l2_bias_len + i;
            assert_eq!(folded.l2_b[index], bucketed.l2_b[index] + shared_value);
        }
        for (i, shared_value) in l3_shared.iter().enumerate() {
            let index = bucket * l3_group_len + i;
            assert_eq!(folded.l3_w[index], bucketed.l3_w[index] + shared_value);
        }
        assert_eq!(folded.l3_b[bucket], bucketed.l3_b[bucket] + l3_b_shared[0]);
    }
    Ok(())
}

#[test]
fn stack_shared_delta_reduce_grad_sums_bucket_axis() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let mut trainer = create_layerstack_trainer(&context, true)?;
    trainer.enable_stack_shared_delta()?;
    let weights = trainer.to_layerstack_weights()?;
    let group_len = weights.l2_w.len() / weights.num_buckets;
    let bucketed_grad: Vec<f32> = (0..weights.l2_w.len())
        .map(|i| (i / group_len) as f32 * 10.0 + (i % group_len) as f32 * 0.001)
        .collect();
    let shared_grad = trainer.reduce_l2_weight_grad_for_test(&bucketed_grad)?;
    for (i, actual) in shared_grad.iter().enumerate() {
        let expected: f32 = (0..weights.num_buckets)
            .map(|bucket| bucketed_grad[bucket * group_len + i])
            .sum();
        assert_eq!(*actual, expected, "gradient cell {i}");
    }
    Ok(())
}

#[test]
fn stack_shared_delta_step_zero_forward_matches_control() -> Result<(), Box<dyn std::error::Error>>
{
    let context = test_cuda_context()?;
    let mut control = create_layerstack_trainer(&context, true)?;
    let initial = control.to_layerstack_weights()?;
    let mut shared = create_layerstack_trainer(&context, true)?;
    shared.load_layerstack_weights(&initial)?;
    shared.enable_stack_shared_delta()?;
    let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, FeatureSet::HalfKp.spec());
    for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
        *bucket = (row % initial.num_buckets) as i32;
    }
    let control_loss = control.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?.loss;
    let shared_loss = shared.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?.loss;
    assert_eq!(shared_loss.to_bits(), control_loss.to_bits());
    Ok(())
}

#[test]
fn standard_layerstack_runs_one_native_training_step() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let mut trainer = create_layerstack_trainer(&context, true)?;
    let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, FeatureSet::HalfKp.spec());
    for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
        *bucket = (row % 2) as i32;
    }
    batch.score.fill(200.0);
    batch.wdl.fill(0.8);
    let _ = trainer.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
    let loss = trainer.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?.loss;
    assert!(
        loss.is_finite(),
        "native LayerStack loss is not finite: {loss}"
    );
    trainer.assert_all_weights_finite()?;
    let state = trainer.raw_checkpoint_state_to_host()?;
    let mut fingerprint = 0xcbf29ce484222325_u64;
    fingerprint ^= state.0;
    fingerprint = fingerprint.wrapping_mul(0x100000001b3);
    for (_, group) in &state.1 {
        for value in group
            .0
            .iter()
            .chain(&group.1)
            .chain(&group.2)
            .chain(&group.3)
        {
            let quantized = (f64::from(*value) * 1.0e6).round() as i64;
            fingerprint ^= quantized as u64;
            fingerprint = fingerprint.wrapping_mul(0x100000001b3);
        }
    }
    eprintln!(
        "[native-layerstack-host-parity] loss_bits={:016x}, state_fingerprint_1e6={fingerprint:016x}",
        loss.to_bits()
    );
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn precision_diagnostic_training_on_off_equivalence() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    for enabled in [false, true] {
        for factorize in [false, true] {
            for half in [false, true] {
                let mut options = LayerStackTestOptions::standard();
                if factorize {
                    options.feature_set = options.feature_set.with_ft_factorize();
                }
                options.precision = PrecisionFlags {
                    tf32: true,
                    ft_fp16: true,
                    ft_fp16_out: true,
                    fp16_opt_state: half,
                    ft_state_host: false,
                };
                options.norm_loss_factor = Some(1.0e-4);
                let mut control =
                    create_layerstack_trainer_with_batch(&context, true, options, 16)?;
                let mut observed =
                    create_layerstack_trainer_with_batch(&context, true, options, 16)?;
                if enabled {
                    observed.configure_precision_diagnostic(&context, vec![1, 6], 64, 20260913)?;
                }
                let mut batch = BatchData::smoke_dummy(16, options.feature_set);
                batch.score.fill(200.0);
                for step in 1..=7 {
                    let a = control.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
                    let b = observed.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
                    assert!(
                        (a - b).abs() <= 1.0e-9 + NATIVE_PARITY_TOLERANCE * a.abs().max(b.abs()),
                        "step={step}"
                    );
                }
                let a = control.raw_checkpoint_state_to_host()?;
                let b = observed.raw_checkpoint_state_to_host()?;
                assert_eq!(a.0, b.0);
                for ((name, a), (_, b)) in a.1.iter().zip(&b.1) {
                    for (field, (a, b)) in [&a.0, &a.1, &a.2, &a.3]
                        .into_iter()
                        .zip([&b.0, &b.1, &b.2, &b.3])
                        .enumerate()
                    {
                        assert_eq!(a.len(), b.len());
                        let mismatches = a
                            .iter()
                            .zip(b)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                        if mismatches > 0 {
                            eprintln!(
                                "[precision-equivalence] enabled={enabled} half={half} factorize={factorize} group={name} field={field} differing_bits={mismatches}"
                            );
                        }
                        let abs_tolerance = match field {
                            1 => NATIVE_FIRST_MOMENT_ABS_TOLERANCE,
                            2 => NATIVE_SECOND_MOMENT_ABS_TOLERANCE,
                            _ => NATIVE_WEIGHT_ABS_TOLERANCE,
                        };
                        // Independent backward passes use atomic sums; exact optimizer parity
                        // is tested separately with identical synthetic gradient buffers.
                        assert!(
                            a.iter().zip(b).all(|(a, b)| (a - b).abs()
                                <= abs_tolerance
                                    + NATIVE_PARITY_TOLERANCE as f32 * a.abs().max(b.abs())),
                            "{name}, half={half}, factorize={factorize}"
                        );
                    }
                }
                let a = control.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?;
                let b = observed.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?;
                assert_eq!(a.net_output.len(), b.net_output.len());
                assert!(
                    a.net_output
                        .iter()
                        .zip(&b.net_output)
                        .all(|(a, b)| (a - b).abs()
                            <= NATIVE_WEIGHT_ABS_TOLERANCE
                                + NATIVE_PARITY_TOLERANCE as f32 * a.abs().max(b.abs()))
                );
            }
        }
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn ft_state_host_training_matches_device_state() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    for (ft_fp16, half) in [(false, false), (true, false), (true, true)] {
        let mut options = LayerStackTestOptions::standard();
        options.precision.ft_fp16 = ft_fp16;
        options.precision.fp16_opt_state = half;
        let mut control = create_layerstack_trainer_with_options(&context, true, options)?;
        options.precision.ft_state_host = true;
        let mut host = create_layerstack_trainer_with_options(&context, true, options)?;
        assert!(!control.ft_state_mapped());
        assert!(host.ft_state_mapped());
        let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
        for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
            *bucket = (row % 2) as i32;
        }
        batch.score.fill(120.0);
        for step in 1..=3 {
            let a = control.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
            let b = host.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
            assert!(
                (a - b).abs() <= 1.0e-9 + NATIVE_PARITY_TOLERANCE * a.abs().max(b.abs()),
                "ft_fp16={ft_fp16}, half={half}, step={step}"
            );
        }
        let a = control.raw_checkpoint_state_to_host()?;
        let b = host.raw_checkpoint_state_to_host()?;
        assert_eq!(a.0, b.0);
        for ((name, a), (_, b)) in a.1.iter().zip(&b.1) {
            for (field, (a, b)) in [&a.0, &a.1, &a.2, &a.3]
                .into_iter()
                .zip([&b.0, &b.1, &b.2, &b.3])
                .enumerate()
            {
                assert_eq!(a.len(), b.len());
                let abs_tolerance = match field {
                    1 => NATIVE_FIRST_MOMENT_ABS_TOLERANCE,
                    2 => NATIVE_SECOND_MOMENT_ABS_TOLERANCE,
                    _ => NATIVE_WEIGHT_ABS_TOLERANCE,
                };
                assert!(
                    a.iter().zip(b).all(|(a, b)| (a - b).abs()
                        <= abs_tolerance + NATIVE_PARITY_TOLERANCE as f32 * a.abs().max(b.abs())),
                    "{name} field={field}, ft_fp16={ft_fp16}, half={half}"
                );
            }
        }
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn ft_state_host_raw_checkpoint_resumes_bit_identically() -> Result<(), Box<dyn std::error::Error>>
{
    let context = test_cuda_context()?;
    let mut options = LayerStackTestOptions::standard();
    options.precision.ft_state_host = true;
    let mut source = create_layerstack_trainer_with_options(&context, true, options)?;
    let batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
    for _ in 0..2 {
        let _ = source.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
    }
    let expected = source.raw_checkpoint_state_to_host()?;
    let path = std::env::temp_dir().join(format!(
        "tatara-ft-state-host-resume-{}.ckpt",
        std::process::id()
    ));
    let result = (|| -> Result<(), Box<dyn std::error::Error>> {
        source.save_raw_checkpoint(
            &path,
            2,
            &nnue_train::trainer::CheckpointProducer::run_id_only("ft-state-host"),
            None,
        )?;
        for ft_state_host in [false, true] {
            options.precision.ft_state_host = ft_state_host;
            let mut trainer = create_layerstack_trainer_with_options(&context, true, options)?;
            trainer.load_raw_checkpoint(&path, false)?;
            assert_eq!(trainer.ft_state_mapped(), ft_state_host);
            let loaded = trainer.raw_checkpoint_state_to_host()?;
            assert_eq!(loaded.0, expected.0);
            for ((name, a), (_, b)) in expected.1.iter().zip(&loaded.1) {
                for (a, b) in [&a.0, &a.1, &a.2, &a.3]
                    .into_iter()
                    .zip([&b.0, &b.1, &b.2, &b.3])
                {
                    assert!(
                        a.iter()
                            .map(|x| x.to_bits())
                            .eq(b.iter().map(|x| x.to_bits())),
                        "{name}, ft_state_host={ft_state_host}"
                    );
                }
            }
        }
        Ok(())
    })();
    let _ = std::fs::remove_file(&path);
    result
}

#[test]
#[cfg(feature = "oxide-parity")]
fn standard_layerstack_native_matches_cuda_oxide_after_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    assert_layerstack_native_matches_cuda_oxide(
        LayerStackTestOptions::standard(),
        SMOKE_LOSS_WRM,
        1,
    )
}

#[test]
#[cfg(feature = "oxide-parity")]
fn skewed_bucket_layerstack_native_matches_cuda_oxide() -> Result<(), Box<dyn std::error::Error>> {
    for num_buckets in [1, 2, 8, 9, 16, 32, shogi_features::MAX_LAYERSTACK_BUCKETS] {
        let options = LayerStackTestOptions {
            num_buckets,
            ..LayerStackTestOptions::standard()
        };
        let mut batch = BatchData::smoke_dummy(96, options.feature_set);
        // Populate the first and last buckets unevenly, leaving interior buckets empty.
        for bucket in batch.bucket_idx.iter_mut().step_by(16) {
            *bucket = (num_buckets - 1) as i32;
        }
        batch.score.fill(200.0);
        batch.wdl.fill(0.8);
        assert_layerstack_batch_native_matches_cuda_oxide(
            options,
            SMOKE_LOSS_WRM,
            1,
            &batch.as_ref(),
        )?;
    }
    Ok(())
}

#[test]
#[cfg(feature = "oxide-parity")]
fn wide_bucket_spec_layerstack_native_matches_cuda_oxide() -> Result<(), Box<dyn std::error::Error>>
{
    for routing in [
        "ownking:2/3/7+oppking:2/3/7",
        "handmajor4+ownking:2/3/4/5/6/7/8",
        "handmajor4+ownking:2/3/7+oppking:2/3/7",
    ] {
        let spec: shogi_features::BucketSpec = routing.parse()?;
        assert_layerstack_native_matches_cuda_oxide_with_batch(
            LayerStackTestOptions {
                num_buckets: spec.num_buckets(),
                bucket_mode: BucketMode::Spec(spec),
                psqt: true,
                ..LayerStackTestOptions::standard()
            },
            SMOKE_LOSS_WRM,
            1,
            96,
        )?;
    }
    Ok(())
}

#[test]
#[cfg(feature = "oxide-parity")]
fn large_batch_multistep_layerstack_native_matches_cuda_oxide()
-> Result<(), Box<dyn std::error::Error>> {
    assert_layerstack_native_matches_cuda_oxide_with_batch(
        LayerStackTestOptions {
            num_buckets: 9,
            ..LayerStackTestOptions::standard()
        },
        SMOKE_LOSS_WRM,
        3,
        16_384,
    )
}

#[test]
#[cfg(feature = "oxide-parity")]
fn large_batch_multistep_all_optim_layerstack_native_matches_cuda_oxide()
-> Result<(), Box<dyn std::error::Error>> {
    assert_layerstack_native_matches_cuda_oxide_with_batch(
        LayerStackTestOptions {
            num_buckets: 9,
            precision: PrecisionFlags {
                tf32: true,
                ft_fp16: true,
                ft_fp16_out: true,
                fp16_opt_state: true,
                ft_state_host: false,
            },
            ..LayerStackTestOptions::standard()
        },
        SMOKE_LOSS_WRM,
        3,
        16_384,
    )
}

#[test]
#[cfg(feature = "oxide-parity")]
fn complete_layerstack_native_configuration_matrix_matches_cuda_oxide()
-> Result<(), Box<dyn std::error::Error>> {
    for (name, options, loss) in layerstack_configuration_matrix() {
        eprintln!("[native-parity] LayerStack configuration: {name}");
        assert_layerstack_native_matches_cuda_oxide(options, loss, 1)?;
    }
    Ok(())
}

#[test]
fn complete_layerstack_native_configuration_matrix_runs_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context_reserving_gib(2)?;
    for (name, options, loss) in layerstack_configuration_matrix() {
        eprintln!("[native-host] LayerStack configuration: {name}");
        let mut trainer = create_layerstack_trainer_with_options(&context, true, options)?;
        let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
        for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
            *bucket = (row % options.num_buckets) as i32;
        }
        batch.score.fill(200.0);
        batch.wdl.fill(0.8);
        let _ = trainer.step(&batch.as_ref(), 1.0e-3, 0.0, loss)?;
        let validation = trainer.validate(&batch.as_ref(), 0.0, loss)?;
        assert!(validation.loss.is_finite());
        trainer.assert_all_weights_finite()?;
    }
    Ok(())
}

#[test]
fn three_axis_spec_routes_decoded_positions_through_a_training_step()
-> Result<(), Box<dyn std::error::Error>> {
    use nnue_train::dataloader::Batch;
    use shogi_format::{
        ShogiBoard,
        types::{Color, Piece, PieceType, Square},
    };

    let spec: shogi_features::BucketSpec = "handmajor4+ownking:2/3/7+oppking:2/3/7".parse()?;
    let options = LayerStackTestOptions {
        num_buckets: spec.num_buckets(),
        bucket_mode: BucketMode::Spec(spec),
        psqt: true,
        ..LayerStackTestOptions::standard()
    };
    let mut batch = Batch::with_capacity(64, options.feature_set);
    let mut buckets = Vec::with_capacity(64);
    for major in 0..4 {
        for own in [1, 2, 3, 7] {
            for opp in [1, 2, 3, 7] {
                let mut board = ShogiBoard {
                    black_king_sq: Square::new(2, 9 - own),
                    white_king_sq: Square::new(6, opp - 1),
                    score: 200,
                    result: 1,
                    ..ShogiBoard::default()
                };
                board.board[board.black_king_sq.index()] =
                    Piece::new(Color::Black, PieceType::King);
                board.board[board.white_king_sq.index()] =
                    Piece::new(Color::White, PieceType::King);
                board.black_hand.set_rook(major & 1);
                board.white_hand.set_rook(major >> 1);
                assert!(batch.push_decoded(&board)?);
                buckets.push(i32::from(
                    options
                        .bucket_mode
                        .bucket_board(&board, options.num_buckets),
                ));
            }
        }
    }
    assert!(buckets.iter().copied().eq(0..64));
    let batch = BatchData::from_batch_ref(&batch, &buckets);
    let context = test_cuda_context()?;
    let mut trainer = create_layerstack_trainer_with_batch(&context, true, options, batch.n_pos)?;
    let loss = trainer.step(&batch, 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
    assert!(loss.is_finite());
    assert!(
        trainer
            .validate(&batch, 0.0, SMOKE_LOSS_WRM)?
            .loss
            .is_finite()
    );
    trainer.assert_all_weights_finite()?;
    Ok(())
}

fn layerstack_configuration_matrix() -> Vec<(&'static str, LayerStackTestOptions, LossKind)> {
    let standard = LayerStackTestOptions::standard();
    let extended_wrm = match SMOKE_LOSS_WRM {
        LossKind::Wrm {
            nnue2score,
            in_scaling,
            in_offset,
            target_offset,
            target_scaling,
            ..
        } => LossKind::Wrm {
            nnue2score,
            in_scaling,
            in_offset,
            target_offset,
            target_scaling,
            pow_exp: 2.5,
            qp_asymmetry: 0.2,
            weight_boost_w1: 1.5,
            weight_boost_w2: 0.75,
        },
        LossKind::Sigmoid { .. } => unreachable!(),
    };
    vec![
        (
            "tf32",
            LayerStackTestOptions {
                precision: PrecisionFlags {
                    tf32: true,
                    ..PrecisionFlags::default()
                },
                ..standard
            },
            SMOKE_LOSS_WRM,
        ),
        (
            "all-fp16",
            LayerStackTestOptions {
                precision: PrecisionFlags {
                    ft_fp16: true,
                    ft_fp16_out: true,
                    fp16_opt_state: true,
                    ..PrecisionFlags::default()
                },
                ..standard
            },
            SMOKE_LOSS_WRM,
        ),
        (
            "radam-norm-sigmoid",
            LayerStackTestOptions {
                optimizer: OptimizerKind::RAdam,
                norm_loss_factor: Some(0.25),
                ..standard
            },
            LossKind::Sigmoid { scale: 1.0 / 600.0 },
        ),
        (
            "adamw-extended-wrm",
            LayerStackTestOptions {
                optimizer: OptimizerKind::AdamW,
                ..standard
            },
            extended_wrm,
        ),
        (
            "psqt",
            LayerStackTestOptions {
                psqt: true,
                ..standard
            },
            SMOKE_LOSS_WRM,
        ),
        (
            "factorized",
            LayerStackTestOptions {
                feature_set: standard.feature_set.with_ft_factorize(),
                ..standard
            },
            SMOKE_LOSS_WRM,
        ),
        (
            "threat-factorized",
            LayerStackTestOptions {
                feature_set: standard
                    .feature_set
                    .with_threat_profile(ThreatProfile::CrossSide)
                    .with_ft_factorize(),
                ..standard
            },
            SMOKE_LOSS_WRM,
        ),
        (
            "effect-factorized-pool",
            LayerStackTestOptions {
                feature_set: standard
                    .feature_set
                    .with_effect_bucket_config(EffectBucketConfig::KINGFIXED_2X2)
                    .with_ft_factorize_mode(FtFactorizeMode::PoolEffectBuckets),
                ..standard
            },
            SMOKE_LOSS_WRM,
        ),
        (
            "effect-factorized-per-bucket",
            LayerStackTestOptions {
                feature_set: standard
                    .feature_set
                    .with_effect_bucket_config(EffectBucketConfig::KINGFIXED_2X2)
                    .with_ft_factorize_mode(FtFactorizeMode::PerEffectBucket),
                ..standard
            },
            SMOKE_LOSS_WRM,
        ),
        (
            "kingrank9",
            LayerStackTestOptions {
                num_buckets: 9,
                bucket_mode: BucketMode::KingRank9,
                ..standard
            },
            SMOKE_LOSS_WRM,
        ),
        (
            "progress-32-buckets",
            LayerStackTestOptions {
                num_buckets: 32,
                ..standard
            },
            SMOKE_LOSS_WRM,
        ),
        (
            "minimum-hidden",
            LayerStackTestOptions {
                l1_out: 2,
                l2_out: 2,
                ..standard
            },
            SMOKE_LOSS_WRM,
        ),
        (
            "maximum-hidden",
            LayerStackTestOptions {
                l1_out: 256,
                l2_out: 256,
                ..standard
            },
            SMOKE_LOSS_WRM,
        ),
    ]
}

#[test]
fn complete_layerstack_native_feature_matrix_runs_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context_reserving_gib(4)?;
    let base = FeatureSet::HalfKp.spec();
    let threats = [
        ThreatProfile::Full,
        ThreatProfile::SameClass,
        ThreatProfile::SameClassMajorPawn,
        ThreatProfile::StepAttacker,
        ThreatProfile::FullSymDedup,
        ThreatProfile::CenterSymDedup,
        ThreatProfile::CompactSymDedup,
        ThreatProfile::CompactDirect,
        ThreatProfile::CrossSide,
    ];
    let effects = [
        EffectBucketConfig::KINGFIXED_2X2,
        EffectBucketConfig::KINGBUCKETED_2X2,
        EffectBucketConfig::KINGFIXED_3X3,
        EffectBucketConfig::KINGBUCKETED_3X3,
    ];
    let mut configurations = Vec::new();
    for feature_set in FeatureSet::ALL {
        configurations.push(("base", feature_set.spec()));
    }
    for profile in threats {
        let spec = base.with_threat_profile(profile);
        configurations.push(("threat", spec));
        configurations.push(("threat-factorized", spec.with_ft_factorize()));
    }
    for effect in effects {
        let spec = base.with_effect_bucket_config(effect);
        configurations.push(("effect", spec));
        configurations.push((
            "effect-factorized-pool",
            spec.with_ft_factorize_mode(FtFactorizeMode::PoolEffectBuckets),
        ));
        configurations.push((
            "effect-factorized-per-bucket",
            spec.with_ft_factorize_mode(FtFactorizeMode::PerEffectBucket),
        ));
    }

    for (name, feature_set) in configurations {
        eprintln!(
            "[native-host] LayerStack feature configuration: {name}, {}",
            feature_set.arch_feature_name()
        );
        let options = LayerStackTestOptions {
            feature_set,
            l1_out: 2,
            l2_out: 2,
            ..LayerStackTestOptions::standard()
        };
        let mut trainer = create_layerstack_trainer_with_options(&context, true, options)?;
        let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, feature_set);
        for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
            *bucket = (row % options.num_buckets) as i32;
        }
        let _ = trainer.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
        trainer.assert_all_weights_finite()?;
    }
    Ok(())
}

#[cfg(feature = "oxide-parity")]
fn assert_layerstack_native_matches_cuda_oxide(
    options: LayerStackTestOptions,
    loss: LossKind,
    steps: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    assert_layerstack_native_matches_cuda_oxide_with_batch(options, loss, steps, SMOKE_BATCH)
}

#[cfg(feature = "oxide-parity")]
fn assert_layerstack_native_matches_cuda_oxide_with_batch(
    options: LayerStackTestOptions,
    loss: LossKind,
    steps: usize,
    batch_size: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut batch = BatchData::smoke_dummy(batch_size, options.feature_set);
    for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
        *bucket = (row % options.num_buckets) as i32;
    }
    batch.score.fill(200.0);
    batch.wdl.fill(0.8);
    assert_layerstack_batch_native_matches_cuda_oxide(options, loss, steps, &batch.as_ref())
}

#[cfg(feature = "oxide-parity")]
fn assert_layerstack_batch_native_matches_cuda_oxide(
    options: LayerStackTestOptions,
    loss: LossKind,
    steps: usize,
    batch: &BatchData,
) -> Result<(), Box<dyn std::error::Error>> {
    let batch_size = batch.n_pos;
    let context = test_cuda_context()?;
    let mut oxide = create_layerstack_trainer_with_batch(&context, false, options, batch_size)?;
    let mut native = create_layerstack_trainer_with_batch(&context, true, options, batch_size)?;

    for _ in 0..steps {
        let _ = oxide.step(batch, 1.0e-3, 0.0, loss)?;
        let _ = native.step(batch, 1.0e-3, 0.0, loss)?;
    }
    let oxide_loss = oxide.validate(batch, 0.0, loss)?.loss;
    let native_loss = native.validate(batch, 0.0, loss)?.loss;
    let loss_difference = (oxide_loss - native_loss).abs();
    assert!(
        loss_difference <= NATIVE_PARITY_TOLERANCE * (1.0 + oxide_loss.abs()),
        "LayerStack loss differs: buckets={}, oxide={oxide_loss}, native={native_loss}, diff={loss_difference}",
        options.num_buckets
    );
    let oxide_state = oxide.raw_checkpoint_state_to_host()?;
    let native_state = native.raw_checkpoint_state_to_host()?;
    if batch_size > SMOKE_BATCH {
        assert_checkpoint_state_close_with_tolerances(
            "LayerStack large batch",
            &oxide_state,
            &native_state,
            LARGE_BATCH_STATE_TOLERANCES,
        );
    } else {
        assert_checkpoint_state_close("LayerStack", &oxide_state, &native_state);
    }
    Ok(())
}

#[test]
#[cfg(feature = "oxide-parity")]
fn all_threat_and_effect_profiles_layerstack_native_match_cuda_oxide()
-> Result<(), Box<dyn std::error::Error>> {
    let base = FeatureSet::HalfKp.spec();
    let threats = [
        ThreatProfile::Full,
        ThreatProfile::SameClass,
        ThreatProfile::SameClassMajorPawn,
        ThreatProfile::StepAttacker,
        ThreatProfile::FullSymDedup,
        ThreatProfile::CenterSymDedup,
        ThreatProfile::CompactSymDedup,
        ThreatProfile::CompactDirect,
        ThreatProfile::CrossSide,
    ];
    let effects = [
        EffectBucketConfig::KINGFIXED_2X2,
        EffectBucketConfig::KINGBUCKETED_2X2,
        EffectBucketConfig::KINGFIXED_3X3,
        EffectBucketConfig::KINGBUCKETED_3X3,
    ];
    let mut feature_sets = Vec::new();
    for profile in threats {
        feature_sets.push(("threat", base.with_threat_profile(profile)));
    }
    for effect in effects {
        feature_sets.push(("effect", base.with_effect_bucket_config(effect)));
    }
    for (name, feature_set) in feature_sets {
        eprintln!(
            "[native-parity] LayerStack {name}: {}",
            feature_set.arch_feature_name()
        );
        let options = LayerStackTestOptions {
            feature_set,
            l1_out: 2,
            l2_out: 2,
            ..LayerStackTestOptions::standard()
        };
        assert_layerstack_native_matches_cuda_oxide(options, SMOKE_LOSS_WRM, 1)?;
    }
    Ok(())
}

#[test]
#[cfg(feature = "oxide-parity")]
fn production_ft_width_layerstack_native_matches_cuda_oxide()
-> Result<(), Box<dyn std::error::Error>> {
    // 既定の parity 構成は ft_out=128 のみで、`ft_out / 16` tile/grid や大 stride でだけ出る
    // 差を取り逃す。production 既定幅 (1536) で 1 ケース比較する。
    assert_layerstack_native_matches_cuda_oxide(
        LayerStackTestOptions {
            ft_out: 1536,
            ..LayerStackTestOptions::standard()
        },
        SMOKE_LOSS_WRM,
        1,
    )
}

#[test]
#[cfg(feature = "oxide-parity")]
fn tf32_invalid_bucket_layerstack_native_matches_cuda_oxide()
-> Result<(), Box<dyn std::error::Error>> {
    // TF32 L1 経路は有効 bucket segment のみ cuBLAS で上書きする。ある行の bucket が
    // 有効→invalid に変わると、その行の sorted 出力は更新されず前 step 値が残り得る。
    // 手書き kernel / cuda-oxide は同じ行を 0 で埋めるので、native TF32 もそれに一致する
    // ことを 2-step で確認する。
    let context = test_cuda_context()?;
    let options = LayerStackTestOptions {
        precision: PrecisionFlags {
            tf32: true,
            ..PrecisionFlags::default()
        },
        ..LayerStackTestOptions::standard()
    };
    let mut oxide = create_layerstack_trainer_with_options(&context, false, options)?;
    let mut native = create_layerstack_trainer_with_options(&context, true, options)?;
    let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
    batch.score.fill(200.0);
    batch.wdl.fill(0.8);

    // Step 1: 全行 valid bucket。
    for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
        *bucket = (row % options.num_buckets) as i32;
    }
    let _ = oxide.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
    let _ = native.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;

    // Step 2: 一部の行を invalid bucket (>= num_buckets) にして、有効→invalid 遷移を作る。
    for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
        *bucket = if row % 4 == 0 {
            options.num_buckets as i32
        } else {
            (row % options.num_buckets) as i32
        };
    }
    let _ = oxide.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
    let _ = native.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;

    // native/oxide は同じ host trainer を共有し kernel module だけ切り替わるので、上の
    // checkpoint 比較は両経路共有の 0 初期化 (trainer_layerstack.rs の TF32 分岐) が消えても
    // 両者一致で通ってしまう。修正を守るには「sorted L1 出力の padding 行が prior step の残差を
    // 持たず 0」を backend 非依存に固定する。step 1 で real row だった sorted 位置が step 2 で
    // padding になると、0 初期化が無ければ step 1 の値が残る。
    let (l1_bucket_sorted, bucket_idx_sorted) =
        native.l1_bucket_sorted_and_index_to_host_for_test()?;
    let l1_out = l1_bucket_sorted.len() / bucket_idx_sorted.len();
    let mut padding_rows = 0usize;
    for (sorted_row, &bucket) in bucket_idx_sorted.iter().enumerate() {
        if bucket >= 0 {
            continue;
        }
        padding_rows += 1;
        let row = &l1_bucket_sorted[sorted_row * l1_out..(sorted_row + 1) * l1_out];
        for (column, &value) in row.iter().enumerate() {
            assert_eq!(
                value, 0.0,
                "padding sorted row {sorted_row} col {column} carried a stale L1 output",
            );
        }
    }
    assert!(
        padding_rows > 0,
        "expected invalid buckets to create padding sorted rows",
    );

    let oxide_state = oxide.raw_checkpoint_state_to_host()?;
    let native_state = native.raw_checkpoint_state_to_host()?;
    assert_checkpoint_state_close(
        "LayerStack tf32 invalid bucket",
        &oxide_state,
        &native_state,
    );
    Ok(())
}

#[test]
#[cfg(feature = "oxide-parity")]
fn checkpoint_resume_layerstack_native_matches_cuda_oxide_in_both_directions()
-> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let options = LayerStackTestOptions {
        feature_set: FeatureSet::HalfKp.spec().with_ft_factorize(),
        precision: PrecisionFlags {
            ft_fp16: true,
            ft_fp16_out: true,
            fp16_opt_state: true,
            ..PrecisionFlags::default()
        },
        psqt: true,
        ..LayerStackTestOptions::standard()
    };
    let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
    for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
        *bucket = (row % options.num_buckets) as i32;
    }
    batch.score.fill(200.0);
    batch.wdl.fill(0.8);

    for (shared_delta, source_is_native) in
        [(false, false), (false, true), (true, false), (true, true)]
    {
        let source_name = if source_is_native { "native" } else { "oxide" };
        let variant = if shared_delta { "shared" } else { "bucket" };
        let path = std::env::temp_dir().join(format!(
            "tatara-layerstack-native-resume-{variant}-{source_name}-{}.ckpt",
            std::process::id()
        ));
        let result = (|| -> Result<(), Box<dyn std::error::Error>> {
            let mut source =
                create_layerstack_trainer_with_options(&context, source_is_native, options)?;
            if shared_delta {
                source.enable_stack_shared_delta()?;
            }
            for _ in 0..5 {
                let _ = source.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
            }
            let checkpoint_state = source.raw_checkpoint_state_to_host()?;
            assert_eq!(checkpoint_state.0, 5);
            // shared 有効時は 4 group が L3 の後ろへ挿入され、PSQT はその後ろへずれる。
            let psqt_idx = if shared_delta { 14 } else { 10 };
            assert_eq!(checkpoint_state.1.len(), psqt_idx + 1);
            assert_eq!(checkpoint_state.1[psqt_idx].0, "psqt_w");
            source.save_raw_checkpoint(
                &path,
                17,
                &nnue_train::trainer::CheckpointProducer::run_id_only(source_name),
                Some(42),
            )?;
            let _ = source.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
            let oracle_state = source.raw_checkpoint_state_to_host()?;
            assert_eq!(oracle_state.0, 6);
            drop(source);

            let mut oxide = create_layerstack_trainer_with_options(&context, false, options)?;
            let mut native = create_layerstack_trainer_with_options(&context, true, options)?;
            if shared_delta {
                oxide.enable_stack_shared_delta()?;
                native.enable_stack_shared_delta()?;
            }
            for (backend_name, trainer) in [("oxide", &mut oxide), ("native", &mut native)] {
                let (superbatch, producer, horizon) = trainer.load_raw_checkpoint(&path, false)?;
                assert_eq!(superbatch, 17);
                assert_eq!(producer.run_id.as_deref(), Some(source_name));
                assert_eq!(horizon, Some(42));
                let loaded_state = trainer.raw_checkpoint_state_to_host()?;
                assert_checkpoint_state_bit_identical(
                    &format!("LayerStack {source_name} to {backend_name} load"),
                    &checkpoint_state,
                    &loaded_state,
                );
                trainer.sync_ft_forward_weights()?;
                let _ = trainer.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
                let resumed_state = trainer.raw_checkpoint_state_to_host()?;
                assert_checkpoint_state_delta_close(
                    &format!("LayerStack {source_name} to {backend_name}"),
                    &checkpoint_state,
                    &oracle_state,
                    &resumed_state,
                );
            }
            Ok(())
        })();
        let _ = std::fs::remove_file(&path);
        result?;
    }
    Ok(())
}

fn create_trainer(
    context: &std::sync::Arc<CudaContext>,
    id: SimpleId,
    native: bool,
    batch_size: usize,
) -> Result<SimpleGpuTrainer, Box<dyn std::error::Error>> {
    create_trainer_with_options(
        context,
        id,
        native,
        batch_size,
        OptimizerKind::Ranger,
        None,
        PrecisionFlags::default(),
    )
}

fn create_trainer_with_options(
    context: &std::sync::Arc<CudaContext>,
    id: SimpleId,
    native: bool,
    batch_size: usize,
    optimizer: OptimizerKind,
    norm_loss_factor: Option<f32>,
    precision: PrecisionFlags,
) -> Result<SimpleGpuTrainer, Box<dyn std::error::Error>> {
    #[cfg(feature = "oxide-parity")]
    let result = with_test_native_backend(native, || {
        SimpleGpuTrainer::new(
            context,
            batch_size,
            id,
            optimizer,
            0.0,
            norm_loss_factor,
            16,
            precision,
            &SimpleInit::default_uniform(),
        )
    });
    #[cfg(feature = "native")]
    let result = {
        assert!(native, "native build cannot create a cuda-oxide trainer");
        SimpleGpuTrainer::new(
            context,
            batch_size,
            id,
            optimizer,
            0.0,
            norm_loss_factor,
            16,
            precision,
            &SimpleInit::default_uniform(),
        )
    };
    let mut trainer = result?;
    // Production synchronizes the FP16 mirror / factorizer comb before the first batch.
    // Keep parity and configuration tests on that same initialized forward path.
    trainer.sync_ft_forward_weights()?;
    Ok(trainer)
}

#[test]
fn standard_simple_crelu_runs_one_native_training_step() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let id = standard_id();
    let mut trainer = create_trainer(&context, id, true, SMOKE_BATCH)?;
    let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, id.feature_set);
    batch.score.fill(200.0);
    batch.wdl.fill(0.8);

    let _lagged_loss = trainer.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
    let loss = trainer.forward(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?;
    assert!(loss.is_finite(), "native Simple loss is not finite: {loss}");
    trainer.assert_all_weights_finite()?;
    let weights = trainer.to_simple_weights()?;
    let mut fingerprint = 0xcbf29ce484222325_u64;
    for value in weights
        .ft_w
        .iter()
        .chain(&weights.ft_b)
        .chain(&weights.l1_w)
        .chain(&weights.l1_b)
        .chain(&weights.l2_w)
        .chain(&weights.l2_b)
        .chain(&weights.l3_w)
        .chain(&weights.l3_b)
    {
        fingerprint ^= u64::from(value.to_bits());
        fingerprint = fingerprint.wrapping_mul(0x100000001b3);
    }
    eprintln!(
        "[native-host-parity] loss_bits={:016x}, weight_fingerprint={fingerprint:016x}",
        loss.to_bits()
    );
    Ok(())
}

#[test]
fn complete_simple_native_configuration_matrix_runs_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let all_fp16 = PrecisionFlags {
        ft_fp16: true,
        ft_fp16_out: true,
        fp16_opt_state: true,
        ..PrecisionFlags::default()
    };
    let extended_wrm = match SMOKE_LOSS_WRM {
        LossKind::Wrm {
            nnue2score,
            in_scaling,
            in_offset,
            target_offset,
            target_scaling,
            ..
        } => LossKind::Wrm {
            nnue2score,
            in_scaling,
            in_offset,
            target_offset,
            target_scaling,
            pow_exp: 2.5,
            qp_asymmetry: 0.2,
            weight_boost_w1: 1.5,
            weight_boost_w2: 0.75,
        },
        LossKind::Sigmoid { .. } => unreachable!(),
    };

    for (activation, optimizer, norm_loss, loss) in [
        (
            SimpleActivation::CReLU,
            OptimizerKind::Ranger,
            None,
            SMOKE_LOSS_WRM,
        ),
        (
            SimpleActivation::SCReLU,
            OptimizerKind::RAdam,
            None,
            LossKind::Sigmoid { scale: 1.0 / 600.0 },
        ),
        (
            SimpleActivation::Pairwise,
            OptimizerKind::AdamW,
            Some(0.25),
            extended_wrm,
        ),
    ] {
        let mut id = standard_id();
        id.activation = activation;
        assert_native_configuration_runs(&context, id, optimizer, norm_loss, all_fp16, loss)?;
    }

    assert_native_configuration_runs(
        &context,
        standard_id(),
        OptimizerKind::Ranger,
        None,
        PrecisionFlags {
            ft_fp16: true,
            ..PrecisionFlags::default()
        },
        SMOKE_LOSS_WRM,
    )?;

    let mut factorized = standard_id();
    factorized.feature_set = factorized.feature_set.with_ft_factorize();
    assert_native_configuration_runs(
        &context,
        factorized,
        OptimizerKind::Ranger,
        None,
        all_fp16,
        SMOKE_LOSS_WRM,
    )?;

    let mut wide = standard_id();
    wide.l1_out = 257;
    wide.l2_out = 257;
    assert_native_configuration_runs(
        &context,
        wide,
        OptimizerKind::Ranger,
        None,
        PrecisionFlags {
            tf32: true,
            ..PrecisionFlags::default()
        },
        SMOKE_LOSS_WRM,
    )?;

    for feature_set in FeatureSet::ALL {
        let mut id = standard_id();
        id.feature_set = feature_set.spec();
        id.ft_out = 32;
        id.l1_out = 16;
        id.l2_out = 16;
        assert_native_configuration_runs(
            &context,
            id,
            OptimizerKind::Ranger,
            None,
            PrecisionFlags::default(),
            SMOKE_LOSS_WRM,
        )?;
    }
    Ok(())
}

fn assert_native_configuration_runs(
    context: &std::sync::Arc<CudaContext>,
    id: SimpleId,
    optimizer: OptimizerKind,
    norm_loss_factor: Option<f32>,
    precision: PrecisionFlags,
    loss: LossKind,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut trainer = create_trainer_with_options(
        context,
        id,
        true,
        SMOKE_BATCH,
        optimizer,
        norm_loss_factor,
        precision,
    )?;
    let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, id.feature_set);
    batch.score.fill(200.0);
    batch.wdl.fill(0.8);
    let _ = trainer.step(&batch.as_ref(), 1.0e-3, 0.0, loss)?;
    let forward_loss = trainer.forward(&batch.as_ref(), 0.0, loss)?;
    assert!(forward_loss.is_finite());
    trainer.assert_all_weights_finite()?;
    Ok(())
}

#[test]
#[cfg(feature = "oxide-parity")]
fn standard_simple_native_matches_cuda_oxide_after_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    assert_native_matches_cuda_oxide_after_one_step(standard_id())
}

#[test]
#[cfg(feature = "oxide-parity")]
fn factorized_simple_native_matches_cuda_oxide_after_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    let mut id = standard_id();
    id.feature_set = id.feature_set.with_ft_factorize();
    assert_native_matches_cuda_oxide_after_one_step(id)
}

#[test]
#[cfg(feature = "oxide-parity")]
fn screlu_simple_native_matches_cuda_oxide_after_one_step() -> Result<(), Box<dyn std::error::Error>>
{
    let mut id = standard_id();
    id.activation = SimpleActivation::SCReLU;
    assert_native_matches_cuda_oxide_after_one_step(id)
}

#[test]
#[cfg(feature = "oxide-parity")]
fn pairwise_simple_native_matches_cuda_oxide_after_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    let mut id = standard_id();
    id.activation = SimpleActivation::Pairwise;
    assert_native_matches_cuda_oxide_after_one_step(id)
}

#[test]
#[cfg(feature = "oxide-parity")]
fn wide_hidden_simple_native_matches_cuda_oxide_after_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    let mut id = standard_id();
    id.l1_out = 257;
    id.l2_out = 257;
    assert_native_matches_cuda_oxide_after_one_step(id)
}

#[test]
#[cfg(feature = "oxide-parity")]
fn radam_simple_native_matches_cuda_oxide_after_one_step() -> Result<(), Box<dyn std::error::Error>>
{
    assert_native_matches_cuda_oxide_after_one_step_with_options(
        standard_id(),
        OptimizerKind::RAdam,
        PrecisionFlags::default(),
    )
}

#[test]
#[cfg(feature = "oxide-parity")]
fn adamw_simple_native_matches_cuda_oxide_after_one_step() -> Result<(), Box<dyn std::error::Error>>
{
    assert_native_matches_cuda_oxide_after_one_step_with_options(
        standard_id(),
        OptimizerKind::AdamW,
        PrecisionFlags::default(),
    )
}

#[test]
#[cfg(feature = "oxide-parity")]
fn tf32_simple_native_matches_cuda_oxide_after_one_step() -> Result<(), Box<dyn std::error::Error>>
{
    assert_native_matches_cuda_oxide_after_one_step_with_options(
        standard_id(),
        OptimizerKind::Ranger,
        PrecisionFlags {
            tf32: true,
            ..PrecisionFlags::default()
        },
    )
}

#[test]
#[cfg(feature = "oxide-parity")]
fn ft_fp16_simple_native_matches_cuda_oxide_after_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    assert_native_matches_cuda_oxide_after_one_step_with_options(
        standard_id(),
        OptimizerKind::Ranger,
        PrecisionFlags {
            ft_fp16: true,
            ..PrecisionFlags::default()
        },
    )
}

#[test]
#[cfg(feature = "oxide-parity")]
fn ft_fp16_out_simple_native_matches_cuda_oxide_after_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    assert_native_matches_cuda_oxide_after_one_step_with_options(
        standard_id(),
        OptimizerKind::Ranger,
        PrecisionFlags {
            ft_fp16: true,
            ft_fp16_out: true,
            ..PrecisionFlags::default()
        },
    )
}

#[test]
#[cfg(feature = "oxide-parity")]
fn ft_fp16_out_screlu_simple_native_matches_cuda_oxide_after_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    let mut id = standard_id();
    id.activation = SimpleActivation::SCReLU;
    assert_native_matches_cuda_oxide_after_one_step_with_options(
        id,
        OptimizerKind::Ranger,
        PrecisionFlags {
            ft_fp16: true,
            ft_fp16_out: true,
            ..PrecisionFlags::default()
        },
    )
}

#[test]
#[cfg(feature = "oxide-parity")]
fn ft_fp16_out_pairwise_simple_native_matches_cuda_oxide_after_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    let mut id = standard_id();
    id.activation = SimpleActivation::Pairwise;
    assert_native_matches_cuda_oxide_after_one_step_with_options(
        id,
        OptimizerKind::Ranger,
        PrecisionFlags {
            ft_fp16: true,
            ft_fp16_out: true,
            ..PrecisionFlags::default()
        },
    )
}

#[test]
#[cfg(feature = "oxide-parity")]
fn fp16_optimizer_state_simple_native_matches_cuda_oxide_after_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    assert_native_matches_cuda_oxide_after_one_step_with_options(
        standard_id(),
        OptimizerKind::Ranger,
        PrecisionFlags {
            fp16_opt_state: true,
            ..PrecisionFlags::default()
        },
    )
}

#[test]
#[cfg(feature = "oxide-parity")]
fn all_fp16_simple_native_matches_cuda_oxide_after_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    assert_native_matches_cuda_oxide_after_one_step_with_options(
        standard_id(),
        OptimizerKind::Ranger,
        PrecisionFlags {
            ft_fp16: true,
            ft_fp16_out: true,
            fp16_opt_state: true,
            ..PrecisionFlags::default()
        },
    )
}

#[test]
#[cfg(feature = "oxide-parity")]
fn factorized_all_fp16_simple_native_matches_cuda_oxide_after_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    let mut id = standard_id();
    id.feature_set = id.feature_set.with_ft_factorize();
    assert_native_matches_cuda_oxide_after_one_step_with_options(
        id,
        OptimizerKind::Ranger,
        PrecisionFlags {
            ft_fp16: true,
            ft_fp16_out: true,
            fp16_opt_state: true,
            ..PrecisionFlags::default()
        },
    )
}

#[test]
#[cfg(feature = "oxide-parity")]
fn all_fp16_adamw_simple_native_matches_cuda_oxide_after_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    assert_native_matches_cuda_oxide_after_one_step_with_options(
        standard_id(),
        OptimizerKind::AdamW,
        PrecisionFlags {
            ft_fp16: true,
            ft_fp16_out: true,
            fp16_opt_state: true,
            ..PrecisionFlags::default()
        },
    )
}

#[test]
#[cfg(feature = "oxide-parity")]
fn all_fp16_ranger_lookahead_simple_native_matches_cuda_oxide()
-> Result<(), Box<dyn std::error::Error>> {
    assert_native_matches_cuda_oxide_with_training_options_and_steps(
        standard_id(),
        OptimizerKind::Ranger,
        None,
        PrecisionFlags {
            ft_fp16: true,
            ft_fp16_out: true,
            fp16_opt_state: true,
            ..PrecisionFlags::default()
        },
        SMOKE_LOSS_WRM,
        6,
    )
}

#[test]
#[cfg(feature = "oxide-parity")]
fn all_feature_sets_simple_native_match_cuda_oxide_after_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    for feature_set in FeatureSet::ALL {
        let mut id = standard_id();
        id.feature_set = feature_set.spec();
        id.ft_out = 32;
        id.l1_out = 16;
        id.l2_out = 16;
        assert_native_matches_cuda_oxide_after_one_step(id)?;
    }
    Ok(())
}

#[test]
#[cfg(feature = "oxide-parity")]
fn norm_loss_simple_native_matches_cuda_oxide_after_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    assert_native_matches_cuda_oxide_after_one_step_with_training_options(
        standard_id(),
        OptimizerKind::Ranger,
        Some(0.25),
        PrecisionFlags::default(),
        SMOKE_LOSS_WRM,
    )
}

#[test]
#[cfg(feature = "oxide-parity")]
fn sigmoid_simple_native_matches_cuda_oxide_after_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    assert_native_matches_cuda_oxide_after_one_step_with_training_options(
        standard_id(),
        OptimizerKind::Ranger,
        None,
        PrecisionFlags::default(),
        LossKind::Sigmoid { scale: 1.0 / 600.0 },
    )
}

#[test]
#[cfg(feature = "oxide-parity")]
fn extended_wrm_simple_native_matches_cuda_oxide_after_one_step()
-> Result<(), Box<dyn std::error::Error>> {
    let extended = match SMOKE_LOSS_WRM {
        LossKind::Wrm {
            nnue2score,
            in_scaling,
            in_offset,
            target_offset,
            target_scaling,
            ..
        } => LossKind::Wrm {
            nnue2score,
            in_scaling,
            in_offset,
            target_offset,
            target_scaling,
            pow_exp: 2.5,
            qp_asymmetry: 0.2,
            weight_boost_w1: 1.5,
            weight_boost_w2: 0.75,
        },
        LossKind::Sigmoid { .. } => unreachable!(),
    };
    assert_native_matches_cuda_oxide_after_one_step_with_training_options(
        standard_id(),
        OptimizerKind::Ranger,
        None,
        PrecisionFlags::default(),
        extended,
    )
}

#[cfg(feature = "oxide-parity")]
fn assert_native_matches_cuda_oxide_after_one_step(
    id: SimpleId,
) -> Result<(), Box<dyn std::error::Error>> {
    assert_native_matches_cuda_oxide_after_one_step_with_options(
        id,
        OptimizerKind::Ranger,
        PrecisionFlags::default(),
    )
}

#[cfg(feature = "oxide-parity")]
fn assert_native_matches_cuda_oxide_after_one_step_with_options(
    id: SimpleId,
    optimizer: OptimizerKind,
    precision: PrecisionFlags,
) -> Result<(), Box<dyn std::error::Error>> {
    assert_native_matches_cuda_oxide_after_one_step_with_training_options(
        id,
        optimizer,
        None,
        precision,
        SMOKE_LOSS_WRM,
    )
}

#[cfg(feature = "oxide-parity")]
fn assert_native_matches_cuda_oxide_after_one_step_with_training_options(
    id: SimpleId,
    optimizer: OptimizerKind,
    norm_loss_factor: Option<f32>,
    precision: PrecisionFlags,
    loss: LossKind,
) -> Result<(), Box<dyn std::error::Error>> {
    assert_native_matches_cuda_oxide_with_training_options_and_steps(
        id,
        optimizer,
        norm_loss_factor,
        precision,
        loss,
        1,
    )
}

#[cfg(feature = "oxide-parity")]
fn assert_native_matches_cuda_oxide_with_training_options_and_steps(
    id: SimpleId,
    optimizer: OptimizerKind,
    norm_loss_factor: Option<f32>,
    precision: PrecisionFlags,
    loss: LossKind,
    steps: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let mut oxide = create_trainer_with_options(
        &context,
        id,
        false,
        SMOKE_BATCH,
        optimizer,
        norm_loss_factor,
        precision,
    )?;
    let mut native = create_trainer_with_options(
        &context,
        id,
        true,
        SMOKE_BATCH,
        optimizer,
        norm_loss_factor,
        precision,
    )?;
    let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, id.feature_set);
    batch.score.fill(200.0);
    batch.wdl.fill(0.8);
    batch.wdl[0] = nnue_train::dataloader::EVAL_ONLY_WDL;

    for _ in 0..steps {
        let _ = oxide.step(&batch.as_ref(), 1.0e-3, 0.6, loss)?;
        let _ = native.step(&batch.as_ref(), 1.0e-3, 0.6, loss)?;
    }
    let oxide_loss = oxide.forward(&batch.as_ref(), 0.6, loss)?;
    let native_loss = native.forward(&batch.as_ref(), 0.6, loss)?;
    assert_trainers_close(id, oxide_loss, native_loss, &oxide, &native)
}

#[cfg(feature = "oxide-parity")]
fn assert_trainers_close(
    id: SimpleId,
    oxide_loss: f64,
    native_loss: f64,
    oxide: &SimpleGpuTrainer,
    native: &SimpleGpuTrainer,
) -> Result<(), Box<dyn std::error::Error>> {
    if id.feature_set.ft_factorize() {
        let oxide_master = oxide.ft_w_to_host()?;
        let native_master = native.ft_w_to_host()?;
        assert_weight_group_close("ft_w_master", &oxide_master, &native_master);
    }
    let oxide_weights = oxide.to_simple_weights()?;
    let native_weights = native.to_simple_weights()?;

    let loss_difference = (oxide_loss - native_loss).abs();
    assert!(
        loss_difference <= NATIVE_PARITY_TOLERANCE * (1.0 + oxide_loss.abs()),
        "loss differs: oxide={oxide_loss}, native={native_loss}, diff={loss_difference}"
    );
    for (name, oxide_group, native_group) in [
        ("ft_w", &oxide_weights.ft_w, &native_weights.ft_w),
        ("ft_b", &oxide_weights.ft_b, &native_weights.ft_b),
        ("l1_w", &oxide_weights.l1_w, &native_weights.l1_w),
        ("l1_b", &oxide_weights.l1_b, &native_weights.l1_b),
        ("l2_w", &oxide_weights.l2_w, &native_weights.l2_w),
        ("l2_b", &oxide_weights.l2_b, &native_weights.l2_b),
        ("l3_w", &oxide_weights.l3_w, &native_weights.l3_w),
        ("l3_b", &oxide_weights.l3_b, &native_weights.l3_b),
    ] {
        assert_weight_group_close(name, oxide_group, native_group);
    }
    Ok(())
}

/// raw checkpoint が backend 非依存であることを、optimizer state と Ranger の
/// `step_count` まで含めて固定する。片方の backend で 5 step 進めて保存し、同じ
/// checkpoint を cuda-oxide / CUDA C++ の両方で読んだ直後の全 state を bit 比較する。
/// 続く 6 step 目 (lookahead 発火点) の結果も無中断の 6 step 状態と比較する。保存元も
/// 両 backend を試すため、双方向の resume を覆う。
#[test]
#[cfg(feature = "oxide-parity")]
fn checkpoint_resume_simple_native_matches_cuda_oxide_in_both_directions()
-> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let id = SimpleId {
        feature_set: FeatureSet::HalfKaHmMerged.spec().with_ft_factorize(),
        activation: SimpleActivation::Pairwise,
        ft_out: 8,
        l1_out: 8,
        l2_out: 8,
    };
    let precision = PrecisionFlags {
        ft_fp16: true,
        ft_fp16_out: true,
        fp16_opt_state: true,
        ..PrecisionFlags::default()
    };
    let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, id.feature_set);
    batch.score.fill(200.0);
    batch.wdl.fill(0.8);

    for source_is_native in [false, true] {
        let source_name = if source_is_native { "native" } else { "oxide" };
        let path = std::env::temp_dir().join(format!(
            "tatara-simple-native-resume-{source_name}-{}.ckpt",
            std::process::id()
        ));
        let result = (|| -> Result<(), Box<dyn std::error::Error>> {
            let mut source = create_trainer_with_options(
                &context,
                id,
                source_is_native,
                SMOKE_BATCH,
                OptimizerKind::Ranger,
                None,
                precision,
            )?;
            for _ in 0..5 {
                let _ = source.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
            }
            let checkpoint_state = source.raw_checkpoint_state_to_host()?;
            assert_eq!(checkpoint_state.0, 5, "checkpoint source step count");
            source.save_raw_checkpoint(
                &path,
                17,
                &nnue_train::trainer::CheckpointProducer::run_id_only(source_name),
                Some(42),
            )?;
            let _ = source.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
            let oracle_state = source.raw_checkpoint_state_to_host()?;
            assert_eq!(oracle_state.0, 6, "uninterrupted oracle step count");
            drop(source);

            let mut oxide = create_trainer_with_options(
                &context,
                id,
                false,
                SMOKE_BATCH,
                OptimizerKind::Ranger,
                None,
                precision,
            )?;
            let mut native = create_trainer_with_options(
                &context,
                id,
                true,
                SMOKE_BATCH,
                OptimizerKind::Ranger,
                None,
                precision,
            )?;
            for (backend_name, trainer) in [("oxide", &mut oxide), ("native", &mut native)] {
                let (superbatch, producer, horizon, fv_scale) =
                    trainer.load_raw_checkpoint(&path, false)?;
                assert_eq!(superbatch, 17);
                assert_eq!(producer.run_id.as_deref(), Some(source_name));
                assert_eq!(horizon, Some(42));
                assert_eq!(fv_scale, Some(16));
                let loaded_state = trainer.raw_checkpoint_state_to_host()?;
                assert_checkpoint_state_bit_identical(
                    &format!("{source_name} to {backend_name} load"),
                    &checkpoint_state,
                    &loaded_state,
                );
                trainer.sync_ft_forward_weights()?;
                let _ = trainer.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
                let resumed_state = trainer.raw_checkpoint_state_to_host()?;
                assert_checkpoint_state_delta_close(
                    &format!("{source_name} to {backend_name}"),
                    &checkpoint_state,
                    &oracle_state,
                    &resumed_state,
                );
            }
            let oxide_loss = oxide.forward(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?;
            let native_loss = native.forward(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?;
            assert_trainers_close(id, oxide_loss, native_loss, &oxide, &native)
        })();
        let _ = std::fs::remove_file(&path);
        result?;
    }
    Ok(())
}

#[cfg(feature = "oxide-parity")]
fn assert_checkpoint_state_bit_identical(
    path: &str,
    expected: &SimpleRawCheckpointState,
    actual: &SimpleRawCheckpointState,
) {
    assert_eq!(actual.0, expected.0, "{path}: step count differs");
    assert_eq!(
        actual.1.len(),
        expected.1.len(),
        "{path}: group count differs"
    );
    for ((expected_name, expected_group), (actual_name, actual_group)) in
        expected.1.iter().zip(&actual.1)
    {
        assert_eq!(actual_name, expected_name, "{path}: group name differs");
        for (state_name, expected_values, actual_values) in [
            ("weight", &expected_group.0, &actual_group.0),
            ("first moment", &expected_group.1, &actual_group.1),
            ("second moment", &expected_group.2, &actual_group.2),
            ("slow weight", &expected_group.3, &actual_group.3),
        ] {
            assert_eq!(
                expected_values.len(),
                actual_values.len(),
                "{path} {expected_name} {state_name}: length differs"
            );
            for (index, (&expected, &actual)) in
                expected_values.iter().zip(actual_values).enumerate()
            {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{path} {expected_name} {state_name}[{index}]: expected={expected:?}, actual={actual:?}"
                );
            }
        }
    }
}

#[cfg(feature = "oxide-parity")]
fn assert_checkpoint_state_close(
    path: &str,
    expected: &SimpleRawCheckpointState,
    actual: &SimpleRawCheckpointState,
) {
    assert_checkpoint_state_close_with_tolerances(
        path,
        expected,
        actual,
        StateTolerances {
            weight: NATIVE_WEIGHT_ABS_TOLERANCE,
            first_moment: NATIVE_FIRST_MOMENT_ABS_TOLERANCE,
            second_moment: NATIVE_SECOND_MOMENT_ABS_TOLERANCE,
        },
    );
}

#[cfg(feature = "oxide-parity")]
fn assert_checkpoint_state_close_with_tolerances(
    path: &str,
    expected: &SimpleRawCheckpointState,
    actual: &SimpleRawCheckpointState,
    tolerances: StateTolerances,
) {
    assert_eq!(actual.0, expected.0, "{path}: step count differs");
    assert_eq!(
        actual.1.len(),
        expected.1.len(),
        "{path}: group count differs"
    );
    for ((expected_name, expected_group), (actual_name, actual_group)) in
        expected.1.iter().zip(&actual.1)
    {
        assert_eq!(actual_name, expected_name, "{path}: group name differs");
        for (state_name, expected_values, actual_values) in [
            ("weight", &expected_group.0, &actual_group.0),
            ("first moment", &expected_group.1, &actual_group.1),
            ("second moment", &expected_group.2, &actual_group.2),
            ("slow weight", &expected_group.3, &actual_group.3),
        ] {
            assert_weight_group_close_with_abs(
                &format!("{path} {expected_name} {state_name}"),
                expected_values,
                actual_values,
                state_abs_tolerance(state_name, tolerances),
            );
        }
    }
}

#[cfg(feature = "oxide-parity")]
fn assert_checkpoint_state_delta_close(
    path: &str,
    baseline: &SimpleRawCheckpointState,
    expected: &SimpleRawCheckpointState,
    actual: &SimpleRawCheckpointState,
) {
    assert_eq!(actual.0, expected.0, "{path}: step count differs");
    assert_eq!(baseline.1.len(), expected.1.len());
    assert_eq!(actual.1.len(), expected.1.len());
    for (
        ((baseline_name, baseline_group), (expected_name, expected_group)),
        (actual_name, actual_group),
    ) in baseline.1.iter().zip(&expected.1).zip(&actual.1)
    {
        assert_eq!(
            baseline_name, expected_name,
            "{path}: baseline group differs"
        );
        assert_eq!(actual_name, expected_name, "{path}: actual group differs");
        for (state_name, baseline_values, expected_values, actual_values) in [
            (
                "weight",
                &baseline_group.0,
                &expected_group.0,
                &actual_group.0,
            ),
            (
                "first moment",
                &baseline_group.1,
                &expected_group.1,
                &actual_group.1,
            ),
            (
                "second moment",
                &baseline_group.2,
                &expected_group.2,
                &actual_group.2,
            ),
            (
                "slow weight",
                &baseline_group.3,
                &expected_group.3,
                &actual_group.3,
            ),
        ] {
            assert_eq!(baseline_values.len(), expected_values.len());
            assert_eq!(actual_values.len(), expected_values.len());
            let absolute_tolerance = state_abs_tolerance(
                state_name,
                StateTolerances {
                    weight: NATIVE_WEIGHT_ABS_TOLERANCE,
                    first_moment: NATIVE_FIRST_MOMENT_ABS_TOLERANCE,
                    second_moment: NATIVE_SECOND_MOMENT_ABS_TOLERANCE,
                },
            );
            let mut maximum_expected_delta = 0.0_f32;
            let mut maximum_delta_difference = 0.0_f32;
            for (index, ((&baseline, &expected), &actual)) in baseline_values
                .iter()
                .zip(expected_values)
                .zip(actual_values)
                .enumerate()
            {
                let expected_delta = expected - baseline;
                let actual_delta = actual - baseline;
                let difference = (expected_delta - actual_delta).abs();
                let bound =
                    absolute_tolerance + NATIVE_PARITY_TOLERANCE as f32 * expected_delta.abs();
                maximum_expected_delta = maximum_expected_delta.max(expected_delta.abs());
                maximum_delta_difference = maximum_delta_difference.max(difference);
                assert!(
                    difference <= bound,
                    "{path} {expected_name} {state_name}[{index}] delta differs: baseline={baseline}, expected={expected}, actual={actual}, expected_delta={expected_delta}, actual_delta={actual_delta}, diff={difference}, bound={bound}"
                );
            }
            eprintln!(
                "[native-parity] {path} {expected_name} {state_name} delta: max_expected={maximum_expected_delta:.3e}, max_diff={maximum_delta_difference:.3e}"
            );
        }
    }
}

#[cfg(feature = "oxide-parity")]
fn state_abs_tolerance(state_name: &str, tolerances: StateTolerances) -> f32 {
    match state_name {
        "first moment" => tolerances.first_moment,
        "second moment" => tolerances.second_moment,
        "weight" | "slow weight" => tolerances.weight,
        _ => panic!("unknown checkpoint state: {state_name}"),
    }
}

#[cfg(feature = "oxide-parity")]
fn assert_weight_group_close(name: &str, expected: &[f32], actual: &[f32]) {
    assert_weight_group_close_with_abs(name, expected, actual, NATIVE_WEIGHT_ABS_TOLERANCE);
}

#[cfg(feature = "oxide-parity")]
fn assert_weight_group_close_with_abs(
    name: &str,
    expected: &[f32],
    actual: &[f32],
    absolute_tolerance: f32,
) {
    assert_eq!(expected.len(), actual.len());
    let mut maximum_difference = 0.0_f32;
    let mut maximum_bound = 0.0_f32;
    for (&expected, &actual) in expected.iter().zip(actual) {
        let difference = (expected - actual).abs();
        let bound = absolute_tolerance + NATIVE_PARITY_TOLERANCE as f32 * expected.abs();
        maximum_difference = maximum_difference.max(difference);
        maximum_bound = maximum_bound.max(bound);
        assert!(
            difference <= bound,
            "{name} differs: expected={expected}, actual={actual}, diff={difference}, bound={bound}"
        );
    }
    eprintln!(
        "[native-parity] {name}: max_abs_diff={maximum_difference:.3e}, max_bound={maximum_bound:.3e}"
    );
}

/// 2 本の値列が有限で、最大絶対差が `expected` の最大絶対値の `relative` 倍以内か。
#[cfg(feature = "native")]
fn assert_states_close(what: &str, actual: &[f32], expected: &[f32], relative: f32) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    let mut scale = 0.0_f32;
    let mut max_diff = 0.0_f32;
    for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && e.is_finite(),
            "{what}[{index}] not finite: {a} vs {e}"
        );
        scale = scale.max(e.abs());
        max_diff = max_diff.max((a - e).abs());
    }
    assert!(
        max_diff <= relative * scale.max(f32::MIN_POSITIVE),
        "{what}: max diff {max_diff:e} (scale {scale:e})"
    );
}

#[cfg(feature = "native")]
#[test]
fn ft_row_lr_mults_scale_only_the_selected_real_rows() -> Result<(), Box<dyn std::error::Error>> {
    use crate::arch::RANGER_K;

    let context = test_cuda_context_reserving_gib(2)?;
    let standard = LayerStackTestOptions::standard();
    let full = FeatureSet::HalfKaHmMerged
        .spec()
        .with_threat_profile(ThreatProfile::CrossSide);
    let compact = full.with_ft_factorize().with_threat_width(32);
    let compact_precision = PrecisionFlags {
        ft_fp16: true,
        ft_fp16_out: true,
        fp16_opt_state: true,
        ..PrecisionFlags::default()
    };
    for (feature_set, precision, optimizer) in [
        (
            full.with_ft_factorize(),
            PrecisionFlags::default(),
            OptimizerKind::RAdam,
        ),
        (
            full,
            PrecisionFlags {
                ft_fp16: true,
                ..PrecisionFlags::default()
            },
            OptimizerKind::RAdam,
        ),
        (compact, compact_precision, OptimizerKind::Sgd),
        // Compact FT norms reduce partitions in a fixed order for bitwise comparisons.
        (compact, compact_precision, OptimizerKind::Ranger),
    ] {
        let optim_groups =
            OptimGroupConfig::resolve(0.125, None, None, None, Some(2.0), None, None);
        let lookahead = optimizer == OptimizerKind::Ranger;
        let step_count = if lookahead { RANGER_K } else { 1 };
        let options = LayerStackTestOptions {
            feature_set,
            precision,
            optimizer,
            optim_groups,
            norm_loss_factor: lookahead.then_some(1.0e-2),
            ..standard
        };
        let ft_out = options.ft_out;
        let base_rows = feature_set.base_ft_in();
        let (threat_start, _) = feature_set.ft_row_layout(base_rows, ft_out);
        let (active_threat_start, threat_width) = feature_set.ft_row_layout(base_rows + 1, ft_out);
        let real_end = feature_set.ft_weight_len(ft_out);
        let batch = ft_lr_test_batch(feature_set, base_rows + 1);
        let mut initial = None;
        let mut run = |piece, threat| -> Result<_, Box<dyn std::error::Error>> {
            let options = LayerStackTestOptions {
                optim_groups: optim_groups.with_ft_row_lr_mults(piece, threat),
                ..options
            };
            let mut trainer = create_layerstack_trainer_with_options(&context, true, options)?;
            // Exercise lookahead on the first update so all runs use identical gradients.
            trainer.set_step_count_for_test(step_count - 1);
            if initial.is_none() {
                let (_, groups) = trainer.raw_checkpoint_state_to_host()?;
                let (_, (weights, ..)) = groups.into_iter().next().unwrap();
                initial = Some(weights);
            }
            trainer.step(&batch.as_ref(), 1.0e-2, 0.0, SMOKE_LOSS_WRM)?;
            let (step, groups) = trainer.raw_checkpoint_state_to_host()?;
            assert_eq!(step, step_count);
            let (name, ft) = groups.into_iter().next().unwrap();
            assert_eq!(name, "ft_w");
            let (forward, _) = trainer.ft_forward_state_to_host_for_test()?;
            trainer.sync_ft_forward_weights()?;
            let (refolded, _) = trainer.ft_forward_state_to_host_for_test()?;
            assert_ft_bits(forward.as_deref().unwrap(), refolded.as_deref().unwrap());
            Ok((ft, forward.unwrap()))
        };
        let ((weights, m, v, slow), forward) = run(None, None)?;
        let ((ones, ones_m, ones_v, ones_slow), ones_forward) = run(Some(1.0), Some(1.0))?;
        for (a, b) in [
            (&weights, &ones),
            (&m, &ones_m),
            (&v, &ones_v),
            (&slow, &ones_slow),
            (&forward, &ones_forward),
        ] {
            assert_ft_bits(a, b);
        }
        assert!(m[..ft_out].iter().any(|&value| value != 0.0));
        assert!(
            m[active_threat_start..active_threat_start + threat_width]
                .iter()
                .any(|&value| value != 0.0)
        );

        let ((piece_zero, piece_m, piece_v, piece_slow), _) = run(Some(0.0), None)?;
        let ((threat_small, threat_m, threat_v, threat_slow), _) = run(None, Some(0.125))?;
        let initial = initial.unwrap();
        assert_ft_bits(&piece_m, &m);
        assert_ft_bits(&threat_m, &m);
        assert_ft_bits(&piece_v, &v);
        assert_ft_bits(&threat_v, &v);
        assert!(weights[..threat_start] != initial[..threat_start]);
        assert!(piece_zero[..threat_start] != weights[..threat_start]);
        assert_ft_bits(&piece_zero[threat_start..], &weights[threat_start..]);
        assert_ft_bits(&threat_small[..threat_start], &weights[..threat_start]);
        assert_ft_bits(&threat_small[real_end..], &weights[real_end..]);
        assert!(threat_small[threat_start..real_end] != weights[threat_start..real_end]);
        if lookahead {
            assert_ft_bits(&slow, &weights);
            assert_ft_bits(&piece_slow, &piece_zero);
            assert_ft_bits(&threat_slow, &threat_small);
            continue;
        }
        assert_ft_bits(&piece_zero[..threat_start], &initial[..threat_start]);
        let mut changed = false;
        for index in threat_start..real_end {
            let before = f64::from(initial[index]);
            let full_update = f64::from(weights[index]) - before;
            let scaled_update = f64::from(threat_small[index]) - before;
            changed |= scaled_update != 0.0;
            let tolerance = 3.0 * f64::from(f32::EPSILON) * before.abs().max(full_update.abs());
            assert!(
                (scaled_update - full_update * 0.125).abs() <= tolerance,
                "Threat element {index}: update {scaled_update} instead of {}",
                full_update * 0.125
            );
        }
        assert!(changed);
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn ft_piece_lr_mult_covers_all_effect_bucket_rows() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context_reserving_gib(2)?;
    let standard = LayerStackTestOptions::standard();
    let effect = standard
        .feature_set
        .with_effect_bucket_config(EffectBucketConfig::KINGFIXED_2X2);
    let optim_groups = OptimGroupConfig::resolve(0.125, None, None, None, None, None, None);
    for feature_set in [effect, effect.with_ft_factorize()] {
        let options = LayerStackTestOptions {
            feature_set,
            optimizer: OptimizerKind::RAdam,
            optim_groups,
            ..standard
        };
        let real_end = feature_set.ft_weight_len(options.ft_out);
        let batch = ft_lr_test_batch(feature_set, feature_set.ft_in() - 1);
        let run = |piece, fused| -> Result<_, Box<dyn std::error::Error>> {
            let options = LayerStackTestOptions {
                optim_groups: optim_groups.with_ft_row_lr_mults(piece, None),
                ..options
            };
            let mut trainer = create_layerstack_trainer_with_options(&context, true, options)?;
            trainer.set_ft_fused_optimizer_enabled_for_test(fused);
            let (_, mut groups) = trainer.raw_checkpoint_state_to_host()?;
            let (_, (before, ..)) = groups.remove(0);
            trainer.step(&batch.as_ref(), 1.0e-2, 0.0, SMOKE_LOSS_WRM)?;
            let (_, mut groups) = trainer.raw_checkpoint_state_to_host()?;
            let (_, (after, ..)) = groups.remove(0);
            if feature_set.ft_factorize() {
                let (forward, _) = trainer.ft_forward_state_to_host_for_test()?;
                trainer.sync_ft_forward_weights()?;
                let (refolded, _) = trainer.ft_forward_state_to_host_for_test()?;
                assert_ft_bits(forward.as_deref().unwrap(), refolded.as_deref().unwrap());
            }
            Ok((before, after))
        };
        let (_, baseline) = run(None, true)?;
        let (before, scaled) = run(Some(0.0), true)?;
        assert_ft_bits(&scaled[..real_end], &before[..real_end]);
        assert_ft_bits(&scaled[real_end..], &baseline[real_end..]);
        // Decoupled decay updates even rows absent from the batch.
        for (row, (scaled, baseline)) in scaled[..real_end]
            .chunks_exact(options.ft_out)
            .zip(baseline[..real_end].chunks_exact(options.ft_out))
            .enumerate()
        {
            assert_ne!(scaled, baseline, "effect bucket FT row {row}");
        }
        if !feature_set.ft_factorize() {
            let (_, unfused) = run(Some(0.0), false)?;
            assert_ft_bits(&scaled, &unfused);
        }
    }
    Ok(())
}

#[cfg(feature = "native")]
fn ft_lr_test_batch(
    feature_set: shogi_features::FeatureSetSpec,
    nstm_feature: usize,
) -> crate::trainer_common::BatchDataOwned {
    let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, feature_set);
    // One contributor per active feature makes the gradient independent of reduction order.
    batch.stm_indices.fill(-1);
    batch.nstm_indices.fill(-1);
    batch.nnz.fill(0);
    batch.nnz[0] = 1;
    batch.stm_indices[0] = 0;
    batch.nstm_indices[0] = nstm_feature as i32;
    batch.score.fill(200.0);
    batch.wdl.fill(1.0);
    batch
}

#[cfg(feature = "native")]
fn assert_ft_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "FT element {index}");
    }
}

#[cfg(feature = "native")]
#[test]
fn fused_ft_norm_and_radam_match_separate_bits() -> Result<(), Box<dyn std::error::Error>> {
    use crate::kernel_module::load_kernel_module_with_fallback;
    use crate::trainer_common::cfg_1d;
    use crate::trainer_layerstack::{FT_FUSED_NORM_LOSS, ft_fused_launch_config};
    use gpu_runtime::{DeviceBuffer, cuda_launch};

    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    let width = 1536_usize;
    let rows = 17_usize;
    let n = width * rows;
    let values = |len, seed| {
        (0..len)
            .map(|i: usize| ((i * seed % 997) as f32 + 1.0) / 991.0)
            .collect::<Vec<_>>()
    };
    let initial = values(n, 23_usize);
    let gradient = values(n, 47);
    let grad = DeviceBuffer::from_host(&stream, &gradient)?;
    let norms = DeviceBuffer::from_host(&stream, &values(width, 71))?;
    let unused = DeviceBuffer::from_host(&stream, &[0_u32])?;
    let sums = DeviceBuffer::from_host(&stream, &[0_f64])?;
    let bits = |data: Vec<f32>| data.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    for flags in [0, FT_FUSED_NORM_LOSS] {
        let w = DeviceBuffer::from_host(&stream, &initial)?;
        let m = DeviceBuffer::from_host(&stream, &initial)?;
        let v = DeviceBuffer::from_host(&stream, &initial)?;
        let reference = DeviceBuffer::from_host(&stream, &initial)?;
        let rm = DeviceBuffer::from_host(&stream, &initial)?;
        let rv = DeviceBuffer::from_host(&stream, &initial)?;
        // SAFETY: all weight and state buffers span complete aligned rows. Mask, fold,
        // slow, forward and sum pointers are unused with these flags.
        unsafe {
            cuda_launch! {
                kernel: ft_fused_optimizer_step, stream: stream, module: module,
                config: ft_fused_launch_config(n, width)?,
                args: [slice(w), slice(m), slice(v), slice(grad), slice(unused),
                       slice(norms), slice(sums), slice(unused), 0_u32, slice(unused),
                       slice(unused), slice(unused), 0_u64, 0_u64, width as u32, width as u32, 0_u32, 0_u32,
                       0_u64, n as u64, 0.012_f32, 0.017_f32, 1.0e-8_f32,
                       0.003_f32, 0.9_f32, 1_i32, 0.006_f32, 0.9_f32, 0.999_f32,
                       1.0e-8_f32, -f32::MAX, f32::MAX, 1.0_f32, 1.0_f32, 0.5_f32, flags]
            }?;
            if flags != 0 {
                cuda_launch! {
                    kernel: norm_loss_apply, stream: stream, module: module, config: cfg_1d(n),
                    args: [slice(reference), slice(norms), 0.017_f32, 0.012_f32, 1.0e-8_f32,
                           width as u32, 1_u32, width as u32, rows as u32]
                }?;
            }
            cuda_launch! {
                kernel: radam_step, stream: stream, module: module, config: cfg_1d(n),
                args: [slice(reference), slice(rm), slice(rv), slice(grad),
                       0.003_f32, 0.9_f32, 1_i32, 0.006_f32, 0.9_f32, 0.999_f32,
                       1.0e-8_f32, -f32::MAX, f32::MAX, n as u32]
            }?;
        }
        for (actual, expected) in [(&w, &reference), (&m, &rm), (&v, &rv)] {
            assert_eq!(
                bits(actual.to_host_vec(&stream)?),
                bits(expected.to_host_vec(&stream)?)
            );
        }
        assert_eq!(bits(grad.to_host_vec(&stream)?), bits(gradient.clone()));
    }
    Ok(())
}

/// `ft_fused_optimizer_step` と、norm-loss / RAdam / lookahead / fold を別々に launch する経路が
/// 同じ学習状態 (master・moment・slow・device 上の mirror / comb・勾配 buffer) を作ることを、
/// lookahead を跨ぐ step 数で確かめる。2 種の batch を交互に流し、batch に出ない FT 行 (fused 経路は
/// 勾配を書かず 0 として扱う) の集合を step ごとに変える。nstm 側 sparse backward の atomicAdd
/// 順序で勾配が揺れるため、bit 一致ではなく小さい相対 tolerance で比べる。
#[cfg(feature = "native")]
#[test]
fn fused_ft_optimizer_matches_separate_launches() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context_reserving_gib(4)?;
    let standard = LayerStackTestOptions::standard();
    let fp32 = PrecisionFlags::default();
    let all_optim = PrecisionFlags {
        tf32: true,
        ft_fp16: true,
        ft_fp16_out: true,
        fp16_opt_state: true,
        ft_state_host: false,
    };
    let fp16_weights_only = PrecisionFlags {
        ft_fp16: true,
        ..PrecisionFlags::default()
    };
    let norm = Some(1.0e-2);
    let ranger = OptimizerKind::Ranger;
    let hm_factorized = FeatureSet::HalfKaHmMerged.spec().with_ft_factorize();
    let threat_factorized = standard
        .feature_set
        .with_threat_profile(ThreatProfile::CrossSide)
        .with_ft_factorize();
    let effect_pool = standard
        .feature_set
        .with_effect_bucket_config(EffectBucketConfig::KINGFIXED_2X2)
        .with_ft_factorize_mode(FtFactorizeMode::PoolEffectBuckets);
    let effect_per_bucket = standard
        .feature_set
        .with_effect_bucket_config(EffectBucketConfig::KINGFIXED_2X2)
        .with_ft_factorize_mode(FtFactorizeMode::PerEffectBucket);
    let plain = standard.feature_set;
    let configs = [
        ("hm-factorized-fp32", hm_factorized, fp32, ranger, norm),
        (
            "hm-factorized-all-optim",
            hm_factorized,
            all_optim,
            ranger,
            norm,
        ),
        (
            "threat-factorized-all-optim",
            threat_factorized,
            all_optim,
            ranger,
            norm,
        ),
        (
            "full-threat-factorized-all-optim",
            FeatureSet::HalfKaHmMerged
                .spec()
                .with_threat_profile(ThreatProfile::Full)
                .with_ft_factorize(),
            all_optim,
            ranger,
            norm,
        ),
        (
            "threat-factorized-fp32",
            threat_factorized,
            fp32,
            ranger,
            norm,
        ),
        (
            "effect-pool-all-optim",
            effect_pool,
            all_optim,
            ranger,
            norm,
        ),
        (
            "effect-per-bucket-fp32",
            effect_per_bucket,
            fp32,
            ranger,
            norm,
        ),
        (
            "partial-factorized-fp32",
            threat_factorized.with_threat_width(32),
            fp32,
            ranger,
            norm,
        ),
        (
            "partial-factorized-all-optim",
            threat_factorized.with_threat_width(32),
            all_optim,
            ranger,
            norm,
        ),
        (
            "partial-factorized-unaligned-base",
            threat_factorized.with_threat_width(56),
            fp32,
            ranger,
            norm,
        ),
        (
            "partial-no-factorizer",
            standard
                .feature_set
                .with_threat_profile(ThreatProfile::CrossSide)
                .with_threat_width(32),
            fp32,
            ranger,
            norm,
        ),
        (
            "partial-no-factorizer-half",
            standard
                .feature_set
                .with_threat_profile(ThreatProfile::CrossSide)
                .with_threat_width(32),
            all_optim,
            ranger,
            norm,
        ),
        ("plain-fp16-mirror", plain, fp16_weights_only, ranger, norm),
        ("plain-all-optim-mirror", plain, all_optim, ranger, norm),
        ("plain-fp32-radam", plain, fp32, OptimizerKind::RAdam, None),
        (
            "partial-factorized-radam",
            threat_factorized.with_threat_width(32),
            fp32,
            OptimizerKind::RAdam,
            norm,
        ),
        (
            "partial-factorized-sgd",
            threat_factorized.with_threat_width(32),
            fp32,
            OptimizerKind::Sgd,
            norm,
        ),
    ];
    for (name, feature_set, precision, optimizer, norm_loss_factor) in configs {
        let options = LayerStackTestOptions {
            feature_set,
            precision,
            optimizer,
            norm_loss_factor,
            ..standard
        };
        let mut fused = create_layerstack_trainer_with_options(&context, true, options)?;
        let mut separate = create_layerstack_trainer_with_options(&context, true, options)?;
        separate.set_ft_fused_optimizer_enabled_for_test(false);
        if feature_set.threat_width(options.ft_out) != options.ft_out && !precision.ft_fp16 {
            fused.configure_qat(Some(crate::qat::QatMode::Dense))?;
            separate.configure_qat(Some(crate::qat::QatMode::Dense))?;
        }
        assert_eq!(
            fused.raw_checkpoint_state_to_host()?,
            separate.raw_checkpoint_state_to_host()?,
            "{name}: initial state differs"
        );

        let ft_in = options.feature_set.ft_in() as i32;
        let batches = [0, ft_in / 2].map(|shift| {
            let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
            for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
                *bucket = (row % options.num_buckets) as i32;
            }
            for index in batch
                .stm_indices
                .iter_mut()
                .chain(batch.nstm_indices.iter_mut())
            {
                *index = (*index + shift) % ft_in;
            }
            batch.score.fill(70.0);
            batch.wdl.fill(0.6);
            batch
        });
        for step in 0..7 {
            let batch = batches[step % 2].as_ref();
            let _ = fused.step(&batch, 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
            let _ = separate.step(&batch, 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
        }
        if norm_loss_factor.is_some() {
            assert!(
                fused.ft_fused_norm_sums_to_host_for_test()?.is_some(),
                "{name}: expected fused FT update"
            );
        }
        let (fused_steps, fused_groups) = fused.raw_checkpoint_state_to_host()?;
        let (separate_steps, separate_groups) = separate.raw_checkpoint_state_to_host()?;
        assert_eq!(fused_steps, separate_steps);
        for ((group, a), (_, b)) in fused_groups.iter().zip(&separate_groups) {
            for (part, x, y) in [
                ("w", &a.0, &b.0),
                ("m", &a.1, &b.1),
                ("v", &a.2, &b.2),
                ("slow", &a.3, &b.3),
            ] {
                assert_states_close(&format!("{name}: {group}.{part}"), x, y, 1.0e-5);
            }
        }
        let (fused_forward, fused_grad) = fused.ft_forward_state_to_host_for_test()?;
        let (separate_forward, separate_grad) = separate.ft_forward_state_to_host_for_test()?;
        assert_eq!(
            fused_forward.is_some(),
            separate_forward.is_some(),
            "{name}: forward buffer"
        );
        if let (Some(f), Some(s)) = (&fused_forward, &separate_forward) {
            assert_states_close(&format!("{name}: forward weights"), f, s, 1.0e-3);
        }
        assert_states_close(
            &format!("{name}: ft gradient"),
            &fused_grad,
            &separate_grad,
            1.0e-4,
        );
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn skewed_bucket_weight_gradients_match_cpu() -> Result<(), Box<dyn std::error::Error>> {
    assert_skewed_bucket_weight_gradients_match_cpu(&[2, 8])
}

#[cfg(feature = "native")]
#[test]
fn native_bucket_capacity_matches_host() -> Result<(), Box<dyn std::error::Error>> {
    assert_skewed_bucket_weight_gradients_match_cpu(&[32, crate::arch::MAX_SUPPORTED_NUM_BUCKETS])
}

#[cfg(feature = "native")]
fn assert_skewed_bucket_weight_gradients_match_cpu(
    bucket_counts: &[usize],
) -> Result<(), Box<dyn std::error::Error>> {
    use gpu_kernels::layerstack::dense_mm_bucket::dense_mm_bwd_weight_bucket_cpu;

    const ROWS: usize = 48;
    let context = test_cuda_context()?;
    for &num_buckets in bucket_counts {
        for tf32 in [false, true] {
            let options = LayerStackTestOptions {
                num_buckets,
                precision: PrecisionFlags {
                    tf32,
                    ..PrecisionFlags::default()
                },
                ..LayerStackTestOptions::standard()
            };
            let mut trainer = create_layerstack_trainer_with_batch(&context, true, options, ROWS)?;
            trainer.set_skip_optimizer_for_test(true);

            let last_bucket = num_buckets - 1;
            let mut batch = BatchData::smoke_dummy(ROWS, options.feature_set);
            // 先頭 bucket の 1 行で alignment gap を作り、末尾の 47 行は 3 block にまたがる。
            batch.bucket_idx.fill(last_bucket as i32);
            batch.bucket_idx[ROWS / 2] = 0;
            batch.score.fill(200.0);
            batch.wdl.fill(0.8);
            trainer.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;

            for (layer, data) in ["L2", "L3"]
                .into_iter()
                .zip(trainer.l2_l3_weight_grads_to_host_for_test()?)
            {
                // 各精度で実際に kernel に渡された行順と値を使い、bucket ごとの和を検証する。
                let in_dim = data.input.len() / ROWS;
                let out_dim = data.output_grad.len() / ROWS;
                let cells = in_dim * out_dim;
                let mut expected = vec![0.0; num_buckets * cells];
                dense_mm_bwd_weight_bucket_cpu(
                    &data.input,
                    &data.output_grad,
                    &batch.bucket_idx,
                    &mut expected,
                    ROWS,
                    in_dim,
                    out_dim,
                    num_buckets,
                );
                assert_eq!(data.weight_grad.len(), expected.len());
                for (bucket, (actual, expected)) in data
                    .weight_grad
                    .chunks_exact(cells)
                    .zip(expected.chunks_exact(cells))
                    .enumerate()
                {
                    let label =
                        format!("{layer}, buckets={num_buckets}, tf32={tf32}, bucket={bucket}");
                    if bucket == 0 || bucket == last_bucket {
                        assert!(
                            expected.iter().any(|&g| g != 0.0),
                            "{label}: zero reference gradient"
                        );
                        assert_states_close(&label, actual, expected, 1.0e-5);
                    } else {
                        assert!(
                            actual.iter().all(|&g| g == 0.0),
                            "{label}: nonzero empty-bucket gradient"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// FP32 の sparse FT backward (inverse-index gather) が書く `ft_w_grad` が、host で
/// `dft_stm` / `dft_nstm` を各局面の active feature 行へ足し込んだ値と一致すること。
/// `ft_in` が 1 block あたりの feature 数で割り切れない構成も含める。
#[cfg(feature = "native")]
#[test]
fn ft_sparse_backward_gradient_matches_host_sum() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let standard = LayerStackTestOptions::standard();
    let configs = [
        ("halfkp", standard.feature_set),
        ("halfka-hm", FeatureSet::HalfKaHmMerged.spec()),
        (
            "threat",
            standard
                .feature_set
                .with_threat_profile(ThreatProfile::CrossSide),
        ),
    ];
    assert!(
        configs
            .iter()
            .any(|(_, feature_set)| feature_set.ft_in() % 4 != 0),
        "no configuration leaves a partial feature block"
    );
    for ((name, feature_set), fused) in configs
        .into_iter()
        .flat_map(|config| [(config, false), (config, true)])
    {
        let options = LayerStackTestOptions {
            feature_set,
            ..standard
        };
        let mut trainer = create_layerstack_trainer_with_options(&context, true, options)?;
        // optimizer kernel は読んだ勾配を 0 に戻すので backward までで止める。fused optimizer が
        // 有効だと batch に出ない行は書かれず、test hook がその行を 0 として返す。
        trainer.set_ft_fused_optimizer_enabled_for_test(fused);
        trainer.set_skip_optimizer_for_test(true);
        let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, feature_set);
        batch.nnz[1] = 0;
        batch.nnz[2] = 3;
        let _ = trainer.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
        let (dft_stm, dft_nstm) = trainer.ft_output_grads_to_host_for_test(SMOKE_BATCH)?;
        let (_, grad) = trainer.ft_forward_state_to_host_for_test()?;
        let (ft_in, ft_out, max_active) = (
            feature_set.ft_in(),
            options.ft_out,
            feature_set.max_active(),
        );
        let mut expected = vec![0.0_f64; ft_in * ft_out];
        let mut magnitude = vec![0.0_f64; ft_in * ft_out];
        for (indices, dft) in [
            (&batch.stm_indices, &dft_stm),
            (&batch.nstm_indices, &dft_nstm),
        ] {
            for position in 0..SMOKE_BATCH {
                let row = &dft[position * ft_out..][..ft_out];
                for &feature in &indices[position * max_active..][..batch.nnz[position] as usize] {
                    let Ok(feature) = usize::try_from(feature) else {
                        continue;
                    };
                    for (column, &value) in row.iter().enumerate() {
                        expected[feature * ft_out + column] += f64::from(value);
                        magnitude[feature * ft_out + column] += f64::from(value).abs();
                    }
                }
            }
        }
        assert!(
            magnitude.iter().any(|&m| m > 0.0),
            "{name}: backward produced no FT gradient"
        );
        // f32 で n 項を足す誤差は項の絶対値和の n * 2^-24 程度に収まる。
        for (cell, ((&got, &want), &bound)) in grad[..ft_in * ft_out]
            .iter()
            .zip(&expected)
            .zip(&magnitude)
            .enumerate()
        {
            assert!(
                (f64::from(got) - want).abs() <= 1.0e-5 * bound,
                "{name} (fused {fused}): feature {} column {}: {got} vs {want}",
                cell / ft_out,
                cell % ft_out
            );
        }
    }
    Ok(())
}

/// FT 活性勾配の kernel が L1 入力勾配をその場で計算しても、FP32 の L1 入力勾配を buffer に
/// 書いてから読む経路と bit 単位で同じ勾配になること。tf32 でも本番は L1 入力勾配を f32 で
/// 計算するので、参照は精度 flag によらず FP32 経路。無効な bucket の行は共有重みだけで計算する。
#[cfg(feature = "native")]
#[test]
fn ft_post_grad_from_l1_matches_materialized_l1_input_gradient()
-> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let standard = LayerStackTestOptions::standard();
    let all_optim = PrecisionFlags {
        tf32: true,
        ft_fp16: true,
        ft_fp16_out: true,
        fp16_opt_state: true,
        ft_state_host: false,
    };
    for (name, precision, l1_out) in [8, 15, 16, 24, 32, 33, 48, 49, 56, 64]
        .into_iter()
        .flat_map(|l1_out| {
            [
                (format!("fp32-{l1_out}"), PrecisionFlags::default(), l1_out),
                (format!("all-optim-{l1_out}"), all_optim, l1_out),
            ]
        })
    {
        let options = LayerStackTestOptions {
            precision,
            l1_out,
            num_buckets: 4,
            ..standard
        };
        let mut trainer = create_layerstack_trainer_with_options(&context, true, options)?;
        trainer.set_skip_optimizer_for_test(true);
        let mut net = trainer.to_layerstack_weights()?;
        for (i, w) in net.l1_shared_weight.iter_mut().enumerate() {
            *w = ((i % 23) as f32 - 11.0) * 0.004;
        }
        trainer.load_layerstack_weights(&net)?;
        trainer.sync_ft_forward_weights()?;
        let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
        batch.bucket_idx = (0..SMOKE_BATCH as i32)
            .map(|r| [3, 0, 2, 0, 1, 4, -1][r as usize % 7])
            .collect();
        let _ = trainer.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
        let (production, reference, nonzero) =
            trainer.ft_post_grad_materialized_reference_bits_for_test(SMOKE_BATCH)?;
        assert!(nonzero > 0, "{name}: FT activation gradient is all zero");
        assert_eq!(
            production, reference,
            "{name}: FT activation gradient differs"
        );
    }
    Ok(())
}

/// FP32 の L1 forward が、bucket の項と shared の項をそれぞれ入力の昇順に足した値と bit 単位で
/// 同じ `l1_total` を書くこと。無効な bucket の行と、16 で割り切れない出力数 (out-tile の端) を
/// 含める。
#[cfg(feature = "native")]
#[test]
fn l1_forward_sorted_matches_sequential_reference() -> Result<(), Box<dyn std::error::Error>> {
    // HalfKP の FT 行は約 12.5 万で、ft_out 512 の trainer (重み・勾配・optimizer 状態) は約 1.5 GB。
    let context = test_cuda_context_reserving_gib(2)?;
    let standard = LayerStackTestOptions::standard();
    // Several 16-row tiles per bucket, plus the padding rows at each bucket's end.
    let batch_size = 256;
    for (ft_out, l1_out) in [(128, 16), (512, 33)] {
        let options = LayerStackTestOptions {
            ft_out,
            l1_out,
            num_buckets: 4,
            ..standard
        };
        let mut trainer =
            create_layerstack_trainer_with_batch(&context, true, options, batch_size)?;
        trainer.set_skip_optimizer_for_test(true);
        // The shared L1 bias starts at zero; give both biases nonzero values so that every term
        // of the sum is exercised.
        let mut net = trainer.to_layerstack_weights()?;
        for (i, b) in net.l1_b.iter_mut().enumerate() {
            *b = (i as f32 - 20.0) * 0.013;
        }
        for (i, b) in net.l1_shared_bias.iter_mut().enumerate() {
            *b = (i as f32 - 7.5) * 0.021;
        }
        trainer.load_layerstack_weights(&net)?;
        trainer.sync_ft_forward_weights()?;
        let mut batch = BatchData::smoke_dummy(batch_size, options.feature_set);
        batch.bucket_idx = (0..batch_size as i32)
            .map(|r| [3, 0, 2, 0, 1, 4, -1][r as usize % 7])
            .collect();
        let _ = trainer.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
        let name = format!("ft_out {ft_out}, l1_out {l1_out}");
        let (production, reference, nonzero) =
            trainer.l1_total_sequential_reference_bits_for_test(batch_size)?;
        assert!(nonzero > 0, "{name}: l1_total is all zero");
        assert_eq!(production, reference, "{name}: l1_total differs");
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn ft_post_sorted_matches_original_order() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context_reserving_gib(2)?;
    let batch_size = 256;
    for fp16 in [false, true] {
        let options = LayerStackTestOptions {
            ft_out: 512,
            num_buckets: 4,
            precision: PrecisionFlags {
                ft_fp16: fp16,
                ft_fp16_out: fp16,
                ..PrecisionFlags::default()
            },
            ..LayerStackTestOptions::standard()
        };
        let mut trainer =
            create_layerstack_trainer_with_batch(&context, true, options, batch_size)?;
        trainer.set_skip_optimizer_for_test(true);
        for (pattern, rows) in [(0, batch_size), (1, batch_size), (2, batch_size), (1, 16)] {
            let mut batch = BatchData::smoke_dummy(rows, options.feature_set);
            batch.bucket_idx = (0..rows)
                .map(|r| match pattern {
                    0 => (r % 4) as i32,
                    1 => [3, 0, 2, 0, 1, 4, -1][r % 7],
                    _ => 0,
                })
                .collect();
            let _ = trainer.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
            let (production, reference, nonzero) =
                trainer.ft_post_sorted_reference_bits_for_test(rows)?;
            assert!(
                nonzero > 0,
                "fp16={fp16}, pattern={pattern}: FT post is all zero"
            );
            assert_eq!(production, reference, "fp16={fp16}, pattern={pattern}");
        }
    }
    Ok(())
}

/// f16 勾配の sparse backward gather が、本番の起動形状 (1 thread 2 列) でも 1 thread 1 列でも
/// bit 単位で同じ勾配を書くこと (overwrite / active overwrite / add の 3 種、書き込み先は
/// 0 以外の値で初期化)。
#[cfg(feature = "native")]
#[test]
fn ft_gather_fp16_pair_columns_match_single_columns() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let standard = LayerStackTestOptions::standard();
    let all_optim = PrecisionFlags {
        tf32: true,
        ft_fp16: true,
        ft_fp16_out: true,
        fp16_opt_state: true,
        ft_state_host: false,
    };
    // ft_out 256 で列 slice が複数になる。factorizer の仮想行は gather の起動形状に関係しない。
    for (name, feature_set, ft_out) in [("halfka-hm", FeatureSet::HalfKaHmMerged.spec(), 256)] {
        let options = LayerStackTestOptions {
            feature_set,
            precision: all_optim,
            ft_out,
            ..standard
        };
        let mut trainer = create_layerstack_trainer_with_options(&context, true, options)?;
        let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, feature_set);
        // 1 feature を全局面の nstm に出し、4 本の部分和を回す unroll 部と端数を通す。
        let max_active = feature_set.max_active();
        let shared_feature = batch.nstm_indices[0];
        for position in 1..SMOKE_BATCH - 1 {
            batch.nstm_indices[position * max_active] = shared_feature;
        }
        let _ = trainer.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
        for (variant, (pairs, single, changed)) in trainer
            .ft_gather_fp16_shapes_for_test()?
            .into_iter()
            .enumerate()
        {
            assert!(changed > 0, "{name}: variant {variant} wrote no cell");
            assert_eq!(pairs, single, "{name}: variant {variant} differs");
        }
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn ft_gather_fp16_prefetch_matches_cpu_bits() -> Result<(), Box<dyn std::error::Error>> {
    use gpu_runtime::{DeviceBuffer, LaunchConfig, cuda_launch};

    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = crate::kernel_module::load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    let rows = 128_u32;
    let scale = 0.000091_827_f32;
    let offsets = [0_u32, 0, 0, 11, 40];
    let positions: Vec<u32> = (0..40).map(|i| i * 7 % 31).collect();
    let gradients: Vec<f16> = (0..31 * rows)
        .map(|i| f16::from_bits((((i / 5) % 2) << 15 | (i * 277 % 0x7c00)) as u16))
        .collect();
    let position_dev = DeviceBuffer::from_host(&stream, &positions)?;
    let offset_dev = DeviceBuffer::from_host(&stream, &offsets)?;
    let gradient_dev = DeviceBuffer::from_host(&stream, &gradients)?;
    let active = [0_u32, 1, 1, 1];
    let mask = DeviceBuffer::from_host(&stream, &active)?;
    let stale = -1.25_f32;
    let features = active.len() as u32;
    let initial = vec![stale; (features * rows) as usize];
    let result = DeviceBuffer::from_host(&stream, &initial)?;
    let config = LaunchConfig {
        grid_dim: (2, 1, 1),
        block_dim: (64, 2, 1),
        shared_mem_bytes: 0,
    };
    let mut expected = initial;
    for pass in 0..3 {
        // SAFETY: the inverse index and mask cover all features, and each pair fits in a row.
        unsafe {
            match pass {
                0 => cuda_launch! {
                    kernel: gather_and_sum_per_feature_overwrite_fp16_active, stream: stream, module: module,
                    config: config, args: [slice(gradient_dev), slice(position_dev), slice(offset_dev),
                                           slice(result), slice(mask), features, rows, scale]
                },
                1 => cuda_launch! {
                    kernel: gather_and_sum_per_feature_add_fp16, stream: stream, module: module,
                    config: config, args: [slice(gradient_dev), slice(position_dev), slice(offset_dev),
                                           slice(result), features, rows, scale]
                },
                _ => cuda_launch! {
                    kernel: gather_and_sum_per_feature_overwrite_fp16, stream: stream, module: module,
                    config: config, args: [slice(gradient_dev), slice(position_dev), slice(offset_dev),
                                           slice(result), features, rows, scale]
                },
            }?;
        }
        let actual = result.to_host_vec(&stream)?;
        for (feature, bounds) in offsets.windows(2).enumerate() {
            let list = &positions[bounds[0] as usize..bounds[1] as usize];
            for row in 0..rows as usize {
                let mut sums = [0.0_f32; 4];
                let groups = list.chunks_exact(4);
                let tail = groups.remainder();
                for group in groups {
                    for (sum, &position) in sums.iter_mut().zip(group) {
                        *sum += gradients[position as usize * rows as usize + row] as f32;
                    }
                }
                for &position in tail {
                    sums[0] += gradients[position as usize * rows as usize + row] as f32;
                }
                let sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
                let dst = feature * rows as usize + row;
                match pass {
                    0 if active[feature] == 0 => {}
                    1 if sum != 0.0 => expected[dst] += sum * scale,
                    1 => {}
                    _ => expected[dst] = sum * scale,
                }
                assert_eq!(
                    actual[dst].to_bits(),
                    expected[dst].to_bits(),
                    "pass {pass}, feature {feature}, column {row}"
                );
            }
        }
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn full_threat_wide_forward_matches_reference_bits() -> Result<(), Box<dyn std::error::Error>> {
    use crate::trainer_common::cfg_1d;
    use gpu_runtime::{DeviceBuffer, cuda_launch};

    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = crate::kernel_module::load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    let (batch, rows, columns, stride) = (5_u32, 1536_u32, 7_u32, 7_u32);
    let weights = DeviceBuffer::from_host(
        &stream,
        &(0..rows * columns)
            .map(|i| [8192.0, 0.000_5, -8192.0, -1.0, 4.0][i as usize % 5] as f16)
            .collect::<Vec<_>>(),
    )?;
    let indices = DeviceBuffer::from_host(
        &stream,
        &[
            5_i32, 0, 6, -1, 5, 4, 9, -9, -9, -9, -9, -9, -9, -9, -1, 6, 0, -9, -9, -9, -9, 4, 4,
            2, -9, -9, -9, -9, 3, -9, -9, -9, -9, -9, -9,
        ],
    )?;
    let counts = DeviceBuffer::from_host(&stream, &[7_i32, 0, 3, 3, 1])?;
    let order = DeviceBuffer::from_host(&stream, &[4_i32, 3, 0, 1, 2, 7, 6, 8, 9, 5])?;
    for order_base in [0_u32, batch] {
        let size = (batch * rows + 3) as usize;
        let expected = DeviceBuffer::from_host(&stream, &vec![f16::NEG_INFINITY; size])?;
        let actual = DeviceBuffer::from_host(&stream, &vec![f16::INFINITY; size])?;
        let tiled = DeviceBuffer::from_host(&stream, &vec![f16::INFINITY; size])?;
        // SAFETY: the order covers every position once, and the FT rows are aligned to 8 halves.
        unsafe {
            cuda_launch! {
                kernel: sparse_ft_forward_fp16_out_ordered,
                stream: stream, module: module, config: cfg_1d((batch * rows / 4) as usize),
                args: [slice(weights), slice(indices), slice(counts), slice(order), slice(expected),
                       order_base, batch, rows, columns, stride]
            }?;
            cuda_launch! {
                kernel: sparse_ft_forward_fp16_out_ordered,
                stream: stream, module: module, config: crate::trainer_layerstack::ft_column_config(batch as usize, (rows as usize).div_ceil(128)),
                args: [slice(weights), slice(indices), slice(counts), slice(order), slice(tiled),
                       order_base, batch, rows, columns, stride]
            }?;
            cuda_launch! {
                kernel: sparse_ft_forward_fp16_out_ordered_wide,
                stream: stream, module: module, config: cfg_1d((batch * rows / 8) as usize),
                args: [slice(weights), slice(indices), slice(counts), slice(order), slice(actual),
                       order_base, batch, rows, columns, stride]
            }?;
        }
        let bits = |out: &DeviceBuffer<f16>| {
            out.to_host_vec(&stream)
                .map(|values| values.into_iter().map(f16::to_bits).collect::<Vec<_>>())
        };
        let actual = bits(&actual)?;
        assert_eq!(bits(&tiled)?, actual);
        let end = (batch * rows) as usize;
        assert_eq!(actual[..end], bits(&expected)?[..end]);
        assert_eq!(
            actual[rows as usize..2 * rows as usize],
            vec![0; rows as usize]
        );
        assert_eq!(actual[end..], [f16::INFINITY.to_bits(); 3]);
    }
    Ok(())
}

/// L1 shared 層の入力勾配を 64 入力 tile で計算する kernel が、16 入力 tile の kernel と bit 単位で
/// 同じ値を書くこと。`l1_out` = 17 で reduction 軸の端数 slice も通す。
#[cfg(feature = "native")]
#[test]
fn l1_shared_bwd_input_wide_tile_matches_narrow_tile() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let standard = LayerStackTestOptions::standard();
    for l1_out in [16, 17, 32] {
        let options = LayerStackTestOptions { l1_out, ..standard };
        let mut trainer = create_layerstack_trainer_with_options(&context, true, options)?;
        let batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
        let _ = trainer.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
        let (wide, narrow) = trainer.l1_shared_bwd_input_bits_for_test(SMOKE_BATCH)?;
        assert!(
            narrow.iter().any(|&bits| bits & 0x7fff_ffff != 0),
            "l1_out {l1_out}: input gradient is all zero"
        );
        assert_eq!(wide, narrow, "l1_out {l1_out}: wide tile differs");
    }
    Ok(())
}

/// 玉 bucket 順の FT forward が、順序なしの `sparse_ft_forward*` と bit 単位で同じ activation を
/// 書き、順序が各 perspective で玉 bucket の昇順に並んだ置換であること。空行、途中の
/// `-1` と範囲外の特徴、base 特徴を持たない行 (threat のみ / 全 `-1`) も含める。
#[cfg(feature = "native")]
#[test]
fn ft_forward_king_order_matches_unordered_forward() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context_reserving_gib(2)?;
    let standard = LayerStackTestOptions::standard();
    let hm = FeatureSet::HalfKaHmMerged.spec();
    let full_threat = hm.with_threat_profile(ThreatProfile::Full);
    let fp16_out = PrecisionFlags {
        ft_fp16: true,
        ft_fp16_out: true,
        ..PrecisionFlags::default()
    };
    let configs = [
        (
            "plain-fp32",
            standard.feature_set,
            PrecisionFlags::default(),
        ),
        (
            "hm-factorized-fp32",
            hm.with_ft_factorize(),
            PrecisionFlags::default(),
        ),
        (
            "effect-bucket-fp32",
            standard
                .feature_set
                .with_effect_bucket_config(EffectBucketConfig::KINGFIXED_2X2),
            PrecisionFlags::default(),
        ),
        (
            "threat-ft-fp16",
            standard
                .feature_set
                .with_threat_profile(ThreatProfile::CrossSide),
            PrecisionFlags {
                ft_fp16: true,
                ..PrecisionFlags::default()
            },
        ),
        ("full-width-threat-fp16-out", full_threat, fp16_out),
        (
            "full-width-threat-factorized-fp16-out",
            full_threat.with_ft_factorize(),
            fp16_out,
        ),
        (
            "hm-factorized-all-optim",
            hm.with_ft_factorize(),
            PrecisionFlags {
                tf32: true,
                ft_fp16: true,
                ft_fp16_out: true,
                fp16_opt_state: true,
                ft_state_host: false,
            },
        ),
    ];
    for (name, feature_set, precision) in configs {
        let options = LayerStackTestOptions {
            feature_set,
            precision,
            ..standard
        };
        let mut trainer = create_layerstack_trainer_with_options(&context, true, options)?;
        let max_active = feature_set.max_active();
        let king_buckets = feature_set.king_buckets();
        let king_stride = feature_set.piece_inputs()
            * feature_set
                .effect_bucket_config()
                .map_or(1, |config| config.nb);
        let base_columns = king_stride * king_buckets;
        let n_pos = SMOKE_BATCH;
        let mut batch = BatchData::smoke_dummy(n_pos, feature_set);
        // 実局面と同じく 1 局面の base 特徴は 1 つの玉 bucket の範囲に収める。
        let mut state = 0x9e37_79b9_u32;
        for (perspective, indices) in [&mut batch.stm_indices, &mut batch.nstm_indices]
            .into_iter()
            .enumerate()
        {
            for position in 0..n_pos {
                let king = (position * 7 + perspective * 3) % king_buckets;
                for index in &mut indices[position * max_active..][..max_active] {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *index = (king * king_stride + (state >> 8) as usize % king_stride) as i32;
                }
            }
        }
        batch.nnz[1] = 0;
        batch.nnz[2] = 3;
        batch.stm_indices[3 * max_active] = -1;
        batch.stm_indices[4 * max_active..5 * max_active].fill(-1);
        let ft_in = feature_set.ft_in();
        batch.nstm_indices[2 * max_active + 1] = ft_in as i32;
        if ft_in > base_columns {
            for (slot, index) in batch.nstm_indices[5 * max_active..6 * max_active]
                .iter_mut()
                .enumerate()
            {
                *index = (base_columns + slot % (ft_in - base_columns)) as i32;
            }
        }
        let _ = trainer.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
        let (order, ordered, unordered) = trainer.ft_forward_orders_to_host_for_test(n_pos)?;
        assert_eq!(ordered, unordered, "{name}: ordered FT forward differs");

        let king_of = |indices: &[i32], position: usize| -> usize {
            indices[position * max_active..][..batch.nnz[position] as usize]
                .iter()
                .filter_map(|&column| usize::try_from(column).ok())
                .filter(|&column| column < base_columns)
                .min()
                .map_or(king_buckets - 1, |column| column / king_stride)
        };
        for (perspective, indices) in [&batch.stm_indices, &batch.nstm_indices]
            .into_iter()
            .enumerate()
        {
            let base = perspective * n_pos;
            let positions: Vec<usize> = order[base..base + n_pos]
                .iter()
                .map(|&entry| entry as usize - base)
                .collect();
            let mut sorted = positions.clone();
            sorted.sort_unstable();
            assert_eq!(
                sorted,
                (0..n_pos).collect::<Vec<_>>(),
                "{name}: perspective {perspective} order is not a permutation"
            );
            let kings: Vec<usize> = positions.iter().map(|&p| king_of(indices, p)).collect();
            assert!(
                kings.is_sorted(),
                "{name}: perspective {perspective} order is not grouped by king: {kings:?}"
            );
            let distinct = kings
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len();
            assert!(
                distinct > n_pos / 2,
                "{name}: perspective {perspective} keys collapse to {distinct} buckets"
            );
        }
    }
    Ok(())
}

/// 融合 kernel が集めた列 2 乗和を host の f64 値と比べる。誤差は `norm_loss_reduce` と同じ分割
/// (`cfg_norm_loss_reduce` の chunk ごとの f32 和) を host で再現した値の誤差以下であること。
#[cfg(feature = "native")]
#[test]
fn fused_ft_norm_sums_match_updated_weights() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let standard = LayerStackTestOptions::standard();
    let all_optim = PrecisionFlags {
        tf32: true,
        ft_fp16: true,
        ft_fp16_out: true,
        fp16_opt_state: true,
        ft_state_host: false,
    };
    let configs = [
        (
            "plain-fp32",
            standard.feature_set,
            PrecisionFlags::default(),
        ),
        ("plain-all-optim-mirror", standard.feature_set, all_optim),
        (
            "hm-factorized-all-optim",
            FeatureSet::HalfKaHmMerged.spec().with_ft_factorize(),
            all_optim,
        ),
        (
            "threat-factorized-fp32",
            standard
                .feature_set
                .with_threat_profile(ThreatProfile::CrossSide)
                .with_ft_factorize(),
            PrecisionFlags::default(),
        ),
        (
            "full-threat-factorized-all-optim",
            FeatureSet::HalfKaHmMerged
                .spec()
                .with_threat_profile(ThreatProfile::Full)
                .with_ft_factorize(),
            all_optim,
        ),
    ];
    for (name, feature_set, precision) in configs {
        let options = LayerStackTestOptions {
            feature_set,
            precision,
            optimizer: OptimizerKind::Ranger,
            norm_loss_factor: Some(1.0e-2),
            ..standard
        };
        let mut trainer = create_layerstack_trainer_with_options(&context, true, options)?;
        assert!(trainer.ft_fused_norm_sums_to_host_for_test()?.is_none());
        let batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
        let mut max_relative = 0.0_f64;
        let mut max_reduce_relative = 0.0_f64;
        for _ in 0..6 {
            let _ = trainer.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
            let sums = trainer
                .ft_fused_norm_sums_to_host_for_test()?
                .ok_or("fused step left no norm sums")?;
            let (_, groups) = trainer.raw_checkpoint_state_to_host()?;
            let (group, (weights, ..)) = &groups[0];
            assert_eq!(*group, "ft_w");
            let rows = weights.len() / options.ft_out;
            let chunks = crate::trainer_common::cfg_norm_loss_reduce(options.ft_out, rows)
                .grid_dim
                .1 as usize;
            let mut expected = vec![0.0_f64; options.ft_out];
            let mut reduce_chunks = vec![0.0_f32; options.ft_out * chunks];
            for (index, &w) in weights.iter().enumerate() {
                let (row, column) = (index / options.ft_out, index % options.ft_out);
                expected[column] += f64::from(w) * f64::from(w);
                reduce_chunks[column * chunks + row % chunks] += w * w;
            }
            for (column, (&got, &want)) in sums.iter().zip(&expected).enumerate() {
                let relative = (got - want).abs() / want.max(f64::MIN_POSITIVE);
                assert!(
                    relative <= 1.0e-6,
                    "{name}: column {column} squared sum {got} vs {want}"
                );
                max_relative = max_relative.max(relative);
                let reduce: f32 = reduce_chunks[column * chunks..(column + 1) * chunks]
                    .iter()
                    .sum();
                max_reduce_relative = max_reduce_relative
                    .max((f64::from(reduce) - want).abs() / want.max(f64::MIN_POSITIVE));
            }
        }
        eprintln!(
            "{name}: max relative error of FT column squared sums: fused {max_relative:e}, \
             reduce-order emulation {max_reduce_relative:e}"
        );
        assert!(
            max_relative <= max_reduce_relative,
            "{name}: fused squared sums are less precise than the reduce pass"
        );
    }
    Ok(())
}

/// 重みの読み込み・従来経路の step・resume の後に古い列 2 乗和を使わないこと。古い norm の差が
/// 重みに出るよう norm-loss 係数を大きくし、読み込む重みは 2 倍、resume は 2 倍前に戻す。
#[cfg(feature = "native")]
#[test]
fn fused_ft_norms_follow_external_weight_writes() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let options = LayerStackTestOptions {
        optimizer: OptimizerKind::Ranger,
        norm_loss_factor: Some(1.0),
        ..LayerStackTestOptions::standard()
    };
    let mut fused = create_layerstack_trainer_with_options(&context, true, options)?;
    let mut separate = create_layerstack_trainer_with_options(&context, true, options)?;
    separate.set_ft_fused_optimizer_enabled_for_test(false);
    let batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
    let step_both = |fused: &mut LayerStackGpuTrainer,
                     separate: &mut LayerStackGpuTrainer|
     -> Result<(), Box<dyn std::error::Error>> {
        let _ = fused.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
        let _ = separate.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
        Ok(())
    };
    let assert_same_weights = |what: &str,
                               fused: &LayerStackGpuTrainer,
                               separate: &LayerStackGpuTrainer|
     -> Result<(), Box<dyn std::error::Error>> {
        let (_, fused_groups) = fused.raw_checkpoint_state_to_host()?;
        let (_, separate_groups) = separate.raw_checkpoint_state_to_host()?;
        for ((group, a), (_, b)) in fused_groups.iter().zip(&separate_groups) {
            assert_states_close(&format!("{what}: {group}.w"), &a.0, &b.0, 1.0e-5);
        }
        Ok(())
    };
    step_both(&mut fused, &mut separate)?;
    step_both(&mut fused, &mut separate)?;
    let checkpoint =
        std::env::temp_dir().join(format!("tatara-fused-ft-norms-{}.ckpt", std::process::id()));
    fused.save_raw_checkpoint(
        &checkpoint,
        1,
        &nnue_train::trainer::CheckpointProducer::run_id_only("fused-ft-norms"),
        None,
    )?;

    let mut weights = fused.to_layerstack_weights()?;
    for w in &mut weights.ft_w {
        *w *= 2.0;
    }
    fused.load_layerstack_weights(&weights)?;
    separate.load_layerstack_weights(&weights)?;
    assert!(fused.ft_fused_norm_sums_to_host_for_test()?.is_none());
    step_both(&mut fused, &mut separate)?;
    assert_same_weights("after weight load", &fused, &separate)?;

    fused.set_ft_fused_optimizer_enabled_for_test(false);
    step_both(&mut fused, &mut separate)?;
    assert!(fused.ft_fused_norm_sums_to_host_for_test()?.is_none());
    fused.set_ft_fused_optimizer_enabled_for_test(true);
    step_both(&mut fused, &mut separate)?;
    assert_same_weights("after separate step", &fused, &separate)?;

    fused.load_raw_checkpoint(&checkpoint, false)?;
    separate.load_raw_checkpoint(&checkpoint, false)?;
    let _ = std::fs::remove_file(&checkpoint);
    assert!(fused.ft_fused_norm_sums_to_host_for_test()?.is_none());
    step_both(&mut fused, &mut separate)?;
    assert_same_weights("after resume", &fused, &separate)?;
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn sgd_transfers_radam_momentum_and_resumes_its_own_checkpoint()
-> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    check_sgd_momentum_transfer(
        &context,
        FeatureSet::HalfKp.spec().with_ft_factorize(),
        "full",
    )
}

#[cfg(feature = "native")]
#[test]
fn partial_threat_transfers_radam_momentum_and_resumes_sgd()
-> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let spec = FeatureSet::HalfKp
        .spec()
        .with_threat_profile(ThreatProfile::CrossSide)
        .with_threat_width(32)
        .with_ft_factorize();
    check_sgd_momentum_transfer(&context, spec, "partial")
}

#[cfg(feature = "native")]
fn check_sgd_momentum_transfer(
    context: &std::sync::Arc<CudaContext>,
    feature_set: shogi_features::FeatureSetSpec,
    layout: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let options = LayerStackTestOptions {
        feature_set,
        precision: PrecisionFlags {
            ft_fp16: true,
            ft_fp16_out: true,
            fp16_opt_state: true,
            tf32: true,
            ..PrecisionFlags::default()
        },
        optimizer: OptimizerKind::RAdam,
        ..LayerStackTestOptions::standard()
    };
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let parent_checkpoint = dir.join(format!("tatara-sgd-parent-{layout}-{pid}.ckpt"));
    let checkpoint = dir.join(format!("tatara-sgd-resume-{layout}-{pid}.ckpt"));
    let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
    batch.score.fill(200.0);
    let partial = feature_set.threat_width(options.ft_out) != options.ft_out;
    if partial {
        for row in batch.stm_indices.chunks_exact_mut(feature_set.max_active()) {
            row[0] = feature_set.base_ft_in() as i32;
        }
    }
    let producer = nnue_train::trainer::CheckpointProducer::run_id_only("sgd-test");
    let mut radam = create_layerstack_trainer_with_options(context, true, options)?;
    radam.configure_qat(Some(crate::qat::QatMode::Dense))?;
    radam.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
    radam.save_raw_checkpoint(&parent_checkpoint, 6, &producer, Some(100))?;
    let (parent_step, parent_groups) = radam.raw_checkpoint_state_to_host()?;
    drop(radam);
    if partial {
        let mut resumed = create_layerstack_trainer_with_options(context, true, options)?;
        let (sb, _, horizon) = resumed.load_raw_checkpoint(&parent_checkpoint, false)?;
        assert_eq!((sb, horizon), (6, Some(100)));
        let (step, groups) = resumed.raw_checkpoint_state_to_host()?;
        assert_eq!(step, parent_step);
        assert_eq!(groups, parent_groups);
        let (_, (_, momentum, _, _)) = &parent_groups[0];
        let (offset, width) = feature_set.ft_row_layout(feature_set.base_ft_in(), options.ft_out);
        assert!(
            momentum[offset..offset + width]
                .iter()
                .any(|&value| value != 0.0)
        );
    }
    assert!(
        parent_groups
            .iter()
            .any(|(_, (_, m, _, _))| m.iter().any(|&x| x != 0.0))
    );

    let sgd_options = LayerStackTestOptions {
        optimizer: OptimizerKind::Sgd,
        ..options
    };
    let mut fused = create_layerstack_trainer_with_options(context, true, sgd_options)?;
    assert!(
        fused
            .load_raw_checkpoint(&parent_checkpoint, false)
            .is_err()
    );
    let (source_sb, _, horizon) = fused.load_raw_checkpoint(&parent_checkpoint, true)?;
    assert_eq!((source_sb, horizon), (6, None));
    let (step, initial_groups) = fused.raw_checkpoint_state_to_host()?;
    assert_eq!(step, 0);
    for ((name, (w, m, v, slow)), (_, (parent_w, parent_m, _, _))) in
        initial_groups.iter().zip(&parent_groups)
    {
        assert_eq!(w, parent_w, "{name} weights");
        assert_eq!(m, parent_m, "{name} momentum");
        assert!(v.iter().chain(slow).all(|&x| x == 0.0));
    }

    let mut separate = create_layerstack_trainer_with_options(context, true, sgd_options)?;
    separate.set_ft_fused_optimizer_enabled_for_test(false);
    separate.load_raw_checkpoint(&parent_checkpoint, true)?;
    fused.sync_ft_forward_weights()?;
    separate.sync_ft_forward_weights()?;
    fused.step(&batch.as_ref(), 5.0e-3, 0.0, SMOKE_LOSS_WRM)?;
    separate.step(&batch.as_ref(), 5.0e-3, 0.0, SMOKE_LOSS_WRM)?;
    let (_, fused_groups) = fused.raw_checkpoint_state_to_host()?;
    let (_, separate_groups) = separate.raw_checkpoint_state_to_host()?;
    for ((name, (fw, fm, fv, _)), (_, (sw, sm, sv, _))) in fused_groups.iter().zip(&separate_groups)
    {
        assert_states_close(name, fw, sw, 1e-5);
        assert_states_close(name, fm, sm, 1e-3);
        assert!(fv.iter().chain(sv).all(|&x| x == 0.0));
    }
    fused.save_raw_checkpoint(&checkpoint, 1, &producer, Some(12))?;
    assert!(separate.load_raw_checkpoint(&checkpoint, true).is_err());
    let (saved_sb, _, horizon) = separate.load_raw_checkpoint(&checkpoint, false)?;
    assert_eq!((saved_sb, horizon), (1, Some(12)));
    assert_eq!(separate.raw_checkpoint_state_to_host()?, (1, fused_groups));
    drop(separate);

    let mut eval = create_layerstack_trainer_forward_only(
        context,
        true,
        LayerStackTestOptions {
            optimizer: OptimizerKind::Ranger,
            ..options
        },
    )?;
    eval.load_raw_checkpoint(&checkpoint, false)?;
    eval.sync_ft_forward_weights()?;
    let trained = fused.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?;
    let forward_only = eval.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?;
    assert_eq!(forward_only.loss.to_bits(), trained.loss.to_bits());

    std::fs::remove_file(parent_checkpoint)?;
    std::fs::remove_file(checkpoint)?;
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn partial_threat_checkpoint_resumes_optimizer() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    for factorize in [false, true] {
        for half in [false, true] {
            let case = format!("factorize={factorize}, half={half}");
            let mut spec = FeatureSet::HalfKp
                .spec()
                .with_threat_profile(ThreatProfile::CrossSide)
                .with_threat_width(32);
            if factorize {
                spec = spec.with_ft_factorize();
            }
            let options = LayerStackTestOptions {
                feature_set: spec,
                precision: PrecisionFlags {
                    ft_fp16: half,
                    ft_fp16_out: half,
                    fp16_opt_state: half,
                    ..PrecisionFlags::default()
                },
                norm_loss_factor: Some(0.1),
                ..LayerStackTestOptions::standard()
            };
            let mut original = create_layerstack_trainer_with_options(&context, true, options)?;
            original.set_ft_fused_optimizer_enabled_for_test(false);
            let batch = BatchData::smoke_dummy(SMOKE_BATCH, spec);
            let _ = original.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
            let checkpoint = std::env::temp_dir().join(format!(
                "tatara-partial-{}-{factorize}-{half}.ckpt",
                std::process::id()
            ));
            original.save_raw_checkpoint(
                &checkpoint,
                1,
                &nnue_train::trainer::CheckpointProducer::run_id_only("partial"),
                None,
            )?;
            let mut resumed = create_layerstack_trainer_with_options(&context, true, options)?;
            // Resume equivalence requires the same floating-point optimizer path on both sides.
            resumed.set_ft_fused_optimizer_enabled_for_test(false);
            resumed.load_raw_checkpoint(&checkpoint, false)?;
            resumed.sync_ft_forward_weights()?;
            std::fs::remove_file(&checkpoint)?;
            assert_eq!(
                original.raw_checkpoint_state_to_host()?,
                resumed.raw_checkpoint_state_to_host()?,
                "{case}: state immediately after resume"
            );
            nnue_train::trainer::TrainerBackend::flush_pending_loss(&mut original)?;
            for step in 2..=6 {
                let a = original.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
                let b = resumed.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
                assert!(
                    (a - b).abs() < 1.0e-6,
                    "{case}: step {step} loss {a} vs {b}"
                );
            }
            let (original_step, a) = original.raw_checkpoint_state_to_host()?;
            let (resumed_step, b) = resumed.raw_checkpoint_state_to_host()?;
            assert_eq!(original_step, 6, "{case}: original step count");
            assert_eq!(resumed_step, 6, "{case}: resumed step count");
            for ((name, a), (_, b)) in a.iter().zip(&b) {
                assert_states_close(&format!("{case}: {name}.weight"), &a.0, &b.0, 1.0e-5);
                assert_states_close(&format!("{case}: {name}.moment"), &a.1, &b.1, 1.0e-5);
                assert_states_close(&format!("{case}: {name}.variance"), &a.2, &b.2, 1.0e-5);
                assert_states_close(&format!("{case}: {name}.slow"), &a.3, &b.3, 1.0e-5);
            }
        }
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn explicit_full_threat_width_preserves_training() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    let options = LayerStackTestOptions {
        feature_set: FeatureSet::HalfKp
            .spec()
            .with_threat_profile(ThreatProfile::CrossSide),
        ..LayerStackTestOptions::standard()
    };
    let mut implicit = create_layerstack_trainer_with_options(&context, true, options)?;
    let mut explicit = create_layerstack_trainer_with_options(
        &context,
        true,
        LayerStackTestOptions {
            feature_set: options.feature_set.with_threat_width(options.ft_out),
            ..options
        },
    )?;
    assert_eq!(
        implicit.raw_checkpoint_state_to_host()?,
        explicit.raw_checkpoint_state_to_host()?
    );
    let batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
    let a = implicit.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
    let explicit_batch = BatchData::smoke_dummy(
        SMOKE_BATCH,
        options.feature_set.with_threat_width(options.ft_out),
    );
    let b = explicit.step(&explicit_batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
    assert!((a - b).abs() < 1.0e-9);
    let (_, a) = implicit.raw_checkpoint_state_to_host()?;
    let (_, b) = explicit.raw_checkpoint_state_to_host()?;
    for ((name, a), (_, b)) in a.iter().zip(&b) {
        assert_states_close(name, &a.0, &b.0, 1.0e-6);
    }
    Ok(())
}

/// The packed Threat path at full width must train the same weights as the unpacked path.
#[cfg(feature = "native")]
#[test]
fn packed_full_width_threat_matches_unpacked_training() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context()?;
    for half in [false, true] {
        let options = LayerStackTestOptions {
            feature_set: FeatureSet::HalfKaHmMerged
                .spec()
                .with_threat_profile(ThreatProfile::CrossSide)
                .with_ft_factorize(),
            precision: PrecisionFlags {
                ft_fp16: half,
                ft_fp16_out: half,
                fp16_opt_state: half,
                ..PrecisionFlags::default()
            },
            norm_loss_factor: Some(1.0e-4),
            ..LayerStackTestOptions::standard()
        };
        let packed_options = LayerStackTestOptions {
            feature_set: options.feature_set.with_packed_threat(),
            ..options
        };
        let mut unpacked = create_layerstack_trainer_with_options(&context, true, options)?;
        let mut packed = create_layerstack_trainer_with_options(&context, true, packed_options)?;
        for _ in 0..7 {
            let batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
            let a = unpacked.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
            let batch = BatchData::smoke_dummy(SMOKE_BATCH, packed_options.feature_set);
            let b = packed.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
            assert!((a - b).abs() <= 1.0e-5 * a.abs(), "half={half}: {a} vs {b}");
        }
        let (_, a) = unpacked.raw_checkpoint_state_to_host()?;
        let (_, b) = packed.raw_checkpoint_state_to_host()?;
        assert_eq!(a.len(), b.len());
        for ((name, a), (_, b)) in a.iter().zip(&b) {
            assert_states_close(name, &b.0, &a.0, 1.0e-4);
        }
    }
    Ok(())
}

#[test]
fn freeze_ft_keeps_weights_through_norm_decay_and_lookahead()
-> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context_reserving_gib(2)?;
    let standard = LayerStackTestOptions::standard();
    for options in [
        standard,
        LayerStackTestOptions {
            precision: PrecisionFlags {
                ft_fp16: true,
                ft_fp16_out: true,
                fp16_opt_state: true,
                ..PrecisionFlags::default()
            },
            ..standard
        },
        LayerStackTestOptions {
            feature_set: FeatureSet::HalfKp.spec().with_ft_factorize(),
            ..standard
        },
        LayerStackTestOptions {
            feature_set: FeatureSet::HalfKaHmMerged
                .spec()
                .with_threat_profile(ThreatProfile::CrossSide),
            ..standard
        },
        LayerStackTestOptions {
            feature_set: FeatureSet::HalfKp
                .spec()
                .with_threat_profile(ThreatProfile::CrossSide)
                .with_threat_width(32),
            ..standard
        },
        LayerStackTestOptions {
            feature_set: FeatureSet::HalfKp
                .spec()
                .with_threat_profile(ThreatProfile::CrossSide)
                .with_threat_width(30),
            optimizer: OptimizerKind::Sgd,
            ..standard
        },
        LayerStackTestOptions {
            feature_set: FeatureSet::HalfKp
                .spec()
                .with_threat_profile(ThreatProfile::CrossSide)
                .with_threat_width(32),
            optimizer: OptimizerKind::RAdam,
            ..standard
        },
        LayerStackTestOptions {
            psqt: true,
            ..standard
        },
    ] {
        let psqt = options
            .psqt
            .then(|| vec![0.125; options.feature_set.ft_in() * options.num_buckets]);
        let mut init = LayerStackInit::default_uniform();
        init.ft_b = nnue_train::init::LayerInit::uniform_abs(0.1, 42);
        let mut trainer = LayerStackGpuTrainer::new(
            &context,
            SMOKE_BATCH,
            options.ft_out,
            options.l1_out,
            options.l2_out,
            nnue_format::LayerStackHead::SplitSkip,
            options.num_buckets,
            options.bucket_mode,
            options.precision,
            options.feature_set,
            options.optimizer,
            OptimGroupConfig::resolve(0.1, None, None, None, None, None, None),
            Some(0.01),
            psqt.as_deref(),
            &init,
        )?;
        trainer.set_freeze_ft(true);
        trainer.sync_ft_forward_weights()?;
        let before = trainer.to_layerstack_weights()?;
        let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
        for (i, bucket) in batch.bucket_idx.iter_mut().enumerate() {
            *bucket = (i % options.num_buckets) as i32;
        }
        batch.score.fill(150.0);
        batch.wdl.fill(0.7);
        for _ in 0..8 {
            trainer.step(&batch.as_ref(), 0.001, 0.5, SMOKE_LOSS_WRM)?;
        }
        let after = trainer.to_layerstack_weights()?;
        assert_eq!(before.ft_w, after.ft_w, "FT weights");
        assert_eq!(before.ft_b, after.ft_b, "FT bias");
        assert_eq!(before.psqt_w, after.psqt_w, "PSQT");
        assert_ne!(before.l3_b, after.l3_b, "output layer must train");
    }
    Ok(())
}

#[test]
fn ft_only_import_preserves_fresh_output_layers() -> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context_reserving_gib(2)?;
    let mut trainer = create_layerstack_trainer_with_options(
        &context,
        true,
        LayerStackTestOptions {
            num_buckets: 9,
            bucket_mode: BucketMode::Spec("handmajor3+ownking:2/3".parse().unwrap()),
            feature_set: FeatureSet::HalfKp
                .spec()
                .with_threat_profile(ThreatProfile::CrossSide)
                .with_threat_width(32),
            ..LayerStackTestOptions::standard()
        },
    )?;
    let before = trainer.to_layerstack_weights()?;
    let mut source = nnue_format::LayerStackWeights::zeroed(before.feature_set, 128, 32, 16, 3);
    source.ft_w.fill(0.125);
    source.ft_b.fill(0.25);
    let mut other_width = source.clone();
    other_width.feature_set = before.feature_set.with_threat_width(64);
    assert!(trainer.load_ft_weights(&other_width).is_err());
    trainer.load_ft_weights(&source)?;
    trainer.sync_ft_forward_weights()?;
    let after = trainer.to_layerstack_weights()?;
    assert_eq!(source.ft_w, after.ft_w);
    assert_eq!(source.ft_b, after.ft_b);
    assert_eq!(before.l1_w, after.l1_w);
    assert_eq!(before.l1_b, after.l1_b);
    assert_eq!(before.l1_shared_weight, after.l1_shared_weight);
    assert_eq!(before.l1_shared_bias, after.l1_shared_bias);
    assert_eq!(before.l2_w, after.l2_w);
    assert_eq!(before.l2_b, after.l2_b);
    assert_eq!(before.l3_w, after.l3_w);
    assert_eq!(before.l3_b, after.l3_b);
    assert_eq!(before.bucket_spec, after.bucket_spec);
    Ok(())
}

#[test]
fn ft_only_import_rejects_invalid_weights_without_mutation()
-> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context_reserving_gib(2)?;
    let options = LayerStackTestOptions {
        num_buckets: 3,
        bucket_mode: BucketMode::Spec("ownking:2/3".parse().unwrap()),
        psqt: true,
        ..LayerStackTestOptions::standard()
    };
    let mut trainer = create_layerstack_trainer_with_options(&context, true, options)?;
    let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
    batch.bucket_idx.fill(0);
    batch.score.fill(150.0);
    batch.wdl.fill(0.7);
    trainer.step(&batch.as_ref(), 0.001, 0.5, SMOKE_LOSS_WRM)?;
    let before = trainer.to_layerstack_weights()?;
    let state = trainer.raw_checkpoint_state_to_host()?;
    let reject = |trainer: &mut LayerStackGpuTrainer,
                  source: &nnue_format::LayerStackWeights,
                  message: &str| {
        let error = trainer.load_ft_weights(source).unwrap_err().to_string();
        assert!(error.contains(message), "{error}");
        let after = trainer.raw_checkpoint_state_to_host().unwrap();
        assert_eq!(state.0, after.0, "{message}: optimizer step");
        for ((name, before), (_, after)) in state.1.iter().zip(&after.1) {
            assert!(
                before == after,
                "{message}: {name} weights or optimizer state changed"
            );
        }
    };
    let mut source = before.clone();
    source.ft_w[0] += 1.0;
    source.ft_b[0] += 1.0;
    source.psqt_w.as_mut().unwrap()[0] += 1.0;
    for (spec, count) in [
        (Some("oppking:2/3".parse().unwrap()), before.num_buckets),
        (None, before.num_buckets),
        (before.bucket_spec, 4),
    ] {
        source.bucket_spec = spec;
        source.num_buckets = count;
        reject(
            &mut trainer,
            &source,
            "matching bucket mode, count and spec",
        );
    }
    source.num_buckets = before.num_buckets;

    let mut psqt = source.psqt_w.take().unwrap();
    reject(&mut trainer, &source, "weights have no psqt_w");
    let last = psqt.pop().unwrap();
    source.psqt_w = Some(psqt);
    reject(&mut trainer, &source, "psqt_w length");
    source.psqt_w.as_mut().unwrap().push(last);

    let last = source.ft_w.pop().unwrap();
    reject(&mut trainer, &source, "packed dimensions");
    source.ft_w.push(last);
    let last = source.ft_b.pop().unwrap();
    reject(&mut trainer, &source, "packed dimensions");
    source.ft_b.push(last);

    trainer.load_ft_weights(&source)?;
    let after = trainer.to_layerstack_weights()?;
    assert_eq!(source.ft_w, after.ft_w);
    assert_eq!(source.ft_b, after.ft_b);
    assert_eq!(source.psqt_w, after.psqt_w);
    Ok(())
}

#[test]
fn ft_only_import_matches_fresh_dense_weights_at_first_lookahead()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::arch::RANGER_K;

    let context = test_cuda_context_reserving_gib(2)?;
    let options = LayerStackTestOptions::standard();
    let mut fresh = create_layerstack_trainer_with_options(&context, true, options)?;
    let mut imported = create_layerstack_trainer_with_options(&context, true, options)?;
    let source = fresh.to_layerstack_weights()?;
    imported.load_ft_weights(&source)?;
    for trainer in [&mut fresh, &mut imported] {
        trainer.set_freeze_ft(true);
        trainer.sync_ft_forward_weights()?;
    }
    let batch = BatchData::smoke_dummy(SMOKE_BATCH, options.feature_set);
    for _ in 1..RANGER_K {
        for trainer in [&mut fresh, &mut imported] {
            trainer.step(&batch.as_ref(), 0.0, 0.5, SMOKE_LOSS_WRM)?;
        }
    }
    let before = fresh.to_layerstack_weights()?;
    assert_eq!(before.l3_w, imported.to_layerstack_weights()?.l3_w);
    assert!(before.l3_w.iter().any(|&weight| weight != 0.0));

    for trainer in [&mut fresh, &mut imported] {
        trainer.step(&batch.as_ref(), 0.0, 0.5, SMOKE_LOSS_WRM)?;
    }
    let fresh = fresh.to_layerstack_weights()?;
    let imported = imported.to_layerstack_weights()?;
    assert_ne!(fresh.l3_w, before.l3_w);
    assert_eq!(fresh.l1_w, imported.l1_w);
    assert_eq!(fresh.l1_b, imported.l1_b);
    assert_eq!(fresh.l1_shared_weight, imported.l1_shared_weight);
    assert_eq!(fresh.l1_shared_bias, imported.l1_shared_bias);
    assert_eq!(fresh.l2_w, imported.l2_w);
    assert_eq!(fresh.l2_b, imported.l2_b);
    assert_eq!(fresh.l3_w, imported.l3_w);
    assert_eq!(fresh.l3_b, imported.l3_b);
    Ok(())
}

/// Training with the Threat square factors updates their rows, and the exported network
/// (virtual rows folded in) evaluates the batch exactly like the training forward pass.
#[test]
fn layerstack_threat_square_factors_train_and_export_equivalently()
-> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context_reserving_gib(4)?;
    let plain = FeatureSet::HalfKp
        .spec()
        .with_threat_profile(ThreatProfile::StepAttacker)
        .with_threat_width(64);
    let factorized = plain.with_ft_factorize().with_threat_square_factorize();
    for ft_fp16 in [false, true] {
        let precision = PrecisionFlags {
            ft_fp16,
            ..PrecisionFlags::default()
        };
        let options = LayerStackTestOptions {
            feature_set: factorized,
            precision,
            norm_loss_factor: Some(1.0e-4),
            optim_groups: OptimGroupConfig::resolve(0.0, None, None, None, None, None, None)
                .with_ft_row_lr_mults(Some(0.25), Some(0.5)),
            ..LayerStackTestOptions::standard()
        };
        let mut trainer = create_layerstack_trainer_with_options(&context, true, options)?;
        let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, factorized);
        for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
            *bucket = (row % options.num_buckets) as i32;
        }
        // Crossing a Ranger lookahead step also moves the slow copies of the square rows.
        for _ in 0..crate::arch::RANGER_K + 1 {
            let step = trainer.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
            assert!(step.is_finite());
        }
        trainer.assert_all_weights_finite()?;
        let (_, groups) = trainer.raw_checkpoint_state_to_host()?;
        let ft_w = &groups
            .iter()
            .find(|(name, _)| *name == "ft_w")
            .expect("FT weight group")
            .1
            .0;
        let square_base = factorized.train_ft_weight_len(options.ft_out)
            - factorized.threat_square_factor_rows() * factorized.threat_width(options.ft_out);
        assert_eq!(ft_w.len(), factorized.train_ft_weight_len(options.ft_out));
        assert!(ft_w[square_base..].iter().any(|&w| w != 0.0));

        let trained = trainer.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?.loss;
        let export = trainer.to_layerstack_weights()?;
        let mut reference = create_layerstack_trainer_with_options(
            &context,
            true,
            LayerStackTestOptions {
                feature_set: plain,
                ..options
            },
        )?;
        reference.load_layerstack_weights(&export)?;
        reference.sync_ft_forward_weights()?;
        let exported = reference
            .validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?
            .loss;
        assert_eq!(trained.to_bits(), exported.to_bits(), "ft_fp16={ft_fp16}");
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn layerstack_king_region_factors_train_with_threat_squares_and_qat()
-> Result<(), Box<dyn std::error::Error>> {
    check_layerstack_king_factors_with_threat_squares_and_qat(false)
}

#[cfg(feature = "native")]
#[test]
fn layerstack_king_relative_factors_train_with_threat_squares_and_qat()
-> Result<(), Box<dyn std::error::Error>> {
    check_layerstack_king_factors_with_threat_squares_and_qat(true)
}

#[cfg(feature = "native")]
fn check_layerstack_king_factors_with_threat_squares_and_qat(
    relative: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use nnue_format::{LayerStackHead, layerstack_weights::FtQa};

    let context = test_cuda_context_reserving_gib(4)?;
    let plain = FeatureSet::HalfKaHmMerged
        .spec()
        .with_threat_profile(ThreatProfile::StepAttacker)
        .with_threat_width(64);
    let factorized = plain.with_ft_factorize().with_threat_square_factorize();
    let spec = if relative {
        factorized.with_king_relative_factorize()
    } else {
        factorized.with_king_region_factorize()
    };
    let options = LayerStackTestOptions {
        feature_set: spec,
        norm_loss_factor: Some(1.0e-4),
        optim_groups: LayerStackTestOptions::standard()
            .optim_groups
            .with_king_virtual_lr_mult(Some(0.5)),
        ..LayerStackTestOptions::standard()
    };
    let init = LayerStackInit {
        ft_w: nnue_train::init::LayerInit::uniform_abs(0.01, 1),
        ..LayerStackInit::default_uniform()
    };
    let mut trainer = LayerStackGpuTrainer::new(
        &context,
        SMOKE_BATCH,
        options.ft_out,
        options.l1_out,
        options.l2_out,
        LayerStackHead::SplitSkip,
        options.num_buckets,
        options.bucket_mode,
        options.precision,
        spec,
        options.optimizer,
        options.optim_groups,
        options.norm_loss_factor,
        None,
        &init,
    )?;
    trainer.ft_qa = FtQa::Qa255;
    trainer.enable_ft_weight_qat()?;
    trainer.sync_ft_forward_weights()?;
    let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, spec);
    for (row, score) in batch.score.iter_mut().enumerate() {
        *score = (row % 61) as f32 * 40.0 - 1200.0;
    }
    for _ in 0..crate::arch::RANGER_K + 1 {
        assert!(
            trainer
                .step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?
                .is_finite()
        );
    }
    let (_, groups) = trainer.raw_checkpoint_state_to_host()?;
    let ft_w = &groups.iter().find(|(name, _)| *name == "ft_w").unwrap().1.0;
    let region_base = ft_w.len() - spec.king_region_factor_rows() * options.ft_out;
    let rows = &ft_w[region_base..];
    assert!(rows.iter().any(|&w| w != 0.0));
    if !relative {
        for band in rows.chunks_exact(spec.piece_inputs() * options.ft_out) {
            assert!(band.iter().any(|&w| w != 0.0));
        }
    }
    let export = trainer.to_layerstack_weights()?;
    let mut reference = create_layerstack_trainer_with_options(
        &context,
        true,
        LayerStackTestOptions {
            feature_set: plain,
            ..options
        },
    )?;
    reference.load_layerstack_weights(&export)?;
    reference.ft_qa = FtQa::Qa255;
    reference.enable_ft_weight_qat()?;
    reference.sync_ft_forward_weights()?;
    assert_eq!(
        trainer.ft_forward_state_to_host_for_test()?.0,
        reference.ft_forward_state_to_host_for_test()?.0,
    );
    let trained = trainer.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?.loss;
    let folded = reference
        .validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?
        .loss;
    assert_eq!(trained.to_bits(), folded.to_bits());
    Ok(())
}

/// With FP16 FT weights, the training forward pass and a reload of the exported network agree
/// bit for bit across Ranger lookahead steps, including the first one that pulls the weights
/// towards zero-initialized slow copies.
#[test]
#[cfg(feature = "native")]
fn layerstack_ft_fp16_train_and_export_agree_across_lookahead()
-> Result<(), Box<dyn std::error::Error>> {
    let context = test_cuda_context_reserving_gib(4)?;
    let feature_set = FeatureSet::HalfKp.spec();
    for (ft_fp16_out, fp16_opt_state) in [(false, false), (true, true)] {
        let options = LayerStackTestOptions {
            precision: PrecisionFlags {
                ft_fp16: true,
                ft_fp16_out,
                fp16_opt_state,
                ..PrecisionFlags::default()
            },
            ..LayerStackTestOptions::standard()
        };
        let mut trainer = create_layerstack_trainer_with_options(&context, true, options)?;
        let mut batch = BatchData::smoke_dummy(SMOKE_BATCH, feature_set);
        for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
            *bucket = (row % options.num_buckets) as i32;
        }
        // Spread targets so ordinary RAdam steps already move the FP16 copy.
        for (row, score) in batch.score.iter_mut().enumerate() {
            *score = (row % 61) as f32 * 40.0 - 1200.0;
        }
        let initial = trainer.ft_forward_state_to_host_for_test()?.0;
        let _ = trainer.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
        assert_ne!(
            initial,
            trainer.ft_forward_state_to_host_for_test()?.0,
            "an ordinary step must change the FP16 forward weights"
        );
        for _ in 1..2 * crate::arch::RANGER_K + 1 {
            let _ = trainer.step(&batch.as_ref(), 1.0e-3, 0.0, SMOKE_LOSS_WRM)?;
        }
        let after = trainer.ft_forward_state_to_host_for_test()?.0;

        let trained = trainer.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?.loss;
        let export = trainer.to_layerstack_weights()?;
        let mut reference = create_layerstack_trainer_with_options(&context, true, options)?;
        reference.load_layerstack_weights(&export)?;
        reference.sync_ft_forward_weights()?;
        assert_eq!(
            reference.ft_forward_state_to_host_for_test()?.0,
            after,
            "ft_fp16_out={ft_fp16_out}"
        );
        let exported = reference
            .validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?
            .loss;
        assert_eq!(
            trained.to_bits(),
            exported.to_bits(),
            "ft_fp16_out={ft_fp16_out}"
        );
    }
    Ok(())
}
