#![cfg_attr(feature = "gpu", feature(f16))]
// Native launch argument encoding borrows writable buffers immutably; the same source needs `mut`
// for cuda-oxide's typed macro, so those bindings appear unused only in the native build.
#![cfg_attr(feature = "native", allow(dead_code, unused_imports, unused_mut))]
//! `bins/nnue_train` binary entry point — NNUE trainer。
//!
//! 本 file は bin entry point (`fn main`) と module 宣言を持つ。`#[kernel]` device
//! 関数は [`kernels`] module、host 側コード (kernel loader / checkpoint format /
//! trainer / CLI / smoke test) と GPU↔CPU 同等性テストは各 sibling module に置く。

#[cfg(all(feature = "gpu", not(any(feature = "oxide", feature = "native"))))]
compile_error!("feature `gpu` requires a backend: enable `native` (default) or `oxide`");

use clap::Parser;

// ===========================================================================
// module 宣言
//
// `#[kernel]` device 関数は `kernels` module に置く。cuda-oxide は bin crate 内に
// 置かれた `#[kernel]` のみ NVPTX 化するため別 crate には出せないが、bin crate 内の
// submodule なら問題ない。host 側コード (kernel loader / checkpoint format /
// trainer / CLI / smoke) と GPU↔CPU 同等性テストも sibling module に分割する。
// ===========================================================================

mod arch;
#[cfg(any(feature = "gpu", test))]
mod bench_pos;
mod build_identity;
#[cfg(any(feature = "gpu", test))]
mod ckpt;
mod cli;
#[cfg(any(feature = "native", test))]
mod fast_paths;
#[cfg(feature = "gpu")]
mod ft_factorize_host;
mod in_check_mask;
#[cfg(feature = "gpu")]
mod kernel_module;
#[cfg(feature = "oxide")]
mod kernels;
mod loader_digest;
#[cfg(any(feature = "oxide-parity", feature = "native"))]
mod native_bench;
#[cfg(any(feature = "gpu", test))]
mod optim_groups;
#[cfg(feature = "native")]
mod pinned_indices;
#[cfg(feature = "native")]
mod precision_diagnostics;
mod qat;
#[cfg(any(feature = "gpu", test))]
mod rescore_driver;
#[cfg(feature = "gpu")]
mod smoke;
#[cfg(feature = "gpu")]
mod threat_ablate;
#[cfg(feature = "gpu")]
mod trainer_common;
#[cfg(feature = "gpu")]
mod trainer_layerstack;
#[cfg(feature = "gpu")]
mod trainer_simple;
mod training;

#[cfg(test)]
mod tests;

use cli::Cli;
#[cfg(feature = "gpu")]
use smoke::smoke_test;
#[cfg(feature = "gpu")]
use training::run_training;
// `cuda_launch!` 呼出側 (trainer / smoke / tests) は `use crate::*;` で `#[kernel]`
// marker 型 (`__<name>_CudaKernel`) を解決する。`kernels` module の marker を crate
// root から見えるよう re-export する。
#[cfg(feature = "oxide")]
pub(crate) use kernels::*;

fn dispatch(
    cli: &Cli,
    layerstack_head: Option<nnue_format::LayerStackHead>,
) -> Result<(), Box<dyn std::error::Error>> {
    cli::validate_king_factor_flags(cli)?;
    if cli.king_aux_stats && (!cli.king_aux_weight.is_finite() || cli.king_aux_weight <= 0.0) {
        return Err("--king-aux-stats requires a positive --king-aux-weight".into());
    }
    if cli.king_aux_weight != 0.0 {
        if !matches!(cli.arch, cli::ArchCommand::LayerStack(_)) {
            return Err("--king-aux-weight requires LayerStack".into());
        }
        if cli.data.is_empty()
            || cli.eval_only
            || cli.rescore_input.is_some()
            || cli.threat_ablate.is_some()
            || cli.threat_norm_dump
        {
            return Err("--king-aux-weight requires training with --data".into());
        }
    }
    // 診断 flag (--eval-only / --threat-ablate / --threat-norm-dump) は学習データを
    // 読まない経路 (norm-dump / --test-data 評価) を持つため、--data 不在でも
    // run_training に dispatch する。--data の有無だけで分けると、これらを指定しても
    // smoke test に落ちて何もせず成功扱いになる。
    match &cli.arch {
        cli::ArchCommand::BuildInfo => {
            println!(
                "{}",
                serde_json::to_string_pretty(&build_identity::trainer_build())?
            );
            Ok(())
        }
        cli::ArchCommand::LoaderDigest(args) => loader_digest::run(cli, args),
        cli::ArchCommand::InCheckMask(args) => in_check_mask::run(cli, args),
        cli::ArchCommand::BenchPos(args) => {
            #[cfg(feature = "gpu")]
            {
                bench_pos::run(args)
            }
            #[cfg(not(feature = "gpu"))]
            {
                let _ = args;
                Err("nnue-train training commands require the default `gpu` feature".into())
            }
        }
        #[cfg(any(feature = "oxide-parity", feature = "native"))]
        cli::ArchCommand::NativeBench(args) => native_bench::run(args, cli.batch_size),
        cli::ArchCommand::LayerStack(_) | cli::ArchCommand::Simple(_) => {
            nnue_train::trainer::validate_checkpoint_net_id(
                &cli.output,
                &cli.net_id,
                cli.latest_checkpoint_rate.is_some(),
            )?;
            #[cfg(feature = "gpu")]
            {
                #[cfg(feature = "king-features")]
                let pinned_pieces = matches!(&cli.arch, cli::ArchCommand::LayerStack(args) if args.king_features == "pins");
                #[cfg(not(feature = "king-features"))]
                let pinned_pieces = false;
                if pinned_pieces
                    && cli.data.is_empty()
                    && !cli.eval_only
                    && cli.rescore_input.is_none()
                    && cli.threat_ablate.is_none()
                    && !cli.threat_norm_dump
                {
                    return Err("--king-features pins requires training data (--data)".into());
                }
                if !cli.data.is_empty()
                    || pinned_pieces
                    || matches!(&cli.arch, cli::ArchCommand::LayerStack(args) if args.qat.is_some() || args.qat_warmup_steps.is_some() || args.threat_defended)
                    || layerstack_head == Some(nnue_format::LayerStackHead::DenseConcat)
                    || (layerstack_head.is_some() && cli.resume.is_some())
                    || cli.eval_only
                    || cli.rescore_input.is_some()
                    || cli.threat_ablate.is_some()
                    || cli.threat_norm_dump
                {
                    run_training(cli, layerstack_head)
                } else if cli.init_seed.is_some() {
                    Err("--init-seed requires training data (--data)".into())
                } else if cli.l1_shared_weight_decay.is_some() || cli.adam_bias_correction {
                    Err("optimizer overrides require training data (--data)".into())
                } else if cli.l1_lr_mult.is_some() {
                    Err("--l1-lr-mult requires training data (--data)".into())
                } else if let Some((name, _)) = training::ft_row_lr_flags(cli)
                    .into_iter()
                    .find(|(_, v)| v.is_some())
                {
                    if matches!(cli.arch, cli::ArchCommand::Simple(_)) {
                        training::reject_simple_unsupported_flags(cli)?;
                    }
                    Err(format!("{name} requires training data (--data)").into())
                } else {
                    smoke_test(cli.arch.kind())
                }
            }
            #[cfg(not(feature = "gpu"))]
            {
                let _ = layerstack_head;
                Err("nnue-train training commands require the default `gpu` feature".into())
            }
        }
    }
}

fn main() -> std::process::ExitCode {
    let mut cli = Cli::parse();
    nnue_train::zstd_psv::set_decode_threads(cli.zstd_decode_threads);
    let argv: Vec<String> = std::env::args_os()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    let result = cli
        .validate_ft_qa()
        .and_then(|()| cli.validate_init_specs())
        .and_then(|()| training::validate_rescore_qat_forward(&cli))
        .and_then(|()| cli.validate_latest_checkpoint_rate())
        .and_then(|()| training::validate_init_seed(&cli))
        .and_then(|()| cli.resolve_layerstack_head())
        .and_then(|head| {
            if let cli::ArchCommand::LayerStack(args) = &cli.arch
                && args.threat_defended
                && args.threat_profile != "cross-side"
            {
                return Err("--threat-defended requires --threat-profile cross-side".into());
            }
            #[cfg(feature = "king-features")]
            if let cli::ArchCommand::LayerStack(args) = &cli.arch
                && args.king_features == "pins"
                && args.threat_profile != "full"
            {
                return Err("--king-features pins requires --threat-profile full".into());
            }
            cli.resolve_bucket_metadata()?;
            cli.validate_score_sources()?;
            cli.validate_wdl_jitter()?;
            cli.validate_data_args(&argv)?;
            training::validate_ft_weight_clamp(&cli)?;
            training::validate_ft_sampling(&cli)?;
            training::validate_ft_weight_qat_start(&cli)?;
            Ok(head)
        })
        .map_err(Into::into)
        .and_then(|head| dispatch(&cli, head));
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            let paused = e
                .downcast_ref::<std::io::Error>()
                .and_then(|e| e.get_ref())
                .is_some_and(|e| e.is::<nnue_train::trainer::TrainingPaused>());
            if paused {
                eprintln!("[train] {e}");
            } else {
                eprintln!("error: {e}");
            }
            std::process::ExitCode::from(if paused { 75 } else { 1 })
        }
    }
}
