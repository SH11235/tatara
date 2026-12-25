use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

use clap::{ArgGroup, Parser};
use nnue_format::layerstack_weights::{LEGACY_NNUE_VERSION_BUCKETS9, NNUE_VERSION};
use nnue_format::{
    LayerStackWeights, MAX_PROGRESS_KPABS_BUCKETS, YANEURAOU_LAYER_STACKS, YaneuraOuRouting,
    save_yaneuraou_with_routing,
};
use shogi_features::FeatureSet;

#[path = "../../common/conversion_output.rs"]
mod conversion_output;

/// 変換対象の SFNN 次元上限。実在アーキは十分収まり、壊れた arch 文字列 (0 次元 /
/// 巨大値) が overflow や過大 allocation を起こす前に弾くための健全性ガード。
const MAX_FT_OUT: usize = 8192;
const MAX_HIDDEN_DIM: usize = 4096;

/// tatara `.bin` header から読み取った変換対象アーキ。
#[derive(Debug)]
struct DetectedArch {
    feature_set: FeatureSet,
    ft_out: usize,
    l1_out: usize,
    l2_out: usize,
    num_buckets: usize,
}

#[derive(Parser)]
#[command(about = "Convert a tatara LayerStack net to a YaneuraOu SFNN evaluation file")]
#[command(group(
    ArgGroup::new("routing")
        .required(true)
        .args(["assume_kingrank9", "assume_progresskpabs"])
))]
struct Args {
    /// tatara LayerStack quantised .bin
    #[arg(long)]
    input: PathBuf,
    /// YaneuraOu nn.bin
    #[arg(long)]
    output: PathBuf,
    /// Assert that the input was trained with `--bucket-mode kingrank9`.
    /// Quantised `.bin` files do not record their bucket routing mode.
    #[arg(long)]
    assume_kingrank9: bool,
    /// Assert that the input was trained with `--bucket-mode progresskpabs` (1-9 buckets).
    /// The output names the network `..._PROGRESS<N>` with one LayerStack per bucket,
    /// and YaneuraOu reads the progress coefficients from `progress.bin` next to `nn.bin`.
    /// A single-bucket net is written without the suffix and needs no `progress.bin`.
    #[arg(long)]
    assume_progresskpabs: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if args.input == args.output {
        return Err("input and output must be different paths".into());
    }
    let routing = routing_from_assertions(args.assume_kingrank9, args.assume_progresskpabs)?;

    let detect_input = File::open(&args.input)?;
    let arch = detect_arch(&mut BufReader::new(detect_input), routing)?;

    let input = File::open(&args.input)?;
    let mut reader = BufReader::new(input);
    let weights = LayerStackWeights::load_quantised(
        &mut reader,
        arch.feature_set.spec(),
        arch.ft_out,
        arch.l1_out,
        arch.l2_out,
        arch.num_buckets,
    )?;
    reject_trailing_data(&mut reader)?;

    let output = conversion_output::open(reader.get_ref(), &args.output)?;
    let mut writer = BufWriter::new(output);
    save_yaneuraou_with_routing(&mut writer, &weights, routing)?;
    writer.flush()?;
    Ok(())
}

fn routing_from_assertions(
    assume_kingrank9: bool,
    assume_progresskpabs: bool,
) -> io::Result<YaneuraOuRouting> {
    match (assume_kingrank9, assume_progresskpabs) {
        (true, false) => Ok(YaneuraOuRouting::KingRank9),
        (false, true) => Ok(YaneuraOuRouting::ProgressKpAbs),
        _ => invalid_input(
            "tatara .bin files do not record bucket routing; pass exactly one of --assume-kingrank9 or --assume-progresskpabs after confirming the --bucket-mode the net was trained with",
        ),
    }
}

/// `.bin` header (version + network_hash + arch_str + num_buckets) を読み、変換
/// 可能な SFNN アーキかを判定する。PSQT / threat / effect bucket / routing と合わない
/// bucket 数 / 未知 feature は YaneuraOu SFNN に受け皿が無いため明示的に reject する。
fn detect_arch<R: Read>(reader: &mut R, routing: YaneuraOuRouting) -> io::Result<DetectedArch> {
    let version = read_u32(reader)?;
    if version != NNUE_VERSION && version != LEGACY_NNUE_VERSION_BUCKETS9 {
        return invalid_input(format!(
            "unknown tatara NNUE version: {version:#x} (expected {NNUE_VERSION:#x} or legacy {LEGACY_NNUE_VERSION_BUCKETS9:#x})"
        ));
    }
    let _network_hash = read_u32(reader)?;

    let arch_len = read_u32(reader)? as usize;
    if arch_len == 0 || arch_len > 16_384 {
        return invalid_input(format!("invalid arch string length: {arch_len}"));
    }
    let mut arch_bytes = vec![0_u8; arch_len];
    reader.read_exact(&mut arch_bytes)?;
    let arch_str = std::str::from_utf8(&arch_bytes)
        .map_err(|error| invalid_input_err(format!("arch string is not UTF-8: {error}")))?;
    let mut arch = parse_arch_str(arch_str)?;

    // num_buckets は現行 version のみ header に持ち、legacy は暗黙 9。
    let num_buckets = if version == LEGACY_NNUE_VERSION_BUCKETS9 {
        YANEURAOU_LAYER_STACKS
    } else {
        read_u32(reader)? as usize
    };
    match routing {
        YaneuraOuRouting::KingRank9 if num_buckets != YANEURAOU_LAYER_STACKS => {
            return invalid_input(format!(
                "YaneuraOu SFNN requires {YANEURAOU_LAYER_STACKS} LayerStacks (KingRank9), but the input has {num_buckets} buckets"
            ));
        }
        YaneuraOuRouting::ProgressKpAbs
            if num_buckets == 0 || num_buckets > MAX_PROGRESS_KPABS_BUCKETS =>
        {
            return invalid_input(format!(
                "progress kp abs routing supports 1..={MAX_PROGRESS_KPABS_BUCKETS} LayerStacks, but the input has {num_buckets} buckets"
            ));
        }
        _ => {}
    }

    arch.num_buckets = num_buckets;
    Ok(arch)
}

/// tatara `build_arch_str` が生成する arch 文字列から feature set と隠れ層次元を
/// 取り出す。書式は
/// `Features=<name>(Friend)[<in>-><ft>x2],...,Network=AffineTransform[1<-<l2_out>](...
/// SqrClippedReLU[<l2_in>](AffineTransform[<l1_out>-<ft*2>]...`。
fn parse_arch_str(arch_str: &str) -> io::Result<DetectedArch> {
    use nnue_format::layerstack_weights::FtQa;
    if FtQa::from_arch(arch_str)? != FtQa::Qa127 {
        return invalid_input("YaneuraOu output requires a LayerStack FT scale of 127");
    }
    if nnue_format::LayerStackHead::from_arch(arch_str)? == nnue_format::LayerStackHead::DenseConcat
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "DenseConcat cannot be converted to YaneuraOu SFNN",
        ));
    }
    for unsupported in ["PSQT=", "Threat=", "EffectBucket=", "ls_bucket="] {
        if arch_str.contains(unsupported) {
            let token = unsupported.trim_end_matches('=');
            return invalid_input(format!(
                "{token} models are not representable in YaneuraOu SFNN and cannot be converted"
            ));
        }
    }

    let features = between(arch_str, "Features=", "(Friend)[").ok_or_else(|| {
        invalid_input_err("arch string has no `Features=<name>(Friend)[` token".to_string())
    })?;
    let feature_set = FeatureSet::ALL
        .into_iter()
        .find(|fs| fs.spec().arch_feature_name() == features)
        .ok_or_else(|| invalid_input_err(format!("unknown feature set `{features}`")))?;

    let ft_out = between(arch_str, "->", "x2")
        .ok_or_else(|| invalid_input_err("arch string has no `-><ft>x2` token".to_string()))
        .and_then(parse_usize)?;
    // YaneuraOu は kTransformedFeatureDimensions % kMaxSimdWidth(32) == 0 を要求する。
    if ft_out == 0 || ft_out > MAX_FT_OUT || ft_out % 32 != 0 {
        return invalid_input(format!(
            "unsupported FT output dimension {ft_out} (expected a positive multiple of 32 up to {MAX_FT_OUT})"
        ));
    }

    let l2_out = between(arch_str, "AffineTransform[1<-", "]")
        .ok_or_else(|| invalid_input_err("arch string has no output affine token".to_string()))
        .and_then(parse_usize)?;
    if l2_out == 0 || l2_out > MAX_HIDDEN_DIM {
        return invalid_input(format!(
            "unsupported L2 output dimension {l2_out} (expected 1..={MAX_HIDDEN_DIM})"
        ));
    }

    let l2_in = between(arch_str, "SqrClippedReLU[", "]")
        .ok_or_else(|| invalid_input_err("arch string has no SqrClippedReLU token".to_string()))
        .and_then(parse_usize)?;
    if l2_in == 0 || l2_in % 2 != 0 || l2_in > MAX_HIDDEN_DIM {
        return invalid_input(format!(
            "unsupported L2 input dimension {l2_in} (expected a positive even value up to {MAX_HIDDEN_DIM})"
        ));
    }
    // L1 出力のうち skip 1 dim を除いた `l1_out - 1` を 2 乗連結して L2 入力にする
    // ため、`l2_in = (l1_out - 1) * 2`。
    let l1_out = l2_in / 2 + 1;

    Ok(DetectedArch {
        feature_set,
        ft_out,
        l1_out,
        l2_out,
        num_buckets: YANEURAOU_LAYER_STACKS,
    })
}

fn between<'a>(haystack: &'a str, start: &str, end: &str) -> Option<&'a str> {
    let after = haystack.split_once(start)?.1;
    Some(after.split_once(end)?.0)
}

fn parse_usize(value: &str) -> io::Result<usize> {
    value
        .parse::<usize>()
        .map_err(|error| invalid_input_err(format!("expected integer, got `{value}`: {error}")))
}

fn reject_trailing_data<R: Read>(reader: &mut R) -> io::Result<()> {
    let mut byte = [0_u8; 1];
    if reader.read(&mut byte)? != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "tatara input has trailing data after the last LayerStack",
        ));
    }
    Ok(())
}

fn invalid_input<T>(message: impl Into<String>) -> io::Result<T> {
    Err(invalid_input_err(message.into()))
}

fn invalid_input_err(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn read_u32<R: Read>(reader: &mut R) -> io::Result<u32> {
    let mut bytes = [0_u8; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nnue_format::layerstack_weights::build_arch_str;

    #[test]
    fn parse_arch_str_roundtrips_build_arch_str_over_dims_and_features() {
        let configs = [
            (FeatureSet::HalfKaHmMerged, 1536_usize, 16_usize, 32_usize),
            (FeatureSet::HalfKaHmMerged, 512, 16, 32),
            (FeatureSet::HalfKaHmMerged, 1024, 8, 16),
            (FeatureSet::HalfKp, 1536, 16, 32),
            (FeatureSet::HalfKaSplit, 768, 16, 32),
            (FeatureSet::HalfKaMerged, 1536, 16, 32),
            (FeatureSet::HalfKaHmSplit, 1536, 16, 32),
        ];
        for (fs, ft_out, l1_out, l2_out) in configs {
            let spec = fs.spec();
            let l2_in = (l1_out - 1) * 2;
            let arch_str = build_arch_str(
                spec.arch_feature_name(),
                spec.ft_in(),
                ft_out,
                l1_out,
                l2_in,
                l2_out,
                Some(28),
                None,
                None,
                None,
            );
            let parsed = parse_arch_str(&arch_str).expect("parses");
            assert_eq!(parsed.feature_set, fs);
            assert_eq!(parsed.ft_out, ft_out);
            assert_eq!(parsed.l1_out, l1_out);
            assert_eq!(parsed.l2_out, l2_out);
        }
    }

    #[test]
    fn parse_arch_str_rejects_unsupported_architectures() {
        use nnue_format::layerstack_weights::{EffectBucketArch, ThreatArch};

        let name = FeatureSet::HalfKaHmMerged.spec().arch_feature_name();
        let cases = [
            ("PSQT", Some(9), None, None),
            (
                "Threat",
                None,
                Some(ThreatArch {
                    dims: 128,
                    profile_id: 0,
                }),
                None,
            ),
            (
                "EffectBucket",
                None,
                None,
                Some(EffectBucketArch {
                    nb: 4,
                    king_bucketed: false,
                }),
            ),
        ];
        for (token, psqt, threat, effect) in cases {
            let arch_str = build_arch_str(
                name,
                73305,
                1536,
                16,
                30,
                32,
                Some(28),
                psqt,
                threat,
                effect,
            );
            let error = parse_arch_str(&arch_str).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert!(
                error.to_string().contains(token),
                "expected {token} in error, got: {error}"
            );
        }
        let error = parse_arch_str("qa=255").unwrap_err();
        assert!(
            error
                .to_string()
                .contains("requires a LayerStack FT scale of 127")
        );
    }

    fn header_bytes(version: u32, arch_str: &str, num_buckets: Option<u32>) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&version.to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes()); // network_hash (detect は無視)
        bytes.extend_from_slice(&(arch_str.len() as u32).to_le_bytes());
        bytes.extend_from_slice(arch_str.as_bytes());
        if let Some(n) = num_buckets {
            bytes.extend_from_slice(&n.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn detect_arch_rejects_non9_current_buckets_and_accepts_legacy_implicit9() {
        let arch_str = build_arch_str(
            FeatureSet::HalfKaHmMerged.spec().arch_feature_name(),
            73305,
            1536,
            16,
            30,
            32,
            Some(28),
            None,
            None,
            None,
        );

        let non9 = header_bytes(NNUE_VERSION, &arch_str, Some(4));
        let error =
            detect_arch(&mut std::io::Cursor::new(non9), YaneuraOuRouting::KingRank9).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(error.to_string().contains("LayerStacks"), "got: {error}");

        let legacy = header_bytes(LEGACY_NNUE_VERSION_BUCKETS9, &arch_str, None);
        let arch = detect_arch(
            &mut std::io::Cursor::new(legacy),
            YaneuraOuRouting::KingRank9,
        )
        .expect("legacy implicit 9");
        assert_eq!(arch.feature_set, FeatureSet::HalfKaHmMerged);
        assert_eq!(arch.ft_out, 1536);
        assert_eq!(arch.l1_out, 16);
        assert_eq!(arch.l2_out, 32);
    }
}
