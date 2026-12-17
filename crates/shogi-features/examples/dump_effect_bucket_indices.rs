use std::env;
use std::fs::File;
use std::io::{self, Write};

use shogi_features::{EffectBucketConfig, collect_effect_bucket_features_board};
use shogi_format::types::Color;

#[path = "../tests/support/sfen.rs"]
mod sfen;
use sfen::parse_sfen;

const SFENS: [&str; 5] = [
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    "l4S2l/4g1gs1/5p1p1/pr2N1pkp/4Gn3/PP3PPPP/2GPP4/1K7/L3r+s2L w BS2N5Pb 1",
    "6n1l/2+S1k4/2lp4p/1np1B2b1/3PP4/1N1S3rP/1P2+pPP+p1/1p1G5/3KG2r1 b GSN2L4Pgs2p 1",
    "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
    "lnsgkgsnl/1r5b1/ppppppppp/9/4P4/9/PPPP1PPPP/1B5R1/LNSGKGSNL b - 1",
];

const CONFIGS: [(&str, EffectBucketConfig); 4] = [
    (
        "effect_bucket_2x2_kingfixed",
        EffectBucketConfig::KINGFIXED_2X2,
    ),
    (
        "effect_bucket_2x2_kingbucketed",
        EffectBucketConfig::KINGBUCKETED_2X2,
    ),
    (
        "effect_bucket_3x3_kingfixed",
        EffectBucketConfig::KINGFIXED_3X3,
    ),
    (
        "effect_bucket_3x3_kingbucketed",
        EffectBucketConfig::KINGBUCKETED_3X3,
    ),
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut out = output_writer()?;
    for (sfen_no, sfen) in SFENS.iter().enumerate() {
        let board = parse_sfen(sfen)?;
        for perspective in [Color::Black, Color::White] {
            for &(config_name, config) in &CONFIGS {
                let mut indices = collect_effect_bucket_features_board(&board, config, perspective);
                indices.sort_unstable();
                write!(
                    out,
                    "{sfen_no} {} {config_name} :",
                    perspective_label(perspective)
                )?;
                for idx in indices {
                    write!(out, " {idx}")?;
                }
                writeln!(out)?;
            }
        }
    }
    Ok(())
}

fn output_writer() -> io::Result<Box<dyn Write>> {
    match env::args_os().nth(1) {
        Some(path) => File::create(path).map(|f| Box::new(f) as Box<dyn Write>),
        None => Ok(Box::new(io::stdout())),
    }
}

fn perspective_label(color: Color) -> &'static str {
    match color {
        Color::Black => "B",
        Color::White => "W",
    }
}
