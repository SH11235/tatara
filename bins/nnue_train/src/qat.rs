//! Dense-only quantization contract. FT accumulation remains floating point.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub(crate) enum QatMode {
    #[default]
    Off,
    Dense,
}

impl QatMode {
    #[cfg(feature = "gpu")]
    pub(crate) fn active(self, warmup: Option<u64>, completed_steps: u64) -> bool {
        self == Self::Dense && completed_steps >= warmup.unwrap_or(0)
    }

    #[cfg(any(feature = "gpu", test))]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Dense => "dense",
        }
    }
}

#[cfg(any(feature = "gpu", test))]
pub(crate) fn resolve_warmup(
    requested: Option<u64>,
    saved: Option<u64>,
    mode: QatMode,
    resume: bool,
    forward_only: bool,
) -> Result<Option<u64>, Box<dyn std::error::Error>> {
    if forward_only && resume {
        return Ok(if mode == QatMode::Off { None } else { saved });
    }
    if resume && requested.is_some() && requested != saved {
        return Err("--qat-warmup-steps does not match the resumed checkpoint".into());
    }
    let warmup = if resume { saved } else { requested };
    if warmup.is_some() && mode != QatMode::Dense {
        if resume {
            return Err(
                "this checkpoint has QAT warmup; training cannot resume with --qat off".into(),
            );
        }
        return Err("--qat-warmup-steps requires --qat dense".into());
    }
    Ok(warmup)
}

#[cfg(test)]
mod warmup_tests {
    use super::*;

    #[test]
    fn resume_inherits_and_rejects_changed_warmup() {
        for saved in [None, Some(0), Some(2)] {
            assert_eq!(
                resolve_warmup(None, saved, QatMode::Dense, true, false).unwrap(),
                saved
            );
            assert_eq!(
                resolve_warmup(saved, saved, QatMode::Dense, true, false).unwrap(),
                saved
            );
            assert!(resolve_warmup(Some(3), saved, QatMode::Dense, true, false).is_err());
            assert_eq!(
                resolve_warmup(Some(3), saved, QatMode::Off, true, true).unwrap(),
                None
            );
        }
        for saved in [Some(0), Some(2)] {
            assert_eq!(
                resolve_warmup(None, saved, QatMode::Off, true, false)
                    .unwrap_err()
                    .to_string(),
                "this checkpoint has QAT warmup; training cannot resume with --qat off"
            );
            assert_eq!(
                resolve_warmup(None, saved, QatMode::Off, true, true).unwrap(),
                None
            );
            assert_eq!(
                resolve_warmup(Some(3), saved, QatMode::Dense, true, true).unwrap(),
                saved
            );
        }
        assert_eq!(
            resolve_warmup(Some(3), Some(2), QatMode::Dense, false, false).unwrap(),
            Some(3)
        );
    }
}
