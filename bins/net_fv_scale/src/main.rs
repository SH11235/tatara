use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use clap::{ArgGroup, Parser};
use nnue_format::{
    layerstack_weights::{
        LEB128_MAGIC, LEGACY_NNUE_VERSION_BUCKETS9, NNUE_VERSION as LAYERSTACK_NNUE_VERSION,
    },
    simple_weights::NNUE_VERSION as SIMPLE_NNUE_VERSION,
};

#[cfg(windows)]
#[path = "../../common/windows_file_identity.rs"]
mod windows_file_identity;

const HEADER_LEN: usize = 12;
const MAX_ARCH_LEN: usize = 16_384;

#[derive(Parser)]
#[command(group(
    ArgGroup::new("operation")
        .required(true)
        .args(["fv_scale", "remove"])
))]
struct Args {
    /// NNUE .bin to read.
    #[arg(long)]
    input: PathBuf,
    /// Path for the rewritten NNUE .bin.
    #[arg(long)]
    output: PathBuf,
    /// Set fv_scale in the range 1..=128.
    #[arg(long, value_name = "N", value_parser = parse_fv_scale)]
    fv_scale: Option<u8>,
    /// Remove fv_scale from a LayerStack architecture string. Simple/HalfKP loaders require it.
    #[arg(long)]
    remove: bool,
}

#[derive(Clone, Copy)]
enum Rewrite {
    Set(u8),
    Remove,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let rewrite = match args.fv_scale {
        Some(value) => Rewrite::Set(value),
        None => Rewrite::Remove,
    };
    rewrite_file(&args.input, &args.output, rewrite)
}

fn rewrite_file(
    input_path: &Path,
    output_path: &Path,
    rewrite: Rewrite,
) -> Result<(), Box<dyn std::error::Error>> {
    reject_symlink_output(output_path)?;
    if paths_alias(input_path, output_path)? {
        return Err(format!(
            "input and output refer to the same file: `{}`",
            input_path.display()
        )
        .into());
    }

    let input = fs::read(input_path)?;
    let output = rewrite_fv_scale(&input, rewrite)?;
    write_atomic(output_path, &output)?;
    Ok(())
}

fn reject_symlink_output(output_path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(output_path) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "`--output` path `{}` is a symlink; specify the link target path directly",
                output_path.display()
            ),
        )),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

fn paths_alias(input_path: &Path, output_path: &Path) -> io::Result<bool> {
    let input_metadata = fs::metadata(input_path)?;
    let output_metadata = match fs::metadata(output_path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error),
    };

    if same_file_identity(input_path, output_path, &input_metadata, &output_metadata)? {
        return Ok(true);
    }

    Ok(matches!(
        (fs::canonicalize(input_path), fs::canonicalize(output_path)),
        (Ok(input), Ok(output)) if input == output
    ))
}

#[cfg(unix)]
fn same_file_identity(
    _left_path: &Path,
    _right_path: &Path,
    left: &fs::Metadata,
    right: &fs::Metadata,
) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;

    Ok(left.dev() == right.dev() && left.ino() == right.ino())
}

#[cfg(windows)]
fn same_file_identity(
    left_path: &Path,
    right_path: &Path,
    _left: &fs::Metadata,
    _right: &fs::Metadata,
) -> io::Result<bool> {
    use windows_file_identity::windows_file_identity;

    Ok(file_identities_match(
        fs::File::open(left_path).and_then(|file| windows_file_identity(&file)),
        fs::File::open(right_path).and_then(|file| windows_file_identity(&file)),
    ))
}

#[cfg(windows)]
fn file_identities_match<T: PartialEq>(left: io::Result<T>, right: io::Result<T>) -> bool {
    matches!((left, right), (Ok(left), Ok(right)) if left == right)
}

#[cfg(not(any(unix, windows)))]
fn same_file_identity(
    _left_path: &Path,
    _right_path: &Path,
    _left: &fs::Metadata,
    _right: &fs::Metadata,
) -> io::Result<bool> {
    Ok(false)
}

fn partial_path(output_path: &Path) -> PathBuf {
    let mut partial = OsString::from(output_path.as_os_str());
    partial.push(".partial");
    PathBuf::from(partial)
}

/// Replaces `output_path` atomically after writing its complete contents to a partial file.
///
/// On Unix, an existing output's permissions are copied to the partial file before replacement.
/// On Windows, rename replaces the file object and may replace a file-specific ACL with an ACL
/// inherited from the parent directory; preserving the complete ACL would require `ReplaceFile`.
fn write_atomic(output_path: &Path, contents: &[u8]) -> io::Result<()> {
    let partial_path = partial_path(output_path);
    let absolute_partial_path = std::path::absolute(&partial_path)?;
    #[cfg(unix)]
    let output_permissions = match fs::metadata(output_path) {
        Ok(metadata) => Some(metadata.permissions()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error),
    };

    let mut partial = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&partial_path)
        .map_err(|error| {
            if error.kind() == io::ErrorKind::AlreadyExists {
                io::Error::new(
                    error.kind(),
                    format!(
                        "partial output `{}` already exists; remove it manually and retry: {error}",
                        absolute_partial_path.display()
                    ),
                )
            } else {
                error
            }
        })?;

    #[cfg(unix)]
    if let Some(permissions) = output_permissions
        && let Err(error) = partial.set_permissions(permissions)
    {
        drop(partial);
        return Err(cleanup_partial(&partial_path, error));
    }

    let write_result = partial.write_all(contents).and_then(|()| partial.flush());
    drop(partial);
    if let Err(error) = write_result {
        return Err(cleanup_partial(&partial_path, error));
    }

    if let Err(error) = fs::rename(&partial_path, output_path) {
        return Err(cleanup_partial(&partial_path, error));
    }
    Ok(())
}

fn cleanup_partial(partial_path: &Path, operation_error: io::Error) -> io::Error {
    match fs::remove_file(partial_path) {
        Ok(()) => operation_error,
        Err(cleanup_error) => io::Error::new(
            operation_error.kind(),
            format!(
                "{operation_error}; also failed to remove `{}`: {cleanup_error}",
                partial_path.display()
            ),
        ),
    }
}

fn parse_fv_scale(value: &str) -> Result<u8, String> {
    let value = value
        .parse::<i32>()
        .map_err(|_| "fv_scale must be an integer in the range 1..=128".to_string())?;
    u8::try_from(value)
        .ok()
        .filter(|value| (1..=128).contains(value))
        .ok_or_else(|| "fv_scale must be in the range 1..=128".to_string())
}

fn rewrite_fv_scale(input: &[u8], rewrite: Rewrite) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    if input.len() < HEADER_LEN {
        return Err("input is too short for an NNUE header".into());
    }

    let version = read_u32(input, 0)?;
    if version != LAYERSTACK_NNUE_VERSION
        && version != LEGACY_NNUE_VERSION_BUCKETS9
        && version != SIMPLE_NNUE_VERSION
    {
        return Err(format!(
            "unsupported NNUE version: {version:#x} (expected LayerStack \
             {LAYERSTACK_NNUE_VERSION:#x} or {LEGACY_NNUE_VERSION_BUCKETS9:#x}, or \
             simple/HalfKP {SIMPLE_NNUE_VERSION:#x})"
        )
        .into());
    }

    let arch_len = read_u32(input, 8)? as usize;
    let arch_end = HEADER_LEN
        .checked_add(arch_len)
        .ok_or("arch string length overflows usize")?;
    if arch_len == 0 || arch_len > MAX_ARCH_LEN || arch_end > input.len() {
        return Err(format!("invalid arch string length: {arch_len}").into());
    }
    let arch = std::str::from_utf8(&input[HEADER_LEN..arch_end])?;
    if version == SIMPLE_NNUE_VERSION {
        validate_simple(input, arch_end, arch)?;
        if matches!(rewrite, Rewrite::Remove) {
            return Err(concat!(
                "cannot remove fv_scale from a simple/HalfKP net: its loader requires the ",
                "fv_scale token, so removing it would make the rewritten net impossible to reload"
            )
            .into());
        }
    } else {
        validate_layerstack(input, version, arch_end, arch)?;
    }

    let new_arch = rewrite_arch(arch, rewrite)?;
    if new_arch.len() > MAX_ARCH_LEN {
        return Err(format!(
            "rewritten arch string length exceeds the maximum of {MAX_ARCH_LEN} bytes: {}",
            new_arch.len()
        )
        .into());
    }
    let new_arch_len = u32::try_from(new_arch.len())?;
    let mut output = Vec::with_capacity(
        input
            .len()
            .checked_add(new_arch.len())
            .and_then(|len| len.checked_sub(arch_len))
            .ok_or("output length overflows usize")?,
    );
    output.extend_from_slice(&input[..8]);
    output.extend_from_slice(&new_arch_len.to_le_bytes());
    output.extend_from_slice(new_arch.as_bytes());
    output.extend_from_slice(&input[arch_end..]);
    Ok(output)
}

fn validate_layerstack(
    input: &[u8],
    version: u32,
    arch_end: usize,
    arch: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    if !arch.starts_with("Features=")
        || !arch.contains(",Network=AffineTransform[")
        || !arch.contains("InputSlice[")
    {
        return Err("input architecture is not a LayerStack architecture string".into());
    }

    let fields_after_arch = if version == LAYERSTACK_NNUE_VERSION {
        8
    } else {
        4
    };
    let leb128_offset = arch_end
        .checked_add(fields_after_arch)
        .ok_or("LayerStack payload offset overflows usize")?;
    let magic_end = leb128_offset
        .checked_add(LEB128_MAGIC.len())
        .ok_or("LayerStack payload offset overflows usize")?;
    if input.get(leb128_offset..magic_end) != Some(LEB128_MAGIC) {
        return Err("input does not contain a LayerStack feature-transformer payload".into());
    }
    Ok(())
}

/// This tool does not interpret the payload. Payload integrity, including truncation and
/// corruption, is outside its validation scope; validate the rewritten net by loading it with the
/// actual NNUE loader.
fn validate_simple(
    input: &[u8],
    arch_end: usize,
    arch: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    if !arch.starts_with("Features=HalfKP")
        || !arch.contains(",Network=AffineTransform[")
        || !arch.contains("InputSlice[")
    {
        return Err("input architecture is not a simple HalfKP architecture string".into());
    }
    if arch_end == input.len() {
        return Err("simple/HalfKP payload is empty".into());
    }
    Ok(())
}

fn rewrite_arch(arch: &str, rewrite: Rewrite) -> Result<String, Box<dyn std::error::Error>> {
    let mut tokens = arch.split(',').collect::<Vec<_>>();
    let mut scale_index = None;
    for (index, token) in tokens.iter().enumerate() {
        if let Some(value) = token.strip_prefix("fv_scale=") {
            if scale_index.replace(index).is_some() {
                return Err("architecture string contains multiple fv_scale tokens".into());
            }
            if value.is_empty() {
                return Err("architecture string contains an empty fv_scale token".into());
            }
        }
    }

    match rewrite {
        Rewrite::Set(value) => {
            let token = format!("fv_scale={value}");
            if let Some(index) = scale_index {
                tokens[index] = &token;
            } else {
                let index = tokens
                    .iter()
                    .position(|token| {
                        token.starts_with("ThreatWidth=") || token.starts_with("ls_bucket=")
                    })
                    .unwrap_or(tokens.len());
                tokens.insert(index, &token);
            }
            Ok(tokens.join(","))
        }
        Rewrite::Remove => {
            if let Some(index) = scale_index {
                tokens.remove(index);
            }
            Ok(tokens.join(","))
        }
    }
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, Box<dyn std::error::Error>> {
    let end = offset.checked_add(4).ok_or("u32 offset overflows usize")?;
    let field = bytes
        .get(offset..end)
        .ok_or("input ended while reading a u32 field")?;
    Ok(u32::from_le_bytes(field.try_into()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nnue_format::layerstack_weights::DEFAULT_NUM_BUCKETS;
    use nnue_format::{LayerStackWeights, SimpleActivation, SimpleId, SimpleWeights};
    use shogi_features::FeatureSet;
    use std::sync::atomic::{AtomicU64, Ordering};

    const ARCH_WITHOUT_SCALE: &str = "Features=HalfKaHmMerged(Friend)[73305->1536x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-30](SqrClippedReLU[30](AffineTransform[16<-3072](InputSlice[3072(0:3072)])))))";
    const TEST_FT_OUT: usize = 8;
    const TEST_L1_OUT: usize = 4;
    const TEST_L2_OUT: usize = 3;

    static NEXT_TEMP_DIR: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn real_layerstack_file_round_trips_set_and_remove() {
        let spec = FeatureSet::HalfKaHmMerged.spec();
        let net = LayerStackWeights::zeroed(
            spec,
            TEST_FT_OUT,
            TEST_L1_OUT,
            TEST_L2_OUT,
            DEFAULT_NUM_BUCKETS,
        );

        let mut without_scale = Vec::new();
        net.save_quantised(&mut without_scale, None).unwrap();
        let set = rewrite_fv_scale(&without_scale, Rewrite::Set(37)).unwrap();
        assert!(arch_str(&set).ends_with(",fv_scale=37"));
        load_real_file(&set, spec);
        assert_eq!(rewrite_fv_scale(&set, Rewrite::Set(37)).unwrap(), set);

        let removed = rewrite_fv_scale(&set, Rewrite::Remove).unwrap();
        assert_eq!(removed, without_scale);
        assert!(!arch_str(&removed).contains("fv_scale="));
        load_real_file(&removed, spec);
        assert_eq!(
            rewrite_fv_scale(&removed, Rewrite::Remove).unwrap(),
            removed
        );

        let mut with_scale = Vec::new();
        net.save_quantised(&mut with_scale, Some(28)).unwrap();
        let removed = rewrite_fv_scale(&with_scale, Rewrite::Remove).unwrap();
        assert!(!arch_str(&removed).contains("fv_scale="));
        load_real_file(&removed, spec);
        let restored = rewrite_fv_scale(&removed, Rewrite::Set(28)).unwrap();
        assert_eq!(restored, with_scale);
        load_real_file(&restored, spec);
    }

    #[test]
    fn spec_exports_round_trip_set_and_remove() {
        let spec = FeatureSet::HalfKaHmMerged.spec();
        let routing: shogi_features::BucketSpec =
            "handmajor4+ownking:2/3/7+oppking:2/3/7".parse().unwrap();
        let count = routing.num_buckets();
        let mut net = LayerStackWeights::zeroed(spec, TEST_FT_OUT, TEST_L1_OUT, TEST_L2_OUT, count);
        net.bucket_spec = Some(routing);
        let save = |scale| {
            let mut bytes = Vec::new();
            net.save_quantised(&mut bytes, scale).unwrap();
            bytes
        };
        let original = save(Some(24));
        let set = rewrite_fv_scale(&original, Rewrite::Set(37)).unwrap();
        assert_eq!(set, save(Some(37)));
        let removed = rewrite_fv_scale(&original, Rewrite::Remove).unwrap();
        assert_eq!(removed, save(None));
        let restored = rewrite_fv_scale(&removed, Rewrite::Set(24)).unwrap();
        assert_eq!(restored, original);
        for (bytes, scale) in [(&set, Some(37)), (&removed, None), (&restored, Some(24))] {
            let loaded = LayerStackWeights::load_quantised(
                &mut &bytes[..],
                spec,
                TEST_FT_OUT,
                TEST_L1_OUT,
                TEST_L2_OUT,
                count,
            )
            .unwrap();
            assert_eq!(loaded.bucket_spec, net.bucket_spec);
            let mut exported = Vec::new();
            loaded.save_quantised(&mut exported, scale).unwrap();
            assert_eq!(exported, save(scale));
        }
    }

    #[test]
    fn real_simple_file_round_trips_set() {
        let id = SimpleId {
            feature_set: FeatureSet::HalfKp.spec(),
            activation: SimpleActivation::CReLU,
            ft_out: TEST_FT_OUT,
            l1_out: TEST_L1_OUT,
            l2_out: TEST_L2_OUT,
        };
        let net = SimpleWeights::zeroed(id, 7);
        let mut input = Vec::new();
        net.save_quantised(&mut input).unwrap();

        let output = rewrite_fv_scale(&input, Rewrite::Set(37)).unwrap();
        let loaded = SimpleWeights::load(&mut std::io::Cursor::new(&output), id).unwrap();

        assert_eq!(loaded.fv_scale, 37);
        assert!(arch_str(&output).ends_with(",fv_scale=37"));
    }

    #[test]
    fn rejects_hard_link_output_alias_without_changing_input() {
        let temp = TestDir::new();
        let input_path = temp.path.join("input.bin");
        let output_path = temp.path.join("output.bin");
        let input = layerstack_file(ARCH_WITHOUT_SCALE);
        fs::write(&input_path, &input).unwrap();
        fs::hard_link(&input_path, &output_path).unwrap();

        let error = rewrite_file(&input_path, &output_path, Rewrite::Set(37)).unwrap_err();

        assert!(error.to_string().contains("refer to the same file"));
        assert_eq!(fs::read(&input_path).unwrap(), input);
        assert_eq!(fs::read(&output_path).unwrap(), input);
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_output_without_touching_link_or_target() {
        let temp = TestDir::new();
        let input_path = temp.path.join("input.bin");
        let target_path = temp.path.join("model.bin");
        let output_path = temp.path.join("current.nnue");
        fs::write(&input_path, layerstack_file(ARCH_WITHOUT_SCALE)).unwrap();
        fs::write(&target_path, b"original model").unwrap();
        std::os::unix::fs::symlink(&target_path, &output_path).unwrap();

        assert!(rewrite_file(&input_path, &output_path, Rewrite::Set(37)).is_err());
        assert_eq!(fs::read_link(&output_path).unwrap(), target_path);
        assert_eq!(fs::read(&target_path).unwrap(), b"original model");
    }

    #[test]
    fn rewrite_file_creates_and_overwrites_regular_output() {
        let temp = TestDir::new();
        let input_path = temp.path.join("input.bin");
        let output_path = temp.path.join("output.bin");
        let partial_path = partial_path(&output_path);
        let input = layerstack_file(ARCH_WITHOUT_SCALE);
        fs::write(&input_path, &input).unwrap();

        rewrite_file(&input_path, &output_path, Rewrite::Set(37)).unwrap();
        assert_eq!(
            fs::read(&output_path).unwrap(),
            rewrite_fv_scale(&input, Rewrite::Set(37)).unwrap()
        );

        rewrite_file(&input_path, &output_path, Rewrite::Set(41)).unwrap();
        assert_eq!(
            fs::read(&output_path).unwrap(),
            rewrite_fv_scale(&input, Rewrite::Set(41)).unwrap()
        );
        assert!(!partial_path.exists());
    }

    fn layerstack_file(arch: &str) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&LAYERSTACK_NNUE_VERSION.to_le_bytes());
        bytes.extend_from_slice(&0x1234_5678_u32.to_le_bytes());
        bytes.extend_from_slice(&(arch.len() as u32).to_le_bytes());
        bytes.extend_from_slice(arch.as_bytes());
        bytes.extend_from_slice(&9_u32.to_le_bytes());
        bytes.extend_from_slice(&0x9abc_def0_u32.to_le_bytes());
        bytes.extend_from_slice(LEB128_MAGIC);
        bytes.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
        bytes
    }

    fn arch_str(bytes: &[u8]) -> &str {
        let arch_len = read_u32(bytes, 8).unwrap() as usize;
        std::str::from_utf8(&bytes[HEADER_LEN..HEADER_LEN + arch_len]).unwrap()
    }

    fn load_real_file(bytes: &[u8], spec: shogi_features::FeatureSetSpec) {
        let mut cursor = std::io::Cursor::new(bytes);
        LayerStackWeights::load_quantised(
            &mut cursor,
            spec,
            TEST_FT_OUT,
            TEST_L1_OUT,
            TEST_L2_OUT,
            DEFAULT_NUM_BUCKETS,
        )
        .unwrap();
    }

    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new() -> Self {
            let sequence = NEXT_TEMP_DIR.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("net-fv-scale-{}-{sequence}", std::process::id()));
            fs::create_dir(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.path).unwrap();
        }
    }
}
