// `nvidia-smi` / `nvcc` の出力から compute capability を読み取る純粋関数。
//
// build script が `include!` するため inner doc comment は使えない。

/// `nvidia-smi --query-gpu=compute_cap` の出力から最小の compute capability を返す。
///
/// PTX は前方互換なので、混載環境では最小値を選べば全 device で JIT できる。
pub(crate) fn minimum_compute_capability(stdout: &str) -> Option<u32> {
    stdout.lines().filter_map(parse_compute_capability).min()
}

/// `12.0` 形式を `120` へ正規化する。
pub(crate) fn parse_compute_capability(value: &str) -> Option<u32> {
    let (major, minor) = value.trim().split_once('.')?;
    if major.is_empty()
        || minor.is_empty()
        || !major.bytes().all(|byte| byte.is_ascii_digit())
        || !minor.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    format!("{major}{minor}").parse().ok()
}

/// `nvcc --list-gpu-arch` の出力から最大の対応 compute capability を返す。
///
/// `compute_90a` のような suffix 付き arch は数値 parse に失敗するため自然に除外される。
pub(crate) fn max_listed_compute_capability(stdout: &str) -> Option<u32> {
    stdout
        .lines()
        .filter_map(|line| line.trim().strip_prefix("compute_")?.parse().ok())
        .max()
}
