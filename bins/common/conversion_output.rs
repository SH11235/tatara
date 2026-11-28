use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;

#[cfg(windows)]
#[path = "windows_file_identity.rs"]
mod windows_file_identity;

pub(super) fn open(input: &File, path: &Path) -> io::Result<File> {
    // Compare the open handles so a path change cannot turn truncation into an input overwrite.
    let output = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    if same_file(input, &output)? {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "input and output refer to the same file",
        ));
    }
    if output.metadata()?.is_file() {
        output.set_len(0)?;
    }
    Ok(output)
}

#[cfg(unix)]
fn same_file(input: &File, output: &File) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;

    let input = input.metadata()?;
    let output = output.metadata()?;
    Ok(input.dev() == output.dev() && input.ino() == output.ino())
}

#[cfg(windows)]
fn same_file(input: &File, output: &File) -> io::Result<bool> {
    use windows_file_identity::windows_file_identity;

    Ok(windows_file_identity(input)? == windows_file_identity(output)?)
}

#[cfg(not(any(unix, windows)))]
fn same_file(_input: &File, _output: &File) -> io::Result<bool> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "checking whether input and output refer to the same file is unsupported",
    ))
}

#[cfg(all(test, any(unix, windows)))]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;

    #[test]
    fn rejects_aliases_without_truncating_input() {
        let dir = tempfile::tempdir().unwrap();
        let input_path = dir.path().join("input.bin");
        let hardlink = dir.path().join("linked.bin");
        let alternate_path = dir.path().join("nested").join("..").join("input.bin");
        fs::create_dir(dir.path().join("nested")).unwrap();
        fs::write(&input_path, b"input weights").unwrap();
        fs::hard_link(&input_path, &hardlink).unwrap();
        let input = File::open(&input_path).unwrap();

        for path in [alternate_path, hardlink] {
            assert_eq!(
                open(&input, &path).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
            assert_eq!(fs::read(path).unwrap(), b"input weights");
        }
        assert_eq!(fs::read(input_path).unwrap(), b"input weights");
    }

    #[cfg(unix)]
    #[test]
    fn writes_to_a_device_without_truncating_it() {
        let input = tempfile::tempfile().unwrap();
        open(&input, Path::new("/dev/null"))
            .unwrap()
            .write_all(b"converted")
            .unwrap();
    }

    #[test]
    fn creates_and_overwrites_distinct_output() {
        let dir = tempfile::tempdir().unwrap();
        let input_path = dir.path().join("input.bin");
        let output_path = dir.path().join("output.bin");
        fs::write(&input_path, b"input weights").unwrap();
        let input = File::open(&input_path).unwrap();

        for data in [b"converted".as_slice(), b"shorter".as_slice()] {
            open(&input, &output_path).unwrap().write_all(data).unwrap();
            assert_eq!(fs::read(&output_path).unwrap(), data);
        }
        assert_eq!(fs::read(input_path).unwrap(), b"input weights");
    }
}
