//! Lets previews, playback, and "Open" work for files inside archives.
//!
//! Those need a real file. A member gets a fixed path in a private folder up front and is
//! unpacked there the first time something is about to read it, usually off the main thread.

use std::collections::VecDeque;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::ingest::archive::extract_archive;
use crate::ml::tensor::fnv1a_64;

/// Unpacked files kept at once; members are at most 32 MB each.
const MAX_UNPACKED: usize = 8;

struct Member {
    path: PathBuf,
    archive: PathBuf,
    name: String,
}

static MEMBERS: Mutex<VecDeque<Member>> = Mutex::new(VecDeque::new());

fn folder() -> PathBuf {
    std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
        .unwrap_or_else(std::env::temp_dir)
        .join(format!("askme-members-{}", std::process::id()))
}

/// Path to read a file from: `source` itself, or where its archive `member` will be.
pub fn path_for(source: &str, member: Option<&str>) -> String {
    let Some(name) = member else {
        return source.to_string();
    };
    let base = Path::new(name).file_name().and_then(|s| s.to_str()).unwrap_or("file");
    let id = fnv1a_64(format!("{source}\0{name}").as_bytes());
    let path = folder().join(format!("{id:016x}")).join(base);
    let text = path.to_string_lossy().into_owned();
    if let Ok(mut members) = MEMBERS.lock() {
        if !members.iter().any(|m| m.path == path) {
            members.push_back(Member {
                path,
                archive: PathBuf::from(source),
                name: name.to_string(),
            });
        }
    }
    text
}

/// Unpacks `path` if it was handed out by [`path_for`] for an archive member and is not
/// there yet. Other paths are left alone.
pub fn ensure_unpacked(path: &Path) {
    if !path.starts_with(folder()) || path.exists() {
        return;
    }
    // Held while unpacking, so two readers never unpack the same archive at once.
    let Ok(mut members) = MEMBERS.lock() else {
        return;
    };
    let Some(pos) = members.iter().position(|m| m.path == path) else {
        return;
    };
    if path.exists() {
        return;
    }
    let Some(member) = members.remove(pos) else {
        return;
    };
    let data = extract_archive(&member.archive)
        .and_then(|entries| entries.into_iter().find(|e| e.name == member.name))
        .map(|e| e.data);
    if let (Some(data), Some(dir)) = (data, path.parent()) {
        let partial = path.with_extension("partial");
        let written = std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .and_then(|()| std::fs::write(&partial, data))
            .and_then(|()| std::fs::rename(&partial, path));
        if written.is_err() {
            let _ = std::fs::remove_file(&partial);
        }
    }
    // Most recently used last; the oldest unpacked files make room.
    members.push_back(member);
    let unpacked: Vec<PathBuf> = members.iter().map(|m| m.path.clone()).filter(|p| p.exists()).collect();
    for old in unpacked.iter().rev().skip(MAX_UNPACKED) {
        let _ = std::fs::remove_file(old);
    }
}

/// Deletes everything unpacked by this process, and by earlier ones that were killed
/// before they could clean up themselves.
pub fn clean_up() {
    let own = folder();
    let _ = std::fs::remove_dir_all(&own);
    let siblings = own.parent().and_then(|dir| std::fs::read_dir(dir).ok());
    for entry in siblings.into_iter().flatten().flatten() {
        let name = entry.file_name();
        let pid = name.to_str().and_then(|n| n.strip_prefix("askme-members-"));
        if pid.is_some_and(|pid| !Path::new("/proc").join(pid).exists()) {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn members_are_unpacked_on_demand_and_cleaned_up() {
        // Two stored entries in a minimal tar.
        let mut tar = Vec::new();
        for (name, body) in [("docs/a.txt", "alpha"), ("docs/b.txt", "beta")] {
            let mut header = [0u8; 512];
            header[..name.len()].copy_from_slice(name.as_bytes());
            header[124..135].copy_from_slice(format!("{:011o}", body.len()).as_bytes());
            header[156] = b'0';
            tar.extend_from_slice(&header);
            tar.extend_from_slice(body.as_bytes());
            tar.resize(tar.len().next_multiple_of(512), 0);
        }
        tar.resize(tar.len() + 1024, 0);
        let archive = std::env::temp_dir().join(format!("askme_members_{}.tar", std::process::id()));
        std::fs::write(&archive, tar).unwrap();
        let source = archive.to_str().unwrap();

        assert_eq!(path_for(source, None), source);
        let b = PathBuf::from(path_for(source, Some("docs/b.txt")));
        assert!(b.ends_with("b.txt") && !b.exists(), "nothing is unpacked in advance");
        ensure_unpacked(&b);
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "beta");
        ensure_unpacked(Path::new("/etc/hostname"));

        clean_up();
        assert!(!b.exists());
        let _ = std::fs::remove_file(&archive);
    }
}
