//! Re-indexing must read only what changed, forget what was deleted, and never lose
//! files just because a drive is disconnected.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use askme::index::store::{load_index, save_index};
use askme::index::sync::SyncReport;
use askme::index::AskMeIndex;
use askme::ingest::IngestProgress;
use askme::ml::AskMeEncoder;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("askme_sync_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir.canonicalize().unwrap())
    }

    fn write(&self, name: &str, body: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, body).unwrap();
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn names(index: &AskMeIndex) -> Vec<String> {
    let mut names: Vec<String> = index.files.iter().map(|f| f.display_name.clone()).collect();
    names.sort();
    names
}

fn add(index: &mut AskMeIndex, encoder: &AskMeEncoder, path: &Path) -> SyncReport {
    index.sync(Some(&[path.to_path_buf()]), false, encoder, None, None)
}

fn sync(index: &mut AskMeIndex, encoder: &AskMeEncoder) -> SyncReport {
    index.sync(None, false, encoder, None, None)
}

/// (indexed, removed, unchanged)
fn tally(r: SyncReport) -> (usize, usize, usize) {
    (r.indexed, r.removed, r.unchanged)
}

#[test]
fn sync_reads_only_changes_and_survives_a_restart() {
    let dir = TempDir::new("changes");
    let docs = dir.0.join("docs");
    dir.write("docs/alpha.txt", "walrus harbour report");
    let beta = dir.write("docs/beta.txt", "lantern oil invoice");
    dir.write("docs/sub/gamma.txt", "quarterly penguin budget");
    dir.write("docs/blob.bin", "\0\u{1}\u{2}");
    dir.write("docs/.ssh/id_ed25519", "PRIVATE KEY material that must stay out");
    let encoder = AskMeEncoder::new();
    let mut index = AskMeIndex::new();

    assert_eq!(tally(add(&mut index, &encoder, &docs)), (3, 0, 0));
    assert_eq!(names(&index), ["alpha.txt", "beta.txt", "gamma.txt"]);
    assert_eq!(tally(add(&mut index, &encoder, &docs)), (0, 0, 3), "nothing changed");

    // The folder is remembered across a save and load, including what had no content.
    let saved = dir.0.join("index.akm");
    save_index(&index, &saved).unwrap();
    let mut index = load_index(&saved).unwrap();
    assert_eq!(index.snapshot_sources().plan(std::slice::from_ref(&docs), false).pending(), 0);

    dir.write("docs/new.txt", "fresh orchard notes");
    fs::write(&beta, "lantern oil invoice, corrected and longer").unwrap();
    fs::remove_dir_all(docs.join("sub")).unwrap();
    assert_eq!(tally(sync(&mut index, &encoder)), (2, 1, 1));
    assert_eq!(names(&index), ["alpha.txt", "beta.txt", "new.txt"]);
    let hit = &index.search_matches("corrected invoice", &encoder, None, 5).matches[0];
    assert_eq!(hit.display_name, "beta.txt");
    assert!(index.search_matches("penguin", &encoder, None, 5).matches.is_empty());
    assert_eq!(tally(index.sync(None, true, &encoder, None, None)), (3, 0, 0), "forced");
}

#[test]
fn disconnected_drives_keep_their_files() {
    let dir = TempDir::new("drives");
    dir.write("usb/photo_notes.txt", "holiday photo notes");
    dir.write("home/local.txt", "local notes");
    dir.write("home/nas/remote.txt", "remote notes");
    let encoder = AskMeEncoder::new();
    let mut index = AskMeIndex::new();
    add(&mut index, &encoder, &dir.0.join("usb"));
    add(&mut index, &encoder, &dir.0.join("home"));

    // Unplugged: the mount point disappears. Unmounted: it stays, but empty.
    fs::rename(dir.0.join("usb"), dir.0.join("elsewhere")).unwrap();
    fs::rename(dir.0.join("home/nas/remote.txt"), dir.0.join("remote.txt")).unwrap();
    assert_eq!(sync(&mut index, &encoder).removed, 0);
    assert_eq!(names(&index), ["local.txt", "photo_notes.txt", "remote.txt"]);
}

#[test]
fn removed_files_stay_out_until_added_again() {
    let dir = TempDir::new("removed");
    let secret = dir.write("docs/diary.txt", "private diary");
    dir.write("docs/public.txt", "public notes");
    let encoder = AskMeEncoder::new();
    let mut index = AskMeIndex::new();
    add(&mut index, &encoder, &dir.0.join("docs"));

    assert_eq!(index.remove_path(&secret), 1);
    assert_eq!(tally(sync(&mut index, &encoder)), (0, 0, 1));
    assert_eq!(names(&index), ["public.txt"]);
    assert_eq!(tally(add(&mut index, &encoder, &secret)), (1, 0, 0));
    assert_eq!(names(&index), ["diary.txt", "public.txt"]);

    // Removing the folder itself forgets it entirely.
    assert_eq!(index.remove_path(&dir.0.join("docs")), 2);
    assert_eq!(tally(sync(&mut index, &encoder)), (0, 0, 0));
    assert!(index.catalog.roots.is_empty() && index.catalog.excluded.is_empty());
}

#[test]
fn a_stopped_run_keeps_what_it_read_and_resumes_later() {
    let dir = TempDir::new("stop");
    for i in 0..40 {
        dir.write(&format!("docs/n{i}.txt"), &format!("note number {i} about gardens"));
    }
    let encoder = AskMeEncoder::new();
    let mut index = AskMeIndex::new();
    let progress = IngestProgress::default();
    progress.cancel.store(true, Ordering::Relaxed);
    let inputs = [dir.0.join("docs")];
    let report = index.sync(Some(&inputs), false, &encoder, Some(&progress), None);
    assert!(report.stopped);
    assert_eq!(report.indexed, 0);
    assert_eq!(sync(&mut index, &encoder).indexed, 40, "the folder was remembered");
}

#[test]
fn indexes_from_older_versions_are_read_again_once() {
    let dir = TempDir::new("upgrade");
    let docs = dir.0.join("docs");
    dir.write("docs/a.txt", "walrus harbour report");
    let encoder = AskMeEncoder::new();
    let mut index = AskMeIndex::new();
    add(&mut index, &encoder, &docs);
    let saved = dir.0.join("old.akm");
    save_index(&index, &saved).unwrap();

    // v0.3.0 files end right after the last section, without a catalog.
    let bytes = fs::read(&saved).unwrap();
    let catalog = bytes.windows(4).rposition(|w| w == b"CATL").unwrap();
    fs::write(&saved, &bytes[..catalog]).unwrap();
    let mut old = load_index(&saved).unwrap();
    assert!(!old.search_matches("walrus", &encoder, None, 5).matches.is_empty());
    assert_eq!(tally(add(&mut old, &encoder, &docs)), (1, 0, 0));
    assert_eq!(tally(add(&mut old, &encoder, &docs)), (0, 0, 1));
}

#[test]
fn large_image_batches_keep_every_pinpoint_region() {
    let dir = TempDir::new("images");
    // A red disc on white, as a tiny PPM; 700 files is past the old 512-file cache.
    let mut ppm = b"P6\n64 64\n255\n".to_vec();
    for y in 0..64i32 {
        for x in 0..64i32 {
            let inside = (x - 24).pow(2) + (y - 24).pow(2) < 14 * 14;
            ppm.extend_from_slice(if inside { &[220, 30, 30] } else { &[245, 245, 245] });
        }
    }
    fs::create_dir_all(dir.0.join("img")).unwrap();
    for i in 0..700 {
        fs::write(dir.0.join(format!("img/{i}.ppm")), &ppm).unwrap();
    }
    let encoder = AskMeEncoder::new();
    let mut index = AskMeIndex::new();
    add(&mut index, &encoder, &dir.0.join("img"));
    assert_eq!(index.files.len(), 700);
    let without = index.chunks.iter().filter(|c| c.regions.is_empty()).count();
    assert_eq!(without, 0, "{without} images lost their regions");
}
