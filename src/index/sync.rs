//! Keeping the index in step with the files on disk.
//!
//! [`AskMeIndex::sync`] reads only what is new or changed since last time, drops what
//! was deleted, and remembers added folders so later syncs also find new files in them.

use std::collections::{HashMap, HashSet};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crate::index::store::save_index;
use crate::index::AskMeIndex;
use crate::ingest::{expand_input_paths, ingest_files, take_file_chunk_extras, IngestProgress};
use crate::ml::AskMeEncoder;

/// Bump when text extraction or encoding improves: the next sync then re-reads files
/// indexed by older versions once, instead of treating them as unchanged.
pub const INGEST_VERSION: u32 = 1;

/// Files read between two chances to store progress.
const BATCH_FILES: usize = 256;
/// How often a long run stores progress, so closing the app loses little work.
const CHECKPOINT_EVERY: Duration = Duration::from_secs(20);

/// External programs that decide whether some formats can be read at all.
const HELPER_TOOLS: &[&str] = &["ffmpeg", "ffprobe", "pdftotext", "pdftoppm", "tesseract", "7z", "tar", "xz", "zstd", "bzip2"];

/// Size and modification time of a file when it was last read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stamp {
    pub mtime: u64,
    pub size: u64,
}

/// What the user asked AskMe to index, stored with the index.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Catalog {
    /// Folders to look through on every sync.
    pub roots: Vec<PathBuf>,
    /// Files and folders the user removed; syncs skip them until they are added again.
    pub excluded: Vec<PathBuf>,
    /// Files with nothing to index, so syncs need not read them again.
    pub unreadable: HashMap<PathBuf, Stamp>,
    /// [`HELPER_TOOLS`] installed when `unreadable` was recorded, one bit each.
    pub tools: u32,
}

/// What a sync would do.
#[derive(Clone, Debug, Default)]
pub struct SyncPlan {
    pub to_read: Vec<PathBuf>,
    pub gone: Vec<PathBuf>,
    pub unchanged: usize,
}

impl SyncPlan {
    pub fn pending(&self) -> usize {
        self.to_read.len() + self.gone.len()
    }
}

/// What a sync did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SyncReport {
    /// Files (or archive members) added or updated.
    pub indexed: usize,
    /// Sections those files were split into.
    pub sections: usize,
    pub removed: usize,
    pub unchanged: usize,
    /// The run was cancelled; the rest is picked up by the next sync.
    pub stopped: bool,
}

impl SyncReport {
    /// Combines two consecutive runs.
    pub fn then(self, next: Self) -> Self {
        Self {
            indexed: self.indexed + next.indexed,
            sections: self.sections + next.sections,
            removed: self.removed + next.removed,
            unchanged: next.unchanged,
            stopped: self.stopped || next.stopped,
        }
    }

    pub fn changed(&self) -> bool {
        self.indexed + self.removed > 0
    }

    /// One line for the status bar or terminal.
    pub fn summary(&self) -> String {
        let files = |n: usize| format!("{n} {}", if n == 1 { "file" } else { "files" });
        let mut parts = Vec::new();
        if self.indexed > 0 {
            parts.push(format!("{} indexed", files(self.indexed)));
        }
        if self.removed > 0 {
            parts.push(format!("{} removed", files(self.removed)));
        }
        if self.unchanged > 0 {
            parts.push(format!("{} unchanged", files(self.unchanged)));
        }
        if parts.is_empty() {
            parts.push("Nothing to index".into());
        }
        if self.stopped {
            parts.insert(0, "Stopped early".into());
        }
        parts.join(" · ")
    }
}

/// The part of the index needed to plan a sync; cheap to hand to another thread.
#[derive(Clone, Debug)]
pub struct SourceSnapshot {
    /// Indexed files by path. `None` size: an archive, whose members have their own sizes.
    known: HashMap<PathBuf, (u64, Option<u64>)>,
    catalog: Catalog,
}

impl SourceSnapshot {
    /// Everything the user has added: remembered folders plus files added on their own.
    pub fn everything(&self) -> Vec<PathBuf> {
        let mut inputs = self.catalog.roots.clone();
        inputs.extend(
            self.known
                .keys()
                .filter(|p| p.is_absolute() && !is_under_any(p, &self.catalog.roots))
                .cloned(),
        );
        inputs
    }

    /// Compares `inputs` (files or folders) with the index. `force` re-reads everything.
    pub fn plan(&self, inputs: &[PathBuf], force: bool) -> SyncPlan {
        let mut plan = SyncPlan::default();
        let files = expand_input_paths(inputs);
        let present: HashSet<&PathBuf> = files.iter().collect();
        let retry_unreadable = self.catalog.tools != installed_tools();

        for file in &files {
            if is_under_any(file, &self.catalog.excluded) {
                continue;
            }
            let Some(now) = stamp(file) else {
                continue;
            };
            let up_to_date = match self.known.get(file) {
                Some(&(mtime, size)) => mtime == now.mtime && size.is_none_or(|s| s == now.size),
                None => !retry_unreadable && self.catalog.unreadable.get(file) == Some(&now),
            };
            if up_to_date && !force {
                plan.unchanged += self.known.contains_key(file) as usize;
            } else {
                plan.to_read.push(file.clone());
            }
        }

        let folders: Vec<&PathBuf> = inputs.iter().filter(|p| p.is_dir()).collect();
        let single: HashSet<&PathBuf> = inputs.iter().collect();
        plan.gone = self
            .known
            .keys()
            .filter(|p| !present.contains(p))
            .filter(|p| match folders.iter().find(|root| p.starts_with(root)) {
                Some(root) => is_deleted(p, root),
                None => single.contains(p) && p.parent().is_some_and(|dir| is_deleted(p, dir)),
            })
            .cloned()
            .collect();
        plan.gone.sort();
        plan
    }
}

/// Whether `file` was really deleted from `root`, as opposed to sitting on a drive that
/// is not connected right now: an unmounted drive leaves its folder missing or empty.
fn is_deleted(file: &Path, root: &Path) -> bool {
    if file.symlink_metadata().is_ok() {
        return false;
    }
    let nearest = file.ancestors().skip(1).find(|dir| dir.is_dir());
    nearest.is_some_and(|dir| {
        dir.starts_with(root) && std::fs::read_dir(dir).is_ok_and(|mut rd| rd.next().is_some())
    })
}

fn stamp(path: &Path) -> Option<Stamp> {
    let meta = std::fs::metadata(path).ok()?;
    Some(Stamp {
        mtime: meta.mtime().max(0) as u64,
        size: meta.len(),
    })
}

fn is_under_any(path: &Path, parents: &[PathBuf]) -> bool {
    parents.iter().any(|p| path.starts_with(p))
}

fn installed_tools() -> u32 {
    let dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).collect())
        .unwrap_or_default();
    HELPER_TOOLS
        .iter()
        .enumerate()
        .filter(|(_, tool)| dirs.iter().any(|d| d.join(tool).is_file()))
        .fold(0, |mask, (bit, _)| mask | 1 << bit)
}

impl Catalog {
    /// Remembers `inputs` as wanted: folders become roots, earlier removals are undone.
    fn include(&mut self, inputs: &[PathBuf]) {
        self.excluded
            .retain(|ex| !inputs.iter().any(|input| ex.starts_with(input) || input.starts_with(ex)));
        for dir in inputs.iter().filter(|p| p.is_dir()) {
            if !is_under_any(dir, &self.roots) {
                self.roots.retain(|r| !r.starts_with(dir));
                self.roots.push(dir.clone());
            }
        }
        self.roots.sort();
    }
}

impl AskMeIndex {
    pub fn snapshot_sources(&self) -> SourceSnapshot {
        SourceSnapshot {
            known: self
                .files
                .iter()
                .map(|f| {
                    let size = f.archive_member.is_none().then_some(f.file_size);
                    (PathBuf::from(&f.source_path), (f.mtime, size))
                })
                .collect(),
            catalog: self.catalog.clone(),
        }
    }

    /// Copies the indexed content without the derived search tables. Enough to run a
    /// sync on another thread while this index keeps answering searches.
    pub fn clone_content(&self) -> Self {
        Self {
            files: self.files.clone(),
            chunks: self.chunks.clone(),
            catalog: self.catalog.clone(),
            ..Self::new()
        }
    }

    /// Brings the index in line with the disk for `inputs`, or for everything the user
    /// ever added when `None`. Progress is stored to `checkpoint` during long runs; the
    /// caller saves the final state. The search tables are rebuilt only on changes.
    pub fn sync(
        &mut self,
        inputs: Option<&[PathBuf]>,
        force: bool,
        encoder: &AskMeEncoder,
        progress: Option<&IngestProgress>,
        checkpoint: Option<&Path>,
    ) -> SyncReport {
        let inputs: Vec<PathBuf> = match inputs {
            Some(paths) => {
                let paths: Vec<PathBuf> = paths
                    .iter()
                    .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()))
                    .collect();
                self.catalog.include(&paths);
                paths
            }
            None => self.snapshot_sources().everything(),
        };
        let before = self.snapshot_sources();
        let plan = before.plan(&inputs, force);
        let mut report = SyncReport {
            unchanged: plan.unchanged,
            ..Default::default()
        };
        if let Some(p) = progress {
            p.total_files.store(plan.to_read.len(), Ordering::Relaxed);
            p.done_files.store(0, Ordering::Relaxed);
        }
        let tools = installed_tools();
        if self.catalog.tools != tools {
            self.catalog.tools = tools;
            self.catalog.unreadable.clear();
        }
        report.removed = self.drop_sources(plan.gone.iter());
        self.catalog.unreadable.retain(|p, _| p.exists());

        let mut last_save = Instant::now();
        for batch in plan.to_read.chunks(BATCH_FILES) {
            let results = ingest_files(batch, encoder, progress);
            report.stopped = results.len() < batch.len();
            self.drop_sources(results.iter().map(|(path, _)| path));
            let mut ingested = Vec::new();
            for (path, files) in results {
                self.catalog.unreadable.remove(&path);
                if files.iter().all(|f| f.chunks.is_empty()) {
                    report.removed += before.known.contains_key(&path) as usize;
                    self.catalog.unreadable.extend(stamp(&path).map(|s| (path, s)));
                    continue;
                }
                report.indexed += files.len();
                report.sections += files.iter().map(|f| f.chunks.len()).sum::<usize>();
                ingested.extend(files);
            }
            let stored: Vec<_> = ingested
                .iter()
                .map(|f| (f.source_path.clone(), f.archive_member.clone(), f.content_hash))
                .collect();
            self.insert_files(ingested);
            for (path, member, hash) in &stored {
                take_file_chunk_extras(path, member, *hash);
            }
            if report.stopped {
                break;
            }
            if let Some(path) = checkpoint.filter(|_| last_save.elapsed() >= CHECKPOINT_EVERY) {
                // Best effort: the caller saves again at the end and reports failures.
                let _ = save_index(self, path);
                last_save = Instant::now();
            }
        }
        if report.changed() {
            self.rebuild_online_stats();
        }
        report
    }

    /// Takes a file or folder out of the index and keeps later syncs from adding it back.
    /// Returns how many indexed files were removed.
    pub fn remove_path(&mut self, path: &Path) -> usize {
        let path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        let gone: Vec<PathBuf> = self
            .files
            .iter()
            .map(|f| PathBuf::from(&f.source_path))
            .filter(|p| p.starts_with(&path))
            .collect();
        self.catalog.roots.retain(|r| !r.starts_with(&path));
        self.catalog.unreadable.retain(|p, _| !p.starts_with(&path));
        self.catalog.excluded.retain(|p| !p.starts_with(&path));
        if is_under_any(&path, &self.catalog.roots) {
            self.catalog.excluded.push(path);
        }
        let removed = self.drop_sources(gone.iter());
        if removed > 0 {
            self.rebuild_online_stats();
        }
        removed
    }

    /// Drops every entry read from one of `sources` (all members, for archives) without
    /// rebuilding the search tables.
    fn drop_sources<'a>(&mut self, sources: impl Iterator<Item = &'a PathBuf>) -> usize {
        let sources: HashSet<&Path> = sources.map(PathBuf::as_path).collect();
        if sources.is_empty() {
            return 0;
        }
        let dropped: HashSet<usize> = self
            .files
            .iter()
            .filter(|f| sources.contains(Path::new(&f.source_path)))
            .map(|f| f.id)
            .collect();
        if !dropped.is_empty() {
            self.files.retain(|f| !dropped.contains(&f.id));
            self.chunks.retain(|c| !dropped.contains(&c.file_id));
            self.reindex_ids();
        }
        dropped.len()
    }
}
