//! AskMe binary entry point.
//!
//! Launches the native Linux GTK 3 cyberpunk GUI by default (optionally
//! pre-ingesting any file/folder paths passed as positional arguments), and
//! also provides a lightweight headless CLI mode (`--cli`, `--add`, `--query`,
//! `--stats`, `--clear`, `--version`) for automation, scripting, and benchmarking.

use std::path::PathBuf;
use std::time::Instant;

use askme::index::store::{default_index_path, load_index, save_index};
use askme::index::AskMeIndex;
use askme::ingest::ingest_paths_parallel;
use askme::ml::AskMeEncoder;
use askme::ui::{run_gui, GuiOptions};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cli_mode = false;
    let mut clear_index = false;
    let mut show_stats = false;
    let mut index_path: Option<PathBuf> = None;
    let mut query: Option<String> = None;
    let mut select_row: Option<usize> = None;
    let mut width: Option<i32> = None;
    let mut height: Option<i32> = None;
    let mut start_muted = false;
    let mut paths: Vec<PathBuf> = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                return;
            }
            "-v" | "--version" => {
                println!("AskMe {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            "--cli" => cli_mode = true,
            "--clear" => clear_index = true,
            "--stats" => {
                cli_mode = true;
                show_stats = true;
            }
            "--muted" => start_muted = true,
            "--index" if i + 1 < args.len() => {
                i += 1;
                index_path = Some(PathBuf::from(&args[i]));
            }
            "-q" | "--query" if i + 1 < args.len() => {
                i += 1;
                query = Some(args[i].clone());
            }
            "--select" if i + 1 < args.len() => {
                i += 1;
                select_row = args[i].parse().ok();
            }
            "--size" if i + 1 < args.len() => {
                i += 1;
                let parts: Vec<&str> = args[i].split('x').collect();
                if parts.len() == 2 {
                    width = parts[0].parse().ok();
                    height = parts[1].parse().ok();
                }
            }
            "--add" => {
                // Next positional args are treated as paths
            }
            other if !other.starts_with('-') => {
                paths.push(PathBuf::from(other));
            }
            unknown => {
                eprintln!("Unknown option: {unknown} (try --help)");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    if cli_mode {
        run_cli(index_path, clear_index, show_stats, paths, query);
    } else {
        if clear_index {
            let p = index_path.clone().unwrap_or_else(default_index_path);
            let _ = std::fs::remove_file(p);
        }
        run_gui(GuiOptions {
            initial_paths: paths,
            index_path,
            initial_query: query,
            initial_select: select_row,
            width,
            height,
            start_muted,
        });
    }
}

fn run_cli(
    index_path_opt: Option<PathBuf>,
    clear_index: bool,
    show_stats: bool,
    paths: Vec<PathBuf>,
    query: Option<String>,
) {
    let index_path = index_path_opt.unwrap_or_else(default_index_path);
    let t_init = Instant::now();
    let encoder = AskMeEncoder::new();
    let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;

    let mut index = if clear_index {
        AskMeIndex::new()
    } else {
        load_index(&index_path).unwrap_or_else(|_| AskMeIndex::new())
    };

    if clear_index && paths.is_empty() {
        let _ = save_index(&index, &index_path);
        println!("Cleared index at {}", index_path.display());
        return;
    }

    if !paths.is_empty() {
        let t0 = Instant::now();
        let ingested = ingest_paths_parallel(&paths, &encoder, None);
        let added_files = ingested.len();
        let added_chunks: usize = ingested.iter().map(|f| f.chunks.len()).sum();
        index.upsert_files(ingested);
        if let Err(e) = save_index(&index, &index_path) {
            eprintln!("Warning: could not persist index: {e}");
        }
        println!(
            "Ingested {added_files} files ({added_chunks} chunks) in {:.1} ms (model init {:.2} ms, InfoNCE loss {:.3})",
            t0.elapsed().as_secs_f64() * 1000.0,
            init_ms,
            encoder.aligner.calibration_loss
        );
    }

    if show_stats {
        let (nf, nc) = index.counts();
        println!(
            "Index: {} | {} files | {} chunks | {:.1} KB quantized vectors",
            index_path.display(),
            nf,
            nc,
            index.vector_bytes() as f64 / 1024.0
        );
    }

    if let Some(q) = query {
        let t0 = Instant::now();
        let results = index.search(&q, &encoder, None, 15);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("\nQuery: \"{q}\" ({} matches in {:.2} ms)", results.len(), ms);
        for (rank, r) in results.iter().enumerate() {
            println!(
                "  {}. [{:4}] {:5.1}%  {}  @ {}  ({})",
                rank + 1,
                r.modality.short_tag(),
                r.score * 100.0,
                r.display_name,
                r.best_hit.location,
                r.best_hit.reasons.join(", ")
            );
            println!("     {}", r.best_hit.span.snippet);
        }
    }
}

fn print_help() {
    println!(
        "AskMe {} — Edge-Optimized Multimodal Local Search\n\n\
         USAGE:\n  \
           askme [OPTIONS] [FILES_OR_FOLDERS...]\n\n\
         OPTIONS:\n  \
           --cli                Run in headless terminal mode\n  \
           -q, --query <TEXT>   Search query (pre-fills GUI or runs in CLI)\n  \
           --index <PATH>       Custom index file path (default ~/.local/share/askme/index.akm)\n  \
           --stats              Print index counts and vector footprint\n  \
           --clear              Clear the index before indexing\n  \
           --size <WxH>         Initial GUI window size (e.g. 1200x760)\n  \
           --select <N>         Auto-select Nth result row on startup\n  \
           --muted              Start inline media player muted\n  \
           -v, --version        Show version\n  \
           -h, --help           Show this help",
        env!("CARGO_PKG_VERSION")
    );
}
