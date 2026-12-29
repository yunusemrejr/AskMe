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
use askme::objects::DetectedObject;
use askme::ui::{run_gui, GuiOptions};
use askme::ml::Modality;
use askme::index::SearchResponse;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cli_mode = false;
    let mut clear_index = false;
    let mut show_stats = false;
    let mut show_objects = false;
    let mut index_path: Option<PathBuf> = None;
    let mut query: Option<String> = None;
    let mut select_row: Option<usize> = None;
    let mut width: Option<i32> = None;
    let mut height: Option<i32> = None;
    let mut start_muted = false;
    let mut bench = false;
    let mut bench_video: Option<PathBuf> = None;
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
            "--objects" => {
                cli_mode = true;
                show_objects = true;
            }
            "--clear" => clear_index = true,
            "--stats" => {
                cli_mode = true;
                show_stats = true;
            }
            "--bench" => {
                cli_mode = true;
                bench = true;
            }
            "--bench-video" if i + 1 < args.len() => {
                i += 1;
                cli_mode = true;
                bench = true;
                bench_video = Some(PathBuf::from(&args[i]));
            }
            "--muted" => start_muted = true,
            "--dark" => {
                // Handled by `run_gui` to start in Studio Dark theme.
            }
            "--index" if i + 1 < args.len() => {
                i += 1;
                index_path = Some(PathBuf::from(&args[i]));
            }
            "-q" | "--query" if i + 1 < args.len() => {
                i += 1;
                query = Some(args[i].clone());
            }
            "--json" => cli_mode = true, // Handled by `OutputOptions`.
            "--limit" if i + 1 < args.len() => i += 1,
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

    if bench {
        run_bench(bench_video.as_deref());
    } else if cli_mode {
        run_cli(index_path, clear_index, show_stats, show_objects, paths, query);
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
    show_objects: bool,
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
        let n_obj: usize = index.chunks.iter().map(|c| c.objects.len()).sum();
        let n_reg: usize = index.chunks.iter().map(|c| c.regions.len()).sum();
        let n_tr: usize = index.files.iter().map(|f| f.tracks.len()).sum();
        println!(
            "Index: {} | {} files | {} chunks | {} objects | {} regions | {} tracks | {:.1} KB quantized vectors | SIMD: {}",
            index_path.display(),
            nf,
            nc,
            n_obj,
            n_reg,
            n_tr,
            index.vector_bytes() as f64 / 1024.0,
            askme::ml::simd::simd_backend_name()
        );
    }

    if let Some(q) = query {
        let output = OutputOptions::from_args();
        let resp = index.search_matches(&q, &encoder, None, output.limit);
        if output.json {
            print_json(&q, &resp);
            return;
        }
        let ms = resp.elapsed_us as f64 / 1000.0;
        println!(
            "\nQuery: \"{q}\" ({} matches across {} files in {:.2} ms)",
            resp.matches.len(),
            resp.total_files_matched,
            ms
        );
        for (rank, m) in resp.matches.iter().enumerate() {
            let bbox_str = match m.hit.matched_bbox {
                Some(b) => format!("  bbox=[{:.2},{:.2},{:.2},{:.2}]", b[0], b[1], b[2], b[3]),
                None => String::new(),
            };
            let reg_str = match m.hit.region_label.as_deref() {
                Some(lbl) if !lbl.is_empty() => format!("  region=\"{lbl}\""),
                _ => String::new(),
            };
            let multi_str = if m.total_hits_in_file > 1 {
                format!(" [{}/{}]", m.hit_index_in_file + 1, m.total_hits_in_file)
            } else {
                String::new()
            };
            println!(
                "  {}. [{:4}] {:5.1}%  {}{multi_str}  @ {}{bbox_str}{reg_str}  ({})",
                rank + 1,
                m.modality.short_tag(),
                m.score * 100.0,
                m.display_name,
                m.hit.location,
                m.hit.reasons.join(", ")
            );
            println!("     {}", m.hit.span.snippet);
            if show_objects {
                for o in &m.hit.objects {
                    println!(
                        "     obj: {} {:.0}% bbox=[{:.2},{:.2},{:.2},{:.2}] color={} track=#{}",
                        askme::ml::detect::class_name(o.class_id),
                        o.score * 100.0,
                        o.bbox[0],
                        o.bbox[1],
                        o.bbox[2],
                        o.bbox[3],
                        askme::objects::color_name(o.color),
                        o.track_id
                    );
                }
                if m.hit_index_in_file == 0 {
                    for tr in &m.tracks {
                        println!(
                            "     track #{}: {} {:.2}s–{:.2}s hits={} max={:.0}%",
                            tr.track_id,
                            askme::ml::detect::class_name(tr.class_id),
                            tr.first_sec,
                            tr.last_sec,
                            tr.hits,
                            tr.max_score * 100.0
                        );
                    }
                }
            }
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
           --json               Print query results as JSON\n  \
           --limit <N>          Print at most N results (default 40)\n  \
           --index <PATH>       Custom index file path (default ~/.local/share/askme/index.akm)\n  \
           --stats              Print index counts and vector footprint\n  \
           --objects            CLI query output includes tracked objects and timeline spans\n  \
           --bench              Emit JSON benchmark (weights/binary size, detector latency, index growth)\n  \
           --bench-video <MP4>  Benchmark JSON plus ingestion stats for a video\n  \
           --clear              Clear the index before indexing\n  \
           --size <WxH>         Initial GUI window size (e.g. 1200x760)\n  \
           --select <N>         Auto-select Nth result row on startup\n  \
           --muted              Start inline media player muted\n  \
           -v, --version        Show version\n  \
           -h, --help           Show this help\n\n\
         SEARCH OPERATORS:\n  \
           \"exact phrase\"       These words next to each other\n  \
           -word                Leave out sections containing a word (or -\"some words\")\n  \
           type:pdf             Extension or kind: image, video, audio, code, documents, text\n  \
           name:report          File name contains this\n  \
           in:projects          Path contains this",
        env!("CARGO_PKG_VERSION")
    );
}


fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn cpu_model() -> String {
    if let Ok(txt) = std::fs::read_to_string("/proc/cpuinfo") {
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("model name") {
                if let Some(v) = rest.split(':').nth(1) {
                    return v.trim().to_string();
                }
            }
        }
    }
    "unknown".to_string()
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// How search results are printed (`--json`, `--limit`).
struct OutputOptions {
    json: bool,
    limit: usize,
}

impl OutputOptions {
    fn from_args() -> Self {
        let args: Vec<String> = std::env::args().collect();
        let limit = args.windows(2).rfind(|w| w[0] == "--limit").map(|w| w[1].parse());
        let limit = match limit {
            None => 40,
            Some(Ok(n)) if n > 0 => n,
            Some(_) => {
                eprintln!("--limit needs a number above 0");
                std::process::exit(2);
            }
        };
        Self {
            json: args.iter().any(|a| a == "--json"),
            limit,
        }
    }
}

/// Prints results as one JSON object, for scripts.
fn print_json(query: &str, resp: &SearchResponse) {
    let text = |s: &str| format!("\"{}\"", json_escape(s));
    let numbers = |v: &[f32]| {
        let parts: Vec<String> = v.iter().map(|x| format!("{x:.4}")).collect();
        format!("[{}]", parts.join(","))
    };
    let matches: Vec<String> = resp
        .matches
        .iter()
        .map(|m| {
            let mut fields = vec![
                format!("\"path\":{}", text(&m.source_path)),
                format!("\"name\":{}", text(&m.display_name)),
                format!("\"type\":{}", text(m.modality.short_tag())),
                format!("\"location\":{}", text(&m.hit.location)),
                format!("\"score\":{:.4}", m.score),
                format!("\"snippet\":{}", text(&m.hit.span.snippet)),
            ];
            if let Some(member) = &m.archive_member {
                fields.push(format!("\"archive_member\":{}", text(member)));
            }
            if matches!(m.modality, Modality::Audio | Modality::Video) {
                fields.push(format!("\"start_sec\":{:.3}", m.hit.start_sec));
                fields.push(format!("\"end_sec\":{:.3}", m.hit.end_sec));
            }
            if let Some(bbox) = &m.hit.matched_bbox {
                fields.push(format!("\"bbox\":{}", numbers(bbox)));
            }
            if let Some(label) = m.hit.region_label.as_deref().filter(|l| !l.is_empty()) {
                fields.push(format!("\"region\":{}", text(label)));
            }
            format!("{{{}}}", fields.join(","))
        })
        .collect();
    println!(
        "{{\"query\":{},\"files_matched\":{},\"elapsed_ms\":{:.3},\"matches\":[{}]}}",
        text(query),
        resp.total_files_matched,
        resp.elapsed_us as f64 / 1000.0,
        matches.join(",")
    );
}

fn bench_index_growth() -> (usize, usize, f64) {
    // 30 one-second video chunks; dense fixture = 16 tracked object detections per chunk.
    let build = |dense: bool| -> askme::index::AskMeIndex {
        let mut idx = askme::index::AskMeIndex::new();
        let mut chunks = Vec::new();
        for ci in 0..30usize {
            let mut objects = Vec::new();
            if dense {
                for k in 0..16usize {
                    objects.push(DetectedObject {
                        class_id: (k % 20) as u8,
                        score: 0.5 + (k as f32) * 0.03,
                        bbox: [
                            0.05 + (k % 4) as f32 * 0.22,
                            0.05 + (k / 4) as f32 * 0.22,
                            0.22 + (k % 4) as f32 * 0.22,
                            0.22 + (k / 4) as f32 * 0.22,
                        ],
                        track_id: k as u16 + 1,
                        color: (k % 11) as u8,
                        position: (k % 9) as u8,
                    });
                }
            }
            chunks.push(askme::ingest::IngestedChunk {
                location: askme::ingest::format_timestamp(ci as f32),
                text: format!(
                    "Scene cues @ {}: urban outdoor activity · Objects: person 90% [person red left]",
                    askme::ingest::format_timestamp(ci as f32)
                ),
                start_sec: ci as f32,
                end_sec: ci as f32 + 1.0,
                salient_box: [0.1, 0.1, 0.6, 0.8],
                objects,
                embedding: askme::ml::tensor::Int8Vec {
                    data: [(ci % 63) as i8; askme::ml::tensor::EMBED_DIM],
                    scale: 0.02,
                },
            });
        }
        let mut tracks = Vec::new();
        if dense {
            for k in 0..16u16 {
                tracks.push(askme::objects::TrackSummary {
                    track_id: k + 1,
                    class_id: (k % 20) as u8,
                    first_sec: 0.0,
                    last_sec: 29.0,
                    hits: 30,
                    max_score: 0.95,
                });
            }
        }
        idx.upsert_files(vec![askme::ingest::IngestedFile {
            display_name: "bench.mp4".to_string(),
            source_path: "/tmp/bench.mp4".to_string(),
            archive_member: None,
            modality: Modality::Video,
            file_size: 1024,
            mtime: 1,
            content_hash: 42,
            duration_sec: 30.0,
            waveform: vec![0u8; 160],
            chunks,
            tracks,
        }]);
        idx
    };
    let dir = std::env::temp_dir().join(format!("askme_bench_idx_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let base_path = dir.join("base.akm");
    let dense_path = dir.join("dense.akm");
    let base_idx = build(false);
    let dense_idx = build(true);
    let _ = save_index(&base_idx, &base_path);
    let _ = save_index(&dense_idx, &dense_path);
    let base_bytes = std::fs::metadata(&base_path).map(|m| m.len() as usize).unwrap_or(0);
    let dense_bytes = std::fs::metadata(&dense_path).map(|m| m.len() as usize).unwrap_or(0);
    let ratio = if base_bytes > 0 { dense_bytes as f64 / base_bytes as f64 } else { 0.0 };
    let _ = std::fs::remove_dir_all(&dir);
    (base_bytes, dense_bytes, ratio)
}

fn run_bench(video: Option<&std::path::Path>) {
    let encoder = AskMeEncoder::new();
    let mut data = vec![0u8; 160 * 160 * 3];
    for (i, b) in data.iter_mut().enumerate() {
        *b = ((i * 37 + 11) % 251) as u8;
    }
    let img = askme::ml::vision_net::RgbImage { width: 160, height: 160, data };
    // Warm up weights/caches.
    let _ = encoder.detect_objects(&img);

    let mut single = Vec::with_capacity(30);
    for _ in 0..30 {
        let t0 = Instant::now();
        let _ = encoder.detect_objects(&img);
        single.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    single.sort_by(|a, b| a.total_cmp(b));

    // 4 concurrent inference threads (simulates parallel ingestion).
    let four_times: Vec<f64> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let enc = &encoder;
                let im = &img;
                scope.spawn(move || {
                    let mut v = Vec::with_capacity(12);
                    for _ in 0..12 {
                        let t0 = Instant::now();
                        let _ = enc.detect_objects(im);
                        v.push(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                    v
                })
            })
            .collect();
        let mut all = Vec::new();
        for h in handles {
            if let Ok(mut v) = h.join() {
                all.append(&mut v);
            }
        }
        all
    });
    let mut four_sorted = four_times;
    four_sorted.sort_by(|a, b| a.total_cmp(b));

    let exe_bytes = std::env::current_exe()
        .ok()
        .and_then(|p| std::fs::metadata(p).ok())
        .map(|m| m.len())
        .unwrap_or(0);
    let (base_bytes, dense_bytes, growth) = bench_index_growth();
    let weights_bytes = askme::ml::detect::Detector::weights_bytes();

    println!("{{");
    println!("  \"benchmark\": \"askme-detector-v1\",");
    println!("  \"model\": \"AskMe-TinyDet-v4-FCOS\",");
    println!("  \"input_size\": 160,");
    println!("  \"classes\": 20,");
    println!("  \"simd_backend\": \"{}\",", json_escape(askme::ml::simd::simd_backend_name()));
    println!("  \"cpu\": \"{}\",", json_escape(&cpu_model()));
    println!("  \"weights_bytes\": {weights_bytes},");
    println!("  \"binary_bytes\": {exe_bytes},");
    println!("  \"single_thread\": {{\"p50_ms\": {:.3}, \"p95_ms\": {:.3}}},", percentile(&single, 0.5), percentile(&single, 0.95));
    println!("  \"four_thread\": {{\"p50_ms\": {:.3}, \"p95_ms\": {:.3}, \"samples\": {}}},",
        percentile(&four_sorted, 0.5), percentile(&four_sorted, 0.95), four_sorted.len());
    println!("  \"index_growth\": {{\"base_bytes\": {base_bytes}, \"dense_bytes\": {dense_bytes}, \"ratio\": {growth:.4}, \"objects_per_chunk\": 16}},");
    if let Some(path) = video {
        let t0 = Instant::now();
        let files = askme::ingest::ingest_single_path(path, &encoder);
        let ingest_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut frames = 0usize;
        let mut objects = 0usize;
        let mut tracks = 0usize;
        let mut duration = 0.0f32;
        for f in &files {
            frames += f.chunks.len();
            objects += f.chunks.iter().map(|c| c.objects.len()).sum::<usize>();
            tracks += f.tracks.len();
            duration = duration.max(f.duration_sec);
        }
        println!("  \"video\": {{\"path\": \"{}\", \"files\": {}, \"duration_sec\": {:.2}, \"keyframe_chunks\": {frames}, \"object_detections\": {objects}, \"tracks\": {tracks}, \"ingest_ms\": {:.1}}},",
            json_escape(&path.to_string_lossy()), files.len(), duration, ingest_ms);
    }
    println!("  \"note\": \"latency is int8 AMW1 inference on CPU; four_thread measures 4 concurrent workers\"");
    println!("}}");
}
