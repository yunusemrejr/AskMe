//! Operators must narrow results exactly, in small and large collections alike.

use askme::index::AskMeIndex;
use askme::ingest::{IngestedChunk, IngestedFile};
use askme::ml::tensor::Int8Vec;
use askme::ml::{AskMeEncoder, Modality};

fn file(encoder: &AskMeEncoder, path: &str, modality: Modality, text: &str) -> IngestedFile {
    IngestedFile {
        display_name: path.rsplit('/').next().unwrap().to_string(),
        source_path: path.to_string(),
        archive_member: None,
        modality,
        file_size: text.len() as u64,
        mtime: 1,
        content_hash: 1,
        duration_sec: 0.0,
        waveform: Vec::new(),
        chunks: vec![IngestedChunk {
            location: "L1".into(),
            text: text.to_string(),
            start_sec: 0.0,
            end_sec: 0.0,
            salient_box: [0.0; 4],
            objects: Vec::new(),
            embedding: Int8Vec::quantize(&encoder.encode_text(text).0),
        }],
        tracks: Vec::new(),
    }
}

/// Five interesting files, hidden among `filler` others that mention the same words.
fn library(encoder: &AskMeEncoder, filler: usize) -> AskMeIndex {
    let mut files = vec![
        file(encoder, "/home/u/Work/annual.pdf", Modality::Document, "The annual\nreport covers the budget."),
        file(encoder, "/home/u/Work/draft.pdf", Modality::Document, "Draft: annual report about the budget"),
        file(encoder, "/home/u/Notes/mix.txt", Modality::Text, "A report that is not annual, on budget cuts"),
        file(encoder, "/home/u/Code/budget.rs", Modality::Code, "fn annualReport() { budget(); }"),
        file(encoder, "/home/u/My Files/plan.md", Modality::Text, "budget plan"),
    ];
    for i in 0..filler {
        let text = format!("annual budget number {i} and another report entry");
        files.push(file(encoder, &format!("/data/f{i}.csv"), Modality::Text, &text));
    }
    let mut index = AskMeIndex::new();
    index.upsert_files(files);
    index
}

#[test]
fn operators_select_exactly_the_right_files() {
    let encoder = AskMeEncoder::new();
    for filler in [0, 900, 5000] {
        let index = library(&encoder, filler);
        let find = |query: &str| -> Vec<String> {
            let mut names: Vec<String> = index
                .search_matches(query, &encoder, None, 40)
                .matches
                .into_iter()
                .map(|m| m.display_name)
                .collect();
            names.sort();
            names.dedup();
            names
        };
        for (query, want) in [
            // Across a line break, and inside a camelCase identifier.
            ("\"annual report\"", vec!["annual.pdf", "budget.rs", "draft.pdf"]),
            ("\"Annual Report\" -draft", vec!["annual.pdf", "budget.rs"]),
            ("budget type:pdf", vec!["annual.pdf", "draft.pdf"]),
            ("budget type:.PDF,rs", vec!["annual.pdf", "budget.rs", "draft.pdf"]),
            ("budget type:code", vec!["budget.rs"]),
            ("budget in:work -name:draft", vec!["annual.pdf"]),
            ("budget in:\"my files\"", vec!["plan.md"]),
            ("budget type:docs -type:csv -in:work", vec!["mix.txt", "plan.md"]),
            ("budget -\"annual report\" -type:csv", vec!["mix.txt", "plan.md"]),
            ("\"report annual\"", vec![]),
            // Operators alone list files.
            ("type:pdf", vec!["annual.pdf", "draft.pdf"]),
            ("name:plan", vec!["plan.md"]),
        ] {
            assert_eq!(find(query), want, "{query} among {filler} other files");
        }
    }
}

#[test]
fn an_empty_query_lists_and_counts_every_file() {
    let encoder = AskMeEncoder::new();
    let index = library(&encoder, 95);
    let resp = index.search_matches("", &encoder, None, 60);
    assert_eq!((resp.matches.len(), resp.total_files_matched), (60, 100));
    let resp = index.search_matches("", &encoder, Some(Modality::Document), 60);
    assert_eq!((resp.matches.len(), resp.total_files_matched), (2, 2));
    assert_eq!(resp.modality_counts[Modality::Text as usize], 97);
}
