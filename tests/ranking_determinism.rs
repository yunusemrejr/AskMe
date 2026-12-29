//! The same question must always get the same answer, also when many passages tie.

use askme::index::AskMeIndex;
use askme::ingest::{IngestedChunk, IngestedFile};
use askme::ml::tensor::Int8Vec;
use askme::ml::{AskMeEncoder, Modality};

fn corpus(encoder: &AskMeEncoder) -> Vec<IngestedFile> {
    (0..900)
        .map(|i| {
            let text = format!("budget meeting notes for project {} and team {}", i % 30, i % 7);
            IngestedFile {
                display_name: format!("note_{i}.txt"),
                source_path: format!("/notes/note_{i}.txt"),
                archive_member: None,
                modality: Modality::Text,
                file_size: text.len() as u64,
                mtime: 1,
                content_hash: i,
                duration_sec: 0.0,
                waveform: Vec::new(),
                chunks: vec![IngestedChunk {
                    location: "L1".into(),
                    embedding: Int8Vec::quantize(&encoder.encode_text(&text).0),
                    text,
                    start_sec: 0.0,
                    end_sec: 0.0,
                    salient_box: [0.0; 4],
                    objects: Vec::new(),
                }],
                tracks: Vec::new(),
            }
        })
        .collect()
}

#[test]
fn equal_scores_always_rank_the_same_way() {
    let encoder = AskMeEncoder::new();
    let files = corpus(&encoder);
    let answer = |query: &str| -> Vec<(String, u32)> {
        // A fresh index per run: hash seeds and thread timing differ between them.
        let mut index = AskMeIndex::new();
        index.upsert_files(files.clone());
        index
            .search_matches(query, &encoder, None, 40)
            .matches
            .into_iter()
            .map(|m| (m.display_name, m.score.to_bits()))
            .collect()
    };
    for query in ["budget meeting", "project notes", "team budget"] {
        let first = answer(query);
        assert!(!first.is_empty(), "{query}");
        for _ in 0..3 {
            assert_eq!(answer(query), first, "{query}");
        }
    }
}
