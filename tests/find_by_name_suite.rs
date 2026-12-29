//! Photos, videos, and recordings must be findable by their file name.

use askme::index::AskMeIndex;
use askme::ingest::{IngestedChunk, IngestedFile};
use askme::ml::tensor::{Int8Vec, EMBED_DIM};
use askme::ml::{AskMeEncoder, Modality};

fn media(name: &str, modality: Modality, sections: usize) -> IngestedFile {
    IngestedFile {
        display_name: name.to_string(),
        source_path: format!("/media/{name}"),
        archive_member: None,
        modality,
        file_size: 1,
        mtime: 1,
        content_hash: 1,
        duration_sec: sections as f32,
        waveform: Vec::new(),
        chunks: (0..sections)
            .map(|i| IngestedChunk {
                location: format!("00:{i:02}"),
                text: "Visual cues: visual image".into(),
                start_sec: i as f32,
                end_sec: i as f32 + 1.0,
                salient_box: [0.0; 4],
                objects: Vec::new(),
                embedding: Int8Vec {
                    data: [1; EMBED_DIM],
                    scale: 0.004,
                },
            })
            .collect(),
        tracks: Vec::new(),
    }
}

#[test]
fn media_files_are_found_by_name_once_each() {
    let encoder = AskMeEncoder::new();
    // With filler, the collection is large enough for the shortlist-based search too.
    for filler in [0, 800] {
        let mut files = vec![
            media("passport_scan.png", Modality::Image, 1),
            media("GraduationCeremony 2024.mp4", Modality::Video, 40),
            media("interview-marcus.wav", Modality::Audio, 30),
        ];
        files.extend((0..filler).map(|i| media(&format!("IMG_{i}.jpg"), Modality::Image, 1)));
        let mut index = AskMeIndex::new();
        index.upsert_files(files);

        for (query, want) in [
            ("passport", "passport_scan.png"),
            ("scan of my passport", "passport_scan.png"),
            ("graduation ceremony", "GraduationCeremony 2024.mp4"),
            ("marcus interview", "interview-marcus.wav"),
        ] {
            let matches = index.search_matches(query, &encoder, None, 20).matches;
            let first = matches.first().unwrap_or_else(|| panic!("nothing for {query:?}"));
            assert_eq!(first.display_name, want, "{query}");
            assert!(first.score > 0.6, "{query}: {}", first.score);
            let hits = matches.iter().filter(|m| m.display_name == want).count();
            assert_eq!(hits, 1, "{query} must list the file once, not every second of it");
        }
        for query in ["not passport", "submarine"] {
            let matches = index.search_matches(query, &encoder, None, 20).matches;
            assert!(matches.iter().all(|m| m.display_name != "passport_scan.png"), "{query}");
        }
    }
}
