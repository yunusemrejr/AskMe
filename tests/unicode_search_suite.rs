//! Search must work for text in any language, regardless of case or accents.

use std::fs;
use std::path::PathBuf;

use askme::index::store::{load_index, save_index};
use askme::index::AskMeIndex;
use askme::ingest::ingest_paths_parallel;
use askme::ml::AskMeEncoder;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("askme_unicode_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

const DOCS: &[(&str, &str)] = &[
    ("rapor.txt", "ÇALIŞMA RAPORU\nİSTANBUL ofisindeki toplantı notları. Bütçe onaylandı.\n"),
    ("fr.txt", "Résumé of the CAFÉ meeting in ZÜRICH\nÉCOLE enrolment approved.\n"),
    ("ru.txt", "Проект МОСКВА: годовой отчёт\n"),
    ("el.txt", "Ταξίδι στην ΑΘΉΝΑ\n"),
    ("ja.txt", "昨日の会議の議事録を共有します。\n"),
];

const QUERIES: &[(&str, &str)] = &[
    ("çalışma", "rapor.txt"),
    ("calisma", "rapor.txt"),
    ("ÇALIŞMA", "rapor.txt"),
    ("istanbul", "rapor.txt"),
    ("İstanbul", "rapor.txt"),
    ("butce", "rapor.txt"),
    ("café", "fr.txt"),
    ("cafe", "fr.txt"),
    ("zurich", "fr.txt"),
    ("école", "fr.txt"),
    ("москва", "ru.txt"),
    ("отчет", "ru.txt"),
    ("αθηνα", "el.txt"),
    ("議事録", "ja.txt"),
];

fn assert_all_found(index: &AskMeIndex, encoder: &AskMeEncoder) {
    for &(query, want) in QUERIES {
        let resp = index.search_matches(query, encoder, None, 10);
        let top = resp.matches.first().unwrap_or_else(|| panic!("no match for {query:?}"));
        assert_eq!(top.display_name, want, "top result for {query:?}");
        assert!(
            !top.hit.span.term_spans.is_empty(),
            "{query:?} must highlight the matched word"
        );
        for &(s, e) in &top.hit.span.term_spans {
            assert!(top.hit.full_text.get(s..e).is_some(), "valid UTF-8 span for {query:?}");
        }
    }
}

#[test]
fn finds_text_in_every_language_regardless_of_case_and_accents() {
    let dir = temp_dir("docs");
    for (name, body) in DOCS {
        fs::write(dir.join(name), body).unwrap();
    }
    let encoder = AskMeEncoder::new();
    let mut index = AskMeIndex::new();
    index.upsert_files(ingest_paths_parallel(std::slice::from_ref(&dir), &encoder, None));
    assert_all_found(&index, &encoder);

    // Highlights point at the original spelling, not the folded one.
    let resp = index.search_matches("calisma", &encoder, None, 5);
    let hit = &resp.matches[0].hit;
    let (s, e) = hit.span.term_spans[0];
    assert_eq!(&hit.full_text[s..e], "ÇALIŞMA");
    let resp = index.search_matches("議事録", &encoder, None, 5);
    let hit = &resp.matches[0].hit;
    let marked: Vec<&str> = hit.span.term_spans.iter().map(|&(s, e)| &hit.full_text[s..e]).collect();
    assert_eq!(marked, ["議事", "事録"]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn indexes_saved_with_old_ascii_only_stems_become_searchable_on_load() {
    let dir = temp_dir("legacy");
    for (name, body) in DOCS {
        fs::write(dir.join(name), body).unwrap();
    }
    let encoder = AskMeEncoder::new();
    let mut index = AskMeIndex::new();
    index.upsert_files(ingest_paths_parallel(std::slice::from_ref(&dir), &encoder, None));
    // What v0.3.0 stored: ASCII-only lowercasing, so non-ASCII capitals survived.
    for ch in &mut index.chunks {
        ch.stems = ch.text.split_whitespace().map(|w| w.to_ascii_lowercase()).collect();
    }
    let path = dir.join("old.akm");
    save_index(&index, &path).unwrap();
    assert_all_found(&load_index(&path).unwrap(), &encoder);
    let _ = fs::remove_dir_all(&dir);
}
