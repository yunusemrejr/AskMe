//! Damaged, hostile, and oversized files must not crash, hang, or slow down AskMe.

use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use askme::index::AskMeIndex;
use askme::ingest::documents::{chunk_plain_text, extract_html_text, extract_rtf_text};
use askme::ingest::ingest_paths_parallel;
use askme::ml::AskMeEncoder;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("askme_damaged_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn damaged_rtf_is_read_as_far_as_possible() {
    // v0.3.0 aborted the whole app on the first of these.
    for rtf in ["{\\rtf1 hello \\'aé world}", "{\\rtf1 \\'", "{\\rtf1 \\'4", "\\", "{\\rtf1 \\é x}"] {
        extract_rtf_text(rtf);
    }
    assert_eq!(extract_rtf_text("{\\rtf1 hello \\'aé world}"), "hello aé world");
}

#[test]
fn rtf_keeps_text_outside_ascii() {
    // Word, Turkish code page: \'fe is ş; LibreOffice: \u351 with a fallback.
    assert_eq!(
        extract_rtf_text("{\\rtf1\\ansi\\ansicpg1254 \\'c7al\\'fd\\'fema}"),
        "Çalışma"
    );
    assert_eq!(
        extract_rtf_text("{\\rtf1\\ansi\\uc1 \\'c7al\\u305\\'3f\\u351?ma \\u8364\\'80}"),
        "Çalışma €"
    );
    assert_eq!(
        extract_rtf_text("{\\rtf1\\ansicpg1251 \\'cc\\'ee\\'f1\\'ea\\'e2\\'e0}"),
        "Москва"
    );
    assert_eq!(extract_rtf_text("{\\rtf1 \\{a\\}\\~b\\u-10179?\\u-8704?}"), "{a} b😀");
}

#[test]
fn one_huge_line_is_split_and_stays_fast_to_search() {
    let items: Vec<String> = (0..60_000).map(|i| format!("\"item{i} value\"")).collect();
    let json = format!("{{\"a\":[{}]}}", items.join(","));
    let sections = chunk_plain_text(&json, false);
    assert!(sections.iter().all(|s| s.text.len() <= 2200 && s.line_start == 1 && s.line_end == 1));
    let joined: String = sections.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(joined, json, "no text is lost at the breaks");

    let dir = temp_dir("line");
    fs::write(dir.join("min.json"), &json).unwrap();
    let encoder = AskMeEncoder::new();
    let mut index = AskMeIndex::new();
    index.upsert_files(ingest_paths_parallel(std::slice::from_ref(&dir), &encoder, None));
    let resp = index.search_matches("item59999", &encoder, None, 5);
    assert!(resp.matches[0].hit.span.snippet.contains("item59"), "{:?}", resp.matches[0].hit.span);
    assert!(resp.elapsed_us < 250_000, "search took {} us", resp.elapsed_us);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ordinary_text_is_sectioned_as_before() {
    let text = "# Title\nfirst\n\n## Part two\nsecond line\nthird line";
    let got: Vec<(String, usize, usize)> = chunk_plain_text(text, false)
        .into_iter()
        .map(|s| (s.label, s.line_start, s.line_end))
        .collect();
    assert_eq!(got, [("Title · L1".into(), 1, 3), ("Part two · L4".into(), 4, 6)]);
}

#[test]
fn unfinished_markup_does_not_take_quadratic_time() {
    let start = Instant::now();
    extract_html_text(&"&".repeat(2_000_000));
    let dir = temp_dir("markup");
    fs::write(dir.join("a.md"), "![".repeat(500_000)).unwrap();
    ingest_paths_parallel(std::slice::from_ref(&dir), &AskMeEncoder::new(), None);
    assert!(start.elapsed() < Duration::from_secs(20), "took {:?}", start.elapsed());
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(extract_html_text("a &amp; b &#351; & c"), "a & b ş & c");
}
