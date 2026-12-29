//! Search operators on top of natural-language queries:
//!
//! | Operator | Meaning |
//! | --- | --- |
//! | `"exact phrase"` | these words, next to each other |
//! | `-word`, `-"some words"` | leave out sections containing them |
//! | `type:pdf`, `type:image,video` | only these extensions or kinds of file |
//! | `name:report` | the file name contains this |
//! | `in:projects`, `in:"My Files"` | the path contains this |
//!
//! `type:`, `name:`, and `in:` can be excluded too (`-type:zip`). Anything else is
//! searched as ordinary words, including unknown prefixes such as `std::vec`.

use crate::index::{AskMeIndex, FileEntry};
use crate::ml::concepts::{is_stopword, stem, tokenize};
use crate::ml::Modality;

#[derive(Clone, Debug, PartialEq)]
enum FileTest {
    Kind(Vec<KindName>),
    Name(String),
    Path(String),
}

#[derive(Clone, Debug, PartialEq)]
enum KindName {
    Modality(Modality),
    Extension(String),
}

/// A query split into the words to rank by and the conditions results must meet.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SearchQuery {
    /// Natural-language part, including the words of required phrases.
    pub text: String,
    phrases: Vec<Vec<String>>,
    excluded_words: Vec<String>,
    excluded_phrases: Vec<Vec<String>>,
    /// Condition and whether it is negated.
    file_tests: Vec<(FileTest, bool)>,
}

impl SearchQuery {
    pub fn parse(raw: &str) -> Self {
        let mut query = Self::default();
        let mut rest = raw.trim_start();
        while !rest.is_empty() {
            let (term, after) = next_term(rest);
            query.add_term(term);
            rest = after.trim_start();
        }
        query
    }

    fn add_term(&mut self, term: &str) {
        let (negated, body) = match term.strip_prefix('-') {
            Some(b) if b.starts_with(|c: char| c == '"' || c.is_alphanumeric()) => (true, b),
            _ => (false, term),
        };
        if let Some(phrase) = quoted(body) {
            let words = tokenize(phrase);
            match (words.is_empty(), negated) {
                (true, _) => {}
                (false, true) => self.excluded_phrases.push(words),
                (false, false) => {
                    self.phrases.push(words);
                    self.add_text(phrase);
                }
            }
            return;
        }
        if let Some((key, value)) = body.split_once(':') {
            let value = quoted(value).unwrap_or(value).trim();
            let test = match key.to_ascii_lowercase().as_str() {
                "type" | "ext" => Some(FileTest::Kind(
                    value.split(',').filter(|v| !v.is_empty()).flat_map(parse_kind).collect(),
                )),
                "name" => Some(FileTest::Name(value.to_lowercase())),
                "in" | "path" => Some(FileTest::Path(value.to_lowercase())),
                _ => None,
            };
            if let Some(test) = test {
                // `type:` without a value is a filter still being typed.
                if !value.is_empty() {
                    self.file_tests.push((test, negated));
                }
                return;
            }
        }
        if negated {
            self.excluded_words.extend(tokenize(body));
        } else {
            self.add_text(body);
        }
    }

    fn add_text(&mut self, text: &str) {
        if !self.text.is_empty() {
            self.text.push(' ');
        }
        self.text.push_str(text);
    }

    pub fn requires_phrase(&self) -> bool {
        !self.phrases.is_empty()
    }

    pub fn accepts_file(&self, file: &FileEntry) -> bool {
        self.file_tests.iter().all(|(test, negated)| {
            let holds = match test {
                FileTest::Kind(kinds) => kinds.iter().any(|k| k.matches(file)),
                FileTest::Name(part) => {
                    let name = file.display_name.rsplit(['/', '›']).next().unwrap_or("");
                    name.to_lowercase().contains(part)
                }
                FileTest::Path(part) => {
                    let member = file.archive_member.as_deref().unwrap_or("");
                    format!("{}/{member}", file.source_path).to_lowercase().contains(part)
                }
            };
            holds != *negated
        })
    }

    /// Marks which chunks of `index` may appear in results; `None` if all may.
    pub(super) fn allowed_chunks(&self, index: &AskMeIndex) -> Option<Vec<bool>> {
        if self.phrases.is_empty()
            && self.excluded_words.is_empty()
            && self.excluded_phrases.is_empty()
            && self.file_tests.is_empty()
        {
            return None;
        }
        let file_ok: Vec<bool> = index.files.iter().map(|f| self.accepts_file(f)).collect();
        let mut allowed: Vec<bool> = index
            .chunks
            .iter()
            .map(|c| file_ok.get(c.file_id).copied().unwrap_or(false))
            .collect();
        for words in &self.phrases {
            let mut has_phrase = vec![false; allowed.len()];
            for cid in index.chunks_with_phrase(words) {
                has_phrase[cid] = true;
            }
            for (ok, has) in allowed.iter_mut().zip(has_phrase) {
                *ok &= has;
            }
        }
        for words in &self.excluded_phrases {
            for cid in index.chunks_with_phrase(words) {
                allowed[cid] = false;
            }
        }
        for word in &self.excluded_words {
            for &(cid, _) in index.term_postings.get(&stem(word)).into_iter().flatten() {
                allowed[cid] = false;
            }
        }
        Some(allowed)
    }
}

impl AskMeIndex {
    /// Chunks whose text or file name contains `words` in a row, whatever the
    /// punctuation, line breaks, or letter case between them.
    fn chunks_with_phrase(&self, words: &[String]) -> Vec<usize> {
        let contains = |text: &str| {
            let tokens = tokenize(text);
            tokens.windows(words.len()).any(|w| w == words)
        };
        let holds = |cid: &usize| {
            let chunk = &self.chunks[*cid];
            contains(&chunk.text)
                || self.files.get(chunk.file_id).is_some_and(|f| contains(&f.display_name))
        };
        // The rarest word narrows the search; words too common to be indexed cannot.
        let rarest = words
            .iter()
            .filter(|w| w.len() > 1 && !is_stopword(w))
            .map(|w| self.term_postings.get(&stem(w)).map_or(&[][..], Vec::as_slice))
            .min_by_key(|postings| postings.len());
        match rarest {
            Some(postings) => postings.iter().map(|&(cid, _)| cid).filter(holds).collect(),
            None => (0..self.chunks.len()).filter(holds).collect(),
        }
    }
}

/// Splits off the next whitespace-separated term, keeping quoted parts together. A quote
/// that is never closed (still being typed) is an ordinary character.
fn next_term(s: &str) -> (&str, &str) {
    for (i, ch) in s.char_indices() {
        if ch.is_whitespace() {
            return s.split_at(i);
        }
        let before = &s[..i];
        if ch == '"' && (before.is_empty() || before == "-" || before.ends_with(':')) {
            if let Some(len) = s[i + 1..].find('"') {
                return s.split_at(i + 1 + len + 1);
            }
        }
    }
    (s, "")
}

fn quoted(s: &str) -> Option<&str> {
    s.strip_prefix('"')?.strip_suffix('"')
}

fn parse_kind(value: &str) -> Vec<KindName> {
    let v = value.trim_start_matches('.').to_lowercase();
    let kinds: &[Modality] = match v.as_str() {
        "image" | "images" | "photo" | "photos" | "picture" | "pictures" => &[Modality::Image],
        "video" | "videos" => &[Modality::Video],
        "audio" | "sound" | "music" => &[Modality::Audio],
        "code" => &[Modality::Code],
        // Notes and other plain-text files are documents to the person looking for them.
        "document" | "documents" | "docs" => &[Modality::Document, Modality::Text],
        "text" => &[Modality::Text],
        _ => return vec![KindName::Extension(format!(".{v}"))],
    };
    kinds.iter().map(|&m| KindName::Modality(m)).collect()
}

impl KindName {
    fn matches(&self, file: &FileEntry) -> bool {
        match self {
            Self::Modality(m) => file.modality == *m,
            // An archive member counts as its own type and as its archive's.
            Self::Extension(ext) => [&file.display_name, &file.source_path]
                .iter()
                .any(|name| name.to_lowercase().ends_with(ext.as_str())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn splits_operators_from_ordinary_words() {
        let q = SearchQuery::parse(r#"budget "annual report" -draft -"old plan" type:pdf,image in:"My Files""#);
        assert_eq!(q.text, "budget annual report");
        assert_eq!(q.phrases, [words(&["annual", "report"])]);
        assert_eq!(q.excluded_words, words(&["draft"]));
        assert_eq!(q.excluded_phrases, [words(&["old", "plan"])]);
        assert_eq!(
            q.file_tests,
            [
                (
                    FileTest::Kind(vec![
                        KindName::Extension(".pdf".into()),
                        KindName::Modality(Modality::Image)
                    ]),
                    false
                ),
                (FileTest::Path("my files".into()), false),
            ]
        );
    }

    #[test]
    fn everything_else_stays_plain_text() {
        for raw in [
            "red car on the left",
            "state-of-the-art x-ray",
            "std::vec http://example.com 12:30",
            "a - b",
            "5\" screen",
        ] {
            let q = SearchQuery::parse(raw);
            assert_eq!(q.text, raw);
            assert_eq!(q, SearchQuery { text: raw.into(), ..Default::default() });
        }
    }

    #[test]
    fn half_typed_operators_do_not_hide_results() {
        assert_eq!(SearchQuery::parse("budget type:").text, "budget");
        assert!(SearchQuery::parse("budget type:").file_tests.is_empty());
        let q = SearchQuery::parse("notes \"annual rep");
        assert_eq!(q.text, "notes \"annual rep");
        assert!(q.phrases.is_empty());
    }
}
