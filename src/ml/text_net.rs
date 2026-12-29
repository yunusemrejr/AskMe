//! `TextHD-Net`: Custom Hyperdimensional Subword + Semantic-Ontology + Residual
//! SwiGLU/GELU Neural Encoder for documents, source code, metadata, and queries,
//! paired with exact sentence/line span localization for GUI highlighting.

use crate::ml::concepts::{
    decompose_query_facets, fold_text, is_combining_mark, is_stopword, is_unspaced_script,
    lookup_concept, stem, text_to_perceptual, tokenize, QueryFacet,
};
use crate::ml::projection::{assemble_embedding, CrossModalAligner};
use crate::ml::tensor::{
    fnv1a_64, hash_project, l2_normalize_in_place, ResidualMlp, EMBED_DIM, PERCEPTUAL_DIM,
    STRUCTURAL_DIM,
};

/// Custom neural encoder for text passages, source code blocks, and user queries.
#[derive(Clone, Debug)]
pub struct TextHDNet {
    /// Nonlinear residual bottleneck refining the 128-D hyperdimensional
    /// subword + synonym-cluster projection.
    pub mlp: ResidualMlp,
}

impl TextHDNet {
    /// Initializes `TextHD-Net` with deterministic orthogonal weights.
    pub fn new() -> Self {
        Self {
            mlp: ResidualMlp::new(STRUCTURAL_DIM, 160, STRUCTURAL_DIM, 0x5445_5854_4844_0001),
        }
    }

    /// Encodes a text passage or query into the unified 256-D hypersphere,
    /// returning `(embedding_256d, perceptual_64d)`.
    pub fn encode(
        &self,
        text: &str,
        aligner: &CrossModalAligner,
    ) -> ([f32; EMBED_DIM], [f32; PERCEPTUAL_DIM]) {
        let (raw_perceptual, clusters) = text_to_perceptual(text);
        let perceptual = aligner.enrich_perceptual(&raw_perceptual);

        // Build 128-D hyperdimensional representation combining:
        // 1. Exact tokens (weighted by sublinear TF)
        // 2. Morphological stems
        // 3. Semantic synonym-cluster canonical IDs (bridges "bird" <-> "owl" <-> "crow")
        // 4. Character 3-grams and 4-grams (robust to typos, compounds, code identifiers)
        // 5. Ordered word bigrams (captures local phrase structure)
        let mut hd = [0.0f32; STRUCTURAL_DIM];
        let tokens = tokenize(text);
        let mut prev_stem: Option<String> = None;

        for tok in &tokens {
            if tok.len() <= 1 {
                continue;
            }
            let stop_w = if is_stopword(tok) { 0.15f32 } else { 1.0f32 };

            // Exact token (2 signed orthogonal projections for low collision noise)
            let h_tok = fnv1a_64(tok.as_bytes());
            for salt in [1u64, 2u64] {
                let (idx, sign) = hash_project(h_tok, salt, STRUCTURAL_DIM);
                hd[idx] += sign * 1.15 * stop_w;
            }

            // Morphological stem
            let st = stem(tok);
            let h_stem = fnv1a_64(st.as_bytes());
            for salt in [3u64, 4u64] {
                let (idx, sign) = hash_project(h_stem, salt, STRUCTURAL_DIM);
                hd[idx] += sign * 1.05 * stop_w;
            }

            // Word bigram
            if let Some(ref prev) = prev_stem {
                if !is_stopword(tok) {
                    let mut bg = String::with_capacity(prev.len() + st.len() + 1);
                    bg.push_str(prev);
                    bg.push('_');
                    bg.push_str(&st);
                    let (idx, sign) = hash_project(fnv1a_64(bg.as_bytes()), 5, STRUCTURAL_DIM);
                    hd[idx] += sign * 0.70;
                }
            }
            if !is_stopword(tok) {
                prev_stem = Some(st);
            }

            // Character 3-grams & 4-grams for fuzzy/code resilience
            if !is_stopword(tok) && tok.len() >= 3 && tok.is_ascii() {
                let bytes = tok.as_bytes();
                let limit = bytes.len().min(20);
                for win in bytes[..limit].windows(3) {
                    let (idx, sign) = hash_project(fnv1a_64(win), 7, STRUCTURAL_DIM);
                    hd[idx] += sign * 0.28;
                }
                if limit >= 4 {
                    for win in bytes[..limit].windows(4) {
                        let (idx, sign) = hash_project(fnv1a_64(win), 9, STRUCTURAL_DIM);
                        hd[idx] += sign * 0.22;
                    }
                }
            } else if !is_stopword(tok) && !tok.is_ascii() {
                // Same subword resilience for Cyrillic, Greek, Arabic, Hangul, ...
                let bounds: Vec<usize> = tok
                    .char_indices()
                    .map(|(i, _)| i)
                    .chain(std::iter::once(tok.len()))
                    .take(21)
                    .collect();
                for (n, salt, w) in [(3usize, 7u64, 0.28f32), (4, 9, 0.22)] {
                    for win in bounds.windows(n + 1) {
                        let gram = &tok.as_bytes()[win[0]..win[n]];
                        let (idx, sign) = hash_project(fnv1a_64(gram), salt, STRUCTURAL_DIM);
                        hd[idx] += sign * w;
                    }
                }
            }
        }

        // Semantic synonym cluster IDs: ensures synonyms resonate strongly in Subspace 2
        for &cl in &clusters {
            let h_cl = fnv1a_64(&cl.to_le_bytes());
            for salt in [11u64, 13u64, 17u64] {
                let (idx, sign) = hash_project(h_cl, salt, STRUCTURAL_DIM);
                hd[idx] += sign * 1.35;
            }
        }

        // Sublinear saturation so long paragraphs stay balanced
        for x in &mut hd {
            *x = (*x).signum() * (1.0 + x.abs()).ln();
        }
        l2_normalize_in_place(&mut hd);

        // Pass through custom residual GELU/RMSNorm neural layer
        let refined = self.mlp.forward(&hd);
        let mut structural = [0.0f32; STRUCTURAL_DIM];
        structural.copy_from_slice(&refined[..STRUCTURAL_DIM]);

        let cross = aligner.project(&perceptual);
        let emb = assemble_embedding(&perceptual, &structural, &cross);
        (emb, perceptual)
    }

    /// Encodes a search query and returns its full embedding, perceptual vector,
    /// and decomposed semantic facets.
    pub fn encode_query(
        &self,
        query: &str,
        aligner: &CrossModalAligner,
    ) -> QueryEncoding {
        let (embedding, perceptual) = self.encode(query, aligner);
        let facets = decompose_query_facets(query);
        QueryEncoding {
            raw: query.to_string(),
            embedding,
            perceptual,
            facets,
        }
    }
}

impl Default for TextHDNet {
    fn default() -> Self {
        Self::new()
    }
}

/// Fully analyzed representation of a user search query.
#[derive(Clone, Debug)]
pub struct QueryEncoding {
    pub raw: String,
    pub embedding: [f32; EMBED_DIM],
    pub perceptual: [f32; PERCEPTUAL_DIM],
    pub facets: Vec<QueryFacet>,
}

/// Matched text highlight span (`byte_start..byte_end`) within a document chunk.
#[derive(Clone, Debug, Default)]
pub struct TextSpanMatch {
    /// Byte range of the best matching sentence or code block to scroll to & highlight.
    pub passage_start: usize,
    pub passage_end: usize,
    /// Fine-grained byte ranges of individual matching terms/synonyms inside the text.
    pub term_spans: Vec<(usize, usize)>,
    /// Concise excerpt preview for the result list.
    pub snippet: String,
}

/// Pinpoints the exact matching sentence/line passage and individual matched
/// lexical/synonym tokens inside `text` for crisp GUI highlighting.
pub fn localize_text_match(text: &str, facets: &[QueryFacet]) -> TextSpanMatch {
    if text.is_empty() {
        return TextSpanMatch::default();
    }

    // Split text into sentence/line units with exact byte offsets
    let units = split_units_with_offsets(text);
    if units.is_empty() {
        let end = text.len().min(180);
        return TextSpanMatch {
            passage_start: 0,
            passage_end: end,
            term_spans: Vec::new(),
            snippet: clean_snippet(&text[..end]),
        };
    }

    let mut best_idx = 0usize;
    let mut best_score = -1.0f32;
    let mut all_term_spans = Vec::new();

    for (u_idx, &(u_start, u_end)) in units.iter().enumerate() {
        let slice = &text[u_start..u_end];
        let mut matched_facets = vec![false; facets.len()];
        let mut unit_score = 0.0f32;

        for (w_start, w_end, word) in scan_words_with_offsets(slice) {
            // Unspaced scripts have no word boundaries: highlight just the matched characters.
            if word.chars().next().is_some_and(is_unspaced_script) {
                let mut hit_weight = 0.0f32;
                for (fi, facet) in facets.iter().enumerate() {
                    if facet.negated || facet.term.is_empty() {
                        continue;
                    }
                    for (off, m) in word.match_indices(&facet.term) {
                        hit_weight = hit_weight.max(facet.weight);
                        matched_facets[fi] = true;
                        let s = u_start + w_start + off;
                        all_term_spans.push((s, s + m.len()));
                    }
                }
                unit_score += hit_weight;
                continue;
            }

            let lower = fold_text(word);
            let w_stem = stem(&lower);
            let w_concept = lookup_concept(&lower);
            let mut hit_weight = 0.0f32;

            for (fi, facet) in facets.iter().enumerate() {
                if facet.negated {
                    continue;
                }
                if lower == facet.term {
                    hit_weight = hit_weight.max(1.0 * facet.weight);
                    matched_facets[fi] = true;
                } else if w_stem == facet.stem || lower.contains(&facet.term) {
                    hit_weight = hit_weight.max(0.85 * facet.weight);
                    matched_facets[fi] = true;
                } else if let (Some(fcl), Some((wcl, _))) = (facet.cluster, w_concept) {
                    if fcl == wcl {
                        hit_weight = hit_weight.max(0.78 * facet.weight);
                        matched_facets[fi] = true;
                    }
                }
            }

            if hit_weight > 0.0 {
                unit_score += hit_weight;
                all_term_spans.push((u_start + w_start, u_start + w_end));
            }
        }

        // Strong conjunction bonus when a single sentence satisfies multiple query facets!
        let distinct = matched_facets.iter().filter(|&&m| m).count();
        let coverage_bonus = if !facets.is_empty() {
            (distinct as f32 / facets.len() as f32) * 3.5
        } else {
            0.0
        };
        let total = unit_score + coverage_bonus;
        if total > best_score {
            best_score = total;
            best_idx = u_idx;
        }
    }

    let (p_start, p_end) = units[best_idx];
    let snippet = clean_snippet(&text[p_start..p_end]);

    TextSpanMatch {
        passage_start: p_start,
        passage_end: p_end,
        term_spans: all_term_spans,
        snippet,
    }
}

/// Splits text into sentences/lines while preserving exact UTF-8 byte offsets.
fn split_units_with_offsets(text: &str) -> Vec<(usize, usize)> {
    let mut units = Vec::new();
    let mut start = 0usize;
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let is_break = b == b'\n'
            || ((b == b'.' || b == b'!' || b == b'?')
                && (i + 1 >= bytes.len() || bytes[i + 1].is_ascii_whitespace()));
        if is_break {
            let end = (i + 1).min(bytes.len());
            let trimmed = text[start..end].trim();
            if !trimmed.is_empty() {
                let lead = text[start..end].len() - text[start..end].trim_start().len();
                let trail = text[start..end].len() - text[start..end].trim_end().len();
                let s = start + lead;
                let e = end.saturating_sub(trail);
                if s < e {
                    units.push((s, e));
                }
            }
            start = end;
        }
        i += 1;
    }
    if start < text.len() {
        let sub = &text[start..];
        let trimmed = sub.trim();
        if !trimmed.is_empty() {
            let lead = sub.len() - sub.trim_start().len();
            let trail = sub.len() - sub.trim_end().len();
            let s = start + lead;
            let e = text.len().saturating_sub(trail);
            if s < e {
                units.push((s, e));
            }
        }
    }
    units
}

/// Iterates alphanumeric tokens with exact byte offsets inside `s`, breaking where
/// spaced and unspaced scripts meet (`"iPhone用"`) and keeping combining marks attached.
fn scan_words_with_offsets(s: &str) -> Vec<(usize, usize, &str)> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    let mut unspaced = false;
    for (idx, ch) in s.char_indices() {
        if ch.is_alphanumeric() {
            let ch_unspaced = is_unspaced_script(ch);
            if let Some(st) = start.filter(|_| ch_unspaced != unspaced) {
                out.push((st, idx, &s[st..idx]));
                start = None;
            }
            unspaced = ch_unspaced;
            if start.is_none() {
                start = Some(idx);
            }
        } else if start.is_some() && is_combining_mark(ch) {
            continue;
        } else if let Some(st) = start.take() {
            out.push((st, idx, &s[st..idx]));
        }
    }
    if let Some(st) = start {
        out.push((st, s.len(), &s[st..]));
    }
    out
}

/// Formats a compact single-line snippet for the result list.
fn clean_snippet(raw: &str) -> String {
    let mut out = String::new();
    let mut last_ws = false;
    for ch in raw.trim().chars() {
        if ch.is_whitespace() {
            if !last_ws {
                out.push(' ');
                last_ws = true;
            }
        } else {
            out.push(ch);
            last_ws = false;
        }
        if out.len() >= 132 {
            out.push('…');
            break;
        }
    }
    out
}
