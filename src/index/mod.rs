//! Quantized Multimodal Search Index, Online Corpus Adaptation (BM25+ IDF,
//! PPMI Semantic Expansion, Isotropic Mean-Centering), and Compositional
//! Modality-Aware Soft-AND Ranking Engine.

pub mod store;

use std::collections::{HashMap, HashSet};

use crate::ingest::{format_timestamp, IngestedChunk, IngestedFile};
use crate::ml::concepts::{
    explain_perceptual_match, is_stopword, lookup_concept, stem, tokenize, Axis, QueryFacet,
};
use crate::ml::tensor::{
    dot, l2_norm, Int8Vec, CROSS_DIM, CROSS_OFFSET, EMBED_DIM, PERCEPTUAL_DIM, STRUCTURAL_DIM,
    STRUCTURAL_OFFSET,
};
use crate::ml::text_net::{localize_text_match, QueryEncoding, TextSpanMatch};
use crate::ml::{AskMeEncoder, Modality};
use crate::objects::{color_name, DetectedObject, TrackSummary};

/// Stored metadata for one indexed source file or archive member.
#[derive(Clone, Debug)]
pub struct FileEntry {
    pub id: usize,
    pub display_name: String,
    pub source_path: String,
    pub archive_member: Option<String>,
    pub modality: Modality,
    pub file_size: u64,
    pub mtime: u64,
    pub content_hash: u64,
    pub duration_sec: f32,
    pub waveform: Vec<u8>,
    /// File-level tracked object summaries (video only).
    pub tracks: Vec<TrackSummary>,
}

/// Stored searchable section / frame / audio window inside [`AskMeIndex`].
#[derive(Clone, Debug)]
pub struct IndexedChunk {
    pub id: usize,
    pub file_id: usize,
    pub modality: Modality,
    pub location: String,
    pub text: String,
    pub start_sec: f32,
    pub end_sec: f32,
    pub salient_box: [f32; 4],
    /// Tracked object detections (video keyframes / images).
    pub objects: Vec<DetectedObject>,
    pub embedding: Int8Vec,
    /// Compact deduplicated stems present in this chunk (for fast BM25+ & PPMI).
    pub stems: Vec<String>,
    /// Compact deduplicated ontology synonym cluster IDs present in this chunk.
    pub clusters: Vec<u16>,
}

/// One matched section/moment inside a file result.
#[derive(Clone, Debug)]
pub struct SectionHit {
    pub chunk_id: usize,
    pub location: String,
    pub score: f32,
    pub start_sec: f32,
    pub end_sec: f32,
    pub salient_box: [f32; 4],
    pub objects: Vec<DetectedObject>,
    pub full_text: String,
    pub span: TextSpanMatch,
    pub reasons: Vec<String>,
}

/// Ranked file-level search result containing its top matched section/moment
/// plus secondary distinct moments and (for audio/video) a full timeline heatmap.
#[derive(Clone, Debug)]
pub struct FileSearchResult {
    pub file_id: usize,
    pub display_name: String,
    pub source_path: String,
    pub archive_member: Option<String>,
    pub modality: Modality,
    pub duration_sec: f32,
    pub waveform: Vec<u8>,
    pub tracks: Vec<TrackSummary>,
    /// Normalized display score in `0.0..=1.0`.
    pub score: f32,
    /// Best matched section/timestamp (opened immediately on click!).
    pub best_hit: SectionHit,
    /// All distinct high-scoring sections/moments within this file (ordered by score).
    pub hits: Vec<SectionHit>,
    /// Normalized timeline relevance heatmap (`0.0..=1.0` per time bucket) for Audio & Video.
    pub timeline_heat: Vec<f32>,
}

/// In-memory & persistable edge-optimized multimodal search index.
#[derive(Clone, Debug)]
pub struct AskMeIndex {
    pub files: Vec<FileEntry>,
    pub chunks: Vec<IndexedChunk>,
    /// Document frequency of each stem across indexed chunks (BM25+ IDF).
    doc_freq: HashMap<String, usize>,
    /// Online corpus-learned PPMI co-occurrence neighbors (`stem -> top related stems`).
    ppmi_neighbors: HashMap<String, Vec<(String, f32)>>,
    /// Mean embedding vector for isotropic All-but-the-Top centering.
    mean_vec: [f32; EMBED_DIM],
}

impl Default for AskMeIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl AskMeIndex {
    /// Creates an empty index.
    pub fn new() -> Self {
        Self {
            files: Vec::new(),
            chunks: Vec::new(),
            doc_freq: HashMap::new(),
            ppmi_neighbors: HashMap::new(),
            mean_vec: [0.0; EMBED_DIM],
        }
    }

    /// Clears all indexed files, chunks, and online statistics.
    pub fn clear(&mut self) {
        self.files.clear();
        self.chunks.clear();
        self.doc_freq.clear();
        self.ppmi_neighbors.clear();
        self.mean_vec = [0.0; EMBED_DIM];
    }

    /// Returns total indexed files and chunks.
    pub fn counts(&self) -> (usize, usize) {
        (self.files.len(), self.chunks.len())
    }

    /// Approximate in-memory quantized vector footprint in bytes.
    pub fn vector_bytes(&self) -> usize {
        self.chunks.len() * (EMBED_DIM + 4)
    }

    /// Inserts or replaces ingested files (deduplicating by `(source_path, archive_member)`),
    /// then refreshes online corpus statistics (BM25+ IDF, PPMI, mean-centering).
    pub fn upsert_files(&mut self, ingested: Vec<IngestedFile>) {
        if ingested.is_empty() {
            return;
        }
        // Remove previous entries matching the same `(source_path, archive_member)`
        let incoming_keys: HashSet<(String, Option<String>)> = ingested
            .iter()
            .map(|f| (f.source_path.clone(), f.archive_member.clone()))
            .collect();

        let removed_ids: HashSet<usize> = self
            .files
            .iter()
            .filter(|f| incoming_keys.contains(&(f.source_path.clone(), f.archive_member.clone())))
            .map(|f| f.id)
            .collect();

        if !removed_ids.is_empty() {
            self.files.retain(|f| !removed_ids.contains(&f.id));
            self.chunks.retain(|c| !removed_ids.contains(&c.file_id));
            self.reindex_ids();
        }

        for file in ingested {
            if file.chunks.is_empty() {
                continue;
            }
            let file_id = self.files.len();
            let modality = file.modality;
            let file_name_tokens = extract_stems_and_clusters(&file.display_name);

            self.files.push(FileEntry {
                id: file_id,
                display_name: file.display_name,
                source_path: file.source_path,
                archive_member: file.archive_member,
                modality,
                file_size: file.file_size,
                mtime: file.mtime,
                content_hash: file.content_hash,
                duration_sec: file.duration_sec,
                waveform: file.waveform,
                tracks: file.tracks,
            });

            for ch in file.chunks {
                self.push_chunk(file_id, modality, ch, &file_name_tokens);
            }
        }

        self.rebuild_online_stats();
    }

    fn push_chunk(
        &mut self,
        file_id: usize,
        modality: Modality,
        ch: IngestedChunk,
        file_name_info: &(Vec<String>, Vec<u16>),
    ) {
        let (mut stems, mut clusters) = if modality.is_textual() {
            extract_stems_and_clusters(&ch.text)
        } else {
            // For media, keep filename/subtitle stems lightly while relying primarily on signal embeddings
            let (s, c) = extract_stems_and_clusters(&ch.text);
            (s, c)
        };
        for s in &file_name_info.0 {
            if !stems.contains(s) {
                stems.push(s.clone());
            }
        }
        for &c in &file_name_info.1 {
            if !clusters.contains(&c) {
                clusters.push(c);
            }
        }

        let id = self.chunks.len();
        self.chunks.push(IndexedChunk {
            id,
            file_id,
            modality,
            location: ch.location,
            text: ch.text,
            start_sec: ch.start_sec,
            end_sec: ch.end_sec,
            salient_box: ch.salient_box,
            objects: ch.objects,
            embedding: ch.embedding,
            stems,
            clusters,
        });
    }

    fn reindex_ids(&mut self) {
        let mut id_map = HashMap::new();
        for (new_id, f) in self.files.iter_mut().enumerate() {
            id_map.insert(f.id, new_id);
            f.id = new_id;
        }
        for (new_cid, c) in self.chunks.iter_mut().enumerate() {
            c.id = new_cid;
            if let Some(&mapped) = id_map.get(&c.file_id) {
                c.file_id = mapped;
            }
        }
    }

    /// Rebuilds corpus-adaptive BM25+ IDF, Online PPMI co-occurrence graph, and
    /// isotropic mean vector in milliseconds.
    pub fn rebuild_online_stats(&mut self) {
        self.doc_freq.clear();
        self.ppmi_neighbors.clear();
        self.mean_vec = [0.0; EMBED_DIM];

        if self.chunks.is_empty() {
            return;
        }

        // 1. Document frequencies & embedding mean
        let n = self.chunks.len() as f32;

        for ch in &self.chunks {
            let deq = ch.embedding.dequantize();
            for (m, &v) in self.mean_vec.iter_mut().zip(deq.iter()) {
                *m += v / n;
            }
            for s in &ch.stems {
                *self.doc_freq.entry(s.clone()).or_insert(0) += 1;
            }
        }

        // 2. Online PPMI semantic co-occurrence graph across textual chunks
        // (capped to top 24 terms per chunk so large corpora stay < 5 ms!)
        let mut pair_counts: HashMap<(String, String), usize> = HashMap::new();
        for ch in &self.chunks {
            if !ch.modality.is_textual() {
                continue;
            }
            let cap = ch.stems.len().min(20);
            for i in 0..cap {
                let a = &ch.stems[i];
                if a.len() < 3 {
                    continue;
                }
                for j in (i + 1)..cap {
                    let b = &ch.stems[j];
                    if b.len() < 3 || a == b {
                        continue;
                    }
                    let key = if a < b {
                        (a.clone(), b.clone())
                    } else {
                        (b.clone(), a.clone())
                    };
                    *pair_counts.entry(key).or_insert(0) += 1;
                }
            }
        }
        let total_docs = self.chunks.len().max(2) as f32;
        let mut temp_adj: HashMap<String, Vec<(String, f32)>> = HashMap::new();
        for ((a, b), cnt) in pair_counts {
            if cnt < 2 {
                continue;
            }
            let df_a = *self.doc_freq.get(&a).unwrap_or(&1) as f32;
            let df_b = *self.doc_freq.get(&b).unwrap_or(&1) as f32;
            let pmi = ((cnt as f32 * total_docs) / (df_a * df_b)).ln();
            // Scale-invariant Normalized PMI (Bouma 2009): NPMI = PMI / -ln(P(a, b)) in (0, 1]
            let neg_log_pab = (total_docs / (cnt as f32)).ln().max(0.5);
            let npmi = pmi / neg_log_pab;
            if npmi > 0.32 {
                let w = npmi.clamp(0.25, 0.92);
                temp_adj.entry(a.clone()).or_default().push((b.clone(), w));
                temp_adj.entry(b).or_default().push((a, w));
            }
        }
        for (term, mut nbrs) in temp_adj {
            nbrs.sort_by(|x, y| y.1.total_cmp(&x.1));
            nbrs.truncate(6);
            self.ppmi_neighbors.insert(term, nbrs);
        }
    }

    /// Searches the entire multimodal index with compositional multi-facet
    /// Soft-AND ranking, returning intelligently ordered files with exact
    /// section/timestamp jump targets and highlight spans.
    pub fn search(
        &self,
        query: &str,
        encoder: &AskMeEncoder,
        modality_filter: Option<Modality>,
        limit: usize,
    ) -> Vec<FileSearchResult> {
        let trimmed = query.trim();
        if self.files.is_empty() {
            return Vec::new();
        }
        if trimmed.is_empty() {
            return self.browse_all(modality_filter, limit);
        }

        let q = encoder.encode_query(trimmed);

        // Expand query stems softly via corpus-learned PPMI neighbors
        let mut expanded_stems: HashMap<String, f32> = HashMap::new();
        for facet in &q.facets {
            if facet.negated {
                continue;
            }
            if let Some(nbrs) = self.ppmi_neighbors.get(&facet.stem) {
                for (nb, w) in nbrs {
                    let entry = expanded_stems.entry(nb.clone()).or_insert(0.0);
                    *entry = entry.max(*w * 0.68);
                }
            }
        }

        // Precompute centered query vector for isotropic dot-product boost
        let mut q_centered = q.embedding;
        for (q_i, &m_i) in q_centered.iter_mut().zip(self.mean_vec.iter()) {
            *q_i -= 0.25 * m_i;
        }

        let total_chunks = self.chunks.len().max(1) as f32;

        // Score every chunk grouped by file
        let mut per_file_scores: HashMap<usize, Vec<(usize, f32)>> = HashMap::new();
        for ch in &self.chunks {
            if let Some(mf) = modality_filter {
                if ch.modality != mf {
                    continue;
                }
            }
            let raw = self.score_chunk(ch, &q, &q_centered, &expanded_stems, total_chunks);
            per_file_scores.entry(ch.file_id).or_default().push((ch.id, raw));
        }

        // Build file-level results with temporal coalescing & relevance heatmaps
        let mut results = Vec::new();
        for (file_id, mut scored_chunks) in per_file_scores {
            let Some(file) = self.files.get(file_id) else {
                continue;
            };
            if scored_chunks.is_empty() {
                continue;
            }

            // Build timeline heatmap for Audio/Video before sorting
            let timeline_heat = if matches!(file.modality, Modality::Audio | Modality::Video) {
                build_timeline_heatmap(&self.chunks, &scored_chunks, file.duration_sec, 96)
            } else {
                Vec::new()
            };

            scored_chunks.sort_by(|a, b| b.1.total_cmp(&a.1));

            // Coalesce adjacent temporal peaks (within 2.5s) so hits are distinct moments
            let selected = coalesce_distinct_hits(&self.chunks, &scored_chunks, file.modality, 6);
            if selected.is_empty() {
                continue;
            }

            let top_raw = selected[0].1;
            let file_score = top_raw.clamp(0.0, 1.0);

            let hits: Vec<SectionHit> = selected
                .into_iter()
                .map(|(cid, sc)| build_section_hit(&self.chunks[cid], sc, &q))
                .collect();
            let best_hit = hits[0].clone();

            results.push(FileSearchResult {
                file_id,
                display_name: file.display_name.clone(),
                source_path: file.source_path.clone(),
                archive_member: file.archive_member.clone(),
                modality: file.modality,
                duration_sec: file.duration_sec,
                waveform: file.waveform.clone(),
                tracks: file.tracks.clone(),
                score: file_score,
                best_hit,
                hits,
                timeline_heat,
            });
        }

        results.sort_by(|a, b| b.score.total_cmp(&a.score));

        // Intelligent filtering: if strong matches exist, hide unrelated low-noise files
        // while ALWAYS keeping at least 1 result if the user only dragged 1 file (or
        // top candidates if all scores are modest).
        if results.len() > 1 {
            let best = results[0].score;
            let cutoff = (best * 0.38).clamp(0.14, 0.32);
            let strong_count = results.iter().filter(|r| r.score >= cutoff).count();
            if strong_count >= 1 {
                results.retain(|r| r.score >= cutoff);
            }
        }

        results.truncate(limit);
        results
    }

    /// Returns all indexed files cleanly when the search box is empty.
    fn browse_all(
        &self,
        modality_filter: Option<Modality>,
        limit: usize,
    ) -> Vec<FileSearchResult> {
        let mut out = Vec::new();
        for file in &self.files {
            if let Some(mf) = modality_filter {
                if file.modality != mf {
                    continue;
                }
            }
            let Some(first_ch) = self.chunks.iter().find(|c| c.file_id == file.id) else {
                continue;
            };
            let snippet = first_ch
                .text
                .lines()
                .find(|l| !l.trim().is_empty())
                .unwrap_or(&first_ch.location)
                .chars()
                .take(110)
                .collect::<String>();
            let hit = SectionHit {
                chunk_id: first_ch.id,
                location: first_ch.location.clone(),
                score: 1.0,
                start_sec: first_ch.start_sec,
                end_sec: first_ch.end_sec,
                salient_box: first_ch.salient_box,
                objects: first_ch.objects.clone(),
                full_text: first_ch.text.clone(),
                span: TextSpanMatch {
                    passage_start: 0,
                    passage_end: first_ch.text.len().min(200),
                    term_spans: Vec::new(),
                    snippet,
                },
                reasons: vec![file.modality.short_tag().to_string()],
            };
            out.push(FileSearchResult {
                file_id: file.id,
                display_name: file.display_name.clone(),
                source_path: file.source_path.clone(),
                archive_member: file.archive_member.clone(),
                modality: file.modality,
                duration_sec: file.duration_sec,
                waveform: file.waveform.clone(),
                tracks: file.tracks.clone(),
                score: 1.0,
                best_hit: hit.clone(),
                hits: vec![hit],
                timeline_heat: Vec::new(),
            });
            if out.len() >= limit {
                break;
            }
        }
        out
    }

    /// Core multimodal scoring function combining:
    /// 1. Quantized hyperspherical cosine similarity (Perceptual + Structural + Cross-Modal)
    /// 2. Modality-aware Multi-Facet Soft-AND conjunction score
    /// 3. Corpus-adaptive BM25+ & PPMI lexical resonance
    fn score_chunk(
        &self,
        ch: &IndexedChunk,
        q: &QueryEncoding,
        q_centered: &[f32; EMBED_DIM],
        expanded_stems: &HashMap<String, f32>,
        total_chunks: f32,
    ) -> f32 {
        let ch_p = ch.embedding.perceptual();
        let cos_full = ch.embedding.dot_f32(q_centered).clamp(-1.0, 1.0);
        let cos_struct = ch
            .embedding
            .dot_subspace(&q.embedding, STRUCTURAL_OFFSET, STRUCTURAL_DIM);
        let cos_cross = ch
            .embedding
            .dot_subspace(&q.embedding, CROSS_OFFSET, CROSS_DIM);

        // Perceptual cosine weighted by modality observability
        let cos_p = modality_weighted_perceptual_sim(&ch_p, &q.perceptual, ch.modality);

        if q.facets.is_empty() {
            return ((cos_full + 1.0) * 0.5).clamp(0.0, 1.0);
        }

        // Compute per-facet satisfaction and Soft-AND conjunction product!
        let mut weighted_sum = 0.0f32;
        let mut weight_total = 0.0f32;
        let mut log_conj = 0.0f32;
        let mut conj_weight_sum = 0.0f32;
        let mut bm25_acc = 0.0f32;
        let mut negation_penalty = 0.0f32;

        let lower_text = if ch.modality.is_textual() {
            Some(ch.text.to_ascii_lowercase())
        } else {
            None
        };
        let obj_facets: Vec<&QueryFacet> = q
            .facets
            .iter()
            .filter(|f| !f.negated && is_object_facet(f))
            .collect();
        let has_obj_query = q.facets.iter().any(is_object_facet);
        let positive_class_facets: Vec<&QueryFacet> = q
            .facets
            .iter()
            .filter(|f| !f.negated && is_class_facet(f))
            .collect();
        let bound_score = if ch.modality.is_textual() {
            0.0
        } else {
            bound_object_score(ch, &obj_facets)
        };

        for facet in &q.facets {
            let df = *self.doc_freq.get(&facet.stem).unwrap_or(&0) as f32;
            let idf = (((total_chunks + 1.0) / (df + 0.5)).ln() + 0.35).clamp(0.4, 3.0);

            if ch.modality.is_textual() {
                // Lexical + Synonym-Cluster + Substring + Perceptual score
                let mut lex = 0.0f32;
                if ch.stems.iter().any(|s| s == &facet.stem) {
                    lex = 1.0;
                } else if let Some(fcl) = facet.cluster {
                    if ch.clusters.contains(&fcl) {
                        lex = 0.86;
                    }
                }
                if lex < 0.75 {
                    if let Some(ref lt) = lower_text {
                        if lt.contains(&facet.term) {
                            lex = lex.max(0.92);
                        }
                    }
                }
                if lex == 0.0 {
                    // Check PPMI corpus-expanded neighbors
                    for s in &ch.stems {
                        if let Some(&w) = expanded_stems.get(s) {
                            lex = lex.max(w);
                        }
                    }
                }

                let perc = if facet.has_perceptual {
                    positive_axis_match(&ch_p, &facet.perceptual, Modality::Text)
                } else {
                    0.0
                };

                if facet.negated {
                    if lex > 0.5 || perc > 0.45 {
                        negation_penalty += 0.35 * facet.weight;
                    }
                    continue;
                }

                let f_score = lex.max(perc * 0.88).clamp(0.0, 1.0);
                let w = facet.weight * (0.6 + 0.4 * (idf / 2.2).min(1.0));
                weighted_sum += w * f_score;
                weight_total += w;
                log_conj += w * (0.04 + f_score).ln();
                conj_weight_sum += w;
                bm25_acc += lex * idf * facet.weight;
            } else {
                // Non-textual media (Image, Audio, Video):
                // Rely on grounded physical-perceptual signal match weighted by modality observability!
                let obs = facet_observability(facet, ch.modality);

                // Subtle auxiliary metadata/filename/subtitle check (never dominates pure signals)
                let meta_lex = if ch.stems.iter().any(|s| s == &facet.stem) {
                    0.22
                } else if let Some(fcl) = facet.cluster {
                    if ch.clusters.contains(&fcl) {
                        0.15
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                let perc = if facet.has_perceptual {
                    positive_axis_match(&ch_p, &facet.perceptual, ch.modality)
                } else {
                    0.0
                };
                let obj_f = if is_object_facet(facet) {
                    object_facet_score(ch, facet)
                } else {
                    0.0
                };

                if facet.negated {
                    if is_object_facet(facet) {
                        // Bind negation to the queried class when present: "car without red"
                        // penalizes a red car, not a red bottle next to a blue car.
                        let negated_obj_hit = ch.objects.iter().any(|o| {
                            let this_ok =
                                object_facet_satisfied(o, facet).unwrap_or(false);
                            if !this_ok {
                                return false;
                            }
                            if positive_class_facets.is_empty() {
                                true
                            } else {
                                positive_class_facets.iter().any(|cf| {
                                    object_facet_satisfied(o, cf).unwrap_or(false)
                                })
                            }
                        });
                        if negated_obj_hit {
                            negation_penalty += 0.35 * facet.weight;
                        }
                    } else if perc > 0.45 {
                        negation_penalty += 0.35 * obs * facet.weight;
                    }
                    continue;
                }

                // If the query contains purely non-perceptual code/text terms (e.g. "calculate_tax"),
                // media chunks without metadata matches naturally score very low.
                let f_score = if is_object_facet(facet) {
                    // Ground truth comes from the detector + tracked attributes, but
                    // perceptual/caption evidence remains a fallback when the detector
                    // did not observe the queried attribute (e.g. silhouettes/art).
                    let fallback = (perc * 0.45 + meta_lex * 0.35).clamp(0.0, 1.0);
                    if ch.objects.is_empty() {
                        fallback
                    } else if obj_f > 0.0 {
                        obj_f.max(fallback * 0.75)
                    } else {
                        fallback * 0.85
                    }
                } else {
                    (perc + meta_lex * (1.0 - perc * 0.65)).clamp(0.0, 1.0)
                };
                let eff_w = facet.weight * if facet.has_perceptual { obs.max(0.08) } else { 0.85 };
                weighted_sum += eff_w * f_score;
                weight_total += eff_w;
                log_conj += eff_w * (0.04 + f_score).ln();
                conj_weight_sum += eff_w;
            }
        }

        let mean_facet = if weight_total > 1e-5 {
            weighted_sum / weight_total
        } else {
            0.0
        };
        let geom_facet = if conj_weight_sum > 1e-5 {
            (log_conj / conj_weight_sum).exp() - 0.04
        } else {
            0.0
        }
        .clamp(0.0, 1.0);

        // Soft-AND conjunction score rewards chunks satisfying ALL observable query facets!
        let soft_and = 0.42 * mean_facet + 0.58 * geom_facet;

        let combined = if ch.modality.is_textual() {
            let bm25_norm = (bm25_acc / (q.facets.len().max(1) as f32 * 2.2)).clamp(0.0, 1.0);
            let neural_sim = (cos_full.max(0.0) * 0.45
                + cos_struct.max(0.0) * 0.35
                + cos_cross.max(0.0) * 0.20)
                .clamp(0.0, 1.0);
            0.52 * soft_and + 0.26 * bm25_norm + 0.22 * neural_sim
        } else {
            // For Video/Audio/Image: physical perceptual Soft-AND + cross-modal neural alignment!
            let neural_cross = (cos_p.max(0.0) * 0.55
                + (cos_cross.max(0.0) * 1.9).clamp(0.0, 1.0) * 0.30
                + cos_full.max(0.0) * 0.15)
                .clamp(0.0, 1.0);
            // Slight reward when a video/image observes MORE of the query's facets strongly
            let coverage_scale = if q.facets.iter().any(|f| f.has_perceptual)
                || (has_obj_query && !ch.objects.is_empty())
            {
                1.0
            } else {
                0.35 // pure text/code query shouldn't rank unrelated media above text
            };
            // Bound-object multiplier: all object facets must hold for the SAME
            // object (e.g. red + car + left), not merely across different detections.
            let bound_mult = if has_obj_query && !obj_facets.is_empty() && !ch.objects.is_empty() {
                0.45 + 0.55 * bound_score
            } else {
                1.0
            };
            (0.62 * soft_and + 0.38 * neural_cross) * coverage_scale * bound_mult
        };

        (combined - negation_penalty).clamp(0.0, 1.0)
    }
}

/// Computes observability weight of a [`QueryFacet`] under modality `m`.
fn facet_observability(facet: &QueryFacet, m: Modality) -> f32 {
    if m.is_textual() {
        return 1.0;
    }
    if !facet.has_perceptual {
        return 0.15;
    }
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for i in 0..PERCEPTUAL_DIM {
        let w = facet.perceptual[i].abs();
        if w > 0.05 {
            let (im, au, vi) = Axis::modality_observability(i);
            let obs = match m {
                Modality::Image => im,
                Modality::Audio => au,
                Modality::Video => vi,
                _ => 1.0,
            };
            num += w * obs;
            den += w;
        }
    }
    if den > 1e-5 {
        (num / den).clamp(0.05, 1.0)
    } else {
        0.5
    }
}

/// Measures how strongly chunk perceptual vector `ch_p` activates the positive
/// physical axes required by `facet_p` in modality `m`.
fn positive_axis_match(
    ch_p: &[f32; PERCEPTUAL_DIM],
    facet_p: &[f32; PERCEPTUAL_DIM],
    m: Modality,
) -> f32 {
    // Undo unit-norm scaling of ch_p to evaluate true activation strength along facet axes
    let ch_norm = l2_norm(ch_p).max(1e-5);
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    let mut best_axis = 0.0f32;

    for i in 0..PERCEPTUAL_DIM {
        let fw = facet_p[i].abs();
        if fw < 0.05 {
            continue;
        }
        let obs = if m.is_textual() {
            1.0
        } else {
            let (im, au, vi) = Axis::modality_observability(i);
            match m {
                Modality::Image => im,
                Modality::Audio => au,
                Modality::Video => vi,
                _ => 1.0,
            }
        };
        if obs < 0.12 {
            continue;
        }
        let w = fw * obs;
        // Scale back relative activation (subspace unit-normed * 0.65 -> divide by ch_norm)
        let ch_val = (ch_p[i] / ch_norm) * 2.2;
        let aligned = (ch_val * facet_p[i].signum()).clamp(0.0, 1.0);
        num += w * aligned;
        den += w;
        best_axis = best_axis.max(aligned * obs);
    }
    if den <= 1e-5 {
        return 0.0;
    }
    let avg = (num / den).clamp(0.0, 1.0);
    (0.65 * avg + 0.35 * best_axis).clamp(0.0, 1.0)
}

/// Modality-observability-weighted cosine similarity in the 64-D perceptual subspace.
fn modality_weighted_perceptual_sim(
    ch_p: &[f32; PERCEPTUAL_DIM],
    q_p: &[f32; PERCEPTUAL_DIM],
    m: Modality,
) -> f32 {
    let mut dot_w = 0.0f32;
    let mut nc = 0.0f32;
    let mut nq = 0.0f32;
    for i in 0..PERCEPTUAL_DIM {
        let (im, au, vi) = Axis::modality_observability(i);
        let obs = match m {
            Modality::Image => im,
            Modality::Audio => au,
            Modality::Video => vi,
            _ => 1.0,
        };
        let cw = ch_p[i] * obs;
        let qw = q_p[i] * obs;
        dot_w += cw * qw;
        nc += cw * cw;
        nq += qw * qw;
    }
    if nc <= 1e-8 || nq <= 1e-8 {
        return 0.0;
    }
    (dot_w / (nc.sqrt() * nq.sqrt())).clamp(-1.0, 1.0)
}

fn build_timeline_heatmap(
    all_chunks: &[IndexedChunk],
    scored: &[(usize, f32)],
    duration_sec: f32,
    bins: usize,
) -> Vec<f32> {
    if duration_sec <= 0.1 || bins == 0 {
        return Vec::new();
    }
    let mut heat = vec![0.0f32; bins];
    for &(cid, sc) in scored {
        let ch = &all_chunks[cid];
        let b0 = ((ch.start_sec / duration_sec) * (bins as f32)).floor() as usize;
        let b1 = ((ch.end_sec / duration_sec) * (bins as f32)).ceil() as usize;
        for h in heat.iter_mut().take(b1.min(bins - 1) + 1).skip(b0.min(bins - 1)) {
            if sc > *h {
                *h = sc;
            }
        }
    }
    let max_h = heat.iter().copied().fold(0.0f32, f32::max);
    let mut sorted = heat.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median_h = sorted[sorted.len() / 2];
    let span = (max_h - median_h).max(0.06);
    if max_h > 1e-4 {
        for h in &mut heat {
            // Baseline-subtracted gamma contrast so ONLY genuine matching spikes glow magenta!
            let rel = ((*h - median_h * 0.85) / span).clamp(0.0, 1.0);
            *h = rel.powf(2.0);
        }
    }
    heat
}

/// Coalesces adjacent temporal chunks (within 2.5 seconds) so the returned hit
/// list points to distinct peak moments rather than duplicate consecutive frames.
fn coalesce_distinct_hits(
    all_chunks: &[IndexedChunk],
    sorted_scored: &[(usize, f32)],
    modality: Modality,
    max_hits: usize,
) -> Vec<(usize, f32)> {
    let mut out: Vec<(usize, f32)> = Vec::new();
    let is_temporal = matches!(modality, Modality::Audio | Modality::Video);

    for &(cid, sc) in sorted_scored {
        if is_temporal {
            let t = all_chunks[cid].start_sec;
            let too_close = out
                .iter()
                .any(|&(prev_id, _)| (all_chunks[prev_id].start_sec - t).abs() < 2.5);
            if too_close {
                continue;
            }
        }
        out.push((cid, sc));
        if out.len() >= max_hits {
            break;
        }
    }
    out
}

/// Returns true when a query facet names a detected-object attribute bucket
/// (class label, dominant color, or coarse frame position).
fn is_object_facet(f: &QueryFacet) -> bool {
    is_color_facet(&f.stem) || position_facet(&f.stem).is_some() || is_class_facet(f)
}

fn is_color_facet(stem: &str) -> bool {
    matches!(
        stem,
        "red" | "orange" | "yellow" | "green" | "blue" | "purple" | "pink" | "white"
            | "black" | "gray" | "grey" | "brown"
    )
}

fn position_facet(stem: &str) -> Option<(u8, u8)> {
    // Returns (axis, bucket): axis 0 = horizontal, 1 = vertical.
    match stem {
        "left" => Some((0, 0)),
        "right" => Some((0, 2)),
        "center" | "centre" | "middle" => Some((0, 1)),
        "top" | "upper" => Some((1, 0)),
        "bottom" | "lower" => Some((1, 2)),
        _ => None,
    }
}

fn is_class_facet(f: &QueryFacet) -> bool {
    let name = crate::ml::detect::class_name(0);
    let _ = name;
    crate::ml::detect::DETECT_CLASS_NAMES.iter().any(|n| {
        *n == f.stem
            || n.split_whitespace().any(|t| stem(t) == f.stem)
            || tokenize(n).iter().any(|t| stem(t) == f.stem)
            || n.contains(&f.term)
    })
}

fn class_facet_matches(obj: &DetectedObject, f: &QueryFacet) -> bool {
    let name = crate::ml::detect::class_name(obj.class_id);
    name == f.stem
        || name.contains(&f.term)
        || name
            .split_whitespace()
            .any(|t| stem(t) == f.stem || t == f.term)
}

fn object_facet_satisfied(obj: &DetectedObject, f: &QueryFacet) -> Option<bool> {
    if is_color_facet(&f.stem) {
        let cn = color_name(obj.color);
        let want = if f.stem == "grey" { "gray" } else { f.stem.as_str() };
        return Some(obj.color != 255 && cn == want);
    }
    if let Some((axis, bucket)) = position_facet(&f.stem) {
        let cx = (obj.bbox[0] + obj.bbox[2]) * 0.5;
        let cy = (obj.bbox[1] + obj.bbox[3]) * 0.5;
        let pos = if axis == 0 {
            crate::objects::horizontal_position([cx, 0.0, cx, 0.0])
        } else {
            crate::objects::vertical_position([0.0, cy, 0.0, cy])
        };
        return Some(pos == bucket);
    }
    if is_class_facet(f) {
        return Some(class_facet_matches(obj, f));
    }
    None
}

fn object_facet_score(ch: &IndexedChunk, f: &QueryFacet) -> f32 {
    let mut best = 0.0f32;
    for o in &ch.objects {
        if let Some(ok) = object_facet_satisfied(o, f) {
            if ok {
                best = best.max(1.0);
            }
        }
    }
    best
}

/// Fraction of positive object-attrs satisfied by the single best bound object.
fn bound_object_score(ch: &IndexedChunk, obj_facets: &[&QueryFacet]) -> f32 {
    if obj_facets.is_empty() || ch.objects.is_empty() {
        return 0.0;
    }
    let mut best = 0.0f32;
    let mut any_attr_match = false;
    for o in &ch.objects {
        let mut sum = 0.0f32;
        let mut log_sum = 0.0f32;
        for f in obj_facets {
            let sat = object_facet_satisfied(o, f).unwrap_or(true);
            if sat {
                any_attr_match = true;
            }
            let s = if sat { 1.0 } else { 0.05 };
            sum += s;
            log_sum += s.ln();
        }
        let n = obj_facets.len() as f32;
        let mean = sum / n;
        let geom = (log_sum / n).exp();
        best = best.max(0.4 * mean + 0.6 * geom);
    }
    if any_attr_match {
        best
    } else {
        // Detector observed other objects but none carry any queried attribute;
        // leave the perceptual/lexical fallback unpenalized.
        1.0
    }
}

fn build_section_hit(ch: &IndexedChunk, score: f32, q: &QueryEncoding) -> SectionHit {
    let ch_p = ch.embedding.perceptual();
    let mut reasons = explain_perceptual_match(&q.perceptual, &ch_p, 4);

    let span = if ch.modality.is_textual() {
        localize_text_match(&ch.text, &q.facets)
    } else {
        let summary_snippet = if reasons.is_empty() {
            ch.text.clone()
        } else {
            format!("Matched: {} · {}", reasons.join(" · "), ch.location)
        };
        TextSpanMatch {
            passage_start: 0,
            passage_end: ch.text.len(),
            term_spans: Vec::new(),
            snippet: summary_snippet,
        }
    };

    if reasons.is_empty() {
        for f in &q.facets {
            if ch.stems.contains(&f.stem) {
                reasons.push(f.term.clone());
            }
            if reasons.len() >= 3 {
                break;
            }
        }
    }
    if reasons.is_empty() {
        reasons.push(if matches!(ch.modality, Modality::Audio | Modality::Video) {
            format!("@ {}", format_timestamp(ch.start_sec))
        } else {
            ch.modality.short_tag().to_string()
        });
    }

    SectionHit {
        chunk_id: ch.id,
        location: ch.location.clone(),
        score,
        start_sec: ch.start_sec,
        end_sec: ch.end_sec,
        salient_box: ch.salient_box,
        objects: ch.objects.clone(),
        full_text: ch.text.clone(),
        span,
        reasons,
    }
}

fn extract_stems_and_clusters(text: &str) -> (Vec<String>, Vec<u16>) {
    let mut stems = Vec::new();
    let mut seen_s = HashSet::new();
    let mut clusters = Vec::new();
    let mut seen_c = HashSet::new();

    for tok in tokenize(text) {
        if tok.len() <= 1 || is_stopword(&tok) {
            continue;
        }
        let st = stem(&tok);
        if seen_s.insert(st.clone()) {
            stems.push(st);
        }
        if let Some((cl, _)) = lookup_concept(&tok) {
            if seen_c.insert(cl) {
                clusters.push(cl);
            }
        }
    }
    (stems, clusters)
}

#[allow(dead_code)]
fn _keep_dot_import(a: &[f32], b: &[f32]) -> f32 {
    dot(a, b)
}
