//! Quantized Multimodal Search Index, Inverted + HNSW + 256-bit POPCNT Hybrid
//! Retrieval, Multi-Region MaxSim Late Interaction, Reciprocal Rank Fusion (RRF),
//! Online Corpus Adaptation (BM25+ IDF, NPMI Expansion, Isotropic Mean-Centering),
//! and Separate Clickable Multi-Match Ranking Engine.

pub mod ann;
pub mod store;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use crate::index::ann::{HnswIndex, HNSW_EF_SEARCH};
use crate::ingest::{format_timestamp, get_file_chunk_extras, IngestedChunk, IngestedFile};
use crate::ml::concepts::{
    explain_perceptual_match, is_stopword, lookup_concept, query_patch_target, stem, tokenize,
    Axis, PatchQueryTarget, QueryFacet,
};
use crate::ml::detect::{class_name, iou_xyxy, DETECT_CLASSES, DETECT_CLASS_NAMES};
use crate::ml::patch_net::{patch_attr_label, PATCH_ATTRS};
use crate::ml::regions::VisualRegion;
use crate::ml::tensor::{
    l2_norm, l2_normalize_in_place, Int8Vec, CROSS_DIM, CROSS_OFFSET, EMBED_DIM, PERCEPTUAL_DIM,
    STRUCTURAL_DIM, STRUCTURAL_OFFSET,
};
use crate::ml::text_net::{localize_text_match, QueryEncoding, TextSpanMatch};
use crate::ml::{AskMeEncoder, Modality};
use crate::objects::{color_name, DetectedObject, TrackSummary};

const RRF_K: f32 = 60.0;
const MIN_HIT_SCORE: f32 = 0.14;
const MIN_VISUAL_ONLY_SCORE: f32 = 0.20;
const MIN_REGION_MATCH_SCORE: f32 = 0.28;
const MAX_HITS_PER_FILE: usize = 24;
/// Share of the query's words a file name must contain to count as a match by name.
const MIN_NAME_COVERAGE: f32 = 0.5;
const ATTR_POSTING_THRESHOLD: u8 = 110;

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

/// Stored searchable section / frame / audio window / document visual inside [`AskMeIndex`].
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
    /// Tracked object detections (video keyframes / images / doc visuals).
    pub objects: Vec<DetectedObject>,
    /// Localized visual regions with 32 PatchNet attributes.
    pub regions: Vec<VisualRegion>,
    /// Optional asset reference (`pdf_page:2`, `zip_entry:...`, `local_img:...`, `video_time:...`).
    pub visual_ref: Option<String>,
    pub embedding: Int8Vec,
    /// Compact deduplicated stems present in this chunk (for fast BM25+ & NPMI).
    pub stems: Vec<String>,
    /// Compact deduplicated ontology synonym cluster IDs present in this chunk.
    pub clusters: Vec<u16>,
}

/// One matched section/moment/region inside a file result.
#[derive(Clone, Debug)]
pub struct SectionHit {
    pub chunk_id: usize,
    pub location: String,
    pub score: f32,
    pub start_sec: f32,
    pub end_sec: f32,
    pub salient_box: [f32; 4],
    pub objects: Vec<DetectedObject>,
    pub regions: Vec<VisualRegion>,
    pub visual_ref: Option<String>,
    pub matched_bbox: Option<[f32; 4]>,
    pub region_label: Option<String>,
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
    /// All distinct high-scoring sections/moments/regions within this file (ordered by score).
    pub hits: Vec<SectionHit>,
    /// Normalized timeline relevance heatmap (`0.0..=1.0` per time bucket) for Audio & Video.
    pub timeline_heat: Vec<f32>,
}

/// Flat individually clickable match across any file, moment, page, or visual region.
#[derive(Clone, Debug)]
pub struct SearchMatch {
    pub file_id: usize,
    pub display_name: String,
    pub source_path: String,
    pub archive_member: Option<String>,
    pub modality: Modality,
    pub duration_sec: f32,
    pub waveform: Vec<u8>,
    pub tracks: Vec<TrackSummary>,
    pub score: f32,
    pub hit: SectionHit,
    pub hit_index_in_file: usize,
    pub total_hits_in_file: usize,
    pub file_match_times: Vec<f32>,
    pub timeline_heat: Vec<f32>,
}

/// Full structured search response with latency and per-modality match counts.
#[derive(Clone, Debug)]
pub struct SearchResponse {
    pub matches: Vec<SearchMatch>,
    pub modality_counts: [usize; 6],
    pub total_files_matched: usize,
    pub elapsed_us: u64,
}

#[derive(Clone, Debug)]
struct RegionScore {
    bbox: [f32; 4],
    score: f32,
    label: String,
    reasons: Vec<String>,
}

/// In-memory & persistable edge-optimized hybrid multimodal search index.
#[derive(Clone, Debug)]
pub struct AskMeIndex {
    pub files: Vec<FileEntry>,
    pub chunks: Vec<IndexedChunk>,
    /// Document frequency of each stem across indexed chunks (BM25+ IDF).
    doc_freq: HashMap<String, usize>,
    /// Inverted posting list: `stem -> Vec<(chunk_id, tf)>`.
    term_postings: HashMap<String, Vec<(usize, u16)>>,
    /// Inverted posting list: `concept_cluster_id -> Vec<chunk_id>`.
    cluster_postings: HashMap<u16, Vec<usize>>,
    /// Inverted posting list per `PatchNet` attribute (`attrs[a] >= 110`).
    attr_postings: [Vec<usize>; PATCH_ATTRS],
    /// Inverted posting list per `TinyDet` object class (`0..20`).
    class_postings: [Vec<usize>; DETECT_CLASSES],
    /// Token length per chunk for BM25+ length normalization.
    chunk_lens: Vec<u16>,
    /// Average token length across chunks.
    avg_chunk_len: f32,
    /// Pre-lowercased chunk text (zero allocations during search!).
    lower_texts: Vec<String>,
    /// Contiguous 256-bit sign sketches for POPCNT Hamming coarse scan.
    sign_bits: Vec<[u64; 4]>,
    /// Pure-Rust HNSW approximate nearest neighbor index over `Int8Vec`.
    hnsw: HnswIndex,
    /// Online corpus-learned NPMI co-occurrence neighbors (`stem -> top related stems`).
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
            term_postings: HashMap::new(),
            cluster_postings: HashMap::new(),
            attr_postings: std::array::from_fn(|_| Vec::new()),
            class_postings: std::array::from_fn(|_| Vec::new()),
            chunk_lens: Vec::new(),
            avg_chunk_len: 1.0,
            lower_texts: Vec::new(),
            sign_bits: Vec::new(),
            hnsw: HnswIndex::new(),
            ppmi_neighbors: HashMap::new(),
            mean_vec: [0.0; EMBED_DIM],
        }
    }

    /// Clears all indexed files, chunks, inverted indexes, ANN graph, and statistics.
    pub fn clear(&mut self) {
        self.files.clear();
        self.chunks.clear();
        self.doc_freq.clear();
        self.term_postings.clear();
        self.cluster_postings.clear();
        for p in &mut self.attr_postings {
            p.clear();
        }
        for p in &mut self.class_postings {
            p.clear();
        }
        self.chunk_lens.clear();
        self.avg_chunk_len = 1.0;
        self.lower_texts.clear();
        self.sign_bits.clear();
        self.hnsw.clear();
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
    /// then rebuilds inverted indexes, HNSW graph, and online corpus statistics.
    pub fn upsert_files(&mut self, ingested: Vec<IngestedFile>) {
        if ingested.is_empty() {
            return;
        }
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
            let extras = get_file_chunk_extras(&file.source_path, &file.archive_member, file.content_hash);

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

            for (ci, ch) in file.chunks.into_iter().enumerate() {
                let (regions, visual_ref) = extras
                    .as_ref()
                    .and_then(|v| v.get(ci))
                    .map(|e| (e.regions.clone(), e.visual_ref.clone()))
                    .unwrap_or_default();
                self.push_chunk(file_id, modality, ch, regions, visual_ref, &file_name_tokens);
            }
        }

        self.rebuild_online_stats();
    }

    fn push_chunk(
        &mut self,
        file_id: usize,
        modality: Modality,
        ch: IngestedChunk,
        regions: Vec<VisualRegion>,
        visual_ref: Option<String>,
        file_name_info: &(Vec<String>, Vec<u16>),
    ) {
        let (mut stems, mut clusters) = extract_stems_and_clusters(&ch.text);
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
            regions,
            visual_ref,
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

    /// Rebuilds inverted indexes, BM25+ lengths/IDF, pre-lowercased text cache,
    /// 256-bit sign sketches, HNSW ANN graph, NPMI co-occurrence graph, and
    /// isotropic mean vector.
    pub fn rebuild_online_stats(&mut self) {
        self.doc_freq.clear();
        self.term_postings.clear();
        self.cluster_postings.clear();
        for p in &mut self.attr_postings {
            p.clear();
        }
        for p in &mut self.class_postings {
            p.clear();
        }
        self.chunk_lens.clear();
        self.avg_chunk_len = 1.0;
        self.lower_texts.clear();
        self.sign_bits.clear();
        self.hnsw.clear();
        self.ppmi_neighbors.clear();
        self.mean_vec = [0.0; EMBED_DIM];

        if self.chunks.is_empty() {
            return;
        }

        let n = self.chunks.len();
        let n_f = n as f32;
        self.chunk_lens.reserve(n);
        self.lower_texts.reserve(n);
        self.sign_bits.reserve(n);

        let mut total_len = 0u64;
        let mut all_vecs = Vec::with_capacity(n);

        for (cid, ch) in self.chunks.iter().enumerate() {
            let deq = ch.embedding.dequantize();
            for (m, &v) in self.mean_vec.iter_mut().zip(deq.iter()) {
                *m += v / n_f;
            }
            all_vecs.push(ch.embedding.clone());
            self.sign_bits.push(ch.embedding.sign_bits());

            let lower = ch.text.to_ascii_lowercase();
            // Count term frequencies from pre-lowercased text for true BM25+
            let mut tf_map: HashMap<String, u16> = HashMap::new();
            let mut tok_count = 0u32;
            for tok in tokenize(&lower) {
                if tok.len() <= 1 || is_stopword(&tok) {
                    continue;
                }
                let st = stem(&tok);
                let cnt = tf_map.entry(st).or_insert(0);
                *cnt = cnt.saturating_add(1);
                tok_count += 1;
            }
            // Ensure filename/metadata stems present in `ch.stems` are also posted
            for s in &ch.stems {
                tf_map.entry(s.clone()).or_insert(1);
            }
            let clen = tok_count.max(ch.stems.len() as u32).min(u16::MAX as u32) as u16;
            self.chunk_lens.push(clen);
            total_len += clen as u64;

            for (st, tf) in tf_map {
                *self.doc_freq.entry(st.clone()).or_insert(0) += 1;
                self.term_postings.entry(st).or_default().push((cid, tf));
            }
            for &cl in &ch.clusters {
                self.cluster_postings.entry(cl).or_default().push(cid);
            }

            // Inverted postings for PatchNet attributes (`attrs[a] >= 110`)
            if !ch.regions.is_empty() {
                let mut attr_mask = [false; PATCH_ATTRS];
                for reg in &ch.regions {
                    for (a, &val) in reg.attrs.iter().enumerate() {
                        if val >= ATTR_POSTING_THRESHOLD {
                            attr_mask[a] = true;
                        }
                    }
                }
                for (a, present) in attr_mask.into_iter().enumerate() {
                    if present {
                        self.attr_postings[a].push(cid);
                    }
                }
            }

            // Inverted postings for TinyDet object classes
            let mut cls_mask = [false; DETECT_CLASSES];
            for o in &ch.objects {
                let c = o.class_id as usize;
                if c < DETECT_CLASSES {
                    cls_mask[c] = true;
                }
            }
            for (c, present) in cls_mask.into_iter().enumerate() {
                if present {
                    self.class_postings[c].push(cid);
                }
            }

            self.lower_texts.push(lower);
        }

        self.avg_chunk_len = ((total_len as f32) / n_f).max(1.0);
        self.hnsw.rebuild(&all_vecs);

        // Online NPMI semantic co-occurrence graph across textual chunks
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
        let total_docs = n.max(2) as f32;
        let mut temp_adj: HashMap<String, Vec<(String, f32)>> = HashMap::new();
        for ((a, b), cnt) in pair_counts {
            if cnt < 2 {
                continue;
            }
            let df_a = *self.doc_freq.get(&a).unwrap_or(&1) as f32;
            let df_b = *self.doc_freq.get(&b).unwrap_or(&1) as f32;
            let pmi = ((cnt as f32 * total_docs) / (df_a * df_b)).ln();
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

    /// Flat individually clickable multi-match hybrid search (RRF k=60 + Multi-Region
    /// MaxSim + BM25+ + 256-bit POPCNT + HNSW ANN).
    pub fn search_matches(
        &self,
        query: &str,
        encoder: &AskMeEncoder,
        modality_filter: Option<Modality>,
        limit: usize,
    ) -> SearchResponse {
        let t0 = Instant::now();
        let file_cap = limit.clamp(12, 32);
        let (file_results, modality_counts, total_files_matched) =
            self.search_internal_with_counts(query, encoder, modality_filter, file_cap);
        let mut matches = Vec::with_capacity(limit.min(128));

        for r in file_results {
            let total_hits_in_file = r.hits.len();
            let file_match_times: Vec<f32> = r.hits.iter().map(|h| h.start_sec).collect();
            for (hit_idx, hit) in r.hits.into_iter().enumerate() {
                matches.push(SearchMatch {
                    file_id: r.file_id,
                    display_name: r.display_name.clone(),
                    source_path: r.source_path.clone(),
                    archive_member: r.archive_member.clone(),
                    modality: r.modality,
                    duration_sec: r.duration_sec,
                    waveform: r.waveform.clone(),
                    tracks: r.tracks.clone(),
                    score: hit.score,
                    hit,
                    hit_index_in_file: hit_idx,
                    total_hits_in_file,
                    file_match_times: file_match_times.clone(),
                    timeline_heat: r.timeline_heat.clone(),
                });
            }
        }

        // Order strongest matches first while preserving deterministic tie-breaking.
        matches.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.file_id.cmp(&b.file_id))
                .then_with(|| a.hit_index_in_file.cmp(&b.hit_index_in_file))
        });
        matches.truncate(limit);

        SearchResponse {
            matches,
            modality_counts,
            total_files_matched,
            elapsed_us: t0.elapsed().as_micros() as u64,
        }
    }

    /// Searches the entire multimodal index with two-stage hybrid retrieval,
    /// Multi-Region MaxSim, and Reciprocal Rank Fusion (RRF, k=60), returning
    /// file-level results with all distinct section/timestamp/region hits.
    pub fn search(
        &self,
        query: &str,
        encoder: &AskMeEncoder,
        modality_filter: Option<Modality>,
        limit: usize,
    ) -> Vec<FileSearchResult> {
        self.search_internal_with_counts(query, encoder, modality_filter, limit)
            .0
    }

    fn search_internal_with_counts(
        &self,
        query: &str,
        encoder: &AskMeEncoder,
        modality_filter: Option<Modality>,
        limit: usize,
    ) -> (Vec<FileSearchResult>, [usize; 6], usize) {
        let trimmed = query.trim();
        if self.files.is_empty() {
            return (Vec::new(), [0; 6], 0);
        }
        if trimmed.is_empty() {
            let mut counts = [0usize; 6];
            for f in &self.files {
                counts[f.modality as usize] += 1;
            }
            let browsed = self.browse_all(modality_filter, limit);
            let total = browsed.len();
            return (browsed, counts, total);
        }

        let q = encoder.encode_query(trimmed);
        let patch_target = query_patch_target(&q.facets);

        // Expand query stems softly via corpus-learned NPMI neighbors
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

        // Precompute centered AND L2-renormalized query vector for isotropic cosine
        let mut q_centered = q.embedding;
        for (q_i, &m_i) in q_centered.iter_mut().zip(self.mean_vec.iter()) {
            *q_i -= 0.25 * m_i;
        }
        if l2_norm(&q_centered) > 1e-6 {
            l2_normalize_in_place(&mut q_centered);
        }

        let total_chunks = self.chunks.len().max(1) as f32;
        let query_i8 = Int8Vec::quantize(&q_centered);

        // Precompute class bitmask + object flag ONCE per query facet (zero String allocs in hot loop!)
        let facet_class_masks: Vec<u32> = q.facets.iter().map(facet_class_mask).collect();
        let facet_is_obj: Vec<bool> = q
            .facets
            .iter()
            .enumerate()
            .map(|(i, f)| {
                facet_class_masks[i] != 0
                    || is_color_facet(&f.stem)
                    || position_facet(&f.stem).is_some()
            })
            .collect();
        let has_obj_query = facet_is_obj.iter().any(|&b| b);
        let obj_facets: Vec<(usize, &QueryFacet)> = q
            .facets
            .iter()
            .enumerate()
            .filter(|&(i, f)| !f.negated && facet_is_obj[i])
            .collect();
        let positive_class_facets: Vec<&QueryFacet> = q
            .facets
            .iter()
            .enumerate()
            .filter(|&(i, f)| !f.negated && facet_class_masks[i] != 0)
            .map(|(_, f)| f)
            .collect();
        let positive_class_mask: u32 = q
            .facets
            .iter()
            .enumerate()
            .filter(|&(_, f)| !f.negated)
            .fold(0u32, |acc, (i, _)| acc | facet_class_masks[i]);

        // Stage 1: Fast Hybrid Candidate Generation (unfiltered modality so sieve counts are real)
        let candidates = self.gather_candidates(
            &q,
            &patch_target,
            &query_i8,
            &expanded_stems,
            positive_class_mask,
            None,
        );

        // Stage 2: Exact Calibrated Scoring + Multi-Region MaxSim + RRF (k=60)
        let mut lex_ranks: Vec<(usize, f32)> = Vec::with_capacity(candidates.len());
        let mut dense_ranks: Vec<(usize, f32)> = Vec::with_capacity(candidates.len());
        let mut region_ranks: Vec<(usize, f32)> = Vec::with_capacity(candidates.len());
        let mut raw_entries: Vec<(usize, f32, f32, f32, Vec<RegionScore>)> =
            Vec::with_capacity(candidates.len());

        let pure_visual_query = patch_target.active
            && q.facets
                .iter()
                .enumerate()
                .filter(|&(_, f)| !f.negated)
                .all(|(i, f)| f.has_perceptual || facet_is_obj[i]);

        for cid in candidates {
            let ch = &self.chunks[cid];
            let (base_score, bm25_raw, dense_raw, region_hits) = self.score_chunk(
                ch,
                &q,
                &q_centered,
                &patch_target,
                &expanded_stems,
                total_chunks,
                &facet_class_masks,
                &facet_is_obj,
                has_obj_query,
                &obj_facets,
                &positive_class_facets,
                positive_class_mask,
            );
            let best_reg = region_hits.first().map(|r| r.score).unwrap_or(0.0);
            lex_ranks.push((cid, bm25_raw));
            dense_ranks.push((cid, dense_raw));
            region_ranks.push((cid, best_reg));
            raw_entries.push((cid, base_score, bm25_raw, dense_raw, region_hits));
        }

        // Compute rank maps for RRF (k=60)
        let lex_rank_map = build_rank_map(&mut lex_ranks);
        let dense_rank_map = build_rank_map(&mut dense_ranks);
        let region_rank_map = build_rank_map(&mut region_ranks);

        let mut name_matches = NameMatches::new(self, &q);
        let n_cand = raw_entries.len().max(1);
        let rrf_max = 3.0 / (RRF_K + 1.0);
        let mut per_file_scores: HashMap<usize, Vec<(usize, f32, Vec<RegionScore>)>> = HashMap::new();

        for (cid, base_score, bm25_raw, _dense_raw, region_hits) in raw_entries {
            let ch = &self.chunks[cid];
            name_matches.consider(ch.file_id);
            let mut rrf = 0.0f32;
            if let Some(&r) = lex_rank_map.get(&cid) {
                if bm25_raw > 0.0 {
                    rrf += 1.0 / (RRF_K + (r + 1) as f32);
                }
            }
            if let Some(&r) = dense_rank_map.get(&cid) {
                rrf += 1.0 / (RRF_K + (r + 1) as f32);
            }
            let has_region_hit = !region_hits.is_empty();
            if has_region_hit {
                if let Some(&r) = region_rank_map.get(&cid) {
                    rrf += 1.0 / (RRF_K + (r + 1) as f32);
                }
            }
            let rrf_norm = if n_cand > 1 {
                (rrf / rrf_max).clamp(0.0, 1.0)
            } else {
                base_score
            };

            let final_score = if base_score < 0.08 && !has_region_hit {
                base_score
            } else {
                (0.86 * base_score + 0.14 * rrf_norm * base_score.max(0.25)).clamp(0.0, 1.0)
            };

            let floor = if pure_visual_query
                && bm25_raw <= 0.0
                && !has_region_hit
                && ch.objects.is_empty()
            {
                MIN_VISUAL_ONLY_SCORE
            } else {
                MIN_HIT_SCORE
            };
            if final_score < floor && !has_region_hit {
                // Photos, videos, and recordings score by what they show or sound like,
                // so one that only matches by name ends up here.
                name_matches.offer(ch.file_id, cid, final_score);
                continue;
            }
            per_file_scores
                .entry(ch.file_id)
                .or_default()
                .push((cid, final_score, region_hits));
        }

        // A media file found by name shows once, at its best moment, not at every second.
        for (file_id, (coverage, fallback)) in name_matches.into_found() {
            let score = 0.4 + 0.5 * coverage;
            let sections = per_file_scores.entry(file_id).or_default();
            match sections.iter_mut().max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0))) {
                Some(best) => best.1 = best.1.max(score),
                None => sections.extend(fallback.map(|(cid, _)| (cid, score, Vec::new()))),
            }
        }

        // Fast lightweight file ranking BEFORE constructing expensive SectionHits/text spans!
        type ScoredChunkList = Vec<(usize, f32, Vec<RegionScore>)>;
        let mut ranked_files: Vec<(usize, f32, ScoredChunkList)> =
            Vec::with_capacity(per_file_scores.len());
        for (file_id, mut scored_chunks) in per_file_scores {
            if scored_chunks.is_empty() || self.files.get(file_id).is_none() {
                continue;
            }
            let mut best = 0.0f32;
            for &(_, sc, ref regs) in &scored_chunks {
                best = best.max(sc);
                if let Some(r0) = regs.first() {
                    best = best.max((0.55 * sc + 0.45 * r0.score).max(r0.score * 0.90));
                }
            }
            let best = best.clamp(0.0, 1.0);
            if best >= MIN_HIT_SCORE {
                scored_chunks.sort_by(|a, b| b.1.total_cmp(&a.1));
                ranked_files.push((file_id, best, scored_chunks));
            }
        }

        ranked_files.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        if ranked_files.len() > 1 {
            let best = ranked_files[0].1;
            let cutoff = (best * 0.36).clamp(MIN_HIT_SCORE, 0.32);
            ranked_files.retain(|r| r.1 >= cutoff);
        }

        // Materialize exact post-cutoff, post-coalesce hit lists for every qualifying file
        // so Sieve-Filter modality counts ALWAYS match the displayed results 100%!
        type SelectedHitList = Vec<(usize, f32, Option<RegionScore>)>;
        type ExactFileEntry = (usize, f32, SelectedHitList, Vec<(usize, f32)>);
        let mut modality_counts = [0usize; 6];
        let mut exact_files: Vec<ExactFileEntry> = Vec::with_capacity(ranked_files.len());

        for (file_id, _est_score, scored_chunks) in ranked_files {
            let file = &self.files[file_id];
            let heat_pairs: Vec<(usize, f32)> = scored_chunks
                .iter()
                .map(|(cid, sc, _)| (*cid, *sc))
                .collect();

            let mut expanded_hits: Vec<(usize, f32, Option<RegionScore>)> = Vec::new();
            for (cid, sc, reg_hits) in scored_chunks {
                if !reg_hits.is_empty() {
                    for reg in reg_hits {
                        let reg_sc = (0.55 * sc + 0.45 * reg.score)
                            .max(reg.score * 0.90)
                            .clamp(0.0, 1.0);
                        if reg_sc >= MIN_HIT_SCORE {
                            expanded_hits.push((cid, reg_sc, Some(reg)));
                        }
                    }
                } else if sc >= MIN_HIT_SCORE {
                    expanded_hits.push((cid, sc, None));
                }
            }
            expanded_hits.sort_by(|a, b| b.1.total_cmp(&a.1));
            if let Some(&(_, top_hit_sc, _)) = expanded_hits.first() {
                let hit_cutoff = (top_hit_sc * 0.48).max(MIN_HIT_SCORE);
                expanded_hits.retain(|&(_, sc, _)| sc >= hit_cutoff);
            }

            let selected = coalesce_distinct_hits(
                &self.chunks,
                expanded_hits,
                file.modality,
                MAX_HITS_PER_FILE,
            );
            if selected.is_empty() {
                continue;
            }
            modality_counts[file.modality as usize] += selected.len();

            if modality_filter.is_none_or(|mf| file.modality == mf) {
                let file_score = selected[0].1.clamp(0.0, 1.0);
                exact_files.push((file_id, file_score, selected, heat_pairs));
            }
        }

        exact_files.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let total_files_matched = exact_files.len();
        exact_files.truncate(limit);

        let mut results = Vec::with_capacity(exact_files.len());
        for (file_id, file_score, selected, heat_pairs) in exact_files {
            let file = &self.files[file_id];
            let timeline_heat = if matches!(file.modality, Modality::Audio | Modality::Video) {
                build_timeline_heatmap(&self.chunks, &heat_pairs, file.duration_sec, 96)
            } else {
                Vec::new()
            };

            let hits: Vec<SectionHit> = selected
                .into_iter()
                .map(|(cid, sc, reg_opt)| build_section_hit(&self.chunks[cid], sc, &q, reg_opt))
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

        (results, modality_counts, total_files_matched)
    }

    /// Stage 1 candidate generation: exact scan for `<= 512` chunks, otherwise
    /// union of BM25+ inverted index top-120, PatchNet/TinyDet postings (up to 120),
    /// 256-bit POPCNT Hamming top-128, and HNSW ANN top-96.
    fn gather_candidates(
        &self,
        q: &QueryEncoding,
        patch_target: &PatchQueryTarget,
        query_i8: &Int8Vec,
        expanded_stems: &HashMap<String, f32>,
        positive_class_mask: u32,
        modality_filter: Option<Modality>,
    ) -> Vec<usize> {
        let n = self.chunks.len();
        if n <= 512 {
            return (0..n)
                .filter(|&cid| modality_filter.is_none_or(|mf| self.chunks[cid].modality == mf))
                .collect();
        }

        let mut seen = vec![0u8; n];
        let mut out = Vec::with_capacity(384);
        let mut push_cand = |cid: usize| {
            if cid < n && seen[cid] == 0 {
                seen[cid] = 1;
                out.push(cid);
            }
        };
        let total_f = n as f32;

        // (a) Inverted index BM25+ top-120 candidates (using fast flat array / small vec)
        let mut bm25_acc: HashMap<usize, f32> = HashMap::with_capacity(256);
        for facet in &q.facets {
            if facet.negated {
                continue;
            }
            if let Some(postings) = self.term_postings.get(&facet.stem) {
                let df = postings.len() as f32;
                let idf = (((total_f + 1.0) / (df + 0.5)).ln() + 1.0).max(0.2);
                for &(cid, tf) in postings {
                    if modality_filter.is_some_and(|mf| self.chunks[cid].modality != mf) {
                        continue;
                    }
                    let dl = self.chunk_lens.get(cid).copied().unwrap_or(1) as f32;
                    let tf_f = tf as f32;
                    let k1 = 1.2f32;
                    let b = 0.75f32;
                    let norm = tf_f + k1 * (1.0 - b + b * (dl / self.avg_chunk_len));
                    let bm = idf * ((tf_f * (k1 + 1.0)) / norm + 0.5);
                    *bm25_acc.entry(cid).or_insert(0.0) += bm * facet.weight;
                }
            }
            if let Some(fcl) = facet.cluster {
                if let Some(postings) = self.cluster_postings.get(&fcl) {
                    for &cid in postings.iter().take(256) {
                        if modality_filter.is_some_and(|mf| self.chunks[cid].modality != mf) {
                            continue;
                        }
                        *bm25_acc.entry(cid).or_insert(0.0) += 0.65 * facet.weight;
                    }
                }
            }
        }
        for (st, &w) in expanded_stems {
            if let Some(postings) = self.term_postings.get(st) {
                for &(cid, _) in postings.iter().take(48) {
                    if modality_filter.is_some_and(|mf| self.chunks[cid].modality != mf) {
                        continue;
                    }
                    *bm25_acc.entry(cid).or_insert(0.0) += 0.35 * w;
                }
            }
        }
        let mut bm25_vec: Vec<(usize, f32)> = bm25_acc.into_iter().collect();
        if bm25_vec.len() > 80 {
            bm25_vec.select_nth_unstable_by(80, |a, b| b.1.total_cmp(&a.1));
            bm25_vec.truncate(80);
        }
        for (cid, _) in bm25_vec {
            push_cand(cid);
        }

        // (b) PatchNet attribute + TinyDet class postings (up to 80)
        let mut attr_hits: HashMap<usize, f32> = HashMap::with_capacity(128);
        if patch_target.active {
            for &(attr_idx, w) in &patch_target.positive_attr_indices {
                if attr_idx < PATCH_ATTRS {
                    for &cid in &self.attr_postings[attr_idx] {
                        if modality_filter.is_some_and(|mf| self.chunks[cid].modality != mf) {
                            continue;
                        }
                        *attr_hits.entry(cid).or_insert(0.0) += w;
                    }
                }
            }
        }
        if positive_class_mask != 0 {
            for cls_id in 0..DETECT_CLASSES {
                if (positive_class_mask & (1u32 << cls_id)) != 0 {
                    for &cid in &self.class_postings[cls_id] {
                        if modality_filter.is_some_and(|mf| self.chunks[cid].modality != mf) {
                            continue;
                        }
                        *attr_hits.entry(cid).or_insert(0.0) += 1.2;
                    }
                }
            }
        }
        let mut attr_vec: Vec<(usize, f32)> = attr_hits.into_iter().collect();
        if attr_vec.len() > 80 {
            attr_vec.select_nth_unstable_by(80, |a, b| b.1.total_cmp(&a.1));
            attr_vec.truncate(80);
        }
        for (cid, _) in attr_vec {
            push_cand(cid);
        }

        // (c) 256-bit POPCNT Hamming coarse top-96 + HNSW ANN top-48
        for (cid, _) in self.hnsw.hamming_topk(&query_i8.sign_bits(), 96) {
            if modality_filter.is_none_or(|mf| self.chunks[cid].modality == mf) {
                push_cand(cid);
            }
        }
        for (cid, _) in self.hnsw.search(query_i8, 48, HNSW_EF_SEARCH) {
            if modality_filter.is_none_or(|mf| self.chunks[cid].modality == mf) {
                push_cand(cid);
            }
        }

        out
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
                regions: first_ch.regions.clone(),
                visual_ref: first_ch.visual_ref.clone(),
                matched_bbox: None,
                region_label: None,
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

    /// Core multimodal scoring returning `(calibrated_score, bm25_raw, dense_sim, region_hits)`.
    #[allow(clippy::too_many_arguments)]
    fn score_chunk(
        &self,
        ch: &IndexedChunk,
        q: &QueryEncoding,
        q_centered: &[f32; EMBED_DIM],
        patch_target: &PatchQueryTarget,
        expanded_stems: &HashMap<String, f32>,
        total_chunks: f32,
        facet_class_masks: &[u32],
        facet_is_obj: &[bool],
        has_obj_query: bool,
        obj_facets: &[(usize, &QueryFacet)],
        positive_class_facets: &[&QueryFacet],
        positive_class_mask: u32,
    ) -> (f32, f32, f32, Vec<RegionScore>) {
        let ch_p = ch.embedding.perceptual();
        let cos_full = ch.embedding.dot_f32(q_centered).clamp(-1.0, 1.0);
        let cos_struct = ch
            .embedding
            .dot_subspace(&q.embedding, STRUCTURAL_OFFSET, STRUCTURAL_DIM);
        let cos_cross = ch
            .embedding
            .dot_subspace(&q.embedding, CROSS_OFFSET, CROSS_DIM);
        let is_visual_doc_chunk = ch.modality == Modality::Document && ch.visual_ref.is_some();
        let effective_mod = if is_visual_doc_chunk {
            Modality::Image
        } else {
            ch.modality
        };
        let cos_p = modality_weighted_perceptual_sim(&ch_p, &q.perceptual, effective_mod);

        if q.facets.is_empty() {
            let s = ((cos_full + 1.0) * 0.5).clamp(0.0, 1.0);
            return (s, 0.0, cos_full, Vec::new());
        }

        let mut weighted_sum = 0.0f32;
        let mut weight_total = 0.0f32;
        let mut log_conj = 0.0f32;
        let mut conj_weight_sum = 0.0f32;
        let mut bm25_acc = 0.0f32;
        let mut negation_penalty = 0.0f32;

        // Zero-allocation lookup into pre-lowercased text cache!
        let lower_text = if effective_mod.is_textual() {
            self.lower_texts.get(ch.id).map(String::as_str)
        } else {
            None
        };
        let bound_score = if effective_mod.is_textual() {
            0.0
        } else {
            bound_object_score_fast(ch, obj_facets, facet_class_masks)
        };

        // Multi-Region MaxSim Late Interaction across every localized VisualRegion!
        let region_hits = if !ch.regions.is_empty() && (patch_target.active || has_obj_query) {
            score_and_nms_regions(&ch.regions, patch_target, positive_class_facets)
        } else {
            Vec::new()
        };
        let best_region_score = region_hits.first().map(|r| r.score).unwrap_or(0.0);

        let dl = self.chunk_lens.get(ch.id).copied().unwrap_or(1) as f32;
        let k1 = 1.2f32;
        let b = 0.75f32;

        for (fi, facet) in q.facets.iter().enumerate() {
            let f_is_obj = facet_is_obj[fi];
            let f_cls_mask = facet_class_masks[fi];
            let df = *self.doc_freq.get(&facet.stem).unwrap_or(&0) as f32;
            let idf = (((total_chunks + 1.0) / (df + 0.5)).ln() + 0.35).clamp(0.4, 3.0);

            if effective_mod.is_textual() {
                let mut lex = 0.0f32;
                let mut tf = 0.0f32;
                if ch.stems.iter().any(|s| s == &facet.stem) {
                    lex = 1.0;
                    tf = 1.0;
                    if let Some(lt) = lower_text {
                        let hits = lt.matches(&facet.term).count();
                        if hits > 1 {
                            tf = (hits as f32).min(12.0);
                        }
                    }
                } else if let Some(fcl) = facet.cluster {
                    if ch.clusters.contains(&fcl) {
                        lex = 0.86;
                        tf = 0.85;
                    }
                }
                if lex < 0.75 {
                    if let Some(lt) = lower_text {
                        if lt.contains(&facet.term) {
                            lex = lex.max(0.92);
                            tf = tf.max(1.0);
                        }
                    }
                }
                if lex == 0.0 {
                    for s in &ch.stems {
                        if let Some(&w) = expanded_stems.get(s) {
                            lex = lex.max(w);
                            tf = tf.max(w * 0.7);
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
                if tf > 0.0 {
                    let norm = tf + k1 * (1.0 - b + b * (dl / self.avg_chunk_len));
                    bm25_acc += idf * ((tf * (k1 + 1.0)) / norm) * facet.weight * lex;
                }
            } else {
                let obs = facet_observability(facet, effective_mod);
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
                    positive_axis_match(&ch_p, &facet.perceptual, effective_mod)
                } else {
                    0.0
                };
                let obj_f = if f_is_obj {
                    object_facet_score_fast(ch, facet, f_cls_mask)
                } else {
                    0.0
                };

                if facet.negated {
                    if f_is_obj {
                        let negated_obj_hit = ch.objects.iter().any(|o| {
                            let this_ok =
                                object_facet_satisfied_fast(o, facet, f_cls_mask).unwrap_or(false);
                            if !this_ok {
                                return false;
                            }
                            if positive_class_mask == 0 {
                                true
                            } else {
                                o.class_id < 32
                                    && (positive_class_mask & (1u32 << o.class_id)) != 0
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

                let f_score = if f_is_obj {
                    let fallback = (perc * 0.45 + meta_lex * 0.35).clamp(0.0, 1.0);
                    if ch.objects.is_empty() {
                        fallback.max(best_region_score * 0.65)
                    } else if obj_f > 0.0 {
                        obj_f.max(fallback * 0.75)
                    } else {
                        fallback * 0.85
                    }
                } else {
                    (perc + meta_lex * (1.0 - perc * 0.65))
                        .max(best_region_score * if patch_target.active { 0.88 } else { 0.0 })
                        .clamp(0.0, 1.0)
                };
                let eff_w = facet.weight
                    * if facet.has_perceptual {
                        obs.max(0.08)
                    } else {
                        0.85
                    };
                weighted_sum += eff_w * f_score;
                weight_total += eff_w;
                log_conj += eff_w * (0.04 + f_score).ln();
                conj_weight_sum += eff_w;
                if meta_lex > 0.0 {
                    bm25_acc += meta_lex * idf * facet.weight;
                }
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

        let soft_and = 0.42 * mean_facet + 0.58 * geom_facet;

        let combined = if effective_mod.is_textual() {
            let bm25_norm = (bm25_acc / (q.facets.len().max(1) as f32 * 2.0)).clamp(0.0, 1.0);
            let neural_sim = (cos_full.max(0.0) * 0.45
                + cos_struct.max(0.0) * 0.35
                + cos_cross.max(0.0) * 0.20)
                .clamp(0.0, 1.0);
            0.52 * soft_and + 0.26 * bm25_norm + 0.22 * neural_sim
        } else {
            let neural_cross = (cos_p.max(0.0) * 0.55
                + (cos_cross.max(0.0) * 1.9).clamp(0.0, 1.0) * 0.30
                + cos_full.max(0.0) * 0.15)
                .clamp(0.0, 1.0);
            let coverage_scale = if q.facets.iter().any(|f| f.has_perceptual)
                || (has_obj_query && !ch.objects.is_empty())
                || best_region_score >= MIN_REGION_MATCH_SCORE
            {
                1.0
            } else {
                0.35
            };
            let bound_mult = if has_obj_query && !obj_facets.is_empty() && !ch.objects.is_empty() {
                0.45 + 0.55 * bound_score
            } else {
                1.0
            };
            let base = (0.62 * soft_and + 0.38 * neural_cross) * coverage_scale * bound_mult;
            if best_region_score >= MIN_REGION_MATCH_SCORE {
                base.max(0.55 * best_region_score + 0.45 * base)
            } else {
                base
            }
        };

        let score = (combined - negation_penalty).clamp(0.0, 1.0);
        (score, bm25_acc, cos_full, region_hits)
    }
}

fn build_rank_map(items: &mut [(usize, f32)]) -> HashMap<usize, usize> {
    items.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut map = HashMap::with_capacity(items.len());
    for (rank, &(cid, _)) in items.iter().enumerate() {
        map.insert(cid, rank);
    }
    map
}

/// Media files whose name contains the query's words. Text files need no such help:
/// their names are already part of what every section is searched by.
struct NameMatches<'a> {
    index: &'a AskMeIndex,
    query: &'a QueryEncoding,
    /// Per file: share of the query found in its name, and its best otherwise
    /// discarded section.
    files: BTreeMap<usize, (f32, Option<(usize, f32)>)>,
}

impl<'a> NameMatches<'a> {
    fn new(index: &'a AskMeIndex, query: &'a QueryEncoding) -> Self {
        Self {
            index,
            query,
            files: BTreeMap::new(),
        }
    }

    /// Checks the name of a candidate's file, once per file.
    fn consider(&mut self, file_id: usize) {
        let (index, query) = (self.index, self.query);
        self.files
            .entry(file_id)
            .or_insert_with(|| (name_coverage(&index.files[file_id], query), None));
    }

    /// Remembers a section that did not qualify by itself, in case the name does.
    fn offer(&mut self, file_id: usize, cid: usize, score: f32) {
        if let Some((_, best)) = self.files.get_mut(&file_id) {
            if best.is_none_or(|(_, s)| score > s) {
                *best = Some((cid, score));
            }
        }
    }

    fn into_found(self) -> impl Iterator<Item = (usize, (f32, Option<(usize, f32)>))> {
        self.files.into_iter().filter(|(_, (coverage, _))| *coverage >= MIN_NAME_COVERAGE)
    }
}

fn name_coverage(file: &FileEntry, q: &QueryEncoding) -> f32 {
    if file.modality.is_textual() {
        return 0.0;
    }
    let name: HashSet<String> = tokenize(&file.display_name).iter().map(|t| stem(t)).collect();
    let (mut found, mut total) = (0.0f32, 0.0f32);
    for facet in &q.facets {
        let in_name = name.contains(&facet.stem);
        if facet.negated {
            if in_name {
                return 0.0;
            }
            continue;
        }
        total += facet.weight;
        if in_name {
            found += facet.weight;
        }
    }
    if total > 0.0 {
        found / total
    } else {
        0.0
    }
}

/// Scores every [`VisualRegion`] in a chunk against [`PatchQueryTarget`] and class
/// facets using conjunctive (arithmetic + geometric) MaxSim so e.g. `"tinfoil icon"`
/// requires BOTH foil/metallic AND icon/graphic attributes on the SAME region, then
/// applies NMS deduplication so multiple distinct icons each emit separately.
fn score_and_nms_regions(
    regions: &[VisualRegion],
    patch_target: &PatchQueryTarget,
    class_facets: &[&QueryFacet],
) -> Vec<RegionScore> {
    let has_attrs = !patch_target.positive_attr_indices.is_empty();
    let has_color = patch_target.color_hint.is_some();
    let has_pos = patch_target.position_hint.is_some();
    let has_class = !class_facets.is_empty();
    if !has_attrs && !has_color && !has_pos && !has_class {
        return Vec::new();
    }

    let mut scored: Vec<RegionScore> = Vec::new();
    for reg in regions {
        let mut w_sum = 0.0f32;
        let mut w_tot = 0.0f32;
        let mut log_conj = 0.0f32;
        let mut reasons: Vec<String> = Vec::new();

        for &(attr_idx, w) in &patch_target.positive_attr_indices {
            if attr_idx >= PATCH_ATTRS {
                continue;
            }
            let val = (reg.attrs[attr_idx] as f32) / 255.0;
            w_sum += w * val;
            w_tot += w;
            log_conj += w * (0.04 + val).ln();
            if val >= 0.42 && reasons.len() < 3 {
                reasons.push(patch_attr_label(attr_idx).replace('_', " "));
            }
        }

        if let Some(want_color) = patch_target.color_hint {
            let match_v = if reg.color == want_color {
                if reasons.len() < 4 {
                    reasons.push(color_name(want_color).to_string());
                }
                1.0
            } else if reg.color == 255 {
                0.25
            } else {
                0.05
            };
            let w = 0.70;
            w_sum += w * match_v;
            w_tot += w;
            log_conj += w * (0.04 + match_v).ln();
        }

        if let Some(want_pos) = patch_target.position_hint {
            let match_v = if reg.position == want_pos {
                if reasons.len() < 4 {
                    reasons.push(position_bucket_name(want_pos).to_string());
                }
                1.0
            } else if same_row_or_col(reg.position, want_pos) {
                0.45
            } else {
                0.08
            };
            let w = 0.55;
            w_sum += w * match_v;
            w_tot += w;
            log_conj += w * (0.04 + match_v).ln();
        }

        if has_class {
            let cls_hit = reg.class_id < 20
                && class_facets
                    .iter()
                    .any(|f| class_id_matches_facet(reg.class_id, f));
            let match_v = if cls_hit {
                if reasons.len() < 4 {
                    reasons.push(class_name(reg.class_id).to_string());
                }
                1.0
            } else {
                0.04
            };
            let w = 1.0;
            w_sum += w * match_v;
            w_tot += w;
            log_conj += w * (0.04 + match_v).ln();
        }

        if w_tot <= 1e-5 {
            continue;
        }
        let arith = (w_sum / w_tot).clamp(0.0, 1.0);
        let geom = ((log_conj / w_tot).exp() - 0.04).clamp(0.0, 1.0);
        let conf = 0.85 + 0.15 * ((reg.confidence as f32) / 255.0);
        let final_s = ((0.42 * arith + 0.58 * geom) * conf).clamp(0.0, 1.0);
        if final_s >= MIN_REGION_MATCH_SCORE {
            scored.push(RegionScore {
                bbox: reg.bbox,
                score: final_s,
                label: reg.label.clone(),
                reasons,
            });
        }
    }

    scored.sort_by(|a, b| b.score.total_cmp(&a.score));

    // NMS deduplication (keep distinct non-overlapping regions so multiple icons emit separately!)
    let mut kept: Vec<RegionScore> = Vec::new();
    for cand in scored {
        if kept.iter().any(|k| {
            iou_xyxy(k.bbox, cand.bbox) > 0.15
                || box_containment(k.bbox, cand.bbox) > 0.35
                || centers_too_close(k.bbox, cand.bbox)
        }) {
            continue;
        }
        kept.push(cand);
        if kept.len() >= 6 {
            break;
        }
    }
    kept
}

fn centers_too_close(a: [f32; 4], b: [f32; 4]) -> bool {
    let acx = 0.5 * (a[0] + a[2]);
    let acy = 0.5 * (a[1] + a[3]);
    let bcx = 0.5 * (b[0] + b[2]);
    let bcy = 0.5 * (b[1] + b[3]);
    let aw = (a[2] - a[0]).max(0.05);
    let ah = (a[3] - a[1]).max(0.05);
    let bw = (b[2] - b[0]).max(0.05);
    let bh = (b[3] - b[1]).max(0.05);
    let rx = 0.55 * (aw + bw);
    let ry = 0.55 * (ah + bh);
    (acx - bcx).abs() < rx && (acy - bcy).abs() < ry
}

fn box_containment(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let aa = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let ba = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let min_a = aa.min(ba);
    if min_a <= 1e-6 {
        0.0
    } else {
        inter / min_a
    }
}

fn position_bucket_name(bucket: u8) -> &'static str {
    match bucket {
        0 => "top-left",
        1 => "top",
        2 => "top-right",
        3 => "left",
        4 => "center",
        5 => "right",
        6 => "bottom-left",
        7 => "bottom",
        8 => "bottom-right",
        _ => "center",
    }
}

fn same_row_or_col(a: u8, b: u8) -> bool {
    if a > 8 || b > 8 {
        return false;
    }
    (a / 3) == (b / 3) || (a % 3) == (b % 3)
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
            let rel = ((*h - median_h * 0.85) / span).clamp(0.0, 1.0);
            *h = rel.powf(2.0);
        }
    }
    heat
}

/// Coalesces hits: for temporal media (Audio/Video), merge within `2.0s` ONLY when
/// the matched region overlaps spatially (`IoU > 0.30`) or neither hit has a bbox.
/// Different icons/regions or reappearances emit SEPARATE clickable hits!
fn coalesce_distinct_hits(
    all_chunks: &[IndexedChunk],
    sorted_hits: Vec<(usize, f32, Option<RegionScore>)>,
    modality: Modality,
    max_hits: usize,
) -> Vec<(usize, f32, Option<RegionScore>)> {
    let mut out: Vec<(usize, f32, Option<RegionScore>)> = Vec::new();
    let is_temporal = matches!(modality, Modality::Audio | Modality::Video);

    for (cid, sc, reg_opt) in sorted_hits {
        if is_temporal {
            let t = all_chunks[cid].start_sec;
            let too_close = out.iter().any(|(prev_id, _, prev_reg)| {
                if (all_chunks[*prev_id].start_sec - t).abs() >= 2.0 {
                    return false;
                }
                match (prev_reg, &reg_opt) {
                    (Some(a), Some(b)) => iou_xyxy(a.bbox, b.bbox) > 0.30,
                    _ => true,
                }
            });
            if too_close {
                continue;
            }
        }
        out.push((cid, sc, reg_opt));
        if out.len() >= max_hits {
            break;
        }
    }
    out
}

fn is_color_facet(stem_s: &str) -> bool {
    matches!(
        stem_s,
        "red" | "orange" | "yellow" | "green" | "blue" | "purple" | "pink" | "white"
            | "black" | "gray" | "grey" | "brown"
    )
}

fn position_facet(stem_s: &str) -> Option<(u8, u8)> {
    // Returns (axis, bucket): axis 0 = horizontal, 1 = vertical, 2 = exact 3x3 bucket.
    match stem_s {
        "left" => Some((0, 0)),
        "right" => Some((0, 2)),
        "center" | "centre" | "middle" => Some((0, 1)),
        "top" | "upper" => Some((1, 0)),
        "bottom" | "lower" => Some((1, 2)),
        "topleft" => Some((2, 0)),
        "topright" => Some((2, 2)),
        "bottomleft" => Some((2, 6)),
        "bottomright" => Some((2, 8)),
        _ => None,
    }
}

fn class_aliases(class_id: u8) -> &'static [&'static str] {
    match class_id {
        0 => &["human", "man", "woman", "people", "child", "kid"],
        1 => &["bike", "cycle"],
        2 => &["auto", "automobile", "sedan", "vehicle"],
        3 => &["motorbike", "scooter"],
        4 => &["coach"],
        5 => &["lorry", "pickup"],
        14 => &["plant", "houseplant"],
        15 => &["television", "monitor", "screen"],
        16 => &["notebook", "macbook"],
        17 => &["phone", "smartphone", "mobile", "cellphone"],
        _ => &[],
    }
}

fn class_id_matches_facet(class_id: u8, f: &QueryFacet) -> bool {
    let Some(&name) = DETECT_CLASS_NAMES.get(class_id as usize) else {
        return false;
    };
    if name == f.term || name == f.stem {
        return true;
    }
    if name
        .split_whitespace()
        .any(|w| w == f.term || stem(w) == f.stem)
    {
        return true;
    }
    class_aliases(class_id)
        .iter()
        .any(|&a| a == f.term || stem(a) == f.stem)
}

fn facet_class_mask(f: &QueryFacet) -> u32 {
    let mut mask = 0u32;
    for cid in 0..DETECT_CLASSES as u8 {
        if class_id_matches_facet(cid, f) {
            mask |= 1u32 << cid;
        }
    }
    mask
}

#[cfg(test)]
fn is_class_facet(f: &QueryFacet) -> bool {
    facet_class_mask(f) != 0
}

fn object_facet_satisfied_fast(obj: &DetectedObject, f: &QueryFacet, cls_mask: u32) -> Option<bool> {
    if is_color_facet(&f.stem) {
        let cn = color_name(obj.color);
        let want = if f.stem == "grey" { "gray" } else { f.stem.as_str() };
        return Some(obj.color != 255 && cn == want);
    }
    if let Some((axis, bucket)) = position_facet(&f.stem) {
        let cx = (obj.bbox[0] + obj.bbox[2]) * 0.5;
        let cy = (obj.bbox[1] + obj.bbox[3]) * 0.5;
        let sat = match axis {
            0 => crate::objects::horizontal_position([cx, 0.0, cx, 0.0]) == bucket,
            1 => crate::objects::vertical_position([0.0, cy, 0.0, cy]) == bucket,
            _ => crate::objects::position_bucket(obj.bbox) == bucket,
        };
        return Some(sat);
    }
    if cls_mask != 0 {
        return Some(obj.class_id < 32 && (cls_mask & (1u32 << obj.class_id)) != 0);
    }
    None
}

fn object_facet_score_fast(ch: &IndexedChunk, f: &QueryFacet, cls_mask: u32) -> f32 {
    for o in &ch.objects {
        if let Some(true) = object_facet_satisfied_fast(o, f, cls_mask) {
            return 1.0;
        }
    }
    0.0
}

fn bound_object_score_fast(
    ch: &IndexedChunk,
    obj_facets: &[(usize, &QueryFacet)],
    facet_class_masks: &[u32],
) -> f32 {
    if obj_facets.is_empty() || ch.objects.is_empty() {
        return 0.0;
    }
    let mut best = 0.0f32;
    let mut any_attr_match = false;
    for o in &ch.objects {
        let mut sum = 0.0f32;
        let mut log_sum = 0.0f32;
        for &(fi, f) in obj_facets {
            let sat = object_facet_satisfied_fast(o, f, facet_class_masks[fi]).unwrap_or(true);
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
        1.0
    }
}

fn build_section_hit(
    ch: &IndexedChunk,
    score: f32,
    q: &QueryEncoding,
    reg_opt: Option<RegionScore>,
) -> SectionHit {
    let ch_p = ch.embedding.perceptual();
    let mut reasons = explain_perceptual_match(&q.perceptual, &ch_p, 4);

    let (matched_bbox, region_label) = if let Some(reg) = reg_opt {
        for r in reg.reasons {
            if !reasons.contains(&r) && reasons.len() < 4 {
                reasons.push(r);
            }
        }
        (Some(reg.bbox), if reg.label.is_empty() { None } else { Some(reg.label) })
    } else {
        (None, None)
    };

    let is_visual = !ch.modality.is_textual() || ch.visual_ref.is_some();
    let span = if !is_visual {
        localize_text_match(&ch.text, &q.facets)
    } else {
        let summary_snippet = if let Some(ref lbl) = region_label {
            format!("Region: {lbl} · {} ({})", ch.location, reasons.join(" · "))
        } else if reasons.is_empty() {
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
        salient_box: matched_bbox.unwrap_or(ch.salient_box),
        objects: ch.objects.clone(),
        regions: ch.regions.clone(),
        visual_ref: ch.visual_ref.clone(),
        matched_bbox,
        region_label,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_class_facet_rejects_substring_false_positives() {
        let mk = |t: &str| QueryFacet {
            term: t.into(),
            stem: stem(t),
            cluster: None,
            perceptual: [0.0; PERCEPTUAL_DIM],
            has_perceptual: false,
            negated: false,
            weight: 1.0,
        };
        assert!(!is_class_facet(&mk("card")));
        assert!(!is_class_facet(&mk("in")));
        assert!(!is_class_facet(&mk("son")));
        assert!(is_class_facet(&mk("car")));
        assert!(is_class_facet(&mk("phone")));
        assert!(is_class_facet(&mk("plant")));
    }

    #[test]
    fn multi_region_maxsim_emits_separate_hits_for_distinct_foil_icons() {
        let mut attrs_foil_icon = [10u8; PATCH_ATTRS];
        attrs_foil_icon[0] = 240; // metallic_foil
        attrs_foil_icon[20] = 210; // crinkled_faceted
        attrs_foil_icon[10] = 235; // icon_emblem
        attrs_foil_icon[26] = 220; // high_contrast_graphic

        let mut attrs_plain_icon = [10u8; PATCH_ATTRS];
        attrs_plain_icon[10] = 235; // icon_emblem only (not foil!)
        attrs_plain_icon[26] = 200;

        let mut idx = AskMeIndex::new();
        idx.files.push(FileEntry {
            id: 0,
            display_name: "slide.pdf".into(),
            source_path: "/tmp/slide.pdf".into(),
            archive_member: None,
            modality: Modality::Document,
            file_size: 100,
            mtime: 1,
            content_hash: 1,
            duration_sec: 0.0,
            waveform: vec![],
            tracks: vec![],
        });
        idx.chunks.push(IndexedChunk {
            id: 0,
            file_id: 0,
            modality: Modality::Document,
            location: "Page 1 (Visual)".into(),
            text: "Visual: Page 1".into(),
            start_sec: 0.0,
            end_sec: 0.0,
            salient_box: [0.0; 4],
            objects: vec![],
            regions: vec![
                VisualRegion {
                    bbox: [0.05, 0.05, 0.22, 0.22],
                    attrs: attrs_foil_icon,
                    color: 8,
                    position: 0,
                    class_id: 255,
                    confidence: 230,
                    label: "metallic foil icon".into(),
                },
                VisualRegion {
                    bbox: [0.70, 0.05, 0.88, 0.22],
                    attrs: attrs_foil_icon,
                    color: 8,
                    position: 2,
                    class_id: 255,
                    confidence: 225,
                    label: "crinkled foil emblem".into(),
                },
                VisualRegion {
                    bbox: [0.40, 0.65, 0.58, 0.85],
                    attrs: attrs_plain_icon,
                    color: 0,
                    position: 7,
                    class_id: 255,
                    confidence: 210,
                    label: "red flat icon".into(),
                },
            ],
            visual_ref: Some("pdf_page:1".into()),
            embedding: Int8Vec {
                data: [0; EMBED_DIM],
                scale: 0.0,
            },
            stems: vec![],
            clusters: vec![],
        });
        idx.rebuild_online_stats();

        let encoder = AskMeEncoder::new();
        let resp = idx.search_matches("a tinfoil icon", &encoder, None, 10);
        assert!(
            resp.matches.len() >= 2,
            "two distinct foil icons must emit separate clickable matches, got {}",
            resp.matches.len()
        );
        assert_eq!(resp.matches[0].total_hits_in_file, resp.matches.len());
        let b0 = resp.matches[0].hit.matched_bbox.unwrap();
        let b1 = resp.matches[1].hit.matched_bbox.unwrap();
        assert!(iou_xyxy(b0, b1) < 0.1, "emitted bboxes must be distinct");
        assert!(resp.matches[0].score > 0.45);
    }
}
