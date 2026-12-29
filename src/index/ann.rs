//! Pure-Rust HNSW Graph Index & 256-bit POPCNT Hamming Coarse Scanner.
//!
//! Operates directly over [`Int8Vec`] using `Int8Vec::dot_i8` (dispatched to
//! AVX2/NEON integer dot-product kernels when available) and hardware-friendly
//! 256-bit sign-bit Hamming distance ([`crate::ml::simd::hamming_256`]).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::ml::simd::hamming_256;
use crate::ml::tensor::Int8Vec;

pub const HNSW_M: usize = 16;
pub const HNSW_M0: usize = 32;
pub const HNSW_EF_CONSTRUCTION: usize = 48;
pub const HNSW_EF_SEARCH: usize = 36;

#[derive(Clone, Debug)]
struct MinCand {
    dist: f32,
    id: usize,
}

impl PartialEq for MinCand {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.dist.to_bits() == other.dist.to_bits()
    }
}
impl Eq for MinCand {}
impl PartialOrd for MinCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MinCand {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed so BinaryHeap acts as a min-heap by distance.
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.id.cmp(&self.id))
    }
}

#[derive(Clone, Debug)]
struct MaxCand {
    dist: f32,
    id: usize,
}

impl PartialEq for MaxCand {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.dist.to_bits() == other.dist.to_bits()
    }
}
impl Eq for MaxCand {}
impl PartialOrd for MaxCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MaxCand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Reusable visited-set: bumping the epoch clears it in O(1) instead of O(nodes),
/// which otherwise dominates graph construction as the corpus grows.
struct Visited {
    stamps: Vec<u32>,
    epoch: u32,
}

impl Visited {
    fn new(n: usize) -> Self {
        Self {
            stamps: vec![0; n],
            epoch: 0,
        }
    }

    fn reset(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamps.fill(0);
            self.epoch = 1;
        }
    }

    /// Marks `id`, returning `true` the first time it is seen since `reset`.
    #[inline]
    fn insert(&mut self, id: usize) -> bool {
        match self.stamps.get_mut(id) {
            Some(s) if *s != self.epoch => {
                *s = self.epoch;
                true
            }
            _ => false,
        }
    }
}

/// Compact pure-Rust HNSW approximate nearest neighbor index over [`Int8Vec`].
#[derive(Clone, Debug, Default)]
pub struct HnswIndex {
    /// Stored quantized vectors (copied for cache-friendly random graph hops).
    vecs: Vec<Int8Vec>,
    /// Precomputed inverse L2 norms for exact cosine distance even on non-unit vectors.
    inv_norms: Vec<f32>,
    /// Contiguous 256-bit sign sketches for ultra-fast POPCNT coarse scans.
    pub sign_bits: Vec<[u64; 4]>,
    /// Per-node adjacency lists indexed by `layers[node][level]`, each neighbor stored
    /// with its distance so pruning a full list never recomputes dot products.
    layers: Vec<Vec<Vec<(u32, f32)>>>,
    /// Global entry point node id.
    entry: Option<usize>,
    /// Maximum layer index currently in the graph.
    max_level: usize,
}

impl HnswIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.vecs.clear();
        self.inv_norms.clear();
        self.sign_bits.clear();
        self.layers.clear();
        self.entry = None;
        self.max_level = 0;
    }

    pub fn len(&self) -> usize {
        self.vecs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vecs.is_empty()
    }

    /// Rebuilds the HNSW graph and contiguous 256-bit sign-bit table from `vecs`.
    pub fn rebuild(&mut self, vecs: &[Int8Vec]) {
        self.clear();
        if vecs.is_empty() {
            return;
        }
        let n = vecs.len();
        self.vecs = vecs.to_vec();
        self.inv_norms = vecs.iter().map(inv_norm_i8).collect();
        self.sign_bits = vecs.iter().map(Int8Vec::sign_bits).collect();

        // For small corpora (<= 512), skip graph construction overhead; callers
        // use exact SIMD scan while still keeping `sign_bits` populated.
        if n <= 512 {
            return;
        }

        let m_mult = 1.0 / (HNSW_M as f32).ln();
        self.layers.reserve(n);
        let mut visited = Visited::new(n);

        for id in 0..n {
            let level = deterministic_level(id, m_mult);
            let mut node_layers = vec![Vec::new(); level + 1];

            if let Some(ep) = self.entry {
                let mut cur_ep = ep;
                let q_inv = self.inv_norms[id];
                let mut cur_dist = cos_dist_i8(&self.vecs[id], q_inv, &self.vecs[cur_ep], self.inv_norms[cur_ep]);

                // 1. Greedy descent through upper layers above `level`.
                for l in (level + 1..=self.max_level).rev() {
                    let (next_ep, next_dist) =
                        self.greedy_search_layer(&self.vecs[id], q_inv, cur_ep, cur_dist, l);
                    cur_ep = next_ep;
                    cur_dist = next_dist;
                }

                // 2. Search & connect bidirectionally on layers `[0..=min(level, max_level)]`.
                let top_connect = level.min(self.max_level);
                let mut ep_list = vec![(cur_ep, cur_dist)];
                for l in (0..=top_connect).rev() {
                    let cap = if l == 0 { HNSW_M0 } else { HNSW_M };
                    let candidates = self.search_layer(
                        &self.vecs[id],
                        q_inv,
                        &ep_list,
                        HNSW_EF_CONSTRUCTION,
                        l,
                        &mut visited,
                    );
                    node_layers[l] = candidates
                        .iter()
                        .take(cap)
                        .map(|c| (c.id as u32, c.dist))
                        .collect();

                    for &(nb, dist) in &node_layers[l] {
                        if let Some(back) = self.layers[nb as usize].get_mut(l) {
                            back.push((id as u32, dist));
                            if back.len() > cap {
                                back.sort_by(|a, b| a.1.total_cmp(&b.1));
                                back.truncate(cap);
                            }
                        }
                    }

                    if !candidates.is_empty() {
                        ep_list = candidates.into_iter().take(4).map(|c| (c.id, c.dist)).collect();
                    }
                }

                self.layers.push(node_layers);
                if level > self.max_level {
                    self.max_level = level;
                    self.entry = Some(id);
                }
            } else {
                self.layers.push(node_layers);
                self.entry = Some(id);
                self.max_level = level;
            }
        }
    }

    /// Approximate k-NN search returning `(node_id, cosine_sim)` sorted descending by similarity.
    pub fn search(&self, query: &Int8Vec, top_k: usize, ef: usize) -> Vec<(usize, f32)> {
        if self.vecs.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let ef_eff = ef.max(top_k).max(1);
        let q_inv = inv_norm_i8(query);

        // If graph wasn't built (small index <= 512), fall back to exact linear scan.
        let Some(ep) = self.entry else {
            let mut all: Vec<(usize, f32)> = self
                .vecs
                .iter()
                .enumerate()
                .map(|(i, v)| (i, (1.0 - cos_dist_i8(query, q_inv, v, self.inv_norms[i])).clamp(-1.0, 1.0)))
                .collect();
            all.sort_by(|a, b| b.1.total_cmp(&a.1));
            all.truncate(top_k);
            return all;
        };

        let mut cur_ep = ep;
        let mut cur_dist = cos_dist_i8(query, q_inv, &self.vecs[cur_ep], self.inv_norms[cur_ep]);

        for l in (1..=self.max_level).rev() {
            let (next_ep, next_dist) = self.greedy_search_layer(query, q_inv, cur_ep, cur_dist, l);
            cur_ep = next_ep;
            cur_dist = next_dist;
        }

        let mut visited = Visited::new(self.vecs.len());
        let candidates =
            self.search_layer(query, q_inv, &[(cur_ep, cur_dist)], ef_eff, 0, &mut visited);
        candidates
            .into_iter()
            .take(top_k)
            .map(|c| (c.id, (1.0 - c.dist).clamp(-1.0, 1.0)))
            .collect()
    }

    /// Ultra-fast 256-bit POPCNT Hamming coarse scan returning `(node_id, hamming_dist)`
    /// sorted ascending by distance (closest first).
    pub fn hamming_topk(&self, query_bits: &[u64; 4], top_k: usize) -> Vec<(usize, u32)> {
        if self.sign_bits.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let mut heap: BinaryHeap<(u32, usize)> = BinaryHeap::with_capacity(top_k + 1);
        for (id, bits) in self.sign_bits.iter().enumerate() {
            let d = hamming_256(query_bits, bits);
            if heap.len() < top_k {
                heap.push((d, id));
            } else if let Some(&(worst_d, _)) = heap.peek() {
                if d < worst_d {
                    heap.pop();
                    heap.push((d, id));
                }
            }
        }
        let mut out: Vec<(usize, u32)> = heap.into_iter().map(|(d, id)| (id, d)).collect();
        out.sort_by_key(|&(id, d)| (d, id));
        out
    }

    fn greedy_search_layer(
        &self,
        query: &Int8Vec,
        q_inv: f32,
        mut ep: usize,
        mut ep_dist: f32,
        level: usize,
    ) -> (usize, f32) {
        loop {
            let mut improved = false;
            if let Some(nbrs) = self.layers.get(ep).and_then(|ls| ls.get(level)) {
                for &(nb, _) in nbrs {
                    let nb = nb as usize;
                    let d = cos_dist_i8(query, q_inv, &self.vecs[nb], self.inv_norms[nb]);
                    if d < ep_dist {
                        ep_dist = d;
                        ep = nb;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        (ep, ep_dist)
    }

    fn search_layer(
        &self,
        query: &Int8Vec,
        q_inv: f32,
        entry_points: &[(usize, f32)],
        ef: usize,
        level: usize,
        visited: &mut Visited,
    ) -> Vec<MaxCand> {
        visited.reset();
        let mut candidates: BinaryHeap<MinCand> = BinaryHeap::with_capacity(ef * 2);
        let mut results: BinaryHeap<MaxCand> = BinaryHeap::with_capacity(ef + 1);

        for &(ep, d) in entry_points {
            if visited.insert(ep) {
                candidates.push(MinCand { dist: d, id: ep });
                results.push(MaxCand { dist: d, id: ep });
            }
        }
        while results.len() > ef {
            results.pop();
        }

        while let Some(cur) = candidates.pop() {
            let worst_dist = results.peek().map(|r| r.dist).unwrap_or(f32::INFINITY);
            if cur.dist > worst_dist && results.len() >= ef {
                break;
            }
            if let Some(nbrs) = self.layers.get(cur.id).and_then(|ls| ls.get(level)) {
                for &(nb, _) in nbrs {
                    let nb = nb as usize;
                    if !visited.insert(nb) {
                        continue;
                    }
                    let d = cos_dist_i8(query, q_inv, &self.vecs[nb], self.inv_norms[nb]);
                    let worst_now = results.peek().map(|r| r.dist).unwrap_or(f32::INFINITY);
                    if results.len() < ef || d < worst_now {
                        candidates.push(MinCand { dist: d, id: nb });
                        results.push(MaxCand { dist: d, id: nb });
                        if results.len() > ef {
                            results.pop();
                        }
                    }
                }
            }
        }

        let mut out: Vec<MaxCand> = results.into_vec();
        out.sort_by(|a, b| a.dist.total_cmp(&b.dist).then_with(|| a.id.cmp(&b.id)));
        out
    }
}

#[inline]
fn inv_norm_i8(v: &Int8Vec) -> f32 {
    let n2 = v.dot_i8(v);
    if n2 > 1e-12 {
        1.0 / n2.sqrt()
    } else {
        0.0
    }
}

#[inline]
fn cos_dist_i8(a: &Int8Vec, a_inv: f32, b: &Int8Vec, b_inv: f32) -> f32 {
    if a_inv == 0.0 || b_inv == 0.0 {
        return 1.0;
    }
    let cos = (a.dot_i8(b) * a_inv * b_inv).clamp(-1.0, 1.0);
    1.0 - cos
}

#[inline]
fn deterministic_level(id: usize, m_mult: f32) -> usize {
    // SplitMix64 hash -> uniform (0, 1] -> exponential level distribution.
    let mut z = (id as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = ((z >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
    ((-u.ln() as f32) * m_mult).floor().clamp(0.0, 6.0) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::tensor::EMBED_DIM;

    fn mk_vec(seed: u64) -> Int8Vec {
        let mut raw = [0.0f32; EMBED_DIM];
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        for v in &mut raw {
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            *v = ((z >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
        }
        Int8Vec::quantize(&raw)
    }

    #[test]
    fn hnsw_and_hamming_recall_match_exact_nearest() {
        let n = 700;
        let vecs: Vec<Int8Vec> = (0..n).map(|i| mk_vec(i as u64 * 17 + 3)).collect();
        let mut hnsw = HnswIndex::new();
        hnsw.rebuild(&vecs);

        let target = 321usize;
        let q = vecs[target].clone();
        let hits = hnsw.search(&q, 10, HNSW_EF_SEARCH);
        assert_eq!(hits[0].0, target, "exact self vector must rank #1 in HNSW");
        assert!(hits[0].1 > 0.98);

        let h_hits = hnsw.hamming_topk(&q.sign_bits(), 16);
        assert_eq!(h_hits[0].0, target);
        assert_eq!(h_hits[0].1, 0);
    }

    #[test]
    fn visited_set_forgets_everything_on_reset_even_when_the_epoch_wraps() {
        let mut v = Visited::new(3);
        v.reset();
        assert!(v.insert(1));
        assert!(!v.insert(1));
        assert!(!v.insert(99), "unknown ids are never new");
        v.epoch = u32::MAX;
        v.stamps = vec![1, u32::MAX, 0];
        assert!(!v.insert(1));
        v.reset();
        assert!((0..3).all(|id| v.insert(id)));
    }
}
