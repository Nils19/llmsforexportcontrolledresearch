use ndarray::Array2;

/// Result of MMR selection: original index into the candidate list,
/// chunk index in RagData, and the MMR-adjusted score.
#[derive(Debug, Clone)]
pub struct MmrResult {
    pub idx: usize,       // index into RagData.docs / embeddings
    pub chunk_id: String,
    pub score: f32,       // original relevance score (RRF)
    pub mmr_score: f32,   // MMR-adjusted score used for final ranking
}

/// Select top-k chunks using Maximal Marginal Relevance.
///
/// MMR balances **relevance** (high RRF/reranker score) with **diversity**
/// (low similarity to already-selected chunks).
///
/// `score = lambda * relevance - (1 - lambda) * max_sim_to_already_selected`
///
/// # Arguments
/// * `candidates` - Vec of (idx_in_ragdata, chunk_id, relevance_score)
/// * `embeddings` - The full embeddings matrix from RagData
/// * `lambda` - Balance parameter: 1.0 = pure relevance, 0.0 = pure diversity (recommended: 0.7)
/// * `k` - Number of results to select
pub fn mmr_select(
    candidates: &[(usize, String, f32)],
    embeddings: &Array2<f32>,
    lambda: f32,
    k: usize,
) -> Vec<MmrResult> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let k = k.min(candidates.len());

    // Normalise relevance scores to [0, 1] for fair comparison with cosine sim
    let max_score = candidates.iter().map(|(_, _, s)| *s).fold(f32::NEG_INFINITY, f32::max);
    let min_score = candidates.iter().map(|(_, _, s)| *s).fold(f32::INFINITY, f32::min);
    let score_range = (max_score - min_score).max(1e-9);

    let norm_scores: Vec<f32> = candidates
        .iter()
        .map(|(_, _, s)| (s - min_score) / score_range)
        .collect();

    let mut selected: Vec<MmrResult> = Vec::with_capacity(k);
    let mut selected_idxs: Vec<usize> = Vec::with_capacity(k); // indices into `candidates`
    let mut remaining: Vec<usize> = (0..candidates.len()).collect();

    for _ in 0..k {
        if remaining.is_empty() {
            break;
        }

        let mut best_cand_pos = 0; // position in `remaining`
        let mut best_mmr = f32::NEG_INFINITY;

        for (pos, &cand_i) in remaining.iter().enumerate() {
            let relevance = norm_scores[cand_i];
            let cand_data_idx = candidates[cand_i].0;

            // Max cosine similarity to any already-selected chunk
            let max_sim = if selected_idxs.is_empty() {
                0.0
            } else {
                selected_idxs
                    .iter()
                    .map(|&sel_i| {
                        let sel_data_idx = candidates[sel_i].0;
                        cosine_sim_from_matrix(embeddings, cand_data_idx, sel_data_idx)
                    })
                    .fold(f32::NEG_INFINITY, f32::max)
            };

            let mmr = lambda * relevance - (1.0 - lambda) * max_sim;
            if mmr > best_mmr {
                best_mmr = mmr;
                best_cand_pos = pos;
            }
        }

        let chosen_i = remaining.swap_remove(best_cand_pos);
        let (data_idx, chunk_id, orig_score) = &candidates[chosen_i];
        selected.push(MmrResult {
            idx: *data_idx,
            chunk_id: chunk_id.clone(),
            score: *orig_score,
            mmr_score: best_mmr,
        });
        selected_idxs.push(chosen_i);
    }

    selected
}

/// Cosine similarity between two rows of a normalised embedding matrix.
/// Since embeddings are L2-normalised, cosine_sim = dot product.
fn cosine_sim_from_matrix(embeddings: &Array2<f32>, a: usize, b: usize) -> f32 {
    if a >= embeddings.nrows() || b >= embeddings.nrows() {
        return 0.0;
    }
    let row_a = embeddings.row(a);
    let row_b = embeddings.row(b);
    row_a.iter().zip(row_b.iter()).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_mmr_basic_diversity() {
        // 4 candidates: c0 and c1 have identical embeddings (redundant),
        // c2 and c3 are distinct. Scores close enough that diversity penalty
        // pushes c2 above c1 after c0 is selected.
        let dim = 4;
        let emb = Array2::from_shape_vec(
            (4, dim),
            vec![
                1.0, 0.0, 0.0, 0.0, // candidate 0
                1.0, 0.0, 0.0, 0.0, // candidate 1 — identical embedding to 0
                0.0, 1.0, 0.0, 0.0, // candidate 2 — orthogonal
                0.0, 0.0, 1.0, 0.0, // candidate 3 — orthogonal
            ],
        )
        .unwrap();

        // Scores are close: c1 is only slightly better than c2.
        // With λ=0.7, the diversity penalty (0.3 * 1.0 = 0.3) on c1 should
        // push c2 (which has zero similarity to c0) ahead.
        let candidates = vec![
            (0, "c0".to_string(), 1.0),
            (1, "c1".to_string(), 0.8),
            (2, "c2".to_string(), 0.75),
            (3, "c3".to_string(), 0.4),
        ];

        let results = mmr_select(&candidates, &emb, 0.7, 3);
        assert_eq!(results.len(), 3);
        // First pick: c0 (highest relevance)
        assert_eq!(results[0].chunk_id, "c0");
        // Second pick: c2 should beat c1 because c1 has max diversity penalty
        // (identical embedding to already-selected c0)
        assert_eq!(results[1].chunk_id, "c2");
    }

    #[test]
    fn test_mmr_preserves_order_when_no_redundancy() {
        let dim = 3;
        let emb = Array2::from_shape_vec(
            (3, dim),
            vec![
                1.0, 0.0, 0.0, // all orthogonal
                0.0, 1.0, 0.0,
                0.0, 0.0, 1.0,
            ],
        )
        .unwrap();

        let candidates = vec![
            (0, "a".to_string(), 1.0),
            (1, "b".to_string(), 0.5),
            (2, "c".to_string(), 0.1),
        ];

        let results = mmr_select(&candidates, &emb, 0.7, 3);
        // With no redundancy (all orthogonal), order should follow relevance
        assert_eq!(results[0].chunk_id, "a");
        assert_eq!(results[1].chunk_id, "b");
        assert_eq!(results[2].chunk_id, "c");
    }
}
