//! Environment-tunable retrieval parameters.

/// Minimum query–chunk similarity for a chunk to enter the pre-MMR pool in
/// `openai_compat` (dense: `1 - hnsw_distance`, clamped to \[0, 1\]).
///
/// BM25-heavy matches (e.g. rare phrases in the XR paper) can fall below a
/// strict cutoff while still ranking high after RRF. Raise toward `0.50`–`0.55`
/// if results get too noisy; override with `RAG_RETRIEVAL_MIN_SIMILARITY`.
///
/// `RAG_RETRIEVAL_MIN_SIMILARITY` — default `0.45`.
pub fn retrieval_min_similarity() -> f32 {
    env_f32_01("RAG_RETRIEVAL_MIN_SIMILARITY", 0.45)
}

fn env_f32_01(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|x| x.is_finite() && (0.0..=1.0).contains(x))
        .unwrap_or(default)
}
