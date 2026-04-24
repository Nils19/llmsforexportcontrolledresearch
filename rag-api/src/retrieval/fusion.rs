use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct ScoredResult {
    pub idx: usize,
    pub chunk_id: String,
    pub score: f32,
}

pub fn reciprocal_rank_fusion(
    dense_results: Vec<(usize, f32)>,
    bm25_results: Vec<(String, f32)>,
    chunk_id_to_idx: &HashMap<String, usize>,
    idx_to_chunk_id: &HashMap<usize, String>, 
    k: usize,
) -> Vec<ScoredResult> {
    // K controls rank-score discrimination: lower K = top ranks score much
    // higher than lower ranks.  60 was compressing all scores into a narrow
    // band, making it hard to tell great chunks from mediocre ones.
    let k_constant: f32 = std::env::var("RRF_K")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(30.0);
    let bm25_w: f32 = 1.3;
    let dense_w: f32 = 1.0;
    
    println!("\n=== RRF Fusion Debug ===");
    println!("Dense results: {}, BM25 results: {}", dense_results.len(), bm25_results.len());
    
    let mut scores: HashMap<usize, f32> = HashMap::new();
    let mut chunk_ids: HashMap<usize, String> = HashMap::new();

    // Dense side: use the real chunk_id
    println!("\n--- Processing Dense Results ---");
    for (rank, (idx, dist)) in dense_results.iter().enumerate().take(5) {
        let rrf_score = dense_w * 1.0 / (k_constant + (rank as f32) + 1.0);
        println!("Dense #{}: idx={}, dist={:.4}, RRF score={:.6}", 
            rank + 1, idx, dist, rrf_score);
        *scores.entry(*idx).or_insert(0.0) += rrf_score;
        if let Some(cid) = idx_to_chunk_id.get(idx) {
            chunk_ids.entry(*idx).or_insert_with(|| cid.clone());
        }
    }
    
    // Process all dense results (not just top 5)
    for (rank, (idx, _dist)) in dense_results.iter().enumerate().skip(5) {
        let rrf_score = dense_w * 1.0 / (k_constant + (rank as f32) + 1.0);
        *scores.entry(*idx).or_insert(0.0) += rrf_score;
        if let Some(cid) = idx_to_chunk_id.get(idx) {
            chunk_ids.entry(*idx).or_insert_with(|| cid.clone());
        }
    }
    
    // Add BM25 results
    println!("\n--- Processing BM25 Results ---");
    for (rank, (chunk_id, bm25_score)) in bm25_results.iter().enumerate().take(5) {
        if let Some(&idx) = chunk_id_to_idx.get(chunk_id) {
            let rrf_score = bm25_w * 1.0 / (k_constant + (rank as f32) + 1.0);
            println!("BM25 #{}: chunk_id={}, idx={}, BM25={:.4}, RRF score={:.6}", 
                rank + 1, chunk_id, idx, bm25_score, rrf_score);
            *scores.entry(idx).or_insert(0.0) += rrf_score;
            chunk_ids.insert(idx, chunk_id.clone());
        }
    }
    
    // Process all BM25 results (not just top 5)
    for (rank, (chunk_id, _bm25_score)) in bm25_results.iter().enumerate().skip(5) {
        if let Some(&idx) = chunk_id_to_idx.get(chunk_id) {
            let rrf_score = bm25_w * 1.0 / (k_constant + (rank as f32) + 1.0);
            *scores.entry(idx).or_insert(0.0) += rrf_score;
            chunk_ids.insert(idx, chunk_id.clone());
        }
    }
    
    // Sort by combined score
    let mut results: Vec<_> = scores
        .into_iter()
        .map(|(idx, score)| ScoredResult {
            idx,
            chunk_id: chunk_ids.get(&idx).cloned().unwrap_or_default(),
            score,
        })
        .collect();
    
    results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    results.truncate(k);
    
    println!("\n--- Final Fused Results (Top 10) ---");
    for (i, result) in results.iter().take(10).enumerate() {
        println!("{:2}. idx={:4}, score={:.6}, chunk_id={}", 
            i + 1, result.idx, result.score, result.chunk_id);
    }
    println!("=== End RRF Fusion ===\n");
    
    results
}