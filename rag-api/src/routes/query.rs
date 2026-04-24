use axum::{extract::State, extract::Path, extract::Query, http::{StatusCode, header}, response::Response, body::Body, Json};
use tracing::{info, warn};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::fs;
use std::collections::HashMap;
use urlencoding;
use crate::retrieval::{reciprocal_rank_fusion, mmr_select};
use crate::{
    data::RagData,
    retrieval,
    embedder::QueryEmbedder,
    llm::{
        LLMEngine,
        build_rag_prompt,
        build_general_knowledge_prompt,
        build_continue_prompt,
        looks_cut_off,
        verify_and_fix_citations,
        query_needs_expansion,
        build_query_expansion_prompt,
        parse_paraphrases,
        retrieval_confidence_prefix,
        answer_passes_quality_gate,
        quality_gate_note,
    }
};

#[derive(Clone)]
pub struct AppState {
    pub rag_data: Arc<RagData>,
    pub dense_retriever: Arc<retrieval::DenseRetriever>,
    pub bm25_retriever: Arc<retrieval::BM25Retriever>,
    pub embedder: Arc<QueryEmbedder>,
    pub reranker: Option<Arc<retrieval::Reranker>>,  // Cross-encoder reranker (optional)
    pub llm: Arc<LLMEngine>,          // DeepSeek for aerospace/RAG
    pub general_llm: Arc<LLMEngine>,  // Llama for general tasks
    pub coder_llm: Arc<LLMEngine>,    // Basilisk Coder for programming tasks
    pub qwen_vl_llm: Arc<LLMEngine>,  // Qwen 2.5 VL for vision/multimodal or alternate text model
    pub qwen_14b_llm: Arc<LLMEngine>, // Qwen 2.5 14B Instruct for high-quality text generation
    pub ministral_llm: Arc<LLMEngine>, // Ministral 3 14B Reasoning with vision (mmproj)
    pub pdfs_dir: std::path::PathBuf, // Path to PDFs directory
    pub rag_api_public_url: String,   // Public URL for the RAG API (for PDF links)
    pub loaded_llm_tag: String,       // Dynamic tag for loaded GGUF (use in Open WebUI)
}

#[derive(Deserialize)]
pub struct QueryRequest {
    pub query: String,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
}

fn default_top_k() -> usize { 5 }
fn default_max_tokens() -> u32 { 800 }  // Increased from 600 to 800 to allow formula completion

/// Filter out low-information chunks (copyright headers, metadata, figure-only snippets)
pub fn is_useful_chunk(text: &str) -> bool {
    let text_lower = text.to_lowercase();
    let text_trimmed = text.trim();
    
    // Filter very short chunks (likely incomplete or metadata-only)
    if text_trimmed.len() < 50 {
        return false;
    }
    
    // Filter chunks that are mostly copyright/header information
    let copyright_indicators = [
        "copyright",
        "published by the iaf",
        "published by the international astronautical federation",
        "all rights reserved",
        "international astronautical congress",
        "iac 2025",
        "iac, sydney",
        "sydney, australia",
        "29 sep",
        "september - 3 october",
        "oct 2025",
        "october 2025",
    ];
    
    let copyright_count = copyright_indicators.iter()
        .filter(|indicator| text_lower.contains(*indicator))
        .count();
    
    // More aggressive filtering: if chunk starts with copyright info, filter with lower threshold
    let starts_with_copyright = text_trimmed.len() > 0 && (
        text_lower.starts_with("76th") ||
        text_lower.starts_with("copyright") ||
        text_lower.starts_with("international astronautical") ||
        text_lower.starts_with("published by")
    );
    
    // If chunk starts with copyright info and has 2+ indicators, filter it
    if starts_with_copyright && copyright_count >= 2 {
        return false;
    }
    
    // If chunk contains 3+ copyright indicators anywhere, it's likely just a header
    if copyright_count >= 3 {
        return false;
    }
    
    // Check if the first 200 characters are mostly copyright info
    let first_200 = text_trimmed.chars().take(200).collect::<String>().to_lowercase();
    let copyright_in_start = copyright_indicators.iter()
        .filter(|indicator| first_200.contains(*indicator))
        .count();
    
    // If first 200 chars have 2+ copyright indicators and chunk is short, filter it
    if copyright_in_start >= 2 && text_trimmed.len() < 300 {
        return false;
    }
    
    // Filter chunks that are mostly just figure references
    if text_trimmed.starts_with("Figure") || text_trimmed.starts_with("Fig.") {
        // If it's a short figure-only chunk, filter it
        if text_trimmed.len() < 100 {
            return false;
        }
    }
    
    // Filter chunks that are mostly whitespace or special characters
    let alphanumeric_ratio = text_trimmed.chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .count() as f32 / text_trimmed.len() as f32;
    
    if alphanumeric_ratio < 0.7 {
        return false;
    }
    
    true
}

/// Check if LaTeX formula is incomplete (missing closing brackets/braces)
pub fn is_incomplete_formula(text: &str) -> bool {
    // Count unmatched LaTeX delimiters
    let mut open_braces = 0;
    let mut open_brackets = 0;
    let mut open_parens = 0;
    let mut math_mode_open = 0; // Count \( and \[
    let mut math_mode_close = 0; // Count \) and \]
    
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '{' => open_braces += 1,
            '}' => if open_braces > 0 { open_braces -= 1; },
            '[' => {
                if i > 0 && chars[i-1] == '\\' {
                    math_mode_open += 1;
                } else {
                    open_brackets += 1;
                }
            },
            ']' => {
                if i > 0 && chars[i-1] == '\\' {
                    math_mode_close += 1;
                } else if open_brackets > 0 {
                    open_brackets -= 1;
                }
            },
            '(' => {
                if i > 0 && chars[i-1] == '\\' {
                    math_mode_open += 1;
                } else {
                    open_parens += 1;
                }
            },
            ')' => {
                if i > 0 && chars[i-1] == '\\' {
                    math_mode_close += 1;
                } else if open_parens > 0 {
                    open_parens -= 1;
                }
            },
            _ => {}
        }
        i += 1;
    }
    
    // Check for incomplete LaTeX patterns
    let has_incomplete_frac = text.contains("\\frac{") && open_braces > 0;
    let has_incomplete_sqrt = text.contains("\\sqrt{") && open_braces > 0;
    let has_incomplete_begin = text.contains("\\begin{") && !text.contains("\\end{");
    let has_incomplete_math = math_mode_open > math_mode_close;
    
    open_braces > 0 || open_brackets > 0 || open_parens > 0 || 
    has_incomplete_frac || has_incomplete_sqrt || has_incomplete_begin || has_incomplete_math
}

/// Check if answer appears complete (has natural stopping point)
pub fn is_answer_complete(answer: &str) -> bool {
    let trimmed = answer.trim();
    if trimmed.is_empty() {
        return false;
    }
    
    // Check for natural conclusion markers
    let conclusion_phrases = [
        "where",
        "therefore",
        "thus",
        "hence",
        "in summary",
        "in conclusion",
        "to summarize",
    ];
    
    let last_200_chars = trimmed.chars().rev().take(200).collect::<String>();
    let last_200_lower = last_200_chars.to_lowercase();
    
    // Check if ends with proper punctuation
    let ends_properly = trimmed.ends_with('.') || trimmed.ends_with('!') || trimmed.ends_with('?');
    
    // Check if has conclusion phrase near the end
    let has_conclusion = conclusion_phrases.iter().any(|phrase| last_200_lower.contains(phrase));
    
    // Check if answer is reasonably complete (not cut off mid-sentence)
    let last_sentence_complete = trimmed
        .chars()
        .rev()
        .take(100)
        .collect::<String>()
        .contains('.');
    
    ends_properly && (has_conclusion || last_sentence_complete)
}

/// Trim verbose reasoning chains, rambling, and repetitive content from answers
pub fn trim_verbose_reasoning(answer: &str) -> String {
    let answer = answer.trim();
    if answer.is_empty() {
        return answer.to_string();
    }
    
    // Remove explicit reasoning tags
    let answer = answer.replace("<think>", "");
    let answer = answer.replace("</think>", "");
    let answer = answer.replace("<think>", "");
    let answer = answer.replace("</think>", "");
    
    // Split by common rambling indicators
    let lines: Vec<&str> = answer.lines().collect();
    let mut result_lines = Vec::new();
    let mut skip_until_next_section = false;
    
    for line in lines {
        let line_lower = line.to_lowercase();
        
        // Skip lines that are clearly internal reasoning
        if line_lower.contains("let me") && (line_lower.contains("figure") || line_lower.contains("think") || line_lower.contains("understand")) {
            skip_until_next_section = true;
            continue;
        }
        
        if line_lower.contains("okay, so") || line_lower.contains("wait, ") || line_lower.contains("hmm,") {
            skip_until_next_section = true;
            continue;
        }
        
        // Stop at common rambling patterns
        if line_lower.starts_with(">") && line_lower.len() < 50 {
            // Likely a continuation marker, skip
            continue;
        }
        
        // Reset skip flag when we hit a new section or substantial content
        if skip_until_next_section {
            if line.trim().is_empty() || line.starts_with("#") || line.starts_with("**") {
                skip_until_next_section = false;
            } else if line.len() > 100 && !line_lower.contains("let me") && !line_lower.contains("wait") {
                // Substantial content that's not reasoning
                skip_until_next_section = false;
            } else {
                continue;
            }
        }
        
        result_lines.push(line);
    }
    
    let trimmed = result_lines.join("\n");
    
    // Remove trailing rambling (look for patterns like ">", "---", or repetitive endings)
    let trimmed = trimmed.trim_end();
    
    // Check for incomplete formulas - if found, try to preserve them
    let has_incomplete_formula = is_incomplete_formula(&trimmed);
    
    // Aggressively trim if answer is too long (threshold: 1000 chars, increased from 800)
    if trimmed.len() > 1000 {
        // Look for common conclusion markers
        let conclusion_markers = [
            "\n\nIn summary",
            "\n\nIn conclusion",
            "\n\nTo summarize",
            "\n\n---\n",
            "\n\n**Summary**",
            "\n\nTherefore",
            "\n\nThus",
            "\n\nHence",
        ];
        
        for marker in &conclusion_markers {
            if let Some(pos) = trimmed.find(marker) {
                // Take everything up to and including the conclusion
                let before_conclusion = &trimmed[..pos + marker.len()];
                // Find the end of the conclusion (next double newline or end of string)
                if let Some(end_pos) = trimmed[pos + marker.len()..].find("\n\n") {
                    return format!("{}{}", 
                        before_conclusion,
                        &trimmed[pos + marker.len()..pos + marker.len() + end_pos]
                    ).trim().to_string();
                }
            }
        }
        
        // If no conclusion marker found, try to find first complete answer (before rambling starts)
        // Look for patterns that indicate rambling has started
        let rambling_indicators = [
            "\n\nAlternatively",
            "\n\nWait",
            "\n\nActually",
            "\n\nLet me",
            "\n\nI should",
            "\n\nTo be more precise",
            "\n\nIn more detail",
        ];
        
        for indicator in &rambling_indicators {
            if let Some(pos) = trimmed.find(indicator) {
                // Take everything before rambling starts
                return trimmed[..pos].trim().to_string();
            }
        }
        
        // Last resort: if still too long, truncate at first sentence boundary after 800 chars
        // But preserve formulas if incomplete
        if trimmed.len() > 800 && !has_incomplete_formula {
            if let Some(pos) = trimmed[800..].find('.') {
                let truncated = trimmed[..800 + pos + 1].trim().to_string();
                // Double-check we didn't cut a formula
                if !is_incomplete_formula(&truncated) {
                    return truncated;
                }
            }
        }
    }
    
    // If answer has incomplete formula, try to find where it starts and preserve context
    if has_incomplete_formula {
        // Look for the start of the incomplete formula
        if let Some(formula_start) = trimmed.find("\\[") {
            // Try to find a complete sentence before the formula
            if let Some(prev_period) = trimmed[..formula_start].rfind('.') {
                // Take everything up to and including the formula start
                return trimmed[..formula_start + 2].trim().to_string();
            }
        }
    }
    
    trimmed.to_string()
}

#[derive(Serialize)]
pub struct QueryResponse {
    pub query: String,
    pub answer: String,
    pub sources: Vec<Source>,
    pub processing_time_ms: u128,
}

#[derive(Serialize)]
pub struct Source {
    pub doc_id: String,
    pub chunk_id: String,
    pub page_num: i32,
    pub section_title: Option<String>,
    pub relevance_score: f32,  // RRF score (rank-based, for ranking)
    pub similarity_score: f32, // Actual cosine similarity (0-1, for evaluation)
    pub text_preview: String,
}

// New: Retrieval-only request/response
#[derive(Deserialize)]
pub struct RetrieveRequest {
    pub query: String,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub filter: Option<RetrieveFilter>,
}

#[derive(Deserialize)]
pub struct RetrieveFilter {
    pub doc_id_prefix: Option<String>,
}

#[derive(Serialize)]
pub struct RetrieveResponse {
    pub query: String,
    pub results: Vec<RetrieveResult>,
}

#[derive(Serialize)]
pub struct RetrieveResult {
    pub doc_id: String,
    pub chunk_id: String,
    pub page_num: i32,
    pub section_title: Option<String>,
    pub text: String,
    /// RRF fusion score, or cross-encoder relevance when a reranker is loaded (higher is better).
    pub score: f32,
    /// Bi-encoder cosine similarity in [0, 1] (same signal as first-stage dense retrieval).
    pub similarity_score: f32,
}

// Retrieval endpoint for Basilisk service
pub async fn retrieve_handler(
    State(state): State<AppState>,
    Json(request): Json<RetrieveRequest>,
) -> Result<Json<RetrieveResponse>, (StatusCode, String)> {
    // Embed query
    let query_embedding = state.embedder.embed(&request.query)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Embedding failed: {}", e)))?;

    // Retrieve with fusion
    let candidate_count = std::cmp::max(100, request.top_k * 20);
    let dense_results = state.dense_retriever.search(&query_embedding, candidate_count);
    
    // Create mapping from idx to cosine distance for similarity calculation
    let mut idx_to_distance: HashMap<usize, f32> = HashMap::new();
    for (idx, distance) in &dense_results {
        idx_to_distance.insert(*idx, *distance);
    }
    
    let bm25_results = match state.bm25_retriever.search(&request.query, candidate_count) {
        Ok(results) => results,
        Err(_) => Vec::new(),
    };

    let mut fused = reciprocal_rank_fusion(
        dense_results,
        bm25_results,
        &state.rag_data.chunk_id_to_idx,
        &state.rag_data.idx_to_chunk_id,
        candidate_count,
    );

    // Apply filter if provided
    if let Some(filter) = &request.filter {
        if let Some(prefix) = &filter.doc_id_prefix {
            fused.retain(|result| {
                let doc = &state.rag_data.docs[result.idx];
                doc.doc_id.starts_with(prefix)
            });
        }
    }

    // Pool for second-stage scoring (same as /query)
    fused.truncate(30);

    // Filter out low-information chunks
    fused.retain(|result| {
        let doc = &state.rag_data.docs[result.idx];
        is_useful_chunk(&doc.text)
    });

    // Cross-encoder reranking (optional — same model and path as /query)
    use crate::retrieval::fusion::ScoredResult;
    let fused = if let Some(ref reranker) = state.reranker {
        let rerank_candidates: Vec<(usize, String, &str, f32)> = fused
            .iter()
            .map(|r| {
                let doc = &state.rag_data.docs[r.idx];
                (r.idx, doc.chunk_id.clone(), doc.text.as_str(), r.score)
            })
            .collect();

        let n = rerank_candidates.len();
        let reranked = reranker.rerank(&request.query, &rerank_candidates, n);
        println!("/api/retrieve: reranked {} candidates", reranked.len());

        reranked
            .into_iter()
            .map(|rr| ScoredResult {
                idx: rr.data_idx,
                chunk_id: rr.chunk_id,
                score: rr.rerank_score,
            })
            .collect::<Vec<_>>()
    } else {
        fused
    };

    // MMR with diversity penalty to suppress near-duplicate chunks
    let mmr_candidates: Vec<(usize, String, f32)> = fused
        .iter()
        .map(|result| (result.idx, result.chunk_id.clone(), result.score))
        .collect();

    let mmr_results = mmr_select(
        &mmr_candidates,
        &state.rag_data.embeddings,
        0.7, // λ=0.7: balance relevance with diversity to suppress near-duplicate chunks
        request.top_k.max(1),
    );

    // Build results
    let results: Vec<RetrieveResult> = mmr_results.iter().map(|mmr| {
        let doc = &state.rag_data.docs[mmr.idx];

        // Bi-encoder cosine similarity (first-stage signal)
        // BGE embeddings are L2-normalised and non-negative, so cosine
        // similarity is already in [0,1]. No (x+1)/2 rescaling needed.
        let similarity = if let Some(&distance) = idx_to_distance.get(&mmr.idx) {
            (1.0 - distance).max(0.0).min(1.0)
        } else if mmr.idx < state.rag_data.embeddings.nrows() {
            let chunk_emb_row = state.rag_data.embeddings.row(mmr.idx);
            let chunk_emb_vec: Vec<f32> = chunk_emb_row.iter().copied().collect();
            let dot_product: f32 = query_embedding
                .iter()
                .zip(chunk_emb_vec.iter())
                .map(|(a, b)| a * b)
                .sum();
            dot_product.max(0.0).min(1.0)
        } else {
            0.0
        };

        RetrieveResult {
            doc_id: doc.doc_id.clone(),
            chunk_id: doc.chunk_id.clone(),
            page_num: doc.page_num,
            section_title: doc.section_title.clone(),
            text: doc.text.clone(),
            score: mmr.score,
            similarity_score: similarity,
        }
    }).collect();

    Ok(Json(RetrieveResponse {
        query: request.query,
        results,
    }))
}

pub async fn query_handler(
    State(state): State<AppState>,
    Json(request): Json<QueryRequest>,
) -> Result<Json<QueryResponse>, (StatusCode, String)> {
    let start = std::time::Instant::now();
    println!("\n=== Query Debug ===");
    println!("Query: {}", request.query);

    // Embed query
    let t_embed_start = std::time::Instant::now();
    let query_embedding = state.embedder.embed(&request.query)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Embedding failed: {}", e)))?;
    let t_embed = t_embed_start.elapsed();
    let t_retrieval_start = std::time::Instant::now();

    // Query expansion for short/ambiguous queries:
    // Generate paraphrases, embed them, and merge retrieval results for better recall.
    let mut extra_embeddings: Vec<Vec<f32>> = Vec::new();
    if query_needs_expansion(&request.query) {
        let expansion_prompt = build_query_expansion_prompt(&request.query);
        if let Ok((paraphrase_output, _)) = state.llm.generate_with_temp(&expansion_prompt, 120, 0.4).await {
            let paraphrases = parse_paraphrases(&paraphrase_output);
            println!("Query expansion: {} paraphrases for '{}'", paraphrases.len(), request.query);
            for p in &paraphrases {
                if let Ok(emb) = state.embedder.embed(p) {
                    extra_embeddings.push(emb);
                }
            }
        }
    }

    // Candidates per retriever (then fuse) - use large pool for better fusion
    let candidate_count = std::cmp::max(100, request.top_k * 20);
    let dense_results = state.dense_retriever.search(&query_embedding, candidate_count);

    // Also retrieve with expanded query embeddings and merge
    let mut all_dense_results = dense_results.clone();
    for extra_emb in &extra_embeddings {
        let extra_dense = state.dense_retriever.search(extra_emb, candidate_count / 2);
        all_dense_results.extend(extra_dense);
    }
    // Deduplicate: keep best (lowest distance) per idx
    {
        let mut best: HashMap<usize, f32> = HashMap::new();
        for &(idx, dist) in &all_dense_results {
            best.entry(idx)
                .and_modify(|d| { if dist < *d { *d = dist; } })
                .or_insert(dist);
        }
        all_dense_results = best.into_iter().collect();
    }

    // Create mapping from idx to cosine distance for similarity calculation
    // dense_results contains (idx, cosine_distance) where distance is 0-2 for cosine
    // For normalized embeddings: similarity = 1.0 - distance
    let mut idx_to_distance: HashMap<usize, f32> = HashMap::new();
    for (idx, distance) in &all_dense_results {
        idx_to_distance.insert(*idx, *distance);
    }

    // Try BM25, but fall back to empty results if query parsing fails
    let bm25_results = match state.bm25_retriever.search(&request.query, candidate_count) {
        Ok(results) => results,
        Err(e) => {
            eprintln!("BM25 search failed (using dense-only): {}", e);
            Vec::new()
        }
    };

    let t_retrieval = t_retrieval_start.elapsed();
    let t_rrf_start = std::time::Instant::now();
    let fused = reciprocal_rank_fusion(
        all_dense_results,
        bm25_results.clone(),
        &state.rag_data.chunk_id_to_idx,
        &state.rag_data.idx_to_chunk_id,
        candidate_count,
    );
    let t_rrf = t_rrf_start.elapsed();
    let t_rerank_start = std::time::Instant::now();

    // DEBUG
    println!("Top 10 fused results:");
    for (i, result) in fused.iter().take(10).enumerate() {
        let doc = &state.rag_data.docs[result.idx];
        println!(
            "  {}. Score: {:.4}, Chunk: {}, Preview: {}",
            i + 1,
            result.score,
            doc.chunk_id,
            doc.text.chars().take(100).collect::<String>()
        );
    }

    // Use a larger context pool for better coverage
    let mut fused = fused;
    fused.truncate(30); // Increased to account for filtering

    // Filter out low-information chunks (copyright headers, metadata)
    fused.retain(|result| {
        let doc = &state.rag_data.docs[result.idx];
        is_useful_chunk(&doc.text)
    });

    // Cross-encoder reranking: rescore the top candidates with a cross-encoder
    // for much better relevance estimates, then use those scores downstream.
    // The reranker sees (query, full_chunk_text) pairs simultaneously.
    use crate::retrieval::fusion::ScoredResult;
    let fused = if let Some(ref reranker) = state.reranker {
        let rerank_candidates: Vec<(usize, String, &str, f32)> = fused
            .iter()
            .map(|r| {
                let doc = &state.rag_data.docs[r.idx];
                (r.idx, doc.chunk_id.clone(), doc.text.as_str(), r.score)
            })
            .collect();

        let reranked = reranker.rerank(&request.query, &rerank_candidates, fused.len());
        println!("Reranker rescored {} candidates", reranked.len());

        // Convert back to ScoredResult with reranker scores
        reranked
            .into_iter()
            .map(|rr| ScoredResult {
                idx: rr.data_idx,
                chunk_id: rr.chunk_id,
                score: rr.rerank_score, // use reranker score for downstream ranking
            })
            .collect::<Vec<_>>()
    } else {
        fused
    };
    let t_rerank = t_rerank_start.elapsed();
    let t_mmr_start = std::time::Instant::now();

    // MMR with diversity penalty to suppress near-duplicate chunks
    let mmr_candidates: Vec<(usize, String, f32)> = fused
        .iter()
        .map(|result| (result.idx, result.chunk_id.clone(), result.score))
        .collect();

    let mmr_results = mmr_select(
        &mmr_candidates,
        &state.rag_data.embeddings,
        0.7, // λ=0.7: balance relevance with diversity to suppress near-duplicate chunks
        request.top_k.max(8),  // select at least 8 chunks
    );
    let t_mmr = t_mmr_start.elapsed();
    println!(
        "TIMING embed_ms={} retrieval_ms={} rrf_ms={} rerank_ms={} mmr_ms={} retrieval_total_ms={}",
        t_embed.as_millis(),
        t_retrieval.as_millis(),
        t_rrf.as_millis(),
        t_rerank.as_millis(),
        t_mmr.as_millis(),
        (t_embed + t_retrieval + t_rrf + t_rerank + t_mmr).as_millis(),
    );

    // Build context from MMR-selected chunks with similarity scores
    let min_similarity_threshold = crate::settings::retrieval_min_similarity();

    let context_chunks_with_sim: Vec<(String, String, f32, f32)> = mmr_results
        .iter()
        .map(|result| {
            let doc = &state.rag_data.docs[result.idx];
            // BGE embeddings are L2-normalised and non-negative, so cosine
            // similarity is already in [0,1]. No (x+1)/2 rescaling needed.
            let similarity = if let Some(&distance) = idx_to_distance.get(&result.idx) {
                (1.0 - distance).max(0.0).min(1.0)
            } else if result.idx < state.rag_data.embeddings.nrows() {
                let chunk_emb_row = state.rag_data.embeddings.row(result.idx);
                let chunk_emb_vec: Vec<f32> = chunk_emb_row.iter().copied().collect();
                let dot_product: f32 = query_embedding.iter()
                    .zip(chunk_emb_vec.iter())
                    .map(|(a, b)| a * b)
                    .sum();
                dot_product.max(0.0).min(1.0)
            } else {
                0.0
            };
            (doc.chunk_id.clone(), doc.text.clone(), result.score, similarity)
        })
        .collect();

    // Filter chunks below similarity threshold
    let context_chunks: Vec<(String, String, f32)> = context_chunks_with_sim
        .iter()
        .filter(|(_, _, _, sim)| *sim >= min_similarity_threshold)
        .map(|(id, text, score, _)| (id.clone(), text.clone(), *score))
        .collect();

    let best_similarity = context_chunks_with_sim
        .iter()
        .map(|(_, _, _, sim)| *sim)
        .fold(0.0f32, f32::max);

    // RAG quality floor: even if some chunks passed the per-chunk threshold,
    // discard them all if the best one is too low — the LLM does better from
    // general knowledge than from marginal evidence.
    let rag_quality_floor: f32 = std::env::var("RAG_QUALITY_FLOOR")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.65);

    let (use_general_knowledge, context_chunks) = if context_chunks.is_empty() {
        println!("No chunks above similarity threshold {:.0}% (best: {:.1}%), switching to general knowledge mode",
            min_similarity_threshold * 100.0, best_similarity * 100.0);
        (true, context_chunks)
    } else if best_similarity < rag_quality_floor {
        println!(
            "📉 RAG quality floor: best similarity {:.1}% < {:.1}% threshold — discarding {} chunks, falling back to general knowledge",
            best_similarity * 100.0,
            rag_quality_floor * 100.0,
            context_chunks.len()
        );
        (true, Vec::new())
    } else {
        println!("Passed {} of {} chunks (threshold: {:.0}%, best: {:.1}%)",
            context_chunks.len(), context_chunks_with_sim.len(),
            min_similarity_threshold * 100.0, best_similarity * 100.0);
        (false, context_chunks)
    };

    // Budget: 600-1800 tokens for detailed responses
    let writer_tokens = request.max_tokens.min(1800).max(600);

    // Build prompt and select LLM based on whether relevant evidence exists
    let prompt_text = if use_general_knowledge {
        build_general_knowledge_prompt(&request.query)
    } else {
        build_rag_prompt(&request.query, &context_chunks, 6000)
    };

    let active_llm = if use_general_knowledge { &state.general_llm } else { &state.llm };
    let gen_temp = if use_general_knowledge { 0.4 } else { 0.3 };

    let (mut answer, _) = active_llm
        .generate_with_temp(&prompt_text, writer_tokens, gen_temp)
        .await
        .map_err(|e| {
            (StatusCode::INTERNAL_SERVER_ERROR, format!("Generation failed: {}", e))
        })?;

    answer = trim_verbose_reasoning(&answer);

    // Only continue if answer is truly cut off AND not complete
    let mut tries = 0;
    while looks_cut_off(&answer) && !is_answer_complete(&answer) && tries < 2 {
        // Check if we have an incomplete formula - if so, allow continuation
        let has_incomplete_formula = is_incomplete_formula(&answer);
        
        // If answer is complete, don't continue
        if is_answer_complete(&answer) && !has_incomplete_formula {
            break;
        }
        
        let cont_prompt = build_continue_prompt(&answer);
        let (more, _) = active_llm
            .generate_with_temp(&cont_prompt, writer_tokens.min(400), gen_temp)
            .await
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Continuation failed: {}", e)))?;
        if !more.trim().is_empty() {
            answer.push('\n');
            let trimmed_more = trim_verbose_reasoning(&more);
            answer.push_str(&trimmed_more.trim_start());
            
            // Check if continuation made answer complete
            if is_answer_complete(&answer) && !is_incomplete_formula(&answer) {
                break;
            }
        }
        tries += 1;
    }
    
    // Final trim after all continuations
    answer = trim_verbose_reasoning(&answer);

    // Verify and fix citations against actual chunk texts (skip in general knowledge mode)
    if !use_general_knowledge && !context_chunks.is_empty() {
        let chunk_texts: Vec<&str> = context_chunks.iter().map(|(_, t, _)| t.as_str()).collect();
        answer = verify_and_fix_citations(&answer, &chunk_texts);
    }

    // Prepend confidence/uncertainty signal based on retrieval quality (skip in general knowledge mode)
    if !use_general_knowledge {
        let rrf_scores: Vec<f32> = mmr_results.iter().map(|r| r.score).collect();
        let sim_scores: Vec<f32> = mmr_results.iter().map(|r| {
            if let Some(&distance) = idx_to_distance.get(&r.idx) {
                (1.0 - distance).max(0.0).min(1.0)
            } else {
                0.0
            }
        }).collect();
        if let Some(prefix) = retrieval_confidence_prefix(&rrf_scores, &sim_scores) {
            answer = format!("{}{}", prefix, answer);
        }
    }

    // Answer quality gate: check if the answer actually addresses the query
    if !answer_passes_quality_gate(&request.query, &answer) {
        warn!(query = %request.query, "Answer failed quality gate — prepending note");
        answer = format!("{}{}", quality_gate_note(&request.query), answer);
    }

    // Sources — built from MMR-selected results
    let sources: Vec<Source> = mmr_results
        .iter()
        .take(request.top_k)
        .map(|result| {
            let doc = &state.rag_data.docs[result.idx];
            let meta = &state.rag_data.metadata[&doc.chunk_id];

            // BGE embeddings are L2-normalised and non-negative, so cosine
            // similarity is already in [0,1]. No (x+1)/2 rescaling needed.
            let similarity = if let Some(&distance) = idx_to_distance.get(&result.idx) {
                (1.0 - distance).max(0.0).min(1.0)
            } else {
                if result.idx < state.rag_data.embeddings.nrows() {
                    let chunk_emb_row = state.rag_data.embeddings.row(result.idx);
                    let chunk_emb_vec: Vec<f32> = chunk_emb_row.iter().copied().collect();
                    let dot_product: f32 = query_embedding.iter()
                        .zip(chunk_emb_vec.iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    dot_product.max(0.0).min(1.0)
                } else {
                    0.0
                }
            };

            Source {
                doc_id: doc.doc_id.clone(),
                chunk_id: doc.chunk_id.clone(),
                page_num: meta.page_num,
                section_title: doc.section_title.clone(),
                relevance_score: result.score,
                similarity_score: similarity,
                text_preview: doc.text.chars().take(200).collect(),
            }
        })
        .collect();

    // Append bibliography with evidence used (skip in general knowledge mode)
    if !use_general_knowledge && !context_chunks.is_empty() {
        answer.push_str("\n\n---\n**References:**\n");
        for (i, (chunk_id, _, score)) in context_chunks.iter().enumerate() {
            let eid = i + 1;
            let doc_name = chunk_id.split(':').next().unwrap_or("Unknown");
            let page = state.rag_data.metadata.get(chunk_id)
                .map(|m| m.page_num.to_string())
                .unwrap_or_else(|| "?".to_string());
            answer.push_str(&format!("\n[E{}] {} (page {}, relevance: {:.2})",
                eid, doc_name, page, score));
        }
    }

    let processing_time_ms = start.elapsed().as_millis();

    // Structured logging for quality iteration
    {
        let top3_chunk_ids: Vec<&str> = mmr_results.iter().take(3).map(|r| {
            state.rag_data.docs.get(r.idx).map(|d| d.chunk_id.as_str()).unwrap_or("?")
        }).collect();
        let scores: Vec<f32> = mmr_results.iter().take(5).map(|r| r.score).collect();
        let citation_count = answer.matches("[E").count();
        let request_id = uuid::Uuid::new_v4().to_string();
        info!(
            request_id = %request_id,
            query = %request.query,
            retrieval_chunks = mmr_results.len(),
            top3_chunks = ?top3_chunk_ids,
            top5_scores = ?scores,
            prompt_len = prompt_text.len(),
            answer_len = answer.len(),
            citations = citation_count,
            latency_ms = processing_time_ms as u64,
            "rag_query"
        );
    }

    let response = QueryResponse {
        query: request.query,
        answer,
        sources,
        processing_time_ms,
    };

    Ok(Json(response))
    
}
// Add to your routes
pub async fn debug_retrieval(
    State(state): State<AppState>,
) -> Json<serde_json::Value> {
    let test_query = "impact of surface roughness inside the nozzle";
    
    println!("\n=== RETRIEVAL DEBUG ===");
    println!("Query: {}", test_query);
    
    // Test embedding
    let query_embedding = state.embedder.embed(test_query).unwrap_or_default();
    println!("Embedding dimension: {}", query_embedding.len());
    
    // Test dense search
    let dense_results = state.dense_retriever.search(&query_embedding, 20);
    println!("\n--- Dense Results (top 10) ---");
    for (i, (idx, score)) in dense_results.iter().take(10).enumerate() {
        if let Some(doc) = state.rag_data.docs.get(*idx) {
            println!("{}. Score: {:.4}", i+1, score);
            println!("   Chunk ID: {}", doc.chunk_id);
            println!("   Preview: {}\n", doc.text.chars().take(200).collect::<String>());
        }
    }
    
    // Test BM25 search
    let bm25_results = state.bm25_retriever.search(test_query, 20).unwrap_or_default();
    println!("\n--- BM25 Results (top 10) ---");
    for (i, (chunk_id, score)) in bm25_results.iter().take(10).enumerate() {
        if let Some(&idx) = state.rag_data.chunk_id_to_idx.get(chunk_id) {
            if let Some(doc) = state.rag_data.docs.get(idx) {
                println!("{}. Score: {:.4}", i+1, score);
                println!("   Chunk ID: {}", doc.chunk_id);
                println!("   Preview: {}\n", doc.text.chars().take(200).collect::<String>());
            }
        }
    }
    println!("{:?}", bm25_results[0]);
    
    // Test if the specific text exists
    println!("\n--- Searching for specific text ---");
    let search_term = "surface roughness inside the noz";
    let mut found = false;
    for (i, doc) in state.rag_data.docs.iter().enumerate() {
        if doc.text.to_lowercase().contains(&search_term.to_lowercase()) {
            println!("FOUND at index {}!", i);
            println!("Chunk ID: {}", doc.chunk_id);
            println!("Text: {}\n", doc.text.chars().take(300).collect::<String>());
            found = true;
            break;
        }
    }
    if !found {
        println!("Text '{}' NOT FOUND in any chunk", search_term);
    }
    
    Json(serde_json::json!({
        "query": test_query,
        "dense_count": dense_results.len(),
        "bm25_count": bm25_results.len(),
        "found_in_corpus": found
    }))
}

// Query parameters for PDF endpoint
#[derive(Deserialize)]
pub struct PdfQueryParams {
    chunk_id: Option<String>,
    page: Option<i32>,
    query: Option<String>,
}

// PDF serving endpoint with snippet support
// Helper function to normalize strings for comparison (lowercase, trim)
fn normalize_for_match(s: &str) -> String {
    s.to_lowercase().trim().to_string()
}

// Helper function to resolve PDF path, checking main directory, split directory, and parent PDFs
// Made public so it can be used in openai_compat.rs
pub fn resolve_pdf_path(doc_id: &str, pdfs_dir: &std::path::Path) -> Option<std::path::PathBuf> {
    eprintln!("🔍 Resolving PDF path for doc_id: '{}'", doc_id);
    
    // First, try the main PDFs directory with exact match
    let main_path = pdfs_dir.join(format!("{}.pdf", doc_id));
    if main_path.exists() {
        eprintln!("✅ Found PDF (exact match): {}", main_path.display());
        return Some(main_path);
    }
    
    // Try case-insensitive match in main directory (for case-sensitive filesystems)
    // This is a fallback if exact match fails
    let normalized_doc_id = normalize_for_match(doc_id);
    if let Ok(entries) = std::fs::read_dir(pdfs_dir) {
        for entry in entries.flatten() {
            if let Some(file_name) = entry.file_name().to_str() {
                if file_name.ends_with(".pdf") {
                    let file_stem = file_name.strip_suffix(".pdf").unwrap_or(file_name);
                    if normalize_for_match(file_stem) == normalized_doc_id {
                        let found_path = entry.path();
                        eprintln!("✅ Found PDF (case-insensitive match): {} -> {}", doc_id, found_path.display());
                        return Some(found_path);
                    }
                }
            }
        }
    }
    
    // Also check Zotero directory (common location for source PDFs)
    // Zotero directory is typically at: {project_root}/Zotero (same level as pdfs directory)
    if let Some(zotero_dir) = pdfs_dir.parent()
        .map(|p| p.join("Zotero")) {
        let zotero_path = zotero_dir.join(format!("{}.pdf", doc_id));
        if zotero_path.exists() {
            eprintln!("✅ Found PDF in Zotero directory: {}", zotero_path.display());
            return Some(zotero_path);
        }
        
        // Also try case-insensitive match in Zotero directory
        if zotero_dir.exists() {
            if let Ok(entries) = std::fs::read_dir(&zotero_dir) {
                for entry in entries.flatten() {
                    if let Some(file_name) = entry.file_name().to_str() {
                        if file_name.ends_with(".pdf") {
                            let file_stem = file_name.strip_suffix(".pdf").unwrap_or(file_name);
                            if normalize_for_match(file_stem) == normalized_doc_id {
                                let found_path = entry.path();
                                eprintln!("✅ Found PDF in Zotero (case-insensitive match): {} -> {}", doc_id, found_path.display());
                                return Some(found_path);
                            }
                        }
                    }
                }
            }
        }
    }
    
    // As a last resort, try to find PDFs where doc_id matches the start of filename or vice versa
    // This handles cases where PDF filenames might have additional suffixes or prefixes
    // Only do this if doc_id is reasonably long (at least 15 chars) to avoid false positives
    if doc_id.len() >= 15 {
        let normalized_doc_id = normalize_for_match(doc_id);
        
        // Try prefix matching in main PDFs directory
        if let Ok(entries) = std::fs::read_dir(pdfs_dir) {
            // Limit search to first 100 PDFs to avoid performance issues
            // Most PDFs should match exactly or case-insensitively, so this is rare
            let mut checked = 0;
            const MAX_CHECK: usize = 100;
            
            for entry in entries.flatten() {
                if checked >= MAX_CHECK {
                    break;
                }
                checked += 1;
                
                if let Some(file_name) = entry.file_name().to_str() {
                    if file_name.ends_with(".pdf") {
                        let file_stem = file_name.strip_suffix(".pdf").unwrap_or(file_name);
                        let normalized_file_stem = normalize_for_match(file_stem);
                        
                        // Check if doc_id matches the start of filename or vice versa
                        // Require at least 15 characters to match to avoid false positives
                        let min_match_len = std::cmp::min(normalized_doc_id.len(), normalized_file_stem.len());
                        if min_match_len >= 15 {
                            if normalized_file_stem.starts_with(&normalized_doc_id) || 
                               normalized_doc_id.starts_with(&normalized_file_stem) {
                                let found_path = entry.path();
                                eprintln!("✅ Found PDF (prefix match in pdfs): {} -> {}", doc_id, found_path.display());
                                return Some(found_path);
                            }
                        }
                    }
                }
            }
        }
        
        // Also try prefix matching in Zotero directory
        if let Some(zotero_dir) = pdfs_dir.parent().map(|p| p.join("Zotero")) {
            if zotero_dir.exists() {
                if let Ok(entries) = std::fs::read_dir(&zotero_dir) {
                    let mut checked = 0;
                    const MAX_CHECK: usize = 100;
                    
                    for entry in entries.flatten() {
                        if checked >= MAX_CHECK {
                            break;
                        }
                        checked += 1;
                        
                        if let Some(file_name) = entry.file_name().to_str() {
                            if file_name.ends_with(".pdf") {
                                let file_stem = file_name.strip_suffix(".pdf").unwrap_or(file_name);
                                let normalized_file_stem = normalize_for_match(file_stem);
                                
                                let min_match_len = std::cmp::min(normalized_doc_id.len(), normalized_file_stem.len());
                                if min_match_len >= 15 {
                                    if normalized_file_stem.starts_with(&normalized_doc_id) || 
                                       normalized_doc_id.starts_with(&normalized_file_stem) {
                                        let found_path = entry.path();
                                        eprintln!("✅ Found PDF (prefix match in Zotero): {} -> {}", doc_id, found_path.display());
                                        return Some(found_path);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    
    // Check if this is a split PDF (contains _part and _pages pattern)
    // Pattern: {name}_part{XXX}_pages{YYY}-{ZZZ}
    if doc_id.contains("_part") && doc_id.contains("_pages") {
        // Try to find the split PDF in the split directory
        // Split directory is typically: Zotero/_skipped_large_pdfs/_skipped_large_pdfs/split
        // Split PDFs may be in subdirectories: split/{document_name}/{document_name}_partXXX_pagesYYY-ZZZ.pdf
        let split_dir = pdfs_dir.parent()
            .map(|p| p.join("Zotero").join("_skipped_large_pdfs").join("_skipped_large_pdfs").join("split"));
        
        if let Some(ref split_path) = split_dir {
            // First, try directly in split directory
            let split_pdf_path = split_path.join(format!("{}.pdf", doc_id));
            if split_pdf_path.exists() {
                eprintln!("✅ Found split PDF: {}", split_pdf_path.display());
                return Some(split_pdf_path);
            }
            
            // Also try in subdirectories (split/{doc_name}/{doc_name}_partXXX_pagesYYY-ZZZ.pdf)
            // Extract potential parent name from doc_id
            if let Some(part_pos) = doc_id.rfind("_part") {
                let potential_parent = &doc_id[..part_pos];
                // Try in subdirectory named after the parent
                let subdir_path = split_path.join(potential_parent).join(format!("{}.pdf", doc_id));
                if subdir_path.exists() {
                    eprintln!("✅ Found split PDF in subdirectory: {}", subdir_path.display());
                    return Some(subdir_path);
                }
            }
        }
        
        // Try to extract parent PDF name by removing _partXXX_pagesYYY-ZZZ
        // Use regex-like pattern matching: find _part followed by digits, then _pages followed by digits-digits
        if let Some(part_pos) = doc_id.rfind("_part") {
            let parent_name = &doc_id[..part_pos];
            let parent_path = pdfs_dir.join(format!("{}.pdf", parent_name));
            if parent_path.exists() {
                eprintln!("✅ Found parent PDF for split: {} -> {}", doc_id, parent_name);
                return Some(parent_path);
            }
            
            // Also check split directory for parent (in subdirectories)
            if let Some(ref split_path) = split_dir {
                // Try directly
                let parent_split_path = split_path.join(format!("{}.pdf", parent_name));
                if parent_split_path.exists() {
                    eprintln!("✅ Found parent PDF in split directory: {}", parent_split_path.display());
                    return Some(parent_split_path);
                }
                // Try in subdirectory
                let parent_subdir_path = split_path.join(parent_name).join(format!("{}.pdf", parent_name));
                if parent_subdir_path.exists() {
                    eprintln!("✅ Found parent PDF in split subdirectory: {}", parent_subdir_path.display());
                    return Some(parent_subdir_path);
                }
            }
        }
    }
    
    None
}

pub async fn serve_pdf(
    State(state): State<AppState>,
    Path(doc_id): Path<String>,
    Query(params): Query<PdfQueryParams>,
) -> Result<Response, (StatusCode, String)> {
    // Axum's Path extractor should already URL-decode the parameter
    // But if it's still encoded (double-encoded or edge case), try decoding again
    let decoded_doc_id = if doc_id.contains('%') {
        // Still has encoded characters, try decoding
        urlencoding::decode(&doc_id)
            .map(|d| d.to_string())
            .unwrap_or_else(|_| doc_id.clone())
    } else {
        // Already decoded by Axum
        doc_id.clone()
    };
    
    eprintln!("📄 PDF request: raw='{}', final='{}'", doc_id, decoded_doc_id);
    eprintln!("   Query params: chunk_id={:?}, page={:?}, query={:?}", 
        params.chunk_id, params.page, params.query.as_ref().map(|q| q.chars().take(50).collect::<String>()));
    
    // Resolve PDF path (checks main directory, split directory, and parent PDFs)
    let pdf_path = match resolve_pdf_path(&decoded_doc_id, &state.pdfs_dir) {
        Some(path) => path,
        None => {
            eprintln!("❌ PDF not found: {} (checked main dir, split dir, and parent PDFs)", decoded_doc_id);
            
            // List some PDFs in the directory for debugging
            if let Ok(entries) = std::fs::read_dir(&state.pdfs_dir) {
                let mut sample_pdfs = Vec::new();
                for entry in entries.take(5) {
                    if let Ok(entry) = entry {
                        if let Some(name) = entry.file_name().to_str() {
                            if name.ends_with(".pdf") {
                                sample_pdfs.push(name.to_string());
                            }
                        }
                    }
                }
                if !sample_pdfs.is_empty() {
                    eprintln!("   Sample PDFs in directory: {:?}", sample_pdfs);
                }
            }
            
            // Log what we tried for debugging
            eprintln!("❌ PDF resolution failed for: '{}'", decoded_doc_id);
            eprintln!("   Tried exact match, case-insensitive match, and prefix match");
            eprintln!("   PDFs directory: {}", state.pdfs_dir.display());
            
            return Err((
                StatusCode::NOT_FOUND,
                format!("PDF not found for doc_id: {} (tried: {})", doc_id, decoded_doc_id)
            ));
        }
    };
    
    eprintln!("✅ Serving PDF: {}", pdf_path.display());
    
    // Always serve the PDF file directly (no HTML snippet view)
    serve_pdf_file(&pdf_path, &decoded_doc_id).await
}

// Serve PDF with highlighted snippet
async fn serve_pdf_with_snippet(
    state: &AppState,
    doc_id: &str,
    pdf_path: &std::path::Path,
    params: PdfQueryParams,
) -> Result<Response, (StatusCode, String)> {
    let base_url = state.rag_api_public_url.trim_end_matches('/');
    let mut snippet_text = String::new();
    let mut snippet_page = None;
    let mut snippet_chunk_id = None;
    
    // Find the relevant chunk
    if let Some(chunk_id_param) = &params.chunk_id {
        // Axum's Query extractor should decode, but handle both cases
        // chunk_id in URL is like "IAC-25%2CD2%2CIP%2C5%2Cx95249%3A000004"
        // After Axum decoding, it should be "IAC-25,D2,IP,5,x95249:000004"
        let decoded_chunk_id = if chunk_id_param.contains('%') {
            // Still encoded, decode it
            urlencoding::decode(chunk_id_param)
                .map(|d| d.to_string())
                .unwrap_or_else(|_| chunk_id_param.clone())
        } else {
            // Already decoded by Axum
            chunk_id_param.clone()
        };
        
        eprintln!("🔍 Looking for chunk_id: param='{}', decoded='{}'", chunk_id_param, decoded_chunk_id);
        
        // Try multiple decoding strategies - Axum Query should decode, but handle edge cases
        let mut possible_chunk_ids = vec![
            decoded_chunk_id.clone(),
            chunk_id_param.clone(),
        ];
        
        // If still has % encoding, try decoding again
        if decoded_chunk_id.contains('%') {
            if let Ok(double_decoded) = urlencoding::decode(&decoded_chunk_id) {
                possible_chunk_ids.push(double_decoded.to_string());
            }
        }
        
        // Also try replacing %3A with : (in case it wasn't decoded)
        if chunk_id_param.contains("%3A") {
            possible_chunk_ids.push(chunk_id_param.replace("%3A", ":"));
        }
        if decoded_chunk_id.contains("%3A") {
            possible_chunk_ids.push(decoded_chunk_id.replace("%3A", ":"));
        }
        
        eprintln!("   Trying chunk_id variants: {:?}", possible_chunk_ids);
        
        // Direct chunk ID lookup - try all variants
        let found_doc = possible_chunk_ids.iter()
            .find_map(|variant| {
                state.rag_data.docs.iter()
                    .find(|d| d.chunk_id == *variant)
            });
        
        if let Some(doc) = found_doc {
            snippet_text = doc.text.clone();
            snippet_chunk_id = Some(doc.chunk_id.clone());
            snippet_page = state.rag_data.metadata.get(&doc.chunk_id)
                .map(|m| m.page_num);
            eprintln!("✅ Found chunk: chunk_id='{}', page={:?}, text_len={}, text_preview='{}'", 
                doc.chunk_id, 
                snippet_page, 
                snippet_text.len(),
                snippet_text.chars().take(100).collect::<String>());
        } else {
            eprintln!("❌ Chunk not found with any variant. Tried: {:?}", possible_chunk_ids);
            // List some chunk IDs for this document for debugging
            let sample_chunks: Vec<String> = state.rag_data.docs.iter()
                .filter(|d| {
                    let doc_name = d.chunk_id.split(':').next().unwrap_or("");
                    doc_name == doc_id
                })
                .take(5)
                .map(|d| d.chunk_id.clone())
                .collect();
            if !sample_chunks.is_empty() {
                eprintln!("   Sample chunks for doc '{}': {:?}", doc_id, sample_chunks);
                eprintln!("   First sample chunk text preview: {}", 
                    state.rag_data.docs.iter()
                        .find(|d| d.chunk_id == sample_chunks[0])
                        .map(|d| d.text.chars().take(200).collect::<String>())
                        .unwrap_or_else(|| "N/A".to_string()));
            } else {
                eprintln!("   No chunks found for doc '{}' at all!", doc_id);
            }
        }
    } else if let Some(page_num) = params.page {
        // Find chunk by page number for this document
        if let Some((_, doc)) = state.rag_data.docs.iter()
            .enumerate()
            .find(|(_, d)| {
                let doc_name = d.chunk_id.split(':').next().unwrap_or("");
                doc_name == doc_id && state.rag_data.metadata.get(&d.chunk_id)
                    .map(|m| m.page_num == page_num)
                    .unwrap_or(false)
            }) {
            snippet_text = doc.text.clone();
            snippet_chunk_id = Some(doc.chunk_id.clone());
            snippet_page = Some(page_num);
        }
    } else if let Some(query) = &params.query {
        // Semantic search for most similar chunk in this document
        if let Ok(query_embedding) = state.embedder.embed(query) {
            let mut best_chunk: Option<(&crate::data::DocRecord, f32, usize)> = None;
            
            for (idx, doc) in state.rag_data.docs.iter().enumerate() {
                let doc_name = doc.chunk_id.split(':').next().unwrap_or("");
                if doc_name == doc_id && idx < state.rag_data.embeddings.nrows() {
                    // Get embedding row for this chunk
                    let chunk_embedding_row = state.rag_data.embeddings.row(idx);
                    let chunk_embedding: Vec<f32> = chunk_embedding_row.iter().copied().collect();
                    
                    // Calculate cosine similarity
                    let dot_product: f32 = query_embedding.iter()
                        .zip(chunk_embedding.iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    let query_norm: f32 = query_embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
                    let chunk_norm: f32 = chunk_embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
                    let similarity = if query_norm > 0.0 && chunk_norm > 0.0 {
                        dot_product / (query_norm * chunk_norm)
                    } else {
                        0.0
                    };
                    
                    if best_chunk.is_none() || similarity > best_chunk.unwrap().1 {
                        best_chunk = Some((doc, similarity, idx));
                    }
                }
            }
            
            if let Some((doc, similarity, _)) = best_chunk {
                snippet_text = doc.text.clone();
                snippet_chunk_id = Some(doc.chunk_id.clone());
                snippet_page = state.rag_data.metadata.get(&doc.chunk_id)
                    .map(|m| m.page_num);
                eprintln!("✅ Found most similar chunk: similarity={:.3}, page={:?}", 
                    similarity, snippet_page);
            }
        }
    }
    
    // Generate HTML response with PDF viewer and snippet
    let html = format!(r#"
<!DOCTYPE html>
<html>
<head>
    <title>PDF: {}</title>
    <meta charset="UTF-8">
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            margin: 0;
            padding: 20px;
            background: #f5f5f5;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            display: grid;
            grid-template-columns: 1fr 400px;
            gap: 20px;
        }}
        .pdf-viewer {{
            background: white;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            padding: 20px;
        }}
        .snippet-panel {{
            background: white;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            padding: 20px;
            overflow-y: auto;
            max-height: calc(100vh - 40px);
        }}
        .snippet-header {{
            font-size: 18px;
            font-weight: bold;
            margin-bottom: 15px;
            color: #333;
            border-bottom: 2px solid #2E86AB;
            padding-bottom: 10px;
        }}
        .snippet-content {{
            background: #f8f9fa;
            border-left: 4px solid #2E86AB;
            padding: 15px;
            margin: 10px 0;
            border-radius: 4px;
            white-space: pre-wrap;
            font-family: 'Courier New', monospace;
            font-size: 13px;
            line-height: 1.6;
        }}
        .snippet-meta {{
            color: #666;
            font-size: 12px;
            margin-top: 10px;
        }}
        iframe {{
            width: 100%;
            height: calc(100vh - 100px);
            border: none;
            border-radius: 4px;
        }}
        .no-snippet {{
            color: #999;
            font-style: italic;
            text-align: center;
            padding: 40px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="pdf-viewer">
            <iframe src="{}/api/pdf/{}" type="application/pdf"></iframe>
        </div>
        <div class="snippet-panel">
            <div class="snippet-header">📄 Relevant Snippet</div>
            {}
        </div>
    </div>
</body>
</html>
    "#, 
        doc_id,
        base_url,
        urlencoding::encode(doc_id),
        if snippet_text.is_empty() {
            format!(r#"
                <div class="no-snippet">
                    <p>⚠️ No snippet found for the provided chunk_id/page/query.</p>
                    <p>Showing full PDF. The chunk may not exist or the parameters may be incorrect.</p>
                </div>
            "#)
        } else {
            // Show the FULL chunk text (not truncated) - this is the actual retrieved chunk
            // It's already the most relevant since it was retrieved by RAG
            format!(r#"
                <div class="snippet-content">{}</div>
                <div class="snippet-meta">
                    <strong>📄 Page:</strong> {}<br>
                    <strong>🆔 Chunk ID:</strong> {}<br>
                    <strong>📏 Length:</strong> {} characters<br>
                    <strong>ℹ️ Note:</strong> This is the exact chunk retrieved by RAG for your query.
                </div>
            "#,
                html_escape(&snippet_text),
                snippet_page.map(|p| p.to_string()).unwrap_or_else(|| "?".to_string()),
                snippet_chunk_id.as_ref().unwrap_or(&"N/A".to_string()),
                snippet_text.len()
            )
        }
    );
    
    let response = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
        .body(Body::from(html))
        .map_err(|e| (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Failed to build HTML response: {}", e)
        ))?;
    
    Ok(response)
}

// HTML escape helper
fn html_escape(text: &str) -> String {
    text.chars()
        .flat_map(|c| match c {
            '<' => "&lt;".chars().collect::<Vec<_>>(),
            '>' => "&gt;".chars().collect::<Vec<_>>(),
            '&' => "&amp;".chars().collect::<Vec<_>>(),
            '"' => "&quot;".chars().collect::<Vec<_>>(),
            '\'' => "&#x27;".chars().collect::<Vec<_>>(),
            c => vec![c],
        })
        .collect::<String>()
}

// Helper function to serve PDF file
async fn serve_pdf_file(
    pdf_path: &std::path::Path,
    doc_id: &str,
) -> Result<Response, (StatusCode, String)> {
    
    // Read file
    let pdf_bytes = fs::read(pdf_path)
        .map_err(|e| (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Failed to read PDF file: {} - {}", pdf_path.display(), e)
        ))?;
    
    eprintln!("✅ Serving PDF: {} ({} bytes)", pdf_path.display(), pdf_bytes.len());
    
    // Build response with proper headers
    let response = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/pdf")
        .header(header::CONTENT_DISPOSITION, format!("inline; filename=\"{}.pdf\"", doc_id))
        .header(header::CACHE_CONTROL, "public, max-age=3600")
        .body(Body::from(pdf_bytes))
        .map_err(|e| (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Failed to build response: {}", e)
        ))?;
    
    Ok(response)
}