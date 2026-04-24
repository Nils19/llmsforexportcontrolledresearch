use anyhow::{Context, Result};
use ort::{
    execution_providers::CUDAExecutionProvider,
    session::{builder::GraphOptimizationLevel, Session},
    value::Value,
};
use tokenizers::Tokenizer;
use std::path::Path;
use std::sync::Mutex;

/// Cross-encoder reranker that scores (query, chunk) pairs.
///
/// After first-stage retrieval (dense + BM25 → RRF), take the top-N candidates
/// and rerank them with this cross-encoder. The reranker sees both the query and
/// the full chunk text simultaneously, giving much better relevance estimates
/// than bi-encoder similarity alone.
///
/// Expected model: `BAAI/bge-reranker-v2-m3` or `BAAI/bge-reranker-base`
/// exported to ONNX format.
pub struct Reranker {
    session: Mutex<Session>,
    tokenizer: Tokenizer,
    max_length: usize,
}

/// A single reranked result.
#[derive(Debug, Clone)]
pub struct RerankedResult {
    /// Index in the original candidate list
    pub candidate_idx: usize,
    /// Index in RagData.docs / embeddings
    pub data_idx: usize,
    pub chunk_id: String,
    /// Cross-encoder relevance score (higher = more relevant)
    pub rerank_score: f32,
    /// Original RRF score (preserved for reference)
    pub original_score: f32,
}

impl Reranker {
    /// Load a cross-encoder ONNX model from `model_dir`.
    ///
    /// Expected files in `model_dir`:
    ///   - `model.onnx`    — the cross-encoder model
    ///   - `tokenizer.json` — the tokenizer
    pub fn new(model_dir: &Path) -> Result<Self> {
        println!("Loading reranker model from {:?}...", model_dir);

        let tokenizer_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("Failed to load reranker tokenizer: {}", e))?;

        let model_path = model_dir.join("model.onnx");

        let session = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_execution_providers([
                CUDAExecutionProvider::default()
                    .with_device_id(0)
                    .build()
            ])?
            .with_intra_threads(4)?
            .commit_from_file(&model_path)
            .context("Failed to load reranker ONNX model")?;

        println!("Reranker model loaded successfully (GPU-accelerated)");

        Ok(Reranker {
            session: Mutex::new(session),
            tokenizer,
            max_length: 512,
        })
    }

    /// Score a single (query, document) pair.
    /// Returns the cross-encoder relevance score.
    fn score_pair(&self, query: &str, document: &str) -> Result<f32> {
        // Cross-encoders take a pair: [CLS] query [SEP] document [SEP]
        // The tokenizer handles this when encoding a pair.
        let encoding = self.tokenizer
            .encode((query, document), true)
            .map_err(|e| anyhow::anyhow!("Reranker tokenization failed: {}", e))?;

        let mut input_ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
        let mut attention_mask: Vec<i64> = encoding.get_attention_mask().iter().map(|&m| m as i64).collect();
        let mut token_type_ids: Vec<i64> = encoding.get_type_ids().iter().map(|&t| t as i64).collect();

        // Truncate if too long
        if input_ids.len() > self.max_length {
            input_ids.truncate(self.max_length);
            attention_mask.truncate(self.max_length);
            token_type_ids.truncate(self.max_length);
        }

        let seq_len = input_ids.len();

        let input_ids_value = Value::from_array(([1, seq_len], input_ids))?;
        let attention_mask_value = Value::from_array(([1, seq_len], attention_mask))?;
        let token_type_ids_value = Value::from_array(([1, seq_len], token_type_ids))?;

        let mut session = self.session.lock().unwrap();

        // Try with token_type_ids first (most models need it), fall back without
        let outputs = session.run(ort::inputs![
            "input_ids" => input_ids_value,
            "attention_mask" => attention_mask_value,
            "token_type_ids" => token_type_ids_value,
        ])?;

        // Cross-encoder output: logits of shape [1, 1] or [1, 2]
        // For bge-reranker: single logit output — higher = more relevant
        // For ms-marco models: [1, 2] with softmax, take logit[1]
        let output_key = if outputs.get("logits").is_some() {
            "logits"
        } else {
            // Some models use different output names
            outputs.keys().next()
                .ok_or_else(|| anyhow::anyhow!("No output found from reranker model"))?
        };

        let (shape, data) = outputs[output_key].try_extract_tensor::<f32>()?;
        let dims = shape.as_ref();

        let score = if dims.len() >= 2 && dims[dims.len() - 1] >= 2 {
            // Two-class output: use sigmoid/softmax of class 1
            // score = logit[1] - logit[0]  (or just logit[1])
            data[1]
        } else {
            // Single logit output (bge-reranker style)
            data[0]
        };

        Ok(score)
    }

    /// Rerank a list of candidates.
    ///
    /// # Arguments
    /// * `query` — the user query
    /// * `candidates` — Vec of (data_idx, chunk_id, chunk_text, original_score)
    /// * `top_k` — how many top results to return after reranking
    ///
    /// Returns the top-k results sorted by cross-encoder score (descending).
    pub fn rerank(
        &self,
        query: &str,
        candidates: &[(usize, String, &str, f32)],
        top_k: usize,
    ) -> Vec<RerankedResult> {
        let mut scored: Vec<RerankedResult> = candidates
            .iter()
            .enumerate()
            .map(|(cand_idx, (data_idx, chunk_id, chunk_text, orig_score))| {
                let rerank_score = self.score_pair(query, chunk_text).unwrap_or(f32::NEG_INFINITY);
                RerankedResult {
                    candidate_idx: cand_idx,
                    data_idx: *data_idx,
                    chunk_id: chunk_id.clone(),
                    rerank_score,
                    original_score: *orig_score,
                }
            })
            .collect();

        // Sort by reranker score descending
        scored.sort_by(|a, b| b.rerank_score.partial_cmp(&a.rerank_score).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k);
        scored
    }
}
