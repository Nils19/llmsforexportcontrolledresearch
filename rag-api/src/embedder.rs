use anyhow::Result;
use ndarray::Array2;
use ort::{
    execution_providers::CUDAExecutionProvider, // Works for ROCm too!
    session::{builder::GraphOptimizationLevel, Session},
    value::Value,
};
use tokenizers::Tokenizer;
use std::path::Path;
use std::sync::Mutex;

pub struct QueryEmbedder {
    session: Mutex<Session>,
    tokenizer: Tokenizer,
}

impl QueryEmbedder {
    pub fn new(model_dir: &Path) -> Result<Self> {
        println!("Loading embedding model from {:?}...", model_dir);

        let tokenizer_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {}", e))?;

        let model_path = model_dir.join("model.onnx");
        
        // Try to use CUDA (works for ROCm via HIP compatibility)
        let session = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_execution_providers([
                CUDAExecutionProvider::default()
                    .with_device_id(0)
                    .build()
            ])?
            .with_intra_threads(4)?
            .commit_from_file(model_path)?;

        println!("Embedding model loaded successfully (GPU-accelerated)");

        Ok(QueryEmbedder { 
            session: Mutex::new(session),
            tokenizer 
        })
    }

    pub fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let prefixed = format!("Represent this sentence for searching relevant passages: {}", text);
        let encoding = self
            .tokenizer
            .encode(prefixed, false)
            .map_err(|e| anyhow::anyhow!("Tokenization failed: {}", e))?;

        let mut input_ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
        let mut attention_mask: Vec<i64> = encoding.get_attention_mask().iter().map(|&m| m as i64).collect();
        
        const MAX_LEN: usize = 512;
        if input_ids.len() > MAX_LEN {
            input_ids.truncate(MAX_LEN);
            attention_mask.truncate(MAX_LEN);
        }
        
        let seq_len = input_ids.len();

        // Keep arrays for later use in pooling
        let _input_ids_array = Array2::from_shape_vec((1, seq_len), input_ids.clone())?;
        let attention_mask_array = Array2::from_shape_vec((1, seq_len), attention_mask.clone())?;
        
        // BGE models need token_type_ids (all zeros for single sequence)
        let token_type_ids = vec![0i64; seq_len];
        let _token_type_ids_array = Array2::from_shape_vec((1, seq_len), token_type_ids.clone())?;

        // Convert to ort Value using tuple format (shape, data) - ort 2.0 API
        let input_ids_value = Value::from_array(([1, seq_len], input_ids))?;
        let attention_mask_value = Value::from_array(([1, seq_len], attention_mask))?;
        let token_type_ids_value = Value::from_array(([1, seq_len], token_type_ids))?;

        let mut session = self.session.lock().unwrap();
        let outputs = session.run(ort::inputs![
            "input_ids" => input_ids_value,
            "attention_mask" => attention_mask_value,
            "token_type_ids" => token_type_ids_value,
        ])?;

        let (shape, data) = outputs["last_hidden_state"].try_extract_tensor::<f32>()?;
        let dims = shape.as_ref();
        
        let hidden_size = dims[2] as usize;
        let mut pooled = vec![0.0; hidden_size];
        let mut total_mask = 0.0;

        for i in 0..seq_len {
            let mask_value = attention_mask_array[[0, i]] as f32;
            total_mask += mask_value;
            for j in 0..hidden_size {
                let idx = i * hidden_size + j;
                pooled[j] += data[idx] * mask_value;
            }
        }

        for val in pooled.iter_mut() {
            *val /= total_mask.max(1.0f32);
        }

        let norm: f32 = pooled.iter().map(|x| x * x).sum::<f32>().sqrt();
        let normalized: Vec<f32> = pooled.iter().map(|x| x / norm).collect();

        Ok(normalized)
    }
}