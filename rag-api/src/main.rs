mod data;
mod settings;
mod retrieval;
mod embedder;
mod llm;
mod routes;
mod vision;

use std::sync::Arc;
use std::path::PathBuf;
use std::env;
use std::net::SocketAddr;
use axum::{Router, routing::{get, post}};
use tower_http::cors::CorsLayer;

// Function to load a model with a specified number of threads and GPU layers
fn load_model(model_path: &std::path::Path, max_concurrent: usize) -> Result<Arc<llm::LLMEngine>, Box<dyn std::error::Error>> {
    let llm_engine = Arc::new(llm::LLMEngine::new(model_path, max_concurrent)?);
    Ok(llm_engine)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt::init();

    println!("=== RAG API Server Starting ===\n");

    // Read paths from environment or use defaults
    let data_dir = env::var("DATA_PATH")
        .unwrap_or_else(|_| "../data".to_string());
    let models_dir = env::var("MODELS_PATH")
        .unwrap_or_else(|_| "../models".to_string());
    let pdfs_dir = env::var("PDFS_PATH")
        .unwrap_or_else(|_| "../pdfs".to_string());

    let data_path = PathBuf::from(&data_dir);
    let models_path = PathBuf::from(&models_dir);
    let pdfs_path = PathBuf::from(&pdfs_dir);

    // Which LLM model to load: env RAG_LLM_MODEL, or data/active_llm_model.txt, or default
    let llm_filename: String = env::var("RAG_LLM_MODEL").ok()
        .or_else(|| {
            let config_path = data_path.join("active_llm_model.txt");
            std::fs::read_to_string(&config_path).ok()
                .and_then(|s| s.lines().next().map(str::trim).filter(|x| !x.is_empty()).map(String::from))
        })
        .unwrap_or_else(|| "Qwen3.5-9B-Q5_K_M.gguf".to_string());

    let llm_path = models_path.join(&llm_filename);

    // Tag for Open WebUI: data/active_llm_tag.txt, or derive from filename
    let loaded_llm_tag: String = {
        let tag_path = data_path.join("active_llm_tag.txt");
        if let Ok(s) = std::fs::read_to_string(&tag_path) {
            let custom = s.lines().next().map(str::trim).filter(|x| !x.is_empty());
            if let Some(t) = custom {
                t.to_string()
            } else {
                derive_tag_from_filename(&llm_filename)
            }
        } else {
            derive_tag_from_filename(&llm_filename)
        }
    };

    // Get public URL for RAG API (for PDF links in responses)
    // Defaults to http://localhost:8080/ if not set
    let rag_api_public_url = env::var("RAG_API_PUBLIC_URL")
        .unwrap_or_else(|_| "http://10.157.15.214:8080/".to_string());

    // Load data
    let rag_data = Arc::new(data::RagData::load(
        &data_path.join("docs.jsonl"),
        &data_path.join("embeddings.npy"),
        &data_path.join("meta.json"),
    )?);

    println!("Loaded {} chunks!!!!", rag_data.docs.len());

    // Build retrievers
    let dense_retriever = Arc::new(retrieval::DenseRetriever::new(&rag_data)?);

    let bm25_index_path = data_path.join("tantivy_index");
    let bm25_retriever = Arc::new(retrieval::BM25Retriever::new(&rag_data, &bm25_index_path)?);

    // Load embedder
    let embedder_path = models_path.join("onnx/bge-large");
    let embedder = Arc::new(embedder::QueryEmbedder::new(&embedder_path)?);

    // Cross-encoder reranker: opt-in (default off — dense+BM25+RRF only).
    let reranker_path = models_path.join("onnx/bge-reranker");
    let reranker_enabled = env::var("RAG_ENABLE_RERANKER")
        .map(|v| matches!(v.to_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false);
    let reranker: Option<Arc<retrieval::Reranker>> = if !reranker_enabled {
        println!(
            "Cross-encoder reranker skipped (default off; set RAG_ENABLE_RERANKER=1 to enable)"
        );
        None
    } else if reranker_path.join("model.onnx").exists() {
        match retrieval::Reranker::new(&reranker_path) {
            Ok(r) => {
                println!("Cross-encoder reranker loaded successfully");
                Some(Arc::new(r))
            }
            Err(e) => {
                eprintln!("Warning: Failed to load reranker (continuing without): {}", e);
                None
            }
        }
    } else {
        eprintln!(
            "RAG_ENABLE_RERANKER=1 but no model at {:?} — running without reranking",
            reranker_path
        );
        None
    };

    // Load the active/default LLM model...
    let base_llm = load_model(&llm_path, 1)?; // Max concurrent requests
    println!("LLM model loaded: {}", llm_filename);

    // Use the active/default LLM for all tasks by default
    let ministral_llm = base_llm.clone();
    let qwen_14b_llm = base_llm.clone();
    let basilisk_llm = base_llm.clone();
    let qwen_vl_llm = base_llm.clone();

    // Build app state
    let state = routes::AppState {
        rag_data,
        dense_retriever,
        bm25_retriever,
        embedder,
        reranker,
        llm: base_llm.clone(),  // Active/default LLM fallback
        general_llm: base_llm.clone(), // Active/default for general chat
        coder_llm: basilisk_llm,     // Basilisk for code generation
        qwen_vl_llm,                 // Qwen VL for vision (optional)
        qwen_14b_llm,                // Qwen 2.5 (also accessible directly)
        ministral_llm,               // Ministral 3 14B with vision (optional)
        pdfs_dir: pdfs_path,         // PDFs directory path
        rag_api_public_url,          // Public URL for PDF links
        loaded_llm_tag,              // Dynamic tag for Open WebUI
    };

    // Build router
    let app = Router::new()
        .route("/health", get(routes::health_handler))
        .route("/query", post(routes::query_handler))
        .route("/api/retrieve", post(routes::query::retrieve_handler))  // New retrieval endpoint
        .route("/api/pdf/:doc_id", axum::routing::get(routes::query::serve_pdf))  // PDF serving endpoint
        .route("/v1/models", get(routes::openai_compat::models_handler))
        .route("/v1/chat/completions", post(routes::openai_compat::chat_completions_handler))
        .route("/debug/retrieval", get(routes::query::debug_retrieval))
        .layer(CorsLayer::permissive())
        .with_state(state);

    let addr = SocketAddr::from(([0, 0, 0, 0], 8080));  // Listen on all interfaces in container

    println!("\n=== Server Ready ===");
    println!("Listening on http://0.0.0.0:8080");
    println!("Data path: {}", data_dir);
    println!("Models path: {}", models_dir);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;

    Ok(())
}

fn derive_tag_from_filename(filename: &str) -> String {
    let tag: String = filename
        .trim_end_matches(".gguf")
        .to_lowercase()
        .chars()
        .map(|c| if c == '_' || c == ' ' { '-' } else { c })
        .filter(|c| c.is_alphanumeric() || *c == '-')
        .collect::<String>()
        .split('-')
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("-");
    if tag.is_empty() { "rag-model".to_string() } else { tag }
}
