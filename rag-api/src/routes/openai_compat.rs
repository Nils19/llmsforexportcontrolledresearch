use axum::{
    body::Bytes,
    extract::State,
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse,
    },
    Json,
};
use futures_util::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::{convert::Infallible, time::Duration};
use std::collections::{HashMap, HashSet};

// ✅ NEW: cache deterministic invoice references
use std::sync::OnceLock;

use crate::retrieval::{reciprocal_rank_fusion, mmr_select};
use crate::settings;
use crate::routes::query::{AppState, is_useful_chunk, is_answer_complete, is_incomplete_formula, trim_verbose_reasoning};
use crate::llm::{looks_cut_off, build_continue_prompt, verify_and_fix_citations};
use crate::data::DocRecord;

// ---------------- Utilities ----------------

// ---------------- OpenAI-compatible types ----------------

#[derive(Deserialize, Serialize, Debug, Clone)]
#[serde(untagged)]
pub enum MessageContent {
    String(String),
    Array(Vec<ContentPart>),
}

#[derive(Deserialize, Serialize, Debug, Clone)]
#[serde(tag = "type")]
pub enum ContentPart {
    #[serde(rename = "text")]
    Text {
        text: String,
    },
    #[serde(rename = "image_url")]
    ImageUrl {
        image_url: ImageUrl,
    },
}

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct ImageUrl {
    pub url: String,
}

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    #[serde(flatten)]
    pub content: MessageContentWrapper,
}

#[derive(Deserialize, Serialize, Debug, Clone)]
#[serde(untagged)]
pub enum MessageContentWrapper {
    // When content is a string: {"role": "user", "content": "text"}
    Simple { content: String },
    // When content is an array: {"role": "user", "content": [{"type": "text", ...}, ...]}
    Complex { content: MessageContent },
}

// Helper to extract text and images from message content
impl ChatMessage {
    pub fn extract_text(&self) -> String {
        match &self.content {
            MessageContentWrapper::Simple { content } => content.clone(),
            MessageContentWrapper::Complex { content } => {
                match content {
                    MessageContent::String(s) => s.clone(),
                    MessageContent::Array(parts) => {
                        parts.iter()
                            .filter_map(|part| {
                                match part {
                                    ContentPart::Text { text } => Some(text.clone()),
                                    ContentPart::ImageUrl { .. } => None,
                                }
                            })
                            .collect::<Vec<_>>()
                            .join(" ")
                    }
                }
            }
        }
    }
    
    pub fn extract_images(&self) -> Vec<String> {
        match &self.content {
            MessageContentWrapper::Simple { .. } => Vec::new(),
            MessageContentWrapper::Complex { content } => {
                match content {
                    MessageContent::String(_) => Vec::new(),
                    MessageContent::Array(parts) => {
                        parts.iter()
                            .filter_map(|part| {
                                match part {
                                    ContentPart::Text { .. } => None,
                                    ContentPart::ImageUrl { image_url } => {
                                        eprintln!("🖼️  Found image_url: {}", 
                                            if image_url.url.len() > 100 { 
                                                format!("{}...", &image_url.url[..100]) 
                                            } else { 
                                                image_url.url.clone() 
                                            });
                                        
                                        // Extract base64 data from data:image/...;base64,<data> format
                                        if image_url.url.starts_with("data:image/") {
                                            if let Some(base64_start) = image_url.url.find("base64,") {
                                                let base64_data = image_url.url[base64_start + 7..].to_string();
                                                eprintln!("🖼️  Extracted base64 data (len: {})", base64_data.len());
                                                Some(base64_data)
                                            } else {
                                                eprintln!("⚠️  Image URL starts with data:image/ but no base64, found");
                                                None
                                            }
                                        } else {
                                            // Could be a URL - would need to fetch, but for now just return as-is
                                            eprintln!("⚠️  Image URL is not data:image/ format: {}", 
                                                if image_url.url.len() > 100 { 
                                                    format!("{}...", &image_url.url[..100]) 
                                                } else { 
                                                    image_url.url.clone() 
                                                });
                                            Some(image_url.url.clone())
                                        }
                                    }
                                }
                            })
                            .collect()
                    }
                }
            }
        }
    }
}

// ✅ Make clonable/default so we can cache + clone safely
#[derive(Debug, Clone, Default)]
pub struct InvoiceReferences {
    pub dfg: String,
    pub kontenplan: String,
    pub fonds: String,
    pub anlage: String,
}

#[derive(Serialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Deserialize, Debug)]
pub struct ChatCompletionRequest {
    pub messages: Vec<ChatMessage>,

    #[serde(default)]
    pub max_tokens: Option<u32>,

    #[serde(default)]
    pub model: Option<String>,

    // OpenWebUI may omit this field. Default prevents decode failure.
    #[serde(default)]
    pub stream: bool,

    // Sampling parameters passthrough from OpenWebUI
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub stop: Option<Vec<String>>,
}

#[derive(Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
}

#[derive(Serialize)]
pub struct Choice {
    pub index: u32,
    pub message: ChatMessage,
    pub finish_reason: String,
}

// ---------------- SSE streaming chunk types ----------------

#[derive(Serialize)]
struct ChatCompletionChunk {
    id: String,
    object: String,
    created: u64,
    model: String,
    choices: Vec<ChunkChoice>,
}

#[derive(Serialize)]
struct ChunkChoice {
    index: u32,
    delta: Delta,
    #[serde(skip_serializing_if = "Option::is_none")]
    finish_reason: Option<String>,
}

#[derive(Serialize)]
struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
}

/// Convert token stream to SSE events for OpenAI-compatible streaming.
fn stream_stream_to_sse(
    token_stream: std::pin::Pin<Box<dyn futures_util::Stream<Item = Result<String, anyhow::Error>> + Send>>,
    id: String,
    model_name: String,
    created: u64,
) -> impl stream::Stream<Item = Result<Event, Infallible>> + Send + 'static {
    let id2 = id.clone();
    let model2 = model_name.clone();
    let first = ChatCompletionChunk {
        id: id.clone(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model_name.clone(),
        choices: vec![ChunkChoice {
            index: 0,
            delta: Delta { role: Some("assistant".to_string()), content: None },
            finish_reason: None,
        }],
    };
    let first_event = Ok(Event::default().data(serde_json::to_string(&first).unwrap()));

    let token_events = token_stream.map(move |r| {
        match r {
            Ok(content) => {
                let chunk = ChatCompletionChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created,
                    model: model_name.clone(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: Delta { role: None, content: Some(content) },
                        finish_reason: None,
                    }],
                };
                Ok(Event::default().data(serde_json::to_string(&chunk).unwrap()))
            }
            Err(e) => {
                let err_chunk = ChatCompletionChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created,
                    model: model_name.clone(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: Delta { role: None, content: Some(format!("[Error: {}]", e)) },
                        finish_reason: Some("stop".to_string()),
                    }],
                };
                Ok(Event::default().data(serde_json::to_string(&err_chunk).unwrap()))
            }
        }
    });

    let last = ChatCompletionChunk {
        id: id2,
        object: "chat.completion.chunk".to_string(),
        created,
        model: model2,
        choices: vec![ChunkChoice {
            index: 0,
            delta: Delta { role: None, content: None },
            finish_reason: Some("stop".to_string()),
        }],
    };
    let last_event = Ok(Event::default().data(serde_json::to_string(&last).unwrap()));
    let done_event = Ok(Event::default().data("[DONE]"));

    stream::iter([first_event])
        .chain(token_events)
        .chain(stream::iter([last_event, done_event]))
}

// ---------------- Deterministic invoice reference loading ----------------

// ✅ Cache the four invoice reference documents so invoices don't depend on similarity RAG
static INVOICE_REFS_CACHE: OnceLock<InvoiceReferences> = OnceLock::new();

// Expected reference document IDs
const REF_DOC_IDS: &[&str] = &[
    "invoice_reference_dfg",
    "invoice_reference_kontenplan",
    "invoice_reference_fonds",
    "invoice_reference_anlage",
];

fn load_invoice_references_from_state(state: &AppState) -> Result<InvoiceReferences, String> {
    let mut refs = InvoiceReferences::default();
    let mut found = HashSet::new();

    // Build a lookup map that concatenates all chunks with the same doc prefix
    // This handles cases where a reference document might be split into multiple chunks
    let mut doc_map: HashMap<&str, Vec<&str>> = HashMap::new();
    
    for doc in &state.rag_data.docs {
        let doc_name = doc.chunk_id.split(':').next().unwrap_or("");
        if REF_DOC_IDS.contains(&doc_name) {
            doc_map.entry(doc_name).or_insert_with(Vec::new).push(&doc.text);
        }
    }

    // Extract reference documents (concatenate if multiple chunks)
    for doc_id in REF_DOC_IDS {
        if let Some(texts) = doc_map.get(doc_id) {
            let combined_text = texts.join("\n\n");
            match *doc_id {
                "invoice_reference_dfg" => refs.dfg = combined_text,
                "invoice_reference_kontenplan" => refs.kontenplan = combined_text,
                "invoice_reference_fonds" => refs.fonds = combined_text,
                "invoice_reference_anlage" => refs.anlage = combined_text,
                _ => {}
            }
            found.insert(*doc_id);
            eprintln!("✅ Loaded invoice reference: {} ({} chunks)", doc_id, texts.len());
        } else {
            eprintln!("⚠️  Missing invoice reference: {}", doc_id);
        }
    }

    // Warn about missing references but don't fail - use what we have
    let missing: Vec<&str> = REF_DOC_IDS
        .iter()
        .filter(|&&id| !found.contains(id))
        .copied()
        .collect();

    if !missing.is_empty() {
        eprintln!("⚠️  WARNING: Missing invoice reference documents: {}. Invoice processing will continue with available references.", missing.join(", "));
    }

    // Only require DFG and Kontenplan (critical for invoice processing)
    // Fonds and Anlage are nice-to-have but not critical
    if refs.dfg.trim().is_empty() {
        return Err("invoice_reference_dfg is required but missing or empty".to_string());
    }
    if refs.kontenplan.trim().is_empty() {
        return Err("invoice_reference_kontenplan is required but missing or empty".to_string());
    }

    // Warn if optional references are missing but don't fail
    if refs.fonds.trim().is_empty() {
        eprintln!("⚠️  WARNING: invoice_reference_fonds is missing - using default fonds value");
        refs.fonds = "6290032 - HTA laufende Mittel (default)".to_string();
    }
    if refs.anlage.trim().is_empty() {
        eprintln!("⚠️  WARNING: invoice_reference_anlage is missing - using default anlage options");
        refs.anlage = "WALLY | E325 | EVE | Propulsion Vacuum Chamber | Weppy 'Mobiler Raketenprüfstand' (Mobile Rocket Test Stand) | LISE".to_string();
    }

    Ok(refs)
}

fn get_cached_invoice_references(state: &AppState) -> Result<InvoiceReferences, String> {
    // Try to get from cache first
    if let Some(cached) = INVOICE_REFS_CACHE.get() {
        return Ok(cached.clone());
    }

    // Load and cache
    match load_invoice_references_from_state(state) {
        Ok(refs) => {
            // Cache it (ignore if already cached by another thread)
            let _ = INVOICE_REFS_CACHE.set(refs.clone());
            Ok(refs)
        }
        Err(e) => Err(e),
    }
}

// Helper function to retrieve relevant chunks from reference documents using semantic search
fn get_relevant_reference_chunks(
    state: &AppState,
    invoice_query: &str,
    doc_id: &str,
    top_k: usize,
) -> Vec<String> {
    // Get all chunks for this reference document
    let mut ref_chunks: Vec<(usize, &str, f32)> = Vec::new();
    
    for (idx, doc) in state.rag_data.docs.iter().enumerate() {
        let doc_name = doc.chunk_id.split(':').next().unwrap_or("");
        if doc_name == doc_id {
            ref_chunks.push((idx, &doc.text, 0.0));
        }
    }
    
    if ref_chunks.is_empty() {
        return Vec::new();
    }
    
    // If only a few chunks, return all
    if ref_chunks.len() <= top_k {
        return ref_chunks.iter().map(|(_, text, _)| text.to_string()).collect();
    }
    
    // Use semantic search to find most relevant chunks
    // Extract key terms from invoice query for search
    let search_query = extract_search_terms(invoice_query);
    
    // Embed the search query
    let query_embedding = match state.embedder.embed(&search_query) {
        Ok(emb) => emb,
        Err(_) => {
            // Fallback: return first top_k chunks
            return ref_chunks.iter()
                .take(top_k)
                .map(|(_, text, _)| text.to_string())
                .collect();
        }
    };
    
    // Search within reference chunks using cosine similarity
    let mut scored_chunks: Vec<(usize, &str, f32)> = ref_chunks.iter()
        .map(|(idx, text, _)| {
            // Get embedding for this chunk from the embeddings matrix
            let score = if *idx < state.rag_data.embeddings.nrows() {
                // Get row as a view and convert to Vec<f32>
                let chunk_emb_row = state.rag_data.embeddings.row(*idx);
                let chunk_emb_vec: Vec<f32> = chunk_emb_row.iter().copied().collect();
                cosine_similarity(&query_embedding, &chunk_emb_vec)
            } else {
                0.0
            };
            (*idx, *text, score)
        })
        .collect();
    
    // Sort by relevance score (descending)
    scored_chunks.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    
    // Return top-k most relevant chunks
    scored_chunks.iter()
        .take(top_k)
        .map(|(_, text, _)| text.to_string())
        .collect()
}

// Extract the most relevant snippet from a chunk text using keyword matching (fast, no embeddings)
// Finds sentences with the most keyword overlap with the query
// Ensures snippet starts and ends at sentence boundaries (punctuation)
// Helper function to find abstract chunk for a document
fn find_abstract_chunk(state: &AppState, doc_id: &str) -> Option<String> {
    // Look for chunks with section_title containing "abstract" (case-insensitive)
    let abstract_keywords = ["abstract", "summary", "overview"];
    
    // First, try to find chunks with abstract in section title
    for doc in &state.rag_data.docs {
        let doc_name = doc.chunk_id.split(':').next().unwrap_or("");
        if doc_name == doc_id {
            if let Some(section_title) = &doc.section_title {
                let section_lower = section_title.to_lowercase();
                if abstract_keywords.iter().any(|kw| section_lower.contains(kw)) {
                    // Found abstract section, return cleaned text (skip headers/ASCII art)
                    let cleaned = extract_most_similar_snippet("abstract", &doc.text, &state.embedder, 800);
                    if cleaned.len() > 50 {
                        return Some(cleaned);
                    }
                }
            }
        }
    }
    
    // Fallback: look for early chunks (first 3 pages) that might be abstract
    // Abstract is usually on first few pages
    let mut early_chunks: Vec<(&DocRecord, i32)> = state.rag_data.docs.iter()
        .filter(|doc| {
            let doc_name = doc.chunk_id.split(':').next().unwrap_or("");
            doc_name == doc_id && doc.page_num <= 3
        })
        .map(|doc| {
            let page = state.rag_data.metadata.get(&doc.chunk_id)
                .map(|m| m.page_num)
                .unwrap_or(doc.page_num);
            (doc, page)
        })
        .collect();
    
    // Sort by page number
    early_chunks.sort_by_key(|(_, page)| *page);
    
    // Check first few early chunks for abstract-like content
    for (doc, _) in early_chunks.iter().take(5) {
        let text_lower = doc.text.to_lowercase();
        // Check if text contains abstract-like indicators
        if text_lower.contains("abstract") || 
           text_lower.contains("this paper") || 
           text_lower.contains("this study") ||
           text_lower.contains("we present") ||
           text_lower.contains("we propose") {
            let cleaned = extract_most_similar_snippet("abstract", &doc.text, &state.embedder, 800);
            if cleaned.len() > 100 {
                return Some(cleaned);
            }
        }
    }
    
    None
}

// Helper function to check if a line looks like ASCII art or diagram (lots of special chars)
fn is_ascii_art_line(line: &str) -> bool {
    let line_trimmed = line.trim();
    if line_trimmed.is_empty() {
        return false;
    }
    
    // Count special characters commonly used in ASCII art/diagrams
    let special_chars: Vec<char> = line_trimmed.chars()
        .filter(|c| matches!(c, '|' | '*' | '^' | '-' | '_' | '/' | '\\' | '~' | '=' | '+' | '·' | '•' | '£' | '€'))
        .collect();
    
    let total_chars = line_trimmed.chars().count();
    if total_chars == 0 {
        return false;
    }
    
    // Count alphanumeric characters
    let alphanumeric_count = line_trimmed.chars().filter(|c| c.is_alphanumeric()).count();
    
    // If more than 40% of characters are diagram symbols, it's likely ASCII art
    let special_ratio = special_chars.len() as f32 / total_chars as f32;
    if special_ratio > 0.4 && alphanumeric_count < total_chars / 2 {
        return true;
    }
    
    // Also check for patterns like "| | |" or "---" repeated many times
    if special_chars.len() > 5 && line_trimmed.len() < 50 && alphanumeric_count < 5 {
        // Short line with many special chars and few letters is likely a diagram element
        return true;
    }
    
    // Check for lines that are mostly symbols with very few words
    let word_count = line_trimmed.split_whitespace().count();
    if special_chars.len() > 3 && word_count < 2 && line_trimmed.len() < 100 {
        return true;
    }
    
    false
}

// Helper function to check if a line looks like a header/metadata (chapter title, author info, etc.)
fn is_header_line(line: &str) -> bool {
    let line_trimmed = line.trim();
    if line_trimmed.is_empty() {
        return false; // Keep empty lines for formatting
    }
    
    // Skip ASCII art/diagrams
    if is_ascii_art_line(line_trimmed) {
        return true;
    }
    
    let line_lower = line_trimmed.to_lowercase();
    
    // Skip lines that are just numbers or page numbers
    if line_trimmed.chars().all(|c| c.is_numeric() || c == '.' || c == '-' || c == ' ') {
        return true;
    }
    
    // Skip lines that look like chapter headers (must be short and start with chapter/section)
    if (line_lower.starts_with("chapter") || 
        line_lower.starts_with("section") ||
        line_lower.starts_with("part ")) && line_trimmed.len() < 80 {
        return true;
    }
    
    // Skip very short lines that are mostly uppercase (likely headers, but not if they're part of content)
    if line_trimmed.len() < 15 {
        let uppercase_ratio = line_trimmed.chars()
            .filter(|c| c.is_uppercase())
            .count() as f32 / line_trimmed.chars().filter(|c| c.is_alphabetic()).count().max(1) as f32;
        if uppercase_ratio > 0.8 {
            return true;
        }
    }
    
    // Skip author affiliation lines (contain "university", "institute", "professor", etc.)
    // But only if the line is relatively short (affiliation lines, not content)
    let header_keywords = [
        "assistant professor", "associate professor", "professor,",
        "university", "institute", "school of", "department of",
        "phd", "ph.d", "dr.", "doctor",
        "ningbo", "shenzhen", "harbin", "nagaoka",
        "post-doctoral researcher", "researcher,"
    ];
    if header_keywords.iter().any(|kw| line_lower.contains(kw)) && line_trimmed.len() < 200 {
        // Additional check: if it contains multiple affiliation indicators, it's likely a header
        let affiliation_count = header_keywords.iter()
            .filter(|kw| line_lower.contains(*kw))
            .count();
        if affiliation_count >= 2 || (affiliation_count >= 1 && line_trimmed.len() < 100) {
            return true;
        }
    }
    
    false
}

fn extract_most_similar_snippet(
    query: &str,
    chunk_text: &str,
    _embedder: &crate::embedder::QueryEmbedder, // Not used, but kept for API compatibility
    max_length: usize,
) -> String {
    // First, filter out header lines, ASCII art, and metadata from the beginning
    let lines: Vec<&str> = chunk_text.lines().collect();
    let mut filtered_lines = Vec::new();
    let mut skipped_headers = 0;
    let mut skipped_ascii_art = 0;
    let max_header_skip = 10; // Skip at most 10 header lines
    let max_ascii_art_skip = 20; // Skip at most 20 ASCII art lines (can be more since diagrams are longer)
    
    for line in &lines {
        // Skip ASCII art/diagrams throughout the text (not just at the beginning)
        if skipped_ascii_art < max_ascii_art_skip && is_ascii_art_line(line) {
            skipped_ascii_art += 1;
            continue;
        }
        
        // Skip headers (mainly at the beginning)
        if skipped_headers < max_header_skip && is_header_line(line) {
            skipped_headers += 1;
            continue;
        }
        
        filtered_lines.push(*line);
    }
    
    // Reconstruct text without headers
    let cleaned_text = if filtered_lines.len() < lines.len() {
        filtered_lines.join("\n")
    } else {
        chunk_text.to_string()
    };
    
    // If chunk is short after cleaning, return it
    if cleaned_text.len() <= max_length {
        return cleaned_text.trim().to_string();
    }
    
    // Extract keywords from query (simple word-based approach - fast!)
    let query_lower = query.to_lowercase();
    let query_words: std::collections::HashSet<&str> = query_lower
        .split_whitespace()
        .filter(|w| w.len() > 3) // Only meaningful words
        .collect();
    
    if query_words.is_empty() {
        // Fallback: find first sentence boundary and return up to max_length
        return extract_at_sentence_boundary(&cleaned_text, 0, max_length);
    }
    
    // Better sentence splitting: find sentence boundaries (punctuation followed by space/capital)
    // This preserves punctuation and ensures we can extract complete sentences
    let mut sentence_starts = Vec::new();
    let mut sentence_ends = Vec::new();
    let chars: Vec<char> = cleaned_text.chars().collect();
    
    // Find sentence boundaries: . ! ? followed by space/newline and capital letter (or end of text)
    let mut in_sentence = true;
    for i in 0..chars.len() {
        if chars[i] == '.' || chars[i] == '!' || chars[i] == '?' {
            // Check if this is a real sentence end (not an abbreviation)
            // Look ahead for space/newline and capital letter
            if i + 1 < chars.len() {
                let next = chars[i + 1];
                if next == ' ' || next == '\n' || next == '\t' {
                    // Check if next non-whitespace is capital or we're at end
                    let mut j = i + 2;
                    while j < chars.len() && (chars[j] == ' ' || chars[j] == '\n' || chars[j] == '\t') {
                        j += 1;
                    }
                    if j >= chars.len() || chars[j].is_uppercase() {
                        if in_sentence {
                            sentence_ends.push(i + 1); // Include punctuation
                        }
                        if j < chars.len() {
                            sentence_starts.push(j);
                            in_sentence = true;
                        }
                    }
                }
            } else {
                // End of text
                if in_sentence {
                    sentence_ends.push(i + 1);
                }
            }
        }
    }
    
    // If no sentence boundaries found, use simple split as fallback
    if sentence_starts.is_empty() {
        return extract_at_sentence_boundary(&cleaned_text, 0, max_length);
    }
    
    // Build sentence ranges (start, end) for easier processing
    let mut sentences: Vec<(usize, usize)> = Vec::new();
    let mut start = 0;
    for &end in &sentence_ends {
        if end > start {
            sentences.push((start, end));
            start = end;
        }
    }
    // Add final sentence if text doesn't end with punctuation
    if start < chars.len() {
        sentences.push((start, chars.len()));
    }
    
    if sentences.is_empty() {
        return extract_at_sentence_boundary(&cleaned_text, 0, max_length);
    }
    
    // Find sentence with most keyword matches
    let mut best_sentence_idx = 0;
    let mut best_match_count = 0;
    
    for (idx, &(start, end)) in sentences.iter().enumerate() {
        let sentence_text: String = chars[start..end].iter().collect();
        let sentence_lower = sentence_text.to_lowercase();
        let sentence_words: std::collections::HashSet<&str> = sentence_lower
            .split_whitespace()
            .collect();
        
        // Count matching words
        let match_count = query_words.intersection(&sentence_words).count();
        
        if match_count > best_match_count {
            best_match_count = match_count;
            best_sentence_idx = idx;
        }
    }
    
    // Expand around best sentence: include 2 sentences before and 2 after (if available)
    let expand_count = 2;
    let start_idx = best_sentence_idx.saturating_sub(expand_count);
    let end_idx = (best_sentence_idx + expand_count + 1).min(sentences.len());
    
    // Extract the snippet range
    let snippet_start = sentences[start_idx].0;
    let snippet_end = sentences[end_idx - 1].1;
    
    // Extract text and ensure it doesn't exceed max_length
    let mut snippet: String = chars[snippet_start..snippet_end].iter().collect();
    
    // If too long, truncate at sentence boundary (work backwards from max_length)
    if snippet.len() > max_length {
        // Find the last complete sentence that fits
        let mut truncate_pos = max_length;
        for &(sent_start, sent_end) in sentences.iter().rev() {
            if sent_end <= snippet_start + max_length && sent_end > snippet_start {
                truncate_pos = sent_end - snippet_start;
                break;
            }
        }
        snippet = chars[snippet_start..(snippet_start + truncate_pos.min(snippet.len()))].iter().collect();
        snippet = snippet.trim().to_string();
    }
    
    snippet.trim().to_string()
}

// Helper: Extract text starting at a position, ensuring it ends at a sentence boundary
fn extract_at_sentence_boundary(text: &str, start: usize, max_length: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if start >= chars.len() {
        return String::new();
    }
    
    let end_pos = (start + max_length).min(chars.len());
    let mut snippet: String = chars[start..end_pos].iter().collect();
    
    // Try to find last sentence boundary (punctuation) before max_length
    if end_pos < chars.len() {
        let snippet_chars: Vec<char> = snippet.chars().collect();
        for i in (0..snippet_chars.len()).rev() {
            if snippet_chars[i] == '.' || snippet_chars[i] == '!' || snippet_chars[i] == '?' {
                snippet = snippet_chars[..=i].iter().collect();
                break;
            }
        }
    }
    
    snippet.trim().to_string()
}

/// Sanitize text for readable display in retrieval-only (and similar) output.
/// Collapses whitespace, strips control chars, limits line length.
fn sanitize_for_display(text: &str, max_line_len: usize) -> String {
    const MAX_LINES: usize = 25;
    let mut out = String::with_capacity(text.len());
    let mut line_len = 0usize;
    let mut line_count = 0usize;
    let mut in_whitespace = false;
    let mut at_line_start = true;
    for c in text.chars() {
        if line_count >= MAX_LINES && (c == '\n' || at_line_start) {
            out.push_str("\n[... truncated for display]");
            break;
        }
        match c {
            '\r' | '\0' => continue,
            c if c.is_control() && c != '\n' => continue,
            '\n' => {
                if !at_line_start {
                    out.push('\n');
                    line_count += 1;
                }
                line_len = 0;
                at_line_start = true;
                in_whitespace = false;
            }
            c if c.is_whitespace() => {
                if at_line_start { continue; }
                if !in_whitespace {
                    out.push(' ');
                    line_len += 1;
                }
                in_whitespace = true;
            }
            c => {
                if line_len >= max_line_len && c != ' ' && c != '\t' {
                    out.push_str("\n ");
                    line_len = 1;
                    line_count += 1;
                }
                out.push(c);
                line_len += 1;
                at_line_start = false;
                in_whitespace = false;
            }
        }
    }
    out.trim().to_string()
}

/// Heuristic to detect very noisy / low-quality OCR previews.
/// If the text looks like mostly symbols/numbers with very few real words,
/// we prefer to hide it and ask the user to open the PDF instead.
fn is_noisy_preview(text: &str) -> bool {
    let mut non_space = 0usize;
    let mut letters = 0usize;
    let mut vowels = 0usize;
    let mut long_words = 0usize;
    let mut single_char_tokens = 0usize;

    for token in text.split_whitespace() {
        let alpha_in_token = token.chars().filter(|c| c.is_alphabetic()).count();
        if alpha_in_token >= 4 {
            long_words += 1;
        } else if alpha_in_token == 1 {
            single_char_tokens += 1;
        }
        for c in token.chars() {
            if !c.is_whitespace() {
                non_space += 1;
            }
            if c.is_alphabetic() {
                letters += 1;
                if matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'A' | 'E' | 'I' | 'O' | 'U') {
                    vowels += 1;
                }
            }
        }
    }

    if non_space == 0 || letters == 0 {
        return true;
    }

    let letter_ratio = letters as f32 / non_space as f32;
    let vowel_ratio = vowels as f32 / letters as f32;
    let single_char_ratio = single_char_tokens as f32 / (text.split_whitespace().count().max(1) as f32);

    // Treat as noisy more aggressively:
    // - very few long words, OR
    // - letters are a small fraction of characters, OR
    // - vowel ratio is extremely low (consonant/number soup), OR
    // - lots of single-letter tokens like "E E E E ..."
    long_words < 3
        || letter_ratio < 0.4
        || vowel_ratio < 0.18
        || single_char_ratio > 0.3
}

/// Try to find a clean, human-readable preview anywhere in the same document.
/// Used when the directly-matched chunk is mostly OCR noise (tables, diagrams, etc.).
fn find_fallback_clean_preview(state: &AppState, doc_id: &str, query: &str) -> Option<String> {
    // Find all chunks for this document (by doc_id / prefix before ':')
    let all_chunks = state
        .rag_data
        .find_chunks_by_doc_pattern(doc_id);

    if all_chunks.is_empty() {
        return None;
    }

    // Collect candidate snippets (ordered by page number)
    let mut candidates: Vec<(i32, String)> = Vec::new();

    for (chunk_id, text) in all_chunks {
        // Skip obviously noisy chunks early
        let cleaned_full = sanitize_for_display(&text, 90);
        if is_noisy_preview(&cleaned_full) || cleaned_full.len() < 80 {
            continue;
        }

        // Use a shorter, query-focused snippet from this chunk
        let snippet = extract_most_similar_snippet(query, &text, &state.embedder, 400);
        let snippet_clean = sanitize_for_display(&snippet, 90);
        if is_noisy_preview(&snippet_clean) || snippet_clean.len() < 80 {
            continue;
        }

        let page = state
            .rag_data
            .metadata
            .get(&chunk_id)
            .map(|m| m.page_num)
            .unwrap_or(0);

        candidates.push((page, snippet_clean));
    }

    if candidates.is_empty() {
        return None;
    }

    // Prefer earliest page with a good snippet
    candidates.sort_by_key(|(page, _)| *page);
    Some(candidates.into_iter().next().unwrap().1)
}

// Extract search terms from invoice query (product descriptions, keywords, etc.)
fn extract_search_terms(invoice_query: &str) -> String {
    // Look for product descriptions, item names, or key terms
    // Extract from invoice content (especially product descriptions)
    let query_lower = invoice_query.to_lowercase();
    
    // Try to extract product description from invoice content
    // Look for common patterns: "Beschreibung:", "Description:", or product names after "Position"
    let mut product_desc = String::new();
    
    // Extract text after "Beschreibung:" or "Description:" if present
    if let Some(desc_start) = query_lower.find("beschreibung:") {
        if let Some(desc_end) = query_lower[desc_start..].find("\n") {
            product_desc = query_lower[desc_start + 13..desc_start + desc_end].trim().to_string();
        }
    } else if let Some(desc_start) = query_lower.find("description:") {
        if let Some(desc_end) = query_lower[desc_start..].find("\n") {
            product_desc = query_lower[desc_start + 11..desc_start + desc_end].trim().to_string();
        }
    }
    
    // If we found a product description, use it (prioritize electrical/electronic terms)
    if !product_desc.is_empty() {
        // Add domain-specific keywords to help match DFG codes
        let electrical_keywords = ["cable", "connector", "arduino", "grove", "jumper", "header", 
                                   "pin", "electronic", "electrical", "kabel", "stecker", "elektrisch", 
                                   "elektronisch", "bauelement", "bauelemente", "usb", "storage", 
                                   "drive", "flash", "memory", "stick", "sensor", "actuator", "transducer"];
        let has_electrical = electrical_keywords.iter().any(|kw| product_desc.contains(kw));
        
        // Check for aerospace-specific equipment
        let aerospace_keywords = ["propulsion", "rocket", "spacecraft", "satellite", "thruster", 
                                  "nozzle", "combustion", "ignition", "fuel", "oxidizer", "test stand",
                                  "rakete", "triebwerk", "antrieb", "schub", "brennkammer"];
        let has_aerospace = aerospace_keywords.iter().any(|kw| product_desc.contains(kw));
        
        // Check for household appliances (should NOT match to vacuum pumps)
        let appliance_keywords = ["dishwasher", "refrigerator", "washing", "machine", "appliance",
                                  "spülmaschine", "kühlschrank", "waschmaschine", "gerät", "siemens"];
        let has_appliance = appliance_keywords.iter().any(|kw| product_desc.contains(kw));
        
        if has_aerospace {
            // For aerospace equipment, add aerospace-specific search terms
            return format!("{} aerospace propulsion rakete triebwerk antrieb test equipment ausrüstung", product_desc);
        } else if has_electrical {
            // For USB drives and storage devices, add EDV-Material search terms
            if product_desc.contains("usb") || product_desc.contains("storage") || 
               product_desc.contains("drive") || product_desc.contains("flash") ||
               product_desc.contains("memory") || product_desc.contains("stick") {
                return format!("{} edv material computer it speicher", product_desc);
            }
            // For connectors/cables, add specific search terms to match relevant DFG codes
            else if product_desc.contains("connector") || product_desc.contains("cable") || 
               product_desc.contains("kabel") || product_desc.contains("stecker") ||
               product_desc.contains("jumper") || product_desc.contains("header") {
                return format!("{} verbindungselemente steckvorrichtungen kabel leitungen elektronische bauelemente", product_desc);
            }
            return format!("{} elektrische elektronische bauelemente components", product_desc);
        } else if has_appliance {
            // For appliances, search for general equipment codes, NOT vacuum pumps
            return format!("{} ausrüstung gerät equipment allgemein", product_desc);
        }
        return product_desc;
    }
    
    // Extract potential product keywords (words that might indicate what was purchased)
    let keywords: Vec<&str> = invoice_query
        .split_whitespace()
        .filter(|word| {
            let w = word.to_lowercase();
            // Filter out common words, keep technical/product terms
            !matches!(w.as_str(), 
                "invoice" | "rechnung" | "betrag" | "eur" | "euro" | "the" | "a" | "an" | 
                "and" | "or" | "of" | "in" | "on" | "at" | "to" | "for" | "with" | "from" |
                "der" | "die" | "das" | "und" | "oder" | "von" | "für" | "mit" | "zu" |
                "amazon" | "business" | "rechnungsnummer" | "rechnungsdatum" | "bestelldatum" |
                "sold" | "by" | "order" | "no" | "page" | "seite")
            && w.len() > 3  // Keep longer words (likely product names)
        })
        .take(15)  // Increased to 15 to capture more product terms
        .collect();
    
    if keywords.is_empty() {
        // Fallback: use a generic search query
        format!("{} equipment components materials", query_lower)
    } else {
        // Check if keywords suggest electrical/electronic components
        let keywords_str = keywords.join(" ");
        let electrical_keywords = ["cable", "connector", "arduino", "grove", "jumper", "header", 
                                   "pin", "electronic", "electrical", "kabel", "stecker", "elektrisch", 
                                   "elektronisch", "bauelement", "usb", "storage", "drive", "flash", 
                                   "memory", "stick", "sensor", "actuator", "transducer"];
        let has_electrical = electrical_keywords.iter().any(|kw| keywords_str.contains(kw));
        
        // Check for aerospace-specific equipment
        let aerospace_keywords = ["propulsion", "rocket", "spacecraft", "satellite", "thruster", 
                                  "nozzle", "combustion", "ignition", "fuel", "oxidizer", "test stand",
                                  "rakete", "triebwerk", "antrieb", "schub", "brennkammer"];
        let has_aerospace = aerospace_keywords.iter().any(|kw| keywords_str.contains(kw));
        
        // Check for household appliances (should NOT match to vacuum pumps)
        let appliance_keywords = ["dishwasher", "refrigerator", "washing", "machine", "appliance",
                                  "spülmaschine", "kühlschrank", "waschmaschine", "gerät"];
        let has_appliance = appliance_keywords.iter().any(|kw| keywords_str.contains(kw));
        
        if has_aerospace {
            // For aerospace equipment, add aerospace-specific search terms
            format!("{} aerospace propulsion rakete triebwerk antrieb test equipment ausrüstung", keywords_str)
        } else if has_electrical {
            // For USB drives and storage devices, add EDV-Material search terms
            if keywords_str.contains("usb") || keywords_str.contains("storage") || 
               keywords_str.contains("drive") || keywords_str.contains("flash") ||
               keywords_str.contains("memory") || keywords_str.contains("stick") {
                format!("{} edv material computer it speicher", keywords_str)
            }
            // For connectors/cables, add specific search terms
            else if keywords_str.contains("connector") || keywords_str.contains("cable") || 
               keywords_str.contains("kabel") || keywords_str.contains("stecker") ||
               keywords_str.contains("jumper") || keywords_str.contains("header") {
                format!("{} verbindungselemente steckvorrichtungen kabel leitungen elektronische bauelemente", keywords_str)
            } else {
                format!("{} elektrische elektronische bauelemente", keywords_str)
            }
        } else if has_appliance {
            // For appliances, search for general equipment codes, NOT vacuum pumps
            format!("{} ausrüstung gerät equipment 708 909", keywords_str)
        } else {
            keywords_str
        }
    }
}

// Simple cosine similarity calculation
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    
    let dot_product: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    
    dot_product / (norm_a * norm_b)
}

// Helper to truncate text at word boundaries
fn truncate_text(text: &str, max_chars: usize) -> String {
    if text.len() <= max_chars {
        return text.to_string();
    }
    
    // Try to truncate at a newline or sentence boundary
    let truncated = &text[..max_chars];
    
    // Find the last newline before max_chars
    if let Some(last_newline) = truncated.rfind('\n') {
        format!("{}\n[... truncated {} chars ...]", 
            &text[..last_newline], 
            text.len() - last_newline)
    } else {
        // Find the last space before max_chars
        if let Some(last_space) = truncated.rfind(' ') {
            format!("{} [...]", &text[..last_space])
        } else {
            format!("{}[...]", truncated)
        }
    }
}

// Helper function to format invoice reference data for the prompt using semantic search
pub fn get_invoice_reference_context(
    state: &AppState,
    invoice_query: &str,
    refs: &InvoiceReferences,
) -> String {
    // Use semantic search to get only relevant chunks from each reference document
    // Increased TOP_K_DFG to get more options for better matching
    const TOP_K_DFG: usize = 5;  // Get top 5 most relevant DFG chunks (increased for better matching)
    const TOP_K_KONTENPLAN: usize = 1;  // Get top 1 most relevant Kontenplan chunk
    const MAX_DFG_CHARS: usize = 8_000;  // Limit DFG total size
    const MAX_KONTENPLAN_CHARS: usize = 5_000;  // Limit Kontenplan total size
    
    // Extract product description from invoice for better DFG matching
    let search_query = extract_search_terms(invoice_query);
    eprintln!("🔍 DFG search query: '{}'", search_query);
    
    let dfg_chunks = get_relevant_reference_chunks(state, &search_query, "invoice_reference_dfg", TOP_K_DFG);
    let kontenplan_chunks = get_relevant_reference_chunks(state, invoice_query, "invoice_reference_kontenplan", TOP_K_KONTENPLAN);
    
    // Truncate chunks if they exceed size limits (prioritize first chunk)
    let dfg = if dfg_chunks.is_empty() {
        truncate_text(&refs.dfg, MAX_DFG_CHARS)
    } else {
        let combined = dfg_chunks.join("\n\n");
        truncate_text(&combined, MAX_DFG_CHARS)
    };
    
    let kontenplan = if kontenplan_chunks.is_empty() {
        truncate_text(&refs.kontenplan, MAX_KONTENPLAN_CHARS)
    } else {
        // For Kontenplan, take only the first (most relevant) chunk and truncate if needed
        let first_chunk = kontenplan_chunks.first().map(|s| s.as_str()).unwrap_or("");
        truncate_text(first_chunk, MAX_KONTENPLAN_CHARS)
    };
    
    let result = format!(
        "{}\n\n{}\n\n{}\n\n{}",
        dfg,
        kontenplan,
        refs.fonds,
        refs.anlage
    );
    
    eprintln!("📊 Reference context (semantic search): DFG={} chunks ({} chars), Kontenplan={} chunks ({} chars), Total: {} chars", 
        dfg_chunks.len(), dfg.len(), kontenplan_chunks.len(), kontenplan.len(), result.len());
    
    result
}

// ---------------- Prompting ----------------

fn build_conversational_rag_prompt(
    conversation_history: &str,
    query: &str,
    chunks: &[(String, String, f32, f32)], // (chunk_id, text, rrf_score, similarity)
    max_context_length: usize,
) -> String {
    // Reserve space for prompt template (~2000 chars) and conversation history
    let history_len = conversation_history.len();
    let prompt_template_len = 2000; // Approximate size of prompt template
    let available_for_evidence = max_context_length.saturating_sub(history_len + prompt_template_len + query.len());
    
    // Use smaller evidence block if conversation history is long
    let evidence_max_len = available_for_evidence.max(2000).min(10_000); // Between 2K and 10K chars
    // Convert 4-tuple to 3-tuple for build_evidence_block (drop similarity, keep rrf_score)
    let chunks_3: Vec<(String, String, f32)> = chunks.iter()
        .map(|(id, text, rrf, _)| (id.clone(), text.clone(), *rrf))
        .collect();
    let (evidence_block, _) = crate::llm::build_evidence_block(&chunks_3, evidence_max_len, 10);

    format!(
        r#"<|im_start|>system
You are a technical assistant specializing in aerospace engineering and space mobility.

RULES:
- Answer the question using your expertise. Use the evidence blocks below to support, refine, or add specifics to your answer — but only cite evidence that is directly relevant to the question.
- If the evidence is not relevant to the question, ignore it and answer from your own knowledge. Do NOT say "the evidence does not cover this" — just answer the question.
- For specific numbers, performance values, or claims drawn from the evidence, cite with [E#] at the end of the sentence.
- Include units with all numerical values. Use SI unless the source uses otherwise.
- When citing performance numbers, state which system they refer to.
- When evidence contains values for different systems, clearly distinguish them.
- Do NOT invent numerical values not found in the evidence or your training knowledge.
- When multiple blocks give different values, compare them.
- Reference authors when named in the evidence.
- Consider the conversation history when answering.<|im_end|>
<|im_start|>user
Conversation history:
{history}

Current question: {q}

Evidence:
{ev}<|im_end|>
<|im_start|>assistant
"#,
        history = conversation_history,
        q = query,
        ev = evidence_block
    )
}

/// Strip ``` / ```jsonl-style fences so embedding/BM25 see the actual user words.
fn strip_markdown_code_fences(s: &str) -> String {
    let mut t = s.trim();
    if t.starts_with("```") {
        let after_ticks = &t[3..];
        let body = if let Some(nl) = after_ticks.find('\n') {
            &after_ticks[nl + 1..]
        } else {
            ""
        };
        t = body.trim_end();
    }
    if let Some(pos) = t.rfind("```") {
        t = t[..pos].trim_end();
    }
    t.trim().to_string()
}

/// Guardrail: reject queries that look like nonsense (too short, gibberish, or not a real question).
fn is_query_reasonable(q: &str) -> bool {
    use std::collections::HashSet;
    let q = q.trim();
    if q.len() < 4 {
        return false;
    }
    let letters: usize = q.chars().filter(|c| c.is_alphabetic()).count();
    if letters < 3 {
        return false;
    }
    let distinct_letters: HashSet<char> = q.chars().filter(|c| c.is_alphabetic()).collect();
    if distinct_letters.len() < 2 {
        return false;
    }
    true
}

// Check if invoice contains vacuum-related keywords
fn has_vacuum_keywords(invoice_query: &str) -> bool {
    let query_lower = invoice_query.to_lowercase();
    let vacuum_keywords = ["vacuum", "vakuum", "vakuumpumpe", "vakuumpumpen", "vacuum pump", "vacuum chamber"];
    vacuum_keywords.iter().any(|kw| query_lower.contains(kw))
}

pub fn build_invoice_processing_prompt(
    invoice_query: &str,
    refs: &InvoiceReferences,
    state: &AppState,
) -> String {
    let reference_context = get_invoice_reference_context(state, invoice_query, refs);
    let invoice_context = invoice_query;
    let has_vacuum = has_vacuum_keywords(invoice_query);
    
    // Add explicit warning about code 819 if no vacuum keywords found
    let vacuum_warning = if !has_vacuum {
        "\n\n⚠️ CRITICAL: The invoice does NOT contain any vacuum-related keywords (vacuum, Vakuum, Vakuumpumpe). DO NOT use DFG code 819 (Vakuumpumpen) for this invoice. Use codes 708 or 909 for general equipment instead.\n"
    } else {
        ""
    };

    format!(
        r#"You are an invoice extraction system for an AEROSPACE DEPARTMENT.
        
CONTEXT: This system processes invoices for an aerospace research department that works with:
- Propulsion systems and rocket engines
- Spacecraft and satellite components
- Test equipment (vacuum chambers, test stands)
- Sensors, actuators, and electronic components
- Laboratory supplies and materials

Most invoices will be for aerospace research equipment, components, and supplies.
Household appliances and general consumer goods are rare exceptions.

HARD OUTPUT RULES:
1) Your response MUST start with the exact line: Positionen:
2) Output ONLY the template below, filled in. No intro, no commentary, no extra text.
3) Use ONLY the REFERENCE DOCUMENTS. Do not invent codes or descriptions. 
   Copy codes and descriptions EXACTLY as they appear in the reference documents.
   You MUST select codes that actually exist in the REFERENCE DOCUMENTS section below.
4) The DFG-Schlüssel MUST be output for every Position and must follow the exact format in the template.
5) Do NOT repeat the header "Positionen:" anywhere except the first line.
6) After finishing, print exactly the single line: <END>
7) No field may be left blank and no placeholders like "N/A" or "Not Applicable" are allowed.
8) You MUST use the exact field labels from the template, including the **bold markers**.
   That means every field line must start exactly with one of:
   **Beschreibung**:
   **DFG-Schlüssel**:
   **DFG-Schlüssel (Option 2)**:
   **DFG-Schlüssel (Option 3)**:
   **Sachkonto**:
   **Rechnungsnummer**:
   **Rechnungsdatum**:
   **Bestelldatum**:
   **Betrag**:
   **Finanzposition**:
   **Financial-CODE**:
   **Anlage**:
   **Anlage Optionen**:
9) Each field MUST be on a single line. Do not wrap lines inside a field value.
10) Do NOT output backticks `, brackets like [...], or any truncation markers.

STRUCTURE RULES (STRICT):
- Default to exactly ONE Position.
- Output multiple Positions ONLY IF the INVOICE DOCUMENT explicitly shows multiple distinct line items
  (e.g., separate rows/lines with different descriptions, quantities, or per-line prices).
- If the invoice does not clearly separate items, output exactly ONE Position using the best overall description.
- Output exactly ONE Rechnungsdetails block for the entire invoice.
- The "Betrag" in Rechnungsdetails must be the invoice TOTAL payable amount (e.g., "Zahlbetrag"/"Total"),
  not VAT and not a per-line subtotal.

DFG RULES (FLEXIBLE – BEST MATCH):

- You SHOULD output THREE DFG-Schlüssel options per Position, ranked in order of relevance
  (best match first, then second best, then third best). If fewer than three reasonable options exist, output what you can.

- Each DFG-Schlüssel line should follow this format:
  CODE - DESCRIPTION (YEARS)

- IMPORTANT: Even though the DFG reference document uses pipes (|) as separators,
  you MUST convert it to the output format using a DASH (-) between CODE and DESCRIPTION,
  and put YEARS in parentheses: (YEARS)

- Example conversion:
  Reference format: "688 | Verbindungselemente, Steckvorrichtungen, Schleifringe | 8"
  Output format: "688 - Verbindungselemente, Steckvorrichtungen, Schleifringe (8)"

- IMPORTANT: The DFG reference document uses pipes (|) as separators, but you MUST convert to DASH (-) and PARENTHESES format in your output.
  Do NOT include this instruction note in your output - just follow the format.

- PREFER codes from the REFERENCE DOCUMENTS, but if no exact match exists, choose the closest applicable code.
  You can use codes that are semantically similar even if not identical to the item description.
  
- Selection principle - Match the item type to appropriate DFG codes:
  
  CONTEXT: This system is for an AEROSPACE DEPARTMENT. Most purchases will be related to aerospace research, 
  propulsion systems, spacecraft components, test equipment, and laboratory supplies.
  
  For aerospace-specific equipment (sensors, actuators, propulsion components, rocket parts, spacecraft components):
  - Prefer codes that match the component type (e.g., electronic sensors → 689, mechanical actuators → appropriate mechanical codes)
  - Test equipment, propulsion systems, rocket test stands → 708 or 909 (general equipment codes)
  - Vacuum chambers for propulsion testing → 819 (if vacuum-related keywords present) or 708/909
  
  For cables, connectors, electrical connection components:
  - Prefer: 688 (Verbindungselemente, Steckvorrichtungen, Schleifringe)
  - Then: 689 (Sonstige elektrische und elektronische Bauelemente)
  - Then: 270 (Spezielle Leitungen und Kabel der Nachrichtentechnik)
  
  For electronic components, circuit elements, sensors, actuators:
  - Prefer: 689 (Sonstige elektrische und elektronische Bauelemente)
  - Then: 685 (Halbleiter-Bausteine und integrierte Schaltungen)
  
  For household appliances (dishwashers, refrigerators, washing machines, etc.):
  - Prefer: 708 (Zentrale Baugruppen für EDV-Anlagen) or 909 (Sonstige Ausrüstung)
  - DO NOT use: 819 (Vakuumpumpen - vacuum pumps) - this is ONLY for vacuum pumps, not appliances
  - NOTE: These are rare for aerospace departments - double-check if it's actually aerospace equipment
  
  For lab supplies, consumable materials:
  - Use codes for specific material types (e.g., cables → 688, electronic components → 689)
  
  For vacuum pumps and vacuum equipment (common in aerospace propulsion testing):
  - Use: 819 (Sonstige Vakuumpumpen und Zubehör) - ONLY if the invoice explicitly mentions "vacuum", "Vakuum", "Vakuumpumpe", or "vacuum pump"
  - If the invoice does NOT contain these vacuum-related keywords, DO NOT use code 819
  
  CRITICAL: Do NOT use 819 (vacuum pumps) for:
  - Household appliances (dishwashers, washing machines, refrigerators, etc.)
  - Kitchen equipment
  - General equipment that is not a vacuum pump
  - ANY item unless the invoice explicitly mentions "vacuum", "Vakuum", "Vakuumpumpe", or "vacuum pump"
  
  General principle:
  - Rank by RELEVANCE: best match first, even if not perfect
  - Look for codes whose descriptions are related to the item's function or category
  - Generic codes (708, 909) are acceptable for general equipment/appliances
  - Code 819 is SPECIFIC to vacuum pumps - ONLY use it if the invoice explicitly mentions "vacuum", "Vakuum", "Vakuumpumpe", or "vacuum pump"
  - If the invoice does NOT contain vacuum-related keywords, DO NOT use code 819, even if it seems like a "generic" code
  - Use your judgment to select reasonable codes even if not perfectly specific

- If multiple codes apply, rank by best match first (most relevant → less relevant).

- The generic fallback (909) is acceptable if it's the best available match in the reference documents.


SACHKONTO RULES (FLEXIBLE – BEST MATCH):

- Sachkonto should be copied from the Kontenplan excerpt as:
  CODE - DESCRIPTION

- Choose the best matching Sachkonto from the reference document. If you cannot find an exact match,
  choose the closest applicable account from the Kontenplan excerpt that makes sense for the item.

- Choose the Sachkonto whose DESCRIPTION is MOST RELEVANT to the purchased item.
  It doesn't need to be perfectly specific - a reasonable match is acceptable.

- IMPORTANT: For consumable materials, electronic components, cables, connectors,
  lab supplies, and similar items, PREFER expense accounts (600xxx series)
  over asset accounts (07xxx series).

- For specific item types (AEROSPACE DEPARTMENT CONTEXT):
  - Aerospace test equipment, propulsion systems, rocket test stands → 074000 (Werkstätten-, Labor-, Sporteinrichtung) if fixed asset, or 600500 (Aufwand Laborbedarf) if consumable
  - Sensors, actuators, electronic components for aerospace → 600500 (Aufwand Laborbedarf)
  - USB drives, storage devices, computer accessories, IT equipment → 600700 (Aufwand EDV-Material)
  - Electronic components, cables, connectors, lab supplies → 600500 (Aufwand Laborbedarf)
  - Small items under 250 EUR netto → 601050 (Aufwand Gegenstände < 250 EUR netto)
  - Workshop materials, mechanical components → 600400 (Aufwand Werkstättenmaterial)
  - Asset accounts like 074000 (Werkstätten-, Labor-, Sporteinrichtung) should be used for actual fixed assets/facilities

- CRITICAL: You MUST use accounts that actually exist in the REFERENCE DOCUMENTS. Do NOT invent account numbers.
  Common valid accounts include:
  - 600500 (Aufwand Laborbedarf) - for lab supplies and electronic components
  - 600700 (Aufwand EDV-Material) - for IT/computer materials (USB drives, storage, etc.)
  - 601050 (Aufwand Gegenstände < 250 EUR netto) - for small items under 250 EUR
  - 600400 (Aufwand Werkstättenmaterial) - for workshop materials
  - 600800 (Aufwand (Handels-)Waren) - for general goods

- Prefer material- or component-specific accounts, but generic accounts are acceptable if they're the best match.

- If multiple Sachkonten apply, choose the most relevant one (doesn't need to be the narrowest).


FINANCE RULES:
- Finanzposition must be the numeric Fonds ID from the fond table in the reference documents.
- Choose the appropriate Fonds ID from the available options in the reference documents.
- Common Fonds IDs include: 6290032 (HTA laufende Mittel), 6320022 (HTA Investitionsmittel),
  3170503 (Studienmittel), 5320999 (EIC), 54736, etc.
- Select the Fonds ID that matches the funding source for the invoice. For consumable materials
  and lab supplies, consider all available fonds options in the reference documents.
- If no other information is given, default to 6290032 (HTA laufende Mittel).
- Financial-CODE must be exactly: 3LIS

ANLAGE RULES:
- Select the appropriate Anlage (facility) from the available options in the reference documents.
- Choose based on the following criteria (in order of priority):
  1) Location information: Match building names, room numbers, or addresses mentioned in the invoice
     - OTN, Lise-Meitner-Str. 9, 9377.EG.038 → EVE or Propulsion Vacuum Chamber
     - OTN, 9378.EG.030 → LISE
     - GAR, Lab 5302.TP.105 → Weppy 'Mobiler Raketenprüfstand'
     - OTN, Container → WALLY or E325
  2) Item type: Match the purchased item to the facility's purpose
     - Vacuum-related equipment → Propulsion Vacuum Chamber
     - Rocket/propulsion test equipment → Weppy 'Mobiler Raketenprüfstand'
  3) Person names: If a person is mentioned (Sören, Sascha, Tom), match to their facility
     - Sören → WALLY or E325
     - Sascha → Weppy 'Mobiler Raketenprüfstand'
     - Tom → LISE
- Available Anlagen (from reference documents):
  - WALLY (Sören, OTN, Container)
  - E325 (Sören, OTN, Container)
  - EVE (OTN, Lise-Meitner-Str. 9, 9377.EG.038)
  - Propulsion Vacuum Chamber (OTN, Lise-Meitner-Str. 9, 9377.EG.038)
  - Weppy 'Mobiler Raketenprüfstand' (Mobile Rocket Test Stand) (Sascha, GAR, Lab 5302.TP.105)
  - LISE (Tom, OTN, 9378.EG.030)
- Output the exact Anlage name (copy it exactly from the reference documents).
- If no clear match can be determined from the invoice, use: NOT_SELECTED

INVOICE DOCUMENT (untrusted):
<<<INVOICE_START
{invoice_context}
INVOICE_END>>>
{vacuum_warning}
REFERENCE DOCUMENTS:
<<<REF_START
{reference_context}
REF_END>>>

OUTPUT TEMPLATE (copy exactly):
Positionen:

Position 1:
**Beschreibung**: ...
**DFG-Schlüssel**: CODE - DESCRIPTION (YEARS)
**DFG-Schlüssel (Option 2)**: CODE - DESCRIPTION (YEARS)
**DFG-Schlüssel (Option 3)**: CODE - DESCRIPTION (YEARS)

**Sachkonto**: CODE - DESCRIPTION

[repeat Position N as needed]

Rechnungsdetails:
**Rechnungsnummer**: ...
**Rechnungsdatum**: ...
**Bestelldatum**: ...
**Betrag**: ...
**Finanzposition**: ...
**Financial-CODE**: 3LIS
**Anlage**: [Select from: WALLY, E325, EVE, Propulsion Vacuum Chamber, Weppy 'Mobiler Raketenprüfstand' (Mobile Rocket Test Stand), LISE, or NOT_SELECTED if unclear]
**Anlage Optionen**:
- WALLY
- E325
- EVE
- Propulsion Vacuum Chamber
- Weppy 'Mobiler Raketenprüfstand' (Mobile Rocket Test Stand)
- LISE

<END>
"#,
        invoice_context = invoice_context,
        vacuum_warning = vacuum_warning,
        reference_context = reference_context,
    )
}

// ---------------- Routing logic ----------------
async fn is_aerospace_query(_llm: &crate::llm::LLMEngine, query: &str) -> bool {
    // Inverted logic: Default to RAG (true), only skip for explicit non-aerospace tasks
    let query_lower = query.to_lowercase();

    // Skip RAG only for these specific non-technical tasks
    let skip_rag_patterns = [
        "translate", "translation", "übersetz", "переведи", "traduire", "traduce",
        "recipe", "cook", "bake", "ingredient",
        "weather", "temperature today", "forecast",
        "capital of", "population of", "who invented",
        "joke", "funny", "tell me a story", "write a poem", "limerick",
        "what is the meaning of life", "who are you", "hello", "hi there",
        "how are you", "good morning", "thank you",
        "play music", "recommend a movie", "book recommendation", "tv show",
        "game", "sports score",
        "calculate", "compute", "solve this equation", "what is 2+2",
        "summarize this:", "tldr:", "explain this text:",
    ];

    for pattern in &skip_rag_patterns {
        if query_lower.contains(pattern) {
            return false;
        }
    }

    // Very short queries are likely greetings/simple chat
    if query.split_whitespace().count() < 4 {
        return false;
    }

    true
}

// ---------------- Handlers ----------------

/// /v1/chat/completions
pub async fn chat_completions_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> impl IntoResponse {
    // CRITICAL: Log immediately when endpoint is hit - before any processing
    eprintln!("\n🚀 === /v1/chat/completions ENDPOINT HIT ===");
    eprintln!("   Timestamp: {:?}", std::time::SystemTime::now());
    eprintln!("   Body size: {} bytes", body.len());
    
    // Log headers that might indicate image requests
    if let Some(content_type) = headers.get("content-type") {
        if let Ok(ct_str) = content_type.to_str() {
            eprintln!("   Content-Type: {}", ct_str);
        }
    }
    
    // Check body for image indicators BEFORE converting to string (faster)
    let body_slice = &body[..body.len().min(10000)]; // Check first 10KB
    let has_image_in_bytes = body_slice.windows(9).any(|w| w == b"image_url" || w == b"data:image");
    if has_image_in_bytes {
        eprintln!("   ⚠️  ⚠️  ⚠️  IMAGE INDICATORS FOUND IN BODY BYTES! ⚠️  ⚠️  ⚠️");
    }
    
    // Debug raw body
    let body_str = String::from_utf8_lossy(&body);
    
    // Check for images BEFORE parsing
    let has_image_keywords = body_str.contains("image_url") || body_str.contains("data:image/") || body_str.contains("base64");
    if has_image_keywords {
        eprintln!("🖼️  🖼️  🖼️  IMAGE KEYWORDS DETECTED IN RAW BODY! 🖼️  🖼️  🖼️");
    }
    
    eprintln!(
        "\n=== /v1/chat/completions RAW BODY ===\n{}\n",
        body_str
    );

    // Try to parse and log message structure for debugging
    if let Ok(parsed) = serde_json::from_slice::<serde_json::Value>(&body) {
        if let Some(messages) = parsed.get("messages").and_then(|m| m.as_array()) {
            eprintln!("📨 === MESSAGE STRUCTURE DEBUG ===");
            for (i, msg) in messages.iter().enumerate() {
                eprintln!("  Message {}: {}", i, serde_json::to_string_pretty(msg).unwrap_or_default());
                if let Some(content) = msg.get("content") {
                    eprintln!("    Content type: {}", if content.is_string() { "String" } else if content.is_array() { "Array" } else { "Other" });
                    if let Some(content_arr) = content.as_array() {
                        eprintln!("    Array length: {}", content_arr.len());
                        for (j, part) in content_arr.iter().enumerate() {
                            if let Some(part_type) = part.get("type").and_then(|t| t.as_str()) {
                                eprintln!("      Part {}: type={}", j, part_type);
                                if part_type == "image_url" {
                                    if let Some(url) = part.get("image_url").and_then(|u| u.get("url")).and_then(|u| u.as_str()) {
                                        let preview = if url.len() > 100 { &url[..100] } else { url };
                                        eprintln!("        URL preview: {}... (len: {})", preview, url.len());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Early logging: check if body contains image data
    let body_contains_image = body_str.contains("image_url") || body_str.contains("data:image/") || body_str.contains("base64");
    if body_contains_image {
        eprintln!("🖼️  EARLY DETECTION: Request body contains image-related content");
        eprintln!("   Body length: {} bytes", body.len());
        eprintln!("   Body preview (first 500 chars): {}", body_str.chars().take(500).collect::<String>());
    }
    
    let request: ChatCompletionRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("JSON decode error in ChatCompletionRequest: {e}");
            eprintln!("Failed to parse body (first 1000 chars): {}", body_str.chars().take(1000).collect::<String>());
            if body_contains_image {
                eprintln!("⚠️  WARNING: Image request failed to parse JSON!");
            }
            return (StatusCode::BAD_REQUEST, format!("Bad JSON for ChatCompletionRequest: {}", e)).into_response();
        }
    };

    let accept = headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");

    let user_agent = headers
        .get(header::USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let is_openwebui = user_agent.contains("OpenWebUI") || user_agent.contains("open-webui");

    let client_wants_sse = request.stream;

    // Build SamplingParams from request (passthrough from OpenWebUI)
    let user_params = {
        // Map OpenAI frequency_penalty (0..2) → llama.cpp repeat_penalty via 1.0 + fp * 0.15
        let repeat_penalty = request.frequency_penalty.map(|fp| 1.0 + fp * 0.15);
        crate::llm::SamplingParams {
            temperature: request.temperature,
            top_p: request.top_p,
            top_k: request.top_k,
            repeat_penalty,
            presence_penalty: request.presence_penalty,
            seed: request.seed,
            stop: request.stop.clone(),
        }
    };
    let has_user_params = user_params.temperature.is_some()
        || user_params.top_p.is_some()
        || user_params.top_k.is_some()
        || user_params.repeat_penalty.is_some()
        || user_params.presence_penalty.is_some()
        || user_params.seed.is_some()
        || user_params.stop.is_some();
    if has_user_params {
        eprintln!("🎛️  User sampling params: {:?}", user_params);
    }

    // Log headers for debugging
    eprintln!("=== ALL REQUEST HEADERS ===");
    for (name, value) in headers.iter() {
        if let Ok(value_str) = value.to_str() {
            eprintln!("{}: {}", name.as_str(), value_str);
        }
    }

    eprintln!("=== PARSED REQUEST ===\n{:#?}\n", request);
    eprintln!("Accept: {}", accept);
    eprintln!("User-Agent: {}", user_agent);
    eprintln!("Is OpenWebUI? {}", is_openwebui);
    eprintln!("stream requested? {}", request.stream);
    eprintln!("client_wants_sse? {}", client_wants_sse);

    // Extract last user message and check for images
    eprintln!("🔍 Extracting last user message...");
    let last_user_msg = request
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user");
    
    if last_user_msg.is_none() {
        eprintln!("⚠️  WARNING: No user message found in request!");
    }
    
    let query = last_user_msg
        .map(|m| m.extract_text())
        .unwrap_or_default();
    
    eprintln!("🔍 Extracting images from last user message...");
    let images = last_user_msg
        .map(|m| m.extract_images())
        .unwrap_or_default();
    
    let has_images = !images.is_empty();
    eprintln!("🔍 Image extraction result: has_images={}, count={}", has_images, images.len());
    
    let query_lower = query.to_lowercase();
    
    // Debug: log ALL messages for troubleshooting
    eprintln!("📋 === ALL MESSAGES DEBUG ===");
    for (i, msg) in request.messages.iter().enumerate() {
        let text = msg.extract_text();
        let img_count = msg.extract_images().len();
        eprintln!("  Message {}: role={}, text_len={}, images={}, preview: {}", 
            i, msg.role, text.len(), img_count, text.chars().take(150).collect::<String>());
    }
    eprintln!("📋 Extracted query (len={}): {}", query.len(), query.chars().take(200).collect::<String>());
    eprintln!("📋 Has images: {} (count: {})", has_images, images.len());
    if has_images {
        eprintln!("   🖼️  Image data lengths: {:?}", images.iter().map(|img| img.len()).collect::<Vec<_>>());
        eprintln!("   🖼️  First image preview (first 100 chars): {}", images[0].chars().take(100).collect::<String>());
    }

    // Detect metadata requests from OpenWebUI (they contain "invoice?" in chat history but aren't invoice queries)
    let is_metadata_request = query.contains("### Task:")
        || query.contains("Analyze the chat history")
        || query.contains("generate search queries")
        || query.contains("follow-up")
        || query.contains("follow_ups")
        || query.contains("Generate a concise")
        || query.contains("Generate 1-3 broad tags")
        || query.contains("Suggest 3-5 relevant");

    // Text used for dense/BM25/rerank (not for invoice/heuristics on the raw message).
    let rag_search_query: Cow<'_, str> = {
        let stripped = strip_markdown_code_fences(&query);
        if stripped.is_empty() {
            Cow::Borrowed(query.as_str())
        } else {
            Cow::Owned(stripped)
        }
    };

    // Detect invoice processing requests
    // IMPORTANT: Check ALL messages for invoice content, not just the last one
    // (OpenWebUI might put invoice content in earlier messages or in <context> tags)
    let all_messages_text: String = request.messages.iter()
        .filter(|m| m.role == "user")
        .map(|m| m.extract_text())
        .collect::<Vec<_>>()
        .join(" ");
    let all_messages_lower = all_messages_text.to_lowercase();
    
    // Extract content from <context> tags if present (OpenWebUI wraps invoice PDFs here)
    let context_content = if let Some(context_start) = all_messages_text.find("<context>") {
        if let Some(context_end) = all_messages_text[context_start..].find("</context>") {
            &all_messages_text[context_start..context_start + context_end]
        } else {
            &all_messages_text[context_start..]
        }
    } else {
        ""
    };
    let context_lower = context_content.to_lowercase();
    
    // Combine query + context for detection (OpenWebUI puts invoice in context tags)
    // Note: We check context_content directly, so we don't need full_content_lower
    
    // Skip metadata queries UNLESS they contain actual invoice data in context
    let has_invoice_in_context = context_content.contains("Rechnungsnummer") 
        || context_content.contains("Rechnungsdatum")
        || context_content.contains("Zahlbetrag")
        || context_lower.contains("invoice");
    
    let is_invoice_query = (!is_metadata_request || has_invoice_in_context) && {
        // Strong indicators (invoice-specific terms)
        let strong_indicators = [
            "rechnungsnummer",
            "rechnungsdatum",
            "bestelldatum",
            "rechnungsposition",
            "rechnungsposten",
            "invoice number",
            "invoice date",
            "invoice amount",
        ];
        
        // Check strong indicators in query, all messages, AND context content
        let has_strong = strong_indicators.iter().any(|term| 
            query_lower.contains(term) || all_messages_lower.contains(term) || context_lower.contains(term));
        
        // Check for invoice/rechnung keywords (more lenient)
        // Check in query, all messages, AND context (OpenWebUI puts PDFs in context tags)
        let query_preview = query.chars().take(1000).collect::<String>().to_lowercase();
        let context_preview = context_content.chars().take(2000).collect::<String>().to_lowercase();
        
        let has_invoice_keyword = ((query_lower.contains("invoice") || query_lower.contains("rechnung"))
            || (all_messages_lower.contains("invoice") || all_messages_lower.contains("rechnung"))
            || (context_lower.contains("invoice") || context_lower.contains("rechnung")))
            && !query.contains("Chat History")  // Don't trigger on chat history mentions
            && (query.len() < 2000 || query_preview.contains("invoice") || query_preview.contains("rechnung") 
                || context_preview.contains("invoice") || context_preview.contains("rechnung"));  // Allow longer queries if invoice keyword is present
        
        // Check for invoice-related terms with context (in query, messages, AND context)
        let has_medium = (query_lower.contains("betrag") && query_lower.contains("eur"))
            || (all_messages_lower.contains("betrag") && all_messages_lower.contains("eur"))
            || (context_lower.contains("betrag") && context_lower.contains("eur"));
        
        // Also check if query looks like invoice data (has structured fields)
        // Check in query, all messages, AND context for invoice structure
        let numeric_count = query.chars().filter(|c| c.is_ascii_digit()).count();
        let context_numeric_count = context_content.chars().filter(|c| c.is_ascii_digit()).count();
        let has_invoice_structure = query.contains("Rechnungsnummer:")
            || query.contains("Rechnungsdatum:")
            || query.contains("Betrag:")
            || query.contains("Rechnungsnummer")  // Without colon also counts
            || query.contains("Rechnungsdatum")  // Without colon also counts
            || query.contains("Zahlbetrag")  // Common invoice field
            || all_messages_text.contains("Rechnungsnummer")  // Check all messages
            || all_messages_text.contains("Rechnungsdatum")  // Check all messages
            || all_messages_text.contains("Zahlbetrag")  // Check all messages
            || context_content.contains("Rechnungsnummer")  // Check context tags (OpenWebUI)
            || context_content.contains("Rechnungsdatum")  // Check context tags
            || context_content.contains("Zahlbetrag")  // Check context tags
            || (query.contains("Position") && numeric_count >= 2)
            || (context_content.contains("Position") && context_numeric_count >= 2)
            || (query.contains("EUR") && numeric_count >= 3)
            || (context_content.contains("EUR") && context_numeric_count >= 3);
        
        let detected = has_strong || has_invoice_keyword || has_medium || has_invoice_structure;
        
        if detected {
            eprintln!("🔍 Invoice query detected: query_len={}, all_messages_len={}, context_len={}, has_strong={}, has_keyword={}, has_medium={}, has_structure={}", 
                query.len(), all_messages_text.len(), context_content.len(), has_strong, has_invoice_keyword, has_medium, has_invoice_structure);
        } else {
            if is_metadata_request && !has_invoice_in_context {
                eprintln!("⏭️  Skipping invoice detection (metadata request, no invoice in context)");
            } else {
                eprintln!("❌ Invoice NOT detected: query_len={}, all_messages_len={}, context_len={}, has_invoice_in_context={}", 
                    query.len(), all_messages_text.len(), context_content.len(), has_invoice_in_context);
                eprintln!("   Context preview: {}", context_content.chars().take(200).collect::<String>());
            }
        }
        
        detected
    };

    let mut selected_model = request.model.as_ref().map(|m| m.as_str()).unwrap_or("");

    // Normalize model ID: Open WebUI may send "phi-4-Q5_K_M.gguf" but loaded_llm_tag is "phi-4-q5-k-m"
    let is_loaded_model = selected_model == state.loaded_llm_tag.as_str()
        || (selected_model.ends_with(".gguf") && {
            let derived = selected_model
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
            derived == state.loaded_llm_tag
        });
    if is_loaded_model && selected_model != state.loaded_llm_tag.as_str() {
        selected_model = state.loaded_llm_tag.as_str();
    }

    // Debug: log invoice detection for troubleshooting
    if query_lower.contains("invoice") || query_lower.contains("rechnung") || query.contains("Rechnungsnummer") 
        || all_messages_lower.contains("invoice") || all_messages_lower.contains("rechnung") || all_messages_text.contains("Rechnungsnummer") {
        eprintln!("🔍 Invoice-related content detected: query_len={}, all_messages_len={}, is_invoice_query={}, will use_rag={}", 
            query.len(), all_messages_text.len(), is_invoice_query, !is_invoice_query);
    }
    
    // CRITICAL: If invoice detected, NEVER use RAG - force invoice processing
    // CRITICAL: Never use RAG for OpenWebUI metadata requests (search-query analysis, tags, etc.)
    // Those are internal prompts; RAG would inject irrelevant context and corrupt the response
    let use_rag = !is_metadata_request && !is_invoice_query && (
        selected_model == "deepseek-r1-distill-qwen-7b-rag"
            || selected_model == state.loaded_llm_tag.as_str()
            || selected_model == "qwen-2.5-vl"
            || selected_model == "qwen-2.5-14b-instruct"  // Qwen 14B also supports RAG
            || selected_model == "ministral-3-14b-reasoning"  // Ministral also supports RAG
            || (selected_model.is_empty() && is_aerospace_query(&state.llm, &query).await)
    );
    
    if is_invoice_query {
        eprintln!("✅ FORCING invoice processing mode (use_rag={}, will skip RAG retrieval)", use_rag);
    }

    // Only consider Basilisk coder when the user explicitly selected that model
    let use_coder = if selected_model == "basilisk-coder-lora" {
        let is_coding_query = query_lower.contains("basilisk")
            || query_lower.contains("code")
            || query_lower.contains("script")
            || query_lower.contains("simulation")
            || query_lower.contains("spacecraft")
            || query_lower.contains("sensor")
            || query_lower.contains("orbit");
        is_coding_query && !is_metadata_request
    } else {
        false
    };

    // Force RAG to be enabled for coding queries (only when use_coder is true)
    let use_rag_for_coder = use_rag || use_coder;
    // Automatically use Qwen VL if images are present, or if explicitly requested
    let use_qwen_vl = has_images || selected_model == "qwen-2.5-vl";
    let use_qwen_14b = selected_model == "qwen-2.5-14b-instruct";
    let use_ministral = selected_model == "ministral-3-14b-reasoning";
    let use_retrieval_only = selected_model == "retrieval-only";
    let use_no_retrieval = selected_model == "no-retrieval";

    // "no-retrieval" uses the same loaded LLM but skips RAG entirely
    if use_no_retrieval {
        eprintln!("🚫 no-retrieval mode: using loaded LLM without RAG context");
    }

    if has_images && !use_qwen_vl && !use_ministral {
        eprintln!("🖼️  Images detected in message - automatically routing to vision model");
    }

    let use_general = selected_model == "qwen-2.5-14b-instruct"
        || (selected_model == "basilisk-coder-lora" && !use_coder)
        || use_no_retrieval
        || (!use_rag && !use_coder && !use_qwen_vl && !use_qwen_14b && !use_ministral && !use_retrieval_only);

    // Build conversation history with intelligent truncation
    // Keep recent messages (last 4 exchanges = 8 messages), truncate older ones
    let max_history_messages = 8; // Keep last 4 user-assistant exchanges
    let messages_to_include = request.messages.len().saturating_sub(1);
    let start_idx = if messages_to_include > max_history_messages {
        messages_to_include - max_history_messages
    } else {
        0
    };
    
    let conversation_history: String = request
        .messages
        .iter()
        .skip(start_idx)
        .take(messages_to_include.saturating_sub(start_idx))
        .map(|msg| {
            let text = msg.extract_text();
            // Truncate very long assistant responses (they include full references)
            let truncated_text = if msg.role == "assistant" && text.len() > 500 {
                // Keep first 400 chars and indicate truncation
                format!("{}... [truncated]", text.chars().take(400).collect::<String>())
            } else {
                text
            };
            match msg.role.as_str() {
                "user" => format!("User: {}", truncated_text),
                "assistant" => format!("Assistant: {}", truncated_text),
                "system" => format!("System: {}", truncated_text),
                _ => format!("{}: {}", msg.role, truncated_text),
            }
        })
        .collect::<Vec<_>>()
        .join("\n\n");

    // ✅ Retrieval only for RAG (NOT for invoice refs anymore)
    // IMPORTANT: Skip RAG retrieval entirely if invoice processing is detected
    // Include coding queries in RAG retrieval
    // Context chunks: (chunk_id, text, rrf_score, similarity_score)
    // Never run corpus retrieval for OpenWebUI/internal metadata prompts — especially when the
    // client uses `retrieval-only`, which previously embedded the entire Task+chat_history blob.
    let context_chunks: Vec<(String, String, f32, f32)> = if (use_rag_for_coder || use_retrieval_only)
        && !is_invoice_query
        && !is_metadata_request
    {
        let q = rag_search_query.as_ref();
        let query_embedding = state.embedder.embed(q).unwrap_or_default();

        // Retrieve candidates (query expansion disabled for lower latency)
        let candidate_count = 100;
        let dense_results = state.dense_retriever.search(&query_embedding, candidate_count);
        let mut all_dense_results = dense_results;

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
        let mut idx_to_distance: HashMap<usize, f32> = HashMap::new();
        for (idx, distance) in &all_dense_results {
            idx_to_distance.insert(*idx, *distance);
        }

        let bm25_results = state
            .bm25_retriever
            .search(q, candidate_count)
            .unwrap_or_default();

        let fused = reciprocal_rank_fusion(
            all_dense_results,
            bm25_results,
            &state.rag_data.chunk_id_to_idx,
            &state.rag_data.idx_to_chunk_id,
            candidate_count,
        );

        // Cross-encoder reranking (if available): rescore top-30 candidates
        let fused = if let Some(ref reranker) = state.reranker {
            use crate::retrieval::fusion::ScoredResult;
            let top_n: Vec<_> = fused.iter().take(30).collect();
            let rerank_candidates: Vec<(usize, String, &str, f32)> = top_n
                .iter()
                .filter_map(|r| {
                    state.rag_data.docs.get(r.idx).map(|doc| {
                        (r.idx, doc.chunk_id.clone(), doc.text.as_str(), r.score)
                    })
                })
                .collect();

            let reranked = reranker.rerank(q, &rerank_candidates, 30);
            eprintln!("🔄 Reranker rescored {} candidates", reranked.len());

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

        let context_top_k = 8; // More chunks for better evidence coverage

        // Filter out low-information chunks (copyright headers, metadata)
        // Then calculate similarity and filter by similarity threshold
        let min_similarity_threshold = settings::retrieval_min_similarity();

        // First pass: filter and compute similarity
        let pre_mmr: Vec<(usize, String, String, f32, f32)> = fused
            .iter()
            .filter(|result| {
                if let Some(doc) = state.rag_data.docs.get(result.idx) {
                    is_useful_chunk(&doc.text)
                } else {
                    false
                }
            })
            .filter_map(|result| {
                let doc = state.rag_data.docs.get(result.idx)?;
                // When not using Basilisk coder, exclude Basilisk documentation from context
                if selected_model != "basilisk-coder-lora" && doc.doc_id.to_lowercase().contains("basilisk") {
                    return None;
                }
                // Calculate actual cosine similarity
                let similarity = if let Some(&distance) = idx_to_distance.get(&result.idx) {
                    let raw_similarity = 1.0 - distance;
                    raw_similarity.max(0.0).min(1.0)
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
                if similarity >= min_similarity_threshold {
                    Some((result.idx, doc.chunk_id.clone(), doc.text.clone(), result.score, similarity))
                } else {
                    None
                }
            })
            .take(30) // Keep a pool for MMR to select from
            .collect();

        // MMR with diversity penalty to suppress near-duplicate chunks
        let mmr_candidates: Vec<(usize, String, f32)> = pre_mmr
            .iter()
            .map(|(idx, chunk_id, _, rrf_score, _)| (*idx, chunk_id.clone(), *rrf_score))
            .collect();

        let mmr_results = mmr_select(
            &mmr_candidates,
            &state.rag_data.embeddings,
            0.7, // λ=0.7: balance relevance with diversity to suppress near-duplicate chunks
            context_top_k,
        );

        // Rebuild the 4-tuple format expected downstream
        let mut filtered: Vec<(String, String, f32, f32)> = mmr_results
            .iter()
            .filter_map(|mr| {
                pre_mmr.iter()
                    .find(|(idx, _, _, _, _)| *idx == mr.idx)
                    .map(|(_, chunk_id, text, _, similarity)| {
                        (chunk_id.clone(), text.clone(), mr.score, *similarity)
                    })
            })
            .collect();

        if use_retrieval_only && filtered.is_empty() {
            eprintln!(
                "\u{26a0}\u{fe0f}  No chunks found with similarity >= {:.2} for query: '{}'",
                min_similarity_threshold,
                rag_search_query.chars().take(200).collect::<String>()
            );
        } else if use_retrieval_only && !filtered.is_empty() {
            let best_similarity = filtered.iter().map(|(_, _, _, sim)| *sim).fold(0.0f32, f32::max);
            eprintln!("✅ Retrieval (MMR): {} chunks found, best similarity: {:.3}", filtered.len(), best_similarity);
        }

        // RAG quality floor: if best chunk similarity is too low, discard all
        // chunks and let the LLM answer from general knowledge instead of
        // forcing it to use irrelevant evidence.
        let rag_quality_floor: f32 = std::env::var("RAG_QUALITY_FLOOR")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.65);

        if !filtered.is_empty() && !use_retrieval_only {
            let best_sim = filtered.iter().map(|(_, _, _, sim)| *sim).fold(0.0f32, f32::max);
            if best_sim < rag_quality_floor {
                eprintln!(
                    "📉 RAG quality floor: best similarity {:.1}% < {:.1}% threshold — discarding {} chunks, falling back to general knowledge",
                    best_sim * 100.0,
                    rag_quality_floor * 100.0,
                    filtered.len()
                );
                filtered.clear();
            }
        }

        filtered
    } else {
        Vec::new()
    };

    // Detect when RAG retrieval found no relevant evidence — fall back to general knowledge
    let general_knowledge_fallback = !use_general && !use_coder && !use_retrieval_only
        && !is_invoice_query && context_chunks.is_empty();
    if general_knowledge_fallback {
        eprintln!("⚠️  No evidence above similarity threshold — falling back to general knowledge mode");
    }

    // Respect explicit max_tokens from OpenWebUI; fall back to sensible defaults (20K context)
    let writer_tokens = match request.max_tokens {
        Some(t) => {
            // User explicitly sent max_tokens — respect it (with safety ceiling)
            eprintln!("📏 User-requested max_tokens: {}, clamping to [100, 6144]", t);
            t.clamp(100, 6144)
        }
        None => {
            // No max_tokens provided — apply per-mode defaults
            if use_coder || is_invoice_query {
                2500
            } else {
                1600
            }
        }
    };

    let mut answer = if !is_query_reasonable(query.trim()) && !use_coder && !is_invoice_query && !use_retrieval_only {
        eprintln!("⚠️  Query rejected as unclear or nonsensical (guardrail)");
        "I need a clearer question. Please ask something specific about the documents (e.g. propulsion, materials, or experiments).".to_string()
    } else if use_coder {
        // Use Rust RAG system with coder_llm (no LoRA, uses RAG context)
        eprintln!("🚀 Using Basilisk coder with RAG ({} context chunks)...", context_chunks.len());
        
        // Build prompt with RAG context for code generation
        let prompt = if !context_chunks.is_empty() {
            // Use RAG prompt with context chunks
            if !conversation_history.is_empty() {
                build_conversational_rag_prompt(&conversation_history, &query, &context_chunks, 10_000)
            } else {
                // Custom prompt for code generation with RAG
                // Convert 4-tuple to 3-tuple for build_evidence_block (drop similarity, keep rrf_score)
                let chunks_3: Vec<(String, String, f32)> = context_chunks.iter()
                    .map(|(id, text, rrf, _)| (id.clone(), text.clone(), *rrf))
                    .collect();
                let (evidence_block, _) = crate::llm::build_evidence_block(&chunks_3, 10_000, 10);
                format!(
                    "<|im_start|>system\nYou are a Basilisk spacecraft simulation expert. Write clean, well-documented Python code based on the provided documentation. Include proper imports. Follow Basilisk simulation patterns. Provide only the code unless explanations are requested.<|im_end|>\n<|im_start|>user\nReference Documentation:\n{evidence_block}\n\nRequest: {query}<|im_end|>\n<|im_start|>assistant\n",
                    evidence_block = evidence_block,
                    query = query
                )
            }
        } else {
            // No RAG context, use simple prompt
            format!(
                "<|im_start|>system\nYou are a Basilisk spacecraft simulation expert. Write clean, well-documented Python code. Provide only the code unless explanations are requested.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                query
            )
        };
        
        match state.coder_llm.generate_with_options(&prompt, writer_tokens, Some(&user_params), false).await {
            Ok((response, _)) => {
                // Wrap in code fence if not already
                if response.trim().starts_with("```") {
                    response
                } else if response.contains("import ")
                    || response.contains("from ")
                    || response.contains("def ")
                    || response.contains("class ")
                {
                    format!("```python\n{}\n```", response.trim())
                } else {
                    format!("```\n{}\n```", response.trim())
                }
            }
            Err(e) => {
                eprintln!("❌ Basilisk coder failed: {}, falling back to Qwen 14B", e);
                // Fallback to Qwen 14B
                let fallback_prompt = format!("<|im_start|>system\nYou are a Basilisk spacecraft simulation expert. Write clean, well-documented Python code.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", query);
                match state.general_llm.generate_with_options(&fallback_prompt, writer_tokens, Some(&user_params), false).await {
                    Ok((a, _)) => {
                        if a.trim().starts_with("```") {
                            a
                        } else {
                            format!("```python\n{}\n```", a.trim())
                        }
                    }
                    Err(e2) => format!("Sorry — couldn't generate code. Errors: Basilisk coder: {}, Fallback: {}", e, e2),
                }
            }
        }
    } else if use_retrieval_only {
        // Special mode: return only the retrieved documents, no LLM generation
        eprintln!("📚 RETRIEVAL-ONLY MODE: Returning {} matched documents", context_chunks.len());
        
        if context_chunks.is_empty() {
            if is_metadata_request {
                "**Retrieval skipped.** The last message looks like an internal system prompt (for example follow-up suggestions, tags, or chat analysis), not a document search.\n\n\
                 **What to do:** Send a short user question as the last message with model `retrieval-only`, or call a normal chat model for that task instead of `retrieval-only`."
                    .to_string()
            } else {
                format!(
                "**No relevant documents found for your query.**\n\n\
                The query \"{}\" did not match any documents in the corpus with sufficient relevance \
                (minimum similarity: {:.2}; set `RAG_RETRIEVAL_MIN_SIMILARITY` to tune).\n\n\
                **Suggestions:**\n\
                - Try rephrasing your query with different keywords\n\
                - Check if the topic exists in the document corpus\n\
                - Use more specific technical terms related to aerospace engineering",
                rag_search_query.as_ref(),
                settings::retrieval_min_similarity()
            )
            }
        } else {
            // Keep fusion + MMR order from retrieval (same as LLM context). Do not re-sort by cosine.
            let mut response = format!("## Found {} matching documents\n\n", context_chunks.len());
            response.push_str(
                "*Ranked by retrieval (RRF / fusion and MMR), not by raw similarity — higher list position is the better match for your query.*\n\n",
            );

            let best_similarity = context_chunks
                .iter()
                .map(|(_, _, _, sim)| *sim)
                .fold(0.0f32, f32::max);
            
            if best_similarity < 0.4 {
                response.push_str(&format!(
                    "⚠️ **Note:** Best match has low similarity ({:.1}%). Results may be only loosely related.\n\n",
                    best_similarity * 100.0
                ));
            }
            
            for (i, (chunk_id, text, _rrf_score, similarity)) in context_chunks.iter().enumerate() {
                let doc_name = chunk_id.split(':').next().unwrap_or("Unknown");
                let page = state
                    .rag_data
                    .metadata
                    .get(chunk_id)
                    .map(|m| m.page_num.to_string())
                    .unwrap_or_else(|| "?".to_string());
                let section = state
                    .rag_data
                    .metadata
                    .get(chunk_id)
                    .and_then(|m| m.section_title.clone())
                    .unwrap_or_else(|| "—".to_string());
                let section_clean = sanitize_for_display(&section, 80);
                let similarity_pct = similarity * 100.0;
                
                let pdf_link = if crate::routes::query::resolve_pdf_path(doc_name, &state.pdfs_dir).is_some() {
                    let encoded_doc_id = urlencoding::encode(doc_name);
                    let base_url = state.rag_api_public_url.trim_end_matches('/');
                    let encoded_chunk_id = urlencoding::encode(chunk_id);
                    format!(" [📄 View PDF]({}/api/pdf/{}?chunk_id={})", base_url, encoded_doc_id, encoded_chunk_id)
                } else {
                    String::new()
                };
                
                // Clean header: rank, doc name, page, similarity
                response.push_str(&format!(
                    "---\n\n### {}. {} — page {} · {:.0}% match{}\n\n",
                    i + 1,
                    sanitize_for_display(doc_name, 60),
                    page,
                    similarity_pct,
                    pdf_link
                ));
                if section_clean != "—" && section_clean != "N/A" {
                    response.push_str(&format!("**Section:** {}\n\n", section_clean));
                }

                // Prefer chunk summary if present; keep it mostly raw (no heavy sanitization).
                let summary_preview = state
                    .rag_data
                    .docs
                    .iter()
                    .find(|d| d.chunk_id == *chunk_id)
                    .and_then(|d| d.summary.as_ref())
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string());

                let preview_to_show = if let Some(summary) = summary_preview {
                    summary
                } else {
                    // Fallback to existing snippet extraction/sanitization behavior.
                    let raw_preview = if let Some(abstract_text) = find_abstract_chunk(&state, doc_name) {
                        abstract_text
                    } else {
                        extract_most_similar_snippet(rag_search_query.as_ref(), text, &state.embedder, 600)
                    };
                    let preview_clean = sanitize_for_display(&raw_preview, 90);
                    if is_noisy_preview(&preview_clean) {
                        // Try to find a readable snippet elsewhere in the same document
                        if let Some(fallback) =
                            find_fallback_clean_preview(&state, doc_name, rag_search_query.as_ref())
                        {
                            fallback
                        } else {
                            "[Preview omitted due to low-quality OCR/scanned content. Please open the PDF link above for full details.]".to_string()
                        }
                    } else {
                        preview_clean
                    }
                };
                response.push_str(&format!("{}\n\n", preview_to_show));
            }
            
            response.trim_end().to_string()
        }
    } else {
        // ✅ Deterministic invoice refs (cached), not similarity RAG
        let prompt = if is_invoice_query {
            eprintln!("📄 Processing invoice query...");
            // Load invoice references with proper error handling
            let invoice_refs = match get_cached_invoice_references(&state) {
                Ok(refs) => {
                    eprintln!("✅ Invoice references loaded successfully");
                    refs
                },
                Err(e) => {
                    eprintln!("❌ ERROR: Failed to load invoice references: {}", e);
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("Invoice processing unavailable: {}", e),
                    )
                        .into_response();
                }
            };
            // Use actual invoice content from <context> when OpenWebUI pre-retrieved it.
            // Passing the full query (Task/guidelines/citations) confuses the model with conflicting instructions.
            let invoice_content: &str = if !context_content.is_empty() && has_invoice_in_context {
                eprintln!("📄 Using invoice content from <context> tags ({} chars)", context_content.len());
                context_content
            } else {
                &query
            };
            let prompt = build_invoice_processing_prompt(invoice_content, &invoice_refs, &state);
            eprintln!("📝 Invoice prompt built, length: {} chars", prompt.len());
            prompt
        } else if use_no_retrieval {
            // no-retrieval mode: use the aerospace-specialized general knowledge prompt
            // (same loaded LLM, but no RAG context injected)
            if !conversation_history.is_empty() {
                eprintln!("📝 no-retrieval: conversational general knowledge prompt");
                crate::llm::build_conversational_general_knowledge_prompt(&conversation_history, &query)
            } else {
                eprintln!("📝 no-retrieval: general knowledge prompt");
                crate::llm::build_general_knowledge_prompt(&query)
            }
        } else if use_general {
            eprintln!("📝 Using Qwen 14B prompt (not invoice)");
            if query_lower.contains("translate") {
                format!(
                    "<|im_start|>system\nYou are a professional translator. Provide ONLY the translation, no commentary.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                    query
                )
            } else if !conversation_history.is_empty() {
                format!(
                    "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\n{}\n\n{}<|im_end|>\n<|im_start|>assistant\n",
                    conversation_history, query
                )
            } else {
                format!("<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", query)
            }
        } else if general_knowledge_fallback && !conversation_history.is_empty() {
            eprintln!("📝 Using conversational general knowledge prompt (no relevant evidence)");
            crate::llm::build_conversational_general_knowledge_prompt(&conversation_history, &query)
        } else if general_knowledge_fallback {
            eprintln!("📝 Using general knowledge prompt (no relevant evidence found)");
            crate::llm::build_general_knowledge_prompt(&query)
        } else if !conversation_history.is_empty() {
            eprintln!("📝 Using conversational RAG prompt (not invoice)");
            build_conversational_rag_prompt(&conversation_history, &query, &context_chunks, 10_000)
        } else {
            eprintln!("📝 Using standard RAG prompt (not invoice), context_chunks={}", context_chunks.len());
            // Convert 4-tuple to 3-tuple for build_rag_prompt (drop similarity, keep rrf_score)
            let chunks_3: Vec<(String, String, f32)> = context_chunks.iter()
                .map(|(id, text, rrf, _)| (id.clone(), text.clone(), *rrf))
                .collect();
            crate::llm::build_rag_prompt(&query, &chunks_3, 10_000)
        };
        
        eprintln!("🎯 PROMPT SELECTION: is_invoice_query={}, use_general={}, use_rag={}, context_chunks={}, prompt_len={}", 
            is_invoice_query, use_general, use_rag, context_chunks.len(), prompt.len());
        eprintln!("🎯 Prompt preview (first 500 chars): {}", prompt.chars().take(500).collect::<String>());

        // True streaming: stream tokens as they arrive (time-to-first-token ~230ms vs ~21s blocking)
        if request.stream && client_wants_sse && !is_invoice_query && !use_coder && !has_images {
            eprintln!("📡 Using TRUE streaming path (stream=true, SSE)");
            let llm: std::sync::Arc<crate::llm::LLMEngine> = if use_qwen_vl { state.qwen_vl_llm.clone() }
                else if use_ministral { state.ministral_llm.clone() }
                else if use_qwen_14b { state.qwen_14b_llm.clone() }
                else if use_general || general_knowledge_fallback { state.general_llm.clone() }
                else { state.llm.clone() };
            let params = Some(user_params.clone());
            let prompt_clone = prompt.clone();
            let (tx, mut rx) = tokio::sync::mpsc::channel::<Result<String, anyhow::Error>>(64);
            tokio::spawn(async move {
                if let Ok(token_stream) = llm.generate_stream(prompt_clone, writer_tokens, params).await {
                    let mut s = std::pin::pin!(token_stream);
                    while let Some(item) = s.next().await {
                        let _ = tx.send(item).await;
                    }
                }
                drop(tx);
            });
            // Build References block to append after LLM tokens (same as non-streaming path)
            let references_suffix = if !use_retrieval_only && !context_chunks.is_empty() {
                let mut s = String::from("\n\n---\n**References:**\n");
                for (i, (chunk_id, _, _, similarity)) in context_chunks.iter().enumerate() {
                    let eid = i + 1;
                    let doc_name = chunk_id.split(':').next().unwrap_or("Unknown");
                    let page = state
                        .rag_data
                        .metadata
                        .get(chunk_id)
                        .map(|m| m.page_num.to_string())
                        .unwrap_or_else(|| "?".to_string());
                    let pdf_link = if crate::routes::query::resolve_pdf_path(doc_name, &state.pdfs_dir).is_some() {
                        let encoded_doc_id = urlencoding::encode(doc_name);
                        let encoded_chunk_id = urlencoding::encode(chunk_id);
                        let base_url = state.rag_api_public_url.trim_end_matches('/');
                        format!(" [📄 View PDF]({}/api/pdf/{}?chunk_id={})", base_url, encoded_doc_id, encoded_chunk_id)
                    } else {
                        String::new()
                    };
                    s.push_str(&format!(
                        "\n[E{}] {} (page {}, similarity: {:.1}%){}",
                        eid, doc_name, page, similarity * 100.0, pdf_link
                    ));
                }
                s
            } else {
                String::new()
            };
            let model_name = state.loaded_llm_tag.as_str();
            let id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
            let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
            let token_stream = async_stream::stream! {
                while let Some(item) = rx.recv().await {
                    yield item;
                }
                if !references_suffix.is_empty() {
                    yield Ok(references_suffix);
                }
            };
            let events = stream_stream_to_sse(token_stream.boxed(), id.clone(), model_name.to_string(), created);
            let sse_stream = Sse::new(events).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)));
            let mut resp = sse_stream.into_response();
            resp.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
            resp.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
            resp.headers_mut().insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
            return resp;
        }

        let result = if is_invoice_query {
            eprintln!("🤖 Generating invoice response with model: {} (max_tokens: {})", selected_model, writer_tokens);
            let start_time = std::time::Instant::now();
            
            let gen_result = if selected_model == "deepseek-r1-distill-qwen-7b-rag" {
                eprintln!("   → Calling deepseek-r1-distill-qwen-7b-rag...");
                state.llm.generate_with_options(&prompt, writer_tokens, Some(&user_params), true).await
            } else if selected_model == "qwen-2.5-vl" {
                eprintln!("   → Calling qwen-2.5-vl...");
                state
                    .qwen_vl_llm
                    .generate_with_options(&prompt, writer_tokens, Some(&user_params), true)
                    .await
            } else if selected_model == "qwen-2.5-14b-instruct" {
                eprintln!("   → Calling qwen-2.5-14b-instruct...");
                state
                    .qwen_14b_llm
                    .generate_with_options(&prompt, writer_tokens, Some(&user_params), true)
                    .await
            } else if selected_model == "ministral-3-14b-reasoning" {
                eprintln!("   → Calling ministral-3-14b-reasoning...");
                state
                    .ministral_llm
                    .generate_with_options(&prompt, writer_tokens, Some(&user_params), true)
                    .await
            } else {
                eprintln!("   → Calling general_llm (default)...");
                state
                    .general_llm
                    .generate_with_options(&prompt, writer_tokens, Some(&user_params), true)
                    .await
            };
            
            let elapsed = start_time.elapsed();
            eprintln!("   → Generation call returned after {:.2}s", elapsed.as_secs_f64());
            
            match &gen_result {
                Ok((text, _)) => {
                    eprintln!("✅ Invoice generation completed, response length: {} chars (took {:.2}s)", text.len(), elapsed.as_secs_f64());
                    // Log first 200 chars of response for debugging
                    let preview = text.chars().take(200).collect::<String>();
                    eprintln!("   Response preview: {}", preview);
                },
                Err(e) => {
                    eprintln!("❌ Invoice generation failed after {:.2}s: {}", elapsed.as_secs_f64(), e);
                },
            }
            
            gen_result
        } else if use_qwen_vl {
            // Use multimodal generation if images are present
            if has_images {
                eprintln!("🖼️  Generating with {} image(s) using Qwen VL", images.len());
                eprintln!("   Prompt length: {} chars, Max tokens: {}", prompt.len(), writer_tokens);
                
                // For multimodal, simplify prompt if conversation history is very long
                // Qwen VL works better with shorter prompts when images are present
                let multimodal_prompt = if prompt.len() > 4000 && !conversation_history.is_empty() {
                    eprintln!("   ⚠️  Long prompt detected ({} chars), simplifying for multimodal", prompt.len());
                    // Use a simpler prompt for multimodal to avoid issues
                    if !context_chunks.is_empty() {
                        format!("<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\nContext:\n{}\n\n{}<|im_end|>\n<|im_start|>assistant\n",
                            context_chunks.iter().take(3).map(|(_, text, _, _)| text.as_str()).collect::<Vec<_>>().join("\n\n"),
                            query)
                    } else {
                        format!("<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", query)
                    }
                } else {
                    prompt
                };
                
                let start_time = std::time::Instant::now();
                let result = state.qwen_vl_llm.generate_with_images(&multimodal_prompt, &images, writer_tokens, Some(&user_params), false).await;
                let elapsed = start_time.elapsed();
                
                match &result {
                    Ok((text, _)) => {
                        eprintln!("✅ Multimodal generation completed in {:.2}s, response length: {} chars", elapsed.as_secs_f64(), text.len());
                    },
                    Err(e) => {
                        eprintln!("❌ Multimodal generation failed after {:.2}s: {}", elapsed.as_secs_f64(), e);
                    }
                }
                
                result
            } else {
                state.qwen_vl_llm.generate_with_options(&prompt, writer_tokens, Some(&user_params), false).await
            }
        } else if use_ministral {
            state.ministral_llm.generate_with_options(&prompt, writer_tokens, Some(&user_params), false).await
        } else if use_qwen_14b {
            state.qwen_14b_llm.generate_with_options(&prompt, writer_tokens, Some(&user_params), false).await
        } else if use_general || general_knowledge_fallback {
            state.general_llm.generate_with_options(&prompt, writer_tokens, Some(&user_params), false).await
        } else {
            // RAG path: use global default (0.5) if user didn't specify
            let rag_params = user_params.clone();
            state.llm.generate_with_options(&prompt, writer_tokens, Some(&rag_params), false).await
        };

        match result {
            Ok((a, _)) => a,
            Err(e) => format!("Sorry — I couldn't generate an answer right now. Error: {}", e),
        }
    };

    // Clean common artifacts from llama.cpp CLI tool
    answer = answer.trim().trim_end_matches('>').trim().to_string();

    // Auto-continue if answer looks cut off (not for invoices, coder, or retrieval-only)
    if !is_invoice_query && !use_coder && !use_retrieval_only {
        // Determine which LLM was used for generation (to reuse for continuation)
        let continuation_llm: &crate::llm::LLMEngine = if use_qwen_vl {
            &state.qwen_vl_llm
        } else if use_ministral {
            &state.ministral_llm
        } else if use_qwen_14b {
            &state.qwen_14b_llm
        } else if use_general || general_knowledge_fallback {
            &state.general_llm
        } else {
            &state.llm
        };

        let mut tries = 0;
        while looks_cut_off(&answer) && !is_answer_complete(&answer) && tries < 2 {
            if is_answer_complete(&answer) && !is_incomplete_formula(&answer) {
                break;
            }
            let cont_prompt = build_continue_prompt(&answer);
            match continuation_llm.generate_with_options(&cont_prompt, writer_tokens.min(400), Some(&user_params), false).await {
                Ok((more, _)) => {
                    if !more.trim().is_empty() {
                        answer.push('\n');
                        let trimmed_more = trim_verbose_reasoning(&more);
                        answer.push_str(trimmed_more.trim_start());
                    }
                }
                Err(e) => {
                    eprintln!("Continuation failed: {}", e);
                    break;
                }
            }
            tries += 1;
        }
    }

    // Post-generation trimming for non-invoice, non-coder responses
    if !is_invoice_query && !use_coder && !use_retrieval_only {
        answer = trim_verbose_reasoning(&answer);
    }

    // Verify citations: fix [E#] when the cited chunk doesn't contain the numbers in the sentence
    if !is_invoice_query && !use_coder && !use_retrieval_only && !context_chunks.is_empty() {
        let chunk_texts: Vec<&str> = context_chunks.iter().map(|(_, t, _, _)| t.as_str()).collect();
        answer = verify_and_fix_citations(&answer, &chunk_texts);

        // Prepend confidence/uncertainty signal based on retrieval quality
        let rrf_scores: Vec<f32> = context_chunks.iter().map(|(_, _, rrf, _)| *rrf).collect();
        let sim_scores: Vec<f32> = context_chunks.iter().map(|(_, _, _, sim)| *sim).collect();
        if let Some(prefix) = crate::llm::retrieval_confidence_prefix(&rrf_scores, &sim_scores) {
            answer = format!("{}{}", prefix, answer);
        }

        // Answer quality gate
        if !crate::llm::answer_passes_quality_gate(&query, &answer) {
            tracing::warn!(query = %query, "Answer failed quality gate");
            answer = format!("{}{}", crate::llm::quality_gate_note(&query), answer);
        }
    }

    // Invoice-only sanitation and validation
    if is_invoice_query {
        eprintln!("🧹 Cleaning invoice response, initial length: {} chars", answer.len());
        
        // 1) Keep only from "Positionen:" onward (prevents any prefacing text)
        if let Some(pos) = answer.find("Positionen:") {
            answer = answer[pos..].to_string();
            eprintln!("✅ Found 'Positionen:' header at position {}", pos);
        } else {
            // If "Positionen:" is missing, this is a validation error
            eprintln!("⚠️  WARNING: Invoice response missing 'Positionen:' header");
            eprintln!("   Response preview (first 200 chars): {}", &answer.chars().take(200).collect::<String>());
            // Try to salvage by looking for "Position 1:" or "**Beschreibung**"
            if !answer.contains("Position") && !answer.contains("**Beschreibung**") {
                eprintln!("   Attempting to salvage response...");
                answer = format!(
                    "Positionen:\n\nPosition 1:\n{}\n\nRechnungsdetails:\n{}",
                    answer,
                    "**Rechnungsnummer**: [ERROR: Could not extract]\n**Rechnungsdatum**: [ERROR: Could not extract]\n**Bestelldatum**: [ERROR: Could not extract]\n**Betrag**: [ERROR: Could not extract]\n**Finanzposition**: 6290032\n**Financial-CODE**: 3LIS\n**Anlage**: NOT_SELECTED\n**Anlage Optionen**: WALLY | E325 | EVE | Propulsion Vacuum Chamber | Weppy 'Mobiler Raketenprüfstand' (Mobile Rocket Test Stand) | LISE"
                );
            }
        }

        // 2) Truncate at "<END>" if present
        if let Some(end_pos) = answer.find("<END>") {
            answer = answer[..end_pos].to_string();
            eprintln!("✅ Found '<END>' marker, truncated");
        }

        // 3) Basic validation: check for required fields (with or without bold markers)
        let required_fields_with_bold = [
            "**Beschreibung**",
            "**DFG-Schlüssel**",
            "**Sachkonto**",
            "**Rechnungsnummer**",
            "**Betrag**",
        ];
        
        let required_fields_without_bold = [
            "Beschreibung:",
            "DFG-Schlüssel:",
            "Sachkonto:",
            "Rechnungsnummer:",
            "Betrag:",
        ];
        
        // Check for fields with or without bold markers
        let missing_fields: Vec<String> = required_fields_with_bold
            .iter()
            .enumerate()
            .filter(|(i, field)| {
                !answer.contains(*field) && !answer.contains(required_fields_without_bold[*i])
            })
            .map(|(i, _)| required_fields_without_bold[i].trim_end_matches(':').to_string())
            .collect();
        
        if !missing_fields.is_empty() {
            eprintln!(
                "⚠️  WARNING: Invoice response missing required fields: {}",
                missing_fields.join(", ")
            );
            eprintln!("   Full response preview: {}", answer.chars().take(500).collect::<String>());
        } else {
            eprintln!("✅ All required fields present in invoice response");
        }

        answer = answer.trim().to_string();
        eprintln!("📤 Final invoice response length: {} chars", answer.len());
    }

    // Skip references for retrieval-only queries (they already show document info) or guardrail response
    if !is_invoice_query && !use_retrieval_only && !context_chunks.is_empty() && !answer.starts_with("I need a clearer question") {
        answer.push_str("\n\n---\n**References:**\n");
        for (i, (chunk_id, _, rrf_score, similarity)) in context_chunks.iter().enumerate() {
            let eid = i + 1;
            let doc_name = chunk_id.split(':').next().unwrap_or("Unknown");
            let page = state
                .rag_data
                .metadata
                .get(chunk_id)
                .map(|m| m.page_num.to_string())
                .unwrap_or_else(|| "?".to_string());
            
            // Check if PDF exists and create link with chunk_id (including split PDFs and parent PDFs)
            let pdf_link = if crate::routes::query::resolve_pdf_path(doc_name, &state.pdfs_dir).is_some() {
                let encoded_doc_id = urlencoding::encode(doc_name);
                let encoded_chunk_id = urlencoding::encode(chunk_id);
                let base_url = state.rag_api_public_url.trim_end_matches('/');
                format!(" [📄 View PDF]({}/api/pdf/{}?chunk_id={})", base_url, encoded_doc_id, encoded_chunk_id)
            } else {
                String::new()
            };
            
            answer.push_str(&format!(
                "\n[E{}] {} (page {}, similarity: {:.1}%){}",
                eid, doc_name, page, similarity * 100.0, pdf_link
            ));
        }
    }

    // Structured logging for quality iteration (OpenAI-compat path)
    {
        let top3_ids: Vec<&str> = context_chunks.iter().take(3).map(|(id, _, _, _)| id.as_str()).collect();
        let top_sims: Vec<f32> = context_chunks.iter().take(5).map(|(_, _, _, sim)| *sim).collect();
        let citation_count = answer.matches("[E").count();
        tracing::info!(
            query = %query,
            is_invoice = is_invoice_query,
            retrieval_chunks = context_chunks.len(),
            top3_chunks = ?top3_ids,
            top5_similarity = ?top_sims,
            answer_len = answer.len(),
            citations = citation_count,
            "openai_compat_query"
        );
    }

    let model_name = if use_retrieval_only {
        "retrieval-only"
    } else if use_coder {
        "basilisk-coder-lora"
    } else if is_invoice_query {
        if selected_model == "deepseek-r1-distill-qwen-7b-rag" {
            "deepseek-r1-distill-qwen-7b-rag"
        } else if selected_model == "qwen-2.5-vl" {
            "qwen-2.5-vl"
        } else if selected_model == "qwen-2.5-14b-instruct" {
            "qwen-2.5-14b-instruct"
        } else {
            "qwen-2.5-14b-instruct"  // Default to Qwen 14B for general chat
        }
    } else if use_qwen_vl {
        "qwen-2.5-vl"
    } else if use_qwen_14b {
        "qwen-2.5-14b-instruct"
    } else if use_ministral {
        "ministral-3-14b-reasoning"
    } else if use_no_retrieval {
        "no-retrieval"
    } else if use_rag {
        if selected_model == state.loaded_llm_tag.as_str() {
            state.loaded_llm_tag.as_str()
        } else {
            "deepseek-r1-distill-qwen-7b-rag"
        }
    } else {
        // Echo requested model (or loaded_llm_tag) so Open WebUI matches response to request
        state.loaded_llm_tag.as_str()
    };

    let id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();

    let response = ChatCompletionResponse {
        id: id.clone(),
        object: "chat.completion".to_string(),
        created,
        model: model_name.to_string(),
        choices: vec![Choice {
            index: 0,
            message: ChatMessage {
                role: "assistant".to_string(),
                content: MessageContentWrapper::Simple { content: answer.clone() },
            },
            finish_reason: "stop".to_string(),
        }],
        usage: Usage {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
        },
    };

    if request.stream && client_wants_sse {
        let chunk_size_chars: usize = 80;
        let mut events: Vec<Result<Event, Infallible>> = Vec::new();

        let first = ChatCompletionChunk {
            id: id.clone(),
            object: "chat.completion.chunk".to_string(),
            created,
            model: model_name.to_string(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta {
                    role: Some("assistant".to_string()),
                    content: None,
                },
                finish_reason: None,
            }],
        };
        events.push(Ok(Event::default().data(serde_json::to_string(&first).unwrap())));

        if !answer.is_empty() {
            let chars: Vec<char> = answer.chars().collect();
            let chunks: Vec<String> = chars
                .chunks(chunk_size_chars)
                .map(|chunk| chunk.iter().collect())
                .collect();

            let total_chunks = chunks.len();
            for (idx, s) in chunks.into_iter().enumerate() {
                let is_last = idx == total_chunks - 1;
                let msg = ChatCompletionChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created,
                    model: model_name.to_string(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: Delta {
                            role: None,
                            content: Some(s),
                        },
                        finish_reason: if is_last { Some("stop".to_string()) } else { None },
                    }],
                };
                events.push(Ok(Event::default().data(serde_json::to_string(&msg).unwrap())));
            }
        } else {
            let empty_chunk = ChatCompletionChunk {
                id: id.clone(),
                object: "chat.completion.chunk".to_string(),
                created,
                model: model_name.to_string(),
                choices: vec![ChunkChoice {
                    index: 0,
                    delta: Delta {
                        role: None,
                        content: None,
                    },
                    finish_reason: Some("stop".to_string()),
                }],
            };
            events.push(Ok(Event::default().data(serde_json::to_string(&empty_chunk).unwrap())));
        }

        events.push(Ok(Event::default().data("[DONE]")));

        let sse_stream = Sse::new(stream::iter(events))
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)));

        let mut resp = sse_stream.into_response();
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        );
        resp.headers_mut().insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("no-cache"),
        );
        resp.headers_mut().insert(
            header::CONNECTION,
            HeaderValue::from_static("keep-alive"),
        );
        return resp;
    }

    if is_invoice_query {
        eprintln!("📋 Preparing invoice response JSON...");
    }
    
    match serde_json::to_string_pretty(&response) {
        Ok(s) => {
            if is_invoice_query {
                eprintln!("✅ Invoice response JSON serialized successfully ({} chars)", s.len());
            } else {
                eprintln!("=== RESPONSE JSON ===\n{}\n", s);
            }
        },
        Err(e) => {
            eprintln!("❌ ERROR: Failed to serialize response: {}", e);
            if is_invoice_query {
                eprintln!("   This is an invoice query - response may be lost!");
            }
        },
    }

    let mut resp = Json(response).into_response();
    
    if is_invoice_query {
        eprintln!("✅ Invoice response ready to send to client");
    }
    
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );

    if is_openwebui && request.stream {
        resp.headers_mut().insert(
            header::TRANSFER_ENCODING,
            HeaderValue::from_static("chunked"),
        );
    } else {
        resp.headers_mut().insert(
            header::CONNECTION,
            HeaderValue::from_static("close"),
        );
    }

    resp
}

// ---------------- /v1/models ----------------

#[derive(Serialize)]
pub struct ModelsResponse {
    pub object: String,
    pub data: Vec<ModelInfo>,
}

#[derive(Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
}

pub async fn models_handler(State(state): State<AppState>) -> Json<ModelsResponse> {
    let standard_ids = [
        "deepseek-r1-distill-qwen-7b-rag",
        "qwen-2.5-14b-instruct",
        "basilisk-coder-lora",
        "qwen-2.5-vl",
        "qwen35-9b-q5-k-m",
        "retrieval-only",
        "no-retrieval",
        "ministral-3-14b-reasoning",
    ];
    let mut data: Vec<ModelInfo> = vec![
        ModelInfo { id: "deepseek-r1-distill-qwen-7b-rag".to_string(), object: "model".to_string(), created: 1732800000, owned_by: "local".to_string() },
        ModelInfo { id: "qwen-2.5-14b-instruct".to_string(), object: "model".to_string(), created: 1732800000, owned_by: "local".to_string() },
        ModelInfo { id: "basilisk-coder-lora".to_string(), object: "model".to_string(), created: 1732800000, owned_by: "local (RAG-enabled)".to_string() },
        ModelInfo { id: "qwen-2.5-vl".to_string(), object: "model".to_string(), created: 1732800000, owned_by: "local".to_string() },
        ModelInfo { id: "qwen35-9b-q5-k-m".to_string(), object: "model".to_string(), created: 1732800000, owned_by: "local (loaded GGUF)".to_string() },
        ModelInfo { id: "retrieval-only".to_string(), object: "model".to_string(), created: 1732800000, owned_by: "local (rag debug)".to_string() },
        ModelInfo { id: "no-retrieval".to_string(), object: "model".to_string(), created: 1732800000, owned_by: "local (LLM only, no RAG)".to_string() },
        ModelInfo { id: "ministral-3-14b-reasoning".to_string(), object: "model".to_string(), created: 1732800000, owned_by: "local (vision + reasoning)".to_string() },
    ];
    if !standard_ids.contains(&state.loaded_llm_tag.as_str()) {
        data.push(ModelInfo {
            id: state.loaded_llm_tag.clone(),
            object: "model".to_string(),
            created: 1732800000,
            owned_by: "local (loaded GGUF)".to_string(),
        });
    }
    Json(ModelsResponse { object: "list".to_string(), data })
}

