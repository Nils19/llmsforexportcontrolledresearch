use anyhow::{Result, Context};
use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, Child};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Semaphore;
use serde::{Deserialize, Serialize};
use regex::Regex;
use std::collections::HashSet;
use futures_util::Stream;

/// LLM Engine using persistent llama-server
pub struct LLMEngine {
    server_url: String,
    server_process: Option<Arc<tokio::sync::Mutex<Child>>>,
    generation_semaphore: Arc<Semaphore>,
}

#[derive(Serialize)]
struct CompletionRequest {
    prompt: String,
    n_predict: u32,
    temperature: f32,
    top_p: f32,
    repeat_penalty: f32,
    repeat_last_n: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    image_data: Vec<ImageData>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
}

#[derive(Deserialize)]
struct StreamChunk {
    content: Option<String>,
    stop: Option<bool>,
}

#[derive(Serialize)]
struct ImageData {
    data: String,
    id: u32,
}

#[derive(Debug, Clone, Default)]
pub struct SamplingParams {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub repeat_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub seed: Option<i64>,
    pub stop: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct CompletionResponse {
    content: String,
    stop: bool,
}

impl LLMEngine {
    pub fn new(model_path: &Path, max_concurrent: usize) -> Result<Self> {
        Self::new_with_port(model_path, None, None, max_concurrent)
    }

    pub fn new_with_lora(
        model_path: &Path,
        lora_adapter_path: Option<&Path>,
        max_concurrent: usize,
    ) -> Result<Self> {
        Self::new_with_port(model_path, lora_adapter_path, None, max_concurrent)
    }

    fn new_with_port(
        model_path: &Path,
        lora_adapter_path: Option<&Path>,
        port: Option<u16>,
        max_concurrent: usize,
    ) -> Result<Self> {
        println!("Loading LLM model from {:?}...", model_path);

        let llama_server_path = PathBuf::from(
            std::env::var("LLAMA_SERVER_PATH")
                .unwrap_or_else(|_| 
                    "/home/rocm6/llmsforexportcontrolreasearch/llama.cpp/build-rocm/bin/llama-server".to_string()
                )
        );

        if !llama_server_path.exists() {
            anyhow::bail!("llama-server not found at {:?}", llama_server_path);
        }

        if !model_path.exists() {
            anyhow::bail!("Model file not found at {:?}", model_path);
        }

        // Assign unique port for each model
        static PORT_COUNTER: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(8081);
        let port = port.unwrap_or_else(|| PORT_COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst));

        // Find mmproj for vision models
        let mmproj_path = Self::find_mmproj(model_path);
        
        // Start llama-server
        let mut cmd = Command::new(&llama_server_path);
        
        // Set LD_LIBRARY_PATH for ROCm
        let lib_path = llama_server_path.parent()
            .unwrap_or_else(|| Path::new("/home/rocm6/llmsforexportcontrolreasearch/llama.cpp/build-rocm/bin"));
        let lib_path_str = lib_path.to_string_lossy();
        let ld_library_path = if let Ok(existing) = std::env::var("LD_LIBRARY_PATH") {
            format!("{}:{}", lib_path_str, existing)
        } else {
            lib_path_str.to_string()
        };
        cmd.env("LD_LIBRARY_PATH", ld_library_path);
        
        // GPU/CPU tuning — override via env for experimentation
        let ngl = env::var("RAG_LLAMA_NGL").ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(40);             // All layers on GPU (Phi-4 = 40 layers)
        let batch = env::var("RAG_LLAMA_BATCH").ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);            // Larger = faster prefill, needs VRAM
        let ubatch = env::var("RAG_LLAMA_UBATCH").ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(512);             // 256 can help some AMD cards in generation
        let threads = env::var("RAG_LLAMA_THREADS").ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| num_cpus::get().min(16) as u32);
        let threads_batch = env::var("RAG_LLAMA_THREADS_BATCH").ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(threads);         // More threads = faster prefill

        cmd.arg("-m").arg(model_path)
            .arg("--port").arg(port.to_string())
            .arg("--host").arg("127.0.0.1")
            .arg("-ngl").arg(ngl.to_string())
            .arg("-c").arg("16384")      // 16K context — Phi-4 native window (16GB VRAM)
            .arg("-b").arg(batch.to_string())
            .arg("-ub").arg(ubatch.to_string())
            .arg("-t").arg(threads.to_string())
            .arg("-tb").arg(threads_batch.to_string())
            .arg("--parallel").arg("1")  // Single slot = no overhead, faster
            .arg("--cont-batching")
            .arg("-fa").arg("on")        // Flash attention enabled
            .arg("--cache-type-k").arg("q8_0")  // Quantized KV cache — less VRAM, faster
            .arg("--cache-type-v").arg("q8_0")
            .arg("--min-p").arg("0.05"); // Min-P sampling for more coherent output

        if let Some(lora_path) = lora_adapter_path {
            if !lora_path.exists() {
                anyhow::bail!("LoRA adapter not found at {:?}", lora_path);
            }
            cmd.arg("--lora").arg(lora_path);
            println!("LoRA adapter: {:?}", lora_path);
        }

        if let Some(mmproj) = &mmproj_path {
            cmd.arg("--mmproj").arg(mmproj);
            println!("Vision enabled with mmproj: {:?}", mmproj);
        }

        println!("Starting llama-server on port {}...", port);
        let child = cmd.spawn().context("Failed to start llama-server")?;

        let server_url = format!("http://127.0.0.1:{}", port);
        
        // Wait for server to be ready
        let url = server_url.clone();
        std::thread::spawn(move || {
            for i in 0..60 {
                std::thread::sleep(std::time::Duration::from_millis(500));
                if let Ok(resp) = ureq::get(&format!("{}/health", url)).call() {
                    if resp.status() == 200 {
                        println!("✓ llama-server ready on {}", url);
                        return;
                    }
                }
                if i % 4 == 0 {
                    println!("Waiting for server... ({}/30s)", i / 2);
                }
            }
            eprintln!("Warning: llama-server health check timed out");
        });

        println!("LLM model loaded successfully");

        Ok(LLMEngine {
            server_url,
            server_process: Some(Arc::new(tokio::sync::Mutex::new(child))),
            generation_semaphore: Arc::new(Semaphore::new(max_concurrent)),
        })
    }

    fn find_mmproj(model_path: &Path) -> Option<PathBuf> {
        let model_dir = model_path.parent()?;
        let model_stem = model_path.file_stem()?.to_str()?;
        let base_name = model_stem.rsplitn(2, '-').nth(1).unwrap_or(model_stem);
        
        vec![
            format!("mmproj-{}-f16.gguf", base_name),
            format!("mmproj-model-f16.gguf"),
            "mmproj.gguf".to_string(),
        ]
        .iter()
        .map(|p| model_dir.join(p))
        .find(|p| p.exists())
    }

    pub async fn generate(&self, prompt: &str, max_tokens: u32) -> Result<(String, String)> {
        self.generate_with_options(prompt, max_tokens, None, false).await
    }

    pub async fn generate_with_temp(&self, prompt: &str, max_tokens: u32, temp: f32) -> Result<(String, String)> {
        let params = SamplingParams { temperature: Some(temp), ..Default::default() };
        self.generate_with_options(prompt, max_tokens, Some(&params), false).await
    }

    pub async fn generate_with_options(
        &self,
        prompt: &str,
        max_tokens: u32,
        params: Option<&SamplingParams>,
        skip_deduplication: bool,
    ) -> Result<(String, String)> {
        self.generate_with_images(prompt, &[], max_tokens, params, skip_deduplication).await
    }

    pub async fn generate_with_images(
        &self,
        prompt: &str,
        images: &[String],
        max_tokens: u32,
        params: Option<&SamplingParams>,
        skip_deduplication: bool,
    ) -> Result<(String, String)> {
        let _permit = self.generation_semaphore.acquire().await?;

        let temperature = params.and_then(|p| p.temperature).unwrap_or(0.5);
        let top_p = params.and_then(|p| p.top_p).unwrap_or(0.9);
        let repeat_penalty = params.and_then(|p| p.repeat_penalty).unwrap_or(1.1);
        let image_data: Vec<ImageData> = images.iter()
            .enumerate()
            .map(|(i, img)| ImageData { data: img.clone(), id: i as u32 })
            .collect();

        // Use caller-provided stop sequences, or sensible defaults
        let stop = params.and_then(|p| p.stop.clone()).or_else(|| Some(vec![
            "<|im_end|>".to_string(),
            "<|im_start|>".to_string(),
            "<|endoftext|>".to_string(),
            "<|end|>".to_string(),
            "<|end_of_text|>".to_string(),
            "<|eot_id|>".to_string(),
        ]));

        let request = CompletionRequest {
            prompt: prompt.to_string(),
            n_predict: max_tokens,
            temperature,
            top_p,
            repeat_penalty,
            repeat_last_n: 128,
            top_k: params.and_then(|p| p.top_k),
            presence_penalty: params.and_then(|p| p.presence_penalty),
            seed: params.and_then(|p| p.seed),
            stop,
            image_data,
            stream: None,
        };

        const COMPLETION_TIMEOUT_SECS: u64 = 120;
        let client = reqwest::Client::new();
        let response = client
            .post(&format!("{}/completion", self.server_url))
            .json(&request)
            .timeout(Duration::from_secs(COMPLETION_TIMEOUT_SECS))
            .send()
            .await
            .context("Failed to send request to llama-server")?;

        if !response.status().is_success() {
            let status = response.status();
            let error_text = response.text().await.unwrap_or_else(|_| "Unknown error".to_string());
            anyhow::bail!("llama-server error ({}): {}", status, error_text);
        }

        let completion: CompletionResponse = response.json().await
            .context("Failed to parse llama-server response")?;

        let mut text = completion.content;
        text = clean_llm_output(&text, skip_deduplication);

        let finish_reason = if completion.stop { "stop" } else { "length" };
        Ok((text, finish_reason.to_string()))
    }

    /// Stream completion tokens from llama-server. Yields content chunks as they arrive.
    /// For use when stream=true is requested by the client.
    pub async fn generate_stream(
        &self,
        prompt: String,
        max_tokens: u32,
        params: Option<SamplingParams>,
    ) -> Result<impl Stream<Item = Result<String, anyhow::Error>> + Send> {
        let permit = self.generation_semaphore.clone().acquire_owned().await?;

        let temperature = params.as_ref().and_then(|p| p.temperature).unwrap_or(0.5);
        let top_p = params.as_ref().and_then(|p| p.top_p).unwrap_or(0.9);
        let repeat_penalty = params.as_ref().and_then(|p| p.repeat_penalty).unwrap_or(1.1);
        let stop = params.as_ref().and_then(|p| p.stop.clone()).or_else(|| Some(vec![
            "<|im_end|>".to_string(),
            "<|im_start|>".to_string(),
            "<|endoftext|>".to_string(),
            "<|end|>".to_string(),
            "<|end_of_text|>".to_string(),
            "<|eot_id|>".to_string(),
        ]));

        let request = CompletionRequest {
            prompt,
            n_predict: max_tokens,
            temperature,
            top_p,
            repeat_penalty,
            repeat_last_n: 128,
            top_k: params.as_ref().and_then(|p| p.top_k),
            presence_penalty: params.as_ref().and_then(|p| p.presence_penalty),
            seed: params.as_ref().and_then(|p| p.seed),
            stop,
            image_data: vec![],
            stream: Some(true),
        };

        const COMPLETION_TIMEOUT_SECS: u64 = 120;
        let client = reqwest::Client::new();
        let response = client
            .post(&format!("{}/completion", self.server_url))
            .json(&request)
            .timeout(Duration::from_secs(COMPLETION_TIMEOUT_SECS))
            .send()
            .await
            .context("Failed to send request to llama-server")?;

        if !response.status().is_success() {
            let status = response.status();
            let error_text = response.text().await.unwrap_or_else(|_| "Unknown error".to_string());
            anyhow::bail!("llama-server error ({}): {}", status, error_text);
        }

        let byte_stream = response.bytes_stream();
        let _permit = permit;

        let stream = async_stream::stream! {
            let _permit = _permit;
            let mut buf = String::new();
            let mut stream = byte_stream;
            let mut done = false;

            while !done {
                use futures_util::StreamExt;
                match stream.next().await {
                    Some(Ok(chunk)) => {
                        let s = String::from_utf8_lossy(&chunk);
                        buf.push_str(&s);
                        while let Some(line_end) = buf.find('\n') {
                            let rest = buf.split_off(line_end + 1);
                            let line = std::mem::replace(&mut buf, rest);
                            let line = line.trim_end_matches('\n').trim();
                            if line.is_empty() { continue; }
                            // llama-server sends SSE: "data: {...}\n\n" - strip prefix before parsing
                            let json_str = line.strip_prefix("data: ").unwrap_or(line);
                            if json_str == "[DONE]" { done = true; break; }
                            match serde_json::from_str::<StreamChunk>(json_str) {
                                Ok(chunk) => {
                                    if let Some(content) = chunk.content {
                                        if !content.is_empty() {
                                            yield Ok(content);
                                        }
                                    }
                                    if chunk.stop == Some(true) {
                                        done = true;
                                        break;
                                    }
                                }
                                Err(_) => {}
                            }
                        }
                    }
                    Some(Err(e)) => {
                        yield Err(anyhow::anyhow!("Stream error: {}", e));
                        break;
                    }
                    None => break,
                }
            }
        };

        Ok(stream)
    }
}

impl Drop for LLMEngine {
    fn drop(&mut self) {
        if let Some(process) = &self.server_process {
            if let Ok(mut child) = process.try_lock() {
                let _ = child.kill();
                println!("Stopped llama-server at {}", self.server_url);
            }
        }
    }
}

// Cleaning functions
fn clean_llm_output(text: &str, skip_deduplication: bool) -> String {
    let mut cleaned = text.to_string();
    
    for bad in ["EOF by user", "<<EOF>>", "<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|im_start|>"] {
        cleaned = cleaned.replace(bad, "");
    }
    
    cleaned = strip_thinking_tags(&cleaned);
    
    if !skip_deduplication {
        cleaned = remove_repetitive_patterns(&cleaned);
    }
    
    cleaned.trim().to_string()
}

fn strip_thinking_tags(text: &str) -> String {
    let mut cleaned = text.to_string();
    let re = Regex::new(r"(?s)<think>.*?</think>").unwrap();
    cleaned = re.replace_all(&cleaned, "").to_string();
    
    if let Some(think_pos) = cleaned.find("<think>") {
        let after_think = &cleaned[think_pos..];
        if !after_think.contains("</think>") {
            cleaned = cleaned[..think_pos].to_string();
        }
    }
    
    cleaned.trim().to_string()
}

fn remove_repetitive_patterns(text: &str) -> String {
    let mut result = text.to_string();
    let repetitive_hyphen = Regex::new(r"([a-zA-Z]+-){4,}[a-zA-Z]*").unwrap();
    result = repetitive_hyphen.replace_all(&result, "").to_string();
    
    let lines: Vec<&str> = result.lines().collect();
    let mut processed_lines = Vec::new();
    
    for line in &lines {
        let words: Vec<&str> = line.split_whitespace().collect();
        let mut cleaned_words = Vec::new();
        let mut last_word = "";
        let mut repeat_count = 0;
        
        for word in words {
            if word == last_word {
                repeat_count += 1;
                if repeat_count < 3 {
                    cleaned_words.push(word);
                }
            } else {
                repeat_count = 0;
                cleaned_words.push(word);
                last_word = word;
            }
        }
        processed_lines.push(cleaned_words.join(" "));
    }
    
    let mut deduped_lines = Vec::new();
    let mut last_line = String::new();
    let mut repeat_count = 0;
    
    for line in processed_lines {
        let trimmed = line.trim();
        if trimmed.len() > 20 && trimmed == last_line {
            repeat_count += 1;
            if repeat_count < 3 {
                deduped_lines.push(line);
            } else {
                break;
            }
        } else {
            if trimmed != last_line {
                repeat_count = 0;
            }
            last_line = trimmed.to_string();
            deduped_lines.push(line);
        }
    }
    
    deduped_lines.join("\n")
}

// Evidence block builder
pub fn build_evidence_block(
    chunks: &[(String, String, f32)],
    max_context_length: usize,
    max_items: usize,
) -> (String, usize) {
    let mut context = String::new();
    let mut total_len = 0;
    let mut used = 0;

    for (chunk_id, text, score) in chunks.iter() {
        if used >= max_items { break; }
        let doc_name = chunk_id.split(':').next().unwrap_or("Unknown");
        let mut t = text.as_str();
        if total_len + t.len() > max_context_length {
            if total_len >= max_context_length { break; }
            let take = max_context_length - total_len;
            t = &t[..take];
        }
        let eid = format!("E{}", used + 1);
        context.push_str(&format!(
            "[{eid}] {doc} | score={score:.3}\n{text}\n\n",
            eid=eid, doc=doc_name, score=score, text=t
        ));
        total_len += t.len();
        used += 1;
    }
    (context.trim_end().to_string(), used)
}

// RAG prompt builder — ChatML format for Phi-4; aerospace/space mobility focus
pub fn build_rag_prompt(query: &str, chunks: &[(String, String, f32)], max_context_length: usize) -> String {
    let (evidence_block, _) = build_evidence_block(chunks, max_context_length, 10);
    format!(
r#"<|im_start|>system
You are a technical assistant specializing in aerospace engineering and space mobility.

RULES:
- Answer the question using your expertise. Use the evidence blocks below to support, refine, or add specifics to your answer — but only cite evidence that is directly relevant to the question.
- If the evidence is not relevant to the question, ignore it and answer from your own knowledge. Do NOT say "the evidence does not cover this" — just answer the question.
- For specific numbers, performance values, or claims drawn from the evidence, cite with [E#] at the end of the sentence.
- Include units with all numerical values (s, kN, K, W). Use SI unless the source uses otherwise.
- When citing performance numbers (Isp, thrust, efficiency, power), state which system they refer to.
- Do NOT invent numerical values not found in the evidence or your training knowledge.
- When multiple blocks give different values, compare them.
- Reference authors when named in the evidence.
- Report ranges and uncertainties as given.<|im_end|>
<|im_start|>user
{q}

Evidence:
{ev}<|im_end|>
<|im_start|>assistant
"#,
        q = query,
        ev = evidence_block
    )
}

// Continue prompt builder
pub fn build_continue_prompt(prev: &str) -> String {
    let tail = prev.chars().rev().take(1200).collect::<String>().chars().rev().collect::<String>();
    format!(
r#"<|im_start|>system
Continue the answer exactly from where it stopped. Do not repeat previous sentences. Keep the same style and citation rules. Finish any incomplete sentence and conclude naturally.<|im_end|>
<|im_start|>user
Previous tail:
{tail}<|im_end|>
<|im_start|>assistant
"#, tail = tail)
}

// Check if answer looks cut off
pub fn looks_cut_off(s: &str) -> bool {
    let trimmed = s.trim_end();
    if trimmed.is_empty() { return false; }
    let end_ok = trimmed.ends_with('.') || trimmed.ends_with('!') || trimmed.ends_with('?');
    if end_ok { return false; }
    trimmed.chars().rev().take(120).any(|c| c.is_alphabetic())
}

/// Verify citations: ensure [E#] is only used when the cited chunk actually contains
/// the key numbers in the preceding sentence. If not, fix to the chunk that does, or remove.
pub fn verify_and_fix_citations(answer: &str, chunk_texts: &[&str]) -> String {
    if chunk_texts.is_empty() {
        return answer.to_string();
    }
    let citation_re = Regex::new(r"\[E(\d+)\]").unwrap();
    let number_re = Regex::new(r"\d+(?:\.\d+)?").unwrap();
    let mut replacements: Vec<(usize, usize, String)> = Vec::new(); // (start, end, new_str)

    for cap in citation_re.captures_iter(answer) {
        let full = cap.get(0).unwrap();
        let num_str = cap.get(1).unwrap().as_str();
        let cited_idx = num_str.parse::<usize>().unwrap_or(1);
        let cited_idx = cited_idx.saturating_sub(1); // E1 -> 0
        let start = full.start();
        let end = full.end();

        // Sentence context: up to ~250 chars before this citation
        let context_start = answer[..start]
            .char_indices()
            .rev()
            .take(250)
            .find(|(_, c)| *c == '.' || *c == '!' || *c == '?' || *c == '\n')
            .map(|(i, _)| i + 1)
            .unwrap_or(0);
        let context = &answer[context_start..start];

        let numbers: Vec<String> = number_re
            .find_iter(context)
            .map(|m| m.as_str().to_string())
            .collect();
        if numbers.is_empty() {
            continue; // No numbers to verify, keep citation
        }

        let chunk_contains_any = |text: &str| -> bool {
            numbers.iter().any(|n| text.contains(n.as_str()))
        };

        let cited_ok = cited_idx < chunk_texts.len() && chunk_contains_any(chunk_texts[cited_idx]);
        if cited_ok {
            continue;
        }

        // Cited chunk doesn't contain the numbers — find which chunk does
        let correct_idx = chunk_texts
            .iter()
            .position(|t| chunk_contains_any(t));
        match correct_idx {
            Some(idx) => {
                let new_cite = format!("[E{}]", idx + 1);
                replacements.push((start, end, new_cite));
            }
            None => {
                // No chunk contains these numbers — remove citation to avoid false attribution
                replacements.push((start, end, String::new()));
            }
        }
    }

    // Apply from end to start so indices stay valid
    replacements.sort_by_key(|(s, _, _)| std::cmp::Reverse(*s));
    let mut out = answer.to_string();
    for (start, end, new_str) in replacements {
        out.replace_range(start..end, &new_str);
    }
    out
}

/// Assess retrieval confidence and return an optional warning prefix.
///
/// Evaluates the quality of retrieved evidence based on scores and count.
/// Returns `Some(warning_string)` when confidence is low, `None` otherwise.
pub fn retrieval_confidence_prefix(scores: &[f32], similarity_scores: &[f32]) -> Option<String> {
    if scores.is_empty() {
        return Some("**Note:** No relevant evidence was found in the knowledge base for this query. The following answer is based on general knowledge and may not be accurate for your specific context.\n\n".to_string());
    }

    let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let max_sim = if similarity_scores.is_empty() {
        0.0
    } else {
        similarity_scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
    };
    let relevant_count = similarity_scores.iter().filter(|&&s| s >= 0.5).count();

    // Low confidence: best similarity below 0.50 or no relevant chunks
    if max_sim < 0.50 {
        return Some(format!(
            "**Low confidence** — the retrieved evidence has limited relevance to this query (best similarity: {:.0}%, {} relevant chunks). Treat specific numbers with caution.\n\n",
            max_sim * 100.0,
            relevant_count
        ));
    }

    None // High confidence — no prefix needed
}

/// Build a short prompt to expand/paraphrase a short query.
/// Returns a prompt that, when sent to the LLM, yields 1–2 paraphrases.
pub fn build_query_expansion_prompt(query: &str) -> String {
    format!(
r#"<|im_start|>system
Paraphrase the given technical question in two different ways using different terminology. Output ONLY the two paraphrases, one per line, no numbering or explanation.<|im_end|>
<|im_start|>user
{q}<|im_end|>
<|im_start|>assistant
"#,
        q = query
    )
}

/// Check whether a query is "short" enough to benefit from expansion.
/// Heuristic: fewer than 10 words and no complex structure.
pub fn query_needs_expansion(query: &str) -> bool {
    let word_count = query.split_whitespace().count();
    word_count >= 2 && word_count < 10
}

/// Parse the LLM's paraphrase output into individual paraphrases.
/// Returns up to 2 non-empty lines.
pub fn parse_paraphrases(llm_output: &str) -> Vec<String> {
    llm_output
        .lines()
        .map(|l| l.trim().trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ')' || c == '-').trim().to_string())
        .filter(|l| !l.is_empty() && l.len() > 5)
        .take(2)
        .collect()
}

/// Lightweight answer quality gate.
///
/// Checks whether the generated answer actually addresses the query by looking
/// for overlap between key query terms and answer content. Returns `true` if
/// the answer passes the quality gate.
///
/// When the answer fails, callers can retry with an expanded query or prepend
/// a caveat to the response.
pub fn answer_passes_quality_gate(query: &str, answer: &str) -> bool {
    let answer_lower = answer.to_lowercase();
    let query_lower = query.to_lowercase();

    // Skip gate for very short answers (likely an "I don't know" response)
    if answer.len() < 60 {
        return true;
    }

    // Extract significant query words (>= 4 chars, not stopwords)
    let stopwords: std::collections::HashSet<&str> = [
        "what", "which", "where", "when", "does", "have", "that", "this",
        "from", "with", "about", "into", "than", "them", "they", "been",
        "some", "could", "would", "their", "there", "these", "those",
        "also", "each", "more", "most", "such", "very", "between",
    ].iter().copied().collect();

    let query_terms: Vec<&str> = query_lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 4 && !stopwords.contains(w))
        .collect();

    if query_terms.is_empty() {
        return true; // Can't evaluate, pass by default
    }

    // Check how many key query terms appear in the answer
    let hits = query_terms.iter().filter(|t| answer_lower.contains(**t)).count();
    let ratio = hits as f32 / query_terms.len() as f32;

    // Also check for evasion patterns
    let evasive = answer_lower.contains("i cannot")
        || answer_lower.contains("i'm unable")
        || answer_lower.contains("not mentioned in the evidence")
        || answer_lower.contains("the evidence does not");

    // Pass if at least 30% of query terms are in the answer, OR if it's an honest evasion
    ratio >= 0.3 || evasive
}

/// Build a general-knowledge prompt when no relevant evidence is found in the corpus.
/// Used as a fallback so the model answers from its training data instead of hallucinating
/// citations to irrelevant chunks.
pub fn build_general_knowledge_prompt(query: &str) -> String {
    format!(
r#"<|im_start|>system
You are a technical assistant specializing in aerospace engineering, space systems, and related sciences.

The document library does not contain relevant information for this query. Answer using your general technical knowledge.

RULES:
- Provide accurate, well-established technical knowledge
- Use proper terminology and SI units
- Distinguish well-established facts from areas of active research
- You may cite well-known constants (g = 9.81 m/s², c = 3×10⁸ m/s)
- Do NOT invent specific performance numbers for particular systems
- Structure your answer clearly; use headings for longer explanations<|im_end|>
<|im_start|>user
{q}<|im_end|>
<|im_start|>assistant
"#,
        q = query
    )
}

/// Build a general-knowledge prompt when no relevant evidence is found in the corpus (conversational variant).
pub fn build_conversational_general_knowledge_prompt(conversation_history: &str, query: &str) -> String {
    format!(
r#"<|im_start|>system
You are a technical assistant specializing in aerospace engineering, space systems, and related sciences.

The document library does not contain relevant information for this query. Answer using your general technical knowledge. Consider the conversation history when answering.<|im_end|>
<|im_start|>user
Previous conversation:
{history}

Current question: {q}<|im_end|>
<|im_start|>assistant
"#,
        history = conversation_history,
        q = query
    )
}

/// Build a quality gate note when the answer doesn't address the query well.
pub fn quality_gate_note(query: &str) -> String {
    format!(
        "**Note:** The retrieved evidence may not directly address \"{}\" — the answer below is the best interpretation based on available documents.\n\n",
        if query.len() > 80 { &query[..80] } else { query }
    )
}

// Deduplicate citations
pub fn deduplicate_citations(answer: &str) -> String {
    let citation_re = Regex::new(r"\[E(\d+)\]").unwrap();
    let mut seen = HashSet::new();
    let mut result = String::new();
    let mut last_end = 0;
    
    for cap in citation_re.captures_iter(answer) {
        let m = cap.get(0).unwrap();
        let cite_num = &cap[1];
        
        result.push_str(&answer[last_end..m.start()]);
        
        if !seen.contains(cite_num) {
            result.push_str(m.as_str());
            seen.insert(cite_num.to_string());
        }
        
        last_end = m.end();
    }
    
    result.push_str(&answer[last_end..]);
    result
}
