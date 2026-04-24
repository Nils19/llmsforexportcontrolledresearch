use anyhow::{Context, Result};
use ndarray::Array2;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocRecord {
    pub doc_id: String,
    pub chunk_id: String,
    pub text: String,
    #[serde(default)]
    pub summary: Option<String>,
    #[serde(default)]
    pub section_title: Option<String>,
    pub section_level: i32,
    pub page_num: i32,
    #[serde(default)]
    pub lang: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Figure {
    pub figure_id: String,
    #[serde(default)]
    pub caption: Option<String>,
    #[serde(default)]
    pub bbox: Option<[f64; 4]>,
    #[serde(default)]
    pub page_num: Option<i32>,
    #[serde(default)]
    pub vision_confidence: Option<f64>,
    #[serde(default)]
    pub figure_type: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
}

// Put derive BEFORE #[serde(transparent)] to silence the legacy helper warning
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TableRow(pub HashMap<String, String>);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableEntry {
    pub table_id: String,
    pub page_num: i32,
    pub data: Vec<TableRow>,
    #[serde(default)]
    pub bbox: Option<[f64; 4]>,
    #[serde(default)]
    pub accuracy: Option<f64>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub caption: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EquationEntry {
    pub latex: String,
    #[serde(default)]
    pub bbox: Option<[f64; 4]>,
    #[serde(default)]
    pub confidence: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaRecord {
    pub doc_id: String,
    pub chunk_id: String,
    #[serde(default)]
    pub section_title: Option<String>,
    pub section_level: i32,
    pub page_num: i32,
    #[serde(default)]
    pub bbox: Option<[f64; 4]>,
    #[serde(default)]
    pub figures: Vec<Figure>,
    #[serde(default)]
    pub tables: Vec<TableEntry>,
    #[serde(default)]
    pub equations: Vec<EquationEntry>,
    #[serde(default)]
    pub has_equation: bool,
    #[serde(default)]
    pub lang: Option<String>,
    #[serde(default)]
    pub acl_hash: Option<String>,
}

pub struct RagData {
    pub docs: Vec<DocRecord>,
    pub embeddings: Array2<f32>,
    pub metadata: HashMap<String, MetaRecord>,
    pub idx_to_chunk_id: HashMap<usize, String>,
    pub chunk_id_to_idx: HashMap<String, usize>,
}


impl RagData {
    pub fn load(
        docs_path: &Path,
        embeddings_path: &Path,
        meta_path: &Path,
    ) -> Result<Self> {
        println!("Loading docs from {:?}...", docs_path);
        let docs = Self::load_docs(docs_path)?;
        println!("Loaded {} document chunks", docs.len());

        println!("Loading embeddings from {:?}...", embeddings_path);
        let embeddings = Self::load_embeddings(embeddings_path)?;
        println!("Loaded embeddings with shape {:?}", embeddings.dim());

        println!("Loading metadata from {:?}...", meta_path);
        let metadata = Self::load_metadata(meta_path)?;
        println!("Loaded metadata for {} chunks", metadata.len());

        // Validate consistency
        if docs.len() != embeddings.nrows() {
            anyhow::bail!(
                "Mismatch: {} docs but {} embedding rows",
                docs.len(),
                embeddings.nrows()
            );
        }

        if docs.len() != metadata.len() {
            anyhow::bail!(
                "Mismatch: {} docs but {} metadata records",
                docs.len(),
                metadata.len()
            );
        }

        let mut idx_to_chunk_id = HashMap::new();
        let mut chunk_id_to_idx = HashMap::new();
        for (i, d) in docs.iter().enumerate() {
            idx_to_chunk_id.insert(i, d.chunk_id.clone());
            chunk_id_to_idx.insert(d.chunk_id.clone(), i);
        }

        Ok(RagData {
            docs,
            embeddings,
            metadata,
            idx_to_chunk_id,
            chunk_id_to_idx,
        })
    }

    fn load_docs(path: &Path) -> Result<Vec<DocRecord>> {
        let file = File::open(path)
            .context(format!("Failed to open docs file: {:?}", path))?;
        let reader = BufReader::new(file);

        let mut docs = Vec::new();
        for (line_num, line) in reader.lines().enumerate() {
            let line = line.context(format!("Failed to read line {}", line_num + 1))?;
            if line.trim().is_empty() {
                continue;
            }

            let doc: DocRecord = serde_json::from_str(&line)
                .context(format!("Failed to parse JSON at line {}", line_num + 1))?;
            docs.push(doc);
        }

        Ok(docs)
    }
    
    fn load_embeddings(path: &Path) -> Result<Array2<f32>> {
        // Pass the path directly instead of opening a File
        let arr: Array2<f32> = ndarray_npy::read_npy(path)
            .context("Failed to parse .npy file")?;

        Ok(arr)
    }

    fn load_metadata(path: &Path) -> Result<HashMap<String, MetaRecord>> {
        let file = File::open(path)
            .context(format!("Failed to open metadata file: {:?}", path))?;
        let reader = BufReader::new(file);

        let metadata: HashMap<String, MetaRecord> = serde_json::from_reader(reader)
            .context("Failed to parse metadata JSON")?;

        Ok(metadata)
    }

    pub fn get_chunk(&self, idx: usize) -> Option<(&DocRecord, &MetaRecord)> {
        let doc = self.docs.get(idx)?;
        let meta = self.metadata.get(&doc.chunk_id)?;
        Some((doc, meta))
    }

    /// Find all chunks from documents matching a doc_id pattern (case-insensitive partial match)
    pub fn find_chunks_by_doc_pattern(&self, pattern: &str) -> Vec<(String, String)> {
        let pattern_lower = pattern.to_lowercase();
        self.docs
            .iter()
            .filter(|doc| doc.doc_id.to_lowercase().contains(&pattern_lower))
            .map(|doc| (doc.chunk_id.clone(), doc.text.clone()))
            .collect()
    }
}

// Helper methods for safer access
impl MetaRecord {
    /// Get language with fallback to "unknown"
    pub fn lang_or_default(&self) -> &str {
        self.lang.as_deref().unwrap_or("unknown")
    }

    /// Get ACL hash with fallback to empty string
    pub fn acl_hash_or_default(&self) -> &str {
        self.acl_hash.as_deref().unwrap_or("")
    }
}

impl DocRecord {
    /// Get language with fallback to "unknown"
    pub fn lang_or_default(&self) -> &str {
        self.lang.as_deref().unwrap_or("unknown")
    }
}