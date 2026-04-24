use crate::data::RagData;
use anyhow::Result;
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::*;
use tantivy::{doc, Index, IndexWriter, ReloadPolicy, TantivyDocument};
use std::path::Path;

pub struct BM25Retriever {
    index: Index,
    schema: Schema,
    chunk_id_field: Field,
    text_field: Field,
}

impl BM25Retriever {
    pub fn new(rag_data: &RagData, index_path: &Path) -> Result<Self> {
    println!("Building BM25 index...");

    // Build schema
    let mut schema_builder = Schema::builder();
    let chunk_id_field = schema_builder.add_text_field("chunk_id", STRING | STORED);
    let text_field = schema_builder.add_text_field("text", TEXT | STORED);
    let schema = schema_builder.build();

    // Create or open index
    let index = if index_path.exists() {
        println!("Loading existing BM25 index from {:?}", index_path);
        Index::open_in_dir(index_path)?
    } else {
        println!("Creating new BM25 index at {:?}", index_path);
        std::fs::create_dir_all(index_path)?;
        let index = Index::create_in_dir(index_path, schema.clone())?;
        
        // Index all documents
        let mut index_writer: IndexWriter = index.writer(50_000_000)?;

        for doc in &rag_data.docs {
            index_writer.add_document(doc!(
                chunk_id_field => doc.chunk_id.clone(),
                text_field => doc.text.clone(),
            ))?;
        }

        index_writer.commit()?;
        println!("BM25 index built with {} documents", rag_data.docs.len());
        index
    };

    Ok(BM25Retriever {
        index,
        schema,
        chunk_id_field,
        text_field,
    })
}
    pub fn search(&self, query_text: &str, k: usize) -> Result<Vec<(String, f32)>> {
    let reader = self
        .index
        .reader_builder()
        .reload_policy(ReloadPolicy::OnCommitWithDelay)
        .try_into()?;

    let searcher = reader.searcher();

    // Sanitize query: escape special Tantivy characters
    let sanitized = Self::sanitize_query(query_text);
    
    // Parse query
    let query_parser = QueryParser::for_index(&self.index, vec![self.text_field]);
    let query = query_parser.parse_query(&sanitized)?;

    // Search
    let top_docs = searcher.search(&query, &TopDocs::with_limit(k))?;

    let mut results = Vec::new();
    for (score, doc_address) in top_docs {
        let retrieved_doc = searcher.doc::<TantivyDocument>(doc_address)?;
        if let Some(chunk_id_value) = retrieved_doc.get_first(self.chunk_id_field) {
            if let Some(chunk_id) = chunk_id_value.as_str() {
                results.push((chunk_id.to_string(), score));
            }
        }
    }

    Ok(results)
}

    /// Sanitize query text to avoid Tantivy parse errors
    /// Escapes: + - && || ! ( ) { } [ ] ^ " ~ * ? : \ /
    fn sanitize_query(text: &str) -> String {
        let special_chars = ['+', '-', '&', '|', '!', '(', ')', '{', '}', 
                            '[', ']', '^', '"', '~', '*', '?', ':', '\\', '/'];
        
        let mut result = String::with_capacity(text.len() * 2);
        for c in text.chars() {
            if special_chars.contains(&c) {
                result.push('\\');
            }
            result.push(c);
        }
        result
    }
}
