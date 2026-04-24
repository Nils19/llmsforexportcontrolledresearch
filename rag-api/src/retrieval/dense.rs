use crate::data::RagData;
use anyhow::Result;
use hnsw_rs::prelude::*;

pub struct DenseRetriever {
    hnsw: Hnsw<'static, f32, DistCosine>,
    dimension: usize,
}

impl DenseRetriever {
    pub fn new(rag_data: &RagData) -> Result<Self> {
        let dimension = rag_data.embeddings.ncols();
        let num_chunks = rag_data.embeddings.nrows();

        println!("Building HNSW index for {} chunks...", num_chunks);

        // HNSW parameters
        let max_nb_connection = 32; // M parameter — more connections = better recall at query time
        let ef_construction = 400;   // ef_c parameter — higher = better index quality
        let max_elements = num_chunks;

        let hnsw = Hnsw::<'static, f32, DistCosine>::new(
            max_nb_connection,
            max_elements,
            16,
            ef_construction,
            DistCosine,
        );

        // Insert all embeddings
        for i in 0..num_chunks {
            let embedding = rag_data.embeddings.row(i);
            let vec: Vec<f32> = embedding.to_vec();
            hnsw.insert((&vec, i));

            if (i + 1) % 100 == 0 {
                println!("  Indexed {}/{} chunks", i + 1, num_chunks);
            }
        }

        println!("HNSW index built successfully");

        Ok(DenseRetriever { hnsw, dimension })
    }

    pub fn search(&self, query_embedding: &[f32], k: usize) -> Vec<(usize, f32)> {
        // Set ef for search (higher = more accurate but slower)
        let ef_search = std::cmp::max(k * 2, 50);
        
        let neighbors = self.hnsw.search(query_embedding, k, ef_search);

        neighbors
            .into_iter()
            .map(|neighbor| (neighbor.d_id, neighbor.distance))
            .collect()
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }
}