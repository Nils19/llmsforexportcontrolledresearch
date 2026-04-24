use anyhow::{Result, Context};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::process::Command;
use tempfile::NamedTempFile;

#[derive(Debug, Serialize, Deserialize)]
pub struct VisionAnalysisResult {
    pub figure_id: String,
    pub page_num: i32,
    pub description: String,
    pub technical_details: Option<String>,
    pub extracted_text: Option<String>,
    pub key_elements: Option<Vec<String>>,
    pub confidence: f32,
    pub reasoning_trace: Option<String>,
}

pub struct VisionAnalyzer {
    python_path: String,
    script_path: String,
    api_key: String,
    base_url: String,
}

impl VisionAnalyzer {
    pub fn new(api_key: String, base_url: Option<String>) -> Result<Self> {
        let python_path = std::env::var("PYTHON_PATH")
            .unwrap_or_else(|_| "python3".to_string());
        
        let script_path = std::env::var("VISION_ANALYZER_PATH")
            .unwrap_or_else(|_| {
                "/home/rocm6/llmsforexportcontrolreasearch/preprocess/vision_analyzer.py".to_string()
            });
        
        let base_url = base_url.unwrap_or_else(|| "https://api.deepseek.com".to_string());
        
        Ok(VisionAnalyzer {
            python_path,
            script_path,
            api_key,
            base_url,
        })
    }
    
    pub async fn analyze_image(&self, image_path: &Path) -> Result<VisionAnalysisResult> {
        let image_path_str = image_path.to_str()
            .context("Invalid image path")?;
        
        // Create temp output file for results
        let output_file = NamedTempFile::new()?;
        let output_path = output_file.path().to_str()
            .context("Invalid temp path")?
            .to_string();
        
        // Call Python script
        let output = tokio::task::spawn_blocking({
            let python = self.python_path.clone();
            let script = self.script_path.clone();
            let api_key = self.api_key.clone();
            let base_url = self.base_url.clone();
            let image_path = image_path_str.to_string();
            let output_path = output_path.clone();
            
            move || {
                Command::new(python)
                    .arg(&script)
                    .arg("--pdf")
                    .arg(&image_path)
                    .arg("--output")
                    .arg(&output_path)
                    .arg("--api_key")
                    .arg(&api_key)
                    .arg("--base_url")
                    .arg(&base_url)
                    .arg("--max_figures")
                    .arg("1")
                    .output()
            }
        })
        .await??;
        
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            anyhow::bail!("Vision analysis failed: {}", stderr);
        }
        
        // Read results
        let results_json = std::fs::read_to_string(&output_path)?;
        let results: Vec<VisionAnalysisResult> = serde_json::from_str(&results_json)?;
        
        results.into_iter().next()
            .context("No results from vision analysis")
    }
    
    pub async fn analyze_pdf_figures(
        &self, 
        pdf_path: &Path,
        max_figures: Option<usize>
    ) -> Result<Vec<VisionAnalysisResult>> {
        let pdf_path_str = pdf_path.to_str()
            .context("Invalid PDF path")?;
        
        // Create temp output file
        let output_file = NamedTempFile::new()?;
        let output_path = output_file.path().to_str()
            .context("Invalid temp path")?
            .to_string();
        
        // Call Python script
        let output = tokio::task::spawn_blocking({
            let python = self.python_path.clone();
            let script = self.script_path.clone();
            let api_key = self.api_key.clone();
            let base_url = self.base_url.clone();
            let pdf_path = pdf_path_str.to_string();
            let output_path = output_path.clone();
            let max_fig = max_figures.unwrap_or(10);
            
            move || {
                Command::new(python)
                    .arg(&script)
                    .arg("--pdf")
                    .arg(&pdf_path)
                    .arg("--output")
                    .arg(&output_path)
                    .arg("--api_key")
                    .arg(&api_key)
                    .arg("--base_url")
                    .arg(&base_url)
                    .arg("--max_figures")
                    .arg(max_fig.to_string())
                    .output()
            }
        })
        .await??;
        
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            anyhow::bail!("Vision analysis failed: {}", stderr);
        }
        
        // Read results
        let results_json = std::fs::read_to_string(&output_path)?;
        let results: Vec<VisionAnalysisResult> = serde_json::from_str(&results_json)?;
        
        Ok(results)
    }
}
