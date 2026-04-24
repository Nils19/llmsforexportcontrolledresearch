pub mod query;
pub mod health;
pub mod openai_compat;

// Re-export for easier access
pub use query::{AppState, query_handler};
pub use health::health_handler;
