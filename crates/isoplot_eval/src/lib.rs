mod backend;
mod kernel;
mod layout;

pub use backend::Fallback;
pub use kernel::{Evaluate, Kernel};

#[cfg(feature = "cranelift")]
pub use backend::Cranelift;
pub use layout::Layout;
