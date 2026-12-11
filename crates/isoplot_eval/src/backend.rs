#[cfg(feature = "cranelift")]
mod cranelift;
mod fallback;

#[cfg(feature = "cranelift")]
pub use self::cranelift::Cranelift;
pub use self::fallback::Fallback;
