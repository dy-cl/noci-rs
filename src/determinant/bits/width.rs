// determinant/bits/width.rs
/// Number of 64-bit words per spin occupation on both host and device.
pub(crate) const WORDS: usize = if cfg!(feature = "wide") { 4 } else { 2 };
