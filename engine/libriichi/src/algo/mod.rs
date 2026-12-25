//! This module includes essential mahjong algorithms including agari, shanten,
//! single-player calculators and score lookups.

pub mod agari;
pub mod point;
#[cfg(any(not(feature = "tables"), test))]
mod rows;
pub mod shanten;
pub mod sp;
