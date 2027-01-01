//! Digital Film: port of the GearFilm engine (film stock simulation) as a Gear Comp node.

pub mod adjust;
pub mod color;
pub mod display;
pub mod draw;
pub mod effects;
pub mod film;
pub mod params;

pub use params::DigitalFilmParams;
pub mod grain;
pub mod post;
