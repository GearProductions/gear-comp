//! Physical flare and bloom, taken from Gear Render: ghosts traced through real lens
//! prescriptions per wavelength band, coloured by thin-film coatings; bloom / glare as the
//! image convolved with the aperture's diffraction pattern and veiling glare (FFT). These
//! files are copies (module paths adapted), so that both stay identical in their results;
//! Gear Render's own code is not shared.

pub mod camera;
pub mod cpu;
pub mod gpu;
pub mod lens;
pub mod node;
pub mod optics;
pub mod setup;
pub mod spectral;
