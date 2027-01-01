//! Camera solve (match-move): from 2D tracks of a static scene filmed by one moving camera, the
//! camera's position and orientation at every frame, its focal length and radial distortion,
//! and the 3D position of every tracked point.
//!
//! Conventions (computer vision): a camera looks down its +z axis, x right, y down; a pose maps
//! world points into the camera (`X_c = R X_w + t`); image coordinates are pixels, y down, origin
//! at the top-left corner of the image (pixel centres at i + 0.5); the principal point is the
//! image centre. Distortion is radial (Brown-Conrady terms k1, k2) on normalized coordinates.
//! The engine turns all this into its own conventions (y up, camera looking down −z).
//!
//! The pipeline (`solve`):
//! 1. two keyframes with enough parallax, their relative pose from the essential matrix
//!    (five-point solver, `five_point`) inside RANSAC; a shot that a rotation alone explains
//!    (tripod pan) is solved as a pure rotation instead (`solve::Mode`);
//! 2. the other frames registered one by one by EPnP (`epnp`) inside RANSAC, new points
//!    triangulated as soon as two cameras see them with enough angle (`triangulate`);
//! 3. sparse bundle adjustment (`ba`): Levenberg–Marquardt over the cameras, the points, the
//!    focal length and the distortion, the points eliminated by the Schur complement;
//!    observations that disagree are rejected and the adjustment run again.
//!
//! `synth` builds synthetic shots with a known camera (the test bench) and measures a solve
//! against them.

pub mod align;
pub mod ba;
pub mod camera;
pub mod epnp;
pub mod five_point;
pub mod homography;
pub mod ransac;
pub mod rng;
pub mod solve;
pub mod synth;
pub mod triangulate;

pub use camera::{Intrinsics, Pose};
pub use solve::{solve, FocalMode, Mode, Progress, Solution, SolveInput, SolveTrack};

pub type V3 = nalgebra::Vector3<f64>;
pub type M3 = nalgebra::Matrix3<f64>;
