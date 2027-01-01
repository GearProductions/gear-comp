//! Pictures in OpenEXR files, with the feature `exr`. Every picture and clip a task gives comes as
//! `exr` too: it is smaller than `.npy`, keeps the values whole, and opens everywhere. The
//! pictures are [`npy::Picture`]s, so a program reads and writes both alike.
//!
//! One to four channels: `Y`, `Y A`, `R G B` or `R G B A`. The numbers are 32-bit floats, or
//! 16-bit ones for half the size; ZIP keeps every bit of them. No colour space is written: the
//! media of the request or the result says it.

use crate::npy::Picture;
use ::exr::prelude::{self as x, ReadChannels, ReadLayers, WritableImage};
use std::io::{Error, ErrorKind, Result};
use std::path::Path;

fn names(channels: usize) -> Option<&'static [&'static str]> {
    Some(match channels {
        1 => &["Y"],
        2 => &["Y", "A"],
        3 => &["R", "G", "B"],
        4 => &["R", "G", "B", "A"],
        _ => return None,
    })
}

fn wrong(e: impl std::fmt::Display) -> Error {
    Error::new(ErrorKind::InvalidData, e.to_string())
}

/// Writes a picture, in 16-bit floats when `half`.
pub fn write(path: &Path, p: &Picture, half: bool) -> Result<()> {
    let names = names(p.channels).ok_or_else(|| Error::new(ErrorKind::InvalidInput, "an EXR picture here has 1 to 4 channels"))?;
    if p.values.len() != p.width * p.height * p.channels || p.width == 0 || p.height == 0 {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "the picture has not as many numbers as its size says",
        ));
    }
    let channels = names.iter().enumerate().map(|(c, name)| {
        let values = p.values.iter().skip(c).step_by(p.channels).copied();
        let samples = match half {
            true => x::FlatSamples::F16(values.map(x::f16::from_f32).collect()),
            false => x::FlatSamples::F32(values.collect()),
        };
        x::AnyChannel::new(*name, samples)
    });
    let channels = x::AnyChannels::sort(channels.collect());
    let layer = x::Layer::new((p.width, p.height), x::LayerAttributes::default(), x::Encoding::SMALL_LOSSLESS, channels);
    x::Image::from_layer(layer).write().to_file(path).map_err(wrong)
}

/// Reads a picture written by [`write`], or any one of 1 to 4 channels named as it names them.
pub fn read(path: &Path) -> Result<Picture> {
    let bad = |why: String| Error::new(ErrorKind::InvalidData, format!("{}: {why}", path.display()));
    let image = x::read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .first_valid_layer()
        .all_attributes()
        .from_file(path)
        .map_err(|e| bad(e.to_string()))?;
    let layer = image.layer_data;
    let (width, height) = (layer.size.width(), layer.size.height());
    let found = &layer.channel_data.list;
    let names = names(found.len()).ok_or_else(|| bad(format!("it has {} channels, not 1 to 4", found.len())))?;
    let mut values = vec![0f32; width * height * names.len()];
    for (c, name) in names.iter().enumerate() {
        let channel = found
            .iter()
            .find(|ch| ch.name == **name)
            .ok_or_else(|| bad(format!("it has no channel {name}")))?;
        for (v, s) in values.iter_mut().skip(c).step_by(names.len()).zip(channel.sample_data.values_as_f32()) {
            *v = s;
        }
    }
    Ok(Picture {
        width,
        height,
        channels: names.len(),
        values,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_comes_back_whole_in_32_bits_and_to_the_half_in_16() {
        let dir = std::env::temp_dir();
        for channels in 1..=4 {
            let (width, height) = (7, 5);
            let values: Vec<f32> = (0..width * height * channels).map(|i| i as f32 * 0.37 - 3.0).collect();
            let p = Picture {
                width,
                height,
                channels,
                values,
            };
            let path = dir.join(format!("gear-exr-{}-{channels}.exr", std::process::id()));
            write(&path, &p, false).unwrap();
            assert_eq!(read(&path).unwrap(), p);
            write(&path, &p, true).unwrap();
            let back = read(&path).unwrap();
            let halves: Vec<f32> = p.values.iter().map(|v| crate::npy::from_half(crate::npy::to_half(*v))).collect();
            assert_eq!(back.values, halves);
            std::fs::remove_file(&path).unwrap();
        }
        let five = Picture {
            width: 1,
            height: 1,
            channels: 5,
            values: vec![0.0; 5],
        };
        assert!(write(&dir.join("gear-exr-five.exr"), &five, false).is_err());
    }
}
