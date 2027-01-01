//! Frames of pixels in a file both sides map: nothing is copied through a pipe.

use crate::wire::FrameJob;
use std::path::Path;

/// The floats of one picture.
pub fn floats(width: u32, height: u32) -> usize {
    width as usize * height as usize * 4
}

/// A mapped frame file.
pub struct FrameFile {
    map: memmap2::MmapMut,
}

impl FrameFile {
    /// Makes a file for `pictures` pictures of `floats` each.
    pub fn create(path: &Path, pictures: usize, floats: usize) -> Result<FrameFile, String> {
        let say = |e: std::io::Error| format!("{}: {e}", path.display());
        let mut o = std::fs::OpenOptions::new();
        o.read(true).write(true).create_new(true);
        #[cfg(windows)]
        {
            // FILE_ATTRIBUTE_TEMPORARY: kept in memory as long as there is room
            std::os::windows::fs::OpenOptionsExt::attributes(&mut o, 0x100);
        }
        let f = o.open(path).map_err(say)?;
        f.set_len((pictures * floats * 4) as u64).map_err(say)?;
        // SAFETY: the file is in this session's own folder; only the two sides write in it, in turn
        Ok(FrameFile {
            map: unsafe { memmap2::MmapMut::map_mut(&f) }.map_err(say)?,
        })
    }

    /// Opens the file of a job, checking that it has the size the job says.
    pub fn open(folder: &Path, job: &FrameJob) -> Result<FrameFile, String> {
        if job.file.is_empty() || !job.file.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return Err(format!("\"{}\" is not a frame's file", job.file));
        }
        let path = folder.join(&job.file);
        let say = |e: std::io::Error| format!("{}: {e}", path.display());
        let f = std::fs::OpenOptions::new().read(true).write(true).open(&path).map_err(say)?;
        let need = ((job.inputs.len() + 1) * floats(job.width, job.height) * 4) as u64;
        if f.metadata().map_err(say)?.len() < need || need == 0 {
            return Err(format!("{} is smaller than its frame", path.display()));
        }
        // SAFETY: as in `create`
        Ok(FrameFile {
            map: unsafe { memmap2::MmapMut::map_mut(&f) }.map_err(say)?,
        })
    }

    pub fn floats_mut(&mut self) -> &mut [f32] {
        bytemuck::cast_slice_mut(&mut self.map)
    }
}
