//! Sequential delivery readback. The playback reader may seek, clamp an
//! out-of-range index or return a later picture after a gap. None of those
//! operations is valid when comparing an ordered edit.
use super::{extract, Decoder, RawFrame, VideoInfo};
use anyhow::{ensure, Context, Result};
use ff::ffi;
use ffmpeg_next as ff;
use std::path::Path;

/// Decoder for a constant-rate review beginning at timestamp zero.
pub struct ReviewReader {
    inner: Decoder,
    step: i64,
    draining: bool,
}

impl ReviewReader {
    pub fn open(path: &Path, fps: [i32; 2]) -> Result<Self> {
        ensure!(fps[0] > 0 && fps[1] > 0, "invalid review frame rate");
        // Prefer slice threading. One command can hold four 4K decoders.
        let inner = Decoder::open(path, false)?;
        let step = extract::step(inner.time_base, fps)?;
        Ok(Self { inner, step, draining: false })
    }

    pub fn info(&self) -> &VideoInfo {
        &self.inner.info
    }

    /// The next picture in presentation order. Reject a gap, duplicate or
    /// corrupt picture instead of treating its neighbour as the reference.
    pub fn picture(&mut self) -> Result<Option<RawFrame>> {
        let d = &mut self.inner;
        let mut frame = ff::frame::Video::empty();
        loop {
            match d.decoder.receive_frame(&mut frame) {
                Ok(()) => {
                    let stamp = d.next.checked_mul(self.step).context("picture time overflow")?;
                    let alpha = d.info.has_alpha;
                    check_picture(&frame, stamp, alpha)?;
                    d.next += 1;
                    return d.raw(frame).map(Some);
                }
                Err(ff::Error::Eof) => return Ok(None),
                Err(ff::Error::Other { errno }) if errno == ff::util::error::EAGAIN && !self.draining => {}
                Err(e) => return Err(e.into()),
            }
            loop {
                let mut packet = ff::Packet::empty();
                match packet.read(&mut d.input) {
                    Ok(()) if packet.stream() != d.stream => continue,
                    Ok(()) => {
                        ensure!(!packet.is_corrupt() && packet.size() > 0, "bad picture packet");
                        d.decoder.send_packet(&packet)?;
                    }
                    Err(ff::Error::Eof) => {
                        d.decoder.send_eof()?;
                        self.draining = true;
                    }
                    Err(e) => return Err(e.into()),
                }
                break;
            }
        }
    }
}

fn check_picture(frame: &ff::frame::Video, stamp: i64, alpha: bool) -> Result<()> {
    ensure!(frame.pts() == Some(stamp), "expected decoded video timestamp {stamp}, got {:?}", frame.pts());
    // Read the decode error flags while the AVFrame is alive. Not all
    // decoders mark a concealed error with AV_FRAME_FLAG_CORRUPT.
    let errors = unsafe { (*frame.as_ptr()).decode_error_flags };
    ensure!(!frame.is_corrupt() && errors == 0, "corrupt decoded picture");
    if alpha {
        let desc = unsafe { ffi::av_pix_fmt_desc_get(frame.format().into()) };
        ensure!(!desc.is_null() && unsafe { (*desc).flags } & ffi::AV_PIX_FMT_FLAG_ALPHA as u64 != 0, "missing decoded alpha");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readback_requires_exact_pts_and_unconcealed_samples() {
        let mut frame = ff::frame::Video::empty();
        assert!(check_picture(&frame, 0, false).is_err());
        frame.set_pts(Some(2));
        assert!(check_picture(&frame, 1, false).is_err());
        assert!(check_picture(&frame, 3, false).is_err());
        assert!(check_picture(&frame, 2, false).is_ok());
        frame.set_format(ff::format::Pixel::YUV420P);
        assert!(check_picture(&frame, 2, true).is_err());
        frame.set_format(ff::format::Pixel::YUVA444P10LE);
        assert!(check_picture(&frame, 2, true).is_ok());
        unsafe { (*frame.as_mut_ptr()).decode_error_flags = 1 };
        assert!(check_picture(&frame, 2, true).is_err());
    }
}
