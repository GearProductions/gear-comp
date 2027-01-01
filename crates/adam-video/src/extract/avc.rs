//! Splice whole intervals of an AVC review in packet order. A sync flag alone
//! can mark a recovery point with references to earlier pictures. Only accept
//! a fresh IDR at every join. Reject in-band changes to decoder parameters.
use super::{layout, Pictures};
use anyhow::{bail, ensure, Context, Result};
use ffmpeg_next as ff;

struct Config {
    parameters: Vec<Vec<u8>>,
}

impl Config {
    // Limit this path to avc1 samples with four-byte NAL lengths. The original
    // stream description survives every join. Repeated SPS/PPS must match it.
    fn parse(mut data: &[u8]) -> Result<Self> {
        ensure!(data.len() >= 7 && data[0] == 1 && data[4] == 0xff, "expected avcC with four-byte NAL lengths");
        let mut sets = Vec::new();
        data = &data[5..];
        for kind in [7, 8] {
            let (&len, rest) = data.split_first().context("missing AVC parameter count")?;
            data = rest;
            let count = if kind == 7 { len & 31 } else { len };
            ensure!(count > 0, "missing AVC parameter set type {kind}");
            for _ in 0..count {
                let size = usize::from(u16::from_be_bytes(data.get(..2).context("missing AVC parameter length")?.try_into()?));
                let unit = data.get(2..2 + size).context("short AVC parameter set")?;
                ensure!(size > 1 && unit[0] & 0x9f == kind, "invalid AVC parameter set type {kind}");
                sets.push(unit.to_vec());
                data = &data[2 + size..];
            }
        }
        Ok(Self { parameters: sets })
    }

    fn check(&self, mut data: &[u8], key: bool, join: bool) -> Result<()> {
        let mut idr = None;
        while !data.is_empty() {
            let size = usize::try_from(u32::from_be_bytes(data.get(..4).context("missing AVC NAL length")?.try_into()?))?;
            data = &data[4..];
            ensure!(size > 0 && size <= data.len(), "invalid AVC NAL length");
            let (unit, rest) = data.split_at(size);
            data = rest;
            ensure!(unit[0] & 0x80 == 0, "invalid AVC NAL header");
            match unit[0] & 31 {
                kind @ (1 | 5) => {
                    let is_idr = kind == 5;
                    ensure!(size >= 2 && (!is_idr || unit[0] & 0x60 != 0), "invalid AVC slice header");
                    ensure!(*idr.get_or_insert(is_idr) == is_idr, "mixed AVC picture types");
                }
                7 | 8 => ensure!(self.parameters.iter().any(|p| p == unit), "AVC parameter sets changed"),
                6 | 9 | 10 | 11 | 12 => {} // SEI, delimiter, end or padding
                kind => bail!("unsupported AVC NAL type {kind}"),
            }
        }
        let idr = idr.context("missing AVC picture")?;
        ensure!(!join || (key && idr), "MP4 splice must start on a sync IDR picture");
        ensure!(key == idr, "AVC IDR and sync flag disagree");
        Ok(())
    }

    fn packet(&self, p: &ff::Packet, index: i64, ticks: i64, join: bool) -> Result<()> {
        use ff::codec::packet::side_data::Type;
        ensure!(
            !p.is_corrupt() && !p.side_data().any(|s| matches!(s.kind(), Type::NewExtraData | Type::ParamChange)),
            "invalid or changing AVC stream"
        );
        let stamp = index.checked_mul(ticks).context("MP4 timestamp overflow")?;
        ensure!(
            p.pts() == Some(stamp) && p.dts() == Some(stamp) && p.duration() == ticks,
            "MP4 edits need constant-rate video without reordered pictures"
        );
        self.check(p.data().context("empty AVC packet")?, p.is_key(), join)
    }
}

// Both window lists are ascending, disjoint and expressed in original master frames.
// Consume them alongside the packets. Some(first) means that frame is selected.
fn window(windows: &mut &[[u32; 2]], frame: u32) -> Option<u32> {
    while windows.first().is_some_and(|w| w[1] < frame) {
        *windows = &windows[1..];
    }
    windows.first().filter(|w| w[0] <= frame).map(|w| w[0])
}

impl Pictures {
    pub(super) fn selected_packets(
        &mut self,
        mut selection: &[[u32; 2]],
        replacement: Option<(Pictures, &[[u32; 2]])>,
        mut visit: impl FnMut(i64, ff::Packet) -> Result<()>,
    ) -> Result<i64> {
        if replacement.is_none() && selection == [[0, self.length - 1]] {
            // A whole-track sound revision can preserve reordered pictures.
            return self.review_packets(visit);
        }
        let (mut patch, mut windows) = match replacement {
            Some((p, w)) => (Some(p), w),
            None => (None, &[][..]),
        };
        let (header, bytes) = layout(&self.params);
        ensure!(header.contains(&("codec tag", i64::from(u32::from_le_bytes(*b"avc1")))), "expected avc1 video for MP4 edits");
        let avc = Config::parse(bytes)?;
        let ticks = self.ticks;
        let mut previous = None;
        let mut next = 0;
        let mut written = 0i64;
        self.review_packets(|i, source| {
            let frame = i as u32;
            let take = window(&mut windows, frame).is_some();
            let selected = window(&mut selection, frame);
            // Each new excerpt needs its own independent first picture, even inside a patch.
            let join = previous != Some(take) || selected == Some(frame);
            previous = Some(take);
            avc.packet(&source, i, ticks, i == 0 || (!take && join)).with_context(|| format!("master picture {i}"))?;
            // Read and validate both tracks even where nothing is kept. Each patch packet
            // belongs to its original frame and advances the patch clock once.
            let mut packet = if take {
                let patch = patch.as_mut().context("missing replacement")?;
                let other = patch.video_packet()?.with_context(|| format!("missing replacement picture {next}"))?;
                avc.packet(&other, next, patch.ticks, join).with_context(|| format!("replacement picture {next} at master picture {i}"))?;
                next += 1;
                other
            } else {
                source
            };
            if selected.is_some() {
                let stamp = written.checked_mul(ticks).context("review timestamp overflow")?;
                packet.set_pts(Some(stamp));
                packet.set_dts(Some(stamp));
                packet.set_duration(ticks);
                visit(written, packet)?;
                written += 1;
            }
            Ok(())
        })?;
        if let Some(mut patch) = patch {
            ensure!(next == i64::from(patch.length) && patch.video_packet()?.is_none(), "unexpected replacement length");
        }
        Ok(written)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const CONFIG: &[u8] = &[1, 66, 0, 31, 255, 225, 0, 2, 103, 1, 1, 0, 2, 104, 7];

    #[test]
    fn accept_an_idr_with_repeated_stream_headers_and_multiple_slices() {
        let c = Config::parse(CONFIG).unwrap();
        let data = [0, 0, 0, 2, 9, 16, 0, 0, 0, 2, 103, 1, 0, 0, 0, 2, 104, 7, 0, 0, 0, 2, 101, 128, 0, 0, 0, 2, 101, 119];
        c.check(&data, true, true).unwrap();
        c.check(&[0, 0, 0, 2, 65, 123], false, false).unwrap();
        let mut changed = data;
        changed[17] ^= 1;
        assert!(c.check(&changed, true, true).is_err());
    }

    #[test]
    fn reject_an_open_gop_even_with_a_sync_flag_and_fail_closed_on_damaged_data() {
        for len in 0..CONFIG.len() {
            assert!(Config::parse(&CONFIG[..len]).is_err());
        }
        let c = Config::parse(CONFIG).unwrap();
        let mut bad = CONFIG.to_vec();
        bad[4] = 253;
        assert!(Config::parse(&bad).is_err());
        for packet in [
            &[][..],
            &[0, 0, 0, 2, 65, 0],
            &[0, 0, 0, 2, 9, 16],
            &[0, 0, 0, 2, 101],
            &[0, 0, 0, 0],
            &[0, 0, 0, 2, 101, 1, 0, 0, 0, 2, 65, 99],
            &[0, 0, 0, 2, 5, 0],
            &[0, 0, 0, 2, 101, 1, 0],
            &[0, 0, 0, 2, 229, 1],
            &[255, 255, 255, 255],
        ] {
            assert!(c.check(packet, true, true).is_err(), "{packet:?}");
        }
        assert!(c.check(&[0, 0, 0, 2, 101, 1], false, true).is_err());
        assert!(c.check(&[0, 0, 0, 2, 65, 1], false, true).is_err());
    }
}
