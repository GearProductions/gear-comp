//! Native audition on Windows: the checked mix, a PCM16 WAV in memory, on the default sound
//! device. No output file or external player. Through waveOut, on a thread of its own, and not
//! PlaySound: a sound played with SND_SYNC cannot be stopped from another thread, the call that
//! should stop it waits for its end (the window froze for the rest of the mix).
use anyhow::Result;
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread::JoinHandle,
    time::Duration,
};
use windows::{
    core::PSTR,
    Win32::Media::Audio::{
        waveOutClose, waveOutOpen, waveOutPrepareHeader, waveOutReset, waveOutUnprepareHeader, waveOutWrite, CALLBACK_NULL, HWAVEOUT, WAVEFORMATEX,
        WAVEHDR, WAVE_FORMAT_PCM, WAVE_MAPPER, WHDR_DONE,
    },
};

pub(super) struct Playback {
    worker: JoinHandle<bool>,
    cancel: Arc<AtomicBool>,
}

impl Playback {
    /// Plays a WAV of `ReviewScore::preview_wav`: 48 kHz, stereo, 16 bits.
    pub fn start(wav: Vec<u8>) -> Result<Self> {
        let cancel = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&cancel);
        let worker = std::thread::Builder::new().spawn(move || data(&wav).is_some_and(|pcm| play(pcm, &stopped)))?;
        Ok(Self { worker, cancel })
    }

    pub fn finished(&self) -> bool {
        self.worker.is_finished()
    }

    /// False when the sound device refused the mix.
    pub fn success(self) -> bool {
        self.worker.join().unwrap_or(false)
    }

    /// Returns at once: the thread ends the sound within its next look (10 ms).
    pub fn stop(self) {
        self.cancel.store(true, Ordering::Release);
    }
}

/// The samples of a WAV: what its `data` chunk holds.
fn data(wav: &[u8]) -> Option<&[u8]> {
    let mut at = 12;
    loop {
        let size = u32::from_le_bytes(wav.get(at + 4..at + 8)?.try_into().ok()?) as usize;
        if &wav[at..at + 4] == b"data" {
            return wav.get(at + 8..at + 8 + size);
        }
        at += 8 + size + size % 2;
    }
}

fn play(pcm: &[u8], stopped: &AtomicBool) -> bool {
    let format = WAVEFORMATEX {
        wFormatTag: WAVE_FORMAT_PCM as u16,
        nChannels: 2,
        nSamplesPerSec: 48_000,
        nAvgBytesPerSec: 48_000 * 4,
        nBlockAlign: 4,
        wBitsPerSample: 16,
        cbSize: 0,
    };
    let mut block = WAVEHDR { lpData: PSTR(pcm.as_ptr().cast_mut()), dwBufferLength: pcm.len() as u32, ..Default::default() };
    let (block, size) = (&raw mut block, std::mem::size_of::<WAVEHDR>() as u32);
    let mut out = HWAVEOUT::default();
    // SAFETY: the device only reads the samples, and both they and the block outlive its use of
    // them: the reset gives the block back before it is unprepared and the device closed.
    unsafe {
        if waveOutOpen(Some(&mut out), WAVE_MAPPER, &format, None, None, CALLBACK_NULL) != 0 {
            return false;
        }
        let playing = waveOutPrepareHeader(out, block, size) == 0 && waveOutWrite(out, block, size) == 0;
        while playing && !stopped.load(Ordering::Acquire) && block.read_volatile().dwFlags & WHDR_DONE == 0 {
            std::thread::sleep(Duration::from_millis(10));
        }
        waveOutReset(out);
        waveOutUnprepareHeader(out, block, size);
        waveOutClose(out);
        playing
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// Silence, `seconds` long, as `preview_wav` writes it.
    fn silence(seconds: u32) -> Vec<u8> {
        let len = seconds * 48_000 * 4;
        let mut wav = Vec::new();
        for part in [&b"RIFF"[..], &(36 + len).to_le_bytes(), b"WAVEfmt ", &16u32.to_le_bytes(), &1u16.to_le_bytes(), &2u16.to_le_bytes()] {
            wav.extend_from_slice(part);
        }
        for part in
            [&48_000u32.to_le_bytes()[..], &(48_000u32 * 4).to_le_bytes(), &4u16.to_le_bytes(), &16u16.to_le_bytes(), b"data", &len.to_le_bytes()]
        {
            wav.extend_from_slice(part);
        }
        wav.resize(44 + len as usize, 0);
        wav
    }

    #[test]
    fn a_long_mix_stops_at_once() {
        let wav = silence(20);
        assert_eq!(data(&wav).map(<[u8]>::len), Some(20 * 48_000 * 4));
        assert!(data(&wav[..1000]).is_none() && data(b"RIFF").is_none());
        // a machine without a sound device refuses it: ended at once too
        let player = Playback::start(wav).unwrap();
        std::thread::sleep(Duration::from_millis(400));
        let asked = Instant::now();
        // what `stop` does, then the thread waited for
        player.cancel.store(true, Ordering::Release);
        player.success();
        assert!(asked.elapsed() < Duration::from_secs(5), "{:?}", asked.elapsed());
    }

    #[test]
    fn a_short_mix_ends_by_itself() {
        let player = Playback::start(silence(1)).unwrap();
        let start = Instant::now();
        let played = player.success();
        assert!(start.elapsed() < Duration::from_secs(10) && (!played || start.elapsed() > Duration::from_millis(500)), "{:?}", start.elapsed());
    }
}
