//! The installer's download: in pieces, into a file that keeps what was received, so that a
//! connection that drops, a cancel or a program closed half-way costs nothing already received.
//!
//! The file is asked for a few megabytes at a time (`Range`). Each piece has its own time
//! limit, so a connection that stalls is noticed and the piece asked again from where the file
//! stops. A server that does not serve pieces gets the whole file asked once, from the start.
//! Beside the file, a note says which release's file it is: what was received for another
//! release is thrown away.

use super::Asset;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

/// Bytes asked for at a time.
const PIECE: u64 = 8 << 20;
/// Tries in a row that received nothing before the download gives up.
const TRIES: u32 = 4;
/// The wait before the second try; doubled before each of the next ones.
const BACKOFF_MS: u64 = if cfg!(test) { 1 } else { 500 };

/// What the interface reads while the download runs, and where it asks it to stop.
#[derive(Debug, Default)]
pub struct Progress {
    pub done: AtomicU64,
    pub total: AtomicU64,
    pub cancel: AtomicBool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DownloadError {
    /// Stopped by the user; what was received is kept.
    Cancelled,
    /// The connection failed several times in a row with nothing received (the last reason).
    Network(String),
    /// The server answered something else than the file (its status).
    Status(u16),
    /// The server sent more than the release says the file holds.
    TooLong,
    /// Not enough room on the disk of the folder (bytes needed).
    NoRoom(u64),
    /// The folder or the file could not be written.
    Io(String),
}

/// One request for bytes `from..=to` of `url`: the status and the body. The body may be the
/// piece (206) or, from a server that ignores the range, the whole file (200).
pub trait Source {
    fn get(&self, url: &str, from: u64, to: u64) -> Result<(u16, Box<dyn Read>), String>;
}

/// The network: https through the system's certificates, redirects followed, a piece given two
/// minutes (a line slower than 70 kB/s still advances: what a piece received before its time
/// ran out is kept).
pub struct Https {
    agent: ureq::Agent,
    user_agent: String,
}

impl Https {
    pub fn new(user_agent: &str) -> Https {
        let agent = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(20)))
            .timeout_recv_response(Some(Duration::from_secs(30)))
            .timeout_recv_body(Some(Duration::from_secs(120)))
            .http_status_as_error(false)
            .build()
            .into();
        Https { agent, user_agent: user_agent.to_string() }
    }
}

impl Source for Https {
    fn get(&self, url: &str, from: u64, to: u64) -> Result<(u16, Box<dyn Read>), String> {
        let r = self.agent.get(url).header("User-Agent", self.user_agent.as_str()).header("Accept", "application/octet-stream").header("Range", format!("bytes={from}-{to}")).call().map_err(|e| e.to_string())?;
        let status = r.status().as_u16();
        Ok((status, Box::new(r.into_body().into_reader())))
    }
}

/// The file being received, the finished file, and the note that says whose they are.
pub fn part_path(dir: &Path, asset: &Asset) -> PathBuf {
    dir.join(format!("{}.part", asset.name))
}

pub fn file_path(dir: &Path, asset: &Asset) -> PathBuf {
    dir.join(&asset.name)
}

fn note_path(dir: &Path, asset: &Asset) -> PathBuf {
    dir.join(format!("{}.json", asset.name))
}

/// What identifies the file a download is for.
fn note_of(tag: &str, asset: &Asset) -> String {
    let sha = asset.sha256.map(|d| d.iter().map(|b| format!("{b:02x}")).collect::<String>()).unwrap_or_default();
    serde_json::json!({ "tag": tag, "url": asset.url, "size": asset.size, "sha256": sha }).to_string()
}

/// Removes what a download left in `dir` (the finished file, the part, the note): after a file
/// that failed its checks, and when there is nothing newer to install.
pub fn clear(dir: &Path, name: &str) {
    for f in [name.to_string(), format!("{name}.part"), format!("{name}.json")] {
        let _ = std::fs::remove_file(dir.join(f));
    }
    // the folder too when nothing else is in it
    let _ = std::fs::remove_dir(dir);
}

fn io(what: &str, path: &Path, e: std::io::Error) -> DownloadError {
    DownloadError::Io(format!("{what} {}: {e}", path.display()))
}

/// Downloads `asset` of the release `tag` into `dir` and gives the finished file's path. What
/// an earlier call received for the same file is continued; `free` says how much room the
/// folder's disk has (nothing known: not checked). Returns as soon as `progress.cancel` is set.
pub fn fetch(source: &dyn Source, tag: &str, asset: &Asset, dir: &Path, free: Option<u64>, progress: &Progress) -> Result<PathBuf, DownloadError> {
    std::fs::create_dir_all(dir).map_err(|e| io("creating", dir, e))?;
    let (part, done, note) = (part_path(dir, asset), file_path(dir, asset), note_path(dir, asset));
    let wanted = note_of(tag, asset);
    if std::fs::read_to_string(&note).ok().as_deref() != Some(wanted.as_str()) {
        // another release's file, or nothing yet
        let _ = std::fs::remove_file(&part);
        let _ = std::fs::remove_file(&done);
        std::fs::write(&note, &wanted).map_err(|e| io("writing", &note, e))?;
    }
    progress.total.store(asset.size, Ordering::Relaxed);
    if std::fs::metadata(&done).is_ok_and(|m| m.len() == asset.size) {
        progress.done.store(asset.size, Ordering::Relaxed);
        return Ok(done);
    }
    let _ = std::fs::remove_file(&done);

    let mut file = std::fs::OpenOptions::new().create(true).read(true).write(true).truncate(false).open(&part).map_err(|e| io("writing", &part, e))?;
    let mut have = file.metadata().map_err(|e| io("reading", &part, e))?.len();
    if have > asset.size {
        file.set_len(0).map_err(|e| io("writing", &part, e))?;
        have = 0;
    }
    if let Some(free) = free {
        let need = asset.size - have;
        if free < need {
            return Err(DownloadError::NoRoom(need));
        }
    }
    file.seek(SeekFrom::Start(have)).map_err(|e| io("writing", &part, e))?;
    progress.done.store(have, Ordering::Relaxed);

    // tries in a row that added nothing to the file
    let mut empty_tries = 0u32;
    while have < asset.size {
        if progress.cancel.load(Ordering::Relaxed) {
            return Err(DownloadError::Cancelled);
        }
        let to = (have + PIECE).min(asset.size) - 1;
        let before = have;
        let (failure, advanced) = match source.get(&asset.url, have, to) {
            Ok((206, body)) => {
                let failure = receive(body, &mut file, &part, &mut have, to + 1, progress)?;
                (failure, have > before)
            }
            Ok((200, body)) => {
                // the whole file, whatever was asked: from the start
                let restart = |file: &mut File| file.set_len(0).and_then(|_| file.seek(SeekFrom::Start(0))).map_err(|e| io("writing", &part, e));
                restart(&mut file)?;
                have = 0;
                progress.done.store(0, Ordering::Relaxed);
                let failure = receive(body, &mut file, &part, &mut have, asset.size + 1, progress)?;
                if have > asset.size {
                    drop(file);
                    let _ = std::fs::remove_file(&part);
                    return Err(DownloadError::TooLong);
                }
                // a server without pieces cannot continue a file: one that stopped early is
                // asked again from the start, a limited number of times
                let whole = have == asset.size;
                if !whole && !progress.cancel.load(Ordering::Relaxed) {
                    restart(&mut file)?;
                    have = 0;
                    progress.done.store(0, Ordering::Relaxed);
                }
                (failure, whole)
            }
            Ok((status, _)) => return Err(DownloadError::Status(status)),
            Err(e) => (Some(e), false),
        };
        if progress.cancel.load(Ordering::Relaxed) {
            return Err(DownloadError::Cancelled);
        }
        if advanced {
            empty_tries = 0;
        } else {
            empty_tries += 1;
            if empty_tries >= TRIES {
                return Err(DownloadError::Network(failure.unwrap_or_else(|| "the server sends nothing".into())));
            }
            wait(Duration::from_millis(BACKOFF_MS << empty_tries), progress);
        }
    }
    file.flush().map_err(|e| io("writing", &part, e))?;
    drop(file);
    std::fs::rename(&part, &done).map_err(|e| io("writing", &done, e))?;
    Ok(done)
}

/// Appends `body` to the file until `until` bytes are there, the body ends or it fails. What
/// arrived before a failure is kept. `Ok(Some(reason))`: the connection failed; `Err`: the disk.
fn receive(mut body: Box<dyn Read>, file: &mut File, part: &Path, have: &mut u64, until: u64, progress: &Progress) -> Result<Option<String>, DownloadError> {
    let mut buf = vec![0u8; 64 << 10];
    while *have < until {
        if progress.cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let want = buf.len().min((until - *have) as usize);
        match body.read(&mut buf[..want]) {
            Ok(0) => return Ok(None),
            Ok(n) => {
                file.write_all(&buf[..n]).map_err(|e| io("writing", part, e))?;
                *have += n as u64;
                progress.done.store(*have, Ordering::Relaxed);
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Ok(Some(e.to_string())),
        }
    }
    Ok(None)
}

/// Waits, in short steps, so a cancel is not kept waiting.
fn wait(d: Duration, progress: &Progress) {
    let until = std::time::Instant::now() + d;
    while std::time::Instant::now() < until && !progress.cancel.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("adam-update-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn bytes(n: usize) -> Vec<u8> {
        (0..n as u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 11) as u8).collect()
    }

    fn asset(data: &[u8]) -> Asset {
        Asset { name: super::super::INSTALLER_NAME.into(), url: "https://example.invalid/file".into(), size: data.len() as u64, sha256: None }
    }

    /// What a request gets.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Answer {
        /// The piece asked.
        Piece,
        /// The piece, cut after this many bytes by a connection error.
        Broken(usize),
        /// No answer at all.
        Fail,
        /// The whole file with status 200.
        Whole,
        /// This status and nothing.
        Status(u16),
        /// The piece, and the cancel flag set while it is read.
        CancelDuring,
    }

    /// A reader that gives its bytes then fails like a dropped connection.
    struct Cut(std::io::Cursor<Vec<u8>>, bool);
    impl Read for Cut {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            match self.0.read(buf)? {
                0 if self.1 => Err(std::io::Error::new(std::io::ErrorKind::ConnectionReset, "connection reset")),
                n => Ok(n),
            }
        }
    }

    struct Fake<'a> {
        data: Vec<u8>,
        /// One answer per request, in order; the last one repeats.
        script: Vec<Answer>,
        asked: Mutex<Vec<(u64, u64)>>,
        progress: &'a Progress,
    }

    impl Source for Fake<'_> {
        fn get(&self, _url: &str, from: u64, to: u64) -> Result<(u16, Box<dyn Read>), String> {
            let mut asked = self.asked.lock().unwrap();
            let answer = self.script[asked.len().min(self.script.len() - 1)];
            asked.push((from, to));
            let piece = self.data[from as usize..=to as usize].to_vec();
            Ok(match answer {
                Answer::Piece => (206, Box::new(Cut(std::io::Cursor::new(piece), false))),
                Answer::Broken(n) => (206, Box::new(Cut(std::io::Cursor::new(piece[..n].to_vec()), true))),
                Answer::Fail => return Err("no route to host".into()),
                Answer::Whole => (200, Box::new(Cut(std::io::Cursor::new(self.data.clone()), false))),
                Answer::Status(s) => (s, Box::new(std::io::empty())),
                Answer::CancelDuring => {
                    self.progress.cancel.store(true, Ordering::Relaxed);
                    (206, Box::new(Cut(std::io::Cursor::new(piece), false)))
                }
            })
        }
    }

    fn run(name: &str, data: &[u8], script: &[Answer]) -> (Result<PathBuf, DownloadError>, Vec<(u64, u64)>, PathBuf, Progress) {
        let dir = temp(name);
        let progress = Progress::default();
        let (got, asked) = {
            let fake = Fake { data: data.to_vec(), script: script.to_vec(), asked: Mutex::new(Vec::new()), progress: &progress };
            let got = fetch(&fake, "v1", &asset(data), &dir, None, &progress);
            (got, fake.asked.into_inner().unwrap())
        };
        (got, asked, dir, progress)
    }

    #[test]
    fn a_file_arrives_in_pieces() {
        let data = bytes(PIECE as usize * 2 + 1234);
        let (got, asked, dir, progress) = run("pieces", &data, &[Answer::Piece]);
        let file = got.unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), data);
        assert_eq!(asked, vec![(0, PIECE - 1), (PIECE, 2 * PIECE - 1), (2 * PIECE, 2 * PIECE + 1233)]);
        assert_eq!((progress.done.load(Ordering::Relaxed), progress.total.load(Ordering::Relaxed)), (data.len() as u64, data.len() as u64));
        assert!(!part_path(&dir, &asset(&data)).exists(), "the part became the file");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A connection that drops in the middle of a piece: the next request starts where the file
    /// stops, and the file is whole at the end.
    #[test]
    fn a_dropped_connection_is_resumed_where_it_stopped() {
        let data = bytes(PIECE as usize + 5000);
        let (got, asked, dir, _) = run("resume", &data, &[Answer::Broken(70_000), Answer::Fail, Answer::Piece]);
        assert_eq!(std::fs::read(got.unwrap()).unwrap(), data);
        assert_eq!(asked[..3], [(0, PIECE - 1), (70_000, PIECE + 4999), (70_000, PIECE + 4999)]);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Nothing received several times in a row: the download gives up with the reason, and
    /// what it had is still there for the next try.
    #[test]
    fn a_dead_connection_gives_up_and_keeps_what_it_had() {
        let data = bytes(300_000);
        let (got, asked, dir, _) = run("dead", &data, &[Answer::Broken(100_000), Answer::Fail]);
        assert_eq!(got, Err(DownloadError::Network("no route to host".into())));
        assert_eq!(asked.len(), 1 + TRIES as usize);
        assert_eq!(std::fs::read(part_path(&dir, &asset(&data))).unwrap(), data[..100_000]);

        // the next call goes on from there
        let progress = Progress::default();
        let fake = Fake { data: data.clone(), script: vec![Answer::Piece], asked: Mutex::new(Vec::new()), progress: &progress };
        let file = fetch(&fake, "v1", &asset(&data), &dir, None, &progress).unwrap();
        assert_eq!(fake.asked.lock().unwrap()[0], (100_000, 299_999));
        assert_eq!(std::fs::read(file).unwrap(), data);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_cancel_stops_at_once_and_keeps_what_was_received() {
        let data = bytes(PIECE as usize * 3);
        let (got, asked, dir, progress) = run("cancel", &data, &[Answer::Piece, Answer::CancelDuring]);
        assert_eq!(got, Err(DownloadError::Cancelled));
        assert_eq!(asked.len(), 2, "no request after the cancel");
        let kept = std::fs::metadata(part_path(&dir, &asset(&data))).unwrap().len();
        assert_eq!(kept, PIECE, "the first piece is kept");
        assert_eq!(progress.done.load(Ordering::Relaxed), PIECE);
        assert!(!file_path(&dir, &asset(&data)).exists());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A server that ignores the range sends the whole file: taken from the start, once.
    #[test]
    fn a_server_without_pieces_gives_the_whole_file() {
        let data = bytes(200_000);
        // something of an earlier try is there, and must not end up before the whole file
        let dir = temp("whole");
        std::fs::create_dir_all(&dir).unwrap();
        let a = asset(&data);
        std::fs::write(note_path(&dir, &a), note_of("v1", &a)).unwrap();
        std::fs::write(part_path(&dir, &a), &data[..50_000]).unwrap();
        let progress = Progress::default();
        let fake = Fake { data: data.clone(), script: vec![Answer::Whole], asked: Mutex::new(Vec::new()), progress: &progress };
        let file = fetch(&fake, "v1", &a, &dir, None, &progress).unwrap();
        assert_eq!(std::fs::read(file).unwrap(), data);
        assert_eq!(fake.asked.lock().unwrap().len(), 1);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn more_than_the_release_announces_is_refused() {
        let data = bytes(100_000);
        let dir = temp("long");
        let progress = Progress::default();
        let fake = Fake { data: data.clone(), script: vec![Answer::Whole], asked: Mutex::new(Vec::new()), progress: &progress };
        let short = Asset { size: 60_000, ..asset(&data) };
        assert_eq!(fetch(&fake, "v1", &short, &dir, None, &progress), Err(DownloadError::TooLong));
        assert!(!file_path(&dir, &short).exists());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_refusal_of_the_server_and_a_full_disk_are_said() {
        let data = bytes(1000);
        let (got, _, dir, _) = run("status", &data, &[Answer::Status(404)]);
        assert_eq!(got, Err(DownloadError::Status(404)));
        let _ = std::fs::remove_dir_all(dir);

        let dir = temp("room");
        let progress = Progress::default();
        let fake = Fake { data: data.clone(), script: vec![Answer::Piece], asked: Mutex::new(Vec::new()), progress: &progress };
        assert_eq!(fetch(&fake, "v1", &asset(&data), &dir, Some(999), &progress), Err(DownloadError::NoRoom(1000)));
        assert!(fake.asked.lock().unwrap().is_empty(), "nothing is asked for a file that has no room");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// What was received for another release (another tag, size or checksum) is not continued,
    /// and a finished file of the right release is not downloaded again.
    #[test]
    fn another_releases_file_is_not_continued() {
        let data = bytes(150_000);
        let (got, _, dir, _) = run("other", &data, &[Answer::Piece]);
        let file = got.unwrap();

        // the same release again: no request
        let progress = Progress::default();
        let fake = Fake { data: data.clone(), script: vec![Answer::Fail], asked: Mutex::new(Vec::new()), progress: &progress };
        assert_eq!(fetch(&fake, "v1", &asset(&data), &dir, None, &progress).unwrap(), file);
        assert!(fake.asked.lock().unwrap().is_empty());

        // a newer release with a file of the same name: from the start
        let newer = bytes(90_000).into_iter().rev().collect::<Vec<u8>>();
        let fake = Fake { data: newer.clone(), script: vec![Answer::Piece], asked: Mutex::new(Vec::new()), progress: &progress };
        let file = fetch(&fake, "v2", &asset(&newer), &dir, None, &progress).unwrap();
        assert_eq!(fake.asked.lock().unwrap()[0], (0, 89_999));
        assert_eq!(std::fs::read(file).unwrap(), newer);

        clear(&dir, super::super::INSTALLER_NAME);
        assert!(!dir.exists(), "nothing is left of a download that is cleared");
    }

    /// By hand only, on the network: a file of a public release downloaded in pieces through
    /// the site's redirect. `GEAR_COMP_UPDATE_TEST_URL` and `GEAR_COMP_UPDATE_TEST_SIZE` name the file;
    /// `cargo test -p adam-view the_network_source_downloads_a_real_file -- --ignored`.
    #[test]
    #[ignore = "asks the network: run by hand with GEAR_COMP_UPDATE_TEST_URL and GEAR_COMP_UPDATE_TEST_SIZE"]
    fn the_network_source_downloads_a_real_file() {
        let url = std::env::var("GEAR_COMP_UPDATE_TEST_URL").expect("GEAR_COMP_UPDATE_TEST_URL");
        let size: u64 = std::env::var("GEAR_COMP_UPDATE_TEST_SIZE").expect("GEAR_COMP_UPDATE_TEST_SIZE").parse().unwrap();
        let dir = temp("real");
        let a = Asset { name: "file.bin".into(), url, size, sha256: None };
        let progress = Progress::default();
        let t0 = std::time::Instant::now();
        let file = fetch(&Https::new("update-test"), "v1", &a, &dir, None, &progress).unwrap();
        let bytes = std::fs::read(&file).unwrap();
        assert_eq!(bytes.len() as u64, size);
        use sha2::Digest;
        let sum: String = sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        println!("{} bytes in {:.1} s, {} pieces, sha256 {sum}", bytes.len(), t0.elapsed().as_secs_f64(), size.div_ceil(PIECE));
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The real requests, against a server on this computer: the range header as sent, a piece
    /// answered 206, a connection closed in the middle of a piece, then the rest.
    #[test]
    fn the_network_source_asks_for_ranges() {
        use std::io::{BufRead, BufReader};
        let data = bytes(PIECE as usize + 40_000);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let served = data.clone();
        let ranges = std::sync::Arc::new(Mutex::new(Vec::<String>::new()));
        let seen = ranges.clone();
        std::thread::spawn(move || {
            for (i, stream) in listener.incoming().enumerate() {
                let Ok(mut stream) = stream else { break };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut range = String::new();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        range = v.trim().to_string();
                    }
                }
                seen.lock().unwrap().push(range.clone());
                let Some((a, b)) = range.split_once('-') else { break };
                let (a, b): (usize, usize) = (a.parse().unwrap(), b.parse().unwrap());
                let body = &served[a..=b];
                let head = format!("HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {a}-{b}/{}\r\nConnection: close\r\n\r\n", body.len(), served.len());
                let _ = stream.write_all(head.as_bytes());
                // the first connection is closed after 100,000 bytes of its piece
                let _ = stream.write_all(if i == 0 { &body[..100_000] } else { body });
            }
        });
        let dir = temp("loopback");
        let a = Asset { url: format!("http://127.0.0.1:{port}/GearComp-Setup.exe"), ..asset(&data) };
        let progress = Progress::default();
        let file = fetch(&Https::new("GearComp/test"), "v1", &a, &dir, None, &progress).unwrap();
        assert_eq!(std::fs::read(file).unwrap(), data);
        let ranges = ranges.lock().unwrap().clone();
        assert_eq!(ranges[0], format!("0-{}", PIECE - 1));
        // the second request starts where the file stopped: at most what the first connection sent
        let (from, to) = ranges[1].split_once('-').unwrap();
        assert!((1..=100_000u64).contains(&from.parse().unwrap()), "{ranges:?}");
        assert_eq!(to, (data.len() - 1).to_string());
        assert_eq!(ranges.last().unwrap().split('-').nth(1).unwrap(), (data.len() - 1).to_string());
        let _ = std::fs::remove_dir_all(dir);
    }
}
