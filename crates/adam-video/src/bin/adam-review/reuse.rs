//! Describe which bytes of a verified extract a receiver can take from its old master.
//! No network, writes or assumptions about a particular muxer's layout.
use anyhow::{ensure, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::fs::{metadata, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::SystemTime;

const BLOCK: usize = 256 * 1024;
const MAX_RANGES: usize = 4096;

#[derive(Debug, Serialize)]
pub(super) struct Plan {
    source_bytes: u64,
    output_bytes: u64,
    output_sha256: String,
    fetch_bytes: u64,
    ranges: Vec<Range>,
}

#[derive(Debug, Serialize)]
struct Range {
    output_start: u64,
    bytes: u64,
    // None means fetch these bytes from the output, including any changed container metadata.
    source_start: Option<u64>,
}

pub(super) fn stamp(path: &Path) -> Result<(u64, SystemTime)> {
    let m = metadata(path)?;
    ensure!(m.is_file(), "reuse needs regular files: {}", path.display());
    Ok((m.len(), m.modified()?))
}

pub(super) fn plan(source: &Path, output: &Path, before: [(u64, SystemTime); 2]) -> Result<Plan> {
    let result = compare(File::open(source)?, before[0].0, File::open(output)?, before[1].0)?;
    ensure!(before == [stamp(source)?, stamp(output)?], "source or output changed while checking reuse");
    Ok(result)
}

fn compare(mut old: impl Read + Seek, source_bytes: u64, mut new: impl Read, output_bytes: u64) -> Result<Plan> {
    let mut dst = vec![0; BLOCK];
    let mut src = vec![0; BLOCK];
    let mut digest = Sha256::new();
    let mut ranges: Vec<Range> = Vec::new();
    let mut fetch_bytes = 0;
    let mut pos = 0;
    let mut cursor = 0;
    while pos < output_bytes {
        let bytes = (output_bytes - pos).min(BLOCK as u64);
        let chunk = &mut dst[..bytes as usize];
        new.read_exact(chunk)?;
        digest.update(&*chunk);

        // A pickup often shifts the untouched tail by exactly the change in file length.
        // Look in both places. A missed match costs bandwidth, a false match could lose a shot.
        let mut source_start = None;
        if ranges.len() < MAX_RANGES - 1 {
            let tail = source_bytes.checked_sub(output_bytes - pos).filter(|&v| v != pos);
            // Once aligned with the suffix, continue sequentially unless a block differs.
            let (first, other) = match tail {
                Some(at) if cursor == at => (at, Some(pos)),
                _ => (pos, tail),
            };
            for start in Some(first).into_iter().chain(other) {
                if source_bytes.saturating_sub(start) < bytes {
                    continue;
                }
                if cursor != start {
                    old.seek(SeekFrom::Start(start))?;
                }
                old.read_exact(&mut src[..chunk.len()])?;
                cursor = start + bytes;
                if src[..chunk.len()] == *chunk {
                    source_start = Some(start);
                    break;
                }
            }
        }
        if source_start.is_none() {
            fetch_bytes += bytes;
        }
        if let Some(last) = ranges.last_mut().filter(|r| r.source_start.map(|s| s + r.bytes) == source_start) {
            last.bytes += bytes;
        } else {
            ranges.push(Range { output_start: pos, bytes, source_start });
        }
        pos += bytes;
    }
    Ok(Plan { source_bytes, output_bytes, output_sha256: format!("{:x}", digest.finalize()), fetch_bytes, ranges })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn check(old: &[u8], new: &[u8]) -> Plan {
        let plan = compare(Cursor::new(old), old.len() as u64, new, new.len() as u64).unwrap();
        let mut rebuilt = Vec::new();
        let mut fetch = 0;
        for span in &plan.ranges {
            assert_eq!(span.output_start as usize, rebuilt.len());
            assert!(span.bytes > 0);
            let block = match span.source_start {
                Some(at) => &old[at as usize..],
                None => {
                    fetch += span.bytes;
                    &new[span.output_start as usize..]
                }
            };
            rebuilt.extend_from_slice(&block[..span.bytes as usize]);
        }
        assert_eq!(plan.fetch_bytes, fetch);
        assert!(rebuilt == new);
        assert_eq!(plan.output_sha256, format!("{:x}", Sha256::digest(&rebuilt)));
        plan
    }

    #[test]
    fn shorter_and_longer_pickups_move_the_tail() {
        let mut one: Vec<u8> = (0..8 * BLOCK + 19).map(|i| (i % 251) as u8).collect();
        let mut two = one.clone();
        two.splice(3 * BLOCK..4 * BLOCK, vec![87; BLOCK + 83]);
        for (old, new) in [(&one, &two), (&two, &one)] {
            let plan = check(old, new);
            assert_eq!(plan.ranges.len(), 3);
            assert!(plan.fetch_bytes <= (2 * BLOCK) as u64);
        }
        // Both sample offsets and the length field of the container can change.
        one[28] ^= 1;
        *one.last_mut().unwrap() ^= 1;
        assert!(check(&two, &one).fetch_bytes <= (3 * BLOCK + 19) as u64);
    }

    #[test]
    fn reject_a_changed_file_before_handing_off_the_plan() -> Result<()> {
        let path = std::env::temp_dir().join(format!("adam_reuse_stamp_{}", std::process::id()));
        std::fs::write(&path, b"old")?;
        let initial = stamp(&path)?;
        std::fs::write(&path, b"larger")?;
        let result = plan(&path, &path, [initial; 2]);
        std::fs::remove_file(path)?;
        assert!(result.unwrap_err().to_string().contains("changed"));
        Ok(())
    }

    #[test]
    fn identical_disjoint_partial_and_missing_data() {
        let old = vec![12; 6 * BLOCK + 47];
        let same = check(&old, &old);
        assert_eq!(same.ranges.len(), 1);
        assert_eq!(same.fetch_bytes, 0);
        let mut new = old.clone();
        new[0] = 45;
        new[3 * BLOCK + 1] = 90;
        assert_eq!(check(&old, &new).fetch_bytes, 2 * BLOCK as u64);
        assert_eq!(check(&[], b"different").fetch_bytes, 9);
        assert!(compare(Cursor::new(&[]), 4, &b"x"[..], 1).is_err());
        assert!(compare(Cursor::new(&old), old.len() as u64, &b""[..], 1).is_err());
    }
}
