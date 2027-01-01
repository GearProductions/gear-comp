//! NumPy `.npy` files, the pixel exchange format of the `export_pixels` / `import_pixels` tools:
//! a script gets an image with `numpy.load` and gives one back with `numpy.save`, no extra
//! library. Written: format 1.0, little-endian float32 (`<f4`), C order. Read: format 1.0 to
//! 3.0, `<f4` or `<f2`, C order.

use std::path::Path;

const MAGIC: &[u8] = b"\x93NUMPY";

/// An array read from a `.npy` file: its shape and its values as float32, in C order.
#[derive(Clone, Debug, PartialEq)]
pub struct Array {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
    /// The file stored half floats (`<f2`).
    pub half: bool,
}

/// The header numpy writes for `shape`: the dictionary padded with spaces and a new line so
/// the data starts on a multiple of 64 bytes.
fn header(shape: &[usize]) -> Vec<u8> {
    let dims = match shape {
        [one] => format!("({one},)"),
        _ => format!("({})", shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")),
    };
    let mut dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {dims}, }}").into_bytes();
    let total = MAGIC.len() + 2 + 2 + dict.len() + 1;
    dict.resize(dict.len() + total.next_multiple_of(64) - total, b' ');
    dict.push(b'\n');
    let mut out = MAGIC.to_vec();
    out.extend([1u8, 0]);
    out.extend((dict.len() as u16).to_le_bytes());
    out.extend(dict);
    out
}

/// The whole file for float32 values of `shape` (C order).
pub fn encode_f32(shape: &[usize], data: &[f32]) -> Result<Vec<u8>, String> {
    let n: usize = shape.iter().product();
    if n != data.len() {
        return Err(format!("{} values for a shape of {n}", data.len()));
    }
    let mut out = header(shape);
    out.reserve(data.len() * 4);
    for v in data {
        out.extend(v.to_le_bytes());
    }
    Ok(out)
}

/// Writes float32 values of `shape` (C order) to `path`: into a new temporary file next to it,
/// then renamed over it, so a reader never sees half a file and a failed write leaves `path`
/// as it was. Whether `path` may be replaced is the caller's decision.
pub fn write_f32(path: &Path, shape: &[usize], data: &[f32]) -> Result<(), String> {
    use std::io::Write;
    let bytes = encode_f32(shape, data)?;
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "array.npy".into());
    // a name of its own (created new, never an existing file)
    let (tmp, mut f) = (0..100u32)
        .find_map(|k| {
            let t = dir.join(format!(".{name}.{}_{k}.tmp", std::process::id()));
            std::fs::OpenOptions::new().write(true).create_new(true).open(&t).ok().map(|f| (t, f))
        })
        .ok_or_else(|| format!("{}: cannot create a temporary file in this folder", path.display()))?;
    let written = f.write_all(&bytes).and_then(|_| f.sync_all());
    drop(f);
    if let Err(e) = written.and_then(|_| std::fs::rename(&tmp, path)) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("{}: {e}", path.display()));
    }
    Ok(())
}

/// The value of `key` in the header dictionary (text up to the next top-level comma).
fn dict_value<'a>(dict: &'a str, key: &str) -> Option<&'a str> {
    let at = dict.find(&format!("'{key}'")).or_else(|| dict.find(&format!("\"{key}\"")))?;
    let rest = dict[at + key.len() + 2..].trim_start().strip_prefix(':')?.trim_start();
    if rest.starts_with('(') {
        return rest.find(')').map(|e| &rest[..=e]);
    }
    let end = rest.find([',', '}']).unwrap_or(rest.len());
    Some(rest[..end].trim())
}

/// Header text numpy files may have (numpy writes well under 1 KB).
const MAX_HEADER: usize = 1 << 20;

/// What a `.npy` header declares: shape, dtype, where the data starts and how many bytes it takes.
#[derive(Clone, Debug, PartialEq)]
pub struct Header {
    pub shape: Vec<usize>,
    /// Half floats (`<f2`); otherwise float32 (`<f4`).
    pub half: bool,
    /// Values (the shape's product).
    pub values: usize,
    /// Byte offset of the data in the file, and its length.
    pub data_start: usize,
    pub data_bytes: usize,
}

/// Where the header text is (start, length), from the file's first 12 bytes (or fewer).
fn header_span(prefix: &[u8]) -> Result<(usize, usize), String> {
    if prefix.len() < 10 || &prefix[..6] != MAGIC {
        return Err("not a NumPy .npy file (no \\x93NUMPY at the start)".into());
    }
    let (hlen, start) = match prefix[6] {
        1 => (u16::from_le_bytes([prefix[8], prefix[9]]) as usize, 10),
        2 | 3 if prefix.len() >= 12 => (u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]) as usize, 12),
        2 | 3 => return Err("truncated .npy header".into()),
        v => return Err(format!(".npy format version {v} not supported (1 to 3)")),
    };
    if hlen > MAX_HEADER {
        return Err(format!(".npy header of {hlen} bytes: not a file numpy writes (at most {MAX_HEADER})"));
    }
    Ok((start, hlen))
}

/// The header's dictionary read: dtype, order, shape, and the data's size (checked arithmetic).
fn parse_header(dict: &[u8], start: usize) -> Result<Header, String> {
    let text = std::str::from_utf8(dict).map_err(|_| "unreadable .npy header")?;
    let descr = dict_value(text, "descr").ok_or("no 'descr' in the .npy header")?.trim_matches(['\'', '"']);
    let half = match descr {
        "<f4" | "=f4" => false,
        "<f2" | "=f2" => true,
        ">f4" | ">f2" => return Err(format!("big-endian data ({descr}) not supported: save it little-endian (numpy: a.astype('<f4'))")),
        d => return Err(format!("dtype {d} not supported: save the array as float32 or float16 (numpy: a.astype(numpy.float32))")),
    };
    if dict_value(text, "fortran_order").ok_or("no 'fortran_order' in the .npy header")? != "False" {
        return Err("Fortran-order array not supported: save numpy.ascontiguousarray(a)".into());
    }
    let dims = dict_value(text, "shape").ok_or("no 'shape' in the .npy header")?;
    let shape = dims
        .trim_matches(['(', ')'])
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|_| format!("bad shape {dims}")))
        .collect::<Result<Vec<_>, _>>()?;
    let size = if half { 2 } else { 4 };
    let too_large = || format!("shape {dims} too large");
    let values = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).ok_or_else(too_large)?;
    let data_bytes = values.checked_mul(size).ok_or_else(too_large)?;
    Ok(Header { shape, half, values, data_start: start + dict.len(), data_bytes })
}

/// The values of `body` (at least `h.data_bytes` long) as float32.
fn values(h: &Header, body: &[u8]) -> Vec<f32> {
    let body = &body[..h.data_bytes];
    if h.half {
        body.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
    } else {
        body.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }
}

fn truncated(h: &Header, have: u64) -> String {
    format!("truncated .npy data: {have} bytes for {} values of {} bytes", h.values, if h.half { 2 } else { 4 })
}

/// An array from the bytes of a `.npy` file.
pub fn decode(bytes: &[u8]) -> Result<Array, String> {
    let (start, hlen) = header_span(&bytes[..bytes.len().min(12)])?;
    let dict = bytes.get(start..start + hlen).ok_or("truncated .npy header")?;
    let h = parse_header(dict, start)?;
    let body = &bytes[h.data_start..];
    if body.len() < h.data_bytes {
        return Err(truncated(&h, body.len() as u64));
    }
    Ok(Array { data: values(&h, body), shape: h.shape, half: h.half })
}

/// The header of a `.npy` file as it declares itself, and the file's length (only the header is
/// read; nothing checked against the length yet).
pub fn peek_header(path: &Path) -> Result<(Header, u64), String> {
    use std::io::Read;
    let err = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut f = std::fs::File::open(path).map_err(err)?;
    let len = f.metadata().map_err(err)?.len();
    let mut prefix = Vec::with_capacity(12);
    f.by_ref().take(12).read_to_end(&mut prefix).map_err(err)?;
    let (start, hlen) = header_span(&prefix)?;
    if (start + hlen) as u64 > len {
        return Err("truncated .npy header".into());
    }
    // the header text: what the 12 bytes already hold of it, then the rest
    let mut dict = prefix.get(start..).unwrap_or_default().to_vec();
    f.take((start + hlen).saturating_sub(prefix.len()) as u64).read_to_end(&mut dict).map_err(err)?;
    dict.truncate(hlen);
    Ok((parse_header(&dict, start)?, len))
}

/// The header of a `.npy` file, the file checked to hold all the data it declares (only the
/// header is read).
pub fn read_header(path: &Path) -> Result<Header, String> {
    let (h, len) = peek_header(path)?;
    // the size the header declares, against the file's (before anything is allocated)
    let have = len.saturating_sub(h.data_start as u64);
    if have < h.data_bytes as u64 {
        return Err(truncated(&h, have));
    }
    Ok(h)
}

/// Reads a `.npy` file: its header first, the data only once the file is known to hold it.
pub fn read(path: &Path) -> Result<Array, String> {
    use std::io::{Read, Seek};
    let h = read_header(path)?;
    let err = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut f = std::fs::File::open(path).map_err(err)?;
    f.seek(std::io::SeekFrom::Start(h.data_start as u64)).map_err(err)?;
    let mut body = Vec::new();
    adam_core::alloc_probe::fallible(|| body.try_reserve_exact(h.data_bytes))
        .map_err(|_| format!("{}: not enough memory for {} values", path.display(), h.values))?;
    f.take(h.data_bytes as u64).read_to_end(&mut body).map_err(err)?;
    if body.len() < h.data_bytes {
        return Err(truncated(&h, body.len() as u64));
    }
    Ok(Array { data: values(&h, &body), shape: h.shape, half: h.half })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The header is byte for byte what numpy 2.2 writes for np.save(np.zeros((2, 3, 4),
    /// np.float32)) (checked with numpy), and the data follows in little-endian C order.
    #[test]
    fn header_as_numpy() {
        let mut want = b"\x93NUMPY\x01\x00v\x00{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3, 4), }".to_vec();
        want.resize(127, b' ');
        want.push(b'\n');
        let data: Vec<f32> = (0..24).map(|i| i as f32 * 0.5).collect();
        let bytes = encode_f32(&[2, 3, 4], &data).unwrap();
        assert_eq!(&bytes[..128], &want[..]);
        assert_eq!(bytes.len(), 128 + 24 * 4);
        assert_eq!(&bytes[128 + 4..128 + 8], &0.5f32.to_le_bytes());
        // a 1-D shape keeps numpy's trailing comma; the data always starts on 64 bytes
        let one = encode_f32(&[5], &[0.0; 5]).unwrap();
        assert!(std::str::from_utf8(&one[10..128]).unwrap().contains("'shape': (5,)"));
        let big = encode_f32(&[1080, 1920, 3], &vec![0.0; 1080 * 1920 * 3]).unwrap();
        assert_eq!(u16::from_le_bytes([big[8], big[9]]) as usize + 10, 128);
        assert!(encode_f32(&[2, 2], &[0.0; 3]).is_err());
    }

    /// Written then read back: same shape and values; float16 and version 2.0 files read too;
    /// unsupported dtypes and orders are refused with what to do.
    #[test]
    fn round_trip_and_refusals() {
        let data: Vec<f32> = (0..2 * 3 * 4).map(|i| (i as f32 - 7.0) * 0.37).collect();
        let back = decode(&encode_f32(&[2, 3, 4], &data).unwrap()).unwrap();
        assert_eq!(back, Array { shape: vec![2, 3, 4], data: data.clone(), half: false });
        // float16, as numpy writes it
        let mut f2 = b"\x93NUMPY\x01\x00".to_vec();
        let dict = "{'descr': '<f2', 'fortran_order': False, 'shape': (1, 2), }";
        let mut d = dict.as_bytes().to_vec();
        d.resize(117, b' ');
        d.push(b'\n');
        f2.extend((d.len() as u16).to_le_bytes());
        f2.extend(&d);
        f2.extend(half::f16::from_f32(1.5).to_le_bytes());
        f2.extend(half::f16::from_f32(-2.0).to_le_bytes());
        assert_eq!(decode(&f2).unwrap(), Array { shape: vec![1, 2], data: vec![1.5, -2.0], half: true });
        // version 2.0: a 4-byte header length
        let mut v2 = b"\x93NUMPY\x02\x00".to_vec();
        let dict = b"{'descr': '<f4', 'fortran_order': False, 'shape': (1,), }\n";
        v2.extend((dict.len() as u32).to_le_bytes());
        v2.extend(dict);
        v2.extend(3.25f32.to_le_bytes());
        assert_eq!(decode(&v2).unwrap().data, vec![3.25]);
        let other = |descr: &str, order: &str| {
            let mut b = b"\x93NUMPY\x01\x00".to_vec();
            let dict = format!("{{'descr': '{descr}', 'fortran_order': {order}, 'shape': (1,), }}\n");
            b.extend((dict.len() as u16).to_le_bytes());
            b.extend(dict.as_bytes());
            b.extend([0u8; 8]);
            decode(&b)
        };
        assert!(other("<f8", "False").unwrap_err().contains("float32"));
        assert!(other("|u1", "False").unwrap_err().contains("not supported"));
        assert!(other("<f4", "True").unwrap_err().contains("Fortran"));
        assert!(decode(b"PK\x03\x04 not numpy").unwrap_err().contains("not a NumPy"));
        assert!(decode(&encode_f32(&[4], &[1.0; 4]).unwrap()[..130]).unwrap_err().contains("truncated"));
    }

    /// A version 1.0 file whose header says `dict` (padded as numpy pads it), then `body`.
    fn crafted(dict: &str, body: &[u8]) -> Vec<u8> {
        let mut d = dict.as_bytes().to_vec();
        d.resize((d.len() + 11).next_multiple_of(64) - 11, b' ');
        d.push(b'\n');
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend((d.len() as u16).to_le_bytes());
        b.extend(d);
        b.extend(body);
        b
    }

    /// Crafted headers: sizes that overflow, data shorter than declared (refused before the
    /// data is allocated, also when read from a file), big-endian and Fortran order named.
    #[test]
    fn crafted_headers_refused() {
        let hdr = |shape: &str| format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape}, }}");
        // the product of the shape, or its size in bytes, does not fit
        let huge = format!("({}, {}, 4)", usize::MAX / 2, usize::MAX / 2);
        assert!(decode(&crafted(&hdr(&huge), &[])).unwrap_err().contains("too large"));
        let bytes = format!("({},)", usize::MAX / 2 + 1);
        assert!(decode(&crafted(&hdr(&bytes), &[])).unwrap_err().contains("too large"));
        // 40 GB declared, 16 bytes there
        let big = crafted(&hdr("(100000, 100000, 1)"), &[0u8; 16]);
        assert!(decode(&big).unwrap_err().contains("truncated .npy data: 16 bytes for 10000000000 values"));
        let dir = std::env::temp_dir().join(format!("adam_npy_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("big.npy");
        std::fs::write(&f, &big).unwrap();
        assert!(read_header(&f).unwrap_err().contains("truncated"));
        assert!(read(&f).unwrap_err().contains("truncated"));
        // a header length past the end of the file, and one no numpy writes
        let mut short = crafted(&hdr("(1,)"), &[0u8; 4]);
        short[8..10].copy_from_slice(&4000u16.to_le_bytes());
        std::fs::write(&f, &short).unwrap();
        assert!(read(&f).unwrap_err().contains("truncated .npy header"));
        let mut v2 = b"\x93NUMPY\x02\x00".to_vec();
        v2.extend(u32::MAX.to_le_bytes());
        assert!(decode(&v2).unwrap_err().contains("not a file numpy writes"));
        // big-endian and Fortran order: refused with what to do
        let be = crafted("{'descr': '>f4', 'fortran_order': False, 'shape': (1,), }", &[0u8; 4]);
        assert!(decode(&be).unwrap_err().contains("big-endian data (>f4) not supported"));
        let fo = crafted("{'descr': '<f4', 'fortran_order': True, 'shape': (2, 2), }", &[0u8; 16]);
        assert!(decode(&fo).unwrap_err().contains("ascontiguousarray"));
        // a good file read through the header: the same array as decode gives
        let good = encode_f32(&[2, 3], &[0.5, 1.0, 1.5, 2.0, 2.5, 3.0]).unwrap();
        std::fs::write(&f, &good).unwrap();
        let h = read_header(&f).unwrap();
        assert_eq!((h.shape.clone(), h.values, h.data_start, h.data_bytes), (vec![2, 3], 6, 128, 24));
        assert_eq!(read(&f).unwrap(), decode(&good).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// write_f32 replaces a file whole (a temporary file renamed over it) and leaves no
    /// temporary file behind, also when it fails.
    #[test]
    fn write_replaces_whole() {
        let dir = std::env::temp_dir().join(format!("adam_npy_write_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("a.npy");
        write_f32(&f, &[3], &[1.0, 2.0, 3.0]).unwrap();
        write_f32(&f, &[1], &[7.0]).unwrap();
        assert_eq!(read(&f).unwrap().data, vec![7.0]);
        // into a folder that does not exist: an error, nothing written
        assert!(write_f32(&dir.join("none").join("b.npy"), &[1], &[1.0]).is_err());
        let names: Vec<String> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().to_string()).collect();
        assert_eq!(names, vec!["a.npy".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
