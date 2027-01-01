//! Cost of each decode step, on a single core: block reading, exr decompression,
//! zune inflate alone. `cargo run --release --example inflate_bench -- file.exr`
use exr::block::reader::ChunksReader;
use std::io::{BufReader, Cursor};
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let t = Instant::now();
    let reader = exr::block::read(Cursor::new(&bytes[..]), false).unwrap();
    let chunks = reader.all_chunks(false).unwrap();
    let meta = chunks.meta_data().clone();
    let raw: Vec<exr::block::chunk::Chunk> = chunks.collect::<Result<_, _>>().unwrap();
    println!("{} blocks read in {:.2} s, compression {:?}", raw.len(), t.elapsed().as_secs_f64(), meta.headers[0].compression);
    let comp: Vec<Vec<u8>> = raw
        .iter()
        .map(|c| match &c.compressed_block {
            exr::block::chunk::CompressedBlock::ScanLine(b) => b.compressed_pixels_le.clone(),
            _ => vec![],
        })
        .collect();
    let t = Instant::now();
    let mut out = 0;
    for c in &comp {
        let mut d = zune_inflate::DeflateDecoder::new_with_options(c, zune_inflate::DeflateOptions::default().set_confirm_checksum(false));
        out += d.decode_zlib().unwrap().len();
    }
    println!("zune inflate alone: {:.2} s ({} MB)", t.elapsed().as_secs_f64(), out >> 20);
    let t = Instant::now();
    let mut n = 0;
    for c in raw.iter().take(400) {
        let b = exr::block::UncompressedBlock::decompress_chunk(c.clone(), &meta, false).unwrap();
        n += b.data.len();
    }
    println!("decompress_chunk exr (400 blocks): {:.2} s ({} MB) → extrapolated {:.2} s", t.elapsed().as_secs_f64(), n >> 20, t.elapsed().as_secs_f64() * raw.len() as f64 / 400.0);
    let _ = BufReader::new(std::io::empty());
}
