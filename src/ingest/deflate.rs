//! Pure-Rust RFC 1951 DEFLATE (Inflate), RFC 1950 ZLIB, RFC 1952 GZIP,
//! CRC-32, and Adler-32 implementation.
//!
//! Powers native zero-dependency decoding of:
//! - ZIP archives (including DOCX, PPTX, XLSX, ODT, ODP, ODS, EPUB)
//! - PNG image `IDAT` streams
//! - GZIP & `.tar.gz` / `.tgz` archives
//! - PDF `FlateDecode` content streams
//!
//! All inflate routines enforce an explicit `max_output` byte limit to guard
//! against zip-bomb / decompression-bomb inputs.

/// Computes standard IEEE 802.3 CRC-32 checksum.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Computes RFC 1950 Adler-32 checksum.
pub fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + b as u32) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

/// Decompresses a ZLIB-wrapped stream (RFC 1950) up to `max_output` bytes.
pub fn inflate_zlib(input: &[u8], max_output: usize) -> Result<Vec<u8>, String> {
    if input.len() < 6 {
        return Err("zlib stream too short".into());
    }
    let cmf = input[0];
    let flg = input[1];
    if (cmf & 0x0F) != 8 {
        return Err("unsupported zlib compression method".into());
    }
    if !(((cmf as u16) << 8) | (flg as u16)).is_multiple_of(31) {
        return Err("invalid zlib header checksum".into());
    }
    let mut offset = 2usize;
    if (flg & 0x20) != 0 {
        offset += 4; // preset dictionary ID
    }
    if offset >= input.len() {
        return Err("truncated zlib header".into());
    }
    let (out, consumed) = inflate_raw_with_consumed(&input[offset..], max_output)?;
    let trailer_pos = offset + consumed;
    if trailer_pos + 4 > input.len() {
        return Err("truncated zlib adler32 trailer".into());
    }
    let expected_adler = u32::from_be_bytes([
        input[trailer_pos],
        input[trailer_pos + 1],
        input[trailer_pos + 2],
        input[trailer_pos + 3],
    ]);
    let actual_adler = adler32(&out);
    if actual_adler != expected_adler {
        return Err(format!(
            "zlib adler32 checksum mismatch (got {actual_adler:#010x}, expected {expected_adler:#010x})"
        ));
    }
    Ok(out)
}

/// Decompresses a GZIP-wrapped stream (RFC 1952) up to `max_output` bytes.
pub fn inflate_gzip(input: &[u8], max_output: usize) -> Result<Vec<u8>, String> {
    if input.len() < 18 || input[0] != 0x1F || input[1] != 0x8B || input[2] != 8 {
        return Err("invalid gzip header".into());
    }
    let flg = input[3];
    let mut pos = 10usize;
    if (flg & 0x04) != 0 {
        if pos + 2 > input.len() {
            return Err("truncated gzip FEXTRA".into());
        }
        let xlen = u16::from_le_bytes([input[pos], input[pos + 1]]) as usize;
        pos = pos
            .checked_add(2)
            .and_then(|p| p.checked_add(xlen))
            .ok_or_else(|| "gzip FEXTRA overflow".to_string())?;
        if pos > input.len() {
            return Err("truncated gzip FEXTRA payload".into());
        }
    }
    if (flg & 0x08) != 0 {
        let nul = input[pos..]
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| "unterminated gzip FNAME".to_string())?;
        pos += nul + 1;
    }
    if (flg & 0x10) != 0 {
        let nul = input[pos..]
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| "unterminated gzip FCOMMENT".to_string())?;
        pos += nul + 1;
    }
    if (flg & 0x02) != 0 {
        if pos + 2 > input.len() {
            return Err("truncated gzip FHCRC".into());
        }
        pos += 2;
    }
    if pos + 8 > input.len() {
        return Err("truncated gzip stream".into());
    }
    let (out, consumed) = inflate_raw_with_consumed(&input[pos..], max_output)?;
    let trailer_pos = pos + consumed;
    if trailer_pos + 8 > input.len() {
        return Err("truncated gzip CRC32/ISIZE trailer".into());
    }
    let expected_crc = u32::from_le_bytes([
        input[trailer_pos],
        input[trailer_pos + 1],
        input[trailer_pos + 2],
        input[trailer_pos + 3],
    ]);
    let expected_isize = u32::from_le_bytes([
        input[trailer_pos + 4],
        input[trailer_pos + 5],
        input[trailer_pos + 6],
        input[trailer_pos + 7],
    ]);
    let actual_crc = crc32(&out);
    if actual_crc != expected_crc {
        return Err(format!(
            "gzip crc32 checksum mismatch (got {actual_crc:#010x}, expected {expected_crc:#010x})"
        ));
    }
    let actual_isize = out.len() as u32;
    if actual_isize != expected_isize {
        return Err(format!(
            "gzip isize mismatch (got {actual_isize}, expected {expected_isize})"
        ));
    }
    Ok(out)
}

/// Decompresses a raw RFC 1951 DEFLATE stream up to `max_output` bytes.
pub fn inflate_raw(input: &[u8], max_output: usize) -> Result<Vec<u8>, String> {
    inflate_raw_with_consumed(input, max_output).map(|(out, _)| out)
}

/// Decompresses a raw RFC 1951 DEFLATE stream and returns `(bytes, consumed_input_bytes)`.
pub(crate) fn inflate_raw_with_consumed(
    input: &[u8],
    max_output: usize,
) -> Result<(Vec<u8>, usize), String> {
    let mut reader = BitReader::new(input);
    let mut out = Vec::new();

    loop {
        let bfinal = reader.read_bits(1)?;
        let btype = reader.read_bits(2)?;

        match btype {
            0 => {
                // Uncompressed stored block
                reader.align_byte();
                let len = reader.read_u16_le()? as usize;
                let nlen = reader.read_u16_le()? as usize;
                if (len ^ 0xFFFF) != nlen {
                    return Err("corrupt stored deflate block length".into());
                }
                if out.len() + len > max_output {
                    return Err("deflate output exceeds safety cap".into());
                }
                let bytes = reader.read_bytes(len)?;
                out.extend_from_slice(bytes);
            }
            1 => {
                // Fixed Huffman codes
                let (lit_tree, dist_tree) = fixed_trees();
                decode_huffman_block(&mut reader, &lit_tree, &dist_tree, &mut out, max_output)?;
            }
            2 => {
                // Dynamic Huffman codes
                let (lit_tree, dist_tree) = read_dynamic_trees(&mut reader)?;
                decode_huffman_block(&mut reader, &lit_tree, &dist_tree, &mut out, max_output)?;
            }
            _ => return Err("invalid deflate block type 3".into()),
        }

        if bfinal != 0 {
            break;
        }
    }

    Ok((out, reader.bytes_consumed()))
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn fill(&mut self, needed: u32) {
        while self.bit_cnt < needed && self.pos < self.data.len() {
            self.bit_buf |= (self.data[self.pos] as u64) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n);
        if self.bit_cnt < n {
            return Err("unexpected EOF in deflate bitstream".into());
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bit_cnt % 8;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }

    fn bytes_consumed(&self) -> usize {
        // Rewind any unread whole bytes still buffered in bit_buf; partial bits
        // in the final deflate byte are padding and belong to the deflate stream.
        let buffered_bytes = (self.bit_cnt / 8) as usize;
        self.pos.saturating_sub(buffered_bytes)
    }

    fn read_u16_le(&mut self) -> Result<u16, String> {
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], String> {
        // Rewind unread whole bytes currently buffered in bit_buf
        let buffered_bytes = (self.bit_cnt / 8) as usize;
        self.pos -= buffered_bytes;
        self.bit_buf = 0;
        self.bit_cnt = 0;
        if self.pos + len > self.data.len() {
            return Err("unexpected EOF reading stored block".into());
        }
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }
}

/// Canonical Huffman table supporting up to 15-bit RFC 1951 codes.
struct HuffTree {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len as usize >= 16 {
                return Err("huffman code length exceeds 15".into());
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..16 {
            offsets[bits] = total;
            total += counts[bits];
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[len as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[len as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    #[inline]
    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..16 {
            code |= reader.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid huffman symbol".into())
    }
}

fn fixed_trees() -> (HuffTree, HuffTree) {
    let mut lit = [0u8; 288];
    lit[0..=143].fill(8);
    lit[144..=255].fill(9);
    lit[256..=279].fill(7);
    lit[280..=287].fill(8);
    let dist = [5u8; 32];
    (
        HuffTree::from_lengths(&lit).expect("valid fixed lit tree"),
        HuffTree::from_lengths(&dist).expect("valid fixed dist tree"),
    )
}

fn read_dynamic_trees(reader: &mut BitReader<'_>) -> Result<(HuffTree, HuffTree), String> {
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let hlit = reader.read_bits(5)? as usize + 257;
    let hdist = reader.read_bits(5)? as usize + 1;
    let hclen = reader.read_bits(4)? as usize + 4;

    let mut code_lens = [0u8; 19];
    for i in 0..hclen {
        code_lens[ORDER[i]] = reader.read_bits(3)? as u8;
    }
    let code_tree = HuffTree::from_lengths(&code_lens)?;

    let total = hlit + hdist;
    let mut all_lens = Vec::with_capacity(total);
    while all_lens.len() < total {
        let sym = code_tree.decode(reader)?;
        match sym {
            0..=15 => all_lens.push(sym as u8),
            16 => {
                let rep = reader.read_bits(2)? as usize + 3;
                let prev = *all_lens
                    .last()
                    .ok_or_else(|| "repeat code 16 with no previous length".to_string())?;
                for _ in 0..rep {
                    if all_lens.len() < total {
                        all_lens.push(prev);
                    }
                }
            }
            17 => {
                let rep = reader.read_bits(3)? as usize + 3;
                for _ in 0..rep {
                    if all_lens.len() < total {
                        all_lens.push(0);
                    }
                }
            }
            18 => {
                let rep = reader.read_bits(7)? as usize + 11;
                for _ in 0..rep {
                    if all_lens.len() < total {
                        all_lens.push(0);
                    }
                }
            }
            _ => return Err("invalid code length symbol".into()),
        }
    }

    let lit_tree = HuffTree::from_lengths(&all_lens[..hlit])?;
    let dist_tree = HuffTree::from_lengths(&all_lens[hlit..hlit + hdist])?;
    Ok((lit_tree, dist_tree))
}

fn decode_huffman_block(
    reader: &mut BitReader<'_>,
    lit_tree: &HuffTree,
    dist_tree: &HuffTree,
    out: &mut Vec<u8>,
    max_output: usize,
) -> Result<(), String> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    loop {
        let sym = lit_tree.decode(reader)?;
        if sym < 256 {
            if out.len() >= max_output {
                return Err("deflate output exceeds safety cap".into());
            }
            out.push(sym as u8);
        } else if sym == 256 {
            break;
        } else {
            let lidx = (sym - 257) as usize;
            if lidx >= LEN_BASE.len() {
                return Err("invalid deflate length code".into());
            }
            let length = LEN_BASE[lidx] + reader.read_bits(LEN_EXTRA[lidx])? as usize;
            let didx = dist_tree.decode(reader)? as usize;
            if didx >= DIST_BASE.len() {
                return Err("invalid deflate distance code".into());
            }
            let dist = DIST_BASE[didx] + reader.read_bits(DIST_EXTRA[didx])? as usize;
            if dist == 0 || dist > out.len() {
                return Err("deflate back-reference out of bounds".into());
            }
            if out.len() + length > max_output {
                return Err("deflate output exceeds safety cap".into());
            }
            // Copy byte-by-byte to handle overlapping LZ77 RLE copies correctly
            for _ in 0..length {
                let b = out[out.len() - dist];
                out.push(b);
            }
        }
    }
    Ok(())
}
