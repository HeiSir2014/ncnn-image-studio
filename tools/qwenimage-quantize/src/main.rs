//! Offline streaming quantizer for Qwen-Image-2.1 ncnn BF16 models.
//!
//! Converts `Gemm` layers in `.ncnn.param` / `.ncnn.bin` into `QuantGemm`
//! layers (`Q8_0` or Diffusion-Aware Dynamic `Q4_1` / `Q8_0`) with zero extra
//! downloads and < 256 MB peak RAM, while computing per-layer Cosine Similarity
//! and SQNR quality metrics.
//!
//! Binary layout for `QuantGemm` in `.ncnn.bin` (loaded via `ModelBin::load(bytes, 1)`):
//! - `qtype == 1` (`Q8_0`, group_size=32):
//!     For each row `n in 0..N`, for each group `g in 0..(K/32)`:
//!       `scale: f16` (2 bytes) + `qs: [i8; 32]` (32 bytes)  => 34 bytes/group
//!     Wait: for GPU 4-byte alignment in Vulkan storage_buffer, we store two contiguous arrays
//!     per layer so every read is naturally 4-byte aligned (zero unaligned byte loads!):
//!       1) `qdata`: `[N, K]` packed `i8` (for Q8_0: `N * K` bytes)
//!                  or `[N, K/2]` packed nibbles `u8` (for Q4_0/Q4_1: `N * K / 2` bytes,
//!                  low nibble = even idx, high nibble = odd idx)
//!       2) `scales`: `[N, K/G]` `f16` (2 bytes each, `N * (K/G) * 2` bytes;
//!                    for Q4_1: interleaved `[scale: f16, min: f16]` = 4 bytes/group)
//!     Notice: `N` and `K` are always multiples of 128 in Qwen-Image-2.1, so BOTH
//!     `qdata` and `scales` are guaranteed 16-byte aligned!

use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use half::f16;

const LORA_BLOCK_SLOTS: [&str; 7] = [
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "img_mlp.gate_layer",
    "img_mlp.proj",
    "img_mlp.out",
];

#[derive(Clone, Debug)]
struct StTensorInfo {
    dtype: String,
    shape: Vec<usize>,
    begin: usize,
    end: usize,
}

struct SafeTensorsLora {
    data: Vec<u8>,
    data_start: usize,
    tensors: HashMap<String, StTensorInfo>,
    scale: f32,
}

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    // Round-to-nearest-even to BF16
    let rounding_bias = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

fn parse_safetensors_header(json: &str) -> Result<HashMap<String, StTensorInfo>, Box<dyn std::error::Error>> {
    let bytes = json.as_bytes();
    let mut i = 0usize;
    let skip_ws = |i: &mut usize| {
        while *i < bytes.len() && bytes[*i].is_ascii_whitespace() {
            *i += 1;
        }
    };
    let read_str = |i: &mut usize| -> Result<String, Box<dyn std::error::Error>> {
        skip_ws(i);
        if *i >= bytes.len() || bytes[*i] != b'"' {
            return Err("expected string in safetensors header".into());
        }
        *i += 1;
        let mut s = String::new();
        while *i < bytes.len() {
            let c = bytes[*i];
            *i += 1;
            if c == b'"' {
                return Ok(s);
            }
            if c == b'\\' && *i < bytes.len() {
                let esc = bytes[*i];
                *i += 1;
                s.push(esc as char);
            } else {
                s.push(c as char);
            }
        }
        Err("unterminated string in safetensors header".into())
    };
    let read_usize = |i: &mut usize| -> Result<usize, Box<dyn std::error::Error>> {
        skip_ws(i);
        let start = *i;
        while *i < bytes.len() && bytes[*i].is_ascii_digit() {
            *i += 1;
        }
        Ok(std::str::from_utf8(&bytes[start..*i])?.parse::<usize>()?)
    };
    let skip_value = |i: &mut usize| -> Result<(), Box<dyn std::error::Error>> {
        skip_ws(i);
        if *i >= bytes.len() {
            return Ok(());
        }
        match bytes[*i] {
            b'"' => {
                let _ = read_str(i)?;
            }
            b'{' | b'[' => {
                let mut depth = 0i32;
                let mut in_str = false;
                while *i < bytes.len() {
                    let c = bytes[*i];
                    *i += 1;
                    if in_str {
                        if c == b'\\' {
                            *i += 1;
                        } else if c == b'"' {
                            in_str = false;
                        }
                    } else if c == b'"' {
                        in_str = true;
                    } else if c == b'{' || c == b'[' {
                        depth += 1;
                    } else if c == b'}' || c == b']' {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                }
            }
            _ => {
                while *i < bytes.len() && !matches!(bytes[*i], b',' | b'}' | b']') {
                    *i += 1;
                }
            }
        }
        Ok(())
    };

    skip_ws(&mut i);
    if bytes.get(i) != Some(&b'{') {
        return Err("safetensors header must start with '{'".into());
    }
    i += 1;
    let mut map = HashMap::new();
    loop {
        skip_ws(&mut i);
        if i >= bytes.len() || bytes[i] == b'}' {
            break;
        }
        let key = read_str(&mut i)?;
        skip_ws(&mut i);
        if bytes.get(i) != Some(&b':') {
            return Err("expected ':' in safetensors header".into());
        }
        i += 1;
        if key == "__metadata__" {
            skip_value(&mut i)?;
        } else {
            skip_ws(&mut i);
            if bytes.get(i) != Some(&b'{') {
                return Err("expected tensor object".into());
            }
            i += 1;
            let mut dtype = String::new();
            let mut shape = Vec::new();
            let mut begin = 0usize;
            let mut end = 0usize;
            loop {
                skip_ws(&mut i);
                if i >= bytes.len() || bytes[i] == b'}' {
                    i += 1;
                    break;
                }
                let field = read_str(&mut i)?;
                skip_ws(&mut i);
                i += 1; // ':'
                match field.as_str() {
                    "dtype" => dtype = read_str(&mut i)?,
                    "shape" => {
                        skip_ws(&mut i);
                        i += 1; // '['
                        loop {
                            skip_ws(&mut i);
                            if bytes.get(i) == Some(&b']') {
                                i += 1;
                                break;
                            }
                            shape.push(read_usize(&mut i)?);
                            skip_ws(&mut i);
                            if bytes.get(i) == Some(&b',') {
                                i += 1;
                            }
                        }
                    }
                    "data_offsets" => {
                        skip_ws(&mut i);
                        i += 1; // '['
                        begin = read_usize(&mut i)?;
                        skip_ws(&mut i);
                        if bytes.get(i) == Some(&b',') {
                            i += 1;
                        }
                        end = read_usize(&mut i)?;
                        skip_ws(&mut i);
                        if bytes.get(i) == Some(&b']') {
                            i += 1;
                        }
                    }
                    _ => skip_value(&mut i)?,
                }
                skip_ws(&mut i);
                if bytes.get(i) == Some(&b',') {
                    i += 1;
                }
            }
            map.insert(key, StTensorInfo { dtype, shape, begin, end });
        }
        skip_ws(&mut i);
        if bytes.get(i) == Some(&b',') {
            i += 1;
        }
    }
    Ok(map)
}

impl SafeTensorsLora {
    fn load(path: &Path, scale: f32) -> Result<Self, Box<dyn std::error::Error>> {
        let data = fs::read(path)?;
        if data.len() < 8 {
            return Err("safetensors file too small".into());
        }
        let header_len = u64::from_le_bytes(data[0..8].try_into()?) as usize;
        let data_start = 8 + header_len;
        if data_start > data.len() {
            return Err("invalid safetensors header length".into());
        }
        let header_str = std::str::from_utf8(&data[8..data_start])?;
        let tensors = parse_safetensors_header(header_str)?;
        println!(
            "[LoRA] Loaded {} ({} tensors, scale={})",
            path.display(),
            tensors.len(),
            scale
        );
        Ok(Self { data, data_start, tensors, scale })
    }

    fn read_tensor_f32(&self, info: &StTensorInfo) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let raw = &self.data[self.data_start + info.begin..self.data_start + info.end];
        let count: usize = info.shape.iter().product::<usize>().max(1);
        let mut out = Vec::with_capacity(count);
        match info.dtype.as_str() {
            "BF16" => {
                for chunk in raw.chunks_exact(2) {
                    out.push(bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
                }
            }
            "F16" => {
                for chunk in raw.chunks_exact(2) {
                    out.push(f16::from_le_bytes([chunk[0], chunk[1]]).to_f32());
                }
            }
            "F32" => {
                for chunk in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            other => return Err(format!("unsupported safetensors dtype: {other}").into()),
        }
        Ok(out)
    }

    fn find_pair(&self, layer_name: &str) -> Option<(&StTensorInfo, &StTensorInfo, Option<&StTensorInfo>)> {
        let b = layer_name.as_bytes();
        if b.len() != 10 || b[0] != b'b' || !b[1].is_ascii_digit() || !b[2].is_ascii_digit()
            || &layer_name[3..9] != "_gemm_" || b[9] < b'0' || b[9] > b'6'
        {
            return None;
        }
        let block = ((b[1] - b'0') * 10 + (b[2] - b'0')) as usize;
        let slot = (b[9] - b'0') as usize;
        if block >= 32 {
            return None;
        }
        let stem = format!("transformer_blocks.{block}.{}", LORA_BLOCK_SLOTS[slot]);
        let down = self.tensors.get(&format!("{stem}.lora_down"))
            .or_else(|| self.tensors.get(&format!("{stem}.lora_down.weight")))
            .or_else(|| self.tensors.get(&format!("{stem}.lora_A.weight")))?;
        let up = self.tensors.get(&format!("{stem}.lora_up"))
            .or_else(|| self.tensors.get(&format!("{stem}.lora_up.weight")))
            .or_else(|| self.tensors.get(&format!("{stem}.lora_B.weight")))?;
        let alpha = self.tensors.get(&format!("{stem}.alpha"))
            .or_else(|| self.tensors.get(&format!("{stem}.lora_alpha")));
        Some((down, up, alpha))
    }

    /// Fuses `scale * (alpha / rank) * (lora_up @ lora_down)` into `raw_buf` ([N, K] row-major BF16).
    fn fuse_into_bf16(&self, layer_name: &str, raw_buf: &mut [u8], n: usize, k: usize) -> Result<bool, Box<dyn std::error::Error>> {
        let Some((down_info, up_info, alpha_info)) = self.find_pair(layer_name) else {
            return Ok(false);
        };
        if down_info.shape.len() != 2 || up_info.shape.len() != 2 {
            return Ok(false);
        }
        let rank = down_info.shape[0];
        if down_info.shape[1] != k || up_info.shape[0] != n || up_info.shape[1] != rank {
            return Err(format!(
                "LoRA shape mismatch for {layer_name}: expected N={n}, K={k}, got up={:?}, down={:?}",
                up_info.shape, down_info.shape
            ).into());
        }
        let alpha = if let Some(ai) = alpha_info {
            self.read_tensor_f32(ai)?[0]
        } else {
            rank as f32
        };
        let eff_scale = self.scale * (alpha / rank as f32);
        if eff_scale == 0.0 {
            return Ok(true);
        }
        let down = self.read_tensor_f32(down_info)?; // [rank, K]
        let up = self.read_tensor_f32(up_info)?;     // [N, rank]

        let num_threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(8).min(n);
        let rows_per_chunk = (n + num_threads - 1) / num_threads;
        let row_bytes = k * 2;

        std::thread::scope(|s| {
            for (t_idx, chunk) in raw_buf.chunks_mut(rows_per_chunk * row_bytes).enumerate() {
                let row_start = t_idx * rows_per_chunk;
                let down_ref = &down;
                let up_ref = &up;
                s.spawn(move || {
                    let mut row_f32 = vec![0.0f32; k];
                    let chunk_rows = chunk.len() / row_bytes;
                    for r_local in 0..chunk_rows {
                        let row = row_start + r_local;
                        let dst = &mut chunk[r_local * row_bytes..(r_local + 1) * row_bytes];
                        for c in 0..k {
                            row_f32[c] = bf16_to_f32(u16::from_le_bytes([dst[c * 2], dst[c * 2 + 1]]));
                        }
                        let up_row = &up_ref[row * rank..(row + 1) * rank];
                        for rr in 0..rank {
                            let u = up_row[rr] * eff_scale;
                            let d_row = &down_ref[rr * k..(rr + 1) * k];
                            for c in 0..k {
                                row_f32[c] += u * d_row[c];
                            }
                        }
                        for c in 0..k {
                            let b = f32_to_bf16(row_f32[c]).to_le_bytes();
                            dst[c * 2] = b[0];
                            dst[c * 2 + 1] = b[1];
                        }
                    }
                });
            }
        });
        Ok(true)
    }
}

const NCNN_TAG_BF16: u32 = 0x0134_8B83; // 20220803
const NCNN_TAG_FP16: u32 = 0x0130_6B47;
const NCNN_TAG_RAW_FP32: u32 = 0x0000_0000;
const GROUP_SIZE: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuantMode {
    Q8_0,
    DynamicQ4,
    DynamicQ2,
    Q8Sq,
    DynamicQ4Sq,
    AllQ4Sq,
    RepackQ4Sq,
    RepackSq,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LayerQType {
    KeepBf16 = 0,
    Q8_0 = 1,
    Q4_1 = 3,
    Q2_1 = 4,
    Q4Sq = 5,
    Q8Sq = 6,
}

fn load_calib_file(path: &Path) -> Result<HashMap<String, Vec<f32>>, Box<dyn std::error::Error>> {
    let data = fs::read(path)?;
    let mut map = HashMap::new();
    let mut off = 0usize;
    while off < data.len() {
        if data.len() - off < 4 {
            return Err(format!("truncated calibration header in {} at offset {off}", path.display()).into());
        }
        let nlen = u32::from_le_bytes(data[off..off + 4].try_into()?) as usize;
        off += 4;
        let header_end = off
            .checked_add(nlen)
            .and_then(|v| v.checked_add(4))
            .ok_or_else(|| format!("calibration name length overflow in {} at offset {off}", path.display()))?;
        if header_end > data.len() {
            return Err(format!("truncated calibration layer name in {} at offset {off}", path.display()).into());
        }
        let name = std::str::from_utf8(&data[off..off + nlen])?.to_string();
        off += nlen;
        let k = u32::from_le_bytes(data[off..off + 4].try_into()?) as usize;
        off += 4;
        let payload_bytes = k
            .checked_mul(4)
            .ok_or_else(|| format!("calibration vector size overflow for layer '{name}'"))?;
        let payload_end = off
            .checked_add(payload_bytes)
            .ok_or_else(|| format!("calibration payload offset overflow for layer '{name}'"))?;
        if payload_end > data.len() {
            return Err(format!("truncated calibration payload for layer '{name}' in {}", path.display()).into());
        }
        let mut vals = Vec::with_capacity(k);
        for i in 0..k {
            let p = off + i * 4;
            let v = f32::from_le_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]);
            vals.push(if v.is_finite() { v } else { 0.0 });
        }
        off = payload_end;
        map.entry(name)
            .and_modify(|prev: &mut Vec<f32>| {
                for (a, &b) in prev.iter_mut().zip(vals.iter()) {
                    if b.is_finite() && b > *a {
                        *a = b;
                    }
                }
            })
            .or_insert(vals);
    }
    println!("[Calib] Loaded {} layers from {}", map.len(), path.display());
    Ok(map)
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn decide_layer_qtype(mode: QuantMode, layer_name: &str, n: usize, k: usize) -> LayerQType {
    if n % GROUP_SIZE != 0 || k % GROUP_SIZE != 0 {
        return LayerQType::KeepBf16;
    }
    match mode {
        QuantMode::Q8_0 => LayerQType::Q8_0,
        QuantMode::Q8Sq => {
            if k % 64 == 0 { LayerQType::Q8Sq } else { LayerQType::Q8_0 }
        }
        QuantMode::AllQ4Sq => {
            if k % 64 == 0 { LayerQType::Q4Sq } else { LayerQType::Q8_0 }
        }
        QuantMode::RepackQ4Sq | QuantMode::RepackSq => LayerQType::KeepBf16,
        QuantMode::DynamicQ4Sq => {
            if k % 64 != 0 {
                LayerQType::Q8_0
            } else if layer_name.starts_with("b00_")
                || layer_name.starts_with("b01_")
                || layer_name.starts_with("b30_")
                || layer_name.starts_with("b31_")
            {
                LayerQType::Q8Sq
            } else {
                LayerQType::Q4Sq
            }
        }
        QuantMode::DynamicQ4 => {
            if layer_name.starts_with("b00_")
                || layer_name.starts_with("b01_")
                || layer_name.starts_with("b30_")
                || layer_name.starts_with("b31_")
            {
                LayerQType::Q8_0
            } else {
                LayerQType::Q4_1
            }
        }
        QuantMode::DynamicQ2 => {
            // Unsloth Dynamic 2.0 inspired recipe:
            // - DiT first/last 2 blocks (b00, b01, b30, b31) -> Q8_0 (protect face/text/edges)
            // - DiT middle Attention Q/K/V/O (gemm_0..3) -> Q4_1 (protect spatial alignment)
            // - DiT middle SwiGLU FFN (gemm_4..6, 69% of params) -> Q2_1 (3.0 bpw)
            // - Text Encoder first/last 2 layers (te00, te01, te34, te35) -> Q4_1
            // - Text Encoder middle layers (te02..te33) -> Q2_1 (3.0 bpw)
            if layer_name.starts_with("b00_")
                || layer_name.starts_with("b01_")
                || layer_name.starts_with("b30_")
                || layer_name.starts_with("b31_")
            {
                LayerQType::Q8_0
            } else if layer_name.starts_with('b') {
                if layer_name.ends_with("_gemm_4")
                    || layer_name.ends_with("_gemm_5")
                    || layer_name.ends_with("_gemm_6")
                {
                    LayerQType::Q2_1
                } else {
                    LayerQType::Q4_1
                }
            } else if layer_name.starts_with("te00_")
                || layer_name.starts_with("te01_")
                || layer_name.starts_with("te34_")
                || layer_name.starts_with("te35_")
            {
                LayerQType::Q4_1
            } else {
                LayerQType::Q2_1
            }
        }
    }
}

fn parse_kv_usize(tokens: &[&str], key_prefix: &str) -> Option<usize> {
    for tok in tokens {
        if let Some(val) = tok.strip_prefix(key_prefix) {
            if let Ok(v) = val.parse::<usize>() {
                return Some(v);
            }
        }
    }
    None
}

fn parse_kv_i64(tokens: &[&str], key_prefix: &str) -> Option<i64> {
    for tok in tokens {
        if let Some(val) = tok.strip_prefix(key_prefix) {
            if let Ok(v) = val.parse::<i64>() {
                return Some(v);
            }
        }
    }
    None
}

struct QuantMetrics {
    cosine: f64,
    sqnr_db: f64,
    out_bytes: usize,
}

fn quantize_q8_0(bf16_raw: &[u8], n: usize, k: usize, out_qdata: &mut Vec<u8>, out_scales: &mut Vec<u8>) -> QuantMetrics {
    let groups_per_row = k / GROUP_SIZE;
    out_qdata.clear();
    out_qdata.resize(n * k, 0);
    out_scales.clear();
    out_scales.reserve(n * groups_per_row * 2);

    let mut dot = 0.0f64;
    let mut norm_orig = 0.0f64;
    let mut norm_quant = 0.0f64;
    let mut err_sq = 0.0f64;

    for row in 0..n {
        let row_offset = row * k;
        for g in 0..groups_per_row {
            let base = row_offset + g * GROUP_SIZE;
            let mut vals = [0.0f32; GROUP_SIZE];
            let mut max_abs = 0.0f32;
            for i in 0..GROUP_SIZE {
                let idx = (base + i) * 2;
                let bits = u16::from_le_bytes([bf16_raw[idx], bf16_raw[idx + 1]]);
                let v = bf16_to_f32(bits);
                vals[i] = v;
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }

            let scale_f32 = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
            let scale_h = f16::from_f32(scale_f32);
            let scale_eff = scale_h.to_f32();
            let inv_scale = if scale_eff > 0.0 { 1.0 / scale_eff } else { 0.0 };
            out_scales.extend_from_slice(&scale_h.to_le_bytes());

            for i in 0..GROUP_SIZE {
                let q = (vals[i] * inv_scale).round().clamp(-127.0, 127.0) as i8;
                out_qdata[base + i] = q as u8;
                let dq = (q as f32) * scale_eff;
                let orig = vals[i] as f64;
                let rec = dq as f64;
                dot += orig * rec;
                norm_orig += orig * orig;
                norm_quant += rec * rec;
                let diff = orig - rec;
                err_sq += diff * diff;
            }
        }
    }

    let cosine = if norm_orig > 0.0 && norm_quant > 0.0 {
        dot / (norm_orig.sqrt() * norm_quant.sqrt())
    } else {
        1.0
    };
    let sqnr_db = if err_sq > 0.0 && norm_orig > 0.0 {
        10.0 * (norm_orig / err_sq).log10()
    } else {
        99.9
    };

    QuantMetrics {
        cosine,
        sqnr_db,
        out_bytes: out_qdata.len() + out_scales.len(),
    }
}

fn quantize_q4_1(bf16_raw: &[u8], n: usize, k: usize, out_qdata: &mut Vec<u8>, out_scales: &mut Vec<u8>) -> QuantMetrics {
    let groups_per_row = k / GROUP_SIZE;
    out_qdata.clear();
    out_qdata.resize(n * (k / 2), 0);
    out_scales.clear();
    out_scales.reserve(n * groups_per_row * 4);

    let mut dot = 0.0f64;
    let mut norm_orig = 0.0f64;
    let mut norm_quant = 0.0f64;
    let mut err_sq = 0.0f64;

    for row in 0..n {
        let row_offset = row * k;
        let qrow_offset = row * (k / 2);
        for g in 0..groups_per_row {
            let base = row_offset + g * GROUP_SIZE;
            let mut vals = [0.0f32; GROUP_SIZE];
            let mut vmin = f32::INFINITY;
            let mut vmax = f32::NEG_INFINITY;
            for i in 0..GROUP_SIZE {
                let idx = (base + i) * 2;
                let bits = u16::from_le_bytes([bf16_raw[idx], bf16_raw[idx + 1]]);
                let v = bf16_to_f32(bits);
                vals[i] = v;
                if v < vmin {
                    vmin = v;
                }
                if v > vmax {
                    vmax = v;
                }
            }

            let min_h = f16::from_f32(vmin);
            let min_eff = min_h.to_f32();
            let scale_f32 = if vmax > min_eff { (vmax - min_eff) / 15.0 } else { 0.0 };
            let scale_h = f16::from_f32(scale_f32);
            let scale_eff = scale_h.to_f32();
            let inv_scale = if scale_eff > 0.0 { 1.0 / scale_eff } else { 0.0 };

            // Interleaved [scale: f16, min: f16] = 4 bytes per group
            out_scales.extend_from_slice(&scale_h.to_le_bytes());
            out_scales.extend_from_slice(&min_h.to_le_bytes());

            let qbase = qrow_offset + g * (GROUP_SIZE / 2);
            for p in 0..(GROUP_SIZE / 2) {
                let v0 = vals[p * 2];
                let v1 = vals[p * 2 + 1];
                let q0 = ((v0 - min_eff) * inv_scale).round().clamp(0.0, 15.0) as u8;
                let q1 = ((v1 - min_eff) * inv_scale).round().clamp(0.0, 15.0) as u8;
                out_qdata[qbase + p] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);

                let dq0 = (q0 as f32) * scale_eff + min_eff;
                let dq1 = (q1 as f32) * scale_eff + min_eff;
                for (orig, rec) in [(v0 as f64, dq0 as f64), (v1 as f64, dq1 as f64)] {
                    dot += orig * rec;
                    norm_orig += orig * orig;
                    norm_quant += rec * rec;
                    let diff = orig - rec;
                    err_sq += diff * diff;
                }
            }
        }
    }

    let cosine = if norm_orig > 0.0 && norm_quant > 0.0 {
        dot / (norm_orig.sqrt() * norm_quant.sqrt())
    } else {
        1.0
    };
    let sqnr_db = if err_sq > 0.0 && norm_orig > 0.0 {
        10.0 * (norm_orig / err_sq).log10()
    } else {
        99.9
    };

    QuantMetrics {
        cosine,
        sqnr_db,
        out_bytes: out_qdata.len() + out_scales.len(),
    }
}

fn quantize_q2_1(bf16_raw: &[u8], n: usize, k: usize, out_qdata: &mut Vec<u8>, out_scales: &mut Vec<u8>) -> QuantMetrics {
    let groups_per_row = k / GROUP_SIZE;
    out_qdata.clear();
    out_qdata.resize(n * (k / 4), 0); // 4 weights per byte (2 bits each)
    out_scales.clear();
    out_scales.reserve(n * groups_per_row * 4);

    let mut dot = 0.0f64;
    let mut norm_orig = 0.0f64;
    let mut norm_quant = 0.0f64;
    let mut err_sq = 0.0f64;

    for row in 0..n {
        let row_offset = row * k;
        let qrow_offset = row * (k / 4);
        for g in 0..groups_per_row {
            let base = row_offset + g * GROUP_SIZE;
            let mut vals = [0.0f32; GROUP_SIZE];
            let mut vmin = f32::INFINITY;
            let mut vmax = f32::NEG_INFINITY;
            for i in 0..GROUP_SIZE {
                let idx = (base + i) * 2;
                let bits = u16::from_le_bytes([bf16_raw[idx], bf16_raw[idx + 1]]);
                let v = bf16_to_f32(bits);
                vals[i] = v;
                if v < vmin {
                    vmin = v;
                }
                if v > vmax {
                    vmax = v;
                }
            }

            // Asymmetric 2-bit (levels 0..3) with mild MSE-optimal range clipping (Unsloth-style)
            // Find optimal [min, max] via 1-step least-squares refinement to suppress single-outlier distortion
            let mut lo = vmin;
            let mut hi = vmax;
            for _ in 0..2 {
                let sc = if hi > lo { (hi - lo) / 3.0 } else { 0.0 };
                let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                let mut sum_q = 0.0f32;
                let mut sum_q2 = 0.0f32;
                let mut sum_v = 0.0f32;
                let mut sum_qv = 0.0f32;
                for &v in &vals {
                    let q = ((v - lo) * inv).round().clamp(0.0, 3.0);
                    sum_q += q;
                    sum_q2 += q * q;
                    sum_v += v;
                    sum_qv += q * v;
                }
                let denom = (GROUP_SIZE as f32) * sum_q2 - sum_q * sum_q;
                if denom.abs() > 1e-12 {
                    let new_sc = ((GROUP_SIZE as f32) * sum_qv - sum_q * sum_v) / denom;
                    let new_lo = (sum_v - new_sc * sum_q) / (GROUP_SIZE as f32);
                    if new_sc > 0.0 && new_sc.is_finite() && new_lo.is_finite() {
                        lo = new_lo;
                        hi = new_lo + 3.0 * new_sc;
                    }
                }
            }

            let min_h = f16::from_f32(lo);
            let min_eff = min_h.to_f32();
            let scale_f32 = if hi > min_eff { (hi - min_eff) / 3.0 } else { 0.0 };
            let scale_h = f16::from_f32(scale_f32);
            let scale_eff = scale_h.to_f32();
            let inv_scale = if scale_eff > 0.0 { 1.0 / scale_eff } else { 0.0 };

            out_scales.extend_from_slice(&scale_h.to_le_bytes());
            out_scales.extend_from_slice(&min_h.to_le_bytes());

            let qbase = qrow_offset + g * (GROUP_SIZE / 4);
            for b in 0..(GROUP_SIZE / 4) {
                let mut byte = 0u8;
                for j in 0..4 {
                    let v = vals[b * 4 + j];
                    let q = ((v - min_eff) * inv_scale).round().clamp(0.0, 3.0) as u8;
                    byte |= (q & 0x03) << (j * 2);
                    let dq = (q as f32) * scale_eff + min_eff;
                    let orig = v as f64;
                    let rec = dq as f64;
                    dot += orig * rec;
                    norm_orig += orig * orig;
                    norm_quant += rec * rec;
                    let diff = orig - rec;
                    err_sq += diff * diff;
                }
                out_qdata[qbase + b] = byte;
            }
        }
    }

    let cosine = if norm_orig > 0.0 && norm_quant > 0.0 {
        dot / (norm_orig.sqrt() * norm_quant.sqrt())
    } else {
        1.0
    };
    let sqnr_db = if err_sq > 0.0 && norm_orig > 0.0 {
        10.0 * (norm_orig / err_sq).log10()
    } else {
        99.9
    };

    QuantMetrics {
        cosine,
        sqnr_db,
        out_bytes: out_qdata.len() + out_scales.len(),
    }
}

fn compute_smooth_scales(bf16_raw: &[u8], n: usize, k: usize, act_max: Option<&[f32]>, alpha: f32) -> (Vec<f32>, Vec<f32>) {
    let mut smooth_s = vec![1.0f32; k];
    let mut smooth_inv_s = vec![1.0f32; k];
    let Some(amax) = act_max else {
        return (smooth_s, smooth_inv_s);
    };
    if amax.len() != k || alpha <= 0.0 {
        return (smooth_s, smooth_inv_s);
    }
    let mut w_col_max = vec![0.0f32; k];
    for row in 0..n {
        let base = row * k;
        for c in 0..k {
            let idx = (base + c) * 2;
            let v = bf16_to_f32(u16::from_le_bytes([bf16_raw[idx], bf16_raw[idx + 1]])).abs();
            if v > w_col_max[c] {
                w_col_max[c] = v;
            }
        }
    }
    for c in 0..k {
        let a = amax[c];
        let w = w_col_max[c];
        if a.is_finite() && w.is_finite() && a > 1e-6 && w > 1e-6 {
            let s = (a.powf(alpha) / w.powf(1.0 - alpha)).clamp(1e-3, 1e3);
            smooth_s[c] = s;
            smooth_inv_s[c] = 1.0 / s;
        }
    }
    (smooth_s, smooth_inv_s)
}

/// Maps sibling projections that share the exact same input activation tensor
/// to a common SmoothQuant group key so their `smooth_inv_s` vectors (and
/// runtime `ActQuantCache::smooth_hash`) are bit-identical:
/// - DiT / ControlNet: `bXX_gemm_{0,1,2}` -> QKV, `bXX_gemm_{4,5}` -> FFN Gate/Up
/// - Text Encoder:     `teXX_gemm_{7*l + 0..2}` -> QKV, `teXX_gemm_{7*l + 4..5}` -> FFN
fn shared_smooth_group_key(layer_name: &str) -> Option<String> {
    if !layer_name.is_ascii() {
        return None;
    }
    if let Some(rest) = layer_name.strip_prefix('b').or_else(|| layer_name.strip_prefix('c')) {
        let prefix = &layer_name[..1];
        if rest.len() >= 9 && &rest[2..8] == "_gemm_" {
            let blk = &rest[..2];
            if blk.bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(slot) = rest[8..].parse::<usize>() {
                    return match slot {
                        0 | 1 | 2 => Some(format!("{prefix}{blk}_qkv")),
                        4 | 5 => Some(format!("{prefix}{blk}_ffn")),
                        _ => None,
                    };
                }
            }
        }
    } else if let Some(rest) = layer_name.strip_prefix("te") {
        if rest.len() >= 9 && &rest[2..8] == "_gemm_" {
            let blk = &rest[..2];
            if blk.bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(idx) = rest[8..].parse::<usize>() {
                    let sub = idx / 7;
                    let slot = idx % 7;
                    return match slot {
                        0 | 1 | 2 => Some(format!("te{blk}_l{sub}_qkv")),
                        4 | 5 => Some(format!("te{blk}_l{sub}_ffn")),
                        _ => None,
                    };
                }
            }
        }
    }
    None
}

fn finalize_smooth_from_max(w_col_max: &[f32], act_max: Option<&[f32]>, alpha: f32) -> (Vec<f32>, Vec<f32>) {
    let k = w_col_max.len();
    let mut smooth_s = vec![1.0f32; k];
    let mut smooth_inv_s = vec![1.0f32; k];
    if let Some(amax) = act_max {
        if amax.len() == k && alpha.is_finite() && alpha > 0.0 {
            for c in 0..k {
                let a = amax[c];
                let w = w_col_max[c];
                if a.is_finite() && w.is_finite() && a > 1e-6 && w > 1e-6 {
                    let s = (a.powf(alpha) / w.powf(1.0 - alpha)).clamp(1e-3, 1e3);
                    smooth_s[c] = s;
                    smooth_inv_s[c] = 1.0 / s;
                }
            }
        }
    }
    (smooth_s, smooth_inv_s)
}

fn quantize_q8_sq_with_smooth(
    bf16_raw: &[u8],
    n: usize,
    k: usize,
    smooth_s: &[f32],
    smooth_inv_s: &[f32],
    out_qdata: &mut Vec<u8>,
    out_scales: &mut Vec<u8>,
    out_smooth: &mut Vec<u8>,
) -> QuantMetrics {
    out_qdata.clear();
    out_qdata.resize(n * k, 0);
    out_scales.clear();
    out_scales.reserve(n * 4);
    out_smooth.clear();
    out_smooth.reserve(k * 4);
    for &inv in smooth_inv_s {
        out_smooth.extend_from_slice(&inv.to_le_bytes());
    }

    let mut dot = 0.0f64;
    let mut norm_orig = 0.0f64;
    let mut norm_quant = 0.0f64;
    let mut err_sq = 0.0f64;

    let mut row_vals = vec![0.0f32; k];
    for row in 0..n {
        let base = row * k;
        let mut rmax = 0.0f32;
        for c in 0..k {
            let idx = (base + c) * 2;
            let v = bf16_to_f32(u16::from_le_bytes([bf16_raw[idx], bf16_raw[idx + 1]])) * smooth_s[c];
            row_vals[c] = v;
            let a = v.abs();
            if a > rmax {
                rmax = a;
            }
        }
        let sc = if rmax > 0.0 { rmax / 127.0 } else { 0.0 };
        let inv_sc = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        out_scales.extend_from_slice(&sc.to_le_bytes());

        for c in 0..k {
            let q = (row_vals[c] * inv_sc).round().clamp(-127.0, 127.0) as i8;
            out_qdata[base + c] = q as u8;
            let dq = (q as f32) * sc * smooth_inv_s[c];
            let orig = (row_vals[c] * smooth_inv_s[c]) as f64;
            let rec = dq as f64;
            dot += orig * rec;
            norm_orig += orig * orig;
            norm_quant += rec * rec;
            let diff = orig - rec;
            err_sq += diff * diff;
        }
    }

    let cosine = if norm_orig > 0.0 && norm_quant > 0.0 {
        dot / (norm_orig.sqrt() * norm_quant.sqrt())
    } else {
        1.0
    };
    let sqnr_db = if err_sq > 0.0 && norm_orig > 0.0 {
        10.0 * (norm_orig / err_sq).log10()
    } else {
        99.9
    };

    QuantMetrics {
        cosine,
        sqnr_db,
        out_bytes: out_qdata.len() + out_scales.len() + out_smooth.len(),
    }
}

fn quantize_q8_sq(
    bf16_raw: &[u8],
    n: usize,
    k: usize,
    act_max: Option<&[f32]>,
    alpha: f32,
    shared: Option<&(Vec<f32>, Vec<f32>)>,
    out_qdata: &mut Vec<u8>,
    out_scales: &mut Vec<u8>,
    out_smooth: &mut Vec<u8>,
) -> QuantMetrics {
    if let Some((ss, inv)) = shared {
        quantize_q8_sq_with_smooth(bf16_raw, n, k, ss, inv, out_qdata, out_scales, out_smooth)
    } else {
        let (smooth_s, smooth_inv_s) = compute_smooth_scales(bf16_raw, n, k, act_max, alpha);
        quantize_q8_sq_with_smooth(bf16_raw, n, k, &smooth_s, &smooth_inv_s, out_qdata, out_scales, out_smooth)
    }
}

fn quantize_q4_sq(
    bf16_raw: &[u8],
    n: usize,
    k: usize,
    act_max: Option<&[f32]>,
    alpha: f32,
    shared: Option<&(Vec<f32>, Vec<f32>)>,
    out_qdata: &mut Vec<u8>,
    out_sub_scales: &mut Vec<u8>,
    out_scales: &mut Vec<u8>,
    out_smooth: &mut Vec<u8>,
) -> QuantMetrics {
    let owned;
    let (smooth_s, smooth_inv_s): (&[f32], &[f32]) = if let Some((ss, inv)) = shared {
        (ss.as_slice(), inv.as_slice())
    } else {
        owned = compute_smooth_scales(bf16_raw, n, k, act_max, alpha);
        (&owned.0, &owned.1)
    };
    let groups_per_row = k / GROUP_SIZE;
    out_qdata.clear();
    out_qdata.resize(n * (k / 2), 0);
    out_sub_scales.clear();
    out_sub_scales.resize(n * groups_per_row, 0);
    out_scales.clear();
    out_scales.reserve(n * 4);
    out_smooth.clear();
    out_smooth.reserve(k * 4);
    for &inv in smooth_inv_s {
        out_smooth.extend_from_slice(&inv.to_le_bytes());
    }

    let mut dot = 0.0f64;
    let mut norm_orig = 0.0f64;
    let mut norm_quant = 0.0f64;
    let mut err_sq = 0.0f64;

    let mut row_vals = vec![0.0f32; k];
    for row in 0..n {
        let base = row * k;
        let qrow_offset = row * (k / 2);
        let mut rmax = 0.0f32;
        for c in 0..k {
            let idx = (base + c) * 2;
            let v = bf16_to_f32(u16::from_le_bytes([bf16_raw[idx], bf16_raw[idx + 1]])) * smooth_s[c];
            row_vals[c] = v;
            let a = v.abs();
            if a > rmax {
                rmax = a;
            }
        }
        // 18 * 7 = 126 <= 127 (fits in signed int8!)
        let row_sc = if rmax > 0.0 { rmax / 126.0 } else { 0.0 };
        out_scales.extend_from_slice(&row_sc.to_le_bytes());

        for g in 0..groups_per_row {
            let gbase = g * GROUP_SIZE;
            let mut gmax = 0.0f32;
            for i in 0..GROUP_SIZE {
                let a = row_vals[gbase + i].abs();
                if a > gmax {
                    gmax = a;
                }
            }
            let best_ss: i32 = if row_sc <= 0.0 || gmax <= 0.0 {
                0
            } else {
                let init_ss = ((gmax / (7.0 * row_sc)).ceil() as i32).clamp(1, 18);
                let lo = (init_ss - 1).max(1);
                let hi = (init_ss + 1).min(18);
                let mut best = init_ss;
                let mut best_err = f64::INFINITY;
                for cand in lo..=hi {
                    let gsc = row_sc * (cand as f32);
                    let inv_gsc = 1.0 / gsc;
                    let mut e = 0.0f64;
                    for i in 0..GROUP_SIZE {
                        let v = row_vals[gbase + i];
                        let q = (v * inv_gsc).round().clamp(-7.0, 7.0);
                        let diff = (v - q * gsc) as f64;
                        e += diff * diff;
                    }
                    if e < best_err {
                        best_err = e;
                        best = cand;
                    }
                }
                best
            };
            out_sub_scales[row * groups_per_row + g] = best_ss as u8;
            let gsc = row_sc * (best_ss as f32);
            let inv_gsc = if gsc > 0.0 { 1.0 / gsc } else { 0.0 };

            let qbase = qrow_offset + g * (GROUP_SIZE / 2);
            for p in 0..(GROUP_SIZE / 2) {
                let c0 = gbase + p * 2;
                let c1 = c0 + 1;
                let v0 = row_vals[c0];
                let v1 = row_vals[c1];
                let q0 = (v0 * inv_gsc).round().clamp(-7.0, 7.0) as i32;
                let q1 = (v1 * inv_gsc).round().clamp(-7.0, 7.0) as i32;
                let n0 = (q0 + 8) as u8;
                let n1 = (q1 + 8) as u8;
                out_qdata[qbase + p] = (n0 & 0x0F) | ((n1 & 0x0F) << 4);

                let dq0 = (q0 as f32) * gsc * smooth_inv_s[c0];
                let dq1 = (q1 as f32) * gsc * smooth_inv_s[c1];
                for (orig, rec) in [
                    ((v0 * smooth_inv_s[c0]) as f64, dq0 as f64),
                    ((v1 * smooth_inv_s[c1]) as f64, dq1 as f64),
                ] {
                    dot += orig * rec;
                    norm_orig += orig * orig;
                    norm_quant += rec * rec;
                    let diff = orig - rec;
                    err_sq += diff * diff;
                }
            }
        }
    }

    let cosine = if norm_orig > 0.0 && norm_quant > 0.0 {
        dot / (norm_orig.sqrt() * norm_quant.sqrt())
    } else {
        1.0
    };
    let sqnr_db = if err_sq > 0.0 && norm_orig > 0.0 {
        10.0 * (norm_orig / err_sq).log10()
    } else {
        99.9
    };

    QuantMetrics {
        cosine,
        sqnr_db,
        out_bytes: out_qdata.len() + out_sub_scales.len() + out_scales.len() + out_smooth.len(),
    }
}

fn repack_q4_1_to_q4_sq(
    src_q: &[u8],
    src_sm: &[u8],
    n: usize,
    k: usize,
    act_max: Option<&[f32]>,
    alpha: f32,
    shared: Option<&(Vec<f32>, Vec<f32>)>,
    out_qdata: &mut Vec<u8>,
    out_sub_scales: &mut Vec<u8>,
    out_scales: &mut Vec<u8>,
    out_smooth: &mut Vec<u8>,
) -> QuantMetrics {
    let groups_per_row = k / GROUP_SIZE;
    let mut smooth_s = vec![1.0f32; k];
    let mut smooth_inv_s = vec![1.0f32; k];
    if let Some((ss, inv)) = shared {
        assert_eq!(ss.len(), k, "shared smooth_s length mismatch");
        assert_eq!(inv.len(), k, "shared smooth_inv_s length mismatch");
        smooth_s.copy_from_slice(ss);
        smooth_inv_s.copy_from_slice(inv);
    } else if let Some(amax) = act_max {
        if amax.len() == k && alpha.is_finite() && alpha > 0.0 {
            let mut w_col_max = vec![0.0f32; k];
            for row in 0..n {
                let q_row = &src_q[row * (k / 2)..(row + 1) * (k / 2)];
                let sm_row = &src_sm[row * groups_per_row * 4..(row + 1) * groups_per_row * 4];
                for g in 0..groups_per_row {
                    let sc = f16::from_le_bytes([sm_row[g * 4], sm_row[g * 4 + 1]]).to_f32();
                    let mn = f16::from_le_bytes([sm_row[g * 4 + 2], sm_row[g * 4 + 3]]).to_f32();
                    let cbase = g * GROUP_SIZE;
                    let qbase = g * (GROUP_SIZE / 2);
                    for p in 0..(GROUP_SIZE / 2) {
                        let pk = q_row[qbase + p];
                        let a0 = ((pk & 0x0F) as f32 * sc + mn).abs();
                        let a1 = (((pk >> 4) & 0x0F) as f32 * sc + mn).abs();
                        if a0.is_finite() && a0 > w_col_max[cbase + p * 2] { w_col_max[cbase + p * 2] = a0; }
                        if a1.is_finite() && a1 > w_col_max[cbase + p * 2 + 1] { w_col_max[cbase + p * 2 + 1] = a1; }
                    }
                }
            }
            let (ss, inv) = finalize_smooth_from_max(&w_col_max, Some(amax), alpha);
            smooth_s = ss;
            smooth_inv_s = inv;
        }
    }

    out_qdata.clear();
    out_qdata.resize(n * (k / 2), 0);
    out_sub_scales.clear();
    out_sub_scales.resize(n * groups_per_row, 0);
    out_scales.clear();
    out_scales.resize(n * 4, 0);
    out_smooth.clear();
    out_smooth.reserve(k * 4);
    for &inv in &smooth_inv_s {
        out_smooth.extend_from_slice(&inv.to_le_bytes());
    }

    let num_threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(8).min(n.max(1));
    let rows_per_chunk = (n + num_threads - 1) / num_threads;
    let qrow_bytes = k / 2;
    let srow_bytes = groups_per_row;
    let mut partial_stats = vec![(0.0f64, 0.0f64, 0.0f64, 0.0f64); num_threads];

    std::thread::scope(|s| {
        let q_chunks = out_qdata.chunks_mut(rows_per_chunk * qrow_bytes);
        let sub_chunks = out_sub_scales.chunks_mut(rows_per_chunk * srow_bytes);
        let sc_chunks = out_scales.chunks_mut(rows_per_chunk * 4);
        let smooth_s_ref = &smooth_s;
        let smooth_inv_ref = &smooth_inv_s;
        for (t_idx, (((qc, subc), scc), stat_slot)) in q_chunks.zip(sub_chunks).zip(sc_chunks).zip(partial_stats.iter_mut()).enumerate() {
            let row_start = t_idx * rows_per_chunk;
            s.spawn(move || {
                let chunk_rows = qc.len() / qrow_bytes;
                let mut row_vals = vec![0.0f32; k];
                let mut dot = 0.0f64;
                let mut norm_orig = 0.0f64;
                let mut norm_quant = 0.0f64;
                let mut err_sq = 0.0f64;

                for r_local in 0..chunk_rows {
                    let row = row_start + r_local;
                    let q_in = &src_q[row * qrow_bytes..(row + 1) * qrow_bytes];
                    let sm_in = &src_sm[row * groups_per_row * 4..(row + 1) * groups_per_row * 4];
                    let mut rmax = 0.0f32;
                    for g in 0..groups_per_row {
                        let sc = f16::from_le_bytes([sm_in[g * 4], sm_in[g * 4 + 1]]).to_f32();
                        let mn = f16::from_le_bytes([sm_in[g * 4 + 2], sm_in[g * 4 + 3]]).to_f32();
                        let cbase = g * GROUP_SIZE;
                        let qbase = g * (GROUP_SIZE / 2);
                        for p in 0..(GROUP_SIZE / 2) {
                            let pk = q_in[qbase + p];
                            let v0 = ((pk & 0x0F) as f32 * sc + mn) * smooth_s_ref[cbase + p * 2];
                            let v1 = (((pk >> 4) & 0x0F) as f32 * sc + mn) * smooth_s_ref[cbase + p * 2 + 1];
                            row_vals[cbase + p * 2] = v0;
                            row_vals[cbase + p * 2 + 1] = v1;
                            let a0 = v0.abs();
                            let a1 = v1.abs();
                            if a0 > rmax { rmax = a0; }
                            if a1 > rmax { rmax = a1; }
                        }
                    }
                    let row_sc = if rmax > 0.0 { rmax / 126.0 } else { 0.0 };
                    scc[r_local * 4..(r_local + 1) * 4].copy_from_slice(&row_sc.to_le_bytes());
                    let dq_row = &mut qc[r_local * qrow_bytes..(r_local + 1) * qrow_bytes];
                    let ds_row = &mut subc[r_local * srow_bytes..(r_local + 1) * srow_bytes];

                    for g in 0..groups_per_row {
                        let gbase = g * GROUP_SIZE;
                        let mut gmax = 0.0f32;
                        for i in 0..GROUP_SIZE {
                            let a = row_vals[gbase + i].abs();
                            if a > gmax { gmax = a; }
                        }
                        let best_ss: i32 = if row_sc <= 0.0 || gmax <= 0.0 {
                            0
                        } else {
                            let init_ss = ((gmax / (7.0 * row_sc)).ceil() as i32).clamp(1, 18);
                            let lo = (init_ss - 1).max(1);
                            let hi = (init_ss + 1).min(18);
                            let mut best = init_ss;
                            let mut best_err = f64::INFINITY;
                            for cand in lo..=hi {
                                let gsc = row_sc * (cand as f32);
                                let inv_gsc = 1.0 / gsc;
                                let mut e = 0.0f64;
                                for i in 0..GROUP_SIZE {
                                    let v = row_vals[gbase + i];
                                    let q = (v * inv_gsc).round().clamp(-7.0, 7.0);
                                    let diff = (v - q * gsc) as f64;
                                    e += diff * diff;
                                }
                                if e < best_err { best_err = e; best = cand; }
                            }
                            best
                        };
                        ds_row[g] = best_ss as u8;
                        let gsc = row_sc * (best_ss as f32);
                        let inv_gsc = if gsc > 0.0 { 1.0 / gsc } else { 0.0 };
                        let qbase = g * (GROUP_SIZE / 2);
                        for p in 0..(GROUP_SIZE / 2) {
                            let c0 = gbase + p * 2;
                            let c1 = c0 + 1;
                            let v0 = row_vals[c0];
                            let v1 = row_vals[c1];
                            let q0 = (v0 * inv_gsc).round().clamp(-7.0, 7.0) as i32;
                            let q1 = (v1 * inv_gsc).round().clamp(-7.0, 7.0) as i32;
                            dq_row[qbase + p] = (((q0 + 8) as u8) & 0x0F) | ((((q1 + 8) as u8) & 0x0F) << 4);

                            let orig0 = (v0 * smooth_inv_ref[c0]) as f64;
                            let orig1 = (v1 * smooth_inv_ref[c1]) as f64;
                            let rec0 = ((q0 as f32) * gsc * smooth_inv_ref[c0]) as f64;
                            let rec1 = ((q1 as f32) * gsc * smooth_inv_ref[c1]) as f64;
                            dot += orig0 * rec0 + orig1 * rec1;
                            norm_orig += orig0 * orig0 + orig1 * orig1;
                            norm_quant += rec0 * rec0 + rec1 * rec1;
                            let d0 = orig0 - rec0;
                            let d1 = orig1 - rec1;
                            err_sq += d0 * d0 + d1 * d1;
                        }
                    }
                }
                *stat_slot = (dot, norm_orig, norm_quant, err_sq);
            });
        }
    });

    let (dot, norm_orig, norm_quant, err_sq) = partial_stats.into_iter().fold((0.0, 0.0, 0.0, 0.0), |a, b| {
        (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3)
    });
    let cosine = if norm_orig > 0.0 && norm_quant > 0.0 {
        dot / (norm_orig.sqrt() * norm_quant.sqrt())
    } else {
        1.0
    };
    let sqnr_db = if err_sq > 0.0 && norm_orig > 0.0 {
        10.0 * (norm_orig / err_sq).log10()
    } else {
        99.9
    };

    QuantMetrics {
        cosine,
        sqnr_db,
        out_bytes: out_qdata.len() + out_sub_scales.len() + out_scales.len() + out_smooth.len(),
    }
}

/// Repacks legacy `Q8_0 (0=1)` (group-32 f16 scales) into SmoothQuant `Q8_SQ (0=6)`
/// (per-channel f32 scale + smooth_inv_s[K]) so sensitive first/last DiT blocks
/// automatically run on W8A8-INT8 16x16x32 Tensor Core / SIMT pipelines.
fn repack_q8_0_to_q8_sq(
    src_q: &[u8],
    src_scales: &[u8],
    n: usize,
    k: usize,
    act_max: Option<&[f32]>,
    alpha: f32,
    shared: Option<&(Vec<f32>, Vec<f32>)>,
    out_qdata: &mut Vec<u8>,
    out_scales: &mut Vec<u8>,
    out_smooth: &mut Vec<u8>,
) -> QuantMetrics {
    let groups_per_row = k / GROUP_SIZE;
    let mut smooth_s = vec![1.0f32; k];
    let mut smooth_inv_s = vec![1.0f32; k];
    if let Some((ss, inv)) = shared {
        assert_eq!(ss.len(), k, "shared smooth_s length mismatch");
        assert_eq!(inv.len(), k, "shared smooth_inv_s length mismatch");
        smooth_s.copy_from_slice(ss);
        smooth_inv_s.copy_from_slice(inv);
    } else if let Some(amax) = act_max {
        if amax.len() == k && alpha.is_finite() && alpha > 0.0 {
            let mut w_col_max = vec![0.0f32; k];
            for row in 0..n {
                let q_row = &src_q[row * k..(row + 1) * k];
                let sc_row = &src_scales[row * groups_per_row * 2..(row + 1) * groups_per_row * 2];
                for g in 0..groups_per_row {
                    let sc = f16::from_le_bytes([sc_row[g * 2], sc_row[g * 2 + 1]]).to_f32();
                    let cbase = g * GROUP_SIZE;
                    for i in 0..GROUP_SIZE {
                        let a = ((q_row[cbase + i] as i8) as f32 * sc).abs();
                        if a.is_finite() && a > w_col_max[cbase + i] {
                            w_col_max[cbase + i] = a;
                        }
                    }
                }
            }
            let (ss, inv) = finalize_smooth_from_max(&w_col_max, Some(amax), alpha);
            smooth_s = ss;
            smooth_inv_s = inv;
        }
    }

    out_qdata.clear();
    out_qdata.resize(n * k, 0);
    out_scales.clear();
    out_scales.resize(n * 4, 0);
    out_smooth.clear();
    out_smooth.reserve(k * 4);
    for &inv in &smooth_inv_s {
        out_smooth.extend_from_slice(&inv.to_le_bytes());
    }

    let num_threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(8).min(n.max(1));
    let rows_per_chunk = (n + num_threads - 1) / num_threads;
    let mut partial_stats = vec![(0.0f64, 0.0f64, 0.0f64, 0.0f64); num_threads];

    std::thread::scope(|s| {
        let q_chunks = out_qdata.chunks_mut(rows_per_chunk * k);
        let sc_chunks = out_scales.chunks_mut(rows_per_chunk * 4);
        let smooth_s_ref = &smooth_s;
        let smooth_inv_ref = &smooth_inv_s;
        for (t_idx, ((qc, scc), stat_slot)) in q_chunks.zip(sc_chunks).zip(partial_stats.iter_mut()).enumerate() {
            let row_start = t_idx * rows_per_chunk;
            s.spawn(move || {
                let chunk_rows = qc.len() / k;
                let mut row_vals = vec![0.0f32; k];
                let mut dot = 0.0f64;
                let mut norm_orig = 0.0f64;
                let mut norm_quant = 0.0f64;
                let mut err_sq = 0.0f64;
                for r_local in 0..chunk_rows {
                    let row = row_start + r_local;
                    let q_in = &src_q[row * k..(row + 1) * k];
                    let sc_in = &src_scales[row * groups_per_row * 2..(row + 1) * groups_per_row * 2];
                    let mut rmax = 0.0f32;
                    for g in 0..groups_per_row {
                        let gsc = f16::from_le_bytes([sc_in[g * 2], sc_in[g * 2 + 1]]).to_f32();
                        let cbase = g * GROUP_SIZE;
                        for i in 0..GROUP_SIZE {
                            let orig = (q_in[cbase + i] as i8) as f32 * gsc;
                            let v = orig * smooth_s_ref[cbase + i];
                            row_vals[cbase + i] = v;
                            let a = v.abs();
                            if a > rmax {
                                rmax = a;
                            }
                        }
                    }
                    let sc = if rmax > 0.0 { rmax / 127.0 } else { 0.0 };
                    let inv_sc = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                    scc[r_local * 4..(r_local + 1) * 4].copy_from_slice(&sc.to_le_bytes());
                    let dq_row = &mut qc[r_local * k..(r_local + 1) * k];
                    for c in 0..k {
                        let q = (row_vals[c] * inv_sc).round().clamp(-127.0, 127.0) as i8;
                        dq_row[c] = q as u8;
                        let orig = (row_vals[c] * smooth_inv_ref[c]) as f64;
                        let rec = ((q as f32) * sc * smooth_inv_ref[c]) as f64;
                        dot += orig * rec;
                        norm_orig += orig * orig;
                        norm_quant += rec * rec;
                        let d = orig - rec;
                        err_sq += d * d;
                    }
                }
                *stat_slot = (dot, norm_orig, norm_quant, err_sq);
            });
        }
    });

    let (dot, norm_orig, norm_quant, err_sq) = partial_stats.into_iter().fold((0.0, 0.0, 0.0, 0.0), |a, b| {
        (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3)
    });
    let cosine = if norm_orig > 0.0 && norm_quant > 0.0 {
        dot / (norm_orig.sqrt() * norm_quant.sqrt())
    } else {
        1.0
    };
    let sqnr_db = if err_sq > 0.0 && norm_orig > 0.0 {
        10.0 * (norm_orig / err_sq).log10()
    } else {
        99.9
    };

    QuantMetrics {
        cosine,
        sqnr_db,
        out_bytes: out_qdata.len() + out_scales.len() + out_smooth.len(),
    }
}

/// Re-smooths an existing `Q4_SQ (0=5)` tensor onto a shared `(smooth_s, smooth_inv_s)`
/// so sibling QKV or Gate/Up projections share an identical `ActQuantCache::smooth_hash`.
fn resmooth_q4_sq(
    src_q: &[u8],
    src_sub: &[u8],
    src_row_sc: &[u8],
    src_inv_s: &[u8],
    n: usize,
    k: usize,
    smooth_s: &[f32],
    smooth_inv_s: &[f32],
    out_qdata: &mut Vec<u8>,
    out_sub_scales: &mut Vec<u8>,
    out_scales: &mut Vec<u8>,
    out_smooth: &mut Vec<u8>,
) -> QuantMetrics {
    let groups_per_row = k / GROUP_SIZE;
    let mut old_inv_s = vec![1.0f32; k];
    for c in 0..k {
        old_inv_s[c] = f32::from_le_bytes([
            src_inv_s[c * 4],
            src_inv_s[c * 4 + 1],
            src_inv_s[c * 4 + 2],
            src_inv_s[c * 4 + 3],
        ]);
    }
    let mut ratio = vec![1.0f32; k];
    for c in 0..k {
        ratio[c] = old_inv_s[c] * smooth_s[c];
    }

    out_qdata.clear();
    out_qdata.resize(n * (k / 2), 0);
    out_sub_scales.clear();
    out_sub_scales.resize(n * groups_per_row, 0);
    out_scales.clear();
    out_scales.resize(n * 4, 0);
    out_smooth.clear();
    out_smooth.reserve(k * 4);
    for &inv in smooth_inv_s {
        out_smooth.extend_from_slice(&inv.to_le_bytes());
    }

    let num_threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(8).min(n.max(1));
    let rows_per_chunk = (n + num_threads - 1) / num_threads;
    let qrow_bytes = k / 2;
    let srow_bytes = groups_per_row;
    let mut partial_stats = vec![(0.0f64, 0.0f64, 0.0f64, 0.0f64); num_threads];

    std::thread::scope(|s| {
        let q_chunks = out_qdata.chunks_mut(rows_per_chunk * qrow_bytes);
        let sub_chunks = out_sub_scales.chunks_mut(rows_per_chunk * srow_bytes);
        let sc_chunks = out_scales.chunks_mut(rows_per_chunk * 4);
        let ratio_ref = &ratio;
        let smooth_inv_ref = smooth_inv_s;
        for (t_idx, (((qc, subc), scc), stat_slot)) in q_chunks.zip(sub_chunks).zip(sc_chunks).zip(partial_stats.iter_mut()).enumerate() {
            let row_start = t_idx * rows_per_chunk;
            s.spawn(move || {
                let chunk_rows = qc.len() / qrow_bytes;
                let mut row_vals = vec![0.0f32; k];
                let mut dot = 0.0f64;
                let mut norm_orig = 0.0f64;
                let mut norm_quant = 0.0f64;
                let mut err_sq = 0.0f64;

                for r_local in 0..chunk_rows {
                    let row = row_start + r_local;
                    let q_in = &src_q[row * qrow_bytes..(row + 1) * qrow_bytes];
                    let sub_in = &src_sub[row * srow_bytes..(row + 1) * srow_bytes];
                    let old_row_sc = f32::from_le_bytes([
                        src_row_sc[row * 4],
                        src_row_sc[row * 4 + 1],
                        src_row_sc[row * 4 + 2],
                        src_row_sc[row * 4 + 3],
                    ]);
                    let mut rmax = 0.0f32;
                    for g in 0..groups_per_row {
                        let gsc = old_row_sc * (sub_in[g] as f32);
                        let cbase = g * GROUP_SIZE;
                        let qbase = g * (GROUP_SIZE / 2);
                        for p in 0..(GROUP_SIZE / 2) {
                            let pk = q_in[qbase + p];
                            let q0 = ((pk & 0x0F) as i32) - 8;
                            let q1 = (((pk >> 4) & 0x0F) as i32) - 8;
                            let v0 = (q0 as f32) * gsc * ratio_ref[cbase + p * 2];
                            let v1 = (q1 as f32) * gsc * ratio_ref[cbase + p * 2 + 1];
                            row_vals[cbase + p * 2] = v0;
                            row_vals[cbase + p * 2 + 1] = v1;
                            if v0.abs() > rmax { rmax = v0.abs(); }
                            if v1.abs() > rmax { rmax = v1.abs(); }
                        }
                    }
                    let row_sc = if rmax > 0.0 { rmax / 126.0 } else { 0.0 };
                    scc[r_local * 4..(r_local + 1) * 4].copy_from_slice(&row_sc.to_le_bytes());
                    let dq_row = &mut qc[r_local * qrow_bytes..(r_local + 1) * qrow_bytes];
                    let ds_row = &mut subc[r_local * srow_bytes..(r_local + 1) * srow_bytes];

                    for g in 0..groups_per_row {
                        let gbase = g * GROUP_SIZE;
                        let mut gmax = 0.0f32;
                        for i in 0..GROUP_SIZE {
                            let a = row_vals[gbase + i].abs();
                            if a > gmax { gmax = a; }
                        }
                        let best_ss: i32 = if row_sc <= 0.0 || gmax <= 0.0 {
                            0
                        } else {
                            let init_ss = ((gmax / (7.0 * row_sc)).ceil() as i32).clamp(1, 18);
                            let lo = (init_ss - 1).max(1);
                            let hi = (init_ss + 1).min(18);
                            let mut best = init_ss;
                            let mut best_err = f64::INFINITY;
                            for cand in lo..=hi {
                                let gsc = row_sc * (cand as f32);
                                let inv_gsc = 1.0 / gsc;
                                let mut err = 0.0f64;
                                for i in 0..GROUP_SIZE {
                                    let v = row_vals[gbase + i];
                                    let q = (v * inv_gsc).round().clamp(-7.0, 7.0);
                                    // Optimize MSE in smoothed space (consistent with quantize_q4_sq & repack_q4_1_to_q4_sq)
                                    let d = (v - q * gsc) as f64;
                                    err += d * d;
                                }
                                if err < best_err {
                                    best_err = err;
                                    best = cand;
                                }
                            }
                            best
                        };
                        ds_row[g] = best_ss as u8;
                        let gsc = row_sc * (best_ss as f32);
                        let inv_gsc = if gsc > 0.0 { 1.0 / gsc } else { 0.0 };
                        let qbase = g * (GROUP_SIZE / 2);
                        for p in 0..(GROUP_SIZE / 2) {
                            let c0 = gbase + p * 2;
                            let c1 = c0 + 1;
                            let v0 = row_vals[c0];
                            let v1 = row_vals[c1];
                            let q0 = (v0 * inv_gsc).round().clamp(-7.0, 7.0) as i32;
                            let q1 = (v1 * inv_gsc).round().clamp(-7.0, 7.0) as i32;
                            dq_row[qbase + p] = (((q0 + 8) as u8) & 0x0F) | ((((q1 + 8) as u8) & 0x0F) << 4);
                            let orig0 = (v0 * smooth_inv_ref[c0]) as f64;
                            let orig1 = (v1 * smooth_inv_ref[c1]) as f64;
                            let rec0 = ((q0 as f32) * gsc * smooth_inv_ref[c0]) as f64;
                            let rec1 = ((q1 as f32) * gsc * smooth_inv_ref[c1]) as f64;
                            dot += orig0 * rec0 + orig1 * rec1;
                            norm_orig += orig0 * orig0 + orig1 * orig1;
                            norm_quant += rec0 * rec0 + rec1 * rec1;
                            let d0 = orig0 - rec0;
                            let d1 = orig1 - rec1;
                            err_sq += d0 * d0 + d1 * d1;
                        }
                    }
                }
                *stat_slot = (dot, norm_orig, norm_quant, err_sq);
            });
        }
    });

    let (dot, norm_orig, norm_quant, err_sq) = partial_stats.into_iter().fold((0.0, 0.0, 0.0, 0.0), |a, b| {
        (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3)
    });
    let cosine = if norm_orig > 0.0 && norm_quant > 0.0 {
        dot / (norm_orig.sqrt() * norm_quant.sqrt())
    } else {
        1.0
    };
    let sqnr_db = if err_sq > 0.0 && norm_orig > 0.0 {
        10.0 * (norm_orig / err_sq).log10()
    } else {
        99.9
    };

    QuantMetrics {
        cosine,
        sqnr_db,
        out_bytes: out_qdata.len() + out_sub_scales.len() + out_scales.len() + out_smooth.len(),
    }
}

/// Re-smooths an existing `Q8_SQ (0=6)` tensor onto a shared `(smooth_s, smooth_inv_s)`
/// so sensitive Q8_SQ blocks (b00, b01, b30, b31) also share an identical `smooth_hash`.
fn resmooth_q8_sq(
    src_q: &[u8],
    src_row_sc: &[u8],
    src_inv_s: &[u8],
    n: usize,
    k: usize,
    smooth_s: &[f32],
    smooth_inv_s: &[f32],
    out_qdata: &mut Vec<u8>,
    out_scales: &mut Vec<u8>,
    out_smooth: &mut Vec<u8>,
) -> QuantMetrics {
    let mut ratio = vec![1.0f32; k];
    for c in 0..k {
        let old_inv = f32::from_le_bytes([
            src_inv_s[c * 4],
            src_inv_s[c * 4 + 1],
            src_inv_s[c * 4 + 2],
            src_inv_s[c * 4 + 3],
        ]);
        ratio[c] = old_inv * smooth_s[c];
    }

    out_qdata.clear();
    out_qdata.resize(n * k, 0);
    out_scales.clear();
    out_scales.resize(n * 4, 0);
    out_smooth.clear();
    out_smooth.reserve(k * 4);
    for &inv in smooth_inv_s {
        out_smooth.extend_from_slice(&inv.to_le_bytes());
    }

    let num_threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(8).min(n.max(1));
    let rows_per_chunk = (n + num_threads - 1) / num_threads;
    let mut partial_stats = vec![(0.0f64, 0.0f64, 0.0f64, 0.0f64); num_threads];

    std::thread::scope(|s| {
        let q_chunks = out_qdata.chunks_mut(rows_per_chunk * k);
        let sc_chunks = out_scales.chunks_mut(rows_per_chunk * 4);
        let ratio_ref = &ratio;
        let smooth_inv_ref = smooth_inv_s;
        for (t_idx, ((qc, scc), stat_slot)) in q_chunks.zip(sc_chunks).zip(partial_stats.iter_mut()).enumerate() {
            let row_start = t_idx * rows_per_chunk;
            s.spawn(move || {
                let chunk_rows = qc.len() / k;
                let mut row_vals = vec![0.0f32; k];
                let mut dot = 0.0f64;
                let mut norm_orig = 0.0f64;
                let mut norm_quant = 0.0f64;
                let mut err_sq = 0.0f64;
                for r_local in 0..chunk_rows {
                    let row = row_start + r_local;
                    let q_in = &src_q[row * k..(row + 1) * k];
                    let old_row_sc = f32::from_le_bytes([
                        src_row_sc[row * 4],
                        src_row_sc[row * 4 + 1],
                        src_row_sc[row * 4 + 2],
                        src_row_sc[row * 4 + 3],
                    ]);
                    let mut rmax = 0.0f32;
                    for c in 0..k {
                        let v = (q_in[c] as i8) as f32 * old_row_sc * ratio_ref[c];
                        row_vals[c] = v;
                        let a = v.abs();
                        if a > rmax {
                            rmax = a;
                        }
                    }
                    let sc = if rmax > 0.0 { rmax / 127.0 } else { 0.0 };
                    let inv_sc = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                    scc[r_local * 4..(r_local + 1) * 4].copy_from_slice(&sc.to_le_bytes());
                    let dq_row = &mut qc[r_local * k..(r_local + 1) * k];
                    for c in 0..k {
                        let q = (row_vals[c] * inv_sc).round().clamp(-127.0, 127.0) as i8;
                        dq_row[c] = q as u8;
                        let orig = (row_vals[c] * smooth_inv_ref[c]) as f64;
                        let rec = ((q as f32) * sc * smooth_inv_ref[c]) as f64;
                        dot += orig * rec;
                        norm_orig += orig * orig;
                        norm_quant += rec * rec;
                        let d = orig - rec;
                        err_sq += d * d;
                    }
                }
                *stat_slot = (dot, norm_orig, norm_quant, err_sq);
            });
        }
    });

    let (dot, norm_orig, norm_quant, err_sq) = partial_stats.into_iter().fold((0.0, 0.0, 0.0, 0.0), |a, b| {
        (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3)
    });
    let cosine = if norm_orig > 0.0 && norm_quant > 0.0 {
        dot / (norm_orig.sqrt() * norm_quant.sqrt())
    } else {
        1.0
    };
    let sqnr_db = if err_sq > 0.0 && norm_orig > 0.0 {
        10.0 * (norm_orig / err_sq).log10()
    } else {
        99.9
    };

    QuantMetrics {
        cosine,
        sqnr_db,
        out_bytes: out_qdata.len() + out_scales.len() + out_smooth.len(),
    }
}

/// Pass 1 for `--shared-smooth`: streams `.param`/`.bin` to compute joint per-channel
/// `(smooth_s, smooth_inv_s)` for each sibling group (QKV / Gate+Up) so every projection
/// sharing an input activation produces an identical `ActQuantCache::smooth_hash`.
fn compute_shared_smooth_groups(
    param_lines: &[String],
    in_bin: &Path,
    lora: Option<&SafeTensorsLora>,
    calib: Option<&HashMap<String, Vec<f32>>>,
    smooth_alpha: f32,
) -> Result<HashMap<String, (Vec<f32>, Vec<f32>)>, Box<dyn std::error::Error>> {
    let in_bin_size = fs::metadata(in_bin)?.len();
    let mut bin_reader = BufReader::with_capacity(8 * 1024 * 1024, File::open(in_bin)?);
    let mut group_w_max: HashMap<String, Vec<f32>> = HashMap::new();
    let mut group_a_max: HashMap<String, Vec<f32>> = HashMap::new();
    let mut raw_buf = Vec::new();
    let mut skip_buf = vec![0u8; 4 * 1024 * 1024];
    let mut bytes_read: u64 = 0;
    let mut calib_matched: usize = 0;

    let skip_exact = |reader: &mut BufReader<File>, mut rem: usize, scratch: &mut [u8], counter: &mut u64| -> std::io::Result<()> {
        *counter += rem as u64;
        while rem > 0 {
            let n = rem.min(scratch.len());
            reader.read_exact(&mut scratch[..n])?;
            rem -= n;
        }
        Ok(())
    };

    for line in &param_lines[2..] {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        let layer_type = tokens[0];
        let layer_name = tokens[1];
        let gkey = shared_smooth_group_key(layer_name);

        match layer_type {
            "Gemm" => {
                let trans_b = parse_kv_i64(&tokens, "3=").unwrap_or(0);
                let const_b = parse_kv_i64(&tokens, "5=").unwrap_or(0);
                let const_c = parse_kv_i64(&tokens, "6=").unwrap_or(0);
                let const_m = parse_kv_usize(&tokens, "7=").unwrap_or(0);
                let n = parse_kv_usize(&tokens, "8=").unwrap_or(0);
                let k = parse_kv_usize(&tokens, "9=").unwrap_or(0);
                let broadcast_c = parse_kv_i64(&tokens, "10=").unwrap_or(0);
                if const_b == 1 && trans_b == 1 && n > 0 && k > 0 {
                    let (tag, payload_bytes) = read_ncnn_tagged_weight_size(&mut bin_reader, n * k)?;
                    bytes_read += 4;
                    if let (Some(ref key), true) = (&gkey, tag == NCNN_TAG_BF16) {
                        raw_buf.resize(payload_bytes, 0);
                        bin_reader.read_exact(&mut raw_buf)?;
                        bytes_read += payload_bytes as u64;
                        if let Some(l) = lora {
                            let _ = l.fuse_into_bf16(layer_name, &mut raw_buf, n, k)?;
                        }
                        let wmax = group_w_max.entry(key.clone()).or_insert_with(|| vec![0.0f32; k]);
                        if wmax.len() != k {
                            return Err(format!("shared smooth group '{key}' K mismatch: expected {}, got {k} on {layer_name}", wmax.len()).into());
                        }
                        for row in 0..n {
                            let base = row * k;
                            for c in 0..k {
                                let idx = (base + c) * 2;
                                let a = bf16_to_f32(u16::from_le_bytes([raw_buf[idx], raw_buf[idx + 1]])).abs();
                                if a.is_finite() && a > wmax[c] { wmax[c] = a; }
                            }
                        }
                        if let Some(am) = calib.and_then(|m| m.get(layer_name)) {
                            if am.len() == k {
                                calib_matched += 1;
                                let g_am = group_a_max.entry(key.clone()).or_insert_with(|| vec![0.0f32; k]);
                                if g_am.len() != k {
                                    return Err(format!("shared smooth group '{key}' calib K mismatch: expected {}, got {k} on {layer_name}", g_am.len()).into());
                                }
                                for (dst, &src) in g_am.iter_mut().zip(am.iter()) {
                                    if src.is_finite() && src > *dst { *dst = src; }
                                }
                            }
                        }
                    } else {
                        skip_exact(&mut bin_reader, payload_bytes, &mut skip_buf, &mut bytes_read)?;
                    }
                    if const_c == 1 && broadcast_c >= 0 {
                        let c_elems = match broadcast_c {
                            0 => 1,
                            1 | 2 => const_m.max(1),
                            3 => n * const_m.max(1),
                            4 => n,
                            _ => n,
                        };
                        let (_, cpayload) = read_ncnn_tagged_weight_size(&mut bin_reader, c_elems)?;
                        bytes_read += 4;
                        skip_exact(&mut bin_reader, cpayload, &mut skip_buf, &mut bytes_read)?;
                    }
                }
            }
            "QuantGemm" => {
                let qtype = parse_kv_usize(&tokens, "0=").unwrap_or(0);
                let n = parse_kv_usize(&tokens, "1=").unwrap_or(0);
                let k = parse_kv_usize(&tokens, "2=").unwrap_or(0);
                let g = parse_kv_usize(&tokens, "3=").unwrap_or(GROUP_SIZE);
                let groups_per_row = k / g.max(1);
                let payload = match qtype {
                    1 => n * k + n * groups_per_row * 2,
                    3 => n * (k / 2) + n * groups_per_row * 4,
                    4 => n * (k / 4) + n * groups_per_row * 4,
                    5 => n * (k / 2) + n * groups_per_row + n * 4 + k * 4,
                    6 => n * k + n * 4 + k * 4,
                    other => return Err(format!("unsupported QuantGemm qtype {other} in {layer_name}").into()),
                };
                if let Some(ref key) = gkey {
                    raw_buf.resize(payload, 0);
                    bin_reader.read_exact(&mut raw_buf)?;
                    bytes_read += payload as u64;
                    let wmax = group_w_max.entry(key.clone()).or_insert_with(|| vec![0.0f32; k]);
                    if wmax.len() != k {
                        return Err(format!("shared smooth group '{key}' K mismatch: expected {}, got {k} on {layer_name}", wmax.len()).into());
                    }
                    if g == GROUP_SIZE {
                        match qtype {
                            1 => {
                                let q_part = &raw_buf[..n * k];
                                let s_part = &raw_buf[n * k..];
                                for row in 0..n {
                                    let q_row = &q_part[row * k..(row + 1) * k];
                                    let sc_row = &s_part[row * groups_per_row * 2..(row + 1) * groups_per_row * 2];
                                    for gr in 0..groups_per_row {
                                        let sc = f16::from_le_bytes([sc_row[gr * 2], sc_row[gr * 2 + 1]]).to_f32();
                                        let cbase = gr * GROUP_SIZE;
                                        for i in 0..GROUP_SIZE {
                                            let a = ((q_row[cbase + i] as i8) as f32 * sc).abs();
                                            if a.is_finite() && a > wmax[cbase + i] { wmax[cbase + i] = a; }
                                        }
                                    }
                                }
                            }
                            3 => {
                                let q_part = &raw_buf[..n * (k / 2)];
                                let sm_part = &raw_buf[n * (k / 2)..];
                                for row in 0..n {
                                    let q_row = &q_part[row * (k / 2)..(row + 1) * (k / 2)];
                                    let sm_row = &sm_part[row * groups_per_row * 4..(row + 1) * groups_per_row * 4];
                                    for gr in 0..groups_per_row {
                                        let sc = f16::from_le_bytes([sm_row[gr * 4], sm_row[gr * 4 + 1]]).to_f32();
                                        let mn = f16::from_le_bytes([sm_row[gr * 4 + 2], sm_row[gr * 4 + 3]]).to_f32();
                                        let cbase = gr * GROUP_SIZE;
                                        let qbase = gr * (GROUP_SIZE / 2);
                                        for p in 0..(GROUP_SIZE / 2) {
                                            let pk = q_row[qbase + p];
                                            let a0 = ((pk & 0x0F) as f32 * sc + mn).abs();
                                            let a1 = (((pk >> 4) & 0x0F) as f32 * sc + mn).abs();
                                            if a0.is_finite() && a0 > wmax[cbase + p * 2] { wmax[cbase + p * 2] = a0; }
                                            if a1.is_finite() && a1 > wmax[cbase + p * 2 + 1] { wmax[cbase + p * 2 + 1] = a1; }
                                        }
                                    }
                                }
                            }
                            5 => {
                                let q_end = n * (k / 2);
                                let sub_end = q_end + n * groups_per_row;
                                let rsc_end = sub_end + n * 4;
                                let q_part = &raw_buf[..q_end];
                                let sub_part = &raw_buf[q_end..sub_end];
                                let rsc_part = &raw_buf[sub_end..rsc_end];
                                let inv_part = &raw_buf[rsc_end..];
                                let mut old_inv = vec![1.0f32; k];
                                for c in 0..k {
                                    old_inv[c] = f32::from_le_bytes([inv_part[c * 4], inv_part[c * 4 + 1], inv_part[c * 4 + 2], inv_part[c * 4 + 3]]);
                                }
                                for row in 0..n {
                                    let q_row = &q_part[row * (k / 2)..(row + 1) * (k / 2)];
                                    let sub_row = &sub_part[row * groups_per_row..(row + 1) * groups_per_row];
                                    let rsc = f32::from_le_bytes([rsc_part[row * 4], rsc_part[row * 4 + 1], rsc_part[row * 4 + 2], rsc_part[row * 4 + 3]]);
                                    for gr in 0..groups_per_row {
                                        let gsc = rsc * (sub_row[gr] as f32);
                                        let cbase = gr * GROUP_SIZE;
                                        let qbase = gr * (GROUP_SIZE / 2);
                                        for p in 0..(GROUP_SIZE / 2) {
                                            let pk = q_row[qbase + p];
                                            let q0 = ((pk & 0x0F) as i32) - 8;
                                            let q1 = (((pk >> 4) & 0x0F) as i32) - 8;
                                            let a0 = ((q0 as f32) * gsc * old_inv[cbase + p * 2]).abs();
                                            let a1 = ((q1 as f32) * gsc * old_inv[cbase + p * 2 + 1]).abs();
                                            if a0.is_finite() && a0 > wmax[cbase + p * 2] { wmax[cbase + p * 2] = a0; }
                                            if a1.is_finite() && a1 > wmax[cbase + p * 2 + 1] { wmax[cbase + p * 2 + 1] = a1; }
                                        }
                                    }
                                }
                            }
                            6 => {
                                let q_end = n * k;
                                let rsc_end = q_end + n * 4;
                                let q_part = &raw_buf[..q_end];
                                let rsc_part = &raw_buf[q_end..rsc_end];
                                let inv_part = &raw_buf[rsc_end..];
                                let mut old_inv = vec![1.0f32; k];
                                for c in 0..k {
                                    old_inv[c] = f32::from_le_bytes([inv_part[c * 4], inv_part[c * 4 + 1], inv_part[c * 4 + 2], inv_part[c * 4 + 3]]);
                                }
                                for row in 0..n {
                                    let q_row = &q_part[row * k..(row + 1) * k];
                                    let rsc = f32::from_le_bytes([rsc_part[row * 4], rsc_part[row * 4 + 1], rsc_part[row * 4 + 2], rsc_part[row * 4 + 3]]);
                                    for c in 0..k {
                                        let a = ((q_row[c] as i8) as f32 * rsc * old_inv[c]).abs();
                                        if a.is_finite() && a > wmax[c] { wmax[c] = a; }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    if let Some(am) = calib.and_then(|m| m.get(layer_name)) {
                        if am.len() == k {
                            calib_matched += 1;
                            let g_am = group_a_max.entry(key.clone()).or_insert_with(|| vec![0.0f32; k]);
                            if g_am.len() != k {
                                return Err(format!("shared smooth group '{key}' calib K mismatch: expected {}, got {k} on {layer_name}", g_am.len()).into());
                            }
                            for (dst, &src) in g_am.iter_mut().zip(am.iter()) {
                                if src.is_finite() && src > *dst { *dst = src; }
                            }
                        }
                    }
                } else {
                    skip_exact(&mut bin_reader, payload, &mut skip_buf, &mut bytes_read)?;
                }
            }
            "RMSNorm" => {
                let affine = parse_kv_i64(&tokens, "2=").unwrap_or(1);
                if affine != 0 {
                    let affine_size = parse_kv_usize(&tokens, "0=").unwrap_or(0);
                    skip_exact(&mut bin_reader, affine_size * 4, &mut skip_buf, &mut bytes_read)?;
                }
            }
            "LayerNorm" => {
                let affine = parse_kv_i64(&tokens, "2=").unwrap_or(1);
                if affine != 0 {
                    let affine_size = parse_kv_usize(&tokens, "0=").unwrap_or(0);
                    skip_exact(&mut bin_reader, affine_size * 8, &mut skip_buf, &mut bytes_read)?;
                }
            }
            "Embed" => {
                let weight_data_size = parse_kv_usize(&tokens, "3=").unwrap_or(0);
                let bias_term = parse_kv_i64(&tokens, "2=").unwrap_or(0);
                let num_output = parse_kv_usize(&tokens, "0=").unwrap_or(0);
                let (_, payload_bytes) = read_ncnn_tagged_weight_size(&mut bin_reader, weight_data_size)?;
                bytes_read += 4;
                skip_exact(&mut bin_reader, payload_bytes, &mut skip_buf, &mut bytes_read)?;
                if bias_term != 0 {
                    skip_exact(&mut bin_reader, num_output * 4, &mut skip_buf, &mut bytes_read)?;
                }
            }
            _ => {}
        }
    }

    if bytes_read != in_bin_size {
        return Err(format!(
            "Pass 1 byte-alignment mismatch for {}: read {} bytes, file size is {} bytes",
            in_bin.display(),
            bytes_read,
            in_bin_size
        )
        .into());
    }
    if calib.is_some() && calib_matched == 0 {
        return Err(format!(
            "calibration file matched 0 layers in {} — check that the calib file matches this model",
            in_bin.display()
        )
        .into());
    }

    let mut result = HashMap::with_capacity(group_w_max.len());
    for (key, wmax) in group_w_max {
        let amax = group_a_max.get(&key).map(|v| v.as_slice());
        // If calibration was supplied, leave uncalibrated groups untouched instead of
        // overwriting existing SmoothQuant vectors with 1.0.
        if calib.is_some() && amax.is_none() {
            continue;
        }
        result.insert(key, finalize_smooth_from_max(&wmax, amax, smooth_alpha));
    }
    println!(
        "[SharedSmooth] Computed {} joint SmoothQuant groups (QKV + FFN Gate/Up, calib_matched={})",
        result.len(),
        calib_matched
    );
    Ok(result)
}

fn copy_exact_stream<R: Read, W: Write>(reader: &mut R, writer: &mut W, mut remaining: usize) -> std::io::Result<()> {
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    while remaining > 0 {
        let to_read = remaining.min(buf.len());
        reader.read_exact(&mut buf[..to_read])?;
        writer.write_all(&buf[..to_read])?;
        remaining -= to_read;
    }
    Ok(())
}

fn read_ncnn_tagged_weight_size<R: Read>(reader: &mut R, elem_count: usize) -> std::io::Result<(u32, usize)> {
    let mut tag_bytes = [0u8; 4];
    reader.read_exact(&mut tag_bytes)?;
    let tag = u32::from_le_bytes(tag_bytes);
    let bytes = match tag {
        NCNN_TAG_BF16 | NCNN_TAG_FP16 => elem_count * 2,
        NCNN_TAG_RAW_FP32 => elem_count * 4,
        other => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unsupported ncnn weight tag 0x{other:08X}"),
            ));
        }
    };
    Ok((tag, bytes))
}

fn convert_pair(
    in_param: &Path,
    in_bin: &Path,
    out_param: &Path,
    out_bin: &Path,
    mode: QuantMode,
    min_cosine: f64,
    lora: Option<&SafeTensorsLora>,
    calib: Option<&HashMap<String, Vec<f32>>>,
    smooth_alpha: f32,
    shared_smooth: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    let in_bin_size = fs::metadata(in_bin)?.len();
    let param_file = File::open(in_param)?;
    let param_lines: Vec<String> = BufReader::new(param_file).lines().collect::<Result<_, _>>()?;
    if param_lines.len() < 2 {
        return Err("invalid .ncnn.param file".into());
    }

    let shared_groups = if shared_smooth {
        Some(compute_shared_smooth_groups(&param_lines, in_bin, lora, calib, smooth_alpha)?)
    } else {
        None
    };

    if let Some(parent) = out_param.parent() {
        fs::create_dir_all(parent)?;
    }
    if let Some(parent) = out_bin.parent() {
        fs::create_dir_all(parent)?;
    }

    // Write to sibling temp files and rename atomically on success so in-place
    // conversion (`out == in`) never truncates the input file while reading it.
    struct TempFileGuard {
        path: PathBuf,
        armed: bool,
    }
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            if self.armed {
                let _ = fs::remove_file(&self.path);
            }
        }
    }
    let pid = std::process::id();
    let mut tmp_bin_os = out_bin.as_os_str().to_os_string();
    tmp_bin_os.push(format!(".tmp.{pid}"));
    let tmp_bin = PathBuf::from(tmp_bin_os);
    let mut tmp_param_os = out_param.as_os_str().to_os_string();
    tmp_param_os.push(format!(".tmp.{pid}"));
    let tmp_param = PathBuf::from(tmp_param_os);

    let mut tmp_bin_guard = TempFileGuard { path: tmp_bin.clone(), armed: true };
    let mut tmp_param_guard = TempFileGuard { path: tmp_param.clone(), armed: true };

    let mut bin_reader = BufReader::with_capacity(8 * 1024 * 1024, File::open(in_bin)?);
    let mut bin_writer = BufWriter::with_capacity(8 * 1024 * 1024, File::create(&tmp_bin)?);
    let mut out_param_lines = Vec::with_capacity(param_lines.len());
    out_param_lines.push(param_lines[0].clone());
    out_param_lines.push(param_lines[1].clone());

    let mut bytes_read: u64 = 0;
    let mut bytes_written: u64 = 0;
    let mut q8_count = 0usize;
    let mut q4_count = 0usize;
    let mut q2_count = 0usize;
    let mut bf16_fallback_count = 0usize;
    let mut lora_fused_count = 0usize;
    let mut worst_cosine = 1.0f64;
    let mut worst_sqnr = 99.9f64;
    let mut worst_layer = String::new();

    let mut raw_buf = Vec::new();
    let mut qdata_buf = Vec::new();
    let mut scales_buf = Vec::new();
    let mut sub_scales_buf = Vec::new();
    let mut smooth_buf = Vec::new();

    for line in &param_lines[2..] {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            out_param_lines.push(line.clone());
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        let layer_type = tokens[0];
        let layer_name = tokens[1];

        match layer_type {
            "Gemm" => {
                let trans_a = parse_kv_i64(&tokens, "2=").unwrap_or(0);
                let trans_b = parse_kv_i64(&tokens, "3=").unwrap_or(0);
                let const_a = parse_kv_i64(&tokens, "4=").unwrap_or(0);
                let const_b = parse_kv_i64(&tokens, "5=").unwrap_or(0);
                let const_c = parse_kv_i64(&tokens, "6=").unwrap_or(0);
                let const_m = parse_kv_usize(&tokens, "7=").unwrap_or(0);
                let n = parse_kv_usize(&tokens, "8=").unwrap_or(0);
                let k = parse_kv_usize(&tokens, "9=").unwrap_or(0);
                let broadcast_c = parse_kv_i64(&tokens, "10=").unwrap_or(0);
                let output_n1m = parse_kv_i64(&tokens, "11=").unwrap_or(0);
                let output_transpose = parse_kv_i64(&tokens, "14=").unwrap_or(0);
                let alpha = tokens
                    .iter()
                    .find_map(|t| t.strip_prefix("0=").and_then(|v| v.parse::<f32>().ok()))
                    .unwrap_or(1.0);

                if const_b == 1 && trans_b == 1 && n > 0 && k > 0 {
                    let elem_count = n * k;
                    let (tag, payload_bytes) = read_ncnn_tagged_weight_size(&mut bin_reader, elem_count)?;
                    bytes_read += 4 + payload_bytes as u64;
                    raw_buf.resize(payload_bytes, 0);
                    bin_reader.read_exact(&mut raw_buf)?;

                    if tag == NCNN_TAG_BF16 {
                        if let Some(l) = lora {
                            if l.fuse_into_bf16(layer_name, &mut raw_buf, n, k)? {
                                lora_fused_count += 1;
                            }
                        }
                    }

                    let gemm_eligible = (alpha - 1.0).abs() < 1e-6
                        && trans_a == 0
                        && const_a == 0
                        && output_n1m == 0
                        && output_transpose == 0;
                    let mut target_qtype = if tag == NCNN_TAG_BF16 && gemm_eligible {
                        decide_layer_qtype(mode, layer_name, n, k)
                    } else {
                        LayerQType::KeepBf16
                    };

                    // Optional bias C handling (ncnn Gemm: 10=constant_broadcast_type_C; -1 means no C tensor in bin)
                    let has_bias = const_c == 1 && broadcast_c >= 0;
                    let mut bias_tag: u32 = 0;
                    let mut bias_buf = Vec::new();
                    if has_bias {
                        let c_elems = match broadcast_c {
                            0 => 1,
                            1 | 2 => const_m.max(1),
                            3 => n * const_m.max(1),
                            4 => n,
                            _ => n,
                        };
                        let (ctag, cpayload) = read_ncnn_tagged_weight_size(&mut bin_reader, c_elems)?;
                        bias_tag = ctag;
                        bias_buf.resize(cpayload, 0);
                        bin_reader.read_exact(&mut bias_buf)?;
                        bytes_read += 4 + cpayload as u64;
                    }

                    if target_qtype != LayerQType::KeepBf16 && !has_bias {
                        let act_max = calib.and_then(|m| m.get(layer_name)).map(|v| v.as_slice());
                        let shared = shared_groups.as_ref()
                            .and_then(|g| shared_smooth_group_key(layer_name).and_then(|k| g.get(&k)));
                        let mut metrics = match target_qtype {
                            LayerQType::Q8_0 => quantize_q8_0(&raw_buf, n, k, &mut qdata_buf, &mut scales_buf),
                            LayerQType::Q4_1 => quantize_q4_1(&raw_buf, n, k, &mut qdata_buf, &mut scales_buf),
                            LayerQType::Q2_1 => quantize_q2_1(&raw_buf, n, k, &mut qdata_buf, &mut scales_buf),
                            LayerQType::Q8Sq => quantize_q8_sq(&raw_buf, n, k, act_max, smooth_alpha, shared, &mut qdata_buf, &mut scales_buf, &mut smooth_buf),
                            LayerQType::Q4Sq => quantize_q4_sq(&raw_buf, n, k, act_max, smooth_alpha, shared, &mut qdata_buf, &mut sub_scales_buf, &mut scales_buf, &mut smooth_buf),
                            LayerQType::KeepBf16 => unreachable!(),
                        };

                        // Automatic quality gate: upgrade outlier layers one tier up
                        if target_qtype == LayerQType::Q2_1 && metrics.cosine < min_cosine {
                            target_qtype = LayerQType::Q4_1;
                            metrics = quantize_q4_1(&raw_buf, n, k, &mut qdata_buf, &mut scales_buf);
                        }
                        if target_qtype == LayerQType::Q4_1 && mode != QuantMode::DynamicQ2 && metrics.cosine < min_cosine {
                            target_qtype = LayerQType::Q8_0;
                            metrics = quantize_q8_0(&raw_buf, n, k, &mut qdata_buf, &mut scales_buf);
                        }
                        if target_qtype == LayerQType::Q4Sq && mode == QuantMode::DynamicQ4Sq && metrics.cosine < min_cosine {
                            target_qtype = LayerQType::Q8Sq;
                            metrics = quantize_q8_sq(&raw_buf, n, k, act_max, smooth_alpha, shared, &mut qdata_buf, &mut scales_buf, &mut smooth_buf);
                        }

                        if metrics.cosine < worst_cosine {
                            worst_cosine = metrics.cosine;
                            worst_sqnr = metrics.sqnr_db;
                            worst_layer = layer_name.to_string();
                        }

                        match target_qtype {
                            LayerQType::Q8_0 | LayerQType::Q8Sq => q8_count += 1,
                            LayerQType::Q4_1 | LayerQType::Q4Sq => q4_count += 1,
                            LayerQType::Q2_1 => q2_count += 1,
                            LayerQType::KeepBf16 => {}
                        }

                        // Write raw quantized payloads (no 4-byte tag: loaded with ModelBin::load(len, 1))
                        bin_writer.write_all(&qdata_buf)?;
                        if target_qtype == LayerQType::Q4Sq {
                            bin_writer.write_all(&sub_scales_buf)?;
                        }
                        bin_writer.write_all(&scales_buf)?;
                        if target_qtype == LayerQType::Q4Sq || target_qtype == LayerQType::Q8Sq {
                            bin_writer.write_all(&smooth_buf)?;
                        }
                        bytes_written += metrics.out_bytes as u64;

                        // Rewrite param line: QuantGemm <name> 1 1 <in> <out> 0=<qtype> 1=<N> 2=<K> 3=<group_size>
                        let in_blob = tokens[4];
                        let out_blob = tokens[5];
                        out_param_lines.push(format!(
                            "QuantGemm                {:<24} 1 1 {} {} 0={} 1={} 2={} 3={}",
                            layer_name,
                            in_blob,
                            out_blob,
                            target_qtype as u32,
                            n,
                            k,
                            GROUP_SIZE
                        ));
                    } else {
                        bf16_fallback_count += 1;
                        bin_writer.write_all(&tag.to_le_bytes())?;
                        bin_writer.write_all(&raw_buf)?;
                        bytes_written += 4 + raw_buf.len() as u64;
                        if has_bias {
                            bin_writer.write_all(&bias_tag.to_le_bytes())?;
                            bin_writer.write_all(&bias_buf)?;
                            bytes_written += 4 + bias_buf.len() as u64;
                        }
                        out_param_lines.push(line.clone());
                    }
                } else {
                    out_param_lines.push(line.clone());
                }
            }
            "QuantGemm" => {
                let qtype = parse_kv_usize(&tokens, "0=").unwrap_or(0);
                let n = parse_kv_usize(&tokens, "1=").unwrap_or(0);
                let k = parse_kv_usize(&tokens, "2=").unwrap_or(0);
                let g = parse_kv_usize(&tokens, "3=").unwrap_or(GROUP_SIZE);
                let groups_per_row = k / g.max(1);
                let shared = shared_groups.as_ref()
                    .and_then(|gm| shared_smooth_group_key(layer_name).and_then(|k| gm.get(&k)));
                if (mode == QuantMode::RepackQ4Sq || mode == QuantMode::RepackSq) && qtype == 3 && n > 0 && k > 0 && g == GROUP_SIZE && k % 64 == 0 {
                    let q_bytes = n * (k / 2);
                    let s_bytes = n * groups_per_row * 4;
                    raw_buf.resize(q_bytes, 0);
                    bin_reader.read_exact(&mut raw_buf)?;
                    let mut in_sm = vec![0u8; s_bytes];
                    bin_reader.read_exact(&mut in_sm)?;
                    bytes_read += (q_bytes + s_bytes) as u64;

                    let act_max = calib.and_then(|m| m.get(layer_name)).map(|v| v.as_slice());
                    let metrics = repack_q4_1_to_q4_sq(
                        &raw_buf,
                        &in_sm,
                        n,
                        k,
                        act_max,
                        smooth_alpha,
                        shared,
                        &mut qdata_buf,
                        &mut sub_scales_buf,
                        &mut scales_buf,
                        &mut smooth_buf,
                    );
                    if metrics.cosine < worst_cosine {
                        worst_cosine = metrics.cosine;
                        worst_sqnr = metrics.sqnr_db;
                        worst_layer = layer_name.to_string();
                    }
                    q4_count += 1;
                    bin_writer.write_all(&qdata_buf)?;
                    bin_writer.write_all(&sub_scales_buf)?;
                    bin_writer.write_all(&scales_buf)?;
                    bin_writer.write_all(&smooth_buf)?;
                    bytes_written += metrics.out_bytes as u64;

                    let in_blob = tokens[4];
                    let out_blob = tokens[5];
                    out_param_lines.push(format!(
                        "QuantGemm                {:<24} 1 1 {} {} 0=5 1={} 2={} 3={}",
                        layer_name, in_blob, out_blob, n, k, g
                    ));
                } else if mode == QuantMode::RepackSq && qtype == 1 && n > 0 && k > 0 && g == GROUP_SIZE && k % 64 == 0 {
                    let q_bytes = n * k;
                    let s_bytes = n * groups_per_row * 2;
                    raw_buf.resize(q_bytes, 0);
                    bin_reader.read_exact(&mut raw_buf)?;
                    let mut in_sc = vec![0u8; s_bytes];
                    bin_reader.read_exact(&mut in_sc)?;
                    bytes_read += (q_bytes + s_bytes) as u64;

                    let act_max = calib.and_then(|m| m.get(layer_name)).map(|v| v.as_slice());
                    let metrics = repack_q8_0_to_q8_sq(
                        &raw_buf,
                        &in_sc,
                        n,
                        k,
                        act_max,
                        smooth_alpha,
                        shared,
                        &mut qdata_buf,
                        &mut scales_buf,
                        &mut smooth_buf,
                    );
                    if metrics.cosine < worst_cosine {
                        worst_cosine = metrics.cosine;
                        worst_sqnr = metrics.sqnr_db;
                        worst_layer = layer_name.to_string();
                    }
                    q8_count += 1;
                    bin_writer.write_all(&qdata_buf)?;
                    bin_writer.write_all(&scales_buf)?;
                    bin_writer.write_all(&smooth_buf)?;
                    bytes_written += metrics.out_bytes as u64;

                    let in_blob = tokens[4];
                    let out_blob = tokens[5];
                    out_param_lines.push(format!(
                        "QuantGemm                {:<24} 1 1 {} {} 0=6 1={} 2={} 3={}",
                        layer_name, in_blob, out_blob, n, k, g
                    ));
                } else if mode == QuantMode::RepackSq && qtype == 5 && shared.is_some() && n > 0 && k > 0 && g == GROUP_SIZE && k % 64 == 0 {
                    let q_bytes = n * (k / 2);
                    let sub_bytes = n * groups_per_row;
                    let rsc_bytes = n * 4;
                    let sm_bytes = k * 4;
                    let mut src_q = vec![0u8; q_bytes];
                    let mut src_sub = vec![0u8; sub_bytes];
                    let mut src_rsc = vec![0u8; rsc_bytes];
                    let mut src_sm = vec![0u8; sm_bytes];
                    bin_reader.read_exact(&mut src_q)?;
                    bin_reader.read_exact(&mut src_sub)?;
                    bin_reader.read_exact(&mut src_rsc)?;
                    bin_reader.read_exact(&mut src_sm)?;
                    bytes_read += (q_bytes + sub_bytes + rsc_bytes + sm_bytes) as u64;

                    let (ss, inv) = shared.unwrap();
                    if ss.len() != k || inv.len() != k {
                        return Err(format!("shared smooth length mismatch on {layer_name}: expected {k}, got ({}, {})", ss.len(), inv.len()).into());
                    }
                    let metrics = resmooth_q4_sq(
                        &src_q,
                        &src_sub,
                        &src_rsc,
                        &src_sm,
                        n,
                        k,
                        ss,
                        inv,
                        &mut qdata_buf,
                        &mut sub_scales_buf,
                        &mut scales_buf,
                        &mut smooth_buf,
                    );
                    if metrics.cosine < worst_cosine {
                        worst_cosine = metrics.cosine;
                        worst_sqnr = metrics.sqnr_db;
                        worst_layer = layer_name.to_string();
                    }
                    q4_count += 1;
                    bin_writer.write_all(&qdata_buf)?;
                    bin_writer.write_all(&sub_scales_buf)?;
                    bin_writer.write_all(&scales_buf)?;
                    bin_writer.write_all(&smooth_buf)?;
                    bytes_written += metrics.out_bytes as u64;
                    out_param_lines.push(line.clone());
                } else if mode == QuantMode::RepackSq && qtype == 6 && shared.is_some() && n > 0 && k > 0 && g == GROUP_SIZE && k % 64 == 0 {
                    let q_bytes = n * k;
                    let rsc_bytes = n * 4;
                    let sm_bytes = k * 4;
                    let mut src_q = vec![0u8; q_bytes];
                    let mut src_rsc = vec![0u8; rsc_bytes];
                    let mut src_sm = vec![0u8; sm_bytes];
                    bin_reader.read_exact(&mut src_q)?;
                    bin_reader.read_exact(&mut src_rsc)?;
                    bin_reader.read_exact(&mut src_sm)?;
                    bytes_read += (q_bytes + rsc_bytes + sm_bytes) as u64;

                    let (ss, inv) = shared.unwrap();
                    if ss.len() != k || inv.len() != k {
                        return Err(format!("shared smooth length mismatch on {layer_name}: expected {k}, got ({}, {})", ss.len(), inv.len()).into());
                    }
                    let metrics = resmooth_q8_sq(
                        &src_q,
                        &src_rsc,
                        &src_sm,
                        n,
                        k,
                        ss,
                        inv,
                        &mut qdata_buf,
                        &mut scales_buf,
                        &mut smooth_buf,
                    );
                    if metrics.cosine < worst_cosine {
                        worst_cosine = metrics.cosine;
                        worst_sqnr = metrics.sqnr_db;
                        worst_layer = layer_name.to_string();
                    }
                    q8_count += 1;
                    bin_writer.write_all(&qdata_buf)?;
                    bin_writer.write_all(&scales_buf)?;
                    bin_writer.write_all(&smooth_buf)?;
                    bytes_written += metrics.out_bytes as u64;
                    out_param_lines.push(line.clone());
                } else {
                    let payload = match qtype {
                        1 => n * k + n * groups_per_row * 2,
                        3 => n * (k / 2) + n * groups_per_row * 4,
                        4 => n * (k / 4) + n * groups_per_row * 4,
                        5 => n * (k / 2) + n * groups_per_row + n * 4 + k * 4,
                        6 => n * k + n * 4 + k * 4,
                        other => return Err(format!("unsupported QuantGemm qtype {other} in {layer_name}").into()),
                    };
                    copy_exact_stream(&mut bin_reader, &mut bin_writer, payload)?;
                    bytes_read += payload as u64;
                    bytes_written += payload as u64;
                    out_param_lines.push(line.clone());
                }
            }
            "RMSNorm" => {
                // RMSNorm has affine=1 by default unless 2=0; weight is affine_size * fp32 (no tag)
                let affine = parse_kv_i64(&tokens, "2=").unwrap_or(1);
                if affine != 0 {
                    let affine_size = parse_kv_usize(&tokens, "0=").unwrap_or(0);
                    let wbytes = affine_size * 4;
                    copy_exact_stream(&mut bin_reader, &mut bin_writer, wbytes)?;
                    bytes_read += wbytes as u64;
                    bytes_written += wbytes as u64;
                }
                out_param_lines.push(line.clone());
            }
            "LayerNorm" => {
                let affine = parse_kv_i64(&tokens, "2=").unwrap_or(1);
                if affine != 0 {
                    let affine_size = parse_kv_usize(&tokens, "0=").unwrap_or(0);
                    let wbytes = affine_size * 4 * 2; // gamma + beta
                    copy_exact_stream(&mut bin_reader, &mut bin_writer, wbytes)?;
                    bytes_read += wbytes as u64;
                    bytes_written += wbytes as u64;
                }
                out_param_lines.push(line.clone());
            }
            "Embed" => {
                let weight_data_size = parse_kv_usize(&tokens, "3=").unwrap_or(0);
                let bias_term = parse_kv_i64(&tokens, "2=").unwrap_or(0);
                let num_output = parse_kv_usize(&tokens, "0=").unwrap_or(0);
                let (tag, payload_bytes) = read_ncnn_tagged_weight_size(&mut bin_reader, weight_data_size)?;
                bin_writer.write_all(&tag.to_le_bytes())?;
                copy_exact_stream(&mut bin_reader, &mut bin_writer, payload_bytes)?;
                bytes_read += 4 + payload_bytes as u64;
                bytes_written += 4 + payload_bytes as u64;
                if bias_term != 0 {
                    let bbytes = num_output * 4;
                    copy_exact_stream(&mut bin_reader, &mut bin_writer, bbytes)?;
                    bytes_read += bbytes as u64;
                    bytes_written += bbytes as u64;
                }
                out_param_lines.push(line.clone());
            }
            _ => {
                out_param_lines.push(line.clone());
            }
        }
    }

    bin_writer.flush()?;
    drop(bin_writer);
    drop(bin_reader);
    if bytes_read != in_bin_size {
        return Err(format!(
            "byte-alignment mismatch for {}: read {} bytes, file size is {} bytes",
            in_bin.display(),
            bytes_read,
            in_bin_size
        )
        .into());
    }

    {
        let mut pf = BufWriter::new(File::create(&tmp_param)?);
        for l in &out_param_lines {
            writeln!(pf, "{l}")?;
        }
        pf.flush()?;
    }

    fs::rename(&tmp_bin, out_bin)?;
    tmp_bin_guard.armed = false;
    fs::rename(&tmp_param, out_param)?;
    tmp_param_guard.armed = false;

    let elapsed = started.elapsed().as_secs_f64();
    println!(
        "[OK] {} -> {} | {:.2} GB -> {:.2} GB ({:.2}x) | Q8={}, Q4_1={}, Q2_1={}, BF16={}, LoRA_fused={} | min_cos={:.6} (SQNR={:.2} dB, {}) | {:.1}s",
        in_bin.file_name().unwrap().to_string_lossy(),
        out_bin.display(),
        in_bin_size as f64 / (1024.0 * 1024.0 * 1024.0),
        bytes_written as f64 / (1024.0 * 1024.0 * 1024.0),
        in_bin_size as f64 / bytes_written.max(1) as f64,
        q8_count,
        q4_count,
        q2_count,
        bf16_fallback_count,
        lora_fused_count,
        worst_cosine,
        worst_sqnr,
        worst_layer,
        elapsed
    );

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 6 {
        eprintln!(
            "Usage: qwenimage-quantize <q8|dynamic-q4|dynamic-q2|q8-sq|dynamic-q4-sq|q4-sq|repack-q4-sq|repack-sq> <in.param> <in.bin> <out.param> <out.bin> [min_cosine] [--lora <path>] [--lora-scale <f32>] [--calib <path>] [--alpha <f32>] [--shared-smooth]"
        );
        std::process::exit(1);
    }

    let mode = match args[1].as_str() {
        "q8" | "q8_0" => QuantMode::Q8_0,
        "q4" | "dynamic-q4" => QuantMode::DynamicQ4,
        "q2" | "dynamic-q2" => QuantMode::DynamicQ2,
        "q8-sq" => QuantMode::Q8Sq,
        "dynamic-q4-sq" => QuantMode::DynamicQ4Sq,
        "q4-sq" => QuantMode::AllQ4Sq,
        "repack-q4-sq" => QuantMode::RepackQ4Sq,
        "repack-sq" => QuantMode::RepackSq,
        other => return Err(format!("unknown mode '{other}'").into()),
    };

    let in_param = PathBuf::from(&args[2]);
    let in_bin = PathBuf::from(&args[3]);
    let out_param = PathBuf::from(&args[4]);
    let out_bin = PathBuf::from(&args[5]);
    let default_min_cos = match mode {
        QuantMode::DynamicQ2 => 0.94,
        QuantMode::DynamicQ4Sq | QuantMode::AllQ4Sq => 0.985,
        _ => 0.995,
    };
    let mut min_cosine: f64 = default_min_cos;
    let mut lora_path: Option<PathBuf> = None;
    let mut lora_scale: f32 = 1.0;
    let mut calib_path: Option<PathBuf> = None;
    let mut smooth_alpha: f32 = 0.5;
    let mut shared_smooth = false;

    let mut i = 6usize;
    while i < args.len() {
        match args[i].as_str() {
            "--lora" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing value after --lora".into());
                }
                lora_path = Some(PathBuf::from(&args[i]));
            }
            "--lora-scale" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing value after --lora-scale".into());
                }
                lora_scale = args[i].parse()?;
                if !lora_scale.is_finite() {
                    return Err(format!("invalid --lora-scale '{lora_scale}' (must be finite)").into());
                }
            }
            "--calib" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing value after --calib".into());
                }
                calib_path = Some(PathBuf::from(&args[i]));
            }
            "--alpha" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing value after --alpha".into());
                }
                smooth_alpha = args[i].parse()?;
                if !smooth_alpha.is_finite() || !(0.0..=1.0).contains(&smooth_alpha) {
                    return Err(format!("invalid --alpha '{smooth_alpha}' (must be in [0.0, 1.0])").into());
                }
            }
            "--shared-smooth" => {
                shared_smooth = true;
            }
            other => {
                if other.starts_with("--") {
                    return Err(format!("unknown flag '{other}'").into());
                }
                min_cosine = other.parse::<f64>().map_err(|_| format!("invalid argument '{other}'"))?;
                if !min_cosine.is_finite() || !(0.0..=1.0).contains(&min_cosine) {
                    return Err(format!("invalid min_cosine '{min_cosine}' (must be in [0.0, 1.0])").into());
                }
            }
        }
        i += 1;
    }

    if lora_path.is_some() && matches!(mode, QuantMode::RepackQ4Sq | QuantMode::RepackSq) {
        return Err("--lora is only supported on BF16 Gemm inputs, not repack-sq / repack-q4-sq".into());
    }
    if shared_smooth && mode == QuantMode::RepackSq && calib_path.is_none() {
        return Err("repack-sq --shared-smooth requires --calib <path> to avoid overwriting existing SmoothQuant vectors with 1.0".into());
    }

    let lora = match lora_path {
        Some(ref p) => Some(SafeTensorsLora::load(p, lora_scale)?),
        None => None,
    };
    let calib = match calib_path {
        Some(ref p) => Some(load_calib_file(p)?),
        None => None,
    };

    convert_pair(&in_param, &in_bin, &out_param, &out_bin, mode, min_cosine, lora.as_ref(), calib.as_ref(), smooth_alpha, shared_smooth)
}
