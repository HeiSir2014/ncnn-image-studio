use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

pub struct SafeTensorsFile {
    mmap: Mmap,
    data_start: usize,
    tensors: HashMap<String, TensorInfo>,
}

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[inline]
pub fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as i32;
    if exp == 15 && mant == 7 {
        return 0.0; // NaN -> 0
    }
    if exp == 0 {
        sign * (mant as f32) * (1.0f32 / 512.0f32)
    } else {
        let val = (1.0f32 + (mant as f32) * 0.125f32) * 2.0f32.powi(exp - 7);
        sign * val
    }
}

/// Radix-4 inverse Hadamard rotation using H4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]
/// Normalized by 1 / sqrt(group_size). Since H4 is symmetric orthogonal, H^T == H.
fn convrot_hadamard_inplace(buf: &mut [f32], group_size: usize) {
    assert!(group_size >= 4 && (group_size & (group_size - 1)) == 0);
    let norm = 1.0f32 / (group_size as f32).sqrt();
    let mut stride = 1usize;
    while stride < group_size {
        let block = stride * 4;
        for base in (0..group_size).step_by(block) {
            for j in 0..stride {
                let i0 = base + j;
                let i1 = i0 + stride;
                let i2 = i1 + stride;
                let i3 = i2 + stride;
                let a = buf[i0];
                let b = buf[i1];
                let c = buf[i2];
                let d = buf[i3];
                buf[i0] = a + b + c - d;
                buf[i1] = a + b - c + d;
                buf[i2] = a - b + c + d;
                buf[i3] = -a + b + c + d;
            }
        }
        stride = block;
    }
    for v in buf.iter_mut() {
        *v *= norm;
    }
}

impl SafeTensorsFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|e| format!("failed to open {}: {e}", path.as_ref().display()))?;
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| format!("failed to mmap {}: {e}", path.as_ref().display()))?;
        if mmap.len() < 8 {
            return Err("safetensors file too small".into());
        }
        let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        if 8 + hdr_len > mmap.len() {
            return Err("invalid safetensors header length".into());
        }
        let raw_map: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&mmap[8..8 + hdr_len])
                .map_err(|e| format!("failed to parse safetensors header: {e}"))?;
        let mut tensors = HashMap::with_capacity(raw_map.len());
        for (k, v) in raw_map {
            if k == "__metadata__" {
                continue;
            }
            let info: TensorInfo = serde_json::from_value(v)
                .map_err(|e| format!("invalid tensor header for {k}: {e}"))?;
            tensors.insert(k, info);
        }
        Ok(Self {
            mmap,
            data_start: 8 + hdr_len,
            tensors,
        })
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn raw_bytes(&self, name: &str) -> Result<(&TensorInfo, &[u8]), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor: {name}"))?;
        let s = self.data_start + info.data_offsets[0];
        let e = self.data_start + info.data_offsets[1];
        Ok((info, &self.mmap[s..e]))
    }

    fn read_raw_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let (info, bytes) = self.raw_bytes(name)?;
        match info.dtype.as_str() {
            "F32" => {
                let n = bytes.len() / 4;
                let mut out = Vec::with_capacity(n);
                for chunk in bytes.chunks_exact(4) {
                    out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                }
                Ok(out)
            }
            "BF16" => {
                let n = bytes.len() / 2;
                let mut out = Vec::with_capacity(n);
                for chunk in bytes.chunks_exact(2) {
                    out.push(bf16::from_le_bytes(chunk.try_into().unwrap()).to_f32());
                }
                Ok(out)
            }
            "F16" => {
                let n = bytes.len() / 2;
                let mut out = Vec::with_capacity(n);
                for chunk in bytes.chunks_exact(2) {
                    out.push(f16::from_le_bytes(chunk.try_into().unwrap()).to_f32());
                }
                Ok(out)
            }
            other => Err(format!("unsupported raw float dtype {other} for {name}")),
        }
    }

    /// Read a tensor as f32, automatically handling ComfyUI quant formats:
    /// - F32 / BF16 / F16
    /// - float8_e4m3fn (+ weight_scale)
    /// - nvfp4 (+ weight_scale F8_E4M3 cuBLAS-blocked + weight_scale_2 F32)
    /// - int8_tensorwise (+ weight_scale + optional convrot Hadamard rotation)
    pub fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let (info, bytes) = self.raw_bytes(name)?;
        let quant_key = name
            .strip_suffix(".weight")
            .map(|p| format!("{p}.comfy_quant"));
        let quant_meta: Option<serde_json::Value> = match &quant_key {
            Some(qk) if self.has(qk) => {
                let (_, qb) = self.raw_bytes(qk)?;
                serde_json::from_slice(qb).ok()
            }
            _ => None,
        };

        if let Some(meta) = quant_meta {
            let fmt = meta.get("format").and_then(|v| v.as_str()).unwrap_or("");
            let prefix = name.strip_suffix(".weight").unwrap();
            let scale_key = format!("{prefix}.weight_scale");

            match fmt {
                "float8_e4m3fn" => {
                    let scales = self.read_raw_f32(&scale_key)?;
                    let scale = scales[0];
                    let out: Vec<f32> = bytes
                        .par_iter()
                        .map(|&b| fp8_e4m3fn_to_f32(b) * scale)
                        .collect();
                    return Ok((info.shape.clone(), out));
                }
                "nvfp4" => {
                    let num_rows = info.shape[0];
                    let packed_cols = info.shape[1];
                    let num_cols = packed_cols * 2;
                    let block_size = 16usize;
                    let num_blocks_per_row = num_cols / block_size;
                    let n_col_blocks = (num_blocks_per_row + 3) / 4;

                    let (_, blk_scale_bytes) = self.raw_bytes(&scale_key)?;
                    let scale2_key = format!("{prefix}.weight_scale_2");
                    let per_tensor_scale = self.read_raw_f32(&scale2_key)?[0];

                    let mut out = vec![0.0f32; num_rows * num_cols];
                    out.par_chunks_mut(num_cols)
                        .enumerate()
                        .for_each(|(r, row_out)| {
                            let rb = r / 128;
                            let r_in = r % 128;
                            let r4 = r_in / 32;
                            let r32 = r_in % 32;
                            let row_bytes = &bytes[r * packed_cols..(r + 1) * packed_cols];
                            for b_col in 0..num_blocks_per_row {
                                let cb = b_col / 4;
                                let c4 = b_col % 4;
                                let tile_idx = rb * n_col_blocks + cb;
                                let swizzled_idx = tile_idx * 512 + r32 * 16 + r4 * 4 + c4;
                                let blk_scale = fp8_e4m3fn_to_f32(blk_scale_bytes[swizzled_idx]);
                                let total_scale = per_tensor_scale * blk_scale;
                                // 16 elements = 8 packed bytes (hi nibble first)
                                let byte_off = b_col * 8;
                                let out_off = b_col * 16;
                                for k in 0..8 {
                                    let byte = row_bytes[byte_off + k];
                                    let hi = ((byte >> 4) & 0x0F) as usize;
                                    let lo = (byte & 0x0F) as usize;
                                    row_out[out_off + k * 2] = E2M1_LUT[hi] * total_scale;
                                    row_out[out_off + k * 2 + 1] = E2M1_LUT[lo] * total_scale;
                                }
                            }
                        });
                    return Ok((vec![num_rows, num_cols], out));
                }
                "int8_tensorwise" => {
                    let num_rows = info.shape[0];
                    let num_cols = info.shape[1];
                    let scales = self.read_raw_f32(&scale_key)?;
                    let convrot = meta
                        .get("convrot")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let group_size = meta
                        .get("convrot_groupsize")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(256) as usize;
                    let per_row = scales.len() == num_rows;

                    let mut out = vec![0.0f32; num_rows * num_cols];
                    out.par_chunks_mut(num_cols)
                        .enumerate()
                        .for_each(|(r, row_out)| {
                            let s = if per_row { scales[r] } else { scales[0] };
                            let row_i8 = &bytes[r * num_cols..(r + 1) * num_cols];
                            for c in 0..num_cols {
                                row_out[c] = (row_i8[c] as i8) as f32 * s;
                            }
                            if convrot {
                                for g in (0..num_cols).step_by(group_size) {
                                    convrot_hadamard_inplace(&mut row_out[g..g + group_size], group_size);
                                }
                            }
                        });
                    return Ok((info.shape.clone(), out));
                }
                other => {
                    return Err(format!("unsupported comfy_quant format '{other}' for {name}"));
                }
            }
        }

        let data = self.read_raw_f32(name)?;
        Ok((info.shape.clone(), data))
    }
}
