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

#[inline]
pub fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as i32;
    if exp == 15 && mant == 7 {
        return 0.0;
    }
    if exp == 0 {
        sign * (mant as f32) * (1.0f32 / 512.0f32)
    } else {
        let val = (1.0f32 + (mant as f32) * 0.125f32) * 2.0f32.powi(exp - 7);
        sign * val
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

    /// Read a tensor as f32. Handles:
    /// - F32 / BF16 / F16
    /// - Direct F8_E4M3 (unscaled, e.g. Qwen3-VL-4B FP8 text encoder)
    /// - Rowwise Float8Tensor (`<prefix>._weight_qdata` F8_E4M3 + `<prefix>._weight_scale` F32 [N, 1])
    ///   when queried as `<prefix>.weight`
    pub fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        // Check rowwise Float8Tensor convention first when `.weight` isn't directly present
        if !self.has(name) {
            if let Some(prefix) = name.strip_suffix(".weight") {
                let qdata_key = format!("{prefix}._weight_qdata");
                let scale_key = format!("{prefix}._weight_scale");
                if self.has(&qdata_key) && self.has(&scale_key) {
                    return self.read_fp8_rowwise(&qdata_key, &scale_key);
                }
            }
        }

        let (info, bytes) = self.raw_bytes(name)?;
        match info.dtype.as_str() {
            "F32" => {
                let n = bytes.len() / 4;
                let mut out = vec![0.0f32; n];
                out.par_iter_mut().enumerate().for_each(|(i, dst)| {
                    *dst = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                });
                Ok((info.shape.clone(), out))
            }
            "BF16" => {
                let n = bytes.len() / 2;
                let mut out = vec![0.0f32; n];
                out.par_iter_mut().enumerate().for_each(|(i, dst)| {
                    *dst = bf16::from_le_bytes(bytes[i * 2..i * 2 + 2].try_into().unwrap()).to_f32();
                });
                Ok((info.shape.clone(), out))
            }
            "F16" => {
                let n = bytes.len() / 2;
                let mut out = vec![0.0f32; n];
                out.par_iter_mut().enumerate().for_each(|(i, dst)| {
                    *dst = f16::from_le_bytes(bytes[i * 2..i * 2 + 2].try_into().unwrap()).to_f32();
                });
                Ok((info.shape.clone(), out))
            }
            "F8_E4M3" => {
                let mut out = vec![0.0f32; bytes.len()];
                out.par_iter_mut().enumerate().for_each(|(i, dst)| {
                    *dst = fp8_e4m3fn_to_f32(bytes[i]);
                });
                // Check if optional per-tensor or rowwise weight_scale exists
                if let Some(prefix) = name.strip_suffix(".weight") {
                    let scale_key = format!("{prefix}.weight_scale");
                    if self.has(&scale_key) {
                        let (_, sc) = self.read_f32(&scale_key)?;
                        if sc.len() == 1 {
                            let s = sc[0];
                            out.par_iter_mut().for_each(|v| *v *= s);
                        } else if info.shape.len() == 2 && sc.len() == info.shape[0] {
                            let cols = info.shape[1];
                            out.par_chunks_mut(cols).enumerate().for_each(|(r, row)| {
                                let s = sc[r];
                                for v in row.iter_mut() {
                                    *v *= s;
                                }
                            });
                        }
                    }
                }
                Ok((info.shape.clone(), out))
            }
            other => Err(format!("unsupported dtype {other} for {name}")),
        }
    }

    fn read_fp8_rowwise(&self, qdata_key: &str, scale_key: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let (qinfo, qbytes) = self.raw_bytes(qdata_key)?;
        if qinfo.dtype != "F8_E4M3" {
            return Err(format!("expected F8_E4M3 for {qdata_key}, got {}", qinfo.dtype));
        }
        if qinfo.shape.len() != 2 {
            return Err(format!("expected 2D shape for {qdata_key}, got {:?}", qinfo.shape));
        }
        let rows = qinfo.shape[0];
        let cols = qinfo.shape[1];
        let (_, scales) = self.read_f32(scale_key)?;
        if scales.len() != rows {
            return Err(format!(
                "scale length mismatch for {scale_key}: got {}, expected {rows}",
                scales.len()
            ));
        }

        let mut out = vec![0.0f32; rows * cols];
        out.par_chunks_mut(cols).enumerate().for_each(|(r, dst_row)| {
            let s = scales[r];
            let src_row = &qbytes[r * cols..(r + 1) * cols];
            for c in 0..cols {
                dst_row[c] = fp8_e4m3fn_to_f32(src_row[c]) * s;
            }
        });
        Ok((qinfo.shape.clone(), out))
    }
}
