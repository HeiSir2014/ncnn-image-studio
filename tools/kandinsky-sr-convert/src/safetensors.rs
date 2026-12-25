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

    fn raw_bytes(&self, name: &str) -> Result<(&TensorInfo, &[u8]), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor: {name}"))?;
        let s = self.data_start + info.data_offsets[0];
        let e = self.data_start + info.data_offsets[1];
        Ok((info, &self.mmap[s..e]))
    }

    pub fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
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
            other => Err(format!("unsupported dtype {other} for {name}")),
        }
    }
}
