use half::f16;
use rayon::prelude::*;
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const NCNN_WEIGHT_TAG_FP32: u32 = 0x0000_0000;
pub const NCNN_WEIGHT_TAG_FP16: u32 = 0x0130_6B47;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantMode {
    Fp16,
    Q8,
    Q4,
}

impl QuantMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "fp16" | "f16" => Ok(Self::Fp16),
            "q8" | "q8_0" => Ok(Self::Q8),
            "q4" | "q4_1" => Ok(Self::Q4),
            other => Err(format!("unsupported quant mode '{other}' (expected fp16, q8, q4)")),
        }
    }
}

pub struct NcnnGraph {
    layers: Vec<String>,
    blobs: HashSet<String>,
    bin_writer: BufWriter<File>,
}

impl NcnnGraph {
    pub fn create<P: AsRef<Path>>(bin_path: P) -> Result<Self, String> {
        let f = File::create(bin_path.as_ref())
            .map_err(|e| format!("failed to create {}: {e}", bin_path.as_ref().display()))?;
        Ok(Self {
            layers: Vec::new(),
            blobs: HashSet::new(),
            bin_writer: BufWriter::with_capacity(16 * 1024 * 1024, f),
        })
    }

    pub fn add_layer(
        &mut self,
        op: &str,
        name: &str,
        bottoms: &[&str],
        tops: &[&str],
        params: &str,
    ) {
        for b in bottoms {
            self.blobs.insert((*b).to_string());
        }
        for t in tops {
            self.blobs.insert((*t).to_string());
        }
        let mut line = format!("{op} {name} {} {}", bottoms.len(), tops.len());
        for b in bottoms {
            line.push(' ');
            line.push_str(b);
        }
        for t in tops {
            line.push(' ');
            line.push_str(t);
        }
        if !params.is_empty() {
            line.push(' ');
            line.push_str(params);
        }
        self.layers.push(line);
    }

    pub fn add_input(&mut self, name: &str, blob: &str) {
        self.add_layer("Input", name, &[], &[blob], "");
    }

    pub fn add_split(&mut self, name: &str, input: &str, count: usize) -> Vec<String> {
        let tops: Vec<String> = (0..count).map(|i| format!("{name}_out{i}")).collect();
        let top_refs: Vec<&str> = tops.iter().map(|s| s.as_str()).collect();
        self.add_layer("Split", name, &[input], &top_refs, "");
        tops
    }

    /// Write a raw FP32 vector (used for 1D biases, RMSNorm gamma, GroupNorm gamma/beta).
    pub fn write_f32_raw(&mut self, data: &[f32]) -> Result<(), String> {
        let mut buf = Vec::with_capacity(data.len() * 4);
        for &v in data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.bin_writer
            .write_all(&buf)
            .map_err(|e| format!("bin write error: {e}"))
    }

    /// Write a tagged FP16 weight tensor (flag 0x01306B47 + f16 data, padded to 4-byte boundary).
    /// Note: ncnn ModelBin::load(w, type=0) reads 4-byte flag, then for fp16 reads w*2 bytes
    /// and aligns to 4 bytes if needed (ncnn ModelBinFromStdio::load aligns to 4 bytes? Let's check!).
    pub fn write_f16_tagged(&mut self, data: &[f32]) -> Result<(), String> {
        self.bin_writer
            .write_all(&NCNN_WEIGHT_TAG_FP16.to_le_bytes())
            .map_err(|e| format!("bin write error: {e}"))?;
        let mut buf = Vec::with_capacity(data.len() * 2 + 2);
        for &v in data {
            let clamped = v.clamp(-65504.0, 65504.0);
            let h = half::f16::from_f32(clamped);
            buf.extend_from_slice(&h.to_le_bytes());
        }
        // ncnn ModelBin align to 4 bytes for fp16 (alignSize(w*2, 4))
        if (buf.len() % 4) != 0 {
            buf.extend_from_slice(&[0u8; 2]);
        }
        self.bin_writer
            .write_all(&buf)
            .map_err(|e| format!("bin write error: {e}"))
    }

    /// Write a tagged FP32 weight tensor (flag 0x00000000 + f32 data).
    pub fn write_f32_tagged(&mut self, data: &[f32]) -> Result<(), String> {
        self.bin_writer
            .write_all(&NCNN_WEIGHT_TAG_FP32.to_le_bytes())
            .map_err(|e| format!("bin write error: {e}"))?;
        self.write_f32_raw(data)
    }

    /// Add an ncnn Gemm linear layer: y = x @ W^T (+ b)
    /// W has shape [out_dim, in_dim] row-major.
    pub fn add_gemm(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        out_dim: usize,
        in_dim: usize,
        weight: &[f32],
        bias: Option<&[f32]>,
        use_fp16: bool,
    ) -> Result<(), String> {
        assert_eq!(weight.len(), out_dim * in_dim, "gemm {name} weight size mismatch");
        if let Some(b) = bias {
            assert_eq!(b.len(), out_dim, "gemm {name} bias size mismatch");
            self.add_layer(
                "Gemm",
                name,
                &[input],
                &[output],
                &format!("3=1 5=1 6=1 8={out_dim} 9={in_dim} 10=4"),
            );
        } else {
            self.add_layer(
                "Gemm",
                name,
                &[input],
                &[output],
                &format!("3=1 5=1 6=1 8={out_dim} 9={in_dim} 10=-1"),
            );
        }
        if use_fp16 {
            self.write_f16_tagged(weight)?;
        } else {
            self.write_f32_tagged(weight)?;
        }
        if let Some(b) = bias {
            // Gemm constantC (broadcast_type_C=4) uses mb.load(N, 1, 0) -> tagged!
            self.write_f32_tagged(b)?;
        }
        Ok(())
    }

    /// Add a no-bias linear layer, emitting either stock FP16 Gemm or QuantGemm (Q8_0 / Q4_1, group_size=32).
    pub fn add_linear_no_bias(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        out_dim: usize,
        in_dim: usize,
        weight: &[f32],
        quant: QuantMode,
    ) -> Result<(), String> {
        match quant {
            QuantMode::Fp16 => self.add_gemm(name, input, output, out_dim, in_dim, weight, None, true),
            QuantMode::Q8 => self.add_quant_gemm_q8(name, input, output, out_dim, in_dim, weight),
            QuantMode::Q4 => self.add_quant_gemm_q4(name, input, output, out_dim, in_dim, weight),
        }
    }

    /// QuantGemm Q8_0 (qtype=1, group_size=32): qdata [N * K] i8 + scales [N * (K/32)] f16
    pub fn add_quant_gemm_q8(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        out_dim: usize,
        in_dim: usize,
        weight: &[f32],
    ) -> Result<(), String> {
        assert_eq!(weight.len(), out_dim * in_dim, "quant_gemm_q8 {name} weight size mismatch");
        assert!(out_dim % 2 == 0 && in_dim % 32 == 0, "quant_gemm_q8 {name} dims must be N%2==0, K%32==0");
        self.add_layer(
            "QuantGemm",
            name,
            &[input],
            &[output],
            &format!("0=1 1={out_dim} 2={in_dim} 3=32"),
        );

        let groups = in_dim / 32;
        let mut qdata = vec![0u8; out_dim * in_dim];
        let mut scales = vec![0u8; out_dim * groups * 2];

        qdata
            .par_chunks_mut(in_dim)
            .zip(scales.par_chunks_mut(groups * 2))
            .enumerate()
            .for_each(|(n, (q_row, s_row))| {
                let w_row = &weight[n * in_dim..(n + 1) * in_dim];
                for g in 0..groups {
                    let base = g * 32;
                    let mut max_abs = 0.0f32;
                    for i in 0..32 {
                        let a = w_row[base + i].abs();
                        if a > max_abs {
                            max_abs = a;
                        }
                    }
                    let sc = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
                    let inv_sc = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                    let sc_f16 = f16::from_f32(sc);
                    let sc_bytes = sc_f16.to_le_bytes();
                    s_row[g * 2] = sc_bytes[0];
                    s_row[g * 2 + 1] = sc_bytes[1];
                    for i in 0..32 {
                        let q = (w_row[base + i] * inv_sc).round().clamp(-127.0, 127.0) as i8;
                        q_row[base + i] = q as u8;
                    }
                }
            });

        self.bin_writer
            .write_all(&qdata)
            .map_err(|e| format!("bin write q8 qdata error: {e}"))?;
        self.bin_writer
            .write_all(&scales)
            .map_err(|e| format!("bin write q8 scales error: {e}"))
    }

    /// QuantGemm Q4_1 (qtype=3, group_size=32): qdata [N * (K/2)] packed u4 + scales [N * (K/32) * 2] f16 (scale, min)
    pub fn add_quant_gemm_q4(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        out_dim: usize,
        in_dim: usize,
        weight: &[f32],
    ) -> Result<(), String> {
        assert_eq!(weight.len(), out_dim * in_dim, "quant_gemm_q4 {name} weight size mismatch");
        assert!(out_dim % 2 == 0 && in_dim % 32 == 0, "quant_gemm_q4 {name} dims must be N%2==0, K%32==0");
        self.add_layer(
            "QuantGemm",
            name,
            &[input],
            &[output],
            &format!("0=3 1={out_dim} 2={in_dim} 3=32"),
        );

        let groups = in_dim / 32;
        let q_stride = in_dim / 2;
        let mut qdata = vec![0u8; out_dim * q_stride];
        let mut scales = vec![0u8; out_dim * groups * 4];

        qdata
            .par_chunks_mut(q_stride)
            .zip(scales.par_chunks_mut(groups * 4))
            .enumerate()
            .for_each(|(n, (q_row, s_row))| {
                let w_row = &weight[n * in_dim..(n + 1) * in_dim];
                for g in 0..groups {
                    let base = g * 32;
                    let mut mn = f32::INFINITY;
                    let mut mx = f32::NEG_INFINITY;
                    for i in 0..32 {
                        let v = w_row[base + i];
                        if v < mn { mn = v; }
                        if v > mx { mx = v; }
                    }
                    let sc = (mx - mn) / 15.0;
                    let inv_sc = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                    let sc_b = f16::from_f32(sc).to_le_bytes();
                    let mn_b = f16::from_f32(mn).to_le_bytes();
                    s_row[g * 4] = sc_b[0];
                    s_row[g * 4 + 1] = sc_b[1];
                    s_row[g * 4 + 2] = mn_b[0];
                    s_row[g * 4 + 3] = mn_b[1];

                    let qbase = g * 16;
                    for p in 0..16 {
                        let q0 = ((w_row[base + p * 2] - mn) * inv_sc).round().clamp(0.0, 15.0) as u8;
                        let q1 = ((w_row[base + p * 2 + 1] - mn) * inv_sc).round().clamp(0.0, 15.0) as u8;
                        q_row[qbase + p] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                    }
                }
            });

        self.bin_writer
            .write_all(&qdata)
            .map_err(|e| format!("bin write q4 qdata error: {e}"))?;
        self.bin_writer
            .write_all(&scales)
            .map_err(|e| format!("bin write q4 scales error: {e}"))
    }

    pub fn add_embed(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        num_output: usize,
        input_dim: usize,
        weight: &[f32],
        use_fp16: bool,
    ) -> Result<(), String> {
        let wsize = weight.len();
        assert_eq!(wsize, num_output * input_dim);
        self.add_layer(
            "Embed",
            name,
            &[input],
            &[output],
            &format!("0={num_output} 1={input_dim} 3={wsize}"),
        );
        if use_fp16 {
            self.write_f16_tagged(weight)
        } else {
            self.write_f32_tagged(weight)
        }
    }

    pub fn add_rmsnorm(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        dim: usize,
        eps: f32,
        gamma: &[f32],
    ) -> Result<(), String> {
        assert_eq!(gamma.len(), dim, "rmsnorm {name} gamma mismatch");
        self.add_layer(
            "RMSNorm",
            name,
            &[input],
            &[output],
            &format!("0={dim} 1={eps:e} 2=1"),
        );
        self.write_f32_raw(gamma)
    }

    pub fn add_layernorm_no_affine(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        dim: usize,
        eps: f32,
    ) {
        self.add_layer(
            "LayerNorm",
            name,
            &[input],
            &[output],
            &format!("0={dim} 1={eps:e} 2=0"),
        );
    }

    pub fn add_groupnorm(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        groups: usize,
        channels: usize,
        eps: f32,
        gamma: &[f32],
        beta: &[f32],
    ) -> Result<(), String> {
        assert_eq!(gamma.len(), channels);
        assert_eq!(beta.len(), channels);
        self.add_layer(
            "GroupNorm",
            name,
            &[input],
            &[output],
            &format!("0={groups} 1={channels} 2={eps:e} 3=1"),
        );
        self.write_f32_raw(gamma)?;
        self.write_f32_raw(beta)
    }

    pub fn add_conv2d(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        out_c: usize,
        kernel: usize,
        pad: usize,
        weight: &[f32],
        bias: &[f32],
        use_fp16: bool,
    ) -> Result<(), String> {
        let wsize = weight.len();
        self.add_layer(
            "Convolution",
            name,
            &[input],
            &[output],
            &format!("0={out_c} 1={kernel} 4={pad} 5=1 6={wsize}"),
        );
        if use_fp16 {
            self.write_f16_tagged(weight)?;
        } else {
            self.write_f32_tagged(weight)?;
        }
        self.write_f32_raw(bias)
    }

    pub fn finish<P: AsRef<Path>>(mut self, param_path: P) -> Result<(), String> {
        self.bin_writer
            .flush()
            .map_err(|e| format!("bin flush error: {e}"))?;
        let mut f = File::create(param_path.as_ref())
            .map_err(|e| format!("failed to create {}: {e}", param_path.as_ref().display()))?;
        writeln!(f, "7767517").map_err(|e| e.to_string())?;
        writeln!(f, "{} {}", self.layers.len(), self.blobs.len()).map_err(|e| e.to_string())?;
        for line in &self.layers {
            writeln!(f, "{line}").map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}
