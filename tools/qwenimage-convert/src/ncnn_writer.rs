use half::{bf16, f16};
use rayon::prelude::*;
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const NCNN_WEIGHT_TAG_FP32: u32 = 0x0000_0000;
pub const NCNN_WEIGHT_TAG_FP16: u32 = 0x0130_6B47;
pub const NCNN_WEIGHT_TAG_BF16: u32 = 0x0134_8B83;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantMode {
    Bf16,
    Q8,
    Q4,
    Q2,
}

impl QuantMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "bf16" => Ok(Self::Bf16),
            "q8" | "q8_0" => Ok(Self::Q8),
            "q4" | "q4_1" => Ok(Self::Q4),
            "q2" | "q2_1" => Ok(Self::Q2),
            other => Err(format!("unsupported quant mode '{other}' (expected bf16, q8, q4, q2)")),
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
        let tops: Vec<String> = (0..count).map(|i| format!("{name}_{i}")).collect();
        let top_refs: Vec<&str> = tops.iter().map(|s| s.as_str()).collect();
        self.add_layer("Split", name, &[input], &top_refs, "");
        tops
    }

    pub fn write_f32_raw(&mut self, data: &[f32]) -> Result<(), String> {
        let mut buf = Vec::with_capacity(data.len() * 4);
        for &v in data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.bin_writer
            .write_all(&buf)
            .map_err(|e| format!("bin write error: {e}"))
    }

    pub fn write_bf16_tagged(&mut self, data: &[f32]) -> Result<(), String> {
        self.bin_writer
            .write_all(&NCNN_WEIGHT_TAG_BF16.to_le_bytes())
            .map_err(|e| format!("bin write error: {e}"))?;
        let mut buf = Vec::with_capacity(data.len() * 2 + 2);
        for &v in data {
            let h = bf16::from_f32(v);
            buf.extend_from_slice(&h.to_le_bytes());
        }
        if (buf.len() % 4) != 0 {
            buf.extend_from_slice(&[0u8; 2]);
        }
        self.bin_writer
            .write_all(&buf)
            .map_err(|e| format!("bin write error: {e}"))
    }

    pub fn write_f32_tagged(&mut self, data: &[f32]) -> Result<(), String> {
        self.bin_writer
            .write_all(&NCNN_WEIGHT_TAG_FP32.to_le_bytes())
            .map_err(|e| format!("bin write error: {e}"))?;
        self.write_f32_raw(data)
    }

    pub fn add_gemm(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        out_dim: usize,
        in_dim: usize,
        weight: &[f32],
        bias: Option<&[f32]>,
        use_bf16: bool,
    ) -> Result<(), String> {
        assert_eq!(weight.len(), out_dim * in_dim, "gemm {name} weight size mismatch");
        if let Some(b) = bias {
            assert_eq!(b.len(), out_dim, "gemm {name} bias size mismatch");
            self.add_layer(
                "Gemm",
                name,
                &[input],
                &[output],
                &format!("10=4 2=0 3=1 4=0 5=1 6=1 7=0 8={out_dim} 9={in_dim}"),
            );
        } else {
            self.add_layer(
                "Gemm",
                name,
                &[input],
                &[output],
                &format!("10=-1 2=0 3=1 4=0 5=1 6=1 7=0 8={out_dim} 9={in_dim}"),
            );
        }
        if use_bf16 {
            self.write_bf16_tagged(weight)?;
        } else {
            self.write_f32_tagged(weight)?;
        }
        if let Some(b) = bias {
            self.write_f32_tagged(b)?;
        }
        Ok(())
    }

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
            QuantMode::Bf16 => self.add_gemm(name, input, output, out_dim, in_dim, weight, None, true),
            QuantMode::Q8 => self.add_quant_gemm_q8(name, input, output, out_dim, in_dim, weight),
            QuantMode::Q4 => self.add_quant_gemm_q4(name, input, output, out_dim, in_dim, weight),
            QuantMode::Q2 => self.add_quant_gemm_q2(name, input, output, out_dim, in_dim, weight),
        }
    }

    pub fn add_quant_gemm_q8(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        out_dim: usize,
        in_dim: usize,
        weight: &[f32],
    ) -> Result<(), String> {
        assert_eq!(weight.len(), out_dim * in_dim);
        assert!(out_dim % 2 == 0 && in_dim % 32 == 0);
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
                        if a > max_abs { max_abs = a; }
                    }
                    let sc = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
                    let inv_sc = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                    let sc_b = f16::from_f32(sc).to_le_bytes();
                    s_row[g * 2] = sc_b[0];
                    s_row[g * 2 + 1] = sc_b[1];
                    for i in 0..32 {
                        let q = (w_row[base + i] * inv_sc).round().clamp(-127.0, 127.0) as i8;
                        q_row[base + i] = q as u8;
                    }
                }
            });

        self.bin_writer.write_all(&qdata).map_err(|e| format!("bin write q8 qdata: {e}"))?;
        self.bin_writer.write_all(&scales).map_err(|e| format!("bin write q8 scales: {e}"))
    }

    pub fn add_quant_gemm_q4(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        out_dim: usize,
        in_dim: usize,
        weight: &[f32],
    ) -> Result<(), String> {
        assert_eq!(weight.len(), out_dim * in_dim);
        assert!(out_dim % 2 == 0 && in_dim % 32 == 0);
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

        self.bin_writer.write_all(&qdata).map_err(|e| format!("bin write q4 qdata: {e}"))?;
        self.bin_writer.write_all(&scales).map_err(|e| format!("bin write q4 scales: {e}"))
    }

    pub fn add_quant_gemm_q2(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        out_dim: usize,
        in_dim: usize,
        weight: &[f32],
    ) -> Result<(), String> {
        assert_eq!(weight.len(), out_dim * in_dim);
        assert!(out_dim % 2 == 0 && in_dim % 32 == 0);
        self.add_layer(
            "QuantGemm",
            name,
            &[input],
            &[output],
            &format!("0=4 1={out_dim} 2={in_dim} 3=32"),
        );
        let groups = in_dim / 32;
        let q_stride = in_dim / 4;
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
                    let sc = (mx - mn) / 3.0;
                    let inv_sc = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                    let sc_b = f16::from_f32(sc).to_le_bytes();
                    let mn_b = f16::from_f32(mn).to_le_bytes();
                    s_row[g * 4] = sc_b[0];
                    s_row[g * 4 + 1] = sc_b[1];
                    s_row[g * 4 + 2] = mn_b[0];
                    s_row[g * 4 + 3] = mn_b[1];
                    let qbase = g * 8;
                    for b in 0..8 {
                        let mut packed = 0u8;
                        for j in 0..4 {
                            let q = ((w_row[base + b * 4 + j] - mn) * inv_sc).round().clamp(0.0, 3.0) as u8;
                            packed |= (q & 0x03) << (j * 2);
                        }
                        q_row[qbase + b] = packed;
                    }
                }
            });

        self.bin_writer.write_all(&qdata).map_err(|e| format!("bin write q2 qdata: {e}"))?;
        self.bin_writer.write_all(&scales).map_err(|e| format!("bin write q2 scales: {e}"))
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
        self.add_layer("RMSNorm", name, &[input], &[output], &format!("0={dim} 1={eps:e} 2=1"));
        self.write_f32_raw(gamma)
    }

    pub fn add_layernorm(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        dim: usize,
        eps: f32,
        gamma: &[f32],
        beta: &[f32],
    ) -> Result<(), String> {
        assert_eq!(gamma.len(), dim);
        assert_eq!(beta.len(), dim);
        self.add_layer("LayerNorm", name, &[input], &[output], &format!("0={dim} 1={eps:e} 2=1"));
        self.write_f32_raw(gamma)?;
        self.write_f32_raw(beta)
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
        self.add_layer("GroupNorm", name, &[input], &[output], &format!("0={groups} 1={channels} 2={eps:e} 3=1"));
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
        stride: usize,
        pad: usize,
        weight: &[f32],
        bias: &[f32],
    ) -> Result<(), String> {
        let wsize = weight.len();
        self.add_layer(
            "Convolution",
            name,
            &[input],
            &[output],
            &format!("0={out_c} 1={kernel} 11={kernel} 12=1 13={stride} 14={pad} 2=1 3={stride} 4={pad} 5=1 6={wsize}"),
        );
        self.write_f32_tagged(weight)?;
        self.write_f32_raw(bias)
    }

    pub fn add_gemm_fp32_forced(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        out_dim: usize,
        in_dim: usize,
        weight: &[f32],
        bias: &[f32],
    ) -> Result<(), String> {
        assert_eq!(weight.len(), out_dim * in_dim, "gemm {name} weight size mismatch");
        assert_eq!(bias.len(), out_dim, "gemm {name} bias size mismatch");
        self.add_layer(
            "Gemm",
            name,
            &[input],
            &[output],
            &format!("10=4 2=0 3=1 4=0 5=1 6=1 7=0 8={out_dim} 9={in_dim} 31=4"),
        );
        self.write_f32_tagged(weight)?;
        self.write_f32_tagged(bias)
    }

    pub fn add_memory_data_1d(&mut self, name: &str, output: &str, data: &[f32]) -> Result<(), String> {
        self.add_layer("MemoryData", name, &[], &[output], &format!("0={}", data.len()));
        self.write_f32_raw(data)
    }

    pub fn add_memory_data_2d(
        &mut self,
        name: &str,
        output: &str,
        w: usize,
        h: usize,
        data: &[f32],
    ) -> Result<(), String> {
        assert_eq!(data.len(), w * h);
        self.add_layer("MemoryData", name, &[], &[output], &format!("0={w} 1={h}"));
        self.write_f32_raw(data)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_conv3d(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        out_c: usize,
        kw: usize,
        kh: usize,
        kd: usize,
        sw: usize,
        sh: usize,
        sd: usize,
        weight: &[f32],
        bias: &[f32],
    ) -> Result<(), String> {
        let wsize = weight.len();
        self.add_layer(
            "Convolution3D",
            name,
            &[input],
            &[output],
            &format!(
                "0={out_c} 1={kw} 11={kh} 12=1 13={sh} 14=0 2=1 21={kd} 22=1 23={sd} 24=0 3={sw} 4=0 5=1 6={wsize}"
            ),
        );
        self.write_f32_tagged(weight)?;
        self.write_f32_raw(bias)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_conv1d(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        out_c: usize,
        k: usize,
        dilation: usize,
        stride: usize,
        pad: usize,
        weight: &[f32],
        bias: Option<&[f32]>,
        extra_params: &str,
    ) -> Result<(), String> {
        let wsize = weight.len();
        let bias_term = if bias.is_some() { 1 } else { 0 };
        let mut p = format!(
            "0={out_c} 1={k} 11=1 12=1 13=1 14=0 2={dilation} 3={stride} 4={pad} 5={bias_term} 6={wsize}"
        );
        if !extra_params.is_empty() {
            p.push(' ');
            p.push_str(extra_params);
        }
        self.add_layer("Convolution", name, &[input], &[output], &p);
        self.write_f32_tagged(weight)?;
        if let Some(b) = bias {
            self.write_f32_raw(b)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_deconv1d(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        out_c: usize,
        k: usize,
        stride: usize,
        pad: usize,
        weight_out_in_k: &[f32],
        bias: &[f32],
    ) -> Result<(), String> {
        let wsize = weight_out_in_k.len();
        self.add_layer(
            "Deconvolution",
            name,
            &[input],
            &[output],
            &format!(
                "0={out_c} 1={k} 11=1 12=1 13=1 14=0 18=0 19=0 2=1 3={stride} 4={pad} 5=1 6={wsize}"
            ),
        );
        self.write_f32_tagged(weight_out_in_k)?;
        self.write_f32_raw(bias)
    }

    pub fn add_conv1d_dw(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        channels: usize,
        k: usize,
        stride: usize,
        weight: &[f32],
    ) -> Result<(), String> {
        let wsize = weight.len();
        self.add_layer(
            "ConvolutionDepthWise",
            name,
            &[input],
            &[output],
            &format!(
                "0={channels} 1={k} 11=1 12=1 13=1 14=0 2=1 3={stride} 4=0 5=0 6={wsize} 7={channels}"
            ),
        );
        self.write_f32_tagged(weight)
    }

    pub fn add_deconv1d_dw(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        channels: usize,
        k: usize,
        stride: usize,
        pad_left: usize,
        pad_right: usize,
        weight: &[f32],
    ) -> Result<(), String> {
        let wsize = weight.len();
        self.add_layer(
            "DeconvolutionDepthWise",
            name,
            &[input],
            &[output],
            &format!(
                "0={channels} 1={k} 11=1 12=1 13=1 14=0 18=0 19=0 2=1 3={stride} 4={pad_left} 5=0 6={wsize} 7={channels} 15={pad_right} 16=0"
            ),
        );
        self.write_f32_tagged(weight)
    }

    pub fn add_snake(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        channels: usize,
        freq: &[f32],
        amp: &[f32],
    ) -> Result<(), String> {
        assert_eq!(freq.len(), channels);
        assert_eq!(amp.len(), channels);
        self.add_layer("Snake", name, &[input], &[output], &format!("0={channels}"));
        let mut coeffs = Vec::with_capacity(channels * 2);
        coeffs.extend_from_slice(freq);
        coeffs.extend_from_slice(amp);
        self.write_f32_raw(&coeffs)
    }

    pub fn finish<P: AsRef<Path>>(mut self, param_path: P) -> Result<(), String> {
        self.bin_writer.flush().map_err(|e| format!("bin flush error: {e}"))?;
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
