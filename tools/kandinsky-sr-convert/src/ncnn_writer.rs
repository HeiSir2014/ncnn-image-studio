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
    Q8Sq,
    Q4Sq,
}

impl QuantMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "fp16" | "f16" => Ok(Self::Fp16),
            "q8" | "q8_0" => Ok(Self::Q8),
            "q8sq" | "q8_sq" => Ok(Self::Q8Sq),
            "q4sq" | "q4_sq" => Ok(Self::Q4Sq),
            other => Err(format!(
                "unsupported quant mode '{other}' (expected fp16, q8, q8sq, q4sq)"
            )),
        }
    }
}

#[derive(Default, Debug)]
pub struct QuantStats {
    pub layers: usize,
    pub min_cos: f64,
    pub min_cos_layer: String,
    pub sum_cos: f64,
}

impl QuantStats {
    pub fn new() -> Self {
        Self {
            layers: 0,
            min_cos: 1.0,
            min_cos_layer: String::new(),
            sum_cos: 0.0,
        }
    }

    pub fn record(&mut self, name: &str, cos: f64) {
        self.layers += 1;
        self.sum_cos += cos;
        if cos < self.min_cos {
            self.min_cos = cos;
            self.min_cos_layer = name.to_string();
        }
    }

    pub fn report(&self, label: &str) {
        if self.layers > 0 {
            println!(
                "  [QuantStats:{label}] {} layers | avg_cos={:.6} | min_cos={:.6} ({})",
                self.layers,
                self.sum_cos / self.layers as f64,
                self.min_cos,
                self.min_cos_layer
            );
        }
    }
}

pub struct NcnnGraph {
    layers: Vec<String>,
    blobs: HashSet<String>,
    bin_writer: BufWriter<File>,
    pub stats: QuantStats,
}

impl NcnnGraph {
    pub fn create<P: AsRef<Path>>(bin_path: P) -> Result<Self, String> {
        let f = File::create(bin_path.as_ref())
            .map_err(|e| format!("failed to create {}: {e}", bin_path.as_ref().display()))?;
        Ok(Self {
            layers: Vec::new(),
            blobs: HashSet::new(),
            bin_writer: BufWriter::with_capacity(16 * 1024 * 1024, f),
            stats: QuantStats::new(),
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

    pub fn write_f32_raw(&mut self, data: &[f32]) -> Result<(), String> {
        let mut buf = Vec::with_capacity(data.len() * 4);
        for &v in data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.bin_writer
            .write_all(&buf)
            .map_err(|e| format!("bin write error: {e}"))
    }

    pub fn write_f16_tagged(&mut self, data: &[f32]) -> Result<(), String> {
        self.bin_writer
            .write_all(&NCNN_WEIGHT_TAG_FP16.to_le_bytes())
            .map_err(|e| format!("bin write error: {e}"))?;
        let mut buf = Vec::with_capacity(data.len() * 2 + 2);
        for &v in data {
            let h = f16::from_f32(v.clamp(-65504.0, 65504.0));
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
        use_fp16: bool,
    ) -> Result<(), String> {
        assert_eq!(weight.len(), out_dim * in_dim, "gemm {name} weight mismatch");
        if let Some(b) = bias {
            assert_eq!(b.len(), out_dim, "gemm {name} bias mismatch");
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
            QuantMode::Fp16 => self.add_gemm(name, input, output, out_dim, in_dim, weight, None, true),
            QuantMode::Q8 => self.add_quant_gemm_q8(name, input, output, out_dim, in_dim, weight),
            QuantMode::Q8Sq => self.add_quant_gemm_q8_sq(name, input, output, out_dim, in_dim, weight),
            QuantMode::Q4Sq => self.add_quant_gemm_q4_sq(name, input, output, out_dim, in_dim, weight),
        }
    }

    /// QuantGemm Q8_SQ (qtype=6, group_size=32): SmoothQuant W8A8
    pub fn add_quant_gemm_q8_sq(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        out_dim: usize,
        in_dim: usize,
        weight: &[f32],
    ) -> Result<(), String> {
        assert_eq!(weight.len(), out_dim * in_dim);
        assert!(
            out_dim % 4 == 0 && in_dim % 64 == 0,
            "quant_gemm_q8_sq {name} dims must be N%4==0, K%64==0 (got N={out_dim}, K={in_dim})"
        );
        self.add_layer(
            "QuantGemm",
            name,
            &[input],
            &[output],
            &format!("0=6 1={out_dim} 2={in_dim} 3=32"),
        );

        let mut qdata = vec![0u8; out_dim * in_dim];
        let mut scales = vec![0u8; out_dim * 4];
        let smooth_bytes: Vec<u8> = (0..in_dim).flat_map(|_| 1.0f32.to_le_bytes()).collect();

        let (dot, n_orig, n_rec) = qdata
            .par_chunks_mut(in_dim)
            .zip(scales.par_chunks_mut(4))
            .enumerate()
            .map(|(n, (q_row, sc_bytes))| {
                let w_row = &weight[n * in_dim..(n + 1) * in_dim];
                let mut rmax = 0.0f32;
                for &v in w_row {
                    let a = v.abs();
                    if a > rmax {
                        rmax = a;
                    }
                }
                let sc = if rmax > 0.0 { rmax / 127.0 } else { 0.0 };
                let inv_sc = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                sc_bytes.copy_from_slice(&sc.to_le_bytes());

                let mut r_dot = 0.0f64;
                let mut r_no = 0.0f64;
                let mut r_nr = 0.0f64;
                for c in 0..in_dim {
                    let orig = w_row[c];
                    let q = (orig * inv_sc).round().clamp(-127.0, 127.0) as i8;
                    q_row[c] = q as u8;
                    let rec = (q as f32) * sc;
                    r_dot += (orig as f64) * (rec as f64);
                    r_no += (orig as f64) * (orig as f64);
                    r_nr += (rec as f64) * (rec as f64);
                }
                (r_dot, r_no, r_nr)
            })
            .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));

        let cos = if n_orig > 0.0 && n_rec > 0.0 {
            dot / (n_orig.sqrt() * n_rec.sqrt())
        } else {
            1.0
        };
        self.stats.record(name, cos);

        self.bin_writer.write_all(&qdata).map_err(|e| format!("bin write q8sq qdata: {e}"))?;
        self.bin_writer.write_all(&scales).map_err(|e| format!("bin write q8sq scales: {e}"))?;
        self.bin_writer.write_all(&smooth_bytes).map_err(|e| format!("bin write q8sq smooth: {e}"))
    }

    /// QuantGemm Q4_SQ (qtype=5, group_size=32): SmoothQuant W4A8
    pub fn add_quant_gemm_q4_sq(
        &mut self,
        name: &str,
        input: &str,
        output: &str,
        out_dim: usize,
        in_dim: usize,
        weight: &[f32],
    ) -> Result<(), String> {
        assert_eq!(weight.len(), out_dim * in_dim);
        assert!(out_dim % 4 == 0 && in_dim % 64 == 0);
        self.add_layer(
            "QuantGemm",
            name,
            &[input],
            &[output],
            &format!("0=5 1={out_dim} 2={in_dim} 3=32"),
        );

        let groups = in_dim / 32;
        let q_stride = in_dim / 2;
        let mut qdata = vec![0u8; out_dim * q_stride];
        let mut sub_scales = vec![0u8; out_dim * groups];
        let mut scales = vec![0u8; out_dim * 4];
        let smooth_bytes: Vec<u8> = (0..in_dim).flat_map(|_| 1.0f32.to_le_bytes()).collect();

        let (dot, n_orig, n_rec) = qdata
            .par_chunks_mut(q_stride)
            .zip(sub_scales.par_chunks_mut(groups))
            .zip(scales.par_chunks_mut(4))
            .enumerate()
            .map(|(n, ((q_row, ss_row), sc_bytes))| {
                let w_row = &weight[n * in_dim..(n + 1) * in_dim];
                let mut rmax = 0.0f32;
                for &v in w_row {
                    let a = v.abs();
                    if a > rmax {
                        rmax = a;
                    }
                }
                let row_sc = if rmax > 0.0 { rmax / 126.0 } else { 0.0 };
                sc_bytes.copy_from_slice(&row_sc.to_le_bytes());

                let mut r_dot = 0.0f64;
                let mut r_no = 0.0f64;
                let mut r_nr = 0.0f64;
                for g in 0..groups {
                    let gbase = g * 32;
                    let mut gmax = 0.0f32;
                    for i in 0..32 {
                        let a = w_row[gbase + i].abs();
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
                            for i in 0..32 {
                                let v = w_row[gbase + i];
                                let q = (v * inv_gsc).round().clamp(-7.0, 7.0);
                                let d = (v - q * gsc) as f64;
                                e += d * d;
                            }
                            if e < best_err {
                                best_err = e;
                                best = cand;
                            }
                        }
                        best
                    };
                    ss_row[g] = best_ss as u8;
                    let gsc = row_sc * (best_ss as f32);
                    let inv_gsc = if gsc > 0.0 { 1.0 / gsc } else { 0.0 };

                    let qbase = g * 16;
                    for p in 0..16 {
                        let c0 = gbase + p * 2;
                        let c1 = c0 + 1;
                        let q0 = (w_row[c0] * inv_gsc).round().clamp(-7.0, 7.0) as i32;
                        let q1 = (w_row[c1] * inv_gsc).round().clamp(-7.0, 7.0) as i32;
                        q_row[qbase + p] =
                            (((q0 + 8) as u8) & 0x0F) | ((((q1 + 8) as u8) & 0x0F) << 4);
                        let o0 = w_row[c0] as f64;
                        let o1 = w_row[c1] as f64;
                        let r0 = (q0 as f32 * gsc) as f64;
                        let r1 = (q1 as f32 * gsc) as f64;
                        r_dot += o0 * r0 + o1 * r1;
                        r_no += o0 * o0 + o1 * o1;
                        r_nr += r0 * r0 + r1 * r1;
                    }
                }
                (r_dot, r_no, r_nr)
            })
            .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));

        let cos = if n_orig > 0.0 && n_rec > 0.0 {
            dot / (n_orig.sqrt() * n_rec.sqrt())
        } else {
            1.0
        };
        self.stats.record(name, cos);

        self.bin_writer.write_all(&qdata).map_err(|e| format!("bin write q4sq qdata: {e}"))?;
        self.bin_writer.write_all(&sub_scales).map_err(|e| format!("bin write q4sq ss: {e}"))?;
        self.bin_writer.write_all(&scales).map_err(|e| format!("bin write q4sq scales: {e}"))?;
        self.bin_writer.write_all(&smooth_bytes).map_err(|e| format!("bin write q4sq smooth: {e}"))
    }

    /// QuantGemm Q8_0 (qtype=1, group_size=32)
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

        let (dot, n_orig, n_rec) = qdata
            .par_chunks_mut(in_dim)
            .zip(scales.par_chunks_mut(groups * 2))
            .enumerate()
            .map(|(n, (q_row, s_row))| {
                let w_row = &weight[n * in_dim..(n + 1) * in_dim];
                let mut r_dot = 0.0f64;
                let mut r_no = 0.0f64;
                let mut r_nr = 0.0f64;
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
                    let sc_eff = sc_f16.to_f32();
                    let sc_bytes = sc_f16.to_le_bytes();
                    s_row[g * 2] = sc_bytes[0];
                    s_row[g * 2 + 1] = sc_bytes[1];
                    for i in 0..32 {
                        let orig = w_row[base + i];
                        let q = (orig * inv_sc).round().clamp(-127.0, 127.0) as i8;
                        q_row[base + i] = q as u8;
                        let rec = (q as f32) * sc_eff;
                        r_dot += (orig as f64) * (rec as f64);
                        r_no += (orig as f64) * (orig as f64);
                        r_nr += (rec as f64) * (rec as f64);
                    }
                }
                (r_dot, r_no, r_nr)
            })
            .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));

        let cos = if n_orig > 0.0 && n_rec > 0.0 {
            dot / (n_orig.sqrt() * n_rec.sqrt())
        } else {
            1.0
        };
        self.stats.record(name, cos);

        self.bin_writer.write_all(&qdata).map_err(|e| format!("bin write q8 qdata: {e}"))?;
        self.bin_writer.write_all(&scales).map_err(|e| format!("bin write q8 scales: {e}"))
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
        stride: usize,
        pad: usize,
        weight: &[f32],
        bias: &[f32],
        use_fp16: bool,
    ) -> Result<(), String> {
        let wsize = weight.len();
        let params = if stride == 1 {
            format!("0={out_c} 1={kernel} 4={pad} 5=1 6={wsize}")
        } else {
            format!("0={out_c} 1={kernel} 3={stride} 4={pad} 5=1 6={wsize}")
        };
        self.add_layer("Convolution", name, &[input], &[output], &params);
        if use_fp16 {
            self.write_f16_tagged(weight)?;
        } else {
            self.write_f32_tagged(weight)?;
        }
        self.write_f32_raw(bias)
    }

    pub fn finish<P: AsRef<Path>>(mut self, param_path: P) -> Result<QuantStats, String> {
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
        Ok(self.stats)
    }
}
