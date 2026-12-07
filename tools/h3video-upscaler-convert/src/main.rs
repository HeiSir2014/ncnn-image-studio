use half::f16;
use memmap2::Mmap;
use serde::Deserialize;
use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

const NCNN_FP16_TAG: u32 = 0x01306B47;

#[derive(Deserialize)]
struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

struct Safetensors {
    mmap: Mmap,
    data_start: usize,
    tensors: HashMap<String, TensorInfo>,
}

impl Safetensors {
    fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file).map_err(|e| format!("mmap: {e}"))? };
        if mmap.len() < 8 {
            return Err("file too small".into());
        }
        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_start = 8 + header_len;
        if data_start > mmap.len() {
            return Err("invalid safetensors header length".into());
        }
        let raw: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&mmap[8..data_start]).map_err(|e| format!("json: {e}"))?;
        let mut tensors = HashMap::new();
        for (k, v) in raw {
            if k == "__metadata__" {
                continue;
            }
            let info: TensorInfo =
                serde_json::from_value(v).map_err(|e| format!("tensor {k}: {e}"))?;
            tensors.insert(k, info);
        }
        Ok(Self {
            mmap,
            data_start,
            tensors,
        })
    }

    fn key(&self, name: &str) -> String {
        if self.tensors.contains_key(name) {
            name.to_string()
        } else {
            format!("upscaler.{name}")
        }
    }

    fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name) || self.tensors.contains_key(&format!("upscaler.{name}"))
    }

    fn info(&self, name: &str) -> Result<&TensorInfo, String> {
        let k = self.key(name);
        self.tensors
            .get(&k)
            .ok_or_else(|| format!("missing tensor: {name}"))
    }

    fn bytes(&self, name: &str) -> Result<&[u8], String> {
        let info = self.info(name)?;
        let s = self.data_start + info.data_offsets[0];
        let e = self.data_start + info.data_offsets[1];
        Ok(&self.mmap[s..e])
    }

    fn as_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let info = self.info(name)?;
        let raw = self.bytes(name)?;
        match info.dtype.as_str() {
            "F32" => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()),
            "F16" => Ok(raw
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes(c.try_into().unwrap()).to_f32())
                .collect()),
            "BF16" => Ok(raw
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes(c.try_into().unwrap()) as u32) << 16))
                .collect()),
            other => Err(format!("unsupported dtype {other} for {name}")),
        }
    }

    fn as_f16_bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let info = self.info(name)?;
        if info.dtype == "F16" {
            return Ok(self.bytes(name)?.to_vec());
        }
        let f32s = self.as_f32(name)?;
        let mut out = Vec::with_capacity(f32s.len() * 2);
        for v in f32s {
            out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        Ok(out)
    }
}

struct NcnnWriter {
    layers: Vec<String>,
    blobs: HashMap<String, usize>,
    bin: BufWriter<File>,
}

impl NcnnWriter {
    fn new(bin_path: &Path) -> Result<Self, String> {
        let file = File::create(bin_path).map_err(|e| format!("create {}: {e}", bin_path.display()))?;
        Ok(Self {
            layers: Vec::new(),
            blobs: HashMap::new(),
            bin: BufWriter::with_capacity(4 * 1024 * 1024, file),
        })
    }

    fn reg_blob(&mut self, name: &str) {
        let next = self.blobs.len();
        self.blobs.entry(name.to_string()).or_insert(next);
    }

    fn add_layer(&mut self, op: &str, name: &str, inputs: &[&str], outputs: &[&str], params: &str) {
        for &i in inputs {
            self.reg_blob(i);
        }
        for &o in outputs {
            self.reg_blob(o);
        }
        let mut line = format!("{op} {name} {} {}", inputs.len(), outputs.len());
        for &i in inputs {
            line.push(' ');
            line.push_str(i);
        }
        for &o in outputs {
            line.push(' ');
            line.push_str(o);
        }
        if !params.is_empty() {
            line.push(' ');
            line.push_str(params);
        }
        self.layers.push(line);
    }

    fn write_f32(&mut self, vals: &[f32]) -> Result<(), String> {
        for &v in vals {
            self.bin
                .write_all(&v.to_le_bytes())
                .map_err(|e| format!("write bin: {e}"))?;
        }
        Ok(())
    }

    fn write_fp16_weight(&mut self, st: &Safetensors, name: &str) -> Result<usize, String> {
        let bytes = st.as_f16_bytes(name)?;
        self.bin
            .write_all(&NCNN_FP16_TAG.to_le_bytes())
            .map_err(|e| format!("write tag: {e}"))?;
        self.bin
            .write_all(&bytes)
            .map_err(|e| format!("write weight {name}: {e}"))?;
        Ok(bytes.len() / 2)
    }

    fn add_groupnorm(&mut self, st: &Safetensors, name: &str, inp: &str, out: &str, groups: usize, channels: usize, prefix: &str) -> Result<(), String> {
        self.add_layer(
            "GroupNorm",
            name,
            &[inp],
            &[out],
            &format!("0={groups} 1={channels} 2=1e-05 3=1"),
        );
        self.write_f32(&st.as_f32(&format!("{prefix}.weight"))?)?;
        self.write_f32(&st.as_f32(&format!("{prefix}.bias"))?)?;
        Ok(())
    }

    fn add_conv3d(&mut self, st: &Safetensors, name: &str, inp: &str, out: &str, prefix: &str, pad: (usize, usize, usize)) -> Result<(), String> {
        let info = st.info(&format!("{prefix}.weight"))?;
        let out_c = info.shape[0];
        let kd = info.shape[2];
        let kh = info.shape[3];
        let kw = info.shape[4];
        let wsize = self.write_fp16_weight(st, &format!("{prefix}.weight"))?;
        self.write_f32(&st.as_f32(&format!("{prefix}.bias"))?)?;
        self.add_layer(
            "Convolution3D",
            name,
            &[inp],
            &[out],
            &format!(
                "0={out_c} 1={kw} 11={kh} 21={kd} 2=1 12=1 22=1 3=1 13=1 23=1 4={} 14={} 24={} 5=1 6={wsize}",
                pad.2, pad.1, pad.0
            ),
        );
        Ok(())
    }

    fn add_linear(&mut self, st: &Safetensors, name: &str, inp: &str, out: &str, prefix: &str) -> Result<(), String> {
        let info = st.info(&format!("{prefix}.weight"))?;
        let out_f = info.shape[0];
        let wsize = self.write_fp16_weight(st, &format!("{prefix}.weight"))?;
        self.write_f32(&st.as_f32(&format!("{prefix}.bias"))?)?;
        self.add_layer(
            "InnerProduct",
            name,
            &[inp],
            &[out],
            &format!("0={out_f} 1=1 2={wsize}"),
        );
        Ok(())
    }

    fn add_temporal_dwconv3d(&mut self, st: &Safetensors, name: &str, inp: &str, out: &str, prefix: &str) -> Result<(), String> {
        let info = st.info(&format!("{prefix}.weight"))?;
        let channels = info.shape[0];
        let kd = info.shape[2];
        let pad_d = kd / 2;
        self.write_f32(&st.as_f32(&format!("{prefix}.weight"))?)?;
        self.write_f32(&st.as_f32(&format!("{prefix}.bias"))?)?;
        self.add_layer(
            "TemporalDWConv3D",
            name,
            &[inp],
            &[out],
            &format!("0={channels} 1={kd} 2={pad_d}"),
        );
        Ok(())
    }

    fn write_fp16_slice(&mut self, bytes: &[u8]) -> Result<usize, String> {
        self.bin
            .write_all(&NCNN_FP16_TAG.to_le_bytes())
            .map_err(|e| format!("write tag: {e}"))?;
        self.bin
            .write_all(bytes)
            .map_err(|e| format!("write weight slice: {e}"))?;
        Ok(bytes.len() / 2)
    }

    fn add_conv2d_from_3d(&mut self, st: &Safetensors, name: &str, inp: &str, out: &str, prefix: &str, pad: usize) -> Result<(), String> {
        let info = st.info(&format!("{prefix}.weight"))?;
        let out_c = info.shape[0];
        let in_c = info.shape[1];
        let kd = info.shape[2];
        let kh = info.shape[3];
        let kw = info.shape[4];
        let center_d = kd / 2;
        let full = st.as_f16_bytes(&format!("{prefix}.weight"))?;
        let hw_bytes = kh * kw * 2;
        let mut sliced = Vec::with_capacity(out_c * in_c * hw_bytes);
        for oc in 0..out_c {
            for ic in 0..in_c {
                let off = ((oc * in_c + ic) * kd + center_d) * hw_bytes;
                sliced.extend_from_slice(&full[off..off + hw_bytes]);
            }
        }
        let wsize = self.write_fp16_slice(&sliced)?;
        self.write_f32(&st.as_f32(&format!("{prefix}.bias"))?)?;
        self.add_layer(
            "Convolution",
            name,
            &[inp],
            &[out],
            &format!("0={out_c} 1={kw} 11={kh} 2=1 12=1 3=1 13=1 4={pad} 14={pad} 5=1 6={wsize}"),
        );
        Ok(())
    }

    fn add_temporal_center_scale(&mut self, st: &Safetensors, name: &str, inp: &str, out: &str, prefix: &str) -> Result<(), String> {
        let info = st.info(&format!("{prefix}.weight"))?;
        let channels = info.shape[0];
        let kd = info.shape[2];
        let center_d = kd / 2;
        let full = st.as_f32(&format!("{prefix}.weight"))?;
        let mut scale = Vec::with_capacity(channels);
        for c in 0..channels {
            scale.push(full[c * kd + center_d]);
        }
        self.write_f32(&scale)?;
        self.write_f32(&st.as_f32(&format!("{prefix}.bias"))?)?;
        self.add_layer(
            "Scale",
            name,
            &[inp],
            &[out],
            &format!("0={channels} 1=1"),
        );
        Ok(())
    }

    fn finish(mut self, param_path: &Path) -> Result<(), String> {
        self.bin.flush().map_err(|e| format!("flush bin: {e}"))?;
        let mut pf = BufWriter::new(
            File::create(param_path).map_err(|e| format!("create {}: {e}", param_path.display()))?,
        );
        writeln!(pf, "7767517").map_err(|e| format!("write param: {e}"))?;
        writeln!(pf, "{} {}", self.layers.len(), self.blobs.len())
            .map_err(|e| format!("write param: {e}"))?;
        for l in &self.layers {
            writeln!(pf, "{l}").map_err(|e| format!("write param: {e}"))?;
        }
        pf.flush().map_err(|e| format!("flush param: {e}"))?;
        Ok(())
    }
}

fn emit_blocks(
    w: &mut NcnnWriter,
    st: &Safetensors,
    section: &str,
    channels: usize,
    mut cur: String,
    emb_act: &str,
    is_2d: bool,
) -> Result<String, String> {
    // Count blocks in section
    let mut n_blocks = 0;
    while st.has(&format!("{section}.{n_blocks}.in_layers.0.weight"))
        || st.has(&format!("{section}.{n_blocks}.dwconv.weight"))
    {
        n_blocks += 1;
    }
    let mut res_indices = Vec::new();
    for b in 0..n_blocks {
        if st.has(&format!("{section}.{b}.in_layers.0.weight")) {
            res_indices.push(b);
        }
    }
    // Split emb_act once for all ResBlocks
    let emb_outs: Vec<String> = res_indices
        .iter()
        .map(|b| format!("{section}_emb_{b}"))
        .collect();
    let emb_refs: Vec<&str> = emb_outs.iter().map(|s| s.as_str()).collect();
    w.add_layer("Split", &format!("{section}_emb_split"), &[emb_act], &emb_refs, "");

    let mut res_cursor = 0;
    for b in 0..n_blocks {
        let pfx = format!("{section}.{b}");
        if st.has(&format!("{pfx}.in_layers.0.weight")) {
            let x_res = format!("{section}_{b}_res");
            let x_br = format!("{section}_{b}_br");
            w.add_layer("Split", &format!("{section}_{b}_split"), &[&cur], &[&x_res, &x_br], "");

            let gn1 = format!("{section}_{b}_gn1");
            let sw1 = format!("{section}_{b}_sw1");
            let c1 = format!("{section}_{b}_c1");
            let gn2 = format!("{section}_{b}_gn2");
            w.add_groupnorm(st, &format!("{section}_{b}_in_gn"), &x_br, &gn1, 32, channels, &format!("{pfx}.in_layers.0"))?;
            w.add_layer("Swish", &format!("{section}_{b}_in_sw"), &[&gn1], &[&sw1], "");
            if is_2d {
                w.add_conv2d_from_3d(st, &format!("{section}_{b}_in_c"), &sw1, &c1, &format!("{pfx}.in_layers.2"), 1)?;
            } else {
                w.add_conv3d(st, &format!("{section}_{b}_in_c"), &sw1, &c1, &format!("{pfx}.in_layers.2"), (1, 1, 1))?;
            }
            w.add_groupnorm(st, &format!("{section}_{b}_out_gn"), &c1, &gn2, 32, channels, &format!("{pfx}.out_norm"))?;

            let emb_proj = format!("{section}_{b}_emb_proj");
            let sc_raw = format!("{section}_{b}_sc_raw");
            let sh = format!("{section}_{b}_sh");
            let sc = format!("{section}_{b}_sc");
            w.add_linear(st, &format!("{section}_{b}_emb_fc"), &emb_outs[res_cursor], &emb_proj, &format!("{pfx}.emb_layers.1"))?;
            res_cursor += 1;
            w.add_layer("Slice", &format!("{section}_{b}_emb_slice"), &[&emb_proj], &[&sc_raw, &sh], &format!("-23300=2,{channels},-233 1=0"));
            w.add_layer("BinaryOp", &format!("{section}_{b}_sc_add1"), &[&sc_raw], &[&sc], "0=0 1=1 2=1.000000");

            let mod_mul = format!("{section}_{b}_mod_mul");
            let mod_add = format!("{section}_{b}_mod_add");
            let sw2 = format!("{section}_{b}_sw2");
            let c2 = format!("{section}_{b}_c2");
            let out = format!("{section}_{b}_out");
            w.add_layer("BinaryOp", &format!("{section}_{b}_mul"), &[&gn2, &sc], &[&mod_mul], "0=2");
            w.add_layer("BinaryOp", &format!("{section}_{b}_add"), &[&mod_mul, &sh], &[&mod_add], "0=0");
            w.add_layer("Swish", &format!("{section}_{b}_out_sw"), &[&mod_add], &[&sw2], "");
            if is_2d {
                w.add_conv2d_from_3d(st, &format!("{section}_{b}_out_c"), &sw2, &c2, &format!("{pfx}.out_layers.2"), 1)?;
            } else {
                w.add_conv3d(st, &format!("{section}_{b}_out_c"), &sw2, &c2, &format!("{pfx}.out_layers.2"), (1, 1, 1))?;
            }
            w.add_layer("BinaryOp", &format!("{section}_{b}_res_add"), &[&x_res, &c2], &[&out], "0=0");
            cur = out;
        } else if st.has(&format!("{pfx}.dwconv.weight")) {
            let x_res = format!("{section}_{b}_res");
            let x_br = format!("{section}_{b}_br");
            w.add_layer("Split", &format!("{section}_{b}_split"), &[&cur], &[&x_res, &x_br], "");

            let gn = format!("{section}_{b}_tgn");
            let sw = format!("{section}_{b}_tsw");
            let dw = format!("{section}_{b}_tdw");
            let pw = format!("{section}_{b}_tpw");
            let out = format!("{section}_{b}_out");
            w.add_groupnorm(st, &format!("{section}_{b}_t_gn"), &x_br, &gn, 32, channels, &format!("{pfx}.norm"))?;
            w.add_layer("Swish", &format!("{section}_{b}_t_sw"), &[&gn], &[&sw], "");
            if is_2d {
                w.add_temporal_center_scale(st, &format!("{section}_{b}_t_dw"), &sw, &dw, &format!("{pfx}.dwconv"))?;
                w.add_conv2d_from_3d(st, &format!("{section}_{b}_t_pw"), &dw, &pw, &format!("{pfx}.pwconv"), 0)?;
            } else {
                w.add_temporal_dwconv3d(st, &format!("{section}_{b}_t_dw"), &sw, &dw, &format!("{pfx}.dwconv"))?;
                w.add_conv3d(st, &format!("{section}_{b}_t_pw"), &dw, &pw, &format!("{pfx}.pwconv"), (0, 0, 0))?;
            }
            w.add_layer("BinaryOp", &format!("{section}_{b}_t_add"), &[&x_res, &pw], &[&out], "0=0");
            cur = out;
        } else {
            return Err(format!("unexpected block type at {pfx}"));
        }
    }
    Ok(cur)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        return Err(format!("Usage: {} <input.safetensors> <output_dir>", args[0]));
    }
    let input_path = Path::new(&args[1]);
    let out_dir = Path::new(&args[2]);
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;

    let st = Safetensors::open(input_path)?;
    let conv_in_info = st.info("conv_in.weight")?;
    let channels = conv_in_info.shape[0];
    let in_channels = conv_in_info.shape[1];
    eprintln!(
        "Loaded {}: in_channels={in_channels}, channels={channels}, tensors={}",
        input_path.display(),
        st.tensors.len()
    );

    // 1. upscaler_in.ncnn.{param,bin}: conv_in + embed + in_blocks
    {
        let mut w = NcnnWriter::new(&out_dir.join("upscaler_in.ncnn.bin"))?;
        w.add_layer("Input", "in0", &[], &["in0"], "");
        w.add_layer("Input", "scale_in", &[], &["scale_in"], "");

        w.add_linear(&st, "embed_0", "scale_in", "emb_h0", "embed.0")?;
        w.add_layer("Swish", "embed_1", &["emb_h0"], &["emb_h1"], "");
        w.add_linear(&st, "embed_2", "emb_h1", "emb_h2", "embed.2")?;
        w.add_layer("Swish", "embed_act", &["emb_h2"], &["emb_act"], "");

        w.add_conv3d(&st, "conv_in", "in0", "h_in", "conv_in", (1, 1, 1))?;
        let out_blob = emit_blocks(&mut w, &st, "in_blocks", channels, "h_in".into(), "emb_act", false)?;
        w.add_layer("Noop", "out0_alias", &[&out_blob], &["out0"], "");
        w.finish(&out_dir.join("upscaler_in.ncnn.param"))?;
        eprintln!("Wrote upscaler_in.ncnn.{{param,bin}}");
    }

    // 2. upscaler_out.ncnn.{param,bin}: embed + out_blocks + norm_out + conv_out
    {
        let mut w = NcnnWriter::new(&out_dir.join("upscaler_out.ncnn.bin"))?;
        w.add_layer("Input", "in0", &[], &["in0"], "");
        w.add_layer("Input", "scale_in", &[], &["scale_in"], "");

        w.add_linear(&st, "embed_0", "scale_in", "emb_h0", "embed.0")?;
        w.add_layer("Swish", "embed_1", &["emb_h0"], &["emb_h1"], "");
        w.add_linear(&st, "embed_2", "emb_h1", "emb_h2", "embed.2")?;
        w.add_layer("Swish", "embed_act", &["emb_h2"], &["emb_act"], "");

        let out_blob = emit_blocks(&mut w, &st, "out_blocks", channels, "in0".into(), "emb_act", false)?;
        w.add_groupnorm(&st, "norm_out", &out_blob, "norm_out_h", 32, channels, "norm_out")?;
        w.add_layer("Swish", "swish_out", &["norm_out_h"], &["swish_out_h"], "");
        w.add_conv3d(&st, "conv_out", "swish_out_h", "out0", "conv_out", (1, 1, 1))?;
        w.finish(&out_dir.join("upscaler_out.ncnn.param"))?;
        eprintln!("Wrote upscaler_out.ncnn.{{param,bin}}");
    }

    // 3. upscaler_in_2d.ncnn.{param,bin}: exact T=1 2D slice (3x smaller & uses 2D FP16 CoopMat!)
    {
        let mut w = NcnnWriter::new(&out_dir.join("upscaler_in_2d.ncnn.bin"))?;
        w.add_layer("Input", "in0", &[], &["in0"], "");
        w.add_layer("Input", "scale_in", &[], &["scale_in"], "");

        w.add_linear(&st, "embed_0", "scale_in", "emb_h0", "embed.0")?;
        w.add_layer("Swish", "embed_1", &["emb_h0"], &["emb_h1"], "");
        w.add_linear(&st, "embed_2", "emb_h1", "emb_h2", "embed.2")?;
        w.add_layer("Swish", "embed_act", &["emb_h2"], &["emb_act"], "");

        w.add_conv2d_from_3d(&st, "conv_in", "in0", "h_in", "conv_in", 1)?;
        let out_blob = emit_blocks(&mut w, &st, "in_blocks", channels, "h_in".into(), "emb_act", true)?;
        w.add_layer("Noop", "out0_alias", &[&out_blob], &["out0"], "");
        w.finish(&out_dir.join("upscaler_in_2d.ncnn.param"))?;
        eprintln!("Wrote upscaler_in_2d.ncnn.{{param,bin}}");
    }

    // 4. upscaler_out_2d.ncnn.{param,bin}: exact T=1 2D slice
    {
        let mut w = NcnnWriter::new(&out_dir.join("upscaler_out_2d.ncnn.bin"))?;
        w.add_layer("Input", "in0", &[], &["in0"], "");
        w.add_layer("Input", "scale_in", &[], &["scale_in"], "");

        w.add_linear(&st, "embed_0", "scale_in", "emb_h0", "embed.0")?;
        w.add_layer("Swish", "embed_1", &["emb_h0"], &["emb_h1"], "");
        w.add_linear(&st, "embed_2", "emb_h1", "emb_h2", "embed.2")?;
        w.add_layer("Swish", "embed_act", &["emb_h2"], &["emb_act"], "");

        let out_blob = emit_blocks(&mut w, &st, "out_blocks", channels, "in0".into(), "emb_act", true)?;
        w.add_groupnorm(&st, "norm_out", &out_blob, "norm_out_h", 32, channels, "norm_out")?;
        w.add_layer("Swish", "swish_out", &["norm_out_h"], &["swish_out_h"], "");
        w.add_conv2d_from_3d(&st, "conv_out", "swish_out_h", "out0", "conv_out", 1)?;
        w.finish(&out_dir.join("upscaler_out_2d.ncnn.param"))?;
        eprintln!("Wrote upscaler_out_2d.ncnn.{{param,bin}}");
    }

    Ok(())
}
