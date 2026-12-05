use crate::ncnn_writer::{NcnnGraph, QuantMode};
use crate::safetensors::SafeTensorsFile;
use rayon::prelude::*;
use std::fs;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DitQuantMode {
    Bf16,
    Q8,
    /// Diffusion-Aware Dynamic: first 2 & last 2 blocks Q8_0, middle 28 blocks Q4_1.
    Q4Dynamic,
    /// All 32 blocks Q4_1.
    Q4All,
}

impl DitQuantMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "bf16" => Ok(Self::Bf16),
            "q8" | "q8_0" => Ok(Self::Q8),
            "q4" | "q4_1" | "q4_dynamic" | "dynamic" => Ok(Self::Q4Dynamic),
            "q4_all" | "q4-all" => Ok(Self::Q4All),
            other => Err(format!(
                "unsupported --dit-quant '{other}' (expected bf16, q8, q4, q4-all)"
            )),
        }
    }

    fn block_quant(&self, block_idx: usize, num_blocks: usize) -> QuantMode {
        match self {
            Self::Bf16 => QuantMode::Bf16,
            Self::Q8 => QuantMode::Q8,
            Self::Q4All => QuantMode::Q4,
            Self::Q4Dynamic => {
                if block_idx < 2 || block_idx + 2 >= num_blocks {
                    QuantMode::Q8
                } else {
                    QuantMode::Q4
                }
            }
        }
    }
}

pub struct LoraSpec {
    pub file: SafeTensorsFile,
    pub scale: f32,
}

impl LoraSpec {
    fn find_pair(
        &self,
        block_idx: usize,
        slots: &[&str],
    ) -> Option<(String, String, Option<String>)> {
        let prefixes = [
            format!("diffusion_model.transformer_blocks.{block_idx}."),
            format!("transformer.transformer_blocks.{block_idx}."),
            format!("transformer_blocks.{block_idx}."),
            format!("lora_unet_transformer_blocks_{block_idx}_"),
        ];
        for pref in &prefixes {
            for slot in slots {
                let base = if pref.ends_with('_') {
                    format!("{pref}{}", slot.replace('.', "_"))
                } else {
                    format!("{pref}{slot}")
                };
                for (a_sfx, b_sfx) in [
                    (".lora_A.weight", ".lora_B.weight"),
                    (".lora_down.weight", ".lora_up.weight"),
                ] {
                    let ak = format!("{base}{a_sfx}");
                    let bk = format!("{base}{b_sfx}");
                    if self.file.has(&ak) && self.file.has(&bk) {
                        let alpha_k = format!("{base}.alpha");
                        let alpha = if self.file.has(&alpha_k) {
                            Some(alpha_k)
                        } else {
                            None
                        };
                        return Some((ak, bk, alpha));
                    }
                }
            }
        }
        None
    }

    fn apply_linear(
        &self,
        w: &mut [f32],
        out_dim: usize,
        in_dim: usize,
        block_idx: usize,
        slots: &[&str],
    ) -> Result<bool, String> {
        let Some((ak, bk, alpha_k)) = self.find_pair(block_idx, slots) else {
            return Ok(false);
        };
        let (sa, a) = self.file.read_f32(&ak)?;
        let (sb, b) = self.file.read_f32(&bk)?;
        if sa.len() != 2 || sb.len() != 2 {
            return Err(format!("LoRA rank mismatch for {ak}/{bk}"));
        }
        let rank = sa[0];
        if sa[1] != in_dim || sb[0] != out_dim || sb[1] != rank {
            return Err(format!(
                "LoRA shape mismatch for {ak} ({sa:?}) / {bk} ({sb:?}), expected [{out_dim},{in_dim}]"
            ));
        }
        let alpha = if let Some(ak_alpha) = alpha_k {
            let (_, av) = self.file.read_f32(&ak_alpha)?;
            av.first().copied().unwrap_or(rank as f32)
        } else {
            rank as f32
        };
        let factor = self.scale * (alpha / rank as f32);
        w.par_chunks_mut(in_dim).enumerate().for_each(|(n, row)| {
            let b_row = &b[n * rank..(n + 1) * rank];
            for r in 0..rank {
                let br = b_row[r] * factor;
                if br == 0.0 {
                    continue;
                }
                let a_row = &a[r * in_dim..(r + 1) * in_dim];
                for k in 0..in_dim {
                    row[k] += br * a_row[k];
                }
            }
        });
        Ok(true)
    }
}

fn find_key(st: &SafeTensorsFile, candidates: &[&str]) -> Result<String, String> {
    for &c in candidates {
        if st.has(c) {
            return Ok(c.to_string());
        }
        let prefixed = format!("model.diffusion_model.{c}");
        if st.has(&prefixed) {
            return Ok(prefixed);
        }
    }
    Err(format!("missing required tensor (tried: {:?})", candidates))
}

fn read_weight_2d(
    st: &SafeTensorsFile,
    candidates: &[&str],
    out_dim: usize,
    in_dim: usize,
) -> Result<Vec<f32>, String> {
    let key = find_key(st, candidates)?;
    let (shape, data) = st.read_f32(&key)?;
    if shape != [out_dim, in_dim] {
        return Err(format!(
            "tensor {key} shape mismatch: got {shape:?}, expected [{out_dim}, {in_dim}]"
        ));
    }
    Ok(data)
}

fn read_weight_1d(st: &SafeTensorsFile, candidates: &[&str], dim: usize) -> Result<Vec<f32>, String> {
    let key = find_key(st, candidates)?;
    let (shape, data) = st.read_f32(&key)?;
    let total: usize = shape.iter().product();
    if total != dim {
        return Err(format!(
            "tensor {key} len mismatch: got {total}, expected {dim}"
        ));
    }
    Ok(data)
}

fn add_gemm_const_m(
    g: &mut NcnnGraph,
    name: &str,
    input: &str,
    output: &str,
    m: usize,
    out_dim: usize,
    in_dim: usize,
    weight: &[f32],
) -> Result<(), String> {
    assert_eq!(weight.len(), out_dim * in_dim);
    g.add_layer(
        "Gemm",
        name,
        &[input],
        &[output],
        &format!("3=1 5=1 6=1 7={m} 8={out_dim} 9={in_dim} 10=-1"),
    );
    g.write_bf16_tagged(weight)
}

pub fn convert_transformer(
    dit_path: &Path,
    out_dir: &Path,
    quant: DitQuantMode,
    loras: &[LoraSpec],
) -> Result<(), String> {
    let t0 = Instant::now();
    println!(
        "[Transformer] Loading {} (quant={:?}, loras={})",
        dit_path.display(),
        quant,
        loras.len()
    );
    let st = SafeTensorsFile::open(dit_path)?;
    let tr_dir = out_dir.join("transformer");
    fs::create_dir_all(&tr_dir).map_err(|e| format!("mkdir {}: {e}", tr_dir.display()))?;

    // ------------------------------------------------------------------
    // 1. transformer/input.ncnn.{param,bin}
    // ------------------------------------------------------------------
    {
        let mut g = NcnnGraph::create(tr_dir.join("input.ncnn.bin"))?;
        g.add_input("in0", "in0");
        g.add_input("in1", "in1");
        g.add_input("in2", "in2");
        g.add_layer("Split", "splitncnn_0", &["in2"], &["3", "4"], "");

        let img_in = read_weight_2d(&st, &["img_in.weight"], 4096, 64)?;
        g.add_gemm("gemm_0", "in0", "5", 4096, 64, &img_in, None, true)?;

        let mut txt_norm = read_weight_1d(&st, &["txt_in.text_norm.weight", "txt_norm.weight"], 4096)?;
        // Qwen-Image-2.1 txt_in.text_norm uses zero-centered RMSNorm: (1 + w) * rmsnorm(x)
        for v in &mut txt_norm {
            *v += 1.0;
        }
        g.add_rmsnorm("rmsn_7", "in1", "6", 4096, 1e-6, &txt_norm)?;

        let txt_in_1 = read_weight_2d(&st, &["txt_in.in_layer.weight"], 4096, 4096)?;
        g.add_gemm("gemm_1", "6", "7", 4096, 4096, &txt_in_1, None, true)?;
        g.add_layer("GELU", "gelu_6", &["7"], &["8"], "0=1");

        let txt_in_2 = read_weight_2d(&st, &["txt_in.out_layer.weight"], 4096, 4096)?;
        g.add_gemm("gemm_2", "8", "9", 4096, 4096, &txt_in_2, None, true)?;

        g.add_layer("BinaryOp", "mul_0", &["4"], &["10"], "0=2 1=1");
        g.add_layer("Concat", "cat_0", &["3", "10"], &["11"], "");
        g.add_layer("BinaryOp", "mul_1", &["11"], &["12"], "0=2 1=1 2=1.000000e+03");
        g.add_layer("ExpandDims", "unsqueeze_10", &["12"], &["13"], "-23303=1,1");

        g.add_layer("MemoryData", "pnnx_fold_103", &[], &["14"], "0=128 1=1");
        let freqs: Vec<f32> = (0..128)
            .map(|i| (-(10000.0_f64.ln()) * (i as f64) / 128.0).exp() as f32)
            .collect();
        g.write_f32_raw(&freqs)?;

        g.add_layer("BinaryOp", "mul_2", &["13", "14"], &["15"], "0=2");
        g.add_layer("Split", "splitncnn_1", &["15"], &["16", "17"], "");
        g.add_layer("UnaryOp", "cos_3", &["16"], &["18"], "0=10");
        g.add_layer("UnaryOp", "sin_4", &["17"], &["19"], "0=9");
        g.add_layer("Concat", "cat_1", &["18", "19"], &["20"], "0=1");

        let t_lin1 = read_weight_2d(
            &st,
            &["time_text_embed.timestep_embedder.linear_1.weight"],
            4096,
            256,
        )?;
        add_gemm_const_m(&mut g, "gemm_3", "20", "21", 2, 4096, 256, &t_lin1)?;
        g.add_layer("Swish", "silu_8", &["21"], &["22"], "");

        let t_lin2 = read_weight_2d(
            &st,
            &["time_text_embed.timestep_embedder.linear_2.weight"],
            4096,
            4096,
        )?;
        add_gemm_const_m(&mut g, "gemm_4", "22", "23", 2, 4096, 4096, &t_lin2)?;
        g.add_layer("Split", "splitncnn_2", &["23"], &["out2", "25"], "");
        g.add_layer("Swish", "silu_9", &["25"], &["26"], "");

        let mod_w = read_weight_2d(&st, &["modulation.1.weight"], 16384, 4096)?;
        add_gemm_const_m(&mut g, "gemm_5", "26", "out1", 2, 16384, 4096, &mod_w)?;
        g.add_layer("Concat", "cat_2", &["9", "5"], &["out0"], "");

        g.finish(tr_dir.join("input.ncnn.param"))?;
        println!("[Transformer] Wrote transformer/input.ncnn.{{param,bin}}");
    }

    // ------------------------------------------------------------------
    // 2. transformer/output.ncnn.{param,bin}
    // ------------------------------------------------------------------
    {
        let mut g = NcnnGraph::create(tr_dir.join("output.ncnn.bin"))?;
        g.add_input("in0", "in0");
        g.add_input("in1", "in1");
        g.add_layer("Swish", "silu_3", &["in1"], &["2"], "");
        let norm_lin = read_weight_2d(&st, &["norm_out.linear.weight"], 4096, 4096)?;
        g.add_gemm("gemm_0", "2", "3", 4096, 4096, &norm_lin, None, true)?;
        g.add_layer("LayerNorm", "ln_2", &["in0"], &["4"], "0=4096 1=1.000000e-06 2=0");
        g.add_layer("BinaryOp", "add_0", &["3"], &["5"], "1=1 2=1.000000e+00");
        g.add_layer("BinaryOp", "mul_1", &["4", "5"], &["6"], "0=2");
        let proj_out = read_weight_2d(&st, &["proj_out.weight"], 64, 4096)?;
        g.add_gemm("gemm_1", "6", "out0", 64, 4096, &proj_out, None, true)?;

        g.finish(tr_dir.join("output.ncnn.param"))?;
        println!("[Transformer] Wrote transformer/output.ncnn.{{param,bin}}");
    }

    // ------------------------------------------------------------------
    // 3. transformer/blocks.ncnn.{param,bin} (32 blocks)
    // ------------------------------------------------------------------
    {
        const NUM_BLOCKS: usize = 32;
        let mut g = NcnnGraph::create(tr_dir.join("blocks.ncnn.bin"))?;
        g.add_input("b00_in0", "in0");
        g.add_layer("Split", "b00_splitncnn_0", &["in0"], &["b00_1", "b00_2"], "");
        g.add_input("b00_in1", "in1");
        g.add_input("b00_in2", "in2");
        g.add_input("b00_in3", "in3");
        g.add_input("b00_in4", "in4");

        g.add_layer(
            "Slice",
            "merged_modulation_slice",
            &["in1"],
            &["merged_mod_0", "merged_mod_1", "merged_mod_2", "merged_mod_3"],
            "-23300=4,-233,-233,-233,-233 1=1",
        );

        let mod0_tops: Vec<String> = (0..NUM_BLOCKS).map(|i| format!("b{i:02}_10")).collect();
        let mod1_tops: Vec<String> = (0..NUM_BLOCKS).map(|i| format!("b{i:02}_11")).collect();
        let mod2_tops: Vec<String> = (0..NUM_BLOCKS).map(|i| format!("b{i:02}_86")).collect();
        let mod3_tops: Vec<String> = (0..NUM_BLOCKS).map(|i| format!("b{i:02}_87")).collect();
        let in4_tops: Vec<String> = (0..NUM_BLOCKS).map(|i| format!("b{i:02}_in4")).collect();
        let mut cos_tops = Vec::with_capacity(NUM_BLOCKS * 2);
        let mut sin_tops = Vec::with_capacity(NUM_BLOCKS * 2);
        for i in 0..NUM_BLOCKS {
            cos_tops.push(format!("b{i:02}_rotary_cos_q"));
            cos_tops.push(format!("b{i:02}_rotary_cos_k"));
            sin_tops.push(format!("b{i:02}_rotary_sin_q"));
            sin_tops.push(format!("b{i:02}_rotary_sin_k"));
        }
        fn as_refs(v: &[String]) -> Vec<&str> {
            v.iter().map(|s| s.as_str()).collect()
        }
        g.add_layer("Split", "merged_split_mod_0", &["merged_mod_0"], &as_refs(&mod0_tops), "");
        g.add_layer("Split", "merged_split_mod_1", &["merged_mod_1"], &as_refs(&mod1_tops), "");
        g.add_layer("Split", "merged_split_mod_2", &["merged_mod_2"], &as_refs(&mod2_tops), "");
        g.add_layer("Split", "merged_split_mod_3", &["merged_mod_3"], &as_refs(&mod3_tops), "");
        g.add_layer("Split", "merged_split_in4", &["in4"], &as_refs(&in4_tops), "");
        g.add_layer("Split", "merged_split_in2", &["in2"], &as_refs(&cos_tops), "");
        g.add_layer("Split", "merged_split_in3", &["in3"], &as_refs(&sin_tops), "");

        let mut lora_hits = 0usize;

        for i in 0..NUM_BLOCKS {
            let p = format!("b{i:02}");
            let bq = quant.block_quant(i, NUM_BLOCKS);

            if i > 0 {
                let prev_out = format!("b{:02}_out", i - 1);
                g.add_layer(
                    "Split",
                    &format!("{p}_splitncnn_0"),
                    &[&prev_out],
                    &[&format!("{p}_1"), &format!("{p}_2")],
                    "",
                );
            }

            let mut w_q = read_weight_2d(
                &st,
                &[&format!("transformer_blocks.{i}.attn.to_q.weight")],
                4096,
                4096,
            )?;
            let mut w_k = read_weight_2d(
                &st,
                &[&format!("transformer_blocks.{i}.attn.to_k.weight")],
                4096,
                4096,
            )?;
            let mut w_v = read_weight_2d(
                &st,
                &[&format!("transformer_blocks.{i}.attn.to_v.weight")],
                4096,
                4096,
            )?;
            let mut w_o = read_weight_2d(
                &st,
                &[&format!("transformer_blocks.{i}.attn.to_out.0.weight")],
                4096,
                4096,
            )?;

            let norm_q = read_weight_1d(
                &st,
                &[&format!("transformer_blocks.{i}.attn.norm_q.weight")],
                128,
            )?;
            let norm_k = read_weight_1d(
                &st,
                &[&format!("transformer_blocks.{i}.attn.norm_k.weight")],
                128,
            )?;

            // MLP gate & up: support fused img_mlp.gate_up [24576, 4096] or separate gate_layer/proj
            let gate_up_key_a = format!("transformer_blocks.{i}.img_mlp.gate_up.weight");
            let gate_up_key_b = format!("model.diffusion_model.transformer_blocks.{i}.img_mlp.gate_up.weight");
            let (mut w_gate, mut w_up) = if st.has(&gate_up_key_a) || st.has(&gate_up_key_b) {
                let gu = read_weight_2d(&st, &[&gate_up_key_a], 24576, 4096)?;
                let mid = 12288 * 4096;
                (gu[..mid].to_vec(), gu[mid..].to_vec())
            } else {
                let wg = read_weight_2d(
                    &st,
                    &[&format!("transformer_blocks.{i}.img_mlp.gate_layer.weight")],
                    12288,
                    4096,
                )?;
                let wu = read_weight_2d(
                    &st,
                    &[&format!("transformer_blocks.{i}.img_mlp.proj.weight")],
                    12288,
                    4096,
                )?;
                (wg, wu)
            };

            let mut w_down = read_weight_2d(
                &st,
                &[&format!("transformer_blocks.{i}.img_mlp.out.weight")],
                4096,
                12288,
            )?;

            // Optional offline LoRA merge
            for lora in loras {
                if lora.apply_linear(&mut w_q, 4096, 4096, i, &["attn.to_q"])? { lora_hits += 1; }
                if lora.apply_linear(&mut w_k, 4096, 4096, i, &["attn.to_k"])? { lora_hits += 1; }
                if lora.apply_linear(&mut w_v, 4096, 4096, i, &["attn.to_v"])? { lora_hits += 1; }
                if lora.apply_linear(&mut w_o, 4096, 4096, i, &["attn.to_out.0"])? { lora_hits += 1; }
                if lora.apply_linear(&mut w_gate, 12288, 4096, i, &["img_mlp.gate_layer"])? { lora_hits += 1; }
                if lora.apply_linear(&mut w_up, 12288, 4096, i, &["img_mlp.proj"])? { lora_hits += 1; }
                if lora.apply_linear(&mut w_down, 4096, 12288, i, &["img_mlp.out"])? { lora_hits += 1; }
            }

            // Attention branch
            g.add_layer("LayerNorm", &format!("{p}_ln_9"), &[&format!("{p}_2")], &[&format!("{p}_9")], "0=4096 1=1.000000e-06 2=0");
            g.add_layer("BinaryOp", &format!("{p}_add_0"), &[&format!("{p}_10")], &[&format!("{p}_12")], "1=1 2=1.000000e+00");
            g.add_layer("BinaryOp", &format!("{p}_mul_1"), &[&format!("{p}_9"), &format!("{p}_12")], &[&format!("{p}_13")], "0=2");
            g.add_layer("Split", &format!("{p}_splitncnn_1"), &[&format!("{p}_13")], &[&format!("{p}_14"), &format!("{p}_15"), &format!("{p}_16")], "");
            g.add_layer("TanH", &format!("{p}_tanh_7"), &[&format!("{p}_11")], &[&format!("{p}_17")], "");

            g.add_linear_no_bias(&format!("{p}_gemm_0"), &format!("{p}_16"), &format!("{p}_18"), 4096, 4096, &w_q, bq)?;
            g.add_layer("Reshape", &format!("{p}_unflatten_30"), &[&format!("{p}_18")], &[&format!("{p}_19")], "0=128 1=32 2=-1");
            g.add_linear_no_bias(&format!("{p}_gemm_1"), &format!("{p}_15"), &format!("{p}_20"), 4096, 4096, &w_k, bq)?;
            g.add_layer("Reshape", &format!("{p}_unflatten_31"), &[&format!("{p}_20")], &[&format!("{p}_21")], "0=128 1=32 2=-1");
            g.add_linear_no_bias(&format!("{p}_gemm_2"), &format!("{p}_14"), &format!("{p}_22"), 4096, 4096, &w_v, bq)?;
            g.add_layer("Reshape", &format!("{p}_unflatten_32"), &[&format!("{p}_22")], &[&format!("{p}_23")], "0=128 1=32 2=-1");

            g.add_rmsnorm(&format!("{p}_rmsn_11"), &format!("{p}_19"), &format!("{p}_24"), 128, 1e-6, &norm_q)?;
            g.add_rmsnorm(&format!("{p}_rmsn_12"), &format!("{p}_21"), &format!("{p}_54"), 128, 1e-6, &norm_k)?;

            g.add_layer("Permute", &format!("{p}_rotary_q_permute"), &[&format!("{p}_24")], &[&format!("{p}_q_rotary_input")], "0=2");
            g.add_layer("RotaryEmbed", &format!("{p}_rotary_q"), &[&format!("{p}_q_rotary_input"), &format!("{p}_rotary_cos_q"), &format!("{p}_rotary_sin_q")], &[&format!("{p}_74")], "0=1");
            g.add_layer("Permute", &format!("{p}_rotary_k_permute"), &[&format!("{p}_54")], &[&format!("{p}_k_rotary_input")], "0=2");
            g.add_layer("RotaryEmbed", &format!("{p}_rotary_k"), &[&format!("{p}_k_rotary_input"), &format!("{p}_rotary_cos_k"), &format!("{p}_rotary_sin_k")], &[&format!("{p}_75")], "0=1");
            g.add_layer("Permute", &format!("{p}_permute_16"), &[&format!("{p}_23")], &[&format!("{p}_76")], "0=2");
            g.add_layer("SDPA", &format!("{p}_sdpa_36"), &[&format!("{p}_74"), &format!("{p}_75"), &format!("{p}_76"), &format!("{p}_in4")], &[&format!("{p}_77")], "5=1");
            g.add_layer("Permute", &format!("{p}_transpose_33"), &[&format!("{p}_77")], &[&format!("{p}_78")], "0=2");
            g.add_layer("Reshape", &format!("{p}_reshape_29"), &[&format!("{p}_78")], &[&format!("{p}_79")], "0=4096 1=-1");
            g.add_linear_no_bias(&format!("{p}_gemm_3"), &format!("{p}_79"), &format!("{p}_80"), 4096, 4096, &w_o, bq)?;
            g.add_layer("BinaryOp", &format!("{p}_mul_14"), &[&format!("{p}_17"), &format!("{p}_80")], &[&format!("{p}_81")], "0=2");
            g.add_layer("BinaryOp", &format!("{p}_add_15"), &[&format!("{p}_1"), &format!("{p}_81")], &[&format!("{p}_82")], "");

            // MLP branch
            g.add_layer("Split", &format!("{p}_splitncnn_8"), &[&format!("{p}_82")], &[&format!("{p}_83"), &format!("{p}_84")], "");
            g.add_layer("LayerNorm", &format!("{p}_ln_10"), &[&format!("{p}_84")], &[&format!("{p}_85")], "0=4096 1=1.000000e-06 2=0");
            g.add_layer("BinaryOp", &format!("{p}_add_16"), &[&format!("{p}_86")], &[&format!("{p}_88")], "1=1 2=1.000000e+00");
            g.add_layer("BinaryOp", &format!("{p}_mul_17"), &[&format!("{p}_85"), &format!("{p}_88")], &[&format!("{p}_89")], "0=2");
            g.add_layer("Split", &format!("{p}_splitncnn_9"), &[&format!("{p}_89")], &[&format!("{p}_90"), &format!("{p}_91")], "");
            g.add_layer("TanH", &format!("{p}_tanh_8"), &[&format!("{p}_87")], &[&format!("{p}_92")], "");

            g.add_linear_no_bias(&format!("{p}_gemm_4"), &format!("{p}_91"), &format!("{p}_93"), 12288, 4096, &w_gate, bq)?;
            g.add_layer("Swish", &format!("{p}_silu_13"), &[&format!("{p}_93")], &[&format!("{p}_94")], "");
            g.add_linear_no_bias(&format!("{p}_gemm_5"), &format!("{p}_90"), &format!("{p}_95"), 12288, 4096, &w_up, bq)?;
            g.add_layer("BinaryOp", &format!("{p}_mul_18"), &[&format!("{p}_94"), &format!("{p}_95")], &[&format!("{p}_96")], "0=2");
            g.add_linear_no_bias(&format!("{p}_gemm_6"), &format!("{p}_96"), &format!("{p}_97"), 4096, 12288, &w_down, bq)?;
            g.add_layer("BinaryOp", &format!("{p}_mul_19"), &[&format!("{p}_92"), &format!("{p}_97")], &[&format!("{p}_98")], "0=2");

            let out_blob = if i + 1 == NUM_BLOCKS {
                "out0".to_string()
            } else {
                format!("{p}_out")
            };
            g.add_layer("BinaryOp", &format!("{p}_add_20"), &[&format!("{p}_83"), &format!("{p}_98")], &[&out_blob], "");

            if (i + 1) % 8 == 0 || i + 1 == NUM_BLOCKS {
                println!(
                    "[Transformer] Block {}/{NUM_BLOCKS} ({:?}) [{:.1}s]",
                    i + 1,
                    bq,
                    t0.elapsed().as_secs_f32()
                );
            }
        }

        if !loras.is_empty() {
            println!("[Transformer] Merged LoRA into {lora_hits} linear layers");
        }
        g.finish(tr_dir.join("blocks.ncnn.param"))?;
        println!(
            "[Transformer] Done in {:.1}s",
            t0.elapsed().as_secs_f32()
        );
    }

    Ok(())
}
