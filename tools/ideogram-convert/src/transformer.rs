use crate::ncnn_writer::{NcnnGraph, QuantMode};
use crate::safetensors::SafeTensorsFile;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

const NUM_LAYERS: usize = 34;
const HIDDEN: usize = 4608;
const NUM_HEADS: usize = 18;
const HEAD_DIM: usize = 256;
const MLP_DIM: usize = 12288;
const ADALN_DIM: usize = 512;
const LLM_DIM: usize = 53248;
const IMG_IN_DIM: usize = 128;
const REF_IN_DIM: usize = 512;
const NORM_EPS: f32 = 1e-5;
const LLM_NORM_EPS: f32 = 1e-6;

fn write_f32_blob(w: &mut BufWriter<File>, data: &[f32]) -> Result<(), String> {
    let mut buf = Vec::with_capacity(data.len() * 4);
    for &v in data {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    w.write_all(&buf).map_err(|e| format!("write error: {e}"))
}

/// Convert Ideogram 4.6 DiT (`ideogram_4.6_int8_convrot.safetensors` or `bf16`) into:
/// - `transformer/time_mod.bin`: compact binary containing timestep MLP, adaln_proj,
///   34x block adaln_modulation (4608*4 x 512), and final_layer.adaln_modulation (4608 x 512),
///   plus indicator embeddings (`embed_image_indicator`, `reference_latent_indicator`),
///   evaluated cleanly per step into `[4608, 4]` modulation tensors.
/// - `transformer/cond_proj.ncnn.{param,bin}`: `llm_cond_norm` (RMSNorm 53248) + `llm_cond_proj` (53248 -> 4608)
/// - `transformer/blocks.ncnn.{param,bin}`: full 34-layer single-stream Ideogram 4.6 DiT
///   Inputs:
///     in0 = packed hidden tokens `h` [4608, seq] (already projected & indicator-added)
///     in1 = cos [128, seq] (3D interleaved MRoPE)
///     in2 = sin [128, seq]
///     in3 = block_mods [4608, 4, 34] (scale_msa, gate_msa, scale_mlp, gate_mlp per layer)
///     in4 = final_scale [4608] (1.0 + final_layer.adaln_modulation(silu(adaln_input)))
///   Output:
///     out0 = velocity tokens [128, seq] (slice image tokens & negate in pipeline)
pub fn convert_transformer(
    st: &SafeTensorsFile,
    out_dir: &Path,
    quant: QuantMode,
    ffn_quant: QuantMode,
    calib: Option<&HashMap<String, Vec<f32>>>,
    alpha: f32,
) -> Result<(), String> {
    let tr_dir = out_dir.join("transformer");
    fs::create_dir_all(&tr_dir).map_err(|e| format!("mkdir {}: {e}", tr_dir.display()))?;

    // 1. Export time_mod.bin (CPU/lightweight per-step modulation + input/ref/indicator weights)
    {
        let mod_path = tr_dir.join("time_mod.bin");
        let f = File::create(&mod_path).map_err(|e| format!("create {}: {e}", mod_path.display()))?;
        let mut w = BufWriter::with_capacity(8 * 1024 * 1024, f);
        // Header magic "ID46MOD1" + dimensions
        w.write_all(b"ID46MOD1").map_err(|e| e.to_string())?;
        for &u in &[NUM_LAYERS as u32, HIDDEN as u32, ADALN_DIM as u32, IMG_IN_DIM as u32, REF_IN_DIM as u32] {
            w.write_all(&u.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        // Global projection & embedding tensors (FP32)
        for key in [
            "t_embedding.mlp_in.weight",
            "t_embedding.mlp_in.bias",
            "t_embedding.mlp_out.weight",
            "t_embedding.mlp_out.bias",
            "adaln_proj.weight",
            "adaln_proj.bias",
            "final_layer.adaln_modulation.weight",
            "final_layer.adaln_modulation.bias",
            "input_proj.weight",
            "input_proj.bias",
            "ref_latent_proj.weight",
            "ref_latent_proj.bias",
            "embed_image_indicator.weight",
            "reference_latent_indicator.weight",
        ] {
            let (_, data) = st.read_f32(key)?;
            write_f32_blob(&mut w, &data)?;
        }
        // Per-layer adaln_modulation: 34 x (weight [18432, 512] FP16 + bias [18432] FP32)
        // Stored as FP16 weights to keep time_mod.bin compact (~640 MB instead of 1.28 GB)
        for i in 0..NUM_LAYERS {
            let (_, mw) = st.read_f32(&format!("layers.{i}.adaln_modulation.weight"))?;
            let (_, mb) = st.read_f32(&format!("layers.{i}.adaln_modulation.bias"))?;
            assert_eq!(mw.len(), 4 * HIDDEN * ADALN_DIM);
            assert_eq!(mb.len(), 4 * HIDDEN);
            let mut f16_buf = Vec::with_capacity(mw.len() * 2);
            for &v in &mw {
                f16_buf.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
            }
            w.write_all(&f16_buf).map_err(|e| e.to_string())?;
            write_f32_blob(&mut w, &mb)?;
        }
        w.flush().map_err(|e| e.to_string())?;
        println!("  [OK] {}", mod_path.display());
    }

    // 2. Export cond_proj.ncnn.{param,bin}: RMSNorm(53248, 1e-6) + Linear(53248 -> 4608, bias)
    {
        let bin_path = tr_dir.join("cond_proj.ncnn.bin");
        let param_path = tr_dir.join("cond_proj.ncnn.param");
        let mut g = NcnnGraph::create(&bin_path)?;
        g.add_input("in0_layer", "in0");
        let (_, cn_w) = st.read_f32("llm_cond_norm.weight")?;
        g.add_rmsnorm("llm_cond_norm", "in0", "normed", LLM_DIM, LLM_NORM_EPS, &cn_w)?;
        let (_, cp_w) = st.read_f32("llm_cond_proj.weight")?;
        let (_, cp_b) = st.read_f32("llm_cond_proj.bias")?;
        g.add_gemm("llm_cond_proj", "normed", "out0", HIDDEN, LLM_DIM, &cp_w, Some(&cp_b), true)?;
        g.finish(&param_path)?;
        println!("  [OK] {}", param_path.display());
    }

    // 3. Export blocks.ncnn.{param,bin}: 34 single-stream blocks + final LayerNorm/scale/linear
    {
        let bin_path = tr_dir.join("blocks.ncnn.bin");
        let param_path = tr_dir.join("blocks.ncnn.param");
        let mut g = NcnnGraph::create(&bin_path)?;
        g.set_calib(calib.cloned(), alpha);

        g.add_input("in0_layer", "in0"); // h [4608, seq]
        g.add_input("in1_layer", "in1"); // cos [128, seq]
        g.add_input("in2_layer", "in2"); // sin [128, seq]
        g.add_input("in3_layer", "in3"); // block_mods [4608, 4, 34]
        g.add_input("in4_layer", "in4"); // final_scale [4608]

        let cos_splits = g.add_split("cos_split", "in1", NUM_LAYERS * 2);
        let sin_splits = g.add_split("sin_split", "in2", NUM_LAYERS * 2);

        // Slice in3 [4608, 4, 34] along channel axis (axis=0 in 3D) into 34 x [4608, 4]
        let mod_names: Vec<String> = (0..NUM_LAYERS).map(|i| format!("mod_l{i:02}")).collect();
        let mod_refs: Vec<&str> = mod_names.iter().map(|s| s.as_str()).collect();
        let mut slice_spec = format!("-23300={NUM_LAYERS}");
        for _ in 0..NUM_LAYERS - 1 {
            slice_spec.push_str(",1");
        }
        slice_spec.push_str(",-233 1=0");
        g.add_layer("Slice", "mod_slice", &["in3"], &mod_refs, &slice_spec);

        let mut h_cur = "in0".to_string();

        for i in 0..NUM_LAYERS {
            let p = format!("l{i:02}");
            let lp = format!("layers.{i}");

            // Split mod_l{i} [4608, 4] -> scale_msa, gate_msa, scale_mlp, gate_mlp
            let s_msa = format!("{p}_s_msa");
            let g_msa = format!("{p}_g_msa");
            let s_mlp = format!("{p}_s_mlp");
            let g_mlp = format!("{p}_g_mlp");
            g.add_layer(
                "Slice",
                &format!("{p}_msl"),
                &[&mod_names[i]],
                &[&s_msa, &g_msa, &s_mlp, &g_mlp],
                "-23300=4,1,1,1,-233 1=1",
            );

            // --- Attention sub-block ---
            let sp1 = g.add_split(&format!("{p}_sp1"), &h_cur, 2);
            let (_, an1_w) = st.read_f32(&format!("{lp}.attention_norm1.weight"))?;
            let an1 = format!("{p}_an1");
            g.add_rmsnorm(&format!("{p}_an1_l"), &sp1[1], &an1, HIDDEN, NORM_EPS, &an1_w)?;
            let attn_in = format!("{p}_attn_in");
            // IdeogramScaleMod: x * (1 + scale)
            g.add_layer("IdeogramScaleMod", &format!("{p}_smod1"), &[&an1, &s_msa], &[&attn_in], "");

            let (_, qkv_w) = st.read_f32(&format!("{lp}.attention.qkv.weight"))?;
            let qkv_out = format!("{p}_qkv");
            g.add_linear_no_bias(&format!("{p}_qkv_l"), &attn_in, &qkv_out, 3 * HIDDEN, HIDDEN, &qkv_w, quant)?;
            let q_b = format!("{p}_q");
            let k_b = format!("{p}_k");
            let v_b = format!("{p}_v");
            g.add_layer(
                "Slice",
                &format!("{p}_qkv_sl"),
                &[&qkv_out],
                &[&q_b, &k_b, &v_b],
                &format!("-23300=3,{HIDDEN},{HIDDEN},-233 1=1"),
            );

            let q_rs = format!("{p}_q_rs");
            g.add_layer("Reshape", &format!("{p}_q_rs_l"), &[&q_b], &[&q_rs], &format!("0={HEAD_DIM} 1={NUM_HEADS} 2=-1"));
            let (_, nq_w) = st.read_f32(&format!("{lp}.attention.norm_q.weight"))?;
            let q_n = format!("{p}_q_n");
            g.add_rmsnorm(&format!("{p}_q_n_l"), &q_rs, &q_n, HEAD_DIM, NORM_EPS, &nq_w)?;
            let q_pm = format!("{p}_q_pm");
            g.add_layer("Permute", &format!("{p}_q_pm_l"), &[&q_n], &[&q_pm], "0=2");
            let q_rp = format!("{p}_q_rp");
            g.add_layer("RotaryEmbed", &format!("{p}_q_rp_l"), &[&q_pm, &cos_splits[i * 2], &sin_splits[i * 2]], &[&q_rp], "0=0");

            let k_rs = format!("{p}_k_rs");
            g.add_layer("Reshape", &format!("{p}_k_rs_l"), &[&k_b], &[&k_rs], &format!("0={HEAD_DIM} 1={NUM_HEADS} 2=-1"));
            let (_, nk_w) = st.read_f32(&format!("{lp}.attention.norm_k.weight"))?;
            let k_n = format!("{p}_k_n");
            g.add_rmsnorm(&format!("{p}_k_n_l"), &k_rs, &k_n, HEAD_DIM, NORM_EPS, &nk_w)?;
            let k_pm = format!("{p}_k_pm");
            g.add_layer("Permute", &format!("{p}_k_pm_l"), &[&k_n], &[&k_pm], "0=2");
            let k_rp = format!("{p}_k_rp");
            g.add_layer("RotaryEmbed", &format!("{p}_k_rp_l"), &[&k_pm, &cos_splits[i * 2 + 1], &sin_splits[i * 2 + 1]], &[&k_rp], "0=0");

            let v_rs = format!("{p}_v_rs");
            g.add_layer("Reshape", &format!("{p}_v_rs_l"), &[&v_b], &[&v_rs], &format!("0={HEAD_DIM} 1={NUM_HEADS} 2=-1"));
            let v_pm = format!("{p}_v_pm");
            g.add_layer("Permute", &format!("{p}_v_pm_l"), &[&v_rs], &[&v_pm], "0=2");

            let sdpa = format!("{p}_sdpa");
            g.add_layer("SDPA", &format!("{p}_sdpa_l"), &[&q_rp, &k_rp, &v_pm], &[&sdpa], "5=0");
            let a_pm = format!("{p}_a_pm");
            g.add_layer("Permute", &format!("{p}_a_pm_l"), &[&sdpa], &[&a_pm], "0=2");
            let a_fl = format!("{p}_a_fl");
            g.add_layer("Reshape", &format!("{p}_a_fl_l"), &[&a_pm], &[&a_fl], &format!("0={HIDDEN} 1=-1"));

            let (_, o_w) = st.read_f32(&format!("{lp}.attention.o.weight"))?;
            let o_out = format!("{p}_o");
            g.add_linear_no_bias(&format!("{p}_o_l"), &a_fl, &o_out, HIDDEN, HIDDEN, &o_w, quant)?;

            let (_, an2_w) = st.read_f32(&format!("{lp}.attention_norm2.weight"))?;
            let an2 = format!("{p}_an2");
            g.add_rmsnorm(&format!("{p}_an2_l"), &o_out, &an2, HIDDEN, NORM_EPS, &an2_w)?;

            let h_mid = format!("{p}_h_mid");
            // IdeogramTanhGateAdd: res + tanh(gate) * x
            g.add_layer("IdeogramTanhGateAdd", &format!("{p}_gadd1"), &[&sp1[0], &an2, &g_msa], &[&h_mid], "");

            // --- FFN sub-block (SwiGLU: w2(silu(w1(x)) * w3(x))) ---
            let sp2 = g.add_split(&format!("{p}_sp2"), &h_mid, 2);
            let (_, fn1_w) = st.read_f32(&format!("{lp}.ffn_norm1.weight"))?;
            let fn1 = format!("{p}_fn1");
            g.add_rmsnorm(&format!("{p}_fn1_l"), &sp2[1], &fn1, HIDDEN, NORM_EPS, &fn1_w)?;
            let ffn_in = format!("{p}_ffn_in");
            g.add_layer("IdeogramScaleMod", &format!("{p}_smod2"), &[&fn1, &s_mlp], &[&ffn_in], "");

            let (_, w1) = st.read_f32(&format!("{lp}.feed_forward.w1.weight"))?;
            let (_, w3) = st.read_f32(&format!("{lp}.feed_forward.w3.weight"))?;
            let mut w13 = Vec::with_capacity(w1.len() + w3.len());
            w13.extend_from_slice(&w1);
            w13.extend_from_slice(&w3);
            let w13_out = format!("{p}_w13");
            g.add_linear_no_bias(&format!("{p}_w13_l"), &ffn_in, &w13_out, 2 * MLP_DIM, HIDDEN, &w13, ffn_quant)?;
            let g_b = format!("{p}_fg");
            let u_b = format!("{p}_fu");
            g.add_layer("Slice", &format!("{p}_w13_sl"), &[&w13_out], &[&g_b, &u_b], &format!("-23300=2,{MLP_DIM},-233 1=1"));
            let swiglu = format!("{p}_swiglu");
            g.add_layer("IdeogramSwiGLU", &format!("{p}_swiglu_l"), &[&g_b, &u_b], &[&swiglu], "");

            let (_, w2) = st.read_f32(&format!("{lp}.feed_forward.w2.weight"))?;
            let w2_out = format!("{p}_w2");
            g.add_linear_no_bias(&format!("{p}_w2_l"), &swiglu, &w2_out, HIDDEN, MLP_DIM, &w2, ffn_quant)?;

            let (_, fn2_w) = st.read_f32(&format!("{lp}.ffn_norm2.weight"))?;
            let fn2 = format!("{p}_fn2");
            g.add_rmsnorm(&format!("{p}_fn2_l"), &w2_out, &fn2, HIDDEN, NORM_EPS, &fn2_w)?;

            let h_next = format!("{p}_out");
            g.add_layer("IdeogramTanhGateAdd", &format!("{p}_gadd2"), &[&sp2[0], &fn2, &g_mlp], &[&h_next], "");
            h_cur = h_next;

            if (i + 1) % 10 == 0 || i + 1 == NUM_LAYERS {
                println!("  [ideogram-dit] converted layer {}/{NUM_LAYERS}", i + 1);
            }
        }

        // Final layer: LayerNorm(no affine, eps=1e-6) * final_scale -> Linear(4608 -> 128, bias)
        g.add_layernorm_no_affine("final_ln", &h_cur, "final_normed", HIDDEN, LLM_NORM_EPS);
        g.add_layer("IdeogramScaleMul", "final_mul", &["final_normed", "in4"], &["final_scaled"], "");
        let (_, fl_w) = st.read_f32("final_layer.linear.weight")?;
        let (_, fl_b) = st.read_f32("final_layer.linear.bias")?;
        g.add_gemm("final_linear", "final_scaled", "out0", IMG_IN_DIM, HIDDEN, &fl_w, Some(&fl_b), false)?;

        let stats = g.finish(&param_path)?;
        stats.report("ideogram_dit");
        println!("  [OK] {}", param_path.display());
    }

    Ok(())
}
