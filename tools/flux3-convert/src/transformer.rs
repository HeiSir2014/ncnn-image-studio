use crate::ncnn_writer::{NcnnGraph, QuantMode};
use crate::safetensors::SafeTensorsFile;
use half::bf16;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

const DIM: usize = 3072;
const HEADS: usize = 24;
const HEAD_DIM: usize = 128;
const MLP_DIM: usize = 9216;
const IN_CHANNELS: usize = 128;
const TXT_IN_DIM: usize = 20480;
const TIME_CH: usize = 256;
const NUM_EARLY_LAYERS: usize = 5;
const NUM_SINGLE_LAYERS: usize = 28;
const EPS: f32 = 1e-6;

/// Emit one FLUX.3 parallel Attention + SwiGLU block:
///   norm_x = LayerNorm_no_affine(x) * scale1 + shift
///   attn_out = Flux3Attention(norm_x, cos, sin)
///   ff_out = linear_out(silu(in_a) * in_b)
///   out = x + gate * (attn_out + ff_out)
#[allow(clippy::too_many_arguments)]
fn emit_parallel_block(
    g: &mut NcnnGraph,
    st: &SafeTensorsFile,
    key_prefix: &str,
    tag: &str,
    x_in: &str,
    shift_in: &str,
    scale1_in: &str,
    gate_in: &str,
    cos_q: &str,
    sin_q: &str,
    cos_k: &str,
    sin_k: &str,
    quant: QuantMode,
    out_blob: &str,
) -> Result<(), String> {
    let x_sp = g.add_split(&format!("{tag}_x_sp"), x_in, 2);

    // LayerNorm (no affine) + adaLN modulation: (1 + scale) * norm(x) + shift
    let ln_out = format!("{tag}_ln");
    g.add_layernorm_no_affine(&format!("{tag}_ln_l"), &x_sp[1], &ln_out, DIM, EPS);
    let mod_mul = format!("{tag}_mod_mul");
    g.add_layer("BinaryOp", &format!("{tag}_mul_s"), &[&ln_out, scale1_in], &[&mod_mul], "0=2");
    let norm_x = format!("{tag}_norm_x");
    g.add_layer("BinaryOp", &format!("{tag}_add_sh"), &[&mod_mul, shift_in], &[&norm_x], "0=0");

    // Fused 4-in-1 parallel projection: [to_q(3072), to_k(3072), to_v(3072), ff_gate(9216), ff_val(9216)]
    // Reads norm_x ONCE instead of 4 times; per-row quantization is bit-identical!
    let (_, qw) = st.read_f32(&format!("{key_prefix}.attn.to_q.weight"))?;
    let (_, kw) = st.read_f32(&format!("{key_prefix}.attn.to_k.weight"))?;
    let (_, vw) = st.read_f32(&format!("{key_prefix}.attn.to_v.weight"))?;
    let (_, fin_w) = st.read_f32(&format!("{key_prefix}.ff.linear_in.weight"))?;
    let fused_out = 3 * DIM + 2 * MLP_DIM; // 27648
    let mut fused_w = Vec::with_capacity(fused_out * DIM);
    fused_w.extend_from_slice(&qw);
    fused_w.extend_from_slice(&kw);
    fused_w.extend_from_slice(&vw);
    fused_w.extend_from_slice(&fin_w);
    let qkv_ff = format!("{tag}_qkv_ff");
    g.add_linear_no_bias(&format!("{tag}_to_qkv_ff"), &norm_x, &qkv_ff, fused_out, DIM, &fused_w, quant)?;

    let q_p = format!("{tag}_q");
    let k_p = format!("{tag}_k");
    let v_p = format!("{tag}_v");
    let ff_gate = format!("{tag}_ff_gate");
    let ff_val = format!("{tag}_ff_val");
    g.add_layer(
        "Slice",
        &format!("{tag}_qkv_ff_sl"),
        &[&qkv_ff],
        &[&q_p, &k_p, &v_p, &ff_gate, &ff_val],
        &format!("-23300=5,{DIM},{DIM},{DIM},{MLP_DIM},-233 1=1"),
    );

    // Q + QK-RMSNorm + Permute + Interleaved RoPE (0=1)
    let q_rs = format!("{tag}_q_rs");
    g.add_layer("Reshape", &format!("{tag}_q_rs_l"), &[&q_p], &[&q_rs], &format!("0={HEAD_DIM} 1={HEADS} 2=-1"));
    let (_, qnw) = st.read_f32(&format!("{key_prefix}.attn.norm_q.weight"))?;
    let q_n = format!("{tag}_q_n");
    g.add_rmsnorm(&format!("{tag}_q_ln"), &q_rs, &q_n, HEAD_DIM, EPS, &qnw)?;
    let q_pm = format!("{tag}_q_pm");
    g.add_layer("Permute", &format!("{tag}_q_pm_l"), &[&q_n], &[&q_pm], "0=2");
    let q_rp = format!("{tag}_q_rp");
    g.add_layer("RotaryEmbed", &format!("{tag}_q_rp_l"), &[&q_pm, cos_q, sin_q], &[&q_rp], "0=1");

    // K + QK-RMSNorm + Permute + Interleaved RoPE (0=1)
    let k_rs = format!("{tag}_k_rs");
    g.add_layer("Reshape", &format!("{tag}_k_rs_l"), &[&k_p], &[&k_rs], &format!("0={HEAD_DIM} 1={HEADS} 2=-1"));
    let (_, knw) = st.read_f32(&format!("{key_prefix}.attn.norm_k.weight"))?;
    let k_n = format!("{tag}_k_n");
    g.add_rmsnorm(&format!("{tag}_k_ln"), &k_rs, &k_n, HEAD_DIM, EPS, &knw)?;
    let k_pm = format!("{tag}_k_pm");
    g.add_layer("Permute", &format!("{tag}_k_pm_l"), &[&k_n], &[&k_pm], "0=2");
    let k_rp = format!("{tag}_k_rp");
    g.add_layer("RotaryEmbed", &format!("{tag}_k_rp_l"), &[&k_pm, cos_k, sin_k], &[&k_rp], "0=1");

    // V + Permute
    let v_rs = format!("{tag}_v_rs");
    g.add_layer("Reshape", &format!("{tag}_v_rs_l"), &[&v_p], &[&v_rs], &format!("0={HEAD_DIM} 1={HEADS} 2=-1"));
    let v_pm = format!("{tag}_v_pm");
    g.add_layer("Permute", &format!("{tag}_v_pm_l"), &[&v_rs], &[&v_pm], "0=2");

    // SDPA + to_out
    let sdpa_out = format!("{tag}_sdpa");
    g.add_layer("SDPA", &format!("{tag}_sdpa_l"), &[&q_rp, &k_rp, &v_pm], &[&sdpa_out], "5=0");
    let a_pm = format!("{tag}_a_pm");
    g.add_layer("Permute", &format!("{tag}_a_pm_l"), &[&sdpa_out], &[&a_pm], "0=2");
    let a_fl = format!("{tag}_a_fl");
    g.add_layer("Reshape", &format!("{tag}_a_rs_l"), &[&a_pm], &[&a_fl], &format!("0={DIM} 1=-1"));
    let (_, ow) = st.read_f32(&format!("{key_prefix}.attn.to_out.0.weight"))?;
    let attn_out = format!("{tag}_attn_out");
    g.add_linear_no_bias(&format!("{tag}_to_out"), &a_fl, &attn_out, DIM, DIM, &ow, quant)?;

    // SwiGLU FFN: silu(ff_gate) * ff_val -> linear_out (9216 -> 3072)
    let ff_act = format!("{tag}_ff_act");
    g.add_layer("Swish", &format!("{tag}_ff_silu"), &[&ff_gate], &[&ff_act], "");
    let ff_mid = format!("{tag}_ff_mid");
    g.add_layer("BinaryOp", &format!("{tag}_ff_mul"), &[&ff_act, &ff_val], &[&ff_mid], "0=2");
    let (_, fout_w) = st.read_f32(&format!("{key_prefix}.ff.linear_out.weight"))?;
    let ff_out = format!("{tag}_ff_out");
    g.add_linear_no_bias(&format!("{tag}_ff_out_l"), &ff_mid, &ff_out, DIM, MLP_DIM, &fout_w, quant)?;

    // Parallel sum + gate + residual
    let par_sum = format!("{tag}_par_sum");
    g.add_layer("BinaryOp", &format!("{tag}_par_add"), &[&attn_out, &ff_out], &[&par_sum], "0=0");
    let gated = format!("{tag}_gated");
    g.add_layer("BinaryOp", &format!("{tag}_gate_mul"), &[&par_sum, gate_in], &[&gated], "0=2");
    g.add_layer("BinaryOp", &format!("{tag}_res_add"), &[&x_sp[0], &gated], &[out_blob], "0=0");

    Ok(())
}

fn write_bf16_matrix(w: &mut BufWriter<File>, data: &[f32]) -> Result<(), String> {
    let mut buf = Vec::with_capacity(data.len() * 2);
    for &v in data {
        buf.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    w.write_all(&buf).map_err(|e| format!("write time_mod error: {e}"))
}

/// Write `transformer/time_mod.bin` (BF16 matrices for timestep embedders, 6 shared modulations, and norm_out).
fn convert_time_mod(st: &SafeTensorsFile, tr_dir: &Path) -> Result<(), String> {
    let flow_map = st.has("target_timestep_embedder.linear_1.weight");
    let path = tr_dir.join("time_mod.bin");
    let f = File::create(&path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(16 * 1024 * 1024, f);

    w.write_all(b"F3TM").map_err(|e| e.to_string())?;
    w.write_all(&1u32.to_le_bytes()).map_err(|e| e.to_string())?; // version
    w.write_all(&(DIM as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(TIME_CH as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(if flow_map { 1u32 } else { 0u32 }).to_le_bytes())
        .map_err(|e| e.to_string())?;

    let mut keys: Vec<&str> = vec![
        "timestep_embedder.linear_1.weight",
        "timestep_embedder.linear_2.weight",
    ];
    if flow_map {
        keys.push("target_timestep_embedder.linear_1.weight");
        keys.push("target_timestep_embedder.linear_2.weight");
    }
    keys.extend_from_slice(&[
        "early_stream_modulations.image.linear.weight",
        "early_stream_modulations.image_cond.linear.weight",
        "early_stream_modulations.txt.linear.weight",
        "single_stream_modulations.image.linear.weight",
        "single_stream_modulations.image_cond.linear.weight",
        "single_stream_modulations.txt.linear.weight",
        "norm_out.linear.weight",
    ]);

    for key in keys {
        let (_, data) = st.read_f32(key)?;
        write_bf16_matrix(&mut w, &data)?;
    }
    w.flush().map_err(|e| e.to_string())?;
    println!("  [OK] {} (flow_map={})", path.display(), flow_map);
    Ok(())
}

/// Convert an early per-mode subgraph (embedder + 5 parallel blocks).
#[allow(clippy::too_many_arguments)]
fn convert_early_subgraph(
    st: &SafeTensorsFile,
    tr_dir: &Path,
    file_stem: &str,
    embed_key: &str,
    in_dim: usize,
    embed_quant: QuantMode,
    block_prefix: &str,
    block_quant: QuantMode,
    first_block_quant: QuantMode,
    calib: Option<&HashMap<String, Vec<f32>>>,
    alpha: f32,
) -> Result<(), String> {
    let bin_path = tr_dir.join(format!("{file_stem}.ncnn.bin"));
    let param_path = tr_dir.join(format!("{file_stem}.ncnn.param"));
    let mut g = NcnnGraph::create(&bin_path)?;
    g.set_calib(calib.cloned(), alpha);

    g.add_input("in0_layer", "in0");
    g.add_input("shift_layer", "mod_shift");
    g.add_input("scale1_layer", "mod_scale1");
    g.add_input("gate_layer", "mod_gate");
    g.add_input("cos_layer", "cos");
    g.add_input("sin_layer", "sin");

    let sh_sp = g.add_split("sh_sp", "mod_shift", NUM_EARLY_LAYERS);
    let sc_sp = g.add_split("sc_sp", "mod_scale1", NUM_EARLY_LAYERS);
    let gt_sp = g.add_split("gt_sp", "mod_gate", NUM_EARLY_LAYERS);
    let cos_sp = g.add_split("cos_sp", "cos", NUM_EARLY_LAYERS * 2);
    let sin_sp = g.add_split("sin_sp", "sin", NUM_EARLY_LAYERS * 2);

    let (_, emb_w) = st.read_f32(embed_key)?;
    let mut cur = "h_emb".to_string();
    g.add_linear_no_bias("embedder", "in0", &cur, DIM, in_dim, &emb_w, embed_quant)?;

    for i in 0..NUM_EARLY_LAYERS {
        let next = if i + 1 == NUM_EARLY_LAYERS {
            "out0".to_string()
        } else {
            format!("b{i}_out")
        };
        let q = if i == 0 { first_block_quant } else { block_quant };
        emit_parallel_block(
            &mut g,
            st,
            &format!("{block_prefix}.{i}"),
            &format!("b{i}"),
            &cur,
            &sh_sp[i],
            &sc_sp[i],
            &gt_sp[i],
            &cos_sp[i * 2],
            &sin_sp[i * 2],
            &cos_sp[i * 2 + 1],
            &sin_sp[i * 2 + 1],
            q,
            &next,
        )?;
        cur = next;
    }

    let stats = g.finish(&param_path)?;
    stats.report(file_stem);
    println!("  [OK] {}", param_path.display());
    Ok(())
}

/// Convert the 28-layer single_transformer_blocks subgraph.
/// Inputs:
///   in0        = [3072, S_total]  (concatenated [txt | img | (optional) cond])
///   mod_shift  = [3072, S_total]
///   mod_scale1 = [3072, S_total]  (already 1.0 + scale)
///   mod_gate   = [3072, S_total]
///   cos        = [64, S_total]
///   sin        = [64, S_total]
/// Output:
///   out0       = [3072, S_total]
fn convert_single_blocks(
    st: &SafeTensorsFile,
    tr_dir: &Path,
    body_quant: QuantMode,
    edge_quant: QuantMode,
    calib: Option<&HashMap<String, Vec<f32>>>,
    alpha: f32,
) -> Result<(), String> {
    let bin_path = tr_dir.join("single_blocks.ncnn.bin");
    let param_path = tr_dir.join("single_blocks.ncnn.param");
    let mut g = NcnnGraph::create(&bin_path)?;
    g.set_calib(calib.cloned(), alpha);

    g.add_input("in0_layer", "in0");
    g.add_input("shift_layer", "mod_shift");
    g.add_input("scale1_layer", "mod_scale1");
    g.add_input("gate_layer", "mod_gate");
    g.add_input("cos_layer", "cos");
    g.add_input("sin_layer", "sin");

    let sh_sp = g.add_split("sh_sp", "mod_shift", NUM_SINGLE_LAYERS);
    let sc_sp = g.add_split("sc_sp", "mod_scale1", NUM_SINGLE_LAYERS);
    let gt_sp = g.add_split("gt_sp", "mod_gate", NUM_SINGLE_LAYERS);
    let cos_sp = g.add_split("cos_sp", "cos", NUM_SINGLE_LAYERS * 2);
    let sin_sp = g.add_split("sin_sp", "sin", NUM_SINGLE_LAYERS * 2);

    let mut cur = "in0".to_string();
    for i in 0..NUM_SINGLE_LAYERS {
        let next = if i + 1 == NUM_SINGLE_LAYERS {
            "out0".to_string()
        } else {
            format!("s{i:02}_out")
        };
        // Keep last block at edge_quant (Q8/FP16) to protect final velocity output precision
        let q = if i + 1 == NUM_SINGLE_LAYERS { edge_quant } else { body_quant };
        emit_parallel_block(
            &mut g,
            st,
            &format!("single_transformer_blocks.{i}"),
            &format!("s{i:02}"),
            &cur,
            &sh_sp[i],
            &sc_sp[i],
            &gt_sp[i],
            &cos_sp[i * 2],
            &sin_sp[i * 2],
            &cos_sp[i * 2 + 1],
            &sin_sp[i * 2 + 1],
            q,
            &next,
        )?;
        cur = next;
    }

    let stats = g.finish(&param_path)?;
    stats.report("single_blocks");
    println!("  [OK] {}", param_path.display());
    Ok(())
}

/// Convert final output head: LayerNorm(x) * scale1_out + shift_out -> proj_out (3072 -> 128, FP16).
fn convert_out_head(st: &SafeTensorsFile, tr_dir: &Path) -> Result<(), String> {
    let bin_path = tr_dir.join("out_head.ncnn.bin");
    let param_path = tr_dir.join("out_head.ncnn.param");
    let mut g = NcnnGraph::create(&bin_path)?;

    g.add_input("in0_layer", "in0");
    g.add_input("scale1_layer", "out_scale1");
    g.add_input("shift_layer", "out_shift");

    g.add_layernorm_no_affine("norm_out_ln", "in0", "h_ln", DIM, EPS);
    g.add_layer("BinaryOp", "norm_out_mul", &["h_ln", "out_scale1"], &["h_mul"], "0=2");
    g.add_layer("BinaryOp", "norm_out_add", &["h_mul", "out_shift"], &["h_mod"], "0=0");

    let (_, pw) = st.read_f32("proj_out.weight")?;
    g.add_gemm("proj_out", "h_mod", "out0", IN_CHANNELS, DIM, &pw, None, true)?;

    g.finish(&param_path)?;
    println!("  [OK] {}", param_path.display());
    Ok(())
}

/// Convert the full FLUX.3 Image Klein 5.6B Diffusion Transformer into `transformer/`.
///
/// Quantization policy:
/// - `Q4` (`dynamic-q4`):
///   - `txt_mode_blocks.0..4`, `context_embedder`, `mode_blocks.*.0`, `single_blocks.27` -> `Q8`
///   - `x_embedders.*`, `proj_out` -> `Fp16`
///   - `mode_blocks.{image,image_cond}.1..4`, `single_blocks.0..26` -> `Q4`
/// - `Q8` (`q8-hq`): all transformer blocks `Q8`, tiny embedders/proj_out `Fp16`.
/// - `Fp16`: everything `Fp16`.
pub fn convert_transformer(
    st: &SafeTensorsFile,
    out_dir: &Path,
    quant: QuantMode,
    calib: Option<&HashMap<String, Vec<f32>>>,
    alpha: f32,
) -> Result<(), String> {
    let tr_dir = out_dir.join("transformer");
    fs::create_dir_all(&tr_dir).map_err(|e| format!("create dir {}: {e}", tr_dir.display()))?;

    let sensitive_quant = match quant {
        QuantMode::Fp16 => QuantMode::Fp16,
        QuantMode::Q8 | QuantMode::Q4 => QuantMode::Q8,
        QuantMode::Q4Sq | QuantMode::Q8Sq => QuantMode::Q8Sq,
    };

    convert_time_mod(st, &tr_dir)?;

    convert_early_subgraph(
        st,
        &tr_dir,
        "early_txt",
        "context_embedder.weight",
        TXT_IN_DIM,
        sensitive_quant,
        "txt_mode_blocks",
        sensitive_quant,
        sensitive_quant,
        calib,
        alpha,
    )?;

    convert_early_subgraph(
        st,
        &tr_dir,
        "early_img",
        "x_embedders.image.weight",
        IN_CHANNELS,
        QuantMode::Fp16,
        "mode_blocks.image",
        quant,
        sensitive_quant,
        calib,
        alpha,
    )?;

    convert_early_subgraph(
        st,
        &tr_dir,
        "early_cond",
        "x_embedders.image_cond.weight",
        IN_CHANNELS,
        QuantMode::Fp16,
        "mode_blocks.image_cond",
        quant,
        sensitive_quant,
        calib,
        alpha,
    )?;

    convert_single_blocks(st, &tr_dir, quant, sensitive_quant, calib, alpha)?;
    convert_out_head(st, &tr_dir)?;

    Ok(())
}
