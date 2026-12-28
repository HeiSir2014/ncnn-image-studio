use crate::ncnn_writer::{NcnnGraph, QuantMode};
use crate::safetensors::SafeTensorsFile;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// Convert Qwen3-VL-8B text backbone (all 36 layers; lm_head & vision tower pruned) to
/// `text_encoder/text_encoder.ncnn.{param,bin}` for Ideogram 4.6.
///
/// Extracts raw unnormalized outputs of 0-based layers [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35]
/// and interleaves them into [53248, seq] with per-token layout `out[h * 13 + tap_idx]`
/// (matching ComfyUI `permute(0, 2, 3, 1).reshape(B, seq, 53248)`).
///
/// Inputs:
///   in0 = input_ids [seq]
///   in1 = attention_mask [seq, seq]
///   in2 = cos [64, seq]
///   in3 = sin [64, seq]
/// Output:
///   out0 = prompt_embeds [53248, seq]
pub fn convert_text_encoder(
    st: &SafeTensorsFile,
    out_dir: &Path,
    quant: QuantMode,
    calib: Option<&HashMap<String, Vec<f32>>>,
    alpha: f32,
) -> Result<(), String> {
    let te_dir = out_dir.join("text_encoder");
    fs::create_dir_all(&te_dir).map_err(|e| format!("create dir {}: {e}", te_dir.display()))?;
    let param_path = te_dir.join("text_encoder.ncnn.param");
    let bin_path = te_dir.join("text_encoder.ncnn.bin");
    let mut g = NcnnGraph::create(&bin_path)?;
    g.set_calib(calib.cloned(), alpha);

    const NUM_LAYERS: usize = 36;
    const TAP_LAYERS: [usize; 13] = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35];
    const HIDDEN: usize = 4096;
    const INTERMEDIATE: usize = 12288;
    const Q_HEADS: usize = 32;
    const KV_HEADS: usize = 8;
    const HEAD_DIM: usize = 128;
    const VOCAB: usize = 151936;
    const EPS: f32 = 1e-6;

    let prefix = if st.has("model.language_model.embed_tokens.weight") {
        "model.language_model"
    } else {
        "model"
    };

    g.add_input("in0_layer", "in0");
    g.add_input("in1_layer", "in1");
    g.add_input("in2_layer", "in2");
    g.add_input("in3_layer", "in3");

    let mask_splits = g.add_split("mask_split", "in1", NUM_LAYERS);
    let cos_splits = g.add_split("cos_split", "in2", NUM_LAYERS * 2);
    let sin_splits = g.add_split("sin_split", "in3", NUM_LAYERS * 2);

    // Automatically un-rotates int8_convrot embed_tokens via SafeTensorsFile::read_f32
    let (_, embed_w) = st.read_f32(&format!("{prefix}.embed_tokens.weight"))?;
    let mut hidden = "h_embed".to_string();
    g.add_embed("embed_tokens", "in0", &hidden, HIDDEN, VOCAB, &embed_w, true)?;

    let mut taps: Vec<String> = Vec::with_capacity(TAP_LAYERS.len());

    for i in 0..NUM_LAYERS {
        let p = format!("l{i:02}");
        let sp = g.add_split(&format!("{p}_res_split"), &hidden, 2);

        let (_, in_ln) = st.read_f32(&format!("{prefix}.layers.{i}.input_layernorm.weight"))?;
        let norm1 = format!("{p}_norm1");
        g.add_rmsnorm(&format!("{p}_in_ln"), &sp[1], &norm1, HIDDEN, EPS, &in_ln)?;

        let (_, qw) = st.read_f32(&format!("{prefix}.layers.{i}.self_attn.q_proj.weight"))?;
        let (_, kw) = st.read_f32(&format!("{prefix}.layers.{i}.self_attn.k_proj.weight"))?;
        let (_, vw) = st.read_f32(&format!("{prefix}.layers.{i}.self_attn.v_proj.weight"))?;
        let mut qkv_w = Vec::with_capacity(qw.len() + kw.len() + vw.len());
        qkv_w.extend_from_slice(&qw);
        qkv_w.extend_from_slice(&kw);
        qkv_w.extend_from_slice(&vw);
        let qkv_out = format!("{p}_qkv");
        g.add_linear_no_bias(
            &format!("{p}_qkv_l"),
            &norm1,
            &qkv_out,
            (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM,
            HIDDEN,
            &qkv_w,
            quant,
        )?;
        let q_proj = format!("{p}_q_proj");
        let k_proj = format!("{p}_k_proj");
        let v_proj = format!("{p}_v_proj");
        g.add_layer(
            "Slice",
            &format!("{p}_qkv_sl"),
            &[&qkv_out],
            &[&q_proj, &k_proj, &v_proj],
            &format!("-23300=3,{},{},-233 1=1", Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM),
        );

        let q_unflat = format!("{p}_q_unflat");
        g.add_layer("Reshape", &format!("{p}_q_rs"), &[&q_proj], &[&q_unflat], &format!("0={HEAD_DIM} 1={Q_HEADS} 2=-1"));
        let (_, q_nw) = st.read_f32(&format!("{prefix}.layers.{i}.self_attn.q_norm.weight"))?;
        let q_norm = format!("{p}_q_norm");
        g.add_rmsnorm(&format!("{p}_q_ln"), &q_unflat, &q_norm, HEAD_DIM, EPS, &q_nw)?;
        let q_perm = format!("{p}_q_perm");
        g.add_layer("Permute", &format!("{p}_q_pm"), &[&q_norm], &[&q_perm], "0=2");
        let q_rope = format!("{p}_q_rope");
        g.add_layer("RotaryEmbed", &format!("{p}_q_rp"), &[&q_perm, &cos_splits[i * 2], &sin_splits[i * 2]], &[&q_rope], "0=0");

        let k_unflat = format!("{p}_k_unflat");
        g.add_layer("Reshape", &format!("{p}_k_rs"), &[&k_proj], &[&k_unflat], &format!("0={HEAD_DIM} 1={KV_HEADS} 2=-1"));
        let (_, k_nw) = st.read_f32(&format!("{prefix}.layers.{i}.self_attn.k_norm.weight"))?;
        let k_norm = format!("{p}_k_norm");
        g.add_rmsnorm(&format!("{p}_k_ln"), &k_unflat, &k_norm, HEAD_DIM, EPS, &k_nw)?;
        let k_perm = format!("{p}_k_perm");
        g.add_layer("Permute", &format!("{p}_k_pm"), &[&k_norm], &[&k_perm], "0=2");
        let k_rope = format!("{p}_k_rope");
        g.add_layer("RotaryEmbed", &format!("{p}_k_rp"), &[&k_perm, &cos_splits[i * 2 + 1], &sin_splits[i * 2 + 1]], &[&k_rope], "0=0");

        let v_unflat = format!("{p}_v_unflat");
        g.add_layer("Reshape", &format!("{p}_v_rs"), &[&v_proj], &[&v_unflat], &format!("0={HEAD_DIM} 1={KV_HEADS} 2=-1"));
        let v_perm = format!("{p}_v_perm");
        g.add_layer("Permute", &format!("{p}_v_pm"), &[&v_unflat], &[&v_perm], "0=2");

        let attn = format!("{p}_sdpa");
        g.add_layer("SDPA", &format!("{p}_attn"), &[&q_rope, &k_rope, &v_perm, &mask_splits[i]], &[&attn], "5=1");
        let attn_perm = format!("{p}_attn_pm");
        g.add_layer("Permute", &format!("{p}_apm"), &[&attn], &[&attn_perm], "0=2");
        let attn_flat = format!("{p}_attn_flat");
        g.add_layer("Reshape", &format!("{p}_ars"), &[&attn_perm], &[&attn_flat], &format!("0={} 1=-1", Q_HEADS * HEAD_DIM));

        let (_, ow) = st.read_f32(&format!("{prefix}.layers.{i}.self_attn.o_proj.weight"))?;
        let o_proj = format!("{p}_o_proj");
        g.add_linear_no_bias(&format!("{p}_o"), &attn_flat, &o_proj, HIDDEN, Q_HEADS * HEAD_DIM, &ow, quant)?;
        let h_mid = format!("{p}_h_mid");
        g.add_layer("BinaryOp", &format!("{p}_add1"), &[&sp[0], &o_proj], &[&h_mid], "0=0");

        let sp2 = g.add_split(&format!("{p}_res2_split"), &h_mid, 2);
        let (_, post_ln) = st.read_f32(&format!("{prefix}.layers.{i}.post_attention_layernorm.weight"))?;
        let norm2 = format!("{p}_norm2");
        g.add_rmsnorm(&format!("{p}_post_ln"), &sp2[1], &norm2, HIDDEN, EPS, &post_ln)?;

        let (_, gate_w) = st.read_f32(&format!("{prefix}.layers.{i}.mlp.gate_proj.weight"))?;
        let (_, up_w) = st.read_f32(&format!("{prefix}.layers.{i}.mlp.up_proj.weight"))?;
        let mut gate_up_w = Vec::with_capacity(gate_w.len() + up_w.len());
        gate_up_w.extend_from_slice(&gate_w);
        gate_up_w.extend_from_slice(&up_w);
        let gate_up_out = format!("{p}_gate_up");
        g.add_linear_no_bias(
            &format!("{p}_gate_up_l"),
            &norm2,
            &gate_up_out,
            2 * INTERMEDIATE,
            HIDDEN,
            &gate_up_w,
            quant,
        )?;
        let gate_out = format!("{p}_gate");
        let up_out = format!("{p}_up");
        g.add_layer(
            "Slice",
            &format!("{p}_gu_sl"),
            &[&gate_up_out],
            &[&gate_out, &up_out],
            &format!("-23300=2,{INTERMEDIATE},-233 1=1"),
        );

        let swiglu = format!("{p}_swiglu");
        g.add_layer("IdeogramSwiGLU", &format!("{p}_swiglu_l"), &[&gate_out, &up_out], &[&swiglu], "");

        let (_, down_w) = st.read_f32(&format!("{prefix}.layers.{i}.mlp.down_proj.weight"))?;
        let down_out = format!("{p}_down");
        g.add_linear_no_bias(&format!("{p}_down_l"), &swiglu, &down_out, HIDDEN, INTERMEDIATE, &down_w, quant)?;

        let layer_out = format!("{p}_out");
        g.add_layer("BinaryOp", &format!("{p}_add2"), &[&sp2[0], &down_out], &[&layer_out], "0=0");

        if TAP_LAYERS.contains(&i) {
            if i + 1 == NUM_LAYERS {
                taps.push(layer_out);
                hidden = String::new();
            } else {
                let tap_sp = g.add_split(&format!("{p}_tap_sp"), &layer_out, 2);
                taps.push(tap_sp[0].clone());
                hidden = tap_sp[1].clone();
            }
        } else {
            hidden = layer_out;
        }
    }

    // Interleaved channel layout: Concat(13) -> [53248, seq] as (tap=13, h=4096) per token
    // -> Reshape(w=4096, h=13, c=seq) -> Permute(0=1: swap h,w => w=13, h=4096, c=seq)
    // -> Reshape(w=53248, h=seq) => out[token, h * 13 + tap_idx]
    let tap_refs: Vec<&str> = taps.iter().map(|s| s.as_str()).collect();
    g.add_layer("Concat", "concat_hidden_13", &tap_refs, &["taps_cat"], "0=1");
    g.add_layer("Reshape", "taps_rs3", &["taps_cat"], &["taps_3d"], &format!("0={HIDDEN} 1=13 2=-1"));
    g.add_layer("Permute", "taps_pm", &["taps_3d"], &["taps_interleaved"], "0=1");
    g.add_layer("Reshape", "taps_rs2", &["taps_interleaved"], &["out0"], &format!("0={} 1=-1", HIDDEN * 13));

    let stats = g.finish(&param_path)?;
    stats.report("text_encoder");
    println!("  [OK] {}", param_path.display());
    Ok(())
}
