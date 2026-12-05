use crate::ncnn_writer::{NcnnGraph, QuantMode};
use crate::safetensors::SafeTensorsFile;
use std::path::Path;

/// Convert Qwen3-4B (qwen_3_4b_fp8_mixed.safetensors) to z_image_turbo_text_encoder.ncnn.{param,bin}.
/// Z-Image uses hidden_states[-2] (output of layer 34 out of 36 layers 0..35, no final RMSNorm).
/// Inputs:  in0 = input_ids [seq], in1 = attention_mask [seq, seq], in2 = cos [64, seq], in3 = sin [64, seq]
/// Output:  out0 = hidden [2560, seq]
pub fn convert_text_encoder(st: &SafeTensorsFile, out_dir: &Path, quant: QuantMode) -> Result<(), String> {
    let param_path = out_dir.join("z_image_turbo_text_encoder.ncnn.param");
    let bin_path = out_dir.join("z_image_turbo_text_encoder.ncnn.bin");
    let mut g = NcnnGraph::create(&bin_path)?;

    const NUM_LAYERS: usize = 35; // layers 0..=34 (hidden_states[-2])
    const HIDDEN: usize = 2560;
    const INTERMEDIATE: usize = 9728;
    const Q_HEADS: usize = 32;
    const KV_HEADS: usize = 8;
    const HEAD_DIM: usize = 128;
    const VOCAB: usize = 151936;
    const EPS: f32 = 1e-6;

    g.add_input("in0_layer", "in0");
    g.add_input("in1_layer", "in1");
    g.add_input("in2_layer", "in2");
    g.add_input("in3_layer", "in3");

    let mask_splits = g.add_split("mask_split", "in1", NUM_LAYERS);
    let cos_splits = g.add_split("cos_split", "in2", NUM_LAYERS * 2);
    let sin_splits = g.add_split("sin_split", "in3", NUM_LAYERS * 2);

    let (_, embed_w) = st.read_f32("model.embed_tokens.weight")?;
    let mut hidden = "h_embed".to_string();
    g.add_embed("embed_tokens", "in0", &hidden, HIDDEN, VOCAB, &embed_w, true)?;

    for i in 0..NUM_LAYERS {
        let p = format!("l{i:02}");
        let sp = g.add_split(&format!("{p}_res_split"), &hidden, 2);

        // input_layernorm
        let (_, in_ln) = st.read_f32(&format!("model.layers.{i}.input_layernorm.weight"))?;
        let norm1 = format!("{p}_norm1");
        g.add_rmsnorm(&format!("{p}_in_ln"), &sp[1], &norm1, HIDDEN, EPS, &in_ln)?;

        let qkv_in = g.add_split(&format!("{p}_qkv_in"), &norm1, 3);

        // Q projection + RMSNorm + Permute + RoPE
        let (_, qw) = st.read_f32(&format!("model.layers.{i}.self_attn.q_proj.weight"))?;
        let q_proj = format!("{p}_q_proj");
        g.add_linear_no_bias(&format!("{p}_q"), &qkv_in[0], &q_proj, Q_HEADS * HEAD_DIM, HIDDEN, &qw, quant)?;
        let q_unflat = format!("{p}_q_unflat");
        g.add_layer("Reshape", &format!("{p}_q_rs"), &[&q_proj], &[&q_unflat], &format!("0={HEAD_DIM} 1={Q_HEADS} 2=-1"));
        let (_, q_nw) = st.read_f32(&format!("model.layers.{i}.self_attn.q_norm.weight"))?;
        let q_norm = format!("{p}_q_norm");
        g.add_rmsnorm(&format!("{p}_q_ln"), &q_unflat, &q_norm, HEAD_DIM, EPS, &q_nw)?;
        let q_perm = format!("{p}_q_perm");
        g.add_layer("Permute", &format!("{p}_q_pm"), &[&q_norm], &[&q_perm], "0=2");
        let q_rope = format!("{p}_q_rope");
        g.add_layer("RotaryEmbed", &format!("{p}_q_rp"), &[&q_perm, &cos_splits[i * 2], &sin_splits[i * 2]], &[&q_rope], "0=0");

        // K projection + RMSNorm + Permute + RoPE
        let (_, kw) = st.read_f32(&format!("model.layers.{i}.self_attn.k_proj.weight"))?;
        let k_proj = format!("{p}_k_proj");
        g.add_linear_no_bias(&format!("{p}_k"), &qkv_in[1], &k_proj, KV_HEADS * HEAD_DIM, HIDDEN, &kw, quant)?;
        let k_unflat = format!("{p}_k_unflat");
        g.add_layer("Reshape", &format!("{p}_k_rs"), &[&k_proj], &[&k_unflat], &format!("0={HEAD_DIM} 1={KV_HEADS} 2=-1"));
        let (_, k_nw) = st.read_f32(&format!("model.layers.{i}.self_attn.k_norm.weight"))?;
        let k_norm = format!("{p}_k_norm");
        g.add_rmsnorm(&format!("{p}_k_ln"), &k_unflat, &k_norm, HEAD_DIM, EPS, &k_nw)?;
        let k_perm = format!("{p}_k_perm");
        g.add_layer("Permute", &format!("{p}_k_pm"), &[&k_norm], &[&k_perm], "0=2");
        let k_rope = format!("{p}_k_rope");
        g.add_layer("RotaryEmbed", &format!("{p}_k_rp"), &[&k_perm, &cos_splits[i * 2 + 1], &sin_splits[i * 2 + 1]], &[&k_rope], "0=0");

        // V projection + Permute
        let (_, vw) = st.read_f32(&format!("model.layers.{i}.self_attn.v_proj.weight"))?;
        let v_proj = format!("{p}_v_proj");
        g.add_linear_no_bias(&format!("{p}_v"), &qkv_in[2], &v_proj, KV_HEADS * HEAD_DIM, HIDDEN, &vw, quant)?;
        let v_unflat = format!("{p}_v_unflat");
        g.add_layer("Reshape", &format!("{p}_v_rs"), &[&v_proj], &[&v_unflat], &format!("0={HEAD_DIM} 1={KV_HEADS} 2=-1"));
        let v_perm = format!("{p}_v_perm");
        g.add_layer("Permute", &format!("{p}_v_pm"), &[&v_unflat], &[&v_perm], "0=2");

        // SDPA (supports GQA natively: 32 Q heads, 8 KV heads, attn_mask=1)
        let attn = format!("{p}_sdpa");
        g.add_layer("SDPA", &format!("{p}_attn"), &[&q_rope, &k_rope, &v_perm, &mask_splits[i]], &[&attn], "5=1");
        let attn_perm = format!("{p}_attn_pm");
        g.add_layer("Permute", &format!("{p}_apm"), &[&attn], &[&attn_perm], "0=2");
        let attn_flat = format!("{p}_attn_flat");
        g.add_layer("Reshape", &format!("{p}_ars"), &[&attn_perm], &[&attn_flat], &format!("0={} 1=-1", Q_HEADS * HEAD_DIM));

        // O projection + residual
        let (_, ow) = st.read_f32(&format!("model.layers.{i}.self_attn.o_proj.weight"))?;
        let o_proj = format!("{p}_o_proj");
        g.add_linear_no_bias(&format!("{p}_o"), &attn_flat, &o_proj, HIDDEN, Q_HEADS * HEAD_DIM, &ow, quant)?;
        let h_mid = format!("{p}_h_mid");
        g.add_layer("BinaryOp", &format!("{p}_add1"), &[&sp[0], &o_proj], &[&h_mid], "0=0");

        // post_attention_layernorm + SwiGLU MLP
        let sp2 = g.add_split(&format!("{p}_res2_split"), &h_mid, 2);
        let (_, post_ln) = st.read_f32(&format!("model.layers.{i}.post_attention_layernorm.weight"))?;
        let norm2 = format!("{p}_norm2");
        g.add_rmsnorm(&format!("{p}_post_ln"), &sp2[1], &norm2, HIDDEN, EPS, &post_ln)?;

        let mlp_in = g.add_split(&format!("{p}_mlp_in"), &norm2, 2);
        let (_, gate_w) = st.read_f32(&format!("model.layers.{i}.mlp.gate_proj.weight"))?;
        let gate_out = format!("{p}_gate");
        g.add_linear_no_bias(&format!("{p}_gate_l"), &mlp_in[0], &gate_out, INTERMEDIATE, HIDDEN, &gate_w, quant)?;
        let gate_act = format!("{p}_gate_act");
        g.add_layer("Swish", &format!("{p}_silu"), &[&gate_out], &[&gate_act], "");

        let (_, up_w) = st.read_f32(&format!("model.layers.{i}.mlp.up_proj.weight"))?;
        let up_out = format!("{p}_up");
        g.add_linear_no_bias(&format!("{p}_up_l"), &mlp_in[1], &up_out, INTERMEDIATE, HIDDEN, &up_w, quant)?;

        let swiglu = format!("{p}_swiglu");
        g.add_layer("BinaryOp", &format!("{p}_mul"), &[&gate_act, &up_out], &[&swiglu], "0=2");

        let (_, down_w) = st.read_f32(&format!("model.layers.{i}.mlp.down_proj.weight"))?;
        let down_out = format!("{p}_down");
        g.add_linear_no_bias(&format!("{p}_down_l"), &swiglu, &down_out, HIDDEN, INTERMEDIATE, &down_w, quant)?;

        let next_h = if i + 1 == NUM_LAYERS {
            "out0".to_string()
        } else {
            format!("{p}_out")
        };
        g.add_layer("BinaryOp", &format!("{p}_add2"), &[&sp2[0], &down_out], &[&next_h], "0=0");
        hidden = next_h;
    }

    g.finish(&param_path)?;
    println!("  wrote {}", param_path.display());
    Ok(())
}
