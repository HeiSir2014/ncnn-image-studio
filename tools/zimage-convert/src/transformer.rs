use crate::ncnn_writer::{NcnnGraph, QuantMode};
use crate::safetensors::SafeTensorsFile;
use std::path::Path;

const DIM: usize = 3840;
const HEADS: usize = 30;
const HEAD_DIM: usize = 128;
const FFN_HIDDEN: usize = 10240;
const NORM_EPS: f32 = 1e-5;

pub fn convert_all_transformer(st: &SafeTensorsFile, out_dir: &Path, quant: QuantMode) -> Result<(), String> {
    convert_cap_embedder(st, out_dir)?;
    convert_t_embedder(st, out_dir)?;
    convert_all_x_embedder(st, out_dir)?;
    convert_context_refiner(st, out_dir, quant)?;
    convert_noise_refiner(st, out_dir, quant)?;
    convert_unified(st, out_dir, quant)?;
    convert_all_final_layer(st, out_dir)?;
    Ok(())
}

fn convert_cap_embedder(st: &SafeTensorsFile, out_dir: &Path) -> Result<(), String> {
    let mut g = NcnnGraph::create(out_dir.join("z_image_turbo_transformer_cap_embedder.ncnn.bin"))?;
    g.add_input("in0_layer", "in0");

    let (_, norm_w) = st.read_f32("cap_embedder.0.weight")?;
    g.add_rmsnorm("cap_norm", "in0", "cap_normed", 2560, NORM_EPS, &norm_w)?;

    let (_, lin_w) = st.read_f32("cap_embedder.1.weight")?;
    let (_, lin_b) = st.read_f32("cap_embedder.1.bias")?;
    g.add_gemm("cap_linear", "cap_normed", "out0", DIM, 2560, &lin_w, Some(&lin_b), true)?;

    g.finish(out_dir.join("z_image_turbo_transformer_cap_embedder.ncnn.param"))?;
    println!("  [OK] z_image_turbo_transformer_cap_embedder");
    Ok(())
}

fn convert_t_embedder(st: &SafeTensorsFile, out_dir: &Path) -> Result<(), String> {
    let mut g = NcnnGraph::create(out_dir.join("z_image_turbo_transformer_t_embedder.ncnn.bin"))?;
    g.add_input("in0_layer", "in0");

    // Sinusoidal timestep embedding: half=128, max_period=10000
    // freqs[i] = exp(-ln(10000) * i / 128)
    let half = 128usize;
    let max_period_ln = (10000.0f64).ln();
    let freqs: Vec<f32> = (0..half)
        .map(|i| (-max_period_ln * (i as f64) / (half as f64)).exp() as f32)
        .collect();

    // in0: [w=1, h=steps] @ freqs^T [128, 1] + 0 -> args [w=128, h=steps] (zero bias keeps C bound for coopmat)
    let zero_bias = vec![0.0f32; half];
    g.add_gemm("t_freqs", "in0", "t_args", half, 1, &freqs, Some(&zero_bias), false)?;
    let args_sp = g.add_split("t_args_split", "t_args", 2);
    g.add_layer("UnaryOp", "t_cos_op", &[&args_sp[0]], &["t_cos"], "0=10"); // COS
    g.add_layer("UnaryOp", "t_sin_op", &[&args_sp[1]], &["t_sin"], "0=9");  // SIN
    g.add_layer("Concat", "t_sincos", &["t_cos", "t_sin"], &["t_emb_raw"], "0=1");

    // MLP: Linear(256 -> 1024, bias) -> SiLU -> Linear(1024 -> 256, bias)
    let (_, w0) = st.read_f32("t_embedder.mlp.0.weight")?;
    let (_, b0) = st.read_f32("t_embedder.mlp.0.bias")?;
    g.add_gemm("t_mlp0", "t_emb_raw", "t_h0", 1024, 256, &w0, Some(&b0), false)?;
    g.add_layer("Swish", "t_silu", &["t_h0"], &["t_h1"], "");

    let (_, w2) = st.read_f32("t_embedder.mlp.2.weight")?;
    let (_, b2) = st.read_f32("t_embedder.mlp.2.bias")?;
    g.add_gemm("t_mlp2", "t_h1", "out0", 256, 1024, &w2, Some(&b2), false)?;

    g.finish(out_dir.join("z_image_turbo_transformer_t_embedder.ncnn.param"))?;
    println!("  [OK] z_image_turbo_transformer_t_embedder");
    Ok(())
}

fn convert_all_x_embedder(st: &SafeTensorsFile, out_dir: &Path) -> Result<(), String> {
    let mut g = NcnnGraph::create(out_dir.join("z_image_turbo_transformer_all_x_embedder.ncnn.bin"))?;
    g.add_input("in0_layer", "in0");

    let (_, w) = st.read_f32("x_embedder.weight")?;
    let (_, b) = st.read_f32("x_embedder.bias")?;
    g.add_gemm("x_embed", "in0", "out0", DIM, 64, &w, Some(&b), true)?;

    g.finish(out_dir.join("z_image_turbo_transformer_all_x_embedder.ncnn.param"))?;
    println!("  [OK] z_image_turbo_transformer_all_x_embedder");
    Ok(())
}

/// Emit one JointTransformerBlock.
/// If `t_embed` is Some, uses z_image_modulation (Linear(256 -> 4*DIM, bias) without SiLU).
fn emit_joint_block(
    g: &mut NcnnGraph,
    st: &SafeTensorsFile,
    key_prefix: &str,
    tag: &str,
    x_in: &str,
    cos_q: &str,
    sin_q: &str,
    cos_k: &str,
    sin_k: &str,
    t_embed: Option<&str>,
    out_blob: &str,
    quant: QuantMode,
) -> Result<(), String> {
    let (scale_msa, gate_msa, scale_mlp, gate_mlp) = if let Some(t_emb) = t_embed {
        let (_, mod_w) = st.read_f32(&format!("{key_prefix}.adaLN_modulation.0.weight"))?;
        let (_, mod_b) = st.read_f32(&format!("{key_prefix}.adaLN_modulation.0.bias"))?;
        let mod_out = format!("{tag}_mod");
        g.add_gemm(
            &format!("{tag}_adaln"),
            t_emb,
            &mod_out,
            4 * DIM,
            256,
            &mod_w,
            Some(&mod_b),
            true,
        )?;
        let s_msa = format!("{tag}_s_msa");
        let g_msa = format!("{tag}_g_msa");
        let s_mlp = format!("{tag}_s_mlp");
        let g_mlp = format!("{tag}_g_mlp");
        g.add_layer(
            "Slice",
            &format!("{tag}_mod_slice"),
            &[&mod_out],
            &[&s_msa, &g_msa, &s_mlp, &g_mlp],
            "0=-233,-233,-233,-233 1=1",
        );
        (Some(s_msa), Some(g_msa), Some(s_mlp), Some(g_mlp))
    } else {
        (None, None, None, None)
    };

    // === Attention branch ===
    let sp1 = g.add_split(&format!("{tag}_sp1"), x_in, 2);

    let (_, an1_w) = st.read_f32(&format!("{key_prefix}.attention_norm1.weight"))?;
    let an1_out = format!("{tag}_an1");
    g.add_rmsnorm(&format!("{tag}_an1_l"), &sp1[1], &an1_out, DIM, NORM_EPS, &an1_w)?;

    let attn_in = if let Some(s_msa) = scale_msa {
        let s1 = format!("{tag}_s_msa_p1");
        g.add_layer("BinaryOp", &format!("{tag}_s_msa_add1"), &[&s_msa], &[&s1], "0=0 1=1 2=1.0");
        let mod_x = format!("{tag}_attn_in");
        g.add_layer("BinaryOp", &format!("{tag}_s_msa_mul"), &[&an1_out, &s1], &[&mod_x], "0=2");
        mod_x
    } else {
        an1_out
    };

    // QKV fused projection -> Slice into Q, K, V
    let (_, qkv_w) = st.read_f32(&format!("{key_prefix}.attention.qkv.weight"))?;
    let qkv_out = format!("{tag}_qkv");
    g.add_linear_no_bias(&format!("{tag}_qkv_l"), &attn_in, &qkv_out, 3 * DIM, DIM, &qkv_w, quant)?;
    let q_raw = format!("{tag}_q_raw");
    let k_raw = format!("{tag}_k_raw");
    let v_raw = format!("{tag}_v_raw");
    g.add_layer(
        "Slice",
        &format!("{tag}_qkv_sl"),
        &[&qkv_out],
        &[&q_raw, &k_raw, &v_raw],
        "0=-233,-233,-233 1=1",
    );

    // Q: Reshape(128, 30, -1) -> RMSNorm(128) -> Permute(2) -> RotaryEmbed(interleaved=1)
    let q_uf = format!("{tag}_q_uf");
    g.add_layer("Reshape", &format!("{tag}_q_rs"), &[&q_raw], &[&q_uf], &format!("0={HEAD_DIM} 1={HEADS} 2=-1"));
    let (_, qn_w) = st.read_f32(&format!("{key_prefix}.attention.q_norm.weight"))?;
    let q_n = format!("{tag}_q_n");
    g.add_rmsnorm(&format!("{tag}_q_ln"), &q_uf, &q_n, HEAD_DIM, NORM_EPS, &qn_w)?;
    let q_pm = format!("{tag}_q_pm");
    g.add_layer("Permute", &format!("{tag}_q_pm_l"), &[&q_n], &[&q_pm], "0=2");
    let q_rp = format!("{tag}_q_rp");
    g.add_layer("RotaryEmbed", &format!("{tag}_q_rp_l"), &[&q_pm, cos_q, sin_q], &[&q_rp], "0=1");

    // K: Reshape(128, 30, -1) -> RMSNorm(128) -> Permute(2) -> RotaryEmbed(interleaved=1)
    let k_uf = format!("{tag}_k_uf");
    g.add_layer("Reshape", &format!("{tag}_k_rs"), &[&k_raw], &[&k_uf], &format!("0={HEAD_DIM} 1={HEADS} 2=-1"));
    let (_, kn_w) = st.read_f32(&format!("{key_prefix}.attention.k_norm.weight"))?;
    let k_n = format!("{tag}_k_n");
    g.add_rmsnorm(&format!("{tag}_k_ln"), &k_uf, &k_n, HEAD_DIM, NORM_EPS, &kn_w)?;
    let k_pm = format!("{tag}_k_pm");
    g.add_layer("Permute", &format!("{tag}_k_pm_l"), &[&k_n], &[&k_pm], "0=2");
    let k_rp = format!("{tag}_k_rp");
    g.add_layer("RotaryEmbed", &format!("{tag}_k_rp_l"), &[&k_pm, cos_k, sin_k], &[&k_rp], "0=1");

    // V: Reshape(128, 30, -1) -> Permute(2)
    let v_uf = format!("{tag}_v_uf");
    g.add_layer("Reshape", &format!("{tag}_v_rs"), &[&v_raw], &[&v_uf], &format!("0={HEAD_DIM} 1={HEADS} 2=-1"));
    let v_pm = format!("{tag}_v_pm");
    g.add_layer("Permute", &format!("{tag}_v_pm_l"), &[&v_uf], &[&v_pm], "0=2");

    // SDPA (no mask) -> Permute(2) -> Reshape(3840, -1)
    let sdpa_out = format!("{tag}_sdpa");
    g.add_layer("SDPA", &format!("{tag}_sdpa_l"), &[&q_rp, &k_rp, &v_pm], &[&sdpa_out], "5=0");
    let a_pm = format!("{tag}_a_pm");
    g.add_layer("Permute", &format!("{tag}_a_pm_l"), &[&sdpa_out], &[&a_pm], "0=2");
    let a_fl = format!("{tag}_a_fl");
    g.add_layer("Reshape", &format!("{tag}_a_rs"), &[&a_pm], &[&a_fl], &format!("0={DIM} 1=-1"));

    // Out projection + attention_norm2
    let (_, out_w) = st.read_f32(&format!("{key_prefix}.attention.out.weight"))?;
    let a_proj = format!("{tag}_a_proj");
    g.add_linear_no_bias(&format!("{tag}_a_out"), &a_fl, &a_proj, DIM, DIM, &out_w, quant)?;

    let (_, an2_w) = st.read_f32(&format!("{key_prefix}.attention_norm2.weight"))?;
    let an2_out = format!("{tag}_an2");
    g.add_rmsnorm(&format!("{tag}_an2_l"), &a_proj, &an2_out, DIM, NORM_EPS, &an2_w)?;

    let attn_gated = if let Some(g_msa) = gate_msa {
        let g_th = format!("{tag}_g_msa_th");
        g.add_layer("TanH", &format!("{tag}_g_msa_tanh"), &[&g_msa], &[&g_th], "");
        let gated = format!("{tag}_a_gated");
        g.add_layer("BinaryOp", &format!("{tag}_g_msa_mul"), &[&an2_out, &g_th], &[&gated], "0=2");
        gated
    } else {
        an2_out
    };

    let h_mid = format!("{tag}_h_mid");
    g.add_layer("BinaryOp", &format!("{tag}_add1"), &[&sp1[0], &attn_gated], &[&h_mid], "0=0");

    // === FFN branch ===
    let sp2 = g.add_split(&format!("{tag}_sp2"), &h_mid, 2);

    let (_, fn1_w) = st.read_f32(&format!("{key_prefix}.ffn_norm1.weight"))?;
    let fn1_out = format!("{tag}_fn1");
    g.add_rmsnorm(&format!("{tag}_fn1_l"), &sp2[1], &fn1_out, DIM, NORM_EPS, &fn1_w)?;

    let ffn_in = if let Some(s_mlp) = scale_mlp {
        let s1 = format!("{tag}_s_mlp_p1");
        g.add_layer("BinaryOp", &format!("{tag}_s_mlp_add1"), &[&s_mlp], &[&s1], "0=0 1=1 2=1.0");
        let mod_x = format!("{tag}_ffn_in");
        g.add_layer("BinaryOp", &format!("{tag}_s_mlp_mul"), &[&fn1_out, &s1], &[&mod_x], "0=2");
        mod_x
    } else {
        fn1_out
    };

    // SwiGLU: w2(silu(w1(x)) * w3(x))
    let ffn_sp = g.add_split(&format!("{tag}_ffn_sp"), &ffn_in, 2);
    let (_, w1) = st.read_f32(&format!("{key_prefix}.feed_forward.w1.weight"))?;
    let w1_out = format!("{tag}_w1");
    g.add_linear_no_bias(&format!("{tag}_w1_l"), &ffn_sp[0], &w1_out, FFN_HIDDEN, DIM, &w1, quant)?;
    let w1_act = format!("{tag}_w1_act");
    g.add_layer("Swish", &format!("{tag}_silu"), &[&w1_out], &[&w1_act], "");

    let (_, w3) = st.read_f32(&format!("{key_prefix}.feed_forward.w3.weight"))?;
    let w3_out = format!("{tag}_w3");
    g.add_linear_no_bias(&format!("{tag}_w3_l"), &ffn_sp[1], &w3_out, FFN_HIDDEN, DIM, &w3, quant)?;

    let swiglu = format!("{tag}_swiglu");
    g.add_layer("BinaryOp", &format!("{tag}_swiglu_mul"), &[&w1_act, &w3_out], &[&swiglu], "0=2");

    let (_, w2) = st.read_f32(&format!("{key_prefix}.feed_forward.w2.weight"))?;
    let w2_out = format!("{tag}_w2");
    g.add_linear_no_bias(&format!("{tag}_w2_l"), &swiglu, &w2_out, DIM, FFN_HIDDEN, &w2, quant)?;

    let (_, fn2_w) = st.read_f32(&format!("{key_prefix}.ffn_norm2.weight"))?;
    let fn2_out = format!("{tag}_fn2");
    g.add_rmsnorm(&format!("{tag}_fn2_l"), &w2_out, &fn2_out, DIM, NORM_EPS, &fn2_w)?;

    let ffn_gated = if let Some(g_mlp) = gate_mlp {
        let g_th = format!("{tag}_g_mlp_th");
        g.add_layer("TanH", &format!("{tag}_g_mlp_tanh"), &[&g_mlp], &[&g_th], "");
        let gated = format!("{tag}_f_gated");
        g.add_layer("BinaryOp", &format!("{tag}_g_mlp_mul"), &[&fn2_out, &g_th], &[&gated], "0=2");
        gated
    } else {
        fn2_out
    };

    g.add_layer("BinaryOp", &format!("{tag}_add2"), &[&sp2[0], &ffn_gated], &[out_blob], "0=0");
    Ok(())
}

fn convert_context_refiner(st: &SafeTensorsFile, out_dir: &Path, quant: QuantMode) -> Result<(), String> {
    let mut g = NcnnGraph::create(out_dir.join("z_image_turbo_transformer_context_refiner.ncnn.bin"))?;
    g.add_input("in0_layer", "in0");
    g.add_input("in1_layer", "in1");
    g.add_input("in2_layer", "in2");

    let n = 2usize;
    let cos_sp = g.add_split("cos_sp", "in1", n * 2);
    let sin_sp = g.add_split("sin_sp", "in2", n * 2);

    let mut cur = "in0".to_string();
    for i in 0..n {
        let next = if i + 1 == n { "out0".to_string() } else { format!("cr_{i}_out") };
        emit_joint_block(
            &mut g,
            st,
            &format!("context_refiner.{i}"),
            &format!("cr{i}"),
            &cur,
            &cos_sp[i * 2],
            &sin_sp[i * 2],
            &cos_sp[i * 2 + 1],
            &sin_sp[i * 2 + 1],
            None,
            &next,
            quant,
        )?;
        cur = next;
    }

    g.finish(out_dir.join("z_image_turbo_transformer_context_refiner.ncnn.param"))?;
    println!("  [OK] z_image_turbo_transformer_context_refiner");
    Ok(())
}

fn convert_noise_refiner(st: &SafeTensorsFile, out_dir: &Path, quant: QuantMode) -> Result<(), String> {
    let mut g = NcnnGraph::create(out_dir.join("z_image_turbo_transformer_noise_refiner.ncnn.bin"))?;
    g.add_input("in0_layer", "in0");
    g.add_input("in1_layer", "in1");
    g.add_input("in2_layer", "in2");
    g.add_input("in3_layer", "in3");

    let n = 2usize;
    let cos_sp = g.add_split("cos_sp", "in1", n * 2);
    let sin_sp = g.add_split("sin_sp", "in2", n * 2);
    let t_sp = g.add_split("t_sp", "in3", n);

    let mut cur = "in0".to_string();
    for i in 0..n {
        let next = if i + 1 == n { "out0".to_string() } else { format!("nr_{i}_out") };
        emit_joint_block(
            &mut g,
            st,
            &format!("noise_refiner.{i}"),
            &format!("nr{i}"),
            &cur,
            &cos_sp[i * 2],
            &sin_sp[i * 2],
            &cos_sp[i * 2 + 1],
            &sin_sp[i * 2 + 1],
            Some(&t_sp[i]),
            &next,
            quant,
        )?;
        cur = next;
    }

    g.finish(out_dir.join("z_image_turbo_transformer_noise_refiner.ncnn.param"))?;
    println!("  [OK] z_image_turbo_transformer_noise_refiner");
    Ok(())
}

fn convert_unified(st: &SafeTensorsFile, out_dir: &Path, quant: QuantMode) -> Result<(), String> {
    let mut g = NcnnGraph::create(out_dir.join("z_image_turbo_transformer_unified.ncnn.bin"))?;
    g.add_input("in0_layer", "in0");
    g.add_input("in1_layer", "in1");
    g.add_input("in2_layer", "in2");
    g.add_input("in3_layer", "in3");

    let n = 30usize;
    let cos_sp = g.add_split("cos_sp", "in1", n * 2);
    let sin_sp = g.add_split("sin_sp", "in2", n * 2);
    let t_sp = g.add_split("t_sp", "in3", n);

    let mut cur = "in0".to_string();
    for i in 0..n {
        let next = if i + 1 == n { "out0".to_string() } else { format!("u_{i:02}_out") };
        emit_joint_block(
            &mut g,
            st,
            &format!("layers.{i}"),
            &format!("u{i:02}"),
            &cur,
            &cos_sp[i * 2],
            &sin_sp[i * 2],
            &cos_sp[i * 2 + 1],
            &sin_sp[i * 2 + 1],
            Some(&t_sp[i]),
            &next,
            quant,
        )?;
        cur = next;
        if (i + 1) % 10 == 0 {
            println!("    unified block {}/{n} converted", i + 1);
        }
    }

    g.finish(out_dir.join("z_image_turbo_transformer_unified.ncnn.param"))?;
    println!("  [OK] z_image_turbo_transformer_unified");
    Ok(())
}

fn convert_all_final_layer(st: &SafeTensorsFile, out_dir: &Path) -> Result<(), String> {
    let mut g = NcnnGraph::create(out_dir.join("z_image_turbo_transformer_all_final_layer.ncnn.bin"))?;
    g.add_input("in0_layer", "in0");
    g.add_input("in1_layer", "in1");

    // scale = adaLN_modulation(in1) = Linear(SiLU(in1))
    g.add_layer("Swish", "fl_silu", &["in1"], &["t_act"], "");
    let (_, mod_w) = st.read_f32("final_layer.adaLN_modulation.1.weight")?;
    let (_, mod_b) = st.read_f32("final_layer.adaLN_modulation.1.bias")?;
    g.add_gemm("fl_adaln", "t_act", "fl_scale", DIM, 256, &mod_w, Some(&mod_b), false)?;
    g.add_layer("BinaryOp", "fl_scale_p1", &["fl_scale"], &["fl_scale1"], "0=0 1=1 2=1.0");

    // norm_final(in0) * (1 + scale)
    g.add_layernorm_no_affine("fl_norm", "in0", "fl_normed", DIM, 1e-6);
    g.add_layer("BinaryOp", "fl_mod", &["fl_normed", "fl_scale1"], &["fl_moded"], "0=2");

    // linear(3840 -> 64, bias)
    let (_, lin_w) = st.read_f32("final_layer.linear.weight")?;
    let (_, lin_b) = st.read_f32("final_layer.linear.bias")?;
    g.add_gemm("fl_linear", "fl_moded", "out0", 64, DIM, &lin_w, Some(&lin_b), false)?;

    g.finish(out_dir.join("z_image_turbo_transformer_all_final_layer.ncnn.param"))?;
    println!("  [OK] z_image_turbo_transformer_all_final_layer");
    Ok(())
}
