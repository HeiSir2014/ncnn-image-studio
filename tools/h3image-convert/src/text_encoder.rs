use crate::ncnn_writer::{NcnnGraph, QuantMode, NCNN_WEIGHT_TAG_BF16};
use crate::safetensors::SafeTensorsFile;
use half::bf16;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

/// Convert Qwen3-VL-32B (pruned 50 LLM layers) to:
/// - text_encoder/embedding.bin (BF16 tag 0x01348b83 + 151936 x 5120 bf16 rows)
/// - text_encoder/text_encoder.ncnn.{param,bin} (layers 0..=49 with DeepStack injection at 0, 1, 2)
pub fn convert_text_encoder(st: &SafeTensorsFile, out_dir: &Path, quant: QuantMode) -> Result<(), String> {
    let te_dir = out_dir.join("text_encoder");
    fs::create_dir_all(&te_dir).map_err(|e| format!("create dir {}: {e}", te_dir.display()))?;

    // 1. Write text_encoder/embedding.bin (BF16)
    {
        let emb_path = te_dir.join("embedding.bin");
        let (shape, emb_f32) = st.read_f32("model.embed_tokens.weight")?;
        assert_eq!(shape, vec![151936, 5120], "unexpected embed_tokens shape");
        let f = File::create(&emb_path).map_err(|e| format!("create {}: {e}", emb_path.display()))?;
        let mut w = BufWriter::with_capacity(16 * 1024 * 1024, f);
        w.write_all(&NCNN_WEIGHT_TAG_BF16.to_le_bytes()).map_err(|e| e.to_string())?;
        let mut buf = Vec::with_capacity(5120 * 2);
        for row in emb_f32.chunks_exact(5120) {
            buf.clear();
            for &v in row {
                buf.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            w.write_all(&buf).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
        println!("  [OK] text_encoder/embedding.bin");
    }

    // 2. Write text_encoder/text_encoder.ncnn.{param,bin}
    const NUM_LAYERS: usize = 50;
    const HIDDEN: usize = 5120;
    const Q_DIM: usize = 8192; // 64 * 128
    const KV_DIM: usize = 1024; // 8 * 128
    const QKV_DIM: usize = Q_DIM + KV_DIM * 2; // 10240
    const FFN: usize = 25600;
    const HEAD_DIM: usize = 128;
    const EPS: f32 = 1e-6;

    let mut g = NcnnGraph::create(te_dir.join("text_encoder.ncnn.bin"))?;
    g.add_input("embeddings", "embeddings");
    g.add_input("cos", "cos");
    let cos_sp = g.add_split("flat_9", "cos", NUM_LAYERS * 2);
    g.add_input("sin", "sin");
    let sin_sp = g.add_split("flat_10", "sin", NUM_LAYERS * 2);
    g.add_input("mask", "mask");
    let mask_sp = g.add_split("flat_15", "mask", NUM_LAYERS);
    g.add_input("deepstack0", "deepstack0");
    g.add_input("deepstack1", "deepstack1");
    g.add_input("deepstack2", "deepstack2");

    let mut cur = "embeddings".to_string();
    for i in 0..NUM_LAYERS {
        let p = format!("text{i}");
        let sp1 = g.add_split(&format!("{p}_sp1"), &cur, 2);

        let (_, in_ln) = st.read_f32(&format!("model.layers.{i}.input_layernorm.weight"))?;
        let n1 = format!("{p}_10");
        g.add_rmsnorm(&format!("{p}_rmsn_8"), &sp1[0], &n1, HIDDEN, EPS, &in_ln)?;

        // Fused QKV = concat([q_proj, k_proj, v_proj], dim=0) -> [10240, 5120]
        let (_, qw) = st.read_f32(&format!("model.layers.{i}.self_attn.q_proj.weight"))?;
        let (_, kw) = st.read_f32(&format!("model.layers.{i}.self_attn.k_proj.weight"))?;
        let (_, vw) = st.read_f32(&format!("model.layers.{i}.self_attn.v_proj.weight"))?;
        let mut qkv_w = Vec::with_capacity(QKV_DIM * HIDDEN);
        qkv_w.extend_from_slice(&qw);
        qkv_w.extend_from_slice(&kw);
        qkv_w.extend_from_slice(&vw);
        drop((qw, kw, vw));

        let qkv_flat = format!("{p}_qkv_flat");
        g.add_linear_no_bias(&format!("{p}_qkv_gemm"), &n1, &qkv_flat, QKV_DIM, HIDDEN, &qkv_w, quant)?;
        drop(qkv_w);

        let qkv_view = format!("{p}_qkv_view");
        g.add_layer("Reshape", &format!("{p}_qkv_reshape"), &[&qkv_flat], &[&qkv_view], "6=\"128,80,0h\"");
        let qkv_heads = format!("{p}_qkv_heads");
        g.add_layer("Permute", &format!("{p}_qkv_permute"), &[&qkv_view], &[&qkv_heads], "0=2");

        let q_raw = format!("{p}_15");
        let k_raw = format!("{p}_19");
        let v_raw = format!("{p}_24");
        g.add_layer("Slice", &format!("{p}_qkv_slice"), &[&qkv_heads], &[&q_raw, &k_raw, &v_raw], "-23300=3,64,8,8 1=0");

        let (_, q_nw) = st.read_f32(&format!("model.layers.{i}.self_attn.q_norm.weight"))?;
        let q_n = format!("{p}_17");
        g.add_rmsnorm(&format!("{p}_rmsn_9"), &q_raw, &q_n, HEAD_DIM, EPS, &q_nw)?;

        let (_, k_nw) = st.read_f32(&format!("model.layers.{i}.self_attn.k_norm.weight"))?;
        let k_n = format!("{p}_21");
        g.add_rmsnorm(&format!("{p}_rmsn_10"), &k_raw, &k_n, HEAD_DIM, EPS, &k_nw)?;

        let q_rp = format!("{p}_25");
        g.add_layer("RotaryEmbed", &format!("{p}_rope_0"), &[&q_n, &cos_sp[i * 2], &sin_sp[i * 2]], &[&q_rp], "0=0");
        let k_rp = format!("{p}_26");
        g.add_layer("RotaryEmbed", &format!("{p}_rope_1"), &[&k_n, &cos_sp[i * 2 + 1], &sin_sp[i * 2 + 1]], &[&k_rp], "0=0");

        let sdpa = format!("{p}_27");
        g.add_layer("SDPA", &format!("{p}_sdpa_20"), &[&q_rp, &k_rp, &v_raw, &mask_sp[i]], &[&sdpa], "5=1");
        let apm = format!("{p}_28");
        g.add_layer("Permute", &format!("{p}_transpose_19"), &[&sdpa], &[&apm], "0=2");
        let afl = format!("{p}_29");
        g.add_layer("Reshape", &format!("{p}_reshape_15"), &[&apm], &[&afl], "6=\"8192,0c\"");

        let (_, ow) = st.read_f32(&format!("model.layers.{i}.self_attn.o_proj.weight"))?;
        let o_out = format!("{p}_30");
        g.add_linear_no_bias(&format!("{p}_gemm_3"), &afl, &o_out, HIDDEN, Q_DIM, &ow, quant)?;
        drop(ow);

        let h_mid = format!("{p}_31");
        g.add_layer("BinaryOp", &format!("{p}_add_0"), &[&sp1[1], &o_out], &[&h_mid], "0=0");

        let sp2 = g.add_split(&format!("{p}_sp2"), &h_mid, 2);
        let (_, post_ln) = st.read_f32(&format!("model.layers.{i}.post_attention_layernorm.weight"))?;
        let n2 = format!("{p}_34");
        g.add_rmsnorm(&format!("{p}_rmsn_11"), &sp2[0], &n2, HIDDEN, EPS, &post_ln)?;

        let mlp_sp = g.add_split(&format!("{p}_mlp_sp"), &n2, 2);
        let (_, gw) = st.read_f32(&format!("model.layers.{i}.mlp.gate_proj.weight"))?;
        let g_out = format!("{p}_37");
        g.add_linear_no_bias(&format!("{p}_gemm_4"), &mlp_sp[0], &g_out, FFN, HIDDEN, &gw, quant)?;
        drop(gw);
        let g_act = format!("{p}_38");
        g.add_layer("Swish", &format!("{p}_silu_7"), &[&g_out], &[&g_act], "");

        let (_, uw) = st.read_f32(&format!("model.layers.{i}.mlp.up_proj.weight"))?;
        let u_out = format!("{p}_39");
        g.add_linear_no_bias(&format!("{p}_gemm_5"), &mlp_sp[1], &u_out, FFN, HIDDEN, &uw, quant)?;
        drop(uw);

        let swiglu = format!("{p}_40");
        g.add_layer("BinaryOp", &format!("{p}_mul_1"), &[&g_act, &u_out], &[&swiglu], "0=2");

        let (_, dw) = st.read_f32(&format!("model.layers.{i}.mlp.down_proj.weight"))?;
        let d_out = format!("{p}_41");
        g.add_linear_no_bias(&format!("{p}_gemm_6"), &swiglu, &d_out, HIDDEN, FFN, &dw, quant)?;
        drop(dw);

        let blk_out = format!("block_{i:02}");
        g.add_layer("BinaryOp", &format!("{p}_add_2"), &[&sp2[1], &d_out], &[&blk_out], "0=0");

        if i < 3 {
            let inj = format!("injected_{i}");
            g.add_layer("BinaryOp", &format!("inject_deepstack_{i}"), &[&blk_out, &format!("deepstack{i}")], &[&inj], "0=0");
            cur = inj;
        } else {
            cur = blk_out;
        }

        if (i + 1) % 10 == 0 {
            println!("    text_encoder layer {}/{NUM_LAYERS} converted", i + 1);
        }
    }

    g.add_layer("Noop", "text_output", &[&cur], &["out0"], "");
    g.finish(te_dir.join("text_encoder.ncnn.param"))?;
    println!("  [OK] text_encoder/text_encoder.ncnn.{{param,bin}}");
    Ok(())
}
