use crate::ncnn_writer::{NcnnGraph, QuantMode};
use crate::safetensors::SafeTensorsFile;
use half::bf16;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::Path;

const HIDDEN: usize = 5376;
const HEADS: usize = 56;
const HEAD_DIM: usize = 128;
const INNER: usize = HEADS * HEAD_DIM; // 7168
const FFN: usize = 14336;
const NUM_LAYERS: usize = 50;
const MOD_WIDTH: usize = 96768; // 3 * 6 * 5376
const FINAL_MOD_WIDTH: usize = 10752; // 2 * 5376
const ROPE_DIM: usize = 96;
const ROPE_HALF: usize = ROPE_DIM / 2;

/// Convert partial split-half RoPE channels [0..96] -> interleaved pairs (0,48,1,49,...,47,95),
/// leaving passthrough channels [96..128] unchanged. Matches ncnn RotaryEmbed(0=1).
fn permute_split_half_to_interleaved_1d(src: &[f32]) -> Vec<f32> {
    assert_eq!(src.len(), HEAD_DIM);
    let mut dst = vec![0.0f32; HEAD_DIM];
    for ch in 0..HEAD_DIM {
        let s = if ch < ROPE_DIM {
            if (ch & 1) == 0 { ch / 2 } else { ROPE_HALF + ch / 2 }
        } else {
            ch
        };
        dst[ch] = src[s];
    }
    dst
}

fn permute_qkv_split_half_to_interleaved(src: &[f32]) -> Vec<f32> {
    assert_eq!(src.len(), INNER * 3 * HIDDEN);
    let mut dst = src.to_vec();
    // Permute Q (part 0) and K (part 1) per head; leave V (part 2) untouched.
    for part in 0..2 {
        for h in 0..HEADS {
            let head_base = (part * HEADS + h) * HEAD_DIM;
            for ch in 0..ROPE_DIM {
                let s_ch = if (ch & 1) == 0 { ch / 2 } else { ROPE_HALF + ch / 2 };
                let s_row = head_base + s_ch;
                let d_row = head_base + ch;
                dst[d_row * HIDDEN..(d_row + 1) * HIDDEN]
                    .copy_from_slice(&src[s_row * HIDDEN..(s_row + 1) * HIDDEN]);
            }
        }
    }
    dst
}

const SAMPLE_SIGMAS: [f32; 7] = [
    1.0,
    0.96752369403839111,
    0.88754850625991821,
    0.75,
    0.53277391195297241,
    0.23200887441635132,
    0.0,
];
const REFERENCE_NOISE_AUG: f32 = 0.999;

fn sha256_text(hasher: &mut Sha256, s: &str) {
    let n = s.len() as u64;
    hasher.update(n.to_le_bytes());
    hasher.update(s.as_bytes());
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(out, "{:02x}", b);
    }
    out
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("open {:?}: {e}", path))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("read {:?}: {e}", path))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_encode(&hasher.finalize()))
}

fn pdd_timestep(step: usize) -> f32 {
    let sigma = 1.0f32 - (1.0f32 - SAMPLE_SIGMAS[step]);
    1.0f32 - sigma
}

fn condition_schedule_identity_6() -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"pdd-bf16-conditioning-v1");
    for v in [6u32, 256, 128, 5376, 50, 96768, 10752] {
        hasher.update(v.to_le_bytes());
    }
    for &s in &SAMPLE_SIGMAS {
        hasher.update(s.to_bits().to_le_bytes());
    }
    hasher.update(REFERENCE_NOISE_AUG.to_bits().to_le_bytes());
    hasher.update(10000.0f32.to_bits().to_le_bytes());
    for step in 0..6 {
        hasher.update(pdd_timestep(step).to_bits().to_le_bytes());
    }
    let hex = hex_encode(&hasher.finalize());
    assert_eq!(
        hex,
        "1f22e9e8eb77f0c09fe64acc58fef80f8f685fd2c008ce75da0aaa5acacf5964",
        "schedule identity mismatch!"
    );
    hex
}

fn write_string(w: &mut impl Write, s: &str) -> Result<(), String> {
    w.write_all(&(s.len() as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(s.as_bytes()).map_err(|e| e.to_string())
}

fn eval_t_emb(table: &[f32], grid_len: usize, t_dim: usize, t: f32) -> Vec<f32> {
    let pos = t.clamp(0.0, 1.0) * (grid_len - 1) as f32;
    let i0 = (pos.floor() as usize).min(grid_len - 2);
    let frac = pos - i0 as f32;
    let mut out = vec![0.0f32; t_dim];
    for d in 0..t_dim {
        let v0 = table[i0 * t_dim + d];
        let v1 = table[(i0 + 1) * t_dim + d];
        out[d] = v0 + (v1 - v0) * frac;
    }
    out
}

fn eval_adaln_bf16(
    t_embs: &[Vec<f32>],
    weight: &[f32],
    bias: &[f32],
    out_dim: usize,
    t_dim: usize,
) -> Vec<u8> {
    let rows = t_embs.len();
    let mut bytes = Vec::with_capacity(rows * out_dim * 2);
    for t_emb in t_embs {
        for o in 0..out_dim {
            let row = &weight[o * t_dim..(o + 1) * t_dim];
            let mut acc = bias[o];
            for d in 0..t_dim {
                acc += row[d] * t_emb[d];
            }
            bytes.extend_from_slice(&bf16::from_f32(acc).to_le_bytes());
        }
    }
    bytes
}

fn mat_digest_bf16(width: usize, height: usize, raw_bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    let shape: [u64; 5] = [2, width as u64, height as u64, 1, 2];
    for v in shape {
        hasher.update(v.to_le_bytes());
    }
    hasher.update(raw_bytes);
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

pub fn convert_transformer(
    st: &SafeTensorsFile,
    out_dir: &Path,
    quant: QuantMode,
    ffn_quant: QuantMode,
) -> Result<(), String> {
    let tr_dir = out_dir.join("transformer");
    fs::create_dir_all(&tr_dir).map_err(|e| format!("mkdir {:?}: {e}", tr_dir))?;

    let param_path = tr_dir.join("transformer-core.ncnn.param");
    let bin_path = tr_dir.join("transformer-core.ncnn.bin");
    let mut w = NcnnGraph::create(&bin_path)?;

    // Top-level inputs matching h3image-ncnn-vulkan/src/transformer.cpp
    w.add_input("images", "images");
    w.add_input("text", "text");
    w.add_input("modality_selector", "modality_selector");
    let mod_sel_outs = w.add_split("flat_55", "modality_selector", NUM_LAYERS);

    w.add_input("image_time_selector", "image_time_selector");

    w.add_input("cos", "cos");
    let cos_outs = w.add_split("flat_71", "cos", NUM_LAYERS * 2);

    w.add_input("sin", "sin");
    let sin_outs = w.add_split("flat_72", "sin", NUM_LAYERS * 2);

    // Input projections (have bias -> stock BF16 Gemm)
    println!("[transformer] projecting images & text inputs...");
    let (vproj_s, vproj_w) = st.read_f32("video_patch_proj.weight")?;
    let (_, vproj_b) = st.read_f32("video_patch_proj.bias")?;
    assert_eq!(vproj_s, vec![HIDDEN, 96]);
    w.add_gemm(
        "image_projection_gemm_0",
        "images",
        "image_features",
        HIDDEN,
        96,
        &vproj_w,
        Some(&vproj_b),
        true,
    )?;

    let (cproj_s, cproj_w) = st.read_f32("condition_proj.weight")?;
    let (_, cproj_b) = st.read_f32("condition_proj.bias")?;
    assert_eq!(cproj_s, vec![HIDDEN, 5120]);
    w.add_gemm(
        "text_projection_gemm_0",
        "text",
        "text_projected",
        HIDDEN,
        5120,
        &cproj_w,
        Some(&cproj_b),
        true,
    )?;

    // 2-layer Token Refiner
    let mut ref_cur = "text_projected".to_string();
    for r in 0..2 {
        let p = format!("token_refiner.blocks.{r}");
        let rn = format!("refiner{r}");
        let s1 = w.add_split(&format!("{rn}_res1"), &ref_cur, 2);

        let (_, norm1) = st.read_f32(&format!("{p}.norm1.weight"))?;
        let n1_out = format!("{rn}_3");
        w.add_rmsnorm(&format!("{rn}_rmsn_6"), &s1[0], &n1_out, HIDDEN, 1e-5, &norm1)?;

        let (qkv_s, qkv_w) = st.read_f32(&format!("{p}.attn.qkv_proj.weight"))?;
        assert_eq!(qkv_s, vec![INNER * 3, HIDDEN]);
        let qkv_flat = format!("{rn}_qkv_flat");
        w.add_linear_no_bias(
            &format!("{rn}_qkv_gemm"),
            &n1_out,
            &qkv_flat,
            INNER * 3,
            HIDDEN,
            &qkv_w,
            quant,
        )?;

        let qkv_view = format!("{rn}_qkv_view");
        w.add_layer(
            "Reshape",
            &format!("{rn}_qkv_reshape"),
            &[&qkv_flat],
            &[&qkv_view],
            "6=\"128,168,0h\"",
        );
        let qkv_heads = format!("{rn}_qkv_heads");
        w.add_layer(
            "Permute",
            &format!("{rn}_qkv_permute"),
            &[&qkv_view],
            &[&qkv_heads],
            "0=2",
        );
        let q_raw = format!("{rn}_8");
        let k_raw = format!("{rn}_12");
        let v_raw = format!("{rn}_17");
        w.add_layer(
            "Slice",
            &format!("{rn}_qkv_slice"),
            &[&qkv_heads],
            &[&q_raw, &k_raw, &v_raw],
            "-23300=3,56,56,56 1=0",
        );

        let (_, qn_w) = st.read_f32(&format!("{p}.attn.q_norm.weight"))?;
        let (_, kn_w) = st.read_f32(&format!("{p}.attn.k_norm.weight"))?;
        let q_norm = format!("{rn}_10");
        let k_norm = format!("{rn}_14");
        w.add_rmsnorm(&format!("{rn}_rmsn_7"), &q_raw, &q_norm, HEAD_DIM, 1e-5, &qn_w)?;
        w.add_rmsnorm(&format!("{rn}_rmsn_8"), &k_raw, &k_norm, HEAD_DIM, 1e-5, &kn_w)?;

        let attn_h = format!("{rn}_18");
        w.add_layer(
            "SDPA",
            &format!("{rn}_sdpa_19"),
            &[&q_norm, &k_norm, &v_raw],
            &[&attn_h],
            "5=0",
        );
        let attn_p = format!("{rn}_19");
        w.add_layer(
            "Permute",
            &format!("{rn}_transpose_18"),
            &[&attn_h],
            &[&attn_p],
            "0=2",
        );
        let attn_f = format!("{rn}_20");
        w.add_layer(
            "Reshape",
            &format!("{rn}_reshape_14"),
            &[&attn_p],
            &[&attn_f],
            "6=\"7168,0c\"",
        );

        let (out_s, out_w) = st.read_f32(&format!("{p}.attn.out_proj.weight"))?;
        assert_eq!(out_s, vec![HIDDEN, INNER]);
        let attn_out = format!("{rn}_21");
        w.add_linear_no_bias(
            &format!("{rn}_gemm_3"),
            &attn_f,
            &attn_out,
            HIDDEN,
            INNER,
            &out_w,
            quant,
        )?;

        let post_attn = format!("{rn}_22");
        w.add_layer(
            "BinaryOp",
            &format!("{rn}_add_0"),
            &[&s1[1], &attn_out],
            &[&post_attn],
            "0=0",
        );

        let s2 = w.add_split(&format!("{rn}_res2"), &post_attn, 2);

        let (_, norm2) = st.read_f32(&format!("{p}.norm2.weight"))?;
        let n2_out = format!("{rn}_25");
        w.add_rmsnorm(&format!("{rn}_rmsn_9"), &s2[0], &n2_out, HIDDEN, 1e-5, &norm2)?;

        let (fc1_s, fc1_w) = st.read_f32(&format!("{p}.mlp.fc1.weight"))?;
        assert_eq!(fc1_s, vec![FFN * 2, HIDDEN]);
        let fc1_out = format!("{rn}_26");
        w.add_linear_no_bias(
            &format!("{rn}_gemm_4"),
            &n2_out,
            &fc1_out,
            FFN * 2,
            HIDDEN,
            &fc1_w,
            ffn_quant,
        )?;

        // comfy/ops.py _swiglu_eager: gate, up = x.chunk(2, dim=-1); silu(gate) * up
        let gate_b = format!("{rn}_27");
        let up_b = format!("{rn}_28");
        w.add_layer(
            "Slice",
            &format!("{rn}_chunk_0"),
            &[&fc1_out],
            &[&gate_b, &up_b],
            "-23300=2,-233,-233 1=1",
        );
        let gate_act = format!("{rn}_29");
        w.add_layer("Swish", &format!("{rn}_silu_10"), &[&gate_b], &[&gate_act], "");
        let mlp_mid = format!("{rn}_30");
        w.add_layer(
            "BinaryOp",
            &format!("{rn}_mul_1"),
            &[&gate_act, &up_b],
            &[&mlp_mid],
            "0=2",
        );

        let (fc2_s, fc2_w) = st.read_f32(&format!("{p}.mlp.fc2.weight"))?;
        assert_eq!(fc2_s, vec![HIDDEN, FFN]);
        let fc2_out = format!("{rn}_31");
        w.add_linear_no_bias(
            &format!("{rn}_gemm_5"),
            &mlp_mid,
            &fc2_out,
            HIDDEN,
            FFN,
            &fc2_w,
            ffn_quant,
        )?;

        let next_cur = format!("refiner_{r}");
        w.add_layer(
            "BinaryOp",
            &format!("{rn}_add_2"),
            &[&s2[1], &fc2_out],
            &[&next_cur],
            "0=0",
        );
        ref_cur = next_cur;
    }

    let (_, ref_final_norm) = st.read_f32("token_refiner.final_norm.weight")?;
    w.add_rmsnorm(
        "refiner_norm_rmsn_0",
        &ref_cur,
        "text_features",
        HIDDEN,
        1e-5,
        &ref_final_norm,
    )?;

    let tf_split = w.add_split("flat_47", "text_features", 2);
    w.add_layer(
        "Concat",
        "pack_sequence",
        &[&tf_split[0], "image_features"],
        &["packed"],
        "0=0",
    );

    // 50 DiT blocks
    let mut cur = "packed".to_string();
    for i in 0..NUM_LAYERS {
        if i % 5 == 0 || i == NUM_LAYERS - 1 {
            println!("[transformer] block {}/{} ({:?})...", i + 1, NUM_LAYERS, quant);
        }
        let p = format!("blocks.{i}");
        let ln = format!("layer{i}");

        let res1 = w.add_split(&format!("{ln}_res1"), &cur, 2);

        let t_flat = format!("{ln}_table_flat");
        w.add_input(&format!("{ln}_table_flat_input"), &t_flat);
        let t_mat = format!("{ln}_table");
        w.add_layer(
            "Reshape",
            &format!("{ln}_reshape_table"),
            &[&t_flat],
            &[&t_mat],
            "0=32256 1=-1",
        );
        let mods = format!("{ln}_modulations");
        w.add_layer(
            "Gemm",
            &format!("{ln}_gather"),
            &[&mod_sel_outs[i], &t_mat],
            &[&mods],
            "2=0 3=0 4=0 5=0 6=0",
        );
        let m0 = format!("{ln}_mod0");
        let m1 = format!("{ln}_mod1");
        let m2 = format!("{ln}_mod2");
        let m3 = format!("{ln}_mod3");
        let m4 = format!("{ln}_mod4");
        let m5 = format!("{ln}_mod5");
        w.add_layer(
            "Slice",
            &format!("{ln}_mod0_slice"),
            &[&mods],
            &[&m0, &m1, &m2, &m3, &m4, &m5],
            "-23300=6,5376,5376,5376,5376,5376,5376 1=1",
        );

        let (_, norm1) = st.read_f32(&format!("{p}.norm1.weight"))?;
        let n1_out = format!("{ln}_body_15");
        w.add_rmsnorm(&format!("{ln}_body_rmsn_6"), &res1[0], &n1_out, HIDDEN, 1e-5, &norm1)?;

        let s1_plus1 = format!("{ln}_body_16");
        w.add_layer(
            "BinaryOp",
            &format!("{ln}_body_add_0"),
            &[&m1],
            &[&s1_plus1],
            "0=0 1=1 2=1.0",
        );
        let h_scaled = format!("{ln}_body_17");
        w.add_layer(
            "BinaryOp",
            &format!("{ln}_body_mul_1"),
            &[&n1_out, &s1_plus1],
            &[&h_scaled],
            "0=2",
        );
        let h_mod = format!("{ln}_body_18");
        w.add_layer(
            "BinaryOp",
            &format!("{ln}_body_add_2"),
            &[&h_scaled, &m0],
            &[&h_mod],
            "0=0",
        );

        let (qkv_s, qkv_w_raw) = st.read_f32(&format!("{p}.attn.qkv_proj.weight"))?;
        assert_eq!(qkv_s, vec![INNER * 3, HIDDEN]);
        let qkv_w = permute_qkv_split_half_to_interleaved(&qkv_w_raw);
        drop(qkv_w_raw);
        let qkv_flat = format!("{ln}_body_qkv_flat");
        w.add_linear_no_bias(
            &format!("{ln}_body_qkv_gemm"),
            &h_mod,
            &qkv_flat,
            INNER * 3,
            HIDDEN,
            &qkv_w,
            quant,
        )?;
        drop(qkv_w);

        let qkv_view = format!("{ln}_body_qkv_view");
        w.add_layer(
            "Reshape",
            &format!("{ln}_body_qkv_reshape"),
            &[&qkv_flat],
            &[&qkv_view],
            "6=\"128,168,0h\"",
        );
        let qkv_heads = format!("{ln}_body_qkv_heads");
        w.add_layer(
            "Permute",
            &format!("{ln}_body_qkv_permute"),
            &[&qkv_view],
            &[&qkv_heads],
            "0=2",
        );
        let q_raw = format!("{ln}_body_23");
        let k_raw = format!("{ln}_body_27");
        let v_raw = format!("{ln}_body_32");
        w.add_layer(
            "Slice",
            &format!("{ln}_body_qkv_slice"),
            &[&qkv_heads],
            &[&q_raw, &k_raw, &v_raw],
            "-23300=3,56,56,56 1=0",
        );

        let (_, qn_w_raw) = st.read_f32(&format!("{p}.attn.q_norm.weight"))?;
        let (_, kn_w_raw) = st.read_f32(&format!("{p}.attn.k_norm.weight"))?;
        let qn_w = permute_split_half_to_interleaved_1d(&qn_w_raw);
        let kn_w = permute_split_half_to_interleaved_1d(&kn_w_raw);
        let q_norm = format!("{ln}_body_25");
        let k_norm = format!("{ln}_body_29");
        w.add_rmsnorm(&format!("{ln}_body_rmsn_7"), &q_raw, &q_norm, HEAD_DIM, 1e-5, &qn_w)?;
        w.add_rmsnorm(&format!("{ln}_body_rmsn_8"), &k_raw, &k_norm, HEAD_DIM, 1e-5, &kn_w)?;

        let q_rope = format!("{ln}_body_38");
        let k_rope = format!("{ln}_body_40");
        w.add_layer(
            "RotaryEmbed",
            &format!("{ln}_body_rope_0"),
            &[&q_norm, &cos_outs[i * 2], &sin_outs[i * 2]],
            &[&q_rope],
            "0=1",
        );
        w.add_layer(
            "RotaryEmbed",
            &format!("{ln}_body_rope_1"),
            &[&k_norm, &cos_outs[i * 2 + 1], &sin_outs[i * 2 + 1]],
            &[&k_rope],
            "0=1",
        );

        // Layer name MUST start with "SDPA layer" for kv_cache.cpp prepare_kv_cache_graph!
        let attn_h = format!("{ln}_body_41");
        w.add_layer(
            "SDPA",
            &format!("{ln}_body_sdpa_19"),
            &[&q_rope, &k_rope, &v_raw],
            &[&attn_h],
            "5=0",
        );
        let attn_p = format!("{ln}_body_42");
        w.add_layer(
            "Permute",
            &format!("{ln}_body_transpose_18"),
            &[&attn_h],
            &[&attn_p],
            "0=2",
        );
        let attn_f = format!("{ln}_body_43");
        w.add_layer(
            "Reshape",
            &format!("{ln}_body_reshape_14"),
            &[&attn_p],
            &[&attn_f],
            "6=\"7168,0c\"",
        );

        let (out_s, out_w) = st.read_f32(&format!("{p}.attn.out_proj.weight"))?;
        assert_eq!(out_s, vec![HIDDEN, INNER]);
        let attn_out = format!("{ln}_body_44");
        w.add_linear_no_bias(
            &format!("{ln}_body_gemm_3"),
            &attn_f,
            &attn_out,
            HIDDEN,
            INNER,
            &out_w,
            quant,
        )?;
        drop(out_w);

        let attn_gated = format!("{ln}_body_45");
        w.add_layer(
            "BinaryOp",
            &format!("{ln}_body_mul_3"),
            &[&m2, &attn_out],
            &[&attn_gated],
            "0=2",
        );
        let post_attn = format!("{ln}_body_46");
        w.add_layer(
            "BinaryOp",
            &format!("{ln}_body_add_4"),
            &[&res1[1], &attn_gated],
            &[&post_attn],
            "0=0",
        );

        let res2 = w.add_split(&format!("{ln}_res2"), &post_attn, 2);

        let (_, norm2) = st.read_f32(&format!("{p}.norm2.weight"))?;
        let n2_out = format!("{ln}_body_49");
        w.add_rmsnorm(&format!("{ln}_body_rmsn_9"), &res2[0], &n2_out, HIDDEN, 1e-5, &norm2)?;

        let s2_plus1 = format!("{ln}_body_50");
        w.add_layer(
            "BinaryOp",
            &format!("{ln}_body_add_5"),
            &[&m4],
            &[&s2_plus1],
            "0=0 1=1 2=1.0",
        );
        let m_scaled = format!("{ln}_body_51");
        w.add_layer(
            "BinaryOp",
            &format!("{ln}_body_mul_6"),
            &[&n2_out, &s2_plus1],
            &[&m_scaled],
            "0=2",
        );
        let m_mod = format!("{ln}_body_52");
        w.add_layer(
            "BinaryOp",
            &format!("{ln}_body_add_7"),
            &[&m_scaled, &m3],
            &[&m_mod],
            "0=0",
        );

        let (fc1_s, fc1_w) = st.read_f32(&format!("{p}.mlp.fc1.weight"))?;
        assert_eq!(fc1_s, vec![FFN * 2, HIDDEN]);
        let fc1_out = format!("{ln}_body_53");
        w.add_linear_no_bias(
            &format!("{ln}_body_gemm_4"),
            &m_mod,
            &fc1_out,
            FFN * 2,
            HIDDEN,
            &fc1_w,
            ffn_quant,
        )?;
        drop(fc1_w);

        // comfy/ops.py _swiglu_eager: gate, up = x.chunk(2, dim=-1); silu(gate) * up
        let gate_b = format!("{ln}_body_54");
        let up_b = format!("{ln}_body_55");
        w.add_layer(
            "Slice",
            &format!("{ln}_body_chunk_0"),
            &[&fc1_out],
            &[&gate_b, &up_b],
            "-23300=2,-233,-233 1=1",
        );
        let gate_act = format!("{ln}_body_56");
        w.add_layer("Swish", &format!("{ln}_body_silu_10"), &[&gate_b], &[&gate_act], "");
        let mlp_mid = format!("{ln}_body_57");
        w.add_layer(
            "BinaryOp",
            &format!("{ln}_body_mul_8"),
            &[&gate_act, &up_b],
            &[&mlp_mid],
            "0=2",
        );

        let (fc2_s, fc2_w) = st.read_f32(&format!("{p}.mlp.fc2.weight"))?;
        assert_eq!(fc2_s, vec![HIDDEN, FFN]);
        let fc2_out = format!("{ln}_body_58");
        w.add_linear_no_bias(
            &format!("{ln}_body_gemm_5"),
            &mlp_mid,
            &fc2_out,
            HIDDEN,
            FFN,
            &fc2_w,
            ffn_quant,
        )?;
        drop(fc2_w);

        let mlp_gated = format!("{ln}_body_59");
        w.add_layer(
            "BinaryOp",
            &format!("{ln}_body_mul_9"),
            &[&m5, &fc2_out],
            &[&mlp_gated],
            "0=2",
        );
        let next_cur = format!("block_{i:02}");
        w.add_layer(
            "BinaryOp",
            &format!("{ln}_body_add_10"),
            &[&res2[1], &mlp_gated],
            &[&next_cur],
            "0=0",
        );
        cur = next_cur;
    }

    // Select image rows (exact layer name "Crop select_image_rows" required by kv_cache.cpp!)
    w.add_layer(
        "Crop",
        "select_image_rows",
        &[&cur, &tf_split[1]],
        &["image_hidden"],
        "19=\"1h,0\" 20=\"0h,0w\" 21=\"0,1\"",
    );
    let img_heads = w.add_split("flat_2161", "image_hidden", 6);

    w.add_input("final_table_input", "final_table");
    w.add_layer(
        "Gemm",
        "gather_final_modulation",
        &["image_time_selector", "final_table"],
        &["final_modulations"],
        "2=0 3=0 4=0 5=0 6=0",
    );
    w.add_layer(
        "Slice",
        "final_shift_slice",
        &["final_modulations"],
        &["final_shift", "final_scale"],
        "-23300=2,5376,5376 1=1",
    );
    let f_scales = w.add_split("flat_2162", "final_scale", 6);
    let f_shifts = w.add_split("flat_2166", "final_shift", 6);

    // 6 PDD output heads: head0 = rows[0], head_k (k>=1) = rows[0] + rows[k] (comfy/ldm/minimax/model.py _pdd_head)
    let (_, final_norm_w) = st.read_f32("final_layer.norm.weight")?;
    let (vout_s, vout_w) = st.read_f32("final_layer.video_out.weight")?;
    let (_, vout_b) = st.read_f32("final_layer.video_out.bias")?;
    assert_eq!(vout_s, vec![576, HIDDEN]);
    let head_stride = 96 * HIDDEN;
    let base_w = &vout_w[0..head_stride];
    let base_b = &vout_b[0..96];

    for h in 0..6 {
        let hn = format!("head{h}");
        let n_out = format!("{hn}_3");
        w.add_rmsnorm(
            &format!("{hn}_rmsn_1"),
            &img_heads[h],
            &n_out,
            HIDDEN,
            1e-5,
            &final_norm_w,
        )?;
        let sc_p1 = format!("{hn}_4");
        w.add_layer(
            "BinaryOp",
            &format!("{hn}_add_0"),
            &[&f_scales[h]],
            &[&sc_p1],
            "0=0 1=1 2=1.0",
        );
        let mul_o = format!("{hn}_5");
        w.add_layer(
            "BinaryOp",
            &format!("{hn}_mul_1"),
            &[&n_out, &sc_p1],
            &[&mul_o],
            "0=2",
        );
        let add_o = format!("{hn}_6");
        w.add_layer(
            "BinaryOp",
            &format!("{hn}_add_2"),
            &[&mul_o, &f_shifts[h]],
            &[&add_o],
            "0=0",
        );

        let (hw, hb): (Vec<f32>, Vec<f32>) = if h == 0 {
            (base_w.to_vec(), base_b.to_vec())
        } else {
            let off_w = &vout_w[h * head_stride..(h + 1) * head_stride];
            let off_b = &vout_b[h * 96..(h + 1) * 96];
            let hw = base_w.iter().zip(off_w).map(|(a, b)| a + b).collect();
            let hb = base_b.iter().zip(off_b).map(|(a, b)| a + b).collect();
            (hw, hb)
        };
        w.add_gemm(
            &format!("{hn}_gemm_0"),
            &add_o,
            &format!("out{h}"),
            96,
            HIDDEN,
            &hw,
            Some(&hb),
            true,
        )?;
    }

    w.finish(&param_path)?;

    bake_fixed_modulations(st, out_dir)
}

pub fn bake_fixed_modulations(st: &SafeTensorsFile, out_dir: &Path) -> Result<(), String> {
    let tr_dir = out_dir.join("transformer");
    let param_path = tr_dir.join("transformer-core.ncnn.param");
    let bin_path = tr_dir.join("transformer-core.ncnn.bin");

    // Write transformer-core.ncnn.bin.sha256
    println!("[transformer] hashing transformer-core.ncnn.bin...");
    let bin_sha = sha256_file(&bin_path)?;
    let param_sha = sha256_file(&param_path)?;
    let bin_size = fs::metadata(&bin_path)
        .map_err(|e| format!("stat {:?}: {e}", bin_path))?
        .len();
    fs::write(
        tr_dir.join("transformer-core.ncnn.bin.sha256"),
        format!("{bin_sha}\n"),
    )
    .map_err(|e| format!("write sha256: {e}"))?;

    // Compute condition_model_identity (matches condition_tables.cpp line 154)
    let mut id_hash = Sha256::new();
    sha256_text(&mut id_hash, "H3-fixed-model-v2");
    sha256_text(&mut id_hash, &param_sha);
    sha256_text(&mut id_hash, &bin_sha);
    sha256_text(&mut id_hash, &bin_size.to_string());
    let model_identity = hex_encode(&id_hash.finalize());
    let schedule_identity = condition_schedule_identity_6();

    // Bake fixed-modulations-bf16.bin directly from adaln_t_table + blocks.{i}.adaln_proj.linear
    println!("[transformer] baking fixed-modulations-bf16.bin (204 BF16 tables)...");
    let (adaln_shape, adaln_table) = st.read_f32("adaln_t_table")?;
    let grid_len = adaln_shape[0];
    let t_dim = adaln_shape[1];

    // Precompute t_embs for times=1 (6 rows) and times=2 (12 rows)
    let mut t_embs_1 = Vec::with_capacity(6);
    let mut t_embs_2 = Vec::with_capacity(12);
    for step in 0..6 {
        let te = eval_t_emb(&adaln_table, grid_len, t_dim, pdd_timestep(step));
        t_embs_1.push(te.clone());
        t_embs_2.push(te);
        t_embs_2.push(eval_t_emb(&adaln_table, grid_len, t_dim, REFERENCE_NOISE_AUG));
    }

    // Precompute all 51 layer tables for times=1 and times=2 once (direct=false and direct=true share exact BF16 values)
    let mut tables_m1: Vec<Vec<u8>> = Vec::with_capacity(NUM_LAYERS + 1);
    let mut tables_m2: Vec<Vec<u8>> = Vec::with_capacity(NUM_LAYERS + 1);
    for layer in 0..=NUM_LAYERS {
        let (prefix, out_dim) = if layer < NUM_LAYERS {
            (format!("blocks.{layer}.adaln_proj.linear"), MOD_WIDTH)
        } else {
            ("final_layer.adaln_proj.linear".to_string(), FINAL_MOD_WIDTH)
        };
        let (ls, lw) = st.read_f32(&format!("{prefix}.weight"))?;
        let (_, lb) = st.read_f32(&format!("{prefix}.bias"))?;
        assert_eq!(ls, vec![out_dim, t_dim]);
        tables_m1.push(eval_adaln_bf16(&t_embs_1, &lw, &lb, out_dim, t_dim));
        tables_m2.push(eval_adaln_bf16(&t_embs_2, &lw, &lb, out_dim, t_dim));
    }

    let bank_path = tr_dir.join("fixed-modulations-bf16.bin");
    let bank_file = File::create(&bank_path).map_err(|e| format!("create {:?}: {e}", bank_path))?;
    let mut bw = BufWriter::with_capacity(4 * 1024 * 1024, bank_file);

    bw.write_all(b"H3FIXED\x03").map_err(|e| e.to_string())?;
    write_string(&mut bw, "pdd6-modulations-v2:bf16:h3image-convert")?;
    write_string(&mut bw, &model_identity)?;
    bw.write_all(&204u32.to_le_bytes()).map_err(|e| e.to_string())?;
    write_string(&mut bw, "")?;
    write_string(&mut bw, &schedule_identity)?;

    for _direct in [false, true] {
        for times in 1u32..=2u32 {
            let height = 6 * times as usize;
            let src = if times == 1 { &tables_m1 } else { &tables_m2 };
            for layer in 0..=NUM_LAYERS {
                let width = if layer < NUM_LAYERS {
                    MOD_WIDTH
                } else {
                    FINAL_MOD_WIDTH
                };
                let raw = &src[layer];
                let bytes = (width * height * 2) as u64;
                assert_eq!(raw.len() as u64, bytes);
                let digest = mat_digest_bf16(width, height, raw);
                bw.write_all(&times.to_le_bytes()).map_err(|e| e.to_string())?;
                bw.write_all(&(layer as u32).to_le_bytes()).map_err(|e| e.to_string())?;
                bw.write_all(&(width as u32).to_le_bytes()).map_err(|e| e.to_string())?;
                bw.write_all(&(height as u32).to_le_bytes()).map_err(|e| e.to_string())?;
                bw.write_all(&2u32.to_le_bytes()).map_err(|e| e.to_string())?;
                bw.write_all(&bytes.to_le_bytes()).map_err(|e| e.to_string())?;
                bw.write_all(&digest).map_err(|e| e.to_string())?;
                bw.write_all(raw).map_err(|e| e.to_string())?;
            }
        }
    }
    bw.flush().map_err(|e| e.to_string())?;

    println!(
        "[transformer] done -> {:?} ({:.2} GB) + fixed-modulations-bf16.bin",
        bin_path,
        bin_size as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    Ok(())
}
