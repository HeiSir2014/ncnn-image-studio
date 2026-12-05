use crate::ncnn_writer::NcnnGraph;
use crate::safetensors::SafeTensorsFile;
use std::fs;
use std::path::Path;

/// Extract the last temporal slice (t = kt - 1) from a 5D Conv3d weight [out, in, kt, kh, kw]
/// -> 4D Conv2d weight [out, in, kh, kw] for single-frame causal image encoding.
fn collapse_causal_conv3d(shape: &[usize], data: &[f32]) -> Result<Vec<f32>, String> {
    if shape.len() == 4 {
        return Ok(data.to_vec());
    }
    if shape.len() != 5 {
        return Err(format!("expected 4D or 5D conv weight, got shape {shape:?}"));
    }
    let (out_c, in_c, kt, kh, kw) = (shape[0], shape[1], shape[2], shape[3], shape[4]);
    let spatial = kh * kw;
    let last_t = kt - 1;
    let mut out = Vec::with_capacity(out_c * in_c * spatial);
    for o in 0..out_c {
        for ic in 0..in_c {
            let base = ((o * in_c + ic) * kt + last_t) * spatial;
            out.extend_from_slice(&data[base..base + spatial]);
        }
    }
    Ok(out)
}

fn scale_rows_and_bias(weight: &mut [f32], bias: &mut [f32], scale: &[f32], cols: usize) {
    for (r, &s) in scale.iter().enumerate() {
        bias[r] *= s;
        let row = &mut weight[r * cols..(r + 1) * cols];
        for v in row.iter_mut() {
            *v *= s;
        }
    }
}

pub fn convert_vae(st: &SafeTensorsFile, out_dir: &Path) -> Result<(), String> {
    let vae_dir = out_dir.join("vae");
    fs::create_dir_all(&vae_dir).map_err(|e| format!("create dir {}: {e}", vae_dir.display()))?;
    convert_vae_decoder(st, &vae_dir)?;
    convert_vae_encoder(st, &vae_dir)?;
    Ok(())
}

/// ViT-VAE Decoder (24 transformer blocks, dim=1024, 16 heads x 64, 5 register suffix tokens)
fn convert_vae_decoder(st: &SafeTensorsFile, vae_dir: &Path) -> Result<(), String> {
    const NUM_BLOCKS: usize = 24;
    const DIM: usize = 1024;
    const EPS: f32 = 1e-5;

    let mut g = NcnnGraph::create(vae_dir.join("decoder.ncnn.bin"))?;
    g.add_input("latent", "latent");
    g.add_input("cos", "cos");
    let cos_sp = g.add_split("flat_13", "cos", NUM_BLOCKS);
    g.add_input("sin", "sin");
    let sin_sp = g.add_split("flat_14", "sin", NUM_BLOCKS);

    // post_quant_conv: 24 -> 24, 1x1
    let (_, pqw) = st.read_f32("post_quant_conv.weight")?;
    let (_, pqb) = st.read_f32("post_quant_conv.bias")?;
    g.add_conv2d("latent_projection_conv_1", "latent", "latent_projection_1", 24, 1, 1, 0, &pqw, &pqb)?;
    g.add_layer("Reshape", "latent_projection_flatten_3", &["latent_projection_1"], &["latent_projection_2"], "6=\"*(0h,0w),24\"");
    g.add_layer("Permute", "latent_projection_transpose_2", &["latent_projection_2"], &["latent_projection_3"], "0=1");

    // decoder.x_embedder: 24 -> 1024
    let (_, xew) = st.read_f32("decoder.x_embedder.weight")?;
    let (_, xeb) = st.read_f32("decoder.x_embedder.bias")?;
    g.add_gemm("latent_projection_gemm_0", "latent_projection_3", "latent_tokens", DIM, 24, &xew, Some(&xeb), false)?;

    // 5 suffix tokens = [register_tokens (4 x 1024), zeros (1 x 1024)]
    let (_, reg_tok) = st.read_f32("decoder.register_tokens")?;
    assert_eq!(reg_tok.len(), 4 * DIM);
    let mut suffix = Vec::with_capacity(5 * DIM);
    suffix.extend_from_slice(&reg_tok);
    suffix.resize(5 * DIM, 0.0f32);
    g.add_layer("MemoryData", "register_tokens", &[], &["register_tokens"], "0=1024 1=5");
    g.write_f32_raw(&suffix)?;

    g.add_layer("Concat", "append_registers", &["latent_tokens", "register_tokens"], &["decoder_tokens"], "0=0");

    let mut cur = "decoder_tokens".to_string();
    for i in 0..NUM_BLOCKS {
        let p = format!("decoder_s{i}");
        let kp = format!("decoder.transformer_blocks.{i}");
        let sp1 = g.add_split(&format!("{p}_sp1"), &cur, 2);

        let (_, n1w) = st.read_f32(&format!("{kp}.norm1.weight"))?;
        let n1 = format!("{p}_11");
        g.add_rmsnorm(&format!("{p}_rmsn_6"), &sp1[0], &n1, DIM, EPS, &n1w)?;

        // ComfyUI minimax/vae.py: to_qkv rows are head-interleaved [heads=16, 3, dim_head=64],
        // and Q/K use partial split-half RoPE on channels 0..32 (half=16).
        // ncnn decoder graph slices [Q(16), K(16), V(16)] and uses interleaved RotaryEmbed (0=1)
        // on channels 0..32 -> reorder [16, 3, 64] to [3, 16, 64] AND interleave Q/K ch 0..32!
        let (_, qkvw_raw) = st.read_f32(&format!("{kp}.attn.to_qkv.weight"))?;
        let (_, qkvb_raw) = st.read_f32(&format!("{kp}.attn.to_qkv.bias"))?;
        let mut qkvw = vec![0.0f32; DIM * 3 * DIM];
        let mut qkvb = vec![0.0f32; DIM * 3];
        for h in 0..16 {
            for qkv_i in 0..3 {
                let src_head = (h * 3 + qkv_i) * 64;
                let dst_head = (qkv_i * 16 + h) * 64;
                for ch in 0..64 {
                    let src_ch = if qkv_i < 2 && ch < 32 {
                        if (ch & 1) == 0 { ch / 2 } else { 16 + ch / 2 }
                    } else {
                        ch
                    };
                    let s_row = src_head + src_ch;
                    let d_row = dst_head + ch;
                    qkvb[d_row] = qkvb_raw[s_row];
                    qkvw[d_row * DIM..(d_row + 1) * DIM]
                        .copy_from_slice(&qkvw_raw[s_row * DIM..(s_row + 1) * DIM]);
                }
            }
        }
        let qkv = format!("{p}_qkv_flat");
        g.add_gemm(&format!("{p}_qkv_gemm"), &n1, &qkv, DIM * 3, DIM, &qkvw, Some(&qkvb), false)?;

        let qkv_v = format!("{p}_qkv_view");
        g.add_layer("Reshape", &format!("{p}_qkv_reshape"), &[&qkv], &[&qkv_v], "6=\"64,48,0h\"");
        let qkv_h = format!("{p}_qkv_heads");
        g.add_layer("Permute", &format!("{p}_qkv_permute"), &[&qkv_v], &[&qkv_h], "0=2");

        let qk_h = format!("{p}_qk_heads");
        let v_h = format!("{p}_25");
        g.add_layer("Slice", &format!("{p}_qkv_slice"), &[&qkv_h], &[&qk_h, &v_h], "-23300=2,32,16 1=0");
        let qk_n = format!("{p}_qk_normalized");
        g.add_layer("RMSNorm", &format!("{p}_rmsn_7"), &[&qk_h], &[&qk_n], "0=64 1=1.000000e-5 2=0");
        let qk_r = format!("{p}_qk_rotated");
        g.add_layer("RotaryEmbed", &format!("{p}_rope_0"), &[&qk_n, &cos_sp[i], &sin_sp[i]], &[&qk_r], "0=1");
        let q_r = format!("{p}_31");
        let k_r = format!("{p}_33");
        g.add_layer("Slice", &format!("{p}_qk_slice"), &[&qk_r], &[&q_r, &k_r], "-23300=2,16,16 1=0");

        let sdpa = format!("{p}_34");
        g.add_layer("SDPA", &format!("{p}_sdpa_19"), &[&q_r, &k_r, &v_h], &[&sdpa], "5=0");
        let apm = format!("{p}_35");
        g.add_layer("Permute", &format!("{p}_transpose_18"), &[&sdpa], &[&apm], "0=2");
        let afl = format!("{p}_36");
        g.add_layer("Reshape", &format!("{p}_reshape_14"), &[&apm], &[&afl], "6=\"1024,0c\"");

        // Fold scale1 into attn.to_out
        let (_, mut ow) = st.read_f32(&format!("{kp}.attn.to_out.weight"))?;
        let (_, mut ob) = st.read_f32(&format!("{kp}.attn.to_out.bias"))?;
        let (_, sc1) = st.read_f32(&format!("{kp}.scale1"))?;
        scale_rows_and_bias(&mut ow, &mut ob, &sc1, DIM);
        let o_out = format!("{p}_39");
        g.add_gemm(&format!("{p}_gemm_3"), &afl, &o_out, DIM, DIM, &ow, Some(&ob), false)?;

        let h_mid = format!("{p}_40");
        g.add_layer("BinaryOp", &format!("{p}_add_1"), &[&sp1[1], &o_out], &[&h_mid], "0=0");

        let sp2 = g.add_split(&format!("{p}_sp2"), &h_mid, 2);
        let (_, n2w) = st.read_f32(&format!("{kp}.norm2.weight"))?;
        let n2 = format!("{p}_43");
        g.add_rmsnorm(&format!("{p}_rmsn_9"), &sp2[0], &n2, DIM, EPS, &n2w)?;

        let (_, w1) = st.read_f32(&format!("{kp}.ff.w1.weight"))?;
        let (_, b1) = st.read_f32(&format!("{kp}.ff.w1.bias"))?;
        let f1 = format!("{p}_44");
        g.add_gemm(&format!("{p}_gemm_4"), &n2, &f1, 8192, DIM, &w1, Some(&b1), false)?;
        // ComfyUI comfy/ops.py _swiglu_eager: gate, up = x.chunk(2, dim=-1); silu(gate) * up
        let f_gate = format!("{p}_45");
        let f_val = format!("{p}_46");
        g.add_layer("Slice", &format!("{p}_chunk_0"), &[&f1], &[&f_gate, &f_val], "-23300=2,-233,-233 1=1");
        let f_act = format!("{p}_47");
        g.add_layer("Swish", &format!("{p}_silu_10"), &[&f_gate], &[&f_act], "");
        let f_mul = format!("{p}_48");
        g.add_layer("BinaryOp", &format!("{p}_mul_2"), &[&f_act, &f_val], &[&f_mul], "0=2");

        // Fold scale2 into ff.w2
        let (_, mut w2) = st.read_f32(&format!("{kp}.ff.w2.weight"))?;
        let (_, mut b2) = st.read_f32(&format!("{kp}.ff.w2.bias"))?;
        let (_, sc2) = st.read_f32(&format!("{kp}.scale2"))?;
        scale_rows_and_bias(&mut w2, &mut b2, &sc2, 4096);
        let f_out = format!("{p}_51");
        g.add_gemm(&format!("{p}_gemm_5"), &f_mul, &f_out, DIM, 4096, &w2, Some(&b2), false)?;

        let blk_out = format!("{p}_out0");
        g.add_layer("BinaryOp", &format!("{p}_add_4"), &[&sp2[1], &f_out], &[&blk_out], "0=0");
        cur = blk_out;
    }

    let (_, now) = st.read_f32("decoder.norm_out.weight")?;
    let (_, nob) = st.read_f32("decoder.norm_out.bias")?;
    g.add_layernorm("decoder_s24_ln_1", &cur, "decoder_s24_1", DIM, EPS, &now, &nob)?;

    let (_, pow) = st.read_f32("decoder.proj_out.weight")?;
    let (_, pob) = st.read_f32("decoder.proj_out.bias")?;
    g.add_gemm("decoder_s24_gemm_0", "decoder_s24_1", "out0", 768, DIM, &pow, Some(&pob), false)?;

    g.finish(vae_dir.join("decoder.ncnn.param"))?;
    println!("  [OK] vae/decoder.ncnn.{{param,bin}}");
    Ok(())
}

fn emit_enc_resblock(
    g: &mut NcnnGraph,
    st: &SafeTensorsFile,
    kp: &str,
    tag: &str,
    x_in: &str,
    in_c: usize,
    out_c: usize,
    out_blob: &str,
) -> Result<(), String> {
    let sp = g.add_split(&format!("{tag}_sp"), x_in, 2);

    let (_, n1w) = st.read_f32(&format!("{kp}.norm1.weight"))?;
    let (_, n1b) = st.read_f32(&format!("{kp}.norm1.bias"))?;
    let n1 = format!("{tag}_n1");
    g.add_groupnorm(&format!("{tag}_gn1"), &sp[0], &n1, 32, in_c, 1e-6, &n1w, &n1b)?;
    let s1 = format!("{tag}_s1");
    g.add_layer("Swish", &format!("{tag}_silu1"), &[&n1], &[&s1], "");
    let p1 = format!("{tag}_p1");
    g.add_layer("Padding", &format!("{tag}_pad1"), &[&s1], &[&p1], "0=1 1=1 2=1 3=1 4=2");
    let (sh1, w1_5d) = st.read_f32(&format!("{kp}.conv1.weight"))?;
    let w1 = collapse_causal_conv3d(&sh1, &w1_5d)?;
    let (_, b1) = st.read_f32(&format!("{kp}.conv1.bias"))?;
    let c1 = format!("{tag}_c1");
    g.add_conv2d(&format!("{tag}_conv1"), &p1, &c1, out_c, 3, 1, 0, &w1, &b1)?;

    let (_, n2w) = st.read_f32(&format!("{kp}.norm2.weight"))?;
    let (_, n2b) = st.read_f32(&format!("{kp}.norm2.bias"))?;
    let n2 = format!("{tag}_n2");
    g.add_groupnorm(&format!("{tag}_gn2"), &c1, &n2, 32, out_c, 1e-6, &n2w, &n2b)?;
    let s2 = format!("{tag}_s2");
    g.add_layer("Swish", &format!("{tag}_silu2"), &[&n2], &[&s2], "");
    let p2 = format!("{tag}_p2");
    g.add_layer("Padding", &format!("{tag}_pad2"), &[&s2], &[&p2], "0=1 1=1 2=1 3=1 4=2");
    let (sh2, w2_5d) = st.read_f32(&format!("{kp}.conv2.weight"))?;
    let w2 = collapse_causal_conv3d(&sh2, &w2_5d)?;
    let (_, b2) = st.read_f32(&format!("{kp}.conv2.bias"))?;
    let c2 = format!("{tag}_c2");
    g.add_conv2d(&format!("{tag}_conv2"), &p2, &c2, out_c, 3, 1, 0, &w2, &b2)?;

    let res = if in_c != out_c {
        let (shs, ws_5d) = st.read_f32(&format!("{kp}.nin_shortcut.weight"))?;
        let ws = collapse_causal_conv3d(&shs, &ws_5d)?;
        let (_, bs) = st.read_f32(&format!("{kp}.nin_shortcut.bias"))?;
        let sc = format!("{tag}_sc");
        g.add_conv2d(&format!("{tag}_nin"), &sp[1], &sc, out_c, 1, 1, 0, &ws, &bs)?;
        sc
    } else {
        sp[1].clone()
    };

    g.add_layer("BinaryOp", &format!("{tag}_add"), &[&res, &c2], &[out_blob], "0=0");
    Ok(())
}

/// Causal 3D->2D ResNet VAE Encoder (down.0..down.5 + norm_out + conv_out + quant_conv)
fn convert_vae_encoder(st: &SafeTensorsFile, vae_dir: &Path) -> Result<(), String> {
    let mut g = NcnnGraph::create(vae_dir.join("encoder.ncnn.bin"))?;
    g.add_input("in0", "in0");

    // Reflect pad (type=2) + conv_in (3 -> 128)
    g.add_layer("Padding", "pad_in", &["in0"], &["p_in"], "0=1 1=1 2=1 3=1 4=2");
    let (sh, w_5d) = st.read_f32("encoder.conv_in.weight")?;
    let w = collapse_causal_conv3d(&sh, &w_5d)?;
    let (_, b) = st.read_f32("encoder.conv_in.bias")?;
    g.add_conv2d("conv_in", "p_in", "h_in", 128, 3, 1, 0, &w, &b)?;

    let stages: [(usize, usize, usize, bool); 6] = [
        (0, 128, 128, true),
        (1, 128, 256, true),
        (2, 256, 256, true),
        (3, 256, 512, true),
        (4, 512, 512, false),
        (5, 512, 1024, false),
    ];

    let mut cur = "h_in".to_string();
    for (s, in_c, out_c, has_down) in stages {
        let mid = format!("d{s}_b0_out");
        emit_enc_resblock(&mut g, st, &format!("encoder.down.{s}.block.0"), &format!("d{s}_b0"), &cur, in_c, out_c, &mid)?;
        let out = format!("d{s}_b1_out");
        emit_enc_resblock(&mut g, st, &format!("encoder.down.{s}.block.1"), &format!("d{s}_b1"), &mid, out_c, out_c, &out)?;
        cur = out;
        if has_down {
            let dp = format!("d{s}_dp");
            // Explicit asymmetric pad (top=0, bottom=1, left=0, right=1, type=2 reflect) + stride-2 3x3 conv
            g.add_layer("Padding", &format!("d{s}_dpad"), &[&cur], &[&dp], "0=0 1=1 2=0 3=1 4=2 5=0 6=0");
            let (dsh, dw_5d) = st.read_f32(&format!("encoder.down.{s}.downsample.conv.weight"))?;
            let dw = collapse_causal_conv3d(&dsh, &dw_5d)?;
            let (_, db) = st.read_f32(&format!("encoder.down.{s}.downsample.conv.bias"))?;
            let dc = format!("d{s}_down");
            g.add_conv2d(&format!("d{s}_dconv"), &dp, &dc, out_c, 3, 2, 0, &dw, &db)?;
            cur = dc;
        }
    }

    let (_, now) = st.read_f32("encoder.norm_out.weight")?;
    let (_, nob) = st.read_f32("encoder.norm_out.bias")?;
    g.add_groupnorm("enc_norm_out", &cur, "enc_n_out", 32, 1024, 1e-6, &now, &nob)?;
    g.add_layer("Swish", "enc_silu_out", &["enc_n_out"], &["enc_s_out"], "");
    g.add_layer("Padding", "enc_pad_out", &["enc_s_out"], &["enc_p_out"], "0=1 1=1 2=1 3=1 4=2");
    let (cosh, cow_5d) = st.read_f32("encoder.conv_out.weight")?;
    let cow = collapse_causal_conv3d(&cosh, &cow_5d)?;
    let (_, cob) = st.read_f32("encoder.conv_out.bias")?;
    g.add_conv2d("enc_conv_out", "enc_p_out", "enc_c_out", 48, 3, 1, 0, &cow, &cob)?;

    let (qsh, qw_5d) = st.read_f32("quant_conv.weight")?;
    let qw = collapse_causal_conv3d(&qsh, &qw_5d)?;
    let (_, qb) = st.read_f32("quant_conv.bias")?;
    g.add_conv2d("enc_quant_conv", "enc_c_out", "out0", 48, 1, 1, 0, &qw, &qb)?;

    g.finish(vae_dir.join("encoder.ncnn.param"))?;
    println!("  [OK] vae/encoder.ncnn.{{param,bin}}");
    Ok(())
}
