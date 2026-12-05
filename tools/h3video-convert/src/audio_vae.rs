use crate::ncnn_writer::NcnnGraph;
use crate::safetensors::SafeTensorsFile;
use std::fs;
use std::path::Path;

fn transpose_deconv1d(w: &[f32], in_c: usize, out_c: usize, k: usize) -> Vec<f32> {
    assert_eq!(w.len(), in_c * out_c * k);
    let mut out = vec![0.0f32; out_c * in_c * k];
    for i in 0..in_c {
        for o in 0..out_c {
            let src = (i * out_c + o) * k;
            let dst = (o * in_c + i) * k;
            out[dst..dst + k].copy_from_slice(&w[src..src + k]);
        }
    }
    out
}

fn tile_filter_1d(filter: &[f32], channels: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(channels * filter.len());
    for _ in 0..channels {
        out.extend_from_slice(filter);
    }
    out
}

fn snake_beta_coeffs(alpha_log: &[f32], beta_log: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let freq: Vec<f32> = alpha_log.iter().map(|&a| a.exp()).collect();
    let amp: Vec<f32> = beta_log.iter().map(|&b| 1.0f32 / (b.exp() + 1e-9)).collect();
    (freq, amp)
}

fn snake1d_coeffs(alpha: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let freq = alpha.to_vec();
    let amp: Vec<f32> = alpha.iter().map(|&a| 1.0f32 / (a + 1e-9)).collect();
    (freq, amp)
}

fn convert_audio_decoder(st: &SafeTensorsFile, out_dir: &Path) -> Result<(), String> {
    let mut g = NcnnGraph::create(out_dir.join("decoder.ncnn.bin"))?;
    let mut id = 0usize;
    let mut nb = || {
        id += 1;
        format!("b{id}")
    };
    let mut op_id = 0usize;
    let mut next_op = |prefix: &str| {
        op_id += 1;
        format!("{prefix}_{op_id}")
    };

    let emit_act1d = |g: &mut NcnnGraph,
                      input: &str,
                      ch: usize,
                      key_prefix: &str,
                      nb: &mut dyn FnMut() -> String,
                      next_op: &mut dyn FnMut(&str) -> String|
     -> Result<String, String> {
        let (_, up_f) = st.read_f32(&format!("{key_prefix}.upsample.filter"))?;
        let (_, dn_f) = st.read_f32(&format!("{key_prefix}.downsample.lowpass.filter"))?;
        let (_, alpha) = st.read_f32(&format!("{key_prefix}.act.alpha"))?;
        let (_, beta) = st.read_f32(&format!("{key_prefix}.act.beta"))?;
        let (freq, amp) = snake_beta_coeffs(&alpha, &beta);

        let p1 = nb();
        g.add_layer("Padding", &next_op("pad"), &[input], &[&p1], "0=0 1=0 2=5 3=5 4=1 5=0 6=0");
        let up = nb();
        let up_w = tile_filter_1d(&up_f, ch);
        g.add_deconv1d_dw(&next_op("deconvdw"), &p1, &up, ch, 12, 2, 15, 15, &up_w)?;
        let scaled = nb();
        g.add_layer("BinaryOp", &next_op("mul"), &[&up], &[&scaled], "0=2 1=1 2=2.0");
        let sn = nb();
        g.add_snake(&next_op("snake"), &scaled, &sn, ch, &freq, &amp)?;
        let p2 = nb();
        g.add_layer("Padding", &next_op("pad"), &[&sn], &[&p2], "0=0 1=0 2=5 3=6 4=1 5=0 6=0");
        let dn = nb();
        let dn_w = tile_filter_1d(&dn_f, ch);
        g.add_conv1d_dw(&next_op("convdw"), &p2, &dn, ch, 12, 2, &dn_w)?;
        Ok(dn)
    };

    g.add_input("in0", "in0");

    // dec_in_proj + decoder.conv_pre
    let b1 = nb();
    {
        let (_, w) = st.read_f32("dec_in_proj.weight")?;
        let (_, b) = st.read_f32("dec_in_proj.bias")?;
        g.add_conv1d(&next_op("conv"), "in0", &b1, 2048, 1, 1, 1, 0, &w, Some(&b), "")?;
    }
    let mut cur = nb();
    {
        let (_, w) = st.read_f32("decoder.conv_pre.weight")?;
        let (_, b) = st.read_f32("decoder.conv_pre.bias")?;
        g.add_conv1d(&next_op("conv"), &b1, &cur, 1024, 7, 1, 1, 3, &w, Some(&b), "")?;
    }

    let upsample_rates: [usize; 7] = [5, 5, 2, 2, 2, 2, 2];
    let upsample_kernels: [usize; 7] = [9, 9, 4, 4, 4, 4, 4];
    let res_kernels: [usize; 3] = [3, 7, 11];
    let res_dilations: [usize; 3] = [1, 3, 5];

    for (stage, (&rate, &uk)) in upsample_rates.iter().zip(upsample_kernels.iter()).enumerate() {
        let in_ch = 1024 >> stage;
        let ch = 1024 >> (stage + 1);
        let pad = (uk - rate) / 2;

        let (_, up_w_raw) = st.read_f32(&format!("decoder.ups.{stage}.0.weight"))?;
        let (_, up_b) = st.read_f32(&format!("decoder.ups.{stage}.0.bias"))?;
        let up_w = transpose_deconv1d(&up_w_raw, in_ch, ch, uk);
        let up_out = nb();
        g.add_deconv1d(&next_op("deconv"), &cur, &up_out, ch, uk, rate, pad, &up_w, &up_b)?;

        // Split into 3 parallel resblocks
        let rb_inputs = g.add_split(&next_op("split"), &up_out, 3);
        let mut rb_outputs = Vec::with_capacity(3);

        for (j, &rk) in res_kernels.iter().enumerate() {
            let rb_idx = stage * 3 + j;
            let mut x = rb_inputs[j].clone();
            for (d_idx, &dil) in res_dilations.iter().enumerate() {
                let s_pair = g.add_split(&next_op("split"), &x, 2);
                let skip = s_pair[0].clone();
                let mut h = s_pair[1].clone();

                h = emit_act1d(
                    &mut g,
                    &h,
                    ch,
                    &format!("decoder.resblocks.{rb_idx}.activations.{}", 2 * d_idx),
                    &mut nb,
                    &mut next_op,
                )?;
                let (_, c1w) = st.read_f32(&format!("decoder.resblocks.{rb_idx}.convs1.{d_idx}.weight"))?;
                let (_, c1b) = st.read_f32(&format!("decoder.resblocks.{rb_idx}.convs1.{d_idx}.bias"))?;
                let h1 = nb();
                let p1 = (rk * dil - dil) / 2;
                g.add_conv1d(&next_op("conv"), &h, &h1, ch, rk, dil, 1, p1, &c1w, Some(&c1b), "")?;

                h = emit_act1d(
                    &mut g,
                    &h1,
                    ch,
                    &format!("decoder.resblocks.{rb_idx}.activations.{}", 2 * d_idx + 1),
                    &mut nb,
                    &mut next_op,
                )?;
                let (_, c2w) = st.read_f32(&format!("decoder.resblocks.{rb_idx}.convs2.{d_idx}.weight"))?;
                let (_, c2b) = st.read_f32(&format!("decoder.resblocks.{rb_idx}.convs2.{d_idx}.bias"))?;
                let h2 = nb();
                let p2 = (rk - 1) / 2;
                g.add_conv1d(&next_op("conv"), &h, &h2, ch, rk, 1, 1, p2, &c2w, Some(&c2b), "")?;

                let added = nb();
                g.add_layer("BinaryOp", &next_op("add"), &[&h2, &skip], &[&added], "0=0");
                x = added;
            }
            rb_outputs.push(x);
        }

        let sum01 = nb();
        g.add_layer("BinaryOp", &next_op("add"), &[&rb_outputs[0], &rb_outputs[1]], &[&sum01], "0=0");
        let sum012 = nb();
        g.add_layer("BinaryOp", &next_op("add"), &[&sum01, &rb_outputs[2]], &[&sum012], "0=0");
        let avg = nb();
        g.add_layer("BinaryOp", &next_op("div"), &[&sum012], &[&avg], "0=3 1=1 2=3.0");
        cur = avg;
    }

    // activation_post + conv_post (with fused Clip [-1, 1])
    cur = emit_act1d(&mut g, &cur, 8, "decoder.activation_post", &mut nb, &mut next_op)?;
    {
        let (_, w) = st.read_f32("decoder.conv_post.weight")?;
        g.add_conv1d(
            "convclip_0",
            &cur,
            "out0",
            1,
            7,
            1,
            1,
            3,
            &w,
            None,
            "-23310=2,-1.0,1.0 9=3",
        )?;
    }

    g.finish(out_dir.join("decoder.ncnn.param"))?;
    println!("  wrote audio_vae/decoder.ncnn.{{param,bin}}");
    Ok(())
}

fn convert_audio_encoder(st: &SafeTensorsFile, out_dir: &Path) -> Result<(), String> {
    let mut g = NcnnGraph::create(out_dir.join("encoder.ncnn.bin"))?;
    let mut id = 0usize;
    let mut nb = || {
        id += 1;
        format!("b{id}")
    };
    let mut op_id = 0usize;
    let mut next_op = |prefix: &str| {
        op_id += 1;
        format!("{prefix}_{op_id}")
    };

    g.add_input("in0", "in0");
    g.add_input("in1", "in1");

    // encoder.block.0
    let mut cur = nb();
    {
        let (_, w) = st.read_f32("encoder.block.0.weight")?;
        let (_, b) = st.read_f32("encoder.block.0.bias")?;
        g.add_conv1d(&next_op("conv"), "in0", &cur, 64, 7, 1, 1, 3, &w, Some(&b), "")?;
    }

    let strides: [usize; 5] = [2, 4, 4, 5, 5];
    let mut ch = 64usize;
    for (idx, &stride) in strides.iter().enumerate() {
        let blk = idx + 1;
        let next_ch = ch * 2;
        let dilations: [usize; 3] = [1, 3, 9];
        for (ru, &dil) in dilations.iter().enumerate() {
            let s_pair = g.add_split(&next_op("split"), &cur, 2);
            let skip = s_pair[0].clone();
            let mut h = s_pair[1].clone();

            let (_, a0) = st.read_f32(&format!("encoder.block.{blk}.block.{ru}.block.0.alpha"))?;
            let (f0, amp0) = snake1d_coeffs(&a0);
            let h1 = nb();
            g.add_snake(&next_op("snake"), &h, &h1, ch, &f0, &amp0)?;

            let (_, c1w) = st.read_f32(&format!("encoder.block.{blk}.block.{ru}.block.1.weight"))?;
            let (_, c1b) = st.read_f32(&format!("encoder.block.{blk}.block.{ru}.block.1.bias"))?;
            let h2 = nb();
            g.add_conv1d(&next_op("conv"), &h1, &h2, ch, 7, dil, 1, 3 * dil, &c1w, Some(&c1b), "")?;

            let (_, a2) = st.read_f32(&format!("encoder.block.{blk}.block.{ru}.block.2.alpha"))?;
            let (f2, amp2) = snake1d_coeffs(&a2);
            let h3 = nb();
            g.add_snake(&next_op("snake"), &h2, &h3, ch, &f2, &amp2)?;

            let (_, c3w) = st.read_f32(&format!("encoder.block.{blk}.block.{ru}.block.3.weight"))?;
            let (_, c3b) = st.read_f32(&format!("encoder.block.{blk}.block.{ru}.block.3.bias"))?;
            h = nb();
            g.add_conv1d(&next_op("conv"), &h3, &h, ch, 1, 1, 1, 0, &c3w, Some(&c3b), "")?;

            let added = nb();
            g.add_layer("BinaryOp", &next_op("add"), &[&skip, &h], &[&added], "0=0");
            cur = added;
        }

        let (_, a3) = st.read_f32(&format!("encoder.block.{blk}.block.3.alpha"))?;
        let (f3, amp3) = snake1d_coeffs(&a3);
        let h_sn = nb();
        g.add_snake(&next_op("snake"), &cur, &h_sn, ch, &f3, &amp3)?;

        let (_, dw) = st.read_f32(&format!("encoder.block.{blk}.block.4.weight"))?;
        let (_, db) = st.read_f32(&format!("encoder.block.{blk}.block.4.bias"))?;
        let h_dn = nb();
        let pad = (stride + 1) / 2;
        g.add_conv1d(&next_op("conv"), &h_sn, &h_dn, next_ch, 2 * stride, 1, stride, pad, &dw, Some(&db), "")?;
        cur = h_dn;
        ch = next_ch;
    }

    // encoder.block.6 (Snake1d 2048) + encoder.block.7 (Conv1d 2048 k=3)
    {
        let (_, a6) = st.read_f32("encoder.block.6.alpha")?;
        let (f6, amp6) = snake1d_coeffs(&a6);
        let h_sn = nb();
        g.add_snake(&next_op("snake"), &cur, &h_sn, 2048, &f6, &amp6)?;
        let (_, w7) = st.read_f32("encoder.block.7.weight")?;
        let (_, b7) = st.read_f32("encoder.block.7.bias")?;
        let h7 = nb();
        g.add_conv1d(&next_op("conv"), &h_sn, &h7, 2048, 3, 1, 1, 1, &w7, Some(&b7), "")?;
        cur = h7;
    }

    // Reshape [T, 1, 2048] -> [T, 2048] -> Permute [2048, T]
    let r52 = nb();
    g.add_layer("Reshape", "reshape_52", &[&cur], &[&r52], "6=\"0w,2048\"");
    let t60 = nb();
    g.add_layer("Permute", "transpose_60", &[&r52], &[&t60], "0=1");

    // pre_block: AttnProjection
    let sp36 = g.add_split("splitncnn_36", &t60, 2);
    // Branch A: norm3 -> proj
    let ln48 = nb();
    {
        let (_, w) = st.read_f32("pre_block.norm3.weight")?;
        let (_, b) = st.read_f32("pre_block.norm3.bias")?;
        g.add_layernorm("ln_48", &sp36[1], &ln48, 2048, 1e-5, &w, &b)?;
    }
    let proj_out = nb();
    {
        let (_, w) = st.read_f32("pre_block.proj.weight")?;
        let (_, b) = st.read_f32("pre_block.proj.bias")?;
        g.add_gemm("gemm_0", &ln48, &proj_out, 32, 2048, &w, Some(&b), false)?;
    }

    // Branch B: norm1 -> causal SDPA -> mean -> pool -> attn.proj
    let ln49 = nb();
    {
        let (_, w) = st.read_f32("pre_block.norm1.weight")?;
        let (_, b) = st.read_f32("pre_block.norm1.bias")?;
        g.add_layernorm("ln_49", &sp36[0], &ln49, 2048, 1e-5, &w, &b)?;
    }
    let sp37 = g.add_split("splitncnn_37", &ln49, 3);
    let (_, qkv_w) = st.read_f32("pre_block.attn.qkv.weight")?;
    let (_, q_b) = st.read_f32("pre_block.attn.q_bias")?;
    let (_, k_b) = st.read_f32("pre_block.attn.zero_k_bias")?;
    let (_, v_b) = st.read_f32("pre_block.attn.v_bias")?;
    let chunk = 2048 * 2048;

    let q_lin = nb();
    let q_rs = nb();
    let q_tr = nb();
    g.add_gemm("gemm_1", &sp37[2], &q_lin, 2048, 2048, &qkv_w[0..chunk], Some(&q_b), false)?;
    g.add_layer("Reshape", "reshape_53", &[&q_lin], &[&q_rs], "6=\"256,8,0h\"");
    g.add_layer("Permute", "transpose_61", &[&q_rs], &[&q_tr], "0=2");

    let k_lin = nb();
    let k_rs = nb();
    let k_tr = nb();
    g.add_gemm("gemm_2", &sp37[1], &k_lin, 2048, 2048, &qkv_w[chunk..2 * chunk], Some(&k_b), false)?;
    g.add_layer("Reshape", "reshape_54", &[&k_lin], &[&k_rs], "6=\"256,8,0h\"");
    g.add_layer("Permute", "transpose_62", &[&k_rs], &[&k_tr], "0=2");

    let v_lin = nb();
    let v_rs = nb();
    let v_tr = nb();
    g.add_gemm("gemm_3", &sp37[0], &v_lin, 2048, 2048, &qkv_w[2 * chunk..3 * chunk], Some(&v_b), false)?;
    g.add_layer("Reshape", "reshape_55", &[&v_lin], &[&v_rs], "6=\"256,8,0h\"");
    g.add_layer("Permute", "transpose_63", &[&v_rs], &[&v_tr], "0=2");

    let sdpa_out = nb();
    g.add_layer("SDPA", "sdpa_65", &[&q_tr, &k_tr, &v_tr, "in1"], &[&sdpa_out], "5=1");
    let m58 = nb();
    g.add_layer("Reduction", "mean_58", &[&sdpa_out], &[&m58], "0=3 1=0 -23303=1,0 4=0 5=1");
    let r56 = nb();
    g.add_layer("Reshape", "reshape_56", &[&m58], &[&r56], "6=\"8,32,0h\"");
    let m59 = nb();
    g.add_layer("Reduction", "mean_59", &[&r56], &[&m59], "0=3 1=0 -23303=1,2 4=0 5=1");
    let attn_out = nb();
    {
        let (_, w) = st.read_f32("pre_block.attn.proj.weight")?;
        let (_, b) = st.read_f32("pre_block.attn.proj.bias")?;
        g.add_gemm("gemm_4", &m59, &attn_out, 32, 32, &w, Some(&b), false)?;
    }

    let post_attn = nb();
    g.add_layer("BinaryOp", "add_195", &[&proj_out, &attn_out], &[&post_attn], "0=0");

    // GeGluMlp
    let sp38 = g.add_split("splitncnn_38", &post_attn, 2);
    let ln50 = nb();
    {
        let (_, w) = st.read_f32("pre_block.norm2.weight")?;
        let (_, b) = st.read_f32("pre_block.norm2.bias")?;
        g.add_layernorm("ln_50", &sp38[1], &ln50, 32, 1e-5, &w, &b)?;
    }
    let ln51 = nb();
    {
        let (_, w) = st.read_f32("pre_block.mlp.norm.weight")?;
        let (_, b) = st.read_f32("pre_block.mlp.norm.bias")?;
        g.add_layernorm("ln_51", &ln50, &ln51, 32, 1e-5, &w, &b)?;
    }
    let sp39 = g.add_split("splitncnn_39", &ln51, 2);
    let w0_out = nb();
    let gelu_out = nb();
    let w1_out = nb();
    let mul_out = nb();
    let w2_out = nb();
    {
        let (_, w) = st.read_f32("pre_block.mlp.w0.weight")?;
        let (_, b) = st.read_f32("pre_block.mlp.w0.bias")?;
        g.add_gemm("gemm_5", &sp39[1], &w0_out, 64, 32, &w, Some(&b), false)?;
    }
    g.add_layer("GELU", "gelu_47", &[&w0_out], &[&gelu_out], "0=1");
    {
        let (_, w) = st.read_f32("pre_block.mlp.w1.weight")?;
        let (_, b) = st.read_f32("pre_block.mlp.w1.bias")?;
        g.add_gemm("gemm_6", &sp39[0], &w1_out, 64, 32, &w, Some(&b), false)?;
    }
    g.add_layer("BinaryOp", "mul_196", &[&gelu_out, &w1_out], &[&mul_out], "0=2");
    {
        let (_, w) = st.read_f32("pre_block.mlp.w2.weight")?;
        let (_, b) = st.read_f32("pre_block.mlp.w2.bias")?;
        g.add_gemm("gemm_7", &mul_out, &w2_out, 32, 64, &w, Some(&b), false)?;
    }
    let post_mlp = nb();
    g.add_layer("BinaryOp", "add_197", &[&sp38[0], &w2_out], &[&post_mlp], "0=0");

    let t64 = nb();
    g.add_layer("Permute", "transpose_64", &[&post_mlp], &[&t64], "0=1");
    let r57 = nb();
    g.add_layer("Reshape", "reshape_57", &[&t64], &[&r57], "6=\"0w,1,32\"");
    let sp40 = g.add_split("splitncnn_40", &r57, 2);

    let mean_out = nb();
    {
        let (_, w) = st.read_f32("mean_proj.weight")?;
        let (_, b) = st.read_f32("mean_proj.bias")?;
        g.add_conv1d("conv_45", &sp40[1], &mean_out, 32, 1, 1, 1, 0, &w, Some(&b), "")?;
    }
    let logs_out = nb();
    {
        let (_, w) = st.read_f32("logs_proj.weight")?;
        let (_, b) = st.read_f32("logs_proj.bias")?;
        g.add_conv1d("conv_46", &sp40[0], &logs_out, 32, 1, 1, 1, 0, &w, Some(&b), "")?;
    }
    g.add_layer("Concat", "cat_0", &[&mean_out, &logs_out], &["out0"], "0=0");

    g.finish(out_dir.join("encoder.ncnn.param"))?;
    println!("  wrote audio_vae/encoder.ncnn.{{param,bin}}");
    Ok(())
}

pub fn convert_audio_vae(st_path: &Path, out_dir: &Path) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    println!("[h3video-convert] Converting audio VAE from {}", st_path.display());
    let st = SafeTensorsFile::open(st_path)?;
    let audio_dir = out_dir.join("audio_vae");
    fs::create_dir_all(&audio_dir).map_err(|e| format!("mkdir {}: {e}", audio_dir.display()))?;

    convert_audio_decoder(&st, &audio_dir)?;
    convert_audio_encoder(&st, &audio_dir)?;

    println!("[h3video-convert] audio VAE done in {:.1}s", t0.elapsed().as_secs_f32());
    Ok(())
}
