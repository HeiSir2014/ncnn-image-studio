use crate::ncnn_writer::NcnnGraph;
use crate::safetensors::SafeTensorsFile;
use std::fs;
use std::path::Path;
use std::time::Instant;

fn read_flat(st: &SafeTensorsFile, key: &str) -> Result<Vec<f32>, String> {
    let (_, data) = st.read_f32(key)?;
    Ok(data)
}

fn add_rms_norm_2d(
    g: &mut NcnnGraph,
    id: &mut usize,
    input: &str,
    channels: usize,
    gamma: &[f32],
) -> Result<String, String> {
    assert_eq!(gamma.len(), channels);
    let n = *id;
    *id += 1;
    let norm_out = format!("norm_{n}_out");
    let scale_out = format!("scale_{n}_out");
    g.add_layer(
        "Normalize",
        &format!("normalize_{n}"),
        &[input],
        &[&norm_out],
        "1=1 2=1.000000e-12 3=1 9=1",
    );
    g.write_f32_raw(&[(channels as f32).sqrt()])?;
    g.add_layer(
        "Scale",
        &format!("mul_{n}"),
        &[&norm_out],
        &[&scale_out],
        &format!("0={channels} 1=0"),
    );
    g.write_f32_raw(gamma)?;
    Ok(scale_out)
}

fn add_conv_bf16(
    g: &mut NcnnGraph,
    name: &str,
    input: &str,
    output: &str,
    out_c: usize,
    kernel: usize,
    stride: usize,
    pad: Option<usize>,
    pad_rb_only: bool,
    clip_neg1_pos1: bool,
    weight: &[f32],
    bias: &[f32],
) -> Result<(), String> {
    assert_eq!(bias.len(), out_c);
    let mut params = format!("0={out_c} 1={kernel}");
    if stride != 1 {
        params.push_str(&format!(" 3={stride}"));
    }
    if pad_rb_only {
        params.push_str(" 15=1 16=1");
    } else if let Some(p) = pad {
        if p != 0 {
            params.push_str(&format!(" 4={p}"));
        }
    }
    params.push_str(&format!(" 5=1 6={}", weight.len()));
    if clip_neg1_pos1 {
        params.push_str(" 9=3 -23310=2,-1.000000e+00,1.000000e+00");
    }
    g.add_layer("Convolution", name, &[input], &[output], &params);
    g.write_bf16_tagged(weight)?;
    g.write_f32_raw(bias)
}

fn add_resblock(
    g: &mut NcnnGraph,
    st: &SafeTensorsFile,
    id: &mut usize,
    input: &str,
    prefix: &str,
    in_c: usize,
    out_c: usize,
    extra_branch: Option<&mut String>,
) -> Result<String, String> {
    let n = *id;
    *id += 1;

    let skip_in = format!("rb_{n}_skip");
    let main_in = format!("rb_{n}_main");
    if let Some(eb) = extra_branch {
        let extra = format!("rb_{n}_extra");
        g.add_layer(
            "Split",
            &format!("rb_split_{n}"),
            &[input],
            &[&skip_in, &main_in, &extra],
            "",
        );
        *eb = extra;
    } else {
        g.add_layer(
            "Split",
            &format!("rb_split_{n}"),
            &[input],
            &[&skip_in, &main_in],
            "",
        );
    }

    let shortcut_out = if in_c != out_c {
        let sc_w = read_flat(st, &format!("{prefix}.shortcut.weight"))?;
        let sc_b = read_flat(st, &format!("{prefix}.shortcut.bias"))?;
        let sc_out = format!("rb_{n}_sc");
        add_conv_bf16(
            g,
            &format!("rb_{n}_shortcut"),
            &skip_in,
            &sc_out,
            out_c,
            1,
            1,
            None,
            false,
            false,
            &sc_w,
            &sc_b,
        )?;
        sc_out
    } else {
        skip_in
    };

    let g0 = read_flat(st, &format!("{prefix}.residual.0.gamma"))?;
    let h = add_rms_norm_2d(g, id, &main_in, in_c, &g0)?;
    let s1 = format!("rb_{n}_silu1");
    g.add_layer("Swish", &format!("rb_{n}_swish1"), &[&h], &[&s1], "");

    let c1_w = read_flat(st, &format!("{prefix}.residual.2.weight"))?;
    let c1_b = read_flat(st, &format!("{prefix}.residual.2.bias"))?;
    let c1_out = format!("rb_{n}_c1");
    add_conv_bf16(
        g,
        &format!("rb_{n}_conv1"),
        &s1,
        &c1_out,
        out_c,
        3,
        1,
        Some(1),
        false,
        false,
        &c1_w,
        &c1_b,
    )?;

    let g1 = read_flat(st, &format!("{prefix}.residual.3.gamma"))?;
    let h2 = add_rms_norm_2d(g, id, &c1_out, out_c, &g1)?;
    let s2 = format!("rb_{n}_silu2");
    g.add_layer("Swish", &format!("rb_{n}_swish2"), &[&h2], &[&s2], "");

    let c2_w = read_flat(st, &format!("{prefix}.residual.6.weight"))?;
    let c2_b = read_flat(st, &format!("{prefix}.residual.6.bias"))?;
    let c2_out = format!("rb_{n}_c2");
    add_conv_bf16(
        g,
        &format!("rb_{n}_conv2"),
        &s2,
        &c2_out,
        out_c,
        3,
        1,
        Some(1),
        false,
        false,
        &c2_w,
        &c2_b,
    )?;

    let out = format!("rb_{n}_out");
    g.add_layer("BinaryOp", &format!("rb_{n}_add"), &[&c2_out, &shortcut_out], &[&out], "");
    Ok(out)
}

fn add_mid_attention(
    g: &mut NcnnGraph,
    st: &SafeTensorsFile,
    id: &mut usize,
    input: &str,
    prefix: &str,
    channels: usize,
    out_name: Option<&str>,
) -> Result<String, String> {
    let n = *id;
    *id += 1;
    let skip = format!("attn_{n}_skip");
    let norm_in = format!("attn_{n}_in");
    let shape_ref = format!("attn_{n}_shape");
    g.add_layer(
        "Split",
        &format!("attn_{n}_split"),
        &[input],
        &[&skip, &norm_in, &shape_ref],
        "",
    );

    let gamma = read_flat(st, &format!("{prefix}.norm.gamma"))?;
    let h = add_rms_norm_2d(g, id, &norm_in, channels, &gamma)?;

    let qkv_w = read_flat(st, &format!("{prefix}.to_qkv.weight"))?;
    let qkv_b = read_flat(st, &format!("{prefix}.to_qkv.bias"))?;
    let qkv = format!("attn_{n}_qkv");
    add_conv_bf16(
        g,
        &format!("attn_{n}_qkv_conv"),
        &h,
        &qkv,
        channels * 3,
        1,
        1,
        None,
        false,
        false,
        &qkv_w,
        &qkv_b,
    )?;

    let r1 = format!("attn_{n}_r1");
    let p1 = format!("attn_{n}_p1");
    let q = format!("attn_{n}_q");
    let k = format!("attn_{n}_k");
    let v = format!("attn_{n}_v");
    let sdpa_out = format!("attn_{n}_sdpa");
    let sq = format!("attn_{n}_sq");
    let p2 = format!("attn_{n}_p2");
    let r2 = format!("attn_{n}_r2");
    let proj_out = format!("attn_{n}_proj");
    let out = out_name
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("attn_{n}_out"));

    g.add_layer("Reshape", &format!("attn_{n}_reshape1"), &[&qkv], &[&r1], &format!("0=-1 1={} 2=1", channels * 3));
    g.add_layer("Permute", &format!("attn_{n}_perm1"), &[&r1], &[&p1], "0=1");
    g.add_layer("Slice", &format!("attn_{n}_chunk"), &[&p1], &[&q, &k, &v], "-23300=3,-233,-233,-233 1=2");
    g.add_layer("SDPA", &format!("attn_{n}_sdpa_op"), &[&q, &k, &v], &[&sdpa_out], "");
    g.add_layer("Squeeze", &format!("attn_{n}_squeeze"), &[&sdpa_out], &[&sq], "-23303=1,0");
    g.add_layer("Permute", &format!("attn_{n}_perm2"), &[&sq], &[&p2], "0=1");
    g.add_layer("Reshape", &format!("attn_{n}_reshape2"), &[&p2, &shape_ref], &[&r2], &format!("6=\"1w,1h,{channels}\""));

    let proj_w = read_flat(st, &format!("{prefix}.proj.weight"))?;
    let proj_b = read_flat(st, &format!("{prefix}.proj.bias"))?;
    add_conv_bf16(
        g,
        &format!("attn_{n}_proj_conv"),
        &r2,
        &proj_out,
        channels,
        1,
        1,
        None,
        false,
        false,
        &proj_w,
        &proj_b,
    )?;
    g.add_layer("BinaryOp", &format!("attn_{n}_add"), &[&proj_out, &skip], &[&out], "");
    Ok(out)
}

pub fn convert_vae(vae_path: &Path, out_dir: &Path) -> Result<(), String> {
    let t0 = Instant::now();
    println!("[VAE] Loading {}", vae_path.display());
    let st = SafeTensorsFile::open(vae_path)?;
    let vae_dir = out_dir.join("vae");
    fs::create_dir_all(&vae_dir).map_err(|e| format!("mkdir {}: {e}", vae_dir.display()))?;

    // ------------------------------------------------------------------
    // 1. vae/encoder.ncnn.{param,bin}
    // ------------------------------------------------------------------
    {
        let mut g = NcnnGraph::create(vae_dir.join("encoder.ncnn.bin"))?;
        let mut id = 0usize;
        g.add_input("in0", "in0");

        let c0_w = read_flat(&st, "encoder.conv1.weight")?;
        let c0_b = read_flat(&st, "encoder.conv1.bias")?;
        let mut cur = "enc_c0".to_string();
        add_conv_bf16(&mut g, "conv_0", "in0", &cur, 96, 3, 1, Some(1), false, false, &c0_w, &c0_b)?;

        // 5 stages: (in_c, out_c, has_downsample, avgdown_factor_c, avgdown_factor_s)
        let stages: [(usize, usize, bool, usize, usize); 5] = [
            (96, 96, true, 1, 2),
            (96, 192, true, 2, 2),
            (192, 384, true, 2, 2),
            (384, 768, true, 2, 2),
            (768, 768, false, 1, 1),
        ];

        for (s, &(in_c, out_c, has_down, avg_c, avg_s)) in stages.iter().enumerate() {
            let mut stage_skip = String::new();
            cur = add_resblock(
                &mut g,
                &st,
                &mut id,
                &cur,
                &format!("encoder.downsamples.{s}.downsamples.0"),
                in_c,
                out_c,
                Some(&mut stage_skip),
            )?;
            cur = add_resblock(
                &mut g,
                &st,
                &mut id,
                &cur,
                &format!("encoder.downsamples.{s}.downsamples.1"),
                out_c,
                out_c,
                None,
            )?;

            if has_down {
                let ds_w = read_flat(&st, &format!("encoder.downsamples.{s}.downsamples.2.resample.1.weight"))?;
                let ds_b = read_flat(&st, &format!("encoder.downsamples.{s}.downsamples.2.resample.1.bias"))?;
                let ds_out = format!("enc_ds_{s}");
                add_conv_bf16(
                    &mut g,
                    &format!("padconv_{s}"),
                    &cur,
                    &ds_out,
                    out_c,
                    3,
                    2,
                    None,
                    true,
                    false,
                    &ds_w,
                    &ds_b,
                )?;
                let avg_out = format!("enc_avg_{s}");
                g.add_layer(
                    "AvgDown3D",
                    &format!("avgdown_{s}"),
                    &[&stage_skip],
                    &[&avg_out],
                    &format!("0={out_c} 1={avg_c} 2={avg_s}"),
                );
                let next_cur = if s == 3 {
                    "211".to_string()
                } else {
                    format!("enc_stage_{s}_out")
                };
                g.add_layer("BinaryOp", &format!("enc_stage_{s}_add"), &[&ds_out, &avg_out], &[&next_cur], "");
                cur = next_cur;
            } else {
                let avg_out = format!("enc_avg_{s}");
                g.add_layer(
                    "AvgDown3D",
                    &format!("avgdown_{s}"),
                    &[&stage_skip],
                    &[&avg_out],
                    &format!("0={out_c} 1={avg_c} 2={avg_s}"),
                );
                let next_cur = if s == 3 {
                    "211".to_string()
                } else {
                    format!("enc_stage_{s}_out")
                };
                g.add_layer("BinaryOp", &format!("enc_stage_{s}_add"), &[&cur, &avg_out], &[&next_cur], "");
                cur = next_cur;
            }
        }

        // Middle
        cur = add_resblock(&mut g, &st, &mut id, &cur, "encoder.middle.0", 768, 768, None)?;
        cur = add_mid_attention(&mut g, &st, &mut id, &cur, "encoder.middle.1", 768, None)?;
        cur = add_resblock(&mut g, &st, &mut id, &cur, "encoder.middle.2", 768, 768, None)?;

        // Head
        let head_g = read_flat(&st, "encoder.head.0.gamma")?;
        cur = add_rms_norm_2d(&mut g, &mut id, &cur, 768, &head_g)?;
        g.add_layer("Swish", "enc_head_swish", &[&cur], &["enc_head_act"], "");

        let head_w = read_flat(&st, "encoder.head.2.weight")?;
        let head_b = read_flat(&st, "encoder.head.2.bias")?;
        add_conv_bf16(&mut g, "enc_head_conv", "enc_head_act", "enc_head_out", 128, 3, 1, Some(1), false, false, &head_w, &head_b)?;

        let quant_w = read_flat(&st, "conv1.weight")?;
        let quant_b = read_flat(&st, "conv1.bias")?;
        add_conv_bf16(&mut g, "enc_quant_conv", "enc_head_out", "enc_quant_out", 128, 1, 1, None, false, false, &quant_w, &quant_b)?;
        g.add_layer("Crop", "slice_0", &["enc_quant_out"], &["out0"], "-23309=1,0 -23310=1,64 -23311=1,0");

        g.finish(vae_dir.join("encoder.ncnn.param"))?;
        println!("[VAE] Wrote vae/encoder.ncnn.{{param,bin}}");
    }

    // ------------------------------------------------------------------
    // 2. vae/decoder.ncnn.{param,bin}
    // ------------------------------------------------------------------
    {
        let mut g = NcnnGraph::create(vae_dir.join("decoder.ncnn.bin"))?;
        let mut id = 0usize;
        g.add_input("in0", "in0");

        let post_w = read_flat(&st, "conv2.weight")?;
        let post_b = read_flat(&st, "conv2.bias")?;
        add_conv_bf16(&mut g, "dec_post_conv", "in0", "dec_post", 64, 1, 1, None, false, false, &post_w, &post_b)?;

        let c0_w = read_flat(&st, "decoder.conv1.weight")?;
        let c0_b = read_flat(&st, "decoder.conv1.bias")?;
        let mut cur = "dec_c0".to_string();
        add_conv_bf16(&mut g, "dec_conv1", "dec_post", &cur, 1152, 3, 1, Some(1), false, false, &c0_w, &c0_b)?;

        // Middle
        cur = add_resblock(&mut g, &st, &mut id, &cur, "decoder.middle.0", 1152, 1152, None)?;
        cur = add_mid_attention(&mut g, &st, &mut id, &cur, "decoder.middle.1", 1152, Some("45"))?;
        cur = add_resblock(&mut g, &st, &mut id, &cur, "decoder.middle.2", 1152, 1152, None)?;

        // 5 upsample stages: (in_c, out_c, has_upsample, dupup_p1, dupup_p2, dupup_p3)
        let stages: [(usize, usize, bool, usize, usize, usize); 5] = [
            (1152, 1152, true, 2, 2, 1),
            (1152, 1152, true, 2, 2, 1),
            (1152, 576, true, 2, 2, 1),
            (576, 288, true, 1, 2, 0),
            (288, 144, false, 1, 1, 0),
        ];

        for (s, &(in_c, out_c, has_up, d1, d2, d3)) in stages.iter().enumerate() {
            let mut stage_skip = String::new();
            cur = add_resblock(
                &mut g,
                &st,
                &mut id,
                &cur,
                &format!("decoder.upsamples.{s}.upsamples.0"),
                in_c,
                out_c,
                if has_up { Some(&mut stage_skip) } else { None },
            )?;
            cur = add_resblock(
                &mut g,
                &st,
                &mut id,
                &cur,
                &format!("decoder.upsamples.{s}.upsamples.1"),
                out_c,
                out_c,
                None,
            )?;
            cur = add_resblock(
                &mut g,
                &st,
                &mut id,
                &cur,
                &format!("decoder.upsamples.{s}.upsamples.2"),
                out_c,
                out_c,
                None,
            )?;

            if has_up {
                let interp_out = format!("dec_interp_{s}");
                g.add_layer(
                    "Interp",
                    &format!("interpolate_{s}"),
                    &[&cur],
                    &[&interp_out],
                    "0=1 1=2.000000e+00 2=2.000000e+00",
                );
                let up_w = read_flat(&st, &format!("decoder.upsamples.{s}.upsamples.3.resample.1.weight"))?;
                let up_b = read_flat(&st, &format!("decoder.upsamples.{s}.upsamples.3.resample.1.bias"))?;
                let up_out = format!("dec_up_{s}");
                add_conv_bf16(
                    &mut g,
                    &format!("dec_up_conv_{s}"),
                    &interp_out,
                    &up_out,
                    out_c,
                    3,
                    1,
                    Some(1),
                    false,
                    false,
                    &up_w,
                    &up_b,
                )?;
                let dup_out = format!("dec_dup_{s}");
                g.add_layer(
                    "DupUp3D",
                    &format!("dupup3d_{s}"),
                    &[&stage_skip],
                    &[&dup_out],
                    &format!("0={out_c} 1={d1} 2={d2} 3={d3}"),
                );
                let next_cur = format!("dec_stage_{s}_out");
                g.add_layer("BinaryOp", &format!("dec_stage_{s}_add"), &[&up_out, &dup_out], &[&next_cur], "");
                cur = next_cur;
            }
        }

        // Head
        let head_g = read_flat(&st, "decoder.head.0.gamma")?;
        cur = add_rms_norm_2d(&mut g, &mut id, &cur, 144, &head_g)?;
        g.add_layer("Swish", "dec_head_swish", &[&cur], &["dec_head_act"], "");

        let head_w = read_flat(&st, "decoder.head.2.weight")?;
        let head_b = read_flat(&st, "decoder.head.2.bias")?;
        add_conv_bf16(&mut g, "dec_head_conv", "dec_head_act", "out0", 4, 3, 1, Some(1), false, true, &head_w, &head_b)?;

        g.finish(vae_dir.join("decoder.ncnn.param"))?;
        println!(
            "[VAE] Wrote vae/decoder.ncnn.{{param,bin}} in {:.1}s",
            t0.elapsed().as_secs_f32()
        );
    }

    Ok(())
}
