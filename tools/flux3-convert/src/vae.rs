use crate::ncnn_writer::NcnnGraph;
use crate::safetensors::SafeTensorsFile;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

const GN_GROUPS: usize = 32;
const GN_EPS: f32 = 1e-6;

fn emit_resnet_block(
    g: &mut NcnnGraph,
    st: &SafeTensorsFile,
    key_prefix: &str,
    tag: &str,
    x_in: &str,
    in_c: usize,
    out_c: usize,
    out_blob: &str,
) -> Result<(), String> {
    let sp = g.add_split(&format!("{tag}_sp"), x_in, 2);

    let (_, n1_w) = st.read_f32(&format!("{key_prefix}.norm1.weight"))?;
    let (_, n1_b) = st.read_f32(&format!("{key_prefix}.norm1.bias"))?;
    let n1_out = format!("{tag}_n1");
    g.add_groupnorm(&format!("{tag}_gn1"), &sp[1], &n1_out, GN_GROUPS, in_c, GN_EPS, &n1_w, &n1_b)?;
    let s1_out = format!("{tag}_s1");
    g.add_layer("Swish", &format!("{tag}_silu1"), &[&n1_out], &[&s1_out], "");

    let (_, c1_w) = st.read_f32(&format!("{key_prefix}.conv1.weight"))?;
    let (_, c1_b) = st.read_f32(&format!("{key_prefix}.conv1.bias"))?;
    let c1_out = format!("{tag}_c1");
    g.add_conv2d(&format!("{tag}_conv1"), &s1_out, &c1_out, out_c, 3, 1, 1, &c1_w, &c1_b, false)?;

    let (_, n2_w) = st.read_f32(&format!("{key_prefix}.norm2.weight"))?;
    let (_, n2_b) = st.read_f32(&format!("{key_prefix}.norm2.bias"))?;
    let n2_out = format!("{tag}_n2");
    g.add_groupnorm(&format!("{tag}_gn2"), &c1_out, &n2_out, GN_GROUPS, out_c, GN_EPS, &n2_w, &n2_b)?;
    let s2_out = format!("{tag}_s2");
    g.add_layer("Swish", &format!("{tag}_silu2"), &[&n2_out], &[&s2_out], "");

    let (_, c2_w) = st.read_f32(&format!("{key_prefix}.conv2.weight"))?;
    let (_, c2_b) = st.read_f32(&format!("{key_prefix}.conv2.bias"))?;
    let c2_out = format!("{tag}_c2");
    g.add_conv2d(&format!("{tag}_conv2"), &s2_out, &c2_out, out_c, 3, 1, 1, &c2_w, &c2_b, false)?;

    let res_blob = if in_c != out_c {
        let (_, sc_w) = st.read_f32(&format!("{key_prefix}.conv_shortcut.weight"))?;
        let (_, sc_b) = st.read_f32(&format!("{key_prefix}.conv_shortcut.bias"))?;
        let sc_out = format!("{tag}_sc");
        g.add_conv2d(&format!("{tag}_shortcut"), &sp[0], &sc_out, out_c, 1, 1, 0, &sc_w, &sc_b, false)?;
        sc_out
    } else {
        sp[0].clone()
    };

    g.add_layer("BinaryOp", &format!("{tag}_add"), &[&res_blob, &c2_out], &[out_blob], "0=0");
    Ok(())
}

fn emit_mid_attention(
    g: &mut NcnnGraph,
    st: &SafeTensorsFile,
    key_prefix: &str,
    tag: &str,
    x_in: &str,
    out_blob: &str,
) -> Result<(), String> {
    let attn_sp = g.add_split(&format!("{tag}_sp"), x_in, 3);
    let (_, an_w) = st.read_f32(&format!("{key_prefix}.group_norm.weight"))?;
    let (_, an_b) = st.read_f32(&format!("{key_prefix}.group_norm.bias"))?;
    let an_out = format!("{tag}_gn_out");
    g.add_groupnorm(&format!("{tag}_gn"), &attn_sp[1], &an_out, GN_GROUPS, 512, GN_EPS, &an_w, &an_b)?;

    let qkv_sp = g.add_split(&format!("{tag}_qkv_sp"), &an_out, 3);
    for (idx, (ch_name, key_ch)) in [("q", "to_q"), ("k", "to_k"), ("v", "to_v")].iter().enumerate() {
        let (_, w) = st.read_f32(&format!("{key_prefix}.{key_ch}.weight"))?;
        let (_, b) = st.read_f32(&format!("{key_prefix}.{key_ch}.bias"))?;
        let c_out = format!("{tag}_{ch_name}_c");
        g.add_conv2d(&format!("{tag}_{ch_name}_conv"), &qkv_sp[idx], &c_out, 512, 1, 1, 0, &w, &b, false)?;
        let r1 = format!("{tag}_{ch_name}_r1");
        g.add_layer("Reshape", &format!("{tag}_{ch_name}_rs1"), &[&c_out], &[&r1], "0=-1 1=512");
        let pm = format!("{tag}_{ch_name}_pm");
        g.add_layer("Permute", &format!("{tag}_{ch_name}_pm_l"), &[&r1], &[&pm], "0=1");
        let r2 = format!("{tag}_{ch_name}_r2");
        g.add_layer("Reshape", &format!("{tag}_{ch_name}_rs2"), &[&pm], &[&r2], "0=512 1=-1 2=1");
    }

    let q_b = format!("{tag}_q_r2");
    let k_b = format!("{tag}_k_r2");
    let v_b = format!("{tag}_v_r2");
    let sdpa_out = format!("{tag}_sdpa_out");
    g.add_layer("SDPA", &format!("{tag}_sdpa"), &[&q_b, &k_b, &v_b], &[&sdpa_out], "5=0");

    let a_2d = format!("{tag}_a_2d");
    let a_2dt = format!("{tag}_a_2dt");
    let a_3d = format!("{tag}_a_3d");
    g.add_layer("Reshape", &format!("{tag}_a_rs1"), &[&sdpa_out], &[&a_2d], "0=512 1=-1");
    g.add_layer("Permute", &format!("{tag}_a_pm"), &[&a_2d], &[&a_2dt], "0=1");
    g.add_layer("Reshape", &format!("{tag}_a_rs2"), &[&a_2dt, &attn_sp[2]], &[&a_3d], "6=\"1w,1h,512\"");

    let (_, po_w) = st.read_f32(&format!("{key_prefix}.to_out.0.weight"))?;
    let (_, po_b) = st.read_f32(&format!("{key_prefix}.to_out.0.bias"))?;
    let proj_out = format!("{tag}_proj");
    g.add_conv2d(&format!("{tag}_proj_l"), &a_3d, &proj_out, 512, 1, 1, 0, &po_w, &po_b, false)?;

    g.add_layer("BinaryOp", &format!("{tag}_add"), &[&attn_sp[0], &proj_out], &[out_blob], "0=0");
    Ok(())
}

/// Convert AutoencoderKLFlux2 (32-channel VAE) to:
/// - `vae/vae_bn.bin` (f32[128] running_mean + f32[128] running_var)
/// - `vae/vae_encoder.ncnn.{param,bin}` (in0 [W, H, 3] -> out0 [W/8, H/8, 32] mean)
/// - `vae/vae_decoder.ncnn.{param,bin}` (in0 [W/8, H/8, 32] -> out0 [W, H, 3])
pub fn convert_vae(st: &SafeTensorsFile, out_dir: &Path) -> Result<(), String> {
    let vae_dir = out_dir.join("vae");
    fs::create_dir_all(&vae_dir).map_err(|e| format!("create dir {}: {e}", vae_dir.display()))?;

    // 1. Write vae_bn.bin
    {
        let (_, mean) = st.read_f32("bn.running_mean")?;
        let (_, var) = st.read_f32("bn.running_var")?;
        assert_eq!(mean.len(), 128, "unexpected bn.running_mean len");
        assert_eq!(var.len(), 128, "unexpected bn.running_var len");
        let bn_path = vae_dir.join("vae_bn.bin");
        let f = File::create(&bn_path).map_err(|e| format!("create {}: {e}", bn_path.display()))?;
        let mut w = BufWriter::new(f);
        for &v in mean.iter().chain(var.iter()) {
            w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
        println!("  [OK] {}", bn_path.display());
    }

    // 2. VAE Encoder
    {
        let bin_path = vae_dir.join("vae_encoder.ncnn.bin");
        let param_path = vae_dir.join("vae_encoder.ncnn.param");
        let mut g = NcnnGraph::create(&bin_path)?;
        g.add_input("in0_layer", "in0");

        let (_, cin_w) = st.read_f32("encoder.conv_in.weight")?;
        let (_, cin_b) = st.read_f32("encoder.conv_in.bias")?;
        g.add_conv2d("enc_conv_in", "in0", "enc_h0", 128, 3, 1, 1, &cin_w, &cin_b, false)?;

        let down_stages: [(usize, usize, usize, bool); 4] = [
            (0, 128, 128, true),
            (1, 128, 256, true),
            (2, 256, 512, true),
            (3, 512, 512, false),
        ];

        let mut cur = "enc_h0".to_string();
        for (stage_idx, in_c, out_c, has_down) in down_stages {
            let mut c = in_c;
            for blk in 0..2 {
                let next = format!("enc_d{stage_idx}_r{blk}_out");
                emit_resnet_block(
                    &mut g,
                    st,
                    &format!("encoder.down_blocks.{stage_idx}.resnets.{blk}"),
                    &format!("enc_d{stage_idx}_r{blk}"),
                    &cur,
                    c,
                    out_c,
                    &next,
                )?;
                cur = next;
                c = out_c;
            }
            if has_down {
                // Diffusers Downsample2D(padding=0): asymmetric zero pad (left=0, right=1, top=0, bottom=1) + stride 2 conv
                let pad_out = format!("enc_d{stage_idx}_pad");
                g.add_layer("Padding", &format!("enc_d{stage_idx}_pad_l"), &[&cur], &[&pad_out], "0=0 1=1 2=0 3=1 4=0 5=0.0");
                let (_, dw) = st.read_f32(&format!("encoder.down_blocks.{stage_idx}.downsamplers.0.conv.weight"))?;
                let (_, db) = st.read_f32(&format!("encoder.down_blocks.{stage_idx}.downsamplers.0.conv.bias"))?;
                let ds_out = format!("enc_d{stage_idx}_ds");
                g.add_conv2d(&format!("enc_d{stage_idx}_ds_c"), &pad_out, &ds_out, out_c, 3, 2, 0, &dw, &db, false)?;
                cur = ds_out;
            }
        }

        emit_resnet_block(&mut g, st, "encoder.mid_block.resnets.0", "enc_mid_r0", &cur, 512, 512, "enc_mid_r0_out")?;
        emit_mid_attention(&mut g, st, "encoder.mid_block.attentions.0", "enc_mid_attn", "enc_mid_r0_out", "enc_mid_attn_out")?;
        emit_resnet_block(&mut g, st, "encoder.mid_block.resnets.1", "enc_mid_r1", "enc_mid_attn_out", 512, 512, "enc_mid_r1_out")?;

        let (_, no_w) = st.read_f32("encoder.conv_norm_out.weight")?;
        let (_, no_b) = st.read_f32("encoder.conv_norm_out.bias")?;
        g.add_groupnorm("enc_norm_out", "enc_mid_r1_out", "enc_n_out", GN_GROUPS, 512, GN_EPS, &no_w, &no_b)?;
        g.add_layer("Swish", "enc_silu_out", &["enc_n_out"], &["enc_s_out"], "");

        let (_, co_w) = st.read_f32("encoder.conv_out.weight")?;
        let (_, co_b) = st.read_f32("encoder.conv_out.bias")?;
        g.add_conv2d("enc_conv_out", "enc_s_out", "enc_c_out", 64, 3, 1, 1, &co_w, &co_b, false)?;

        let (_, qc_w) = st.read_f32("quant_conv.weight")?;
        let (_, qc_b) = st.read_f32("quant_conv.bias")?;
        g.add_conv2d("quant_conv", "enc_c_out", "enc_qc_out", 64, 1, 1, 0, &qc_w, &qc_b, false)?;

        // Take first 32 channels (latent_dist.mode() == mean)
        g.add_layer("Crop", "enc_mean_crop", &["enc_qc_out"], &["out0"], "0=0 1=0 2=0 3=-233 4=-233 5=32");

        g.finish(&param_path)?;
        println!("  [OK] {}", param_path.display());
    }

    // 3. VAE Decoder
    {
        let bin_path = vae_dir.join("vae_decoder.ncnn.bin");
        let param_path = vae_dir.join("vae_decoder.ncnn.param");
        let mut g = NcnnGraph::create(&bin_path)?;
        g.add_input("in0_layer", "in0");

        let (_, pqc_w) = st.read_f32("post_quant_conv.weight")?;
        let (_, pqc_b) = st.read_f32("post_quant_conv.bias")?;
        g.add_conv2d("post_quant_conv", "in0", "dec_pqc", 32, 1, 1, 0, &pqc_w, &pqc_b, false)?;

        let (_, cin_w) = st.read_f32("decoder.conv_in.weight")?;
        let (_, cin_b) = st.read_f32("decoder.conv_in.bias")?;
        g.add_conv2d("dec_conv_in", "dec_pqc", "dec_h0", 512, 3, 1, 1, &cin_w, &cin_b, false)?;

        emit_resnet_block(&mut g, st, "decoder.mid_block.resnets.0", "dec_mid_r0", "dec_h0", 512, 512, "dec_mid_r0_out")?;
        emit_mid_attention(&mut g, st, "decoder.mid_block.attentions.0", "dec_mid_attn", "dec_mid_r0_out", "dec_mid_attn_out")?;
        emit_resnet_block(&mut g, st, "decoder.mid_block.resnets.1", "dec_mid_r1", "dec_mid_attn_out", 512, 512, "dec_mid_r1_out")?;

        let up_stages: [(usize, usize, usize, bool); 4] = [
            (0, 512, 512, true),
            (1, 512, 512, true),
            (2, 512, 256, true),
            (3, 256, 128, false),
        ];

        let mut cur = "dec_mid_r1_out".to_string();
        for (stage_idx, in_c, out_c, has_up) in up_stages {
            let mut c = in_c;
            for blk in 0..3 {
                let next = format!("dec_u{stage_idx}_r{blk}_out");
                emit_resnet_block(
                    &mut g,
                    st,
                    &format!("decoder.up_blocks.{stage_idx}.resnets.{blk}"),
                    &format!("dec_u{stage_idx}_r{blk}"),
                    &cur,
                    c,
                    out_c,
                    &next,
                )?;
                cur = next;
                c = out_c;
            }
            if has_up {
                let up_interp = format!("dec_u{stage_idx}_interp");
                g.add_layer("Interp", &format!("dec_u{stage_idx}_up_i"), &[&cur], &[&up_interp], "0=1 1=2.0 2=2.0");
                let (_, uw) = st.read_f32(&format!("decoder.up_blocks.{stage_idx}.upsamplers.0.conv.weight"))?;
                let (_, ub) = st.read_f32(&format!("decoder.up_blocks.{stage_idx}.upsamplers.0.conv.bias"))?;
                let up_conv = format!("dec_u{stage_idx}_conv");
                g.add_conv2d(&format!("dec_u{stage_idx}_up_c"), &up_interp, &up_conv, out_c, 3, 1, 1, &uw, &ub, false)?;
                cur = up_conv;
            }
        }

        let (_, no_w) = st.read_f32("decoder.conv_norm_out.weight")?;
        let (_, no_b) = st.read_f32("decoder.conv_norm_out.bias")?;
        g.add_groupnorm("dec_norm_out", &cur, "dec_n_out", GN_GROUPS, 128, GN_EPS, &no_w, &no_b)?;
        g.add_layer("Swish", "dec_silu_out", &["dec_n_out"], &["dec_s_out"], "");

        let (_, co_w) = st.read_f32("decoder.conv_out.weight")?;
        let (_, co_b) = st.read_f32("decoder.conv_out.bias")?;
        g.add_conv2d("dec_conv_out", "dec_s_out", "out0", 3, 3, 1, 1, &co_w, &co_b, false)?;

        g.finish(&param_path)?;
        println!("  [OK] {}", param_path.display());
    }

    Ok(())
}
