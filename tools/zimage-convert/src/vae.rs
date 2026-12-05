use crate::ncnn_writer::NcnnGraph;
use crate::safetensors::SafeTensorsFile;
use std::path::Path;

const GN_GROUPS: usize = 32;
const GN_EPS: f32 = 1e-6;

/// Emit a VAE ResnetBlock:
/// h = conv2(silu(norm2(conv1(silu(norm1(x))))))
/// out = (nin_shortcut(x) if in_c != out_c else x) + h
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

    // norm1 -> silu -> conv1
    let (_, n1_w) = st.read_f32(&format!("{key_prefix}.norm1.weight"))?;
    let (_, n1_b) = st.read_f32(&format!("{key_prefix}.norm1.bias"))?;
    let n1_out = format!("{tag}_n1");
    g.add_groupnorm(&format!("{tag}_gn1"), &sp[1], &n1_out, GN_GROUPS, in_c, GN_EPS, &n1_w, &n1_b)?;
    let s1_out = format!("{tag}_s1");
    g.add_layer("Swish", &format!("{tag}_silu1"), &[&n1_out], &[&s1_out], "");

    let (_, c1_w) = st.read_f32(&format!("{key_prefix}.conv1.weight"))?;
    let (_, c1_b) = st.read_f32(&format!("{key_prefix}.conv1.bias"))?;
    let c1_out = format!("{tag}_c1");
    g.add_conv2d(&format!("{tag}_conv1"), &s1_out, &c1_out, out_c, 3, 1, &c1_w, &c1_b, false)?;

    // norm2 -> silu -> conv2
    let (_, n2_w) = st.read_f32(&format!("{key_prefix}.norm2.weight"))?;
    let (_, n2_b) = st.read_f32(&format!("{key_prefix}.norm2.bias"))?;
    let n2_out = format!("{tag}_n2");
    g.add_groupnorm(&format!("{tag}_gn2"), &c1_out, &n2_out, GN_GROUPS, out_c, GN_EPS, &n2_w, &n2_b)?;
    let s2_out = format!("{tag}_s2");
    g.add_layer("Swish", &format!("{tag}_silu2"), &[&n2_out], &[&s2_out], "");

    let (_, c2_w) = st.read_f32(&format!("{key_prefix}.conv2.weight"))?;
    let (_, c2_b) = st.read_f32(&format!("{key_prefix}.conv2.bias"))?;
    let c2_out = format!("{tag}_c2");
    g.add_conv2d(&format!("{tag}_conv2"), &s2_out, &c2_out, out_c, 3, 1, &c2_w, &c2_b, false)?;

    // Residual shortcut
    let res_blob = if in_c != out_c {
        let (_, sc_w) = st.read_f32(&format!("{key_prefix}.nin_shortcut.weight"))?;
        let (_, sc_b) = st.read_f32(&format!("{key_prefix}.nin_shortcut.bias"))?;
        let sc_out = format!("{tag}_sc");
        g.add_conv2d(&format!("{tag}_nin"), &sp[0], &sc_out, out_c, 1, 0, &sc_w, &sc_b, false)?;
        sc_out
    } else {
        sp[0].clone()
    };

    g.add_layer("BinaryOp", &format!("{tag}_add"), &[&res_blob, &c2_out], &[out_blob], "0=0");
    Ok(())
}

/// Convert FLUX.1 / Z-Image 16-channel VAE decoder (ae.safetensors) to z_image_turbo_vae.ncnn.{param,bin}.
/// Input:  in0 [W/8, H/8, 16] (already unscaled in C++ by x / 0.3611 + 0.1159)
/// Output: out0 [W, H, 3] in [-1, 1]
/// Note:   mid.attn_1.proj_out output blob MUST be named "19" for VAEDecoder::process_tiled().
pub fn convert_vae(st: &SafeTensorsFile, out_dir: &Path) -> Result<(), String> {
    let mut g = NcnnGraph::create(out_dir.join("z_image_turbo_vae.ncnn.bin"))?;
    g.add_input("in0_layer", "in0");

    // decoder.conv_in: 16 -> 512, 3x3, pad=1
    let (_, cin_w) = st.read_f32("decoder.conv_in.weight")?;
    let (_, cin_b) = st.read_f32("decoder.conv_in.bias")?;
    g.add_conv2d("conv_in", "in0", "h_in", 512, 3, 1, &cin_w, &cin_b, false)?;

    // decoder.mid.block_1: 512 -> 512
    emit_resnet_block(&mut g, st, "decoder.mid.block_1", "mid_b1", "h_in", 512, 512, "mid_b1_out")?;

    // decoder.mid.attn_1 (single-head self-attention at 512ch)
    // Split mid_b1_out into [residual, attn_input, shape_ref]
    let attn_sp = g.add_split("mid_attn_sp", "mid_b1_out", 3);
    let (_, an_w) = st.read_f32("decoder.mid.attn_1.norm.weight")?;
    let (_, an_b) = st.read_f32("decoder.mid.attn_1.norm.bias")?;
    g.add_groupnorm("mid_attn_gn", &attn_sp[1], "mid_attn_n", GN_GROUPS, 512, GN_EPS, &an_w, &an_b)?;

    let qkv_sp = g.add_split("mid_qkv_sp", "mid_attn_n", 3);

    for (idx, (ch_name, key_ch)) in [("q", "q"), ("k", "k"), ("v", "v")].iter().enumerate() {
        let (_, w) = st.read_f32(&format!("decoder.mid.attn_1.{key_ch}.weight"))?;
        let (_, b) = st.read_f32(&format!("decoder.mid.attn_1.{key_ch}.bias"))?;
        let c_out = format!("mid_{ch_name}_c");
        g.add_conv2d(&format!("mid_{ch_name}_conv"), &qkv_sp[idx], &c_out, 512, 1, 0, &w, &b, false)?;
        // [w=W, h=H, c=512] -> Reshape [w=H*W, h=512] -> Permute(1) [w=512, h=H*W] -> Reshape [w=512, h=H*W, c=1]
        let r1 = format!("mid_{ch_name}_r1");
        g.add_layer("Reshape", &format!("mid_{ch_name}_rs1"), &[&c_out], &[&r1], "0=-1 1=512");
        let pm = format!("mid_{ch_name}_pm");
        g.add_layer("Permute", &format!("mid_{ch_name}_pm_l"), &[&r1], &[&pm], "0=1");
        let r2 = format!("mid_{ch_name}_r2");
        g.add_layer("Reshape", &format!("mid_{ch_name}_rs2"), &[&pm], &[&r2], "0=512 1=-1 2=1");
    }

    // SDPA: [w=512, h=H*W, c=1] -> [w=512, h=H*W, c=1]
    g.add_layer("SDPA", "mid_sdpa", &["mid_q_r2", "mid_k_r2", "mid_v_r2"], &["mid_sdpa_out"], "5=0");
    // Back to [w=W, h=H, c=512] using reference blob attn_sp[2]
    g.add_layer("Reshape", "mid_a_rs1", &["mid_sdpa_out"], &["mid_a_2d"], "0=512 1=-1");
    g.add_layer("Permute", "mid_a_pm", &["mid_a_2d"], &["mid_a_2dt"], "0=1");
    g.add_layer("Reshape", "mid_a_rs2", &["mid_a_2dt", &attn_sp[2]], &["mid_a_3d"], "6=\"1w,1h,512\"");

    // proj_out: 1x1 conv -> MUST be named "19" for VAEDecoder::process_tiled!
    let (_, po_w) = st.read_f32("decoder.mid.attn_1.proj_out.weight")?;
    let (_, po_b) = st.read_f32("decoder.mid.attn_1.proj_out.bias")?;
    g.add_conv2d("mid_attn_proj", "mid_a_3d", "19", 512, 1, 0, &po_w, &po_b, false)?;

    // Residual add
    g.add_layer("BinaryOp", "mid_attn_add", &[&attn_sp[0], "19"], &["mid_attn_out"], "0=0");

    // decoder.mid.block_2: 512 -> 512
    emit_resnet_block(&mut g, st, "decoder.mid.block_2", "mid_b2", "mid_attn_out", 512, 512, "mid_b2_out")?;

    // Upsampling stages: up.3 -> up.2 -> up.1 -> up.0
    let stages: [(usize, usize, usize, bool); 4] = [
        (3, 512, 512, true),
        (2, 512, 512, true),
        (1, 512, 256, true),
        (0, 256, 128, false),
    ];

    let mut cur = "mid_b2_out".to_string();
    for (stage_idx, in_c, out_c, has_upsample) in stages {
        let mut c = in_c;
        for blk in 0..3 {
            let next = format!("up{stage_idx}_b{blk}_out");
            emit_resnet_block(
                &mut g,
                st,
                &format!("decoder.up.{stage_idx}.block.{blk}"),
                &format!("up{stage_idx}_b{blk}"),
                &cur,
                c,
                out_c,
                &next,
            )?;
            cur = next;
            c = out_c;
        }
        if has_upsample {
            let up_interp = format!("up{stage_idx}_interp");
            // Interp: resize_type=1 (nearest), height_scale=2.0, width_scale=2.0
            g.add_layer("Interp", &format!("up{stage_idx}_up_i"), &[&cur], &[&up_interp], "0=1 1=2.0 2=2.0");
            let (_, uw) = st.read_f32(&format!("decoder.up.{stage_idx}.upsample.conv.weight"))?;
            let (_, ub) = st.read_f32(&format!("decoder.up.{stage_idx}.upsample.conv.bias"))?;
            let up_conv = format!("up{stage_idx}_conv");
            g.add_conv2d(&format!("up{stage_idx}_up_c"), &up_interp, &up_conv, out_c, 3, 1, &uw, &ub, false)?;
            cur = up_conv;
        }
    }

    // decoder.norm_out -> Swish -> decoder.conv_out
    let (_, no_w) = st.read_f32("decoder.norm_out.weight")?;
    let (_, no_b) = st.read_f32("decoder.norm_out.bias")?;
    g.add_groupnorm("norm_out", &cur, "h_norm_out", GN_GROUPS, 128, GN_EPS, &no_w, &no_b)?;
    g.add_layer("Swish", "silu_out", &["h_norm_out"], &["h_silu_out"], "");

    let (_, co_w) = st.read_f32("decoder.conv_out.weight")?;
    let (_, co_b) = st.read_f32("decoder.conv_out.bias")?;
    g.add_conv2d("conv_out", "h_silu_out", "out0", 3, 3, 1, &co_w, &co_b, false)?;

    g.finish(out_dir.join("z_image_turbo_vae.ncnn.param"))?;
    println!("  [OK] z_image_turbo_vae");
    Ok(())
}
