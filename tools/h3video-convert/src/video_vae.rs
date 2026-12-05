use crate::ncnn_writer::{NcnnGraph, QuantMode};
use crate::safetensors::SafeTensorsFile;
use std::fs;
use std::path::Path;

#[allow(clippy::too_many_arguments)]
fn emit_vae_linear(
    g: &mut NcnnGraph,
    name: &str,
    input: &str,
    output: &str,
    out_dim: usize,
    in_dim: usize,
    weight: &[f32],
    bias: &[f32],
    quant: Option<QuantMode>,
) -> Result<(), String> {
    if let Some(q) = quant {
        let mm = format!("{name}_mm");
        let b1 = format!("{name}_b1");
        let b2 = format!("{name}_b2");
        g.add_linear_no_bias(name, input, &mm, out_dim, in_dim, weight, q)?;
        g.add_memory_data_1d(&format!("{name}_bias"), &b1, bias)?;
        g.add_layer("Reshape", &format!("{name}_breshape"), &[&b1], &[&b2], &format!("0={out_dim} 1=1"));
        g.add_layer("BinaryOp", &format!("{name}_badd"), &[&mm, &b2], &[output], "0=0");
        Ok(())
    } else {
        g.add_gemm(name, input, output, out_dim, in_dim, weight, Some(bias), false)
    }
}

const DEC_LAYERS: usize = 36;
const DEC_DIM: usize = 2048;
const DEC_HEADS: usize = 32;
const DEC_HEAD_DIM: usize = 64;
const DEC_MLP_DIM: usize = 8192;

fn deinterleave_qkv_weight(w: &[f32], heads: usize, head_dim: usize, in_dim: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let dim = heads * head_dim;
    assert_eq!(w.len(), 3 * dim * in_dim);
    let mut wq = vec![0.0f32; dim * in_dim];
    let mut wk = vec![0.0f32; dim * in_dim];
    let mut wv = vec![0.0f32; dim * in_dim];
    for h in 0..heads {
        for d in 0..head_dim {
            let dst_row = h * head_dim + d;
            let src_q = (h * 3 + 0) * head_dim + d;
            let src_k = (h * 3 + 1) * head_dim + d;
            let src_v = (h * 3 + 2) * head_dim + d;
            wq[dst_row * in_dim..(dst_row + 1) * in_dim]
                .copy_from_slice(&w[src_q * in_dim..(src_q + 1) * in_dim]);
            wk[dst_row * in_dim..(dst_row + 1) * in_dim]
                .copy_from_slice(&w[src_k * in_dim..(src_k + 1) * in_dim]);
            wv[dst_row * in_dim..(dst_row + 1) * in_dim]
                .copy_from_slice(&w[src_v * in_dim..(src_v + 1) * in_dim]);
        }
    }
    (wq, wk, wv)
}

fn deinterleave_qkv_bias(b: &[f32], heads: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let dim = heads * head_dim;
    assert_eq!(b.len(), 3 * dim);
    let mut bq = vec![0.0f32; dim];
    let mut bk = vec![0.0f32; dim];
    let mut bv = vec![0.0f32; dim];
    for h in 0..heads {
        for d in 0..head_dim {
            let dst = h * head_dim + d;
            bq[dst] = b[(h * 3 + 0) * head_dim + d];
            bk[dst] = b[(h * 3 + 1) * head_dim + d];
            bv[dst] = b[(h * 3 + 2) * head_dim + d];
        }
    }
    (bq, bk, bv)
}

fn swap_swiglu_weight(w: &[f32], hidden: usize, in_dim: usize) -> Vec<f32> {
    let half = hidden * in_dim;
    assert_eq!(w.len(), 2 * half);
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[half..]);
    out.extend_from_slice(&w[..half]);
    out
}

fn swap_swiglu_bias(b: &[f32], hidden: usize) -> Vec<f32> {
    assert_eq!(b.len(), 2 * hidden);
    let mut out = Vec::with_capacity(b.len());
    out.extend_from_slice(&b[hidden..]);
    out.extend_from_slice(&b[..hidden]);
    out
}

fn last_temporal_tap(w: &[f32], shape: &[usize]) -> Vec<f32> {
    assert_eq!(shape.len(), 5, "expected 5D conv3d weight");
    let (out_c, in_c, kt, kh, kw) = (shape[0], shape[1], shape[2], shape[3], shape[4]);
    let spatial = kh * kw;
    let mut out = Vec::with_capacity(out_c * in_c * spatial);
    let last_t = kt - 1;
    for o in 0..out_c {
        for i in 0..in_c {
            let base = ((o * in_c + i) * kt + last_t) * spatial;
            out.extend_from_slice(&w[base..base + spatial]);
        }
    }
    out
}

fn convert_video_decoder(st: &SafeTensorsFile, vae_dir: &Path, vae_quant: Option<QuantMode>) -> Result<(), String> {
    let mut g = NcnnGraph::create(vae_dir.join("decoder.ncnn.bin"))?;

    g.add_input("in0", "in0");
    let in0_splits = g.add_split("graph_split_0", "in0", 2);
    g.add_input("in1", "in1");
    let cos_splits = g.add_split("graph_split_2", "in1", DEC_LAYERS);
    g.add_input("in2", "in2");
    let sin_splits = g.add_split("graph_split_38", "in2", DEC_LAYERS);

    g.add_layer("Split", "s0_splitncnn_0", &[&in0_splits[0]], &["s0_1", "s0_2"], "");
    {
        let (_, w) = st.read_f32("post_quant_conv.weight")?;
        let (_, b) = st.read_f32("post_quant_conv.bias")?;
        g.add_gemm("s0_gemm_0", "s0_1", "s0_4", 24, 24, &w, Some(&b), false)?;
    }
    g.add_layer("Split", "s0_splitncnn_1", &["s0_4"], &["s0_6", "s0_7"], "");
    {
        let (_, w) = st.read_f32("decoder.x_embedder.weight")?;
        let (_, b) = st.read_f32("decoder.x_embedder.bias")?;
        g.add_gemm("s0_gemm_1", "s0_6", "projected", DEC_DIM, 24, &w, Some(&b), false)?;
    }

    // 4 register_tokens + 1 zero suffix row (ComfyUI vae.py L414)
    {
        let (_, regs) = st.read_f32("decoder.register_tokens")?;
        assert_eq!(regs.len(), 4 * DEC_DIM);
        let mut suffix = Vec::with_capacity(5 * DEC_DIM);
        suffix.extend_from_slice(&regs);
        suffix.resize(5 * DEC_DIM, 0.0f32);
        g.add_memory_data_2d("s1_registers", "registers", DEC_DIM, 5, &suffix)?;
    }
    g.add_layer("Concat", "register_rows", &["projected", "registers"], &["hidden0"], "0=0");

    for i in 0..DEC_LAYERS {
        let s = format!("s{}", i + 2);
        let p = format!("decoder.transformer_blocks.{i}");
        let h_in = format!("hidden{i}");
        let h_out = format!("hidden{}", i + 1);

        g.add_layer("Split", &format!("{s}_splitncnn_0"), &[&h_in], &[&format!("{s}_1"), &format!("{s}_2")], "");
        g.add_layer("Split", &format!("{s}_splitncnn_1"), &[&cos_splits[i]], &[&format!("{s}_4"), &format!("{s}_5")], "");
        g.add_layer("Split", &format!("{s}_splitncnn_2"), &[&sin_splits[i]], &[&format!("{s}_7"), &format!("{s}_8")], "");

        let (_, sc2) = st.read_f32(&format!("{p}.scale2"))?;
        let (_, sc1) = st.read_f32(&format!("{p}.scale1"))?;
        g.add_memory_data_1d(&format!("{s}_scale2"), &format!("{s}_9"), &sc2)?;
        g.add_memory_data_1d(&format!("{s}_scale1"), &format!("{s}_10"), &sc1)?;

        let (_, n1) = st.read_f32(&format!("{p}.norm1.weight"))?;
        g.add_rmsnorm(&format!("{s}_rmsn_6"), &format!("{s}_2"), &format!("{s}_11"), DEC_DIM, 1e-5, &n1)?;
        g.add_layer("Split", &format!("{s}_splitncnn_3"), &[&format!("{s}_11")], &[&format!("{s}_12"), &format!("{s}_13"), &format!("{s}_14")], "");

        let (_, qkv_w) = st.read_f32(&format!("{p}.attn.to_qkv.weight"))?;
        let (_, qkv_b) = st.read_f32(&format!("{p}.attn.to_qkv.bias"))?;
        let (wq, wk, wv) = deinterleave_qkv_weight(&qkv_w, DEC_HEADS, DEC_HEAD_DIM, DEC_DIM);
        let (bq, bk, bv) = deinterleave_qkv_bias(&qkv_b, DEC_HEADS, DEC_HEAD_DIM);

        // Q (non-affine RMSNorm 2=0)
        emit_vae_linear(&mut g, &format!("{s}_gemm_0"), &format!("{s}_14"), &format!("{s}_15"), DEC_DIM, DEC_DIM, &wq, &bq, vae_quant)?;
        g.add_layer("Reshape", &format!("{s}_reshape_11"), &[&format!("{s}_15")], &[&format!("{s}_16")], "6=\"64,32,0h\"");
        g.add_layer("RMSNorm", &format!("{s}_rmsn_7"), &[&format!("{s}_16")], &[&format!("{s}_17")], "0=64 1=1.000000e-5 2=0");
        g.add_layer("Permute", &format!("{s}_transpose_15"), &[&format!("{s}_17")], &[&format!("{s}_18")], "0=2");

        // K (non-affine RMSNorm 2=0)
        emit_vae_linear(&mut g, &format!("{s}_gemm_1"), &format!("{s}_13"), &format!("{s}_19"), DEC_DIM, DEC_DIM, &wk, &bk, vae_quant)?;
        g.add_layer("Reshape", &format!("{s}_reshape_12"), &[&format!("{s}_19")], &[&format!("{s}_20")], "6=\"64,32,0h\"");
        g.add_layer("RMSNorm", &format!("{s}_rmsn_8"), &[&format!("{s}_20")], &[&format!("{s}_21")], "0=64 1=1.000000e-5 2=0");
        g.add_layer("Permute", &format!("{s}_transpose_16"), &[&format!("{s}_21")], &[&format!("{s}_22")], "0=2");

        // V
        emit_vae_linear(&mut g, &format!("{s}_gemm_2"), &format!("{s}_12"), &format!("{s}_23"), DEC_DIM, DEC_DIM, &wv, &bv, vae_quant)?;
        g.add_layer("Reshape", &format!("{s}_reshape_13"), &[&format!("{s}_23")], &[&format!("{s}_24")], "6=\"64,32,0h\"");
        g.add_layer("Permute", &format!("{s}_transpose_17"), &[&format!("{s}_24")], &[&format!("{s}_25")], "0=2");

        // Partial RoPE (48 of 64 dims, split-half 0=0)
        g.add_layer("Slice", &format!("{s}_tensor_split_0"), &[&format!("{s}_18")], &[&format!("{s}_26"), &format!("{s}_27")], "-23300=2,48,-233 1=2");
        g.add_layer("RotaryEmbed", &format!("{s}_rope_0"), &[&format!("{s}_26"), &format!("{s}_5"), &format!("{s}_8")], &[&format!("{s}_28")], "0=0");
        g.add_layer("Concat", &format!("{s}_cat_0"), &[&format!("{s}_28"), &format!("{s}_27")], &[&format!("{s}_29")], "0=2");

        g.add_layer("Slice", &format!("{s}_tensor_split_1"), &[&format!("{s}_22")], &[&format!("{s}_30"), &format!("{s}_31")], "-23300=2,48,-233 1=2");
        g.add_layer("RotaryEmbed", &format!("{s}_rope_1"), &[&format!("{s}_30"), &format!("{s}_4"), &format!("{s}_7")], &[&format!("{s}_32")], "0=0");
        g.add_layer("Concat", &format!("{s}_cat_1"), &[&format!("{s}_32"), &format!("{s}_31")], &[&format!("{s}_33")], "0=2");

        // SDPA + to_out
        g.add_layer("SDPA", &format!("{s}_sdpa_19"), &[&format!("{s}_29"), &format!("{s}_33"), &format!("{s}_25")], &[&format!("{s}_34")], "5=0");
        g.add_layer("Permute", &format!("{s}_transpose_18"), &[&format!("{s}_34")], &[&format!("{s}_35")], "0=2");
        g.add_layer("Reshape", &format!("{s}_reshape_14"), &[&format!("{s}_35")], &[&format!("{s}_36")], "6=\"2048,0c\"");
        let (_, wo) = st.read_f32(&format!("{p}.attn.to_out.weight"))?;
        let (_, bo) = st.read_f32(&format!("{p}.attn.to_out.bias"))?;
        emit_vae_linear(&mut g, &format!("{s}_gemm_3"), &format!("{s}_36"), &format!("{s}_37"), DEC_DIM, DEC_DIM, &wo, &bo, vae_quant)?;

        g.add_layer("Reshape", &format!("{s}_mul_0_ncnnreshape0"), &[&format!("{s}_10")], &[&format!("{s}_38")], "0=2048 1=1");
        g.add_layer("BinaryOp", &format!("{s}_mul_0"), &[&format!("{s}_37"), &format!("{s}_38")], &[&format!("{s}_39")], "0=2");
        g.add_layer("BinaryOp", &format!("{s}_add_1"), &[&format!("{s}_1"), &format!("{s}_39")], &[&format!("{s}_40")], "0=0");

        // FFN
        g.add_layer("Split", &format!("{s}_splitncnn_4"), &[&format!("{s}_40")], &[&format!("{s}_41"), &format!("{s}_42")], "");
        let (_, n2) = st.read_f32(&format!("{p}.norm2.weight"))?;
        g.add_rmsnorm(&format!("{s}_rmsn_9"), &format!("{s}_42"), &format!("{s}_43"), DEC_DIM, 1e-5, &n2)?;
        let (_, w1_raw) = st.read_f32(&format!("{p}.ff.w1.weight"))?;
        let (_, b1_raw) = st.read_f32(&format!("{p}.ff.w1.bias"))?;
        let w1 = swap_swiglu_weight(&w1_raw, DEC_MLP_DIM, DEC_DIM);
        let b1 = swap_swiglu_bias(&b1_raw, DEC_MLP_DIM);
        emit_vae_linear(&mut g, &format!("{s}_gemm_4"), &format!("{s}_43"), &format!("{s}_44"), 2 * DEC_MLP_DIM, DEC_DIM, &w1, &b1, vae_quant)?;
        g.add_layer("Slice", &format!("{s}_chunk_0"), &[&format!("{s}_44")], &[&format!("{s}_45"), &format!("{s}_46")], "-23300=2,-233,-233 1=1");
        g.add_layer("Swish", &format!("{s}_silu_10"), &[&format!("{s}_46")], &[&format!("{s}_47")], "");
        g.add_layer("BinaryOp", &format!("{s}_mul_2"), &[&format!("{s}_45"), &format!("{s}_47")], &[&format!("{s}_48")], "0=2");
        let (_, w2) = st.read_f32(&format!("{p}.ff.w2.weight"))?;
        let (_, b2) = st.read_f32(&format!("{p}.ff.w2.bias"))?;
        emit_vae_linear(&mut g, &format!("{s}_gemm_5"), &format!("{s}_48"), &format!("{s}_49"), DEC_DIM, DEC_MLP_DIM, &w2, &b2, vae_quant)?;
        g.add_layer("Reshape", &format!("{s}_mul_3_ncnnreshape0"), &[&format!("{s}_9")], &[&format!("{s}_50")], "0=2048 1=1");
        g.add_layer("BinaryOp", &format!("{s}_mul_3"), &[&format!("{s}_49"), &format!("{s}_50")], &[&format!("{s}_51")], "0=2");
        g.add_layer("BinaryOp", &format!("{s}_add_4"), &[&format!("{s}_41"), &format!("{s}_51")], &[&h_out], "0=0");
    }

    let (_, no_w) = st.read_f32("decoder.norm_out.weight")?;
    let (_, no_b) = st.read_f32("decoder.norm_out.bias")?;
    g.add_layernorm("s38_ln_1", &format!("hidden{DEC_LAYERS}"), "s38_1", DEC_DIM, 1e-5, &no_w, &no_b)?;
    let (_, po_w) = st.read_f32("decoder.proj_out.weight")?;
    let (_, po_b) = st.read_f32("decoder.proj_out.bias")?;
    g.add_gemm("s38_gemm_0", "s38_1", "decoded", 3072, DEC_DIM, &po_w, Some(&po_b), false)?;
    g.add_layer("Crop", "latent_rows", &["decoded", &in0_splits[1]], &["out0"], "19=\"0\" 20=\"1h\" 21=\"0\"");

    g.finish(vae_dir.join("decoder.ncnn.param"))?;
    println!("  wrote vae/decoder.ncnn.{{param,bin}}");
    Ok(())
}

fn convert_video_encoder(st: &SafeTensorsFile, vae_dir: &Path, temporal: bool) -> Result<(), String> {
    let fname = if temporal { "encoder_temporal" } else { "encoder_spatial" };
    let mut g = NcnnGraph::create(vae_dir.join(format!("{fname}.ncnn.bin")))?;

    let mut id_counter = 0usize;
    let mut next_blob = || {
        id_counter += 1;
        format!("b{id_counter}")
    };
    let mut gn_idx = 0usize;
    let mut conv_idx = 0usize;
    let mut pad_idx = 0usize;
    let mut add_idx = 0usize;
    let mut split_idx = 0usize;
    let mut silu_idx = 0usize;

    let emit_gn = |g: &mut NcnnGraph, input: &str, ch: usize, key: &str, gn_idx: &mut usize, next_blob: &mut dyn FnMut() -> String| -> Result<String, String> {
        let (_, gw) = st.read_f32(&format!("{key}.weight"))?;
        let (_, gb) = st.read_f32(&format!("{key}.bias"))?;
        let gi = *gn_idx;
        *gn_idx += 1;
        let out = next_blob();
        if temporal {
            let f_blob = format!("gn_{gi}_frames");
            let n_blob = format!("gn_{gi}_normalized");
            g.add_layer("Reshape", &format!("gn_{gi}_to_batch"), &[input], &[&f_blob], "13=1 6=\"0w,0h,0d,0c\"");
            g.add_groupnorm(&format!("gn_{gi}"), &f_blob, &n_blob, 32, ch, 1e-6, &gw, &gb)?;
            g.add_layer("Reshape", &format!("gn_{gi}_to_time"), &[&n_blob], &[&out], "12=1 6=\"0w,0h,0n,0c\"");
        } else {
            g.add_groupnorm(&format!("gn_{gi}"), input, &out, 32, ch, 1e-6, &gw, &gb)?;
        }
        Ok(out)
    };

    let emit_conv3d = |g: &mut NcnnGraph, input: &str, key: &str, spatial_pad: (usize, usize, usize, usize), sw: usize, sd: usize, conv_idx: &mut usize, pad_idx: &mut usize, next_blob: &mut dyn FnMut() -> String| -> Result<String, String> {
        let (shape, w_full) = st.read_f32(&format!("{key}.weight"))?;
        let (_, b) = st.read_f32(&format!("{key}.bias"))?;
        let (out_c, _in_c, kt, kh, kw) = (shape[0], shape[1], shape[2], shape[3], shape[4]);

        let mut cur = input.to_string();
        if spatial_pad != (0, 0, 0, 0) {
            let p_out = next_blob();
            let pi = *pad_idx;
            *pad_idx += 1;
            g.add_layer(
                "Padding",
                &format!("pad_s_{pi}"),
                &[&cur],
                &[&p_out],
                &format!("0={} 1={} 2={} 3={} 4=2 5=0 6=0 7=0 8=0", spatial_pad.0, spatial_pad.1, spatial_pad.2, spatial_pad.3),
            );
            cur = p_out;
        }
        if temporal && kt > 1 {
            let p_out = next_blob();
            let pi = *pad_idx;
            *pad_idx += 1;
            let front_pad = kt - 1;
            g.add_layer(
                "Padding",
                &format!("pad_t_{pi}"),
                &[&cur],
                &[&p_out],
                &format!("0=0 1=0 2=0 3=0 4=0 5=0.0 6=0 7={front_pad} 8=0"),
            );
            cur = p_out;
        }

        let (kd, w_data) = if temporal {
            (kt, w_full)
        } else if kt == 1 {
            (1, w_full)
        } else {
            (1, last_temporal_tap(&w_full, &shape))
        };
        let eff_sd = if temporal { sd } else { 1 };
        let out = next_blob();
        let ci = *conv_idx;
        *conv_idx += 1;
        g.add_conv3d(&format!("conv3d_{ci}"), &cur, &out, out_c, kw, kh, kd, sw, sw, eff_sd, &w_data, &b)?;
        Ok(out)
    };

    g.add_input("in0", "in0");
    let mut cur = if temporal {
        "in0".to_string()
    } else {
        let b = next_blob();
        g.add_layer("Reshape", "Tensor.reshape_4", &["in0"], &[&b], "6=\"0w,0h,1,3\"");
        b
    };

    // conv_in
    cur = emit_conv3d(&mut g, &cur, "encoder.conv_in", (1, 1, 1, 1), 1, 1, &mut conv_idx, &mut pad_idx, &mut next_blob)?;

    // 6 levels: (in_ch, out_ch, has_shortcut_on_b0, has_down, temporal_stride)
    let levels: [(usize, usize, bool, bool, usize); 6] = [
        (128, 128, false, true, 1),
        (128, 256, true, true, 2),
        (256, 256, false, true, 2),
        (256, 512, true, true, 1),
        (512, 512, false, false, 1),
        (512, 1024, true, false, 1),
    ];

    for (lvl, &(in_ch, out_ch, has_sc, has_down, t_stride)) in levels.iter().enumerate() {
        for blk in 0..2 {
            let c_in = if blk == 0 { in_ch } else { out_ch };
            let p = format!("encoder.down.{lvl}.block.{blk}");
            let si = split_idx;
            split_idx += 1;
            let skip = next_blob();
            let branch = next_blob();
            g.add_layer("Split", &format!("splitncnn_{si}"), &[&cur], &[&skip, &branch], "");

            let mut h = emit_gn(&mut g, &branch, c_in, &format!("{p}.norm1"), &mut gn_idx, &mut next_blob)?;
            let h_act = next_blob();
            g.add_layer("Swish", &format!("silu_{silu_idx}"), &[&h], &[&h_act], "");
            silu_idx += 1;
            h = emit_conv3d(&mut g, &h_act, &format!("{p}.conv1"), (1, 1, 1, 1), 1, 1, &mut conv_idx, &mut pad_idx, &mut next_blob)?;

            h = emit_gn(&mut g, &h, out_ch, &format!("{p}.norm2"), &mut gn_idx, &mut next_blob)?;
            let h_act2 = next_blob();
            g.add_layer("Swish", &format!("silu_{silu_idx}"), &[&h], &[&h_act2], "");
            silu_idx += 1;
            h = emit_conv3d(&mut g, &h_act2, &format!("{p}.conv2"), (1, 1, 1, 1), 1, 1, &mut conv_idx, &mut pad_idx, &mut next_blob)?;

            let residual = if blk == 0 && has_sc {
                emit_conv3d(&mut g, &skip, &format!("{p}.nin_shortcut"), (0, 0, 0, 0), 1, 1, &mut conv_idx, &mut pad_idx, &mut next_blob)?
            } else {
                skip
            };
            let summed = next_blob();
            g.add_layer("BinaryOp", &format!("add_{add_idx}"), &[&residual, &h], &[&summed], "0=0");
            add_idx += 1;
            cur = summed;
        }
        if has_down {
            cur = emit_conv3d(
                &mut g,
                &cur,
                &format!("encoder.down.{lvl}.downsample.conv"),
                (0, 1, 0, 1),
                2,
                t_stride,
                &mut conv_idx,
                &mut pad_idx,
                &mut next_blob,
            )?;
        }
    }

    // norm_out -> silu -> conv_out -> quant_conv
    cur = emit_gn(&mut g, &cur, 1024, "encoder.norm_out", &mut gn_idx, &mut next_blob)?;
    let act_out = next_blob();
    g.add_layer("Swish", &format!("silu_{silu_idx}"), &[&cur], &[&act_out], "");
    cur = emit_conv3d(&mut g, &act_out, "encoder.conv_out", (1, 1, 1, 1), 1, 1, &mut conv_idx, &mut pad_idx, &mut next_blob)?;

    let (q_shape, q_w) = st.read_f32("quant_conv.weight")?;
    let (_, q_b) = st.read_f32("quant_conv.bias")?;
    let q_out_c = q_shape[0];
    g.add_conv3d(&format!("conv3d_{conv_idx}"), &cur, "out0", q_out_c, 1, 1, 1, 1, 1, 1, &q_w, &q_b)?;

    g.finish(vae_dir.join(format!("{fname}.ncnn.param")))?;
    println!("  wrote vae/{fname}.ncnn.{{param,bin}}");
    Ok(())
}

pub fn convert_video_vae(st_path: &Path, out_dir: &Path, vae_quant: Option<QuantMode>) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    println!(
        "[h3video-convert] Converting video VAE from {} (decoder_quant={:?})",
        st_path.display(),
        vae_quant
    );
    let st = SafeTensorsFile::open(st_path)?;
    let vae_dir = out_dir.join("vae");
    fs::create_dir_all(&vae_dir).map_err(|e| format!("mkdir {}: {e}", vae_dir.display()))?;

    convert_video_decoder(&st, &vae_dir, vae_quant)?;
    convert_video_encoder(&st, &vae_dir, false)?;
    convert_video_encoder(&st, &vae_dir, true)?;

    println!("[h3video-convert] video VAE done in {:.1}s", t0.elapsed().as_secs_f32());
    Ok(())
}
