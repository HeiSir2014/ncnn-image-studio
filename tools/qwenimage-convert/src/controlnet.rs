use crate::ncnn_writer::{NcnnGraph, QuantMode};
use crate::safetensors::SafeTensorsFile;
use std::fs;
use std::path::Path;
use std::time::Instant;

fn read_2d(st: &SafeTensorsFile, key: &str, out_dim: usize, in_dim: usize) -> Result<Vec<f32>, String> {
    let (shape, data) = st.read_f32(key)?;
    if shape != [out_dim, in_dim] {
        return Err(format!(
            "controlnet tensor {key} shape mismatch: got {shape:?}, expected [{out_dim}, {in_dim}]"
        ));
    }
    Ok(data)
}

fn read_1d(st: &SafeTensorsFile, key: &str, dim: usize) -> Result<Vec<f32>, String> {
    let (shape, data) = st.read_f32(key)?;
    let total: usize = shape.iter().product();
    if total != dim {
        return Err(format!(
            "controlnet tensor {key} len mismatch: got {total}, expected {dim}"
        ));
    }
    Ok(data)
}

pub fn convert_controlnet(
    cn_path: &Path,
    out_dir: &Path,
    quant: QuantMode,
) -> Result<(), String> {
    let t0 = Instant::now();
    println!(
        "[ControlNet] Loading {} (quant={:?})",
        cn_path.display(),
        quant
    );
    let st = SafeTensorsFile::open(cn_path)?;
    let cn_dir = out_dir.join("controlnet");
    fs::create_dir_all(&cn_dir).map_err(|e| format!("mkdir {}: {e}", cn_dir.display()))?;

    let mut g = NcnnGraph::create(cn_dir.join("controlnet.ncnn.bin"))?;

    // Header inputs & control_img_in / control_before
    g.add_input("control_context_input", "control_context");
    let img_in_w = read_2d(&st, "control_img_in.weight", 4096, 129)?;
    let img_in_b = read_1d(&st, "control_img_in.bias", 4096)?;
    g.add_gemm(
        "control_img_in",
        "control_context",
        "control_image_features",
        4096,
        129,
        &img_in_w,
        Some(&img_in_b),
        true,
    )?;

    g.add_input("control_joint_input", "control_joint");
    let before_w = read_2d(&st, "control_blocks.0.before_proj.weight", 4096, 4096)?;
    let before_b = read_1d(&st, "control_blocks.0.before_proj.bias", 4096)?;
    g.add_gemm(
        "control_before",
        "control_joint",
        "control_before_output",
        4096,
        4096,
        &before_w,
        Some(&before_b),
        true,
    )?;

    g.add_input("control_rope_cos_input", "control_rope_cos");
    g.add_layer(
        "Split",
        "control_rope_cos_split",
        &["control_rope_cos"],
        &["control_rope_cos_q", "control_rope_cos_k"],
        "",
    );
    g.add_input("control_rope_sin_input", "control_rope_sin");
    g.add_layer(
        "Split",
        "control_rope_sin_split",
        &["control_rope_sin"],
        &["control_rope_sin_q", "control_rope_sin_k"],
        "",
    );
    g.add_input("control_mask_input", "control_mask");

    const NUM_BLOCKS: usize = 16;
    for i in 0..NUM_BLOCKS {
        let p = format!("c{i:02}");
        g.add_input(&format!("control_block_{i:02}_hidden_input"), &format!("{p}_hidden"));
        g.add_input(&format!("control_block_{i:02}_mod_10_input"), &format!("{p}_10"));
        g.add_input(&format!("control_block_{i:02}_mod_11_input"), &format!("{p}_11"));
        g.add_input(&format!("control_block_{i:02}_mod_86_input"), &format!("{p}_86"));
        g.add_input(&format!("control_block_{i:02}_mod_87_input"), &format!("{p}_87"));

        let w_q = read_2d(&st, &format!("control_blocks.{i}.attn.to_q.weight"), 4096, 4096)?;
        let w_k = read_2d(&st, &format!("control_blocks.{i}.attn.to_k.weight"), 4096, 4096)?;
        let w_v = read_2d(&st, &format!("control_blocks.{i}.attn.to_v.weight"), 4096, 4096)?;
        let w_o = read_2d(&st, &format!("control_blocks.{i}.attn.to_out.0.weight"), 4096, 4096)?;
        let norm_q = read_1d(&st, &format!("control_blocks.{i}.attn.norm_q.weight"), 128)?;
        let norm_k = read_1d(&st, &format!("control_blocks.{i}.attn.norm_k.weight"), 128)?;
        let w_gate = read_2d(&st, &format!("control_blocks.{i}.img_mlp.gate_layer.weight"), 12288, 4096)?;
        let w_up = read_2d(&st, &format!("control_blocks.{i}.img_mlp.proj.weight"), 12288, 4096)?;
        let w_down = read_2d(&st, &format!("control_blocks.{i}.img_mlp.out.weight"), 4096, 12288)?;
        let after_w = read_2d(&st, &format!("control_blocks.{i}.after_proj.weight"), 4096, 4096)?;
        let after_b = read_1d(&st, &format!("control_blocks.{i}.after_proj.bias"), 4096)?;

        g.add_layer("Split", &format!("{p}_splitncnn_0"), &[&format!("{p}_hidden")], &[&format!("{p}_1"), &format!("{p}_2")], "");
        g.add_layer("LayerNorm", &format!("{p}_ln_9"), &[&format!("{p}_2")], &[&format!("{p}_9")], "0=4096 1=1.000000e-06 2=0");
        g.add_layer("BinaryOp", &format!("{p}_add_0"), &[&format!("{p}_10")], &[&format!("{p}_12")], "1=1 2=1.000000e+00");
        g.add_layer("BinaryOp", &format!("{p}_mul_1"), &[&format!("{p}_9"), &format!("{p}_12")], &[&format!("{p}_13")], "0=2");
        g.add_layer("Split", &format!("{p}_splitncnn_1"), &[&format!("{p}_13")], &[&format!("{p}_14"), &format!("{p}_15"), &format!("{p}_16")], "");
        g.add_layer("TanH", &format!("{p}_tanh_7"), &[&format!("{p}_11")], &[&format!("{p}_17")], "");

        g.add_linear_no_bias(&format!("{p}_gemm_0"), &format!("{p}_16"), &format!("{p}_18"), 4096, 4096, &w_q, quant)?;
        g.add_layer("Reshape", &format!("{p}_unflatten_30"), &[&format!("{p}_18")], &[&format!("{p}_19")], "0=128 1=32 2=-1");
        g.add_linear_no_bias(&format!("{p}_gemm_1"), &format!("{p}_15"), &format!("{p}_20"), 4096, 4096, &w_k, quant)?;
        g.add_layer("Reshape", &format!("{p}_unflatten_31"), &[&format!("{p}_20")], &[&format!("{p}_21")], "0=128 1=32 2=-1");
        g.add_linear_no_bias(&format!("{p}_gemm_2"), &format!("{p}_14"), &format!("{p}_22"), 4096, 4096, &w_v, quant)?;
        g.add_layer("Reshape", &format!("{p}_unflatten_32"), &[&format!("{p}_22")], &[&format!("{p}_23")], "0=128 1=32 2=-1");

        g.add_rmsnorm(&format!("{p}_rmsn_11"), &format!("{p}_19"), &format!("{p}_24"), 128, 1e-6, &norm_q)?;
        g.add_rmsnorm(&format!("{p}_rmsn_12"), &format!("{p}_21"), &format!("{p}_54"), 128, 1e-6, &norm_k)?;

        g.add_layer("Permute", &format!("{p}_rotary_q_permute"), &[&format!("{p}_24")], &[&format!("{p}_q_rotary_input")], "0=2");
        g.add_layer("RotaryEmbed", &format!("{p}_rotary_q"), &[&format!("{p}_q_rotary_input"), "control_rope_cos_q", "control_rope_sin_q"], &[&format!("{p}_74")], "0=1");
        g.add_layer("Permute", &format!("{p}_rotary_k_permute"), &[&format!("{p}_54")], &[&format!("{p}_k_rotary_input")], "0=2");
        g.add_layer("RotaryEmbed", &format!("{p}_rotary_k"), &[&format!("{p}_k_rotary_input"), "control_rope_cos_k", "control_rope_sin_k"], &[&format!("{p}_75")], "0=1");
        g.add_layer("Permute", &format!("{p}_permute_16"), &[&format!("{p}_23")], &[&format!("{p}_76")], "0=2");
        g.add_layer("SDPA", &format!("{p}_sdpa_36"), &[&format!("{p}_74"), &format!("{p}_75"), &format!("{p}_76"), "control_mask"], &[&format!("{p}_77")], "5=1");
        g.add_layer("Permute", &format!("{p}_transpose_33"), &[&format!("{p}_77")], &[&format!("{p}_78")], "0=2");
        g.add_layer("Reshape", &format!("{p}_reshape_29"), &[&format!("{p}_78")], &[&format!("{p}_79")], "0=4096 1=-1");
        g.add_linear_no_bias(&format!("{p}_gemm_3"), &format!("{p}_79"), &format!("{p}_80"), 4096, 4096, &w_o, quant)?;
        g.add_layer("BinaryOp", &format!("{p}_mul_14"), &[&format!("{p}_17"), &format!("{p}_80")], &[&format!("{p}_81")], "0=2");
        g.add_layer("BinaryOp", &format!("{p}_add_15"), &[&format!("{p}_1"), &format!("{p}_81")], &[&format!("{p}_82")], "");

        g.add_layer("Split", &format!("{p}_splitncnn_8"), &[&format!("{p}_82")], &[&format!("{p}_83"), &format!("{p}_84")], "");
        g.add_layer("LayerNorm", &format!("{p}_ln_10"), &[&format!("{p}_84")], &[&format!("{p}_85")], "0=4096 1=1.000000e-06 2=0");
        g.add_layer("BinaryOp", &format!("{p}_add_16"), &[&format!("{p}_86")], &[&format!("{p}_88")], "1=1 2=1.000000e+00");
        g.add_layer("BinaryOp", &format!("{p}_mul_17"), &[&format!("{p}_85"), &format!("{p}_88")], &[&format!("{p}_89")], "0=2");
        g.add_layer("Split", &format!("{p}_splitncnn_9"), &[&format!("{p}_89")], &[&format!("{p}_90"), &format!("{p}_91")], "");
        g.add_layer("TanH", &format!("{p}_tanh_8"), &[&format!("{p}_87")], &[&format!("{p}_92")], "");

        g.add_linear_no_bias(&format!("{p}_gemm_4"), &format!("{p}_91"), &format!("{p}_93"), 12288, 4096, &w_gate, quant)?;
        g.add_layer("Swish", &format!("{p}_silu_13"), &[&format!("{p}_93")], &[&format!("{p}_94")], "");
        g.add_linear_no_bias(&format!("{p}_gemm_5"), &format!("{p}_90"), &format!("{p}_95"), 12288, 4096, &w_up, quant)?;
        g.add_layer("BinaryOp", &format!("{p}_mul_18"), &[&format!("{p}_94"), &format!("{p}_95")], &[&format!("{p}_96")], "0=2");
        g.add_linear_no_bias(&format!("{p}_gemm_6"), &format!("{p}_96"), &format!("{p}_97"), 4096, 12288, &w_down, quant)?;
        g.add_layer("BinaryOp", &format!("{p}_mul_19"), &[&format!("{p}_92"), &format!("{p}_97")], &[&format!("{p}_98")], "0=2");
        g.add_layer("BinaryOp", &format!("{p}_add_20"), &[&format!("{p}_83"), &format!("{p}_98")], &[&format!("{p}_out")], "");

        g.add_layer(
            "Split",
            &format!("control_state_split_{i:02}"),
            &[&format!("{p}_out")],
            &[&format!("{p}_state"), &format!("{p}_after_input")],
            "",
        );
        g.add_gemm(
            &format!("control_after_{i:02}"),
            &format!("{p}_after_input"),
            &format!("control_after_{i:02}_output"),
            4096,
            4096,
            &after_w,
            Some(&after_b),
            true,
        )?;
    }

    g.finish(cn_dir.join("controlnet.ncnn.param"))?;
    println!(
        "[ControlNet] Wrote controlnet/controlnet.ncnn.{{param,bin}} in {:.1}s",
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}
