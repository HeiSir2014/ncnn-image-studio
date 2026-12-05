use crate::ncnn_writer::{NcnnGraph, QuantMode};
use crate::safetensors::SafeTensorsFile;
use std::fs;
use std::path::Path;
use std::time::Instant;

fn read_2d(st: &SafeTensorsFile, key: &str, out_dim: usize, in_dim: usize) -> Result<Vec<f32>, String> {
    let (shape, data) = st.read_f32(key)?;
    if shape != [out_dim, in_dim] {
        return Err(format!(
            "text_encoder tensor {key} shape mismatch: got {shape:?}, expected [{out_dim}, {in_dim}]"
        ));
    }
    Ok(data)
}

fn read_1d(st: &SafeTensorsFile, key: &str, dim: usize) -> Result<Vec<f32>, String> {
    let (shape, data) = st.read_f32(key)?;
    let total: usize = shape.iter().product();
    if total != dim {
        return Err(format!(
            "text_encoder tensor {key} len mismatch: got {total}, expected {dim}"
        ));
    }
    Ok(data)
}

pub fn convert_text_encoder(
    te_path: &Path,
    out_dir: &Path,
    quant: QuantMode,
) -> Result<(), String> {
    let t0 = Instant::now();
    println!(
        "[TextEncoder] Loading {} (quant={:?})",
        te_path.display(),
        quant
    );
    let st = SafeTensorsFile::open(te_path)?;
    let te_dir = out_dir.join("text_encoder");
    fs::create_dir_all(&te_dir).map_err(|e| format!("mkdir {}: {e}", te_dir.display()))?;

    let mut g = NcnnGraph::create(te_dir.join("text_encoder.ncnn.bin"))?;

    // Inputs & edit image / deepstack injection
    g.add_input("in0", "in0");
    let embed_w = read_2d(&st, "model.embed_tokens.weight", 151936, 4096)?;
    g.add_layer(
        "Embed",
        "embed_0",
        &["in0"],
        &["text_hidden_0"],
        "0=4096 1=151936 3=622329856",
    );
    g.write_bf16_tagged(&embed_w)?;
    drop(embed_w);

    g.add_input("edit_image_embeds", "edit_image_embeds");
    g.add_input("edit_image_mask", "edit_image_mask");
    g.add_input("edit_deep0", "edit_deep0");
    g.add_input("edit_deep1", "edit_deep1");
    g.add_input("edit_deep2", "edit_deep2");

    g.add_layer(
        "Split",
        "edit_image_mask_split",
        &["edit_image_mask"],
        &["edit_image_mask_text", "edit_image_mask_image"],
        "",
    );
    g.add_layer(
        "BinaryOp",
        "edit_text_mask",
        &["edit_image_mask_text"],
        &["edit_text_mask"],
        "0=7 1=1 2=1.000000e+00",
    );
    g.add_layer(
        "BinaryOp",
        "edit_hidden_text",
        &["text_hidden_0", "edit_text_mask"],
        &["edit_hidden_text"],
        "0=2",
    );
    g.add_layer(
        "BinaryOp",
        "edit_hidden_image",
        &["edit_image_embeds", "edit_image_mask_image"],
        &["edit_hidden_image"],
        "0=2",
    );
    g.add_layer(
        "BinaryOp",
        "edit_hidden_add",
        &["edit_hidden_text", "edit_hidden_image"],
        &["edit_hidden"],
        "",
    );

    g.add_input("te00_in1", "in1");
    g.add_input("te00_in2", "in2");
    g.add_input("te00_in3", "in3");

    const NUM_LAYERS: usize = 36;
    let mut cos_tops = Vec::with_capacity(NUM_LAYERS * 2);
    let mut sin_tops = Vec::with_capacity(NUM_LAYERS * 2);
    let mut mask_tops = Vec::with_capacity(NUM_LAYERS);
    for i in 0..NUM_LAYERS {
        cos_tops.push(format!("te_{i:02}_cos_q"));
        cos_tops.push(format!("te_{i:02}_cos_k"));
        sin_tops.push(format!("te_{i:02}_sin_q"));
        sin_tops.push(format!("te_{i:02}_sin_k"));
        mask_tops.push(format!("te_{i:02}_mask"));
    }
    fn as_refs(v: &[String]) -> Vec<&str> {
        v.iter().map(|s| s.as_str()).collect()
    }
    g.add_layer("Split", "text_split_in1", &["in1"], &as_refs(&cos_tops), "");
    g.add_layer("Split", "text_split_in2", &["in2"], &as_refs(&sin_tops), "");
    g.add_layer("Split", "text_split_in3", &["in3"], &as_refs(&mask_tops), "");

    let mut cur = "edit_hidden".to_string();

    for i in 0..NUM_LAYERS {
        let p = format!("te_{i:02}");
        let in_norm = read_1d(&st, &format!("model.layers.{i}.input_layernorm.weight"), 4096)?;
        let q_w = read_2d(&st, &format!("model.layers.{i}.self_attn.q_proj.weight"), 4096, 4096)?;
        let q_norm = read_1d(&st, &format!("model.layers.{i}.self_attn.q_norm.weight"), 128)?;
        let k_w = read_2d(&st, &format!("model.layers.{i}.self_attn.k_proj.weight"), 1024, 4096)?;
        let k_norm = read_1d(&st, &format!("model.layers.{i}.self_attn.k_norm.weight"), 128)?;
        let v_w = read_2d(&st, &format!("model.layers.{i}.self_attn.v_proj.weight"), 1024, 4096)?;
        let o_w = read_2d(&st, &format!("model.layers.{i}.self_attn.o_proj.weight"), 4096, 4096)?;
        let post_norm = read_1d(&st, &format!("model.layers.{i}.post_attention_layernorm.weight"), 4096)?;
        let gate_w = read_2d(&st, &format!("model.layers.{i}.mlp.gate_proj.weight"), 12288, 4096)?;
        let up_w = read_2d(&st, &format!("model.layers.{i}.mlp.up_proj.weight"), 12288, 4096)?;
        let down_w = read_2d(&st, &format!("model.layers.{i}.mlp.down_proj.weight"), 4096, 12288)?;

        g.add_layer("Split", &format!("{p}_sp0"), &[&cur], &[&format!("{p}_res0"), &format!("{p}_x0")], "");
        g.add_rmsnorm(&format!("{p}_in_norm"), &format!("{p}_x0"), &format!("{p}_n0"), 4096, 1e-6, &in_norm)?;
        g.add_layer("Split", &format!("{p}_sp_qkv"), &[&format!("{p}_n0")], &[&format!("{p}_nv"), &format!("{p}_nk"), &format!("{p}_nq")], "");

        g.add_linear_no_bias(&format!("{p}_q"), &format!("{p}_nq"), &format!("{p}_q_flat"), 4096, 4096, &q_w, quant)?;
        g.add_layer("Reshape", &format!("{p}_q_res"), &[&format!("{p}_q_flat")], &[&format!("{p}_q_3d")], "0=128 1=32 2=-1");
        g.add_rmsnorm(&format!("{p}_q_norm"), &format!("{p}_q_3d"), &format!("{p}_q_n"), 128, 1e-6, &q_norm)?;
        g.add_layer("Permute", &format!("{p}_q_perm"), &[&format!("{p}_q_n")], &[&format!("{p}_q_p")], "0=2");

        g.add_linear_no_bias(&format!("{p}_k"), &format!("{p}_nk"), &format!("{p}_k_flat"), 1024, 4096, &k_w, quant)?;
        g.add_layer("Reshape", &format!("{p}_k_res"), &[&format!("{p}_k_flat")], &[&format!("{p}_k_3d")], "0=128 1=8 2=-1");
        g.add_rmsnorm(&format!("{p}_k_norm"), &format!("{p}_k_3d"), &format!("{p}_k_n"), 128, 1e-6, &k_norm)?;
        g.add_layer("Permute", &format!("{p}_k_perm"), &[&format!("{p}_k_n")], &[&format!("{p}_k_p")], "0=2");

        g.add_linear_no_bias(&format!("{p}_v"), &format!("{p}_nv"), &format!("{p}_v_flat"), 1024, 4096, &v_w, quant)?;
        g.add_layer("Reshape", &format!("{p}_v_res"), &[&format!("{p}_v_flat")], &[&format!("{p}_v_3d")], "0=128 1=8 2=-1");
        g.add_layer("Permute", &format!("{p}_v_perm"), &[&format!("{p}_v_3d")], &[&format!("{p}_v_p")], "0=2");

        g.add_layer("RotaryEmbed", &format!("{p}_rope_q"), &[&format!("{p}_q_p"), &format!("{p}_cos_q"), &format!("{p}_sin_q")], &[&format!("{p}_qr")], "");
        g.add_layer("RotaryEmbed", &format!("{p}_rope_k"), &[&format!("{p}_k_p"), &format!("{p}_cos_k"), &format!("{p}_sin_k")], &[&format!("{p}_kr")], "");

        g.add_layer("SDPA", &format!("{p}_sdpa"), &[&format!("{p}_qr"), &format!("{p}_kr"), &format!("{p}_v_p"), &format!("{p}_mask")], &[&format!("{p}_attn")], "5=1");
        g.add_layer("Permute", &format!("{p}_attn_perm"), &[&format!("{p}_attn")], &[&format!("{p}_attn_p")], "0=2");
        g.add_layer("Reshape", &format!("{p}_attn_res"), &[&format!("{p}_attn_p")], &[&format!("{p}_attn_flat")], "0=4096 1=-1");
        g.add_linear_no_bias(&format!("{p}_o"), &format!("{p}_attn_flat"), &format!("{p}_o_out"), 4096, 4096, &o_w, quant)?;
        g.add_layer("BinaryOp", &format!("{p}_add0"), &[&format!("{p}_res0"), &format!("{p}_o_out")], &[&format!("{p}_h1")], "");

        g.add_layer("Split", &format!("{p}_sp1"), &[&format!("{p}_h1")], &[&format!("{p}_res1"), &format!("{p}_x1")], "");
        g.add_rmsnorm(&format!("{p}_post_norm"), &format!("{p}_x1"), &format!("{p}_n1"), 4096, 1e-6, &post_norm)?;
        g.add_layer("Split", &format!("{p}_sp_mlp"), &[&format!("{p}_n1")], &[&format!("{p}_up_in"), &format!("{p}_gate_in")], "");

        g.add_linear_no_bias(&format!("{p}_gate"), &format!("{p}_gate_in"), &format!("{p}_gate_out"), 12288, 4096, &gate_w, quant)?;
        g.add_layer("Swish", &format!("{p}_silu"), &[&format!("{p}_gate_out")], &[&format!("{p}_gate_act")], "");
        g.add_linear_no_bias(&format!("{p}_up"), &format!("{p}_up_in"), &format!("{p}_up_out"), 12288, 4096, &up_w, quant)?;
        g.add_layer("BinaryOp", &format!("{p}_mul"), &[&format!("{p}_gate_act"), &format!("{p}_up_out")], &[&format!("{p}_mlp_mid")], "0=2");
        g.add_linear_no_bias(&format!("{p}_down"), &format!("{p}_mlp_mid"), &format!("{p}_down_out"), 4096, 12288, &down_w, quant)?;

        let layer_out = if i + 1 == NUM_LAYERS {
            "out0".to_string()
        } else {
            format!("{p}_out")
        };
        g.add_layer("BinaryOp", &format!("{p}_add1"), &[&format!("{p}_res1"), &format!("{p}_down_out")], &[&layer_out], "");

        // Deepstack injection after layers 0, 1, 2
        if i < 3 {
            let ds_out = format!("edit_hidden_ds{i}");
            g.add_layer(
                "BinaryOp",
                &format!("edit_deep_add{i}"),
                &[&layer_out, &format!("edit_deep{i}")],
                &[&ds_out],
                "",
            );
            cur = ds_out;
        } else {
            cur = layer_out;
        }

        if (i + 1) % 9 == 0 || i + 1 == NUM_LAYERS {
            println!(
                "[TextEncoder] Layer {}/{NUM_LAYERS} [{:.1}s]",
                i + 1,
                t0.elapsed().as_secs_f32()
            );
        }
    }

    g.finish(te_dir.join("text_encoder.ncnn.param"))?;
    println!(
        "[TextEncoder] Wrote text_encoder/text_encoder.ncnn.{{param,bin}} in {:.1}s",
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}
