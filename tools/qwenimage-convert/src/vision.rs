use crate::ncnn_writer::NcnnGraph;
use crate::safetensors::SafeTensorsFile;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

fn read_flat(st: &SafeTensorsFile, key: &str, expected: usize) -> Result<Vec<f32>, String> {
    let (_, data) = st.read_f32(key)?;
    if data.len() != expected {
        return Err(format!(
            "vision tensor {key} len mismatch: got {}, expected {expected}",
            data.len()
        ));
    }
    Ok(data)
}

pub fn convert_vision(te_path: &Path, out_dir: &Path) -> Result<(), String> {
    let t0 = Instant::now();
    println!("[Vision] Loading {} (model.visual.*)", te_path.display());
    let st = SafeTensorsFile::open(te_path)?;
    if !st.has("model.visual.patch_embed.proj.weight") {
        println!("[Vision] Skipping: model.visual.* not found in {}", te_path.display());
        return Ok(());
    }

    let vis_dir = out_dir.join("vision");
    fs::create_dir_all(&vis_dir).map_err(|e| format!("mkdir {}: {e}", vis_dir.display()))?;

    // 1. vision_pos_embed.f32 ([2304, 1152] raw f32)
    {
        let pos = read_flat(&st, "model.visual.pos_embed.weight", 2304 * 1152)?;
        let f = File::create(vis_dir.join("vision_pos_embed.f32"))
            .map_err(|e| format!("create vision_pos_embed.f32: {e}"))?;
        let mut w = BufWriter::new(f);
        let mut bytes = Vec::with_capacity(pos.len() * 4);
        for v in pos {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&bytes)
            .map_err(|e| format!("write vision_pos_embed.f32: {e}"))?;
        w.flush().map_err(|e| format!("flush vision_pos_embed.f32: {e}"))?;
    }

    // 2. vision_encoder.ncnn.{param,bin} (27 ViT blocks + 3 deepstack mergers + final merger)
    const NUM_BLOCKS: usize = 27;
    let mut g = NcnnGraph::create(vis_dir.join("vision_encoder.ncnn.bin"))?;

    g.add_input("in0", "in0");
    g.add_input("in1", "in1");
    g.add_input("in2", "in2");
    g.add_input("in3", "in3");

    let cos_tops: Vec<String> = (0..NUM_BLOCKS * 2)
        .map(|i| format!("vision_rope_cos_{i}"))
        .collect();
    let sin_tops: Vec<String> = (0..NUM_BLOCKS * 2)
        .map(|i| format!("vision_rope_sin_{i}"))
        .collect();
    fn as_refs(v: &[String]) -> Vec<&str> {
        v.iter().map(|s| s.as_str()).collect()
    }
    g.add_layer("Split", "vision_rope_cos_split", &["in2"], &as_refs(&cos_tops), "");
    g.add_layer("Split", "vision_rope_sin_split", &["in3"], &as_refs(&sin_tops), "");

    // Patch embed: [1152, 3, 2, 16, 16] -> [1152, 1536]
    let pe_w = read_flat(&st, "model.visual.patch_embed.proj.weight", 1152 * 1536)?;
    let pe_b = read_flat(&st, "model.visual.patch_embed.proj.bias", 1152)?;
    g.add_gemm("gemm_0", "in0", "pe_out", 1152, 1536, &pe_w, Some(&pe_b), true)?;
    g.add_layer("BinaryOp", "add_0", &["pe_out", "in1"], &["v_h0"], "");

    let mut cur = "v_h0".to_string();
    let deepstack_blocks: [(usize, usize, &str); 3] = [(8, 0, "out1"), (16, 1, "out2"), (24, 2, "out3")];

    for i in 0..NUM_BLOCKS {
        let p = format!("vb{i:02}");
        let n1_w = read_flat(&st, &format!("model.visual.blocks.{i}.norm1.weight"), 1152)?;
        let n1_b = read_flat(&st, &format!("model.visual.blocks.{i}.norm1.bias"), 1152)?;
        let qkv_w = read_flat(&st, &format!("model.visual.blocks.{i}.attn.qkv.weight"), 3456 * 1152)?;
        let qkv_b = read_flat(&st, &format!("model.visual.blocks.{i}.attn.qkv.bias"), 3456)?;
        let proj_w = read_flat(&st, &format!("model.visual.blocks.{i}.attn.proj.weight"), 1152 * 1152)?;
        let proj_b = read_flat(&st, &format!("model.visual.blocks.{i}.attn.proj.bias"), 1152)?;
        let n2_w = read_flat(&st, &format!("model.visual.blocks.{i}.norm2.weight"), 1152)?;
        let n2_b = read_flat(&st, &format!("model.visual.blocks.{i}.norm2.bias"), 1152)?;
        let fc1_w = read_flat(&st, &format!("model.visual.blocks.{i}.mlp.linear_fc1.weight"), 4304 * 1152)?;
        let fc1_b = read_flat(&st, &format!("model.visual.blocks.{i}.mlp.linear_fc1.bias"), 4304)?;
        let fc2_w = read_flat(&st, &format!("model.visual.blocks.{i}.mlp.linear_fc2.weight"), 1152 * 4304)?;
        let fc2_b = read_flat(&st, &format!("model.visual.blocks.{i}.mlp.linear_fc2.bias"), 1152)?;

        // Check if previous block emitted a deepstack branch; if not, split here
        let res0 = format!("{p}_res0");
        let x0 = format!("{p}_x0");
        if i == 0 || !deepstack_blocks.iter().any(|&(b, _, _)| b + 1 == i) {
            g.add_layer("Split", &format!("{p}_sp0"), &[&cur], &[&res0, &x0], "");
        }

        g.add_layernorm(&format!("{p}_ln1"), &x0, &format!("{p}_n1"), 1152, 1e-6, &n1_w, &n1_b)?;
        g.add_gemm(&format!("{p}_qkv"), &format!("{p}_n1"), &format!("{p}_qkv_out"), 3456, 1152, &qkv_w, Some(&qkv_b), true)?;
        g.add_layer("Reshape", &format!("{p}_qkv_res"), &[&format!("{p}_qkv_out")], &[&format!("{p}_qkv_4d")], "0=72 1=16 11=3 2=-1");
        g.add_layer("Slice", &format!("{p}_unbind"), &[&format!("{p}_qkv_4d")], &[&format!("{p}_q0"), &format!("{p}_k0"), &format!("{p}_v0")], "-23300=3,-233,-233,-233 1=1");
        g.add_layer("Reshape", &format!("{p}_v_res"), &[&format!("{p}_v0")], &[&format!("{p}_v1")], "0=72 1=16 2=-1");
        g.add_layer("Reshape", &format!("{p}_k_res"), &[&format!("{p}_k0")], &[&format!("{p}_k1")], "0=72 1=16 2=-1");
        g.add_layer("Reshape", &format!("{p}_q_res"), &[&format!("{p}_q0")], &[&format!("{p}_q1")], "0=72 1=16 2=-1");

        g.add_layer("Permute", &format!("{p}_q_perm"), &[&format!("{p}_q1")], &[&format!("{p}_qp")], "0=2");
        g.add_layer("RotaryEmbed", &format!("vision_rotary_q_{i}"), &[&format!("{p}_qp"), &format!("vision_rope_cos_{}", i * 2), &format!("vision_rope_sin_{}", i * 2)], &[&format!("vision_rotary_q_{i}")], "");
        g.add_layer("Permute", &format!("{p}_k_perm"), &[&format!("{p}_k1")], &[&format!("{p}_kp")], "0=2");
        g.add_layer("RotaryEmbed", &format!("vision_rotary_k_{i}"), &[&format!("{p}_kp"), &format!("vision_rope_cos_{}", i * 2 + 1), &format!("vision_rope_sin_{}", i * 2 + 1)], &[&format!("vision_rotary_k_{i}")], "");
        g.add_layer("Permute", &format!("{p}_v_perm"), &[&format!("{p}_v1")], &[&format!("{p}_vp")], "0=2");

        g.add_layer("SDPA", &format!("{p}_sdpa"), &[&format!("vision_rotary_q_{i}"), &format!("vision_rotary_k_{i}"), &format!("{p}_vp")], &[&format!("{p}_attn")], "6=1.178511e-01");
        g.add_layer("Squeeze", &format!("{p}_sq"), &[&format!("{p}_attn")], &[&format!("{p}_attn_sq")], "");
        g.add_layer("Permute", &format!("{p}_attn_perm"), &[&format!("{p}_attn_sq")], &[&format!("{p}_attn_p")], "0=2");
        g.add_layer("Reshape", &format!("{p}_attn_res"), &[&format!("{p}_attn_p")], &[&format!("{p}_attn_flat")], "0=1152 1=-1");
        g.add_gemm(&format!("{p}_proj"), &format!("{p}_attn_flat"), &format!("{p}_proj_out"), 1152, 1152, &proj_w, Some(&proj_b), true)?;
        g.add_layer("BinaryOp", &format!("{p}_add1"), &[&res0, &format!("{p}_proj_out")], &[&format!("{p}_h1")], "");

        g.add_layer("Split", &format!("{p}_sp1"), &[&format!("{p}_h1")], &[&format!("{p}_res1"), &format!("{p}_x1")], "");
        g.add_layernorm(&format!("{p}_ln2"), &format!("{p}_x1"), &format!("{p}_n2"), 1152, 1e-6, &n2_w, &n2_b)?;
        g.add_gemm(&format!("{p}_fc1"), &format!("{p}_n2"), &format!("{p}_fc1_out"), 4304, 1152, &fc1_w, Some(&fc1_b), true)?;
        g.add_layer("GELU", &format!("{p}_gelu"), &[&format!("{p}_fc1_out")], &[&format!("{p}_fc1_act")], "0=1");
        g.add_gemm(&format!("{p}_fc2"), &format!("{p}_fc1_act"), &format!("{p}_fc2_out"), 1152, 4304, &fc2_w, Some(&fc2_b), true)?;
        let out_b = format!("{p}_out");
        g.add_layer("BinaryOp", &format!("{p}_add2"), &[&format!("{p}_res1"), &format!("{p}_fc2_out")], &[&out_b], "");

        // Deepstack merger after blocks 8, 16, 24
        if let Some(&(_, ds_idx, ds_out_blob)) = deepstack_blocks.iter().find(|&&(b, _, _)| b == i) {
            let next_p = format!("vb{:02}", i + 1);
            let ds_in = format!("ds{ds_idx}_in");
            g.add_layer(
                "Split",
                &format!("ds{ds_idx}_split"),
                &[&out_b],
                &[&format!("{next_p}_res0"), &format!("{next_p}_x0"), &ds_in],
                "",
            );
            let dn_w = read_flat(&st, &format!("model.visual.deepstack_merger_list.{ds_idx}.norm.weight"), 4608)?;
            let dn_b = read_flat(&st, &format!("model.visual.deepstack_merger_list.{ds_idx}.norm.bias"), 4608)?;
            let df1_w = read_flat(&st, &format!("model.visual.deepstack_merger_list.{ds_idx}.linear_fc1.weight"), 4608 * 4608)?;
            let df1_b = read_flat(&st, &format!("model.visual.deepstack_merger_list.{ds_idx}.linear_fc1.bias"), 4608)?;
            let df2_w = read_flat(&st, &format!("model.visual.deepstack_merger_list.{ds_idx}.linear_fc2.weight"), 4096 * 4608)?;
            let df2_b = read_flat(&st, &format!("model.visual.deepstack_merger_list.{ds_idx}.linear_fc2.bias"), 4096)?;

            g.add_layer("Reshape", &format!("ds{ds_idx}_res"), &[&ds_in], &[&format!("ds{ds_idx}_r")], "0=4608 1=-1");
            g.add_layernorm(&format!("ds{ds_idx}_ln"), &format!("ds{ds_idx}_r"), &format!("ds{ds_idx}_n"), 4608, 1e-6, &dn_w, &dn_b)?;
            g.add_gemm(&format!("ds{ds_idx}_fc1"), &format!("ds{ds_idx}_n"), &format!("ds{ds_idx}_f1"), 4608, 4608, &df1_w, Some(&df1_b), true)?;
            g.add_layer("GELU", &format!("ds{ds_idx}_gelu"), &[&format!("ds{ds_idx}_f1")], &[&format!("ds{ds_idx}_g1")], "");
            g.add_gemm(&format!("ds{ds_idx}_fc2"), &format!("ds{ds_idx}_g1"), ds_out_blob, 4096, 4608, &df2_w, Some(&df2_b), true)?;
        }

        cur = out_b;
    }

    // Final merger: LayerNorm(1152) -> Reshape(4608) -> fc1 -> GELU -> fc2 -> out0
    let mn_w = read_flat(&st, "model.visual.merger.norm.weight", 1152)?;
    let mn_b = read_flat(&st, "model.visual.merger.norm.bias", 1152)?;
    let mf1_w = read_flat(&st, "model.visual.merger.linear_fc1.weight", 4608 * 4608)?;
    let mf1_b = read_flat(&st, "model.visual.merger.linear_fc1.bias", 4608)?;
    let mf2_w = read_flat(&st, "model.visual.merger.linear_fc2.weight", 4096 * 4608)?;
    let mf2_b = read_flat(&st, "model.visual.merger.linear_fc2.bias", 4096)?;

    g.add_layernorm("merger_ln", &cur, "merger_n", 1152, 1e-6, &mn_w, &mn_b)?;
    g.add_layer("Reshape", "merger_res", &["merger_n"], &["merger_r"], "0=4608 1=-1");
    g.add_gemm("merger_fc1", "merger_r", "merger_f1", 4608, 4608, &mf1_w, Some(&mf1_b), true)?;
    g.add_layer("GELU", "merger_gelu", &["merger_f1"], &["merger_g1"], "");
    g.add_gemm("merger_fc2", "merger_g1", "out0", 4096, 4608, &mf2_w, Some(&mf2_b), true)?;

    g.finish(vis_dir.join("vision_encoder.ncnn.param"))?;
    println!(
        "[Vision] Wrote vision/vision_encoder.ncnn.{{param,bin}} + vision_pos_embed.f32 in {:.1}s",
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}
