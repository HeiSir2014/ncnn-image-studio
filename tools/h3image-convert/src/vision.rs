use crate::ncnn_writer::NcnnGraph;
use crate::safetensors::SafeTensorsFile;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

/// Convert Qwen3-VL-32B Vision Encoder (27 ViT blocks + 3 DeepStack mergers + final merger) to:
/// - vision/vision_pos_embed.f32 (2304 x 1152 raw f32)
/// - vision/vision_encoder.ncnn.{param,bin} (FP32)
pub fn convert_vision(st: &SafeTensorsFile, out_dir: &Path) -> Result<(), String> {
    let vis_dir = out_dir.join("vision");
    fs::create_dir_all(&vis_dir).map_err(|e| format!("create dir {}: {e}", vis_dir.display()))?;

    // 1. Write vision_pos_embed.f32
    {
        let (shape, pos_w) = st.read_f32("visual.pos_embed.weight")?;
        assert_eq!(shape, vec![2304, 1152], "unexpected visual.pos_embed.weight shape");
        let f = File::create(vis_dir.join("vision_pos_embed.f32")).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(f);
        for &v in &pos_w {
            w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
        println!("  [OK] vision/vision_pos_embed.f32");
    }

    // 2. Write vision_encoder.ncnn.{param,bin}
    const NUM_BLOCKS: usize = 27;
    const DIM: usize = 1152;
    const MLP: usize = 4304;
    const MERGED: usize = 4608;
    const OUT_DIM: usize = 5120;
    const EPS: f32 = 1e-6;

    let mut g = NcnnGraph::create(vis_dir.join("vision_encoder.ncnn.bin"))?;
    g.add_input("in0", "in0");
    g.add_input("positions", "positions");
    g.add_input("cos", "cos");
    let cos_sp = g.add_split("flat_9", "cos", NUM_BLOCKS);
    g.add_input("sin", "sin");
    let sin_sp = g.add_split("flat_10", "sin", NUM_BLOCKS);

    let (_, pw) = st.read_f32("visual.patch_embed.proj.weight")?;
    let (_, pb) = st.read_f32("visual.patch_embed.proj.bias")?;
    g.add_gemm("patch_gemm_0", "in0", "patch_tokens", DIM, 1536, &pw, Some(&pb), false)?;
    g.add_layer("BinaryOp", "add_positions", &["patch_tokens", "positions"], &["hidden_0"], "0=0");

    let mut cur = "hidden_0".to_string();
    let deep_blocks: [(usize, usize); 3] = [(8, 0), (16, 1), (24, 2)];

    for i in 0..NUM_BLOCKS {
        let p = format!("block{i}");
        let sp1 = g.add_split(&format!("{p}_sp1"), &cur, 2);

        let (_, n1w) = st.read_f32(&format!("visual.blocks.{i}.norm1.weight"))?;
        let (_, n1b) = st.read_f32(&format!("visual.blocks.{i}.norm1.bias"))?;
        let n1 = format!("{p}_9");
        g.add_layernorm(&format!("{p}_ln_5"), &sp1[0], &n1, DIM, EPS, &n1w, &n1b)?;

        let (_, qkvw) = st.read_f32(&format!("visual.blocks.{i}.attn.qkv.weight"))?;
        let (_, qkvb) = st.read_f32(&format!("visual.blocks.{i}.attn.qkv.bias"))?;
        let qkv = format!("{p}_10");
        g.add_gemm(&format!("{p}_gemm_0"), &n1, &qkv, DIM * 3, DIM, &qkvw, Some(&qkvb), false)?;

        let qkv_f = format!("{p}_qkv_flat");
        g.add_layer("Reshape", &format!("{p}_qkv_reshape"), &[&qkv], &[&qkv_f], "6=\"72,48,0h\"");
        let qkv_h = format!("{p}_qkv_heads");
        g.add_layer("Permute", &format!("{p}_qkv_permute"), &[&qkv_f], &[&qkv_h], "0=2");

        let qk_h = format!("{p}_qk_heads");
        let v_h = format!("{p}_19");
        g.add_layer("Slice", &format!("{p}_chunk_0"), &[&qkv_h], &[&qk_h, &v_h], "-23300=2,32,16 1=0");
        let qk_r = format!("{p}_qk_rotated");
        g.add_layer("RotaryEmbed", &format!("{p}_qk_rope"), &[&qk_h, &cos_sp[i], &sin_sp[i]], &[&qk_r], "0=0");
        let q_r = format!("{p}_20");
        let k_r = format!("{p}_21");
        g.add_layer("Slice", &format!("{p}_qk_slice"), &[&qk_r], &[&q_r, &k_r], "-23300=2,-233,-233 1=0");

        let sdpa = format!("{p}_22");
        g.add_layer("SDPA", &format!("{p}_sdpa_15"), &[&q_r, &k_r, &v_h], &[&sdpa], "5=0");
        let apm = format!("{p}_23");
        g.add_layer("Permute", &format!("{p}_transpose_14"), &[&sdpa], &[&apm], "0=2");
        let afl = format!("{p}_24");
        g.add_layer("Reshape", &format!("{p}_reshape_10"), &[&apm], &[&afl], "6=\"1152,0c\"");

        let (_, prw) = st.read_f32(&format!("visual.blocks.{i}.attn.proj.weight"))?;
        let (_, prb) = st.read_f32(&format!("visual.blocks.{i}.attn.proj.bias"))?;
        let pr = format!("{p}_25");
        g.add_gemm(&format!("{p}_gemm_1"), &afl, &pr, DIM, DIM, &prw, Some(&prb), false)?;

        let h_mid = format!("{p}_26");
        g.add_layer("BinaryOp", &format!("{p}_add_0"), &[&sp1[1], &pr], &[&h_mid], "0=0");

        let sp2 = g.add_split(&format!("{p}_sp2"), &h_mid, 2);
        let (_, n2w) = st.read_f32(&format!("visual.blocks.{i}.norm2.weight"))?;
        let (_, n2b) = st.read_f32(&format!("visual.blocks.{i}.norm2.bias"))?;
        let n2 = format!("{p}_29");
        g.add_layernorm(&format!("{p}_ln_6"), &sp2[0], &n2, DIM, EPS, &n2w, &n2b)?;

        let (_, fc1w) = st.read_f32(&format!("visual.blocks.{i}.mlp.linear_fc1.weight"))?;
        let (_, fc1b) = st.read_f32(&format!("visual.blocks.{i}.mlp.linear_fc1.bias"))?;
        let fc1 = format!("{p}_30");
        g.add_gemm(&format!("{p}_gemm_2"), &n2, &fc1, MLP, DIM, &fc1w, Some(&fc1b), false)?;
        let act = format!("{p}_31");
        g.add_layer("GELU", &format!("{p}_gelu_4"), &[&fc1], &[&act], "0=1");

        let (_, fc2w) = st.read_f32(&format!("visual.blocks.{i}.mlp.linear_fc2.weight"))?;
        let (_, fc2b) = st.read_f32(&format!("visual.blocks.{i}.mlp.linear_fc2.bias"))?;
        let fc2 = format!("{p}_32");
        g.add_gemm(&format!("{p}_gemm_3"), &act, &fc2, DIM, MLP, &fc2w, Some(&fc2b), false)?;

        let blk_out = format!("block_{i}_output");
        g.add_layer("BinaryOp", &format!("{p}_add_1"), &[&sp2[1], &fc2], &[&blk_out], "0=0");

        if let Some((_, ds_idx)) = deep_blocks.iter().find(|&&(b, _)| b == i) {
            let ds_sp = g.add_split(&format!("ds_sp_{ds_idx}"), &blk_out, 2);
            let d = format!("deep{ds_idx}");
            let r = format!("{d}_1");
            g.add_layer("Reshape", &format!("{d}_reshape_4"), &[&ds_sp[0]], &[&r], "6=\"4608,//(*(1152,0h),4608)\"");
            let (_, nw) = st.read_f32(&format!("visual.deepstack_merger_list.{ds_idx}.norm.weight"))?;
            let (_, nb) = st.read_f32(&format!("visual.deepstack_merger_list.{ds_idx}.norm.bias"))?;
            let n = format!("{d}_2");
            g.add_layernorm(&format!("{d}_ln_3"), &r, &n, MERGED, EPS, &nw, &nb)?;
            let (_, w0) = st.read_f32(&format!("visual.deepstack_merger_list.{ds_idx}.linear_fc1.weight"))?;
            let (_, b0) = st.read_f32(&format!("visual.deepstack_merger_list.{ds_idx}.linear_fc1.bias"))?;
            let h0 = format!("{d}_3");
            g.add_gemm(&format!("{d}_gemm_0"), &n, &h0, MERGED, MERGED, &w0, Some(&b0), false)?;
            let h1 = format!("{d}_4");
            g.add_layer("GELU", &format!("{d}_gelu_2"), &[&h0], &[&h1], "0=1");
            let (_, w1) = st.read_f32(&format!("visual.deepstack_merger_list.{ds_idx}.linear_fc2.weight"))?;
            let (_, b1) = st.read_f32(&format!("visual.deepstack_merger_list.{ds_idx}.linear_fc2.bias"))?;
            g.add_gemm(&format!("{d}_gemm_1"), &h1, &format!("deepstack{ds_idx}"), OUT_DIM, MERGED, &w1, Some(&b1), false)?;
            cur = ds_sp[1].clone();
        } else {
            cur = blk_out;
        }
    }

    // Final merger
    let (_, mnw) = st.read_f32("visual.merger.norm.weight")?;
    let (_, mnb) = st.read_f32("visual.merger.norm.bias")?;
    g.add_layernorm("merger_ln_3", &cur, "merger_1", DIM, EPS, &mnw, &mnb)?;
    g.add_layer("Reshape", "merger_reshape_4", &["merger_1"], &["merger_2"], "6=\"4608,//(*(1152,0h),4608)\"");
    let (_, mw0) = st.read_f32("visual.merger.linear_fc1.weight")?;
    let (_, mb0) = st.read_f32("visual.merger.linear_fc1.bias")?;
    g.add_gemm("merger_gemm_0", "merger_2", "merger_3", MERGED, MERGED, &mw0, Some(&mb0), false)?;
    g.add_layer("GELU", "merger_gelu_2", &["merger_3"], &["merger_4"], "0=1");
    let (_, mw1) = st.read_f32("visual.merger.linear_fc2.weight")?;
    let (_, mb1) = st.read_f32("visual.merger.linear_fc2.bias")?;
    g.add_gemm("merger_gemm_1", "merger_4", "out0", OUT_DIM, MERGED, &mw1, Some(&mb1), false)?;

    g.finish(vis_dir.join("vision_encoder.ncnn.param"))?;
    println!("  [OK] vision/vision_encoder.ncnn.{{param,bin}}");
    Ok(())
}
