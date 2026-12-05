use crate::ncnn_writer::{NcnnGraph, QuantMode};
use crate::safetensors::SafeTensorsFile;
use rayon::prelude::*;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

const NUM_BLOCKS: usize = 50;
const NUM_REFINER_BLOCKS: usize = 2;
const HIDDEN_DIM: usize = 5376;
const QKV_DIM: usize = 7168;
const MLP_DIM: usize = 14336;
const TEXT_IN_DIM: usize = 5120;
const VIDEO_PATCH_DIM: usize = 96;
const AUDIO_PATCH_DIM: usize = 32;
const ADALN_BLOCK_OUT: usize = 96768; // 3 modalities * 6 * 5376
const ADALN_FINAL_OUT: usize = 10752; // 2 * 5376

fn swap_swiglu_halves(w: &[f32], hidden: usize, in_dim: usize) -> Vec<f32> {
    assert_eq!(w.len(), 2 * hidden * in_dim);
    let half = hidden * in_dim;
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[half..]);
    out.extend_from_slice(&w[..half]);
    out
}

fn read_weight_with_lora(
    st: &SafeTensorsFile,
    lora: Option<&SafeTensorsFile>,
    lora_scale: f32,
    weight_key: &str,
) -> Result<(Vec<usize>, Vec<f32>), String> {
    let (shape, mut w) = st.read_f32(weight_key)?;
    if let Some(lf) = lora {
        if let Some(base) = weight_key.strip_suffix(".weight") {
            let candidates = [
                (format!("diffusion_model.{base}.lora_A.weight"), format!("diffusion_model.{base}.lora_B.weight"), format!("diffusion_model.{base}.alpha")),
                (format!("{base}.lora_A.weight"), format!("{base}.lora_B.weight"), format!("{base}.alpha")),
            ];
            for (a_key, b_key, alpha_key) in candidates {
                if lf.has(&a_key) && lf.has(&b_key) {
                    let (a_shape, a) = lf.read_f32(&a_key)?;
                    let (b_shape, b) = lf.read_f32(&b_key)?;
                    let rank = a_shape[0];
                    let in_dim = a_shape[1];
                    let out_dim = b_shape[0];
                    if b_shape[1] != rank || shape[0] != out_dim || shape[1] != in_dim {
                        return Err(format!(
                            "LoRA shape mismatch on {weight_key}: base={shape:?} A={a_shape:?} B={b_shape:?}"
                        ));
                    }
                    let alpha = if lf.has(&alpha_key) {
                        lf.read_f32(&alpha_key)?.1[0]
                    } else {
                        rank as f32
                    };
                    let scale = lora_scale * (alpha / rank as f32);
                    w.par_chunks_mut(in_dim).enumerate().for_each(|(o, w_row)| {
                        let b_row = &b[o * rank..(o + 1) * rank];
                        for r in 0..rank {
                            let br = b_row[r] * scale;
                            if br == 0.0 {
                                continue;
                            }
                            let a_row = &a[r * in_dim..(r + 1) * in_dim];
                            for k in 0..in_dim {
                                w_row[k] += br * a_row[k];
                            }
                        }
                    });
                    break;
                }
            }
        }
    }
    Ok((shape, w))
}

pub fn convert_transformer(
    st_path: &Path,
    out_dir: &Path,
    variant: &str,
    attn_quant: QuantMode,
    ffn_quant: QuantMode,
    lora_path: Option<&Path>,
    lora_scale: f32,
) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    println!(
        "[h3video-convert] Converting transformer/{variant} from {} (attn={:?}, ffn={:?}, lora={:?}, scale={})",
        st_path.display(),
        attn_quant,
        ffn_quant,
        lora_path.map(|p| p.display().to_string()),
        lora_scale
    );
    let st = SafeTensorsFile::open(st_path)?;
    let lora_st = match lora_path {
        Some(p) => Some(SafeTensorsFile::open(p)?),
        None => None,
    };
    let lora = lora_st.as_ref();

    let var_dir = out_dir.join("transformer").join(variant);
    let fixed_dir = var_dir.join("fixed-build");
    fs::create_dir_all(&fixed_dir).map_err(|e| format!("mkdir {}: {e}", fixed_dir.display()))?;

    // 1. Export adaln_t_table.bin ([grid_len: u32, t_dim: u32] + FP32 table)
    let (t_shape, t_table) = st.read_f32("adaln_t_table")?;
    if t_shape.len() != 2 {
        return Err(format!("expected 2D adaln_t_table, got {t_shape:?}"));
    }
    let grid_len = t_shape[0] as u32;
    let t_dim = t_shape[1] as u32;
    {
        let table_path = fixed_dir.join("adaln_t_table.bin");
        let mut f = File::create(&table_path)
            .map_err(|e| format!("create {}: {e}", table_path.display()))?;
        f.write_all(&grid_len.to_le_bytes()).map_err(|e| e.to_string())?;
        f.write_all(&t_dim.to_le_bytes()).map_err(|e| e.to_string())?;
        let mut buf = Vec::with_capacity(t_table.len() * 4);
        for &v in &t_table {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        f.write_all(&buf).map_err(|e| e.to_string())?;
        println!(
            "  wrote {} ([{grid_len}, {t_dim}], {} bytes)",
            table_path.display(),
            8 + buf.len()
        );
    }

    // 2. Build fixed-build/modulations.ncnn.{param,bin}
    {
        let mut g = NcnnGraph::create(fixed_dir.join("modulations.ncnn.bin"))?;
        g.add_input("time_features", "time_features");
        g.add_layer(
            "Crop",
            "slice_t_curve",
            &["time_features"],
            &["t_curve"],
            &format!("-23309=1,0 -23310=1,{t_dim} -23311=1,1 31=4"),
        );
        g.add_layer(
            "Packing",
            "cast_adaln_input",
            &["t_curve"],
            &["adaln_input"],
            "0=1 2=1 3=5",
        );
        let splits = g.add_split("graph_split_0", "adaln_input", NUM_BLOCKS + 1);
        for i in 0..NUM_BLOCKS {
            let (_, w) = st.read_f32(&format!("blocks.{i}.adaln_proj.linear.weight"))?;
            let (_, b) = st.read_f32(&format!("blocks.{i}.adaln_proj.linear.bias"))?;
            g.add_gemm(
                &format!("s{}_gemm_0", i + 1),
                &splits[i],
                &format!("adaln_{i:02}_raw"),
                ADALN_BLOCK_OUT,
                t_dim as usize,
                &w,
                Some(&b),
                true,
            )?;
        }
        let (_, fw) = st.read_f32("final_layer.adaln_proj.linear.weight")?;
        let (_, fb) = st.read_f32("final_layer.adaln_proj.linear.bias")?;
        g.add_gemm(
            "s51_gemm_0",
            &splits[NUM_BLOCKS],
            "final_raw",
            ADALN_FINAL_OUT,
            t_dim as usize,
            &fw,
            Some(&fb),
            true,
        )?;
        g.finish(fixed_dir.join("modulations.ncnn.param"))?;
        println!("  wrote modulations.ncnn.{{param,bin}}");
    }

    // 3. Build transformer-core.ncnn.{param,bin}
    let mut g = NcnnGraph::create(var_dir.join("transformer-core.ncnn.bin"))?;

    // Inputs & fanouts (exact match to fl2va_transformer-core.ncnn.param)
    g.add_input("video", "video");
    let video_splits = g.add_split("graph_split_0", "video", 3);
    g.add_input("audio", "audio");
    g.add_input("text", "text");
    let text_splits = g.add_split("graph_split_3", "text", 3);
    g.add_input("adaln_selector", "adaln_selector");
    let adaln_sel_splits = g.add_split("graph_split_6", "adaln_selector", NUM_BLOCKS);
    g.add_input("time_selector", "time_selector");
    g.add_input("cos", "cos");
    let cos_splits = g.add_split("graph_split_56", "cos", NUM_BLOCKS);
    g.add_input("sin", "sin");
    let sin_splits = g.add_split("graph_split_106", "sin", NUM_BLOCKS);

    // s0: video_patch_proj (FP32 forced)
    {
        let (_, w) = st.read_f32("video_patch_proj.weight")?;
        let (_, b) = st.read_f32("video_patch_proj.bias")?;
        g.add_gemm_fp32_forced(
            "s0_gemm_0",
            &video_splits[0],
            "video_features",
            HIDDEN_DIM,
            VIDEO_PATCH_DIM,
            &w,
            &b,
        )?;
    }

    // s1: audio_patch_proj (FP32 forced)
    {
        let (_, w) = st.read_f32("audio_patch_proj.weight")?;
        let (_, b) = st.read_f32("audio_patch_proj.bias")?;
        g.add_gemm_fp32_forced(
            "s1_gemm_0",
            "audio",
            "audio_features",
            HIDDEN_DIM,
            AUDIO_PATCH_DIM,
            &w,
            &b,
        )?;
    }

    // s2: condition_proj (BF16)
    {
        g.add_layer(
            "Split",
            "s2_splitncnn_0",
            &[&text_splits[0]],
            &["s2_1", "s2_2"],
            "",
        );
        let (_, w) = st.read_f32("condition_proj.weight")?;
        let (_, b) = st.read_f32("condition_proj.bias")?;
        g.add_gemm(
            "s2_gemm_0",
            "s2_1",
            "text_features",
            HIDDEN_DIM,
            TEXT_IN_DIM,
            &w,
            Some(&b),
            true,
        )?;
    }

    // s3, s4: token_refiner.blocks.0..1
    let mut refiner_in = "text_features".to_string();
    for b in 0..NUM_REFINER_BLOCKS {
        let s = format!("s{}", b + 3);
        let p = format!("token_refiner.blocks.{b}");
        let out_name = format!("refined_{b}");

        g.add_layer(
            "Split",
            &format!("{s}_splitncnn_0"),
            &[&refiner_in],
            &[&format!("{s}_1"), &format!("{s}_2")],
            "",
        );
        let (_, n1) = st.read_f32(&format!("{p}.norm1.weight"))?;
        g.add_rmsnorm(
            &format!("{s}_rmsn_6"),
            &format!("{s}_2"),
            &format!("{s}_3"),
            HIDDEN_DIM,
            1e-5,
            &n1,
        )?;
        g.add_layer(
            "Split",
            &format!("{s}_splitncnn_1"),
            &[&format!("{s}_3")],
            &[&format!("{s}_4"), &format!("{s}_5"), &format!("{s}_6")],
            "",
        );

        let (_, qkv) = read_weight_with_lora(&st, lora, lora_scale, &format!("{p}.attn.qkv_proj.weight"))?;
        let chunk = QKV_DIM * HIDDEN_DIM;
        let (wq, wk, wv) = (&qkv[0..chunk], &qkv[chunk..2 * chunk], &qkv[2 * chunk..3 * chunk]);

        // Q
        g.add_linear_no_bias(
            &format!("{s}_gemm_0"),
            &format!("{s}_6"),
            &format!("{s}_7"),
            QKV_DIM,
            HIDDEN_DIM,
            wq,
            attn_quant,
        )?;
        g.add_layer(
            "Reshape",
            &format!("{s}_reshape_11"),
            &[&format!("{s}_7")],
            &[&format!("{s}_8")],
            "6=\"128,56,0h\"",
        );
        let (_, qn) = st.read_f32(&format!("{p}.attn.q_norm.weight"))?;
        g.add_rmsnorm(
            &format!("{s}_rmsn_7"),
            &format!("{s}_8"),
            &format!("{s}_9"),
            128,
            1e-5,
            &qn,
        )?;
        g.add_layer(
            "Permute",
            &format!("{s}_transpose_15"),
            &[&format!("{s}_9")],
            &[&format!("{s}_10")],
            "0=2",
        );

        // K
        g.add_linear_no_bias(
            &format!("{s}_gemm_1"),
            &format!("{s}_5"),
            &format!("{s}_11"),
            QKV_DIM,
            HIDDEN_DIM,
            wk,
            attn_quant,
        )?;
        g.add_layer(
            "Reshape",
            &format!("{s}_reshape_12"),
            &[&format!("{s}_11")],
            &[&format!("{s}_12")],
            "6=\"128,56,0h\"",
        );
        let (_, kn) = st.read_f32(&format!("{p}.attn.k_norm.weight"))?;
        g.add_rmsnorm(
            &format!("{s}_rmsn_8"),
            &format!("{s}_12"),
            &format!("{s}_13"),
            128,
            1e-5,
            &kn,
        )?;
        g.add_layer(
            "Permute",
            &format!("{s}_transpose_16"),
            &[&format!("{s}_13")],
            &[&format!("{s}_14")],
            "0=2",
        );

        // V
        g.add_linear_no_bias(
            &format!("{s}_gemm_2"),
            &format!("{s}_4"),
            &format!("{s}_15"),
            QKV_DIM,
            HIDDEN_DIM,
            wv,
            attn_quant,
        )?;
        g.add_layer(
            "Reshape",
            &format!("{s}_reshape_13"),
            &[&format!("{s}_15")],
            &[&format!("{s}_16")],
            "6=\"128,56,0h\"",
        );
        g.add_layer(
            "Permute",
            &format!("{s}_transpose_17"),
            &[&format!("{s}_16")],
            &[&format!("{s}_17")],
            "0=2",
        );

        // SDPA + out_proj
        g.add_layer(
            "SDPA",
            &format!("{s}_sdpa_19"),
            &[&format!("{s}_10"), &format!("{s}_14"), &format!("{s}_17")],
            &[&format!("{s}_18")],
            "5=0",
        );
        g.add_layer(
            "Permute",
            &format!("{s}_transpose_18"),
            &[&format!("{s}_18")],
            &[&format!("{s}_19")],
            "0=2",
        );
        g.add_layer(
            "Reshape",
            &format!("{s}_reshape_14"),
            &[&format!("{s}_19")],
            &[&format!("{s}_20")],
            "6=\"7168,0c\"",
        );
        let (_, wo) = read_weight_with_lora(&st, lora, lora_scale, &format!("{p}.attn.out_proj.weight"))?;
        g.add_linear_no_bias(
            &format!("{s}_gemm_3"),
            &format!("{s}_20"),
            &format!("{s}_21"),
            HIDDEN_DIM,
            QKV_DIM,
            &wo,
            attn_quant,
        )?;
        g.add_layer(
            "BinaryOp",
            &format!("{s}_add_0"),
            &[&format!("{s}_1"), &format!("{s}_21")],
            &[&format!("{s}_22")],
            "0=0",
        );

        // MLP
        g.add_layer(
            "Split",
            &format!("{s}_splitncnn_2"),
            &[&format!("{s}_22")],
            &[&format!("{s}_23"), &format!("{s}_24")],
            "",
        );
        let (_, n2) = st.read_f32(&format!("{p}.norm2.weight"))?;
        g.add_rmsnorm(
            &format!("{s}_rmsn_9"),
            &format!("{s}_24"),
            &format!("{s}_25"),
            HIDDEN_DIM,
            1e-5,
            &n2,
        )?;
        let (_, fc1_raw) = read_weight_with_lora(&st, lora, lora_scale, &format!("{p}.mlp.fc1.weight"))?;
        let fc1 = swap_swiglu_halves(&fc1_raw, MLP_DIM, HIDDEN_DIM);
        g.add_linear_no_bias(
            &format!("{s}_gemm_4"),
            &format!("{s}_25"),
            &format!("{s}_26"),
            2 * MLP_DIM,
            HIDDEN_DIM,
            &fc1,
            ffn_quant,
        )?;
        g.add_layer(
            "Slice",
            &format!("{s}_chunk_0"),
            &[&format!("{s}_26")],
            &[&format!("{s}_27"), &format!("{s}_28")],
            "-23300=2,-233,-233 1=1",
        );
        g.add_layer(
            "Swish",
            &format!("{s}_silu_10"),
            &[&format!("{s}_28")],
            &[&format!("{s}_29")],
            "",
        );
        g.add_layer(
            "BinaryOp",
            &format!("{s}_mul_1"),
            &[&format!("{s}_27"), &format!("{s}_29")],
            &[&format!("{s}_30")],
            "0=2",
        );
        let (_, fc2) = read_weight_with_lora(&st, lora, lora_scale, &format!("{p}.mlp.fc2.weight"))?;
        g.add_linear_no_bias(
            &format!("{s}_gemm_5"),
            &format!("{s}_30"),
            &format!("{s}_31"),
            HIDDEN_DIM,
            MLP_DIM,
            &fc2,
            ffn_quant,
        )?;
        g.add_layer(
            "BinaryOp",
            &format!("{s}_add_2"),
            &[&format!("{s}_23"), &format!("{s}_31")],
            &[&out_name],
            "0=0",
        );
        refiner_in = out_name;
    }

    // s5: token_refiner.final_norm + pack modalities
    {
        let (_, fn_w) = st.read_f32("token_refiner.final_norm.weight")?;
        g.add_rmsnorm(
            "s5_rmsn_0",
            &refiner_in,
            "refined_text",
            HIDDEN_DIM,
            1e-5,
            &fn_w,
        )?;
        g.add_layer(
            "Packing",
            "cast_video_bf16",
            &["video_features"],
            &["video_bf16"],
            "0=1 2=1 3=5",
        );
        g.add_layer(
            "Packing",
            "cast_audio_bf16",
            &["audio_features"],
            &["audio_bf16"],
            "0=1 2=1 3=5",
        );
        g.add_layer(
            "Concat",
            "pack_modalities",
            &["refined_text", "video_bf16", "audio_bf16"],
            &["hidden_0"],
            "0=0",
        );
    }

    // Scale bias constant construction (+1.0 on scale slots, exact match to official param)
    g.add_input("adaln_00_raw", "adaln_00_raw");
    g.add_layer(
        "Split",
        "scale_bias_source",
        &["adaln_00_raw"],
        &["scale_bias_seed_source", "scale_bias_first_table"],
        "",
    );
    g.add_layer(
        "Crop",
        "scale_bias_seed",
        &["scale_bias_seed_source"],
        &["scale_bias_seed"],
        "-23309=2,0,0 -23310=2,1,1 -23311=2,0,1",
    );
    g.add_layer(
        "Padding",
        "scale_bias_pad",
        &["scale_bias_seed"],
        &["scale_bias_pad"],
        "3=5376 5=1.0",
    );
    g.add_layer(
        "Crop",
        "scale_bias_ones",
        &["scale_bias_pad"],
        &["scale_bias_ones"],
        "-23309=1,1 -23310=1,5377 -23311=1,1",
    );
    g.add_layer(
        "Split",
        "scale_bias_ones_split",
        &["scale_bias_ones"],
        &["scale_bias_main_ones", "scale_bias_final_ones"],
        "",
    );
    g.add_layer(
        "Padding",
        "scale_bias_half",
        &["scale_bias_main_ones"],
        &["scale_bias_half"],
        "2=5376 3=5376",
    );
    g.add_layer(
        "Split",
        "scale_bias_half_split",
        &["scale_bias_half"],
        &["scale_bias_half0", "scale_bias_half1"],
        "",
    );
    g.add_layer(
        "Concat",
        "scale_bias_main",
        &["scale_bias_half0", "scale_bias_half1"],
        &["scale_bias_main"],
        "0=1",
    );
    g.add_layer(
        "Padding",
        "scale_bias_final",
        &["scale_bias_final_ones"],
        &["scale_bias_final"],
        "2=5376",
    );
    let scale_bias_tops: Vec<String> = (0..NUM_BLOCKS)
        .map(|i| format!("scale_bias_adaln_{i:02}"))
        .collect();
    let scale_bias_refs: Vec<&str> = scale_bias_tops.iter().map(|s| s.as_str()).collect();
    g.add_layer(
        "Split",
        "scale_bias_fanout",
        &["scale_bias_main"],
        &scale_bias_refs,
        "",
    );

    // s6..s55: 50 main DiT blocks
    for i in 0..NUM_BLOCKS {
        let s = format!("s{}", i + 6);
        let p = format!("blocks.{i}");
        let h_in = format!("hidden_{i}");
        let h_out = format!("hidden_{}", i + 1);
        let adaln_in = if i == 0 {
            "scale_bias_first_table".to_string()
        } else {
            let name = format!("adaln_{i:02}_raw");
            g.add_input(&name, &name);
            name
        };

        let exp = format!("adaln_{i:02}_expanded");
        g.add_layer(
            "Gemm",
            &exp,
            &[&adaln_sel_splits[i], &adaln_in, &scale_bias_tops[i]],
            &[&exp],
            "2=0 3=0",
        );
        let sa = format!("adaln_{i:02}_sa");
        let ga = format!("adaln_{i:02}_ga");
        let sf = format!("adaln_{i:02}_sf");
        let gf = format!("adaln_{i:02}_gf");
        g.add_layer(
            "Slice",
            &format!("adaln_{i:02}_params"),
            &[&exp],
            &[&sa, &format!("{s}_16"), &ga, &sf, &format!("{s}_50"), &gf],
            "-23300=6,5376,5376,5376,5376,5376,5376 1=1",
        );

        g.add_layer(
            "Split",
            &format!("{s}_splitncnn_0"),
            &[&h_in],
            &[&format!("{s}_1"), &format!("{s}_2")],
            "",
        );
        g.add_layer(
            "Split",
            &format!("{s}_splitncnn_1"),
            &[&cos_splits[i]],
            &[&format!("{s}_4"), &format!("{s}_5")],
            "",
        );
        g.add_layer(
            "Split",
            &format!("{s}_splitncnn_2"),
            &[&sin_splits[i]],
            &[&format!("{s}_7"), &format!("{s}_8")],
            "",
        );

        let (_, n1) = st.read_f32(&format!("{p}.norm1.weight"))?;
        g.add_rmsnorm(
            &format!("{s}_rmsn_6"),
            &format!("{s}_2"),
            &format!("{s}_15"),
            HIDDEN_DIM,
            1e-5,
            &n1,
        )?;
        g.add_layer(
            "BinaryOp",
            &format!("{s}_mul_1"),
            &[&format!("{s}_15"), &format!("{s}_16")],
            &[&format!("{s}_17")],
            "0=2",
        );
        g.add_layer(
            "BinaryOp",
            &format!("{s}_add_2"),
            &[&format!("{s}_17"), &sa],
            &[&format!("{s}_18")],
            "0=0",
        );
        g.add_layer(
            "Split",
            &format!("{s}_splitncnn_3"),
            &[&format!("{s}_18")],
            &[&format!("{s}_19"), &format!("{s}_20"), &format!("{s}_21")],
            "",
        );

        let (_, qkv) = read_weight_with_lora(&st, lora, lora_scale, &format!("{p}.attn.qkv_proj.weight"))?;
        let chunk = QKV_DIM * HIDDEN_DIM;
        let (wq, wk, wv) = (&qkv[0..chunk], &qkv[chunk..2 * chunk], &qkv[2 * chunk..3 * chunk]);

        // Q
        g.add_linear_no_bias(
            &format!("{s}_gemm_0"),
            &format!("{s}_21"),
            &format!("{s}_22"),
            QKV_DIM,
            HIDDEN_DIM,
            wq,
            attn_quant,
        )?;
        g.add_layer(
            "Reshape",
            &format!("{s}_reshape_11"),
            &[&format!("{s}_22")],
            &[&format!("{s}_23")],
            "6=\"128,56,0h\"",
        );
        let (_, qn) = st.read_f32(&format!("{p}.attn.q_norm.weight"))?;
        g.add_rmsnorm(
            &format!("{s}_rmsn_7"),
            &format!("{s}_23"),
            &format!("{s}_24"),
            128,
            1e-5,
            &qn,
        )?;
        g.add_layer(
            "Permute",
            &format!("{s}_transpose_15"),
            &[&format!("{s}_24")],
            &[&format!("{s}_25")],
            "0=2",
        );

        // K
        g.add_linear_no_bias(
            &format!("{s}_gemm_1"),
            &format!("{s}_20"),
            &format!("{s}_26"),
            QKV_DIM,
            HIDDEN_DIM,
            wk,
            attn_quant,
        )?;
        g.add_layer(
            "Reshape",
            &format!("{s}_reshape_12"),
            &[&format!("{s}_26")],
            &[&format!("{s}_27")],
            "6=\"128,56,0h\"",
        );
        let (_, kn) = st.read_f32(&format!("{p}.attn.k_norm.weight"))?;
        g.add_rmsnorm(
            &format!("{s}_rmsn_8"),
            &format!("{s}_27"),
            &format!("{s}_28"),
            128,
            1e-5,
            &kn,
        )?;
        g.add_layer(
            "Permute",
            &format!("{s}_transpose_16"),
            &[&format!("{s}_28")],
            &[&format!("{s}_29")],
            "0=2",
        );

        // V
        g.add_linear_no_bias(
            &format!("{s}_gemm_2"),
            &format!("{s}_19"),
            &format!("{s}_30"),
            QKV_DIM,
            HIDDEN_DIM,
            wv,
            attn_quant,
        )?;
        g.add_layer(
            "Reshape",
            &format!("{s}_reshape_13"),
            &[&format!("{s}_30")],
            &[&format!("{s}_31")],
            "6=\"128,56,0h\"",
        );
        g.add_layer(
            "Permute",
            &format!("{s}_transpose_17"),
            &[&format!("{s}_31")],
            &[&format!("{s}_32")],
            "0=2",
        );

        // Partial RoPE (96 of 128 dims, split-half 0=0)
        g.add_layer(
            "Slice",
            &format!("{s}_tensor_split_0"),
            &[&format!("{s}_25")],
            &[&format!("{s}_33"), &format!("{s}_34")],
            "-23300=2,96,-233 1=2",
        );
        g.add_layer(
            "RotaryEmbed",
            &format!("{s}_rope_0"),
            &[&format!("{s}_33"), &format!("{s}_5"), &format!("{s}_8")],
            &[&format!("{s}_35")],
            "0=0",
        );
        g.add_layer(
            "Concat",
            &format!("{s}_cat_0"),
            &[&format!("{s}_35"), &format!("{s}_34")],
            &[&format!("{s}_36")],
            "0=2",
        );

        g.add_layer(
            "Slice",
            &format!("{s}_tensor_split_1"),
            &[&format!("{s}_29")],
            &[&format!("{s}_37"), &format!("{s}_38")],
            "-23300=2,96,-233 1=2",
        );
        g.add_layer(
            "RotaryEmbed",
            &format!("{s}_rope_1"),
            &[&format!("{s}_37"), &format!("{s}_4"), &format!("{s}_7")],
            &[&format!("{s}_39")],
            "0=0",
        );
        g.add_layer(
            "Concat",
            &format!("{s}_cat_1"),
            &[&format!("{s}_39"), &format!("{s}_38")],
            &[&format!("{s}_40")],
            "0=2",
        );

        // SDPA + out_proj
        g.add_layer(
            "SDPA",
            &format!("{s}_sdpa_19"),
            &[&format!("{s}_36"), &format!("{s}_40"), &format!("{s}_32")],
            &[&format!("{s}_41")],
            "5=0",
        );
        g.add_layer(
            "Permute",
            &format!("{s}_transpose_18"),
            &[&format!("{s}_41")],
            &[&format!("{s}_42")],
            "0=2",
        );
        g.add_layer(
            "Reshape",
            &format!("{s}_reshape_14"),
            &[&format!("{s}_42")],
            &[&format!("{s}_43")],
            "6=\"7168,0c\"",
        );
        let (_, wo) = read_weight_with_lora(&st, lora, lora_scale, &format!("{p}.attn.out_proj.weight"))?;
        g.add_linear_no_bias(
            &format!("{s}_gemm_3"),
            &format!("{s}_43"),
            &format!("{s}_44"),
            HIDDEN_DIM,
            QKV_DIM,
            &wo,
            attn_quant,
        )?;
        g.add_layer(
            "BinaryOp",
            &format!("{s}_mul_3"),
            &[&ga, &format!("{s}_44")],
            &[&format!("{s}_45")],
            "0=2",
        );
        g.add_layer(
            "BinaryOp",
            &format!("{s}_add_4"),
            &[&format!("{s}_1"), &format!("{s}_45")],
            &[&format!("{s}_46")],
            "0=0",
        );

        // MLP (tileable by H3TransformerTiles!)
        g.add_layer(
            "Split",
            &format!("{s}_splitncnn_4"),
            &[&format!("{s}_46")],
            &[&format!("{s}_47"), &format!("{s}_48")],
            "",
        );
        let (_, n2) = st.read_f32(&format!("{p}.norm2.weight"))?;
        g.add_rmsnorm(
            &format!("{s}_rmsn_9"),
            &format!("{s}_48"),
            &format!("{s}_49"),
            HIDDEN_DIM,
            1e-5,
            &n2,
        )?;
        g.add_layer(
            "BinaryOp",
            &format!("{s}_mul_6"),
            &[&format!("{s}_49"), &format!("{s}_50")],
            &[&format!("{s}_51")],
            "0=2",
        );
        g.add_layer(
            "BinaryOp",
            &format!("{s}_add_7"),
            &[&format!("{s}_51"), &sf],
            &[&format!("{s}_52")],
            "0=0",
        );
        let (_, fc1_raw) = read_weight_with_lora(&st, lora, lora_scale, &format!("{p}.mlp.fc1.weight"))?;
        let fc1 = swap_swiglu_halves(&fc1_raw, MLP_DIM, HIDDEN_DIM);
        g.add_linear_no_bias(
            &format!("{s}_gemm_4"),
            &format!("{s}_52"),
            &format!("{s}_53"),
            2 * MLP_DIM,
            HIDDEN_DIM,
            &fc1,
            ffn_quant,
        )?;
        g.add_layer(
            "Slice",
            &format!("{s}_chunk_0"),
            &[&format!("{s}_53")],
            &[&format!("{s}_54"), &format!("{s}_55")],
            "-23300=2,-233,-233 1=1",
        );
        g.add_layer(
            "Swish",
            &format!("{s}_silu_10"),
            &[&format!("{s}_55")],
            &[&format!("{s}_56")],
            "",
        );
        g.add_layer(
            "BinaryOp",
            &format!("{s}_mul_8"),
            &[&format!("{s}_54"), &format!("{s}_56")],
            &[&format!("{s}_57")],
            "0=2",
        );
        let (_, fc2) = read_weight_with_lora(&st, lora, lora_scale, &format!("{p}.mlp.fc2.weight"))?;
        g.add_linear_no_bias(
            &format!("{s}_gemm_5"),
            &format!("{s}_57"),
            &format!("{s}_58"),
            HIDDEN_DIM,
            MLP_DIM,
            &fc2,
            ffn_quant,
        )?;
        g.add_layer(
            "BinaryOp",
            &format!("{s}_mul_9"),
            &[&gf, &format!("{s}_58")],
            &[&format!("{s}_59")],
            "0=2",
        );
        g.add_layer(
            "BinaryOp",
            &format!("{s}_add_10"),
            &[&format!("{s}_47"), &format!("{s}_59")],
            &[&h_out],
            "0=0",
        );

        if (i + 1) % 10 == 0 {
            println!("  transformer/{variant}: converted block {}/{NUM_BLOCKS}", i + 1);
        }
    }

    // Final layer + video/audio velocity heads
    g.add_input("final_raw", "final_raw");
    g.add_layer(
        "Gemm",
        "final_expanded",
        &["time_selector", "final_raw", "scale_bias_final"],
        &["final_expanded"],
        "2=0 3=0",
    );
    g.add_layer(
        "Slice",
        "final_params",
        &["final_expanded"],
        &["final_shift", "s56_4"],
        "-23300=2,5376,5376 1=1",
    );
    let (_, fn_w) = st.read_f32("final_layer.norm.weight")?;
    g.add_rmsnorm(
        "s56_rmsn_0",
        "hidden_50",
        "s56_3",
        HIDDEN_DIM,
        1e-5,
        &fn_w,
    )?;
    g.add_layer(
        "BinaryOp",
        "s56_mul_1",
        &["s56_3", "s56_4"],
        &["s56_5"],
        "0=2",
    );
    g.add_layer(
        "BinaryOp",
        "s56_add_2",
        &["s56_5", "final_shift"],
        &["output_features"],
        "0=0",
    );
    let out_splits = g.add_split("graph_split_156", "output_features", 2);
    g.add_layer(
        "Crop",
        "video_rows",
        &[&out_splits[0], &text_splits[1], &video_splits[1]],
        &["video_hidden"],
        "19=\"1h\" 20=\"+(1h,2h)\" 21=\"0\"",
    );
    g.add_layer(
        "Crop",
        "audio_rows",
        &[&out_splits[1], &text_splits[2], &video_splits[2]],
        &["audio_hidden"],
        "19=\"+(1h,2h)\" 20=\"0h\" 21=\"0\"",
    );
    g.add_layer(
        "Packing",
        "cast_video_fp32",
        &["video_hidden"],
        &["video_fp32"],
        "0=1 2=5 3=1",
    );
    {
        let (_, w) = st.read_f32("final_layer.video_out.weight")?;
        let (_, b) = st.read_f32("final_layer.video_out.bias")?;
        g.add_gemm_fp32_forced(
            "s57_gemm_0",
            "video_fp32",
            "video_velocity",
            VIDEO_PATCH_DIM,
            HIDDEN_DIM,
            &w,
            &b,
        )?;
    }
    g.add_layer(
        "Packing",
        "cast_audio_fp32",
        &["audio_hidden"],
        &["audio_fp32"],
        "0=1 2=5 3=1",
    );
    {
        let (_, w) = st.read_f32("final_layer.audio_out.weight")?;
        let (_, b) = st.read_f32("final_layer.audio_out.bias")?;
        g.add_gemm_fp32_forced(
            "s58_gemm_0",
            "audio_fp32",
            "audio_velocity",
            AUDIO_PATCH_DIM,
            HIDDEN_DIM,
            &w,
            &b,
        )?;
    }

    g.finish(var_dir.join("transformer-core.ncnn.param"))?;
    println!(
        "[h3video-convert] transformer/{variant} done in {:.1}s",
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}
