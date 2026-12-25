use crate::ncnn_writer::{NcnnGraph, QuantMode};
use crate::safetensors::SafeTensorsFile;
use serde::Deserialize;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

const MODEL_DIM: usize = 2560;
const HEAD_DIM: usize = 128;
const WINDOW_SIZE: usize = 31;

#[derive(Debug, Deserialize)]
pub struct TransformerConfig {
    pub num_visual_blocks: usize,
    pub model_dim: usize,
    pub baked_timesteps: Vec<f32>,
    pub flash_layout: Vec<[usize; 2]>,
}

/// Partition 47 blocks into 4 balanced Vulkan subgraphs so each vkQueueSubmit stays < 0.5s
/// (zero Windows WDDM TDR risk even at 4K) while keeping total VRAM tiny (~1.95 GB in Q8_SQ).
const SUBGRAPH_RANGES: [(usize, usize, bool, bool); 4] = [
    (0, 12, true, false),   // dit_0: visual_embeddings + blocks 0..12
    (12, 24, false, false), // dit_1: blocks 12..24
    (24, 35, false, false), // dit_2: blocks 24..35
    (35, 47, false, true),  // dit_3: bridge + blocks 35..47 + out_layer
];

pub fn convert_transformer(
    st: &SafeTensorsFile,
    cfg: &TransformerConfig,
    out_dir: &Path,
    quant: QuantMode,
) -> Result<(), String> {
    if cfg.num_visual_blocks != 47 || cfg.model_dim != MODEL_DIM || cfg.flash_layout.len() != 47 {
        return Err(format!(
            "expected Kandinsky-ImageSR-2.0-Flash (47 blocks, model_dim=2560), got {} blocks, dim={}",
            cfg.num_visual_blocks, cfg.model_dim
        ));
    }

    let tr_dir = out_dir.join("transformer");
    fs::create_dir_all(&tr_dir).map_err(|e| format!("create dir {}: {e}", tr_dir.display()))?;

    let num_t = cfg.baked_timesteps.len();

    // 1. Write transformer/tables.bin (all 26 timesteps' baked modulation tables + folded biases + out_mod_table)
    {
        let tables_path = tr_dir.join("tables.bin");
        let f = File::create(&tables_path)
            .map_err(|e| format!("create {}: {e}", tables_path.display()))?;
        let mut w = BufWriter::with_capacity(8 * 1024 * 1024, f);

        w.write_all(b"KSR1").map_err(|e| e.to_string())?;
        w.write_all(&1u32.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(num_t as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(cfg.num_visual_blocks as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(MODEL_DIM as u32).to_le_bytes()).map_err(|e| e.to_string())?;

        for &t in &cfg.baked_timesteps {
            w.write_all(&t.to_le_bytes()).map_err(|e| e.to_string())?;
        }

        // Per block: 7 rows * MODEL_DIM floats for each timestep t in 0..num_t:
        // [shift_a, scale_a + 1.0, gate_a, xattn_bias + gate_a * out_layer.bias, shift_f, scale_f + 1.0, gate_f]
        for b in 0..cfg.num_visual_blocks {
            let (_, vmod) = st.read_f32(&format!("visual_transformer_blocks.{b}.visual_modulation_table"))?;
            let (_, xbias) = st.read_f32(&format!("visual_transformer_blocks.{b}.xattn_bias_table"))?;
            let (_, out_bias) = st.read_f32(&format!("visual_transformer_blocks.{b}.self_attention.out_layer.bias"))?;
            assert_eq!(vmod.len(), num_t * 6 * MODEL_DIM);
            assert_eq!(xbias.len(), num_t * MODEL_DIM);
            assert_eq!(out_bias.len(), MODEL_DIM);

            for t in 0..num_t {
                let mb = &vmod[t * 6 * MODEL_DIM..(t + 1) * 6 * MODEL_DIM];
                let xb = &xbias[t * MODEL_DIM..(t + 1) * MODEL_DIM];
                let shift_a = &mb[0..MODEL_DIM];
                let scale_a = &mb[MODEL_DIM..2 * MODEL_DIM];
                let gate_a = &mb[2 * MODEL_DIM..3 * MODEL_DIM];
                let shift_f = &mb[3 * MODEL_DIM..4 * MODEL_DIM];
                let scale_f = &mb[4 * MODEL_DIM..5 * MODEL_DIM];
                let gate_f = &mb[5 * MODEL_DIM..6 * MODEL_DIM];

                let mut row_buf = Vec::with_capacity(7 * MODEL_DIM * 4);
                for &v in shift_a { row_buf.extend_from_slice(&v.to_le_bytes()); }
                for &v in scale_a { row_buf.extend_from_slice(&(v + 1.0f32).to_le_bytes()); }
                for &v in gate_a { row_buf.extend_from_slice(&v.to_le_bytes()); }
                for c in 0..MODEL_DIM {
                    let folded = xb[c] + gate_a[c] * out_bias[c];
                    row_buf.extend_from_slice(&folded.to_le_bytes());
                }
                for &v in shift_f { row_buf.extend_from_slice(&v.to_le_bytes()); }
                for &v in scale_f { row_buf.extend_from_slice(&(v + 1.0f32).to_le_bytes()); }
                for &v in gate_f { row_buf.extend_from_slice(&v.to_le_bytes()); }
                w.write_all(&row_buf).map_err(|e| e.to_string())?;
            }
        }

        // bridge_bias [MODEL_DIM]
        let (_, bridge_bias) = st.read_f32("bridge_bias")?;
        assert_eq!(bridge_bias.len(), MODEL_DIM);
        for &v in &bridge_bias {
            w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
        }

        // Precompute out_mod_table [num_t][2 * MODEL_DIM] = (out_shift, out_scale + 1.0)
        // from out_layer.modulation.out_layer(silu(time_embed_table[t]))
        let (_, te_tab) = st.read_f32("time_embed_table")?;
        let (_, om_w) = st.read_f32("out_layer.modulation.out_layer.weight")?;
        let (_, om_b) = st.read_f32("out_layer.modulation.out_layer.bias")?;
        let time_dim = te_tab.len() / num_t;
        assert_eq!(om_w.len(), 2 * MODEL_DIM * time_dim);
        assert_eq!(om_b.len(), 2 * MODEL_DIM);

        for t in 0..num_t {
            let te = &te_tab[t * time_dim..(t + 1) * time_dim];
            let silu_te: Vec<f32> = te.iter().map(|&x| x / (1.0f32 + (-x).exp())).collect();
            let mut m = vec![0.0f32; 2 * MODEL_DIM];
            for row in 0..(2 * MODEL_DIM) {
                let wr = &om_w[row * time_dim..(row + 1) * time_dim];
                let mut acc = om_b[row] as f64;
                for k in 0..time_dim {
                    acc += (wr[k] as f64) * (silu_te[k] as f64);
                }
                m[row] = acc as f32;
            }
            for c in 0..MODEL_DIM {
                w.write_all(&m[c].to_le_bytes()).map_err(|e| e.to_string())?;
            }
            for c in 0..MODEL_DIM {
                w.write_all(&(m[MODEL_DIM + c] + 1.0f32).to_le_bytes()).map_err(|e| e.to_string())?;
            }
        }

        w.flush().map_err(|e| e.to_string())?;
        println!("  [OK] {}", tables_path.display());
    }

    // 2. Convert 4 DiT subgraphs
    for (sg_idx, &(b_start, b_end, has_in, has_out)) in SUBGRAPH_RANGES.iter().enumerate() {
        let bin_path = tr_dir.join(format!("dit_{sg_idx}.ncnn.bin"));
        let param_path = tr_dir.join(format!("dit_{sg_idx}.ncnn.param"));
        let mut g = NcnnGraph::create(&bin_path)?;

        g.add_input("in0_l", "in0");
        g.add_input("mod_l", "mod_table");

        let n_blocks = b_end - b_start;
        // Count how many times mod_table is consumed in this subgraph
        let mod_uses = n_blocks * 4 + if has_out { 2 } else { 0 };
        let mod_sp = g.add_split("mod_sp", "mod_table", mod_uses);
        let mut mod_use_idx = 0usize;
        let mut next_mod = || {
            let s = mod_sp[mod_use_idx].clone();
            mod_use_idx += 1;
            s
        };

        let mut cur = "in0".to_string();
        if has_in {
            let (_, ew) = st.read_f32("visual_embeddings.in_layer.weight")?;
            let (_, eb) = st.read_f32("visual_embeddings.in_layer.bias")?;
            g.add_gemm("vis_embed", &cur, "x_emb", MODEL_DIM, 64, &ew, Some(&eb), true)?;
            cur = "x_emb".to_string();
        }

        let mut row_cursor = 0usize;
        if has_out {
            // Bridge right before block 35: x = x + bridge(x) + bridge_bias (mod row 0)
            let sp = g.add_split("bridge_sp", &cur, 2);
            let (_, bw) = st.read_f32("bridge.weight")?;
            g.add_linear_no_bias("bridge_proj", &sp[1], "bridge_y", MODEL_DIM, MODEL_DIM, &bw, quant)?;
            let m_br = next_mod();
            g.add_layer(
                "KsrGateAdd",
                "bridge_add",
                &[&sp[0], "bridge_y", &m_br],
                &["x_after_bridge"],
                &format!("0=-1 1={row_cursor}"),
            );
            cur = "x_after_bridge".to_string();
            row_cursor += 1;
        }

        for b in b_start..b_end {
            let [num_heads, ff_dim] = cfg.flash_layout[b];
            let inner_dim = num_heads * HEAD_DIM;
            let pfx = format!("visual_transformer_blocks.{b}");
            let r_shift_a = row_cursor;
            let r_scale_a1 = row_cursor + 1;
            let r_gate_a = row_cursor + 2;
            let r_xbias = row_cursor + 3;
            let r_shift_f = row_cursor + 4;
            let r_scale_f1 = row_cursor + 5;
            let r_gate_f = row_cursor + 6;
            row_cursor += 7;

            // Self-Attention branch
            let sp_a = g.add_split(&format!("b{b}_sp_a"), &cur, 2);
            let m_adaln_a = next_mod();
            let h_a = format!("b{b}_h_a");
            g.add_layer(
                "KsrAdaLN",
                &format!("b{b}_adaln_a"),
                &[&sp_a[1], &m_adaln_a],
                &[&h_a],
                &format!("0={r_shift_a} 1={r_scale_a1} 2=1.0e-5"),
            );

            let (_, qkv_w) = st.read_f32(&format!("{pfx}.self_attention.qkv.weight"))?;
            let (_, qkv_b) = st.read_f32(&format!("{pfx}.self_attention.qkv.bias"))?;
            let (_, qn_w) = st.read_f32(&format!("{pfx}.self_attention.query_norm.weight"))?;
            let (_, kn_w) = st.read_f32(&format!("{pfx}.self_attention.key_norm.weight"))?;
            let qkv_out = format!("b{b}_qkv");
            g.add_linear_no_bias(
                &format!("b{b}_qkv_proj"),
                &h_a,
                &qkv_out,
                inner_dim * 3,
                MODEL_DIM,
                &qkv_w,
                quant,
            )?;

            // KsrNeighborhoodAttn: fuses qkv_bias + Q/K RMSNorm + 3D RoPE + 31x31 sliding NA2D
            let attn_out = format!("b{b}_attn");
            g.add_layer(
                "KsrNeighborhoodAttn",
                &format!("b{b}_na2d"),
                &[&qkv_out],
                &[&attn_out],
                &format!("0={num_heads} 1={HEAD_DIM} 2={WINDOW_SIZE} 3=1.1920929e-7"),
            );
            g.write_f32_raw(&qkv_b)?;
            g.write_f32_raw(&qn_w)?;
            g.write_f32_raw(&kn_w)?;

            // out_layer.bias is already pre-folded into xattn_bias row (r_xbias)
            let (_, o_w) = st.read_f32(&format!("{pfx}.self_attention.out_layer.weight"))?;
            let proj_out = format!("b{b}_attn_proj");
            g.add_linear_no_bias(
                &format!("b{b}_out_proj"),
                &attn_out,
                &proj_out,
                MODEL_DIM,
                inner_dim,
                &o_w,
                quant,
            )?;

            let m_gate_a = next_mod();
            let x_mid = format!("b{b}_x_mid");
            g.add_layer(
                "KsrGateAdd",
                &format!("b{b}_gate_a"),
                &[&sp_a[0], &proj_out, &m_gate_a],
                &[&x_mid],
                &format!("0={r_gate_a} 1={r_xbias}"),
            );

            // Feed-Forward branch (exact GELU)
            let sp_f = g.add_split(&format!("b{b}_sp_f"), &x_mid, 2);
            let m_adaln_f = next_mod();
            let h_f = format!("b{b}_h_f");
            g.add_layer(
                "KsrAdaLN",
                &format!("b{b}_adaln_f"),
                &[&sp_f[1], &m_adaln_f],
                &[&h_f],
                &format!("0={r_shift_f} 1={r_scale_f1} 2=1.0e-5"),
            );

            let (_, ff_in_w) = st.read_f32(&format!("{pfx}.feed_forward.in_layer.weight"))?;
            let (_, ff_out_w) = st.read_f32(&format!("{pfx}.feed_forward.out_layer.weight"))?;
            let ff_h = format!("b{b}_ff_h");
            let ff_act = format!("b{b}_ff_act");
            let ff_y = format!("b{b}_ff_y");
            g.add_linear_no_bias(
                &format!("b{b}_ff_in"),
                &h_f,
                &ff_h,
                ff_dim,
                MODEL_DIM,
                &ff_in_w,
                quant,
            )?;
            // Exact GELU via KsrGelu (native BF16/FP32 Vulkan without Cast overhead)
            g.add_layer("KsrGelu", &format!("b{b}_gelu"), &[&ff_h], &[&ff_act], "");
            g.add_linear_no_bias(
                &format!("b{b}_ff_out"),
                &ff_act,
                &ff_y,
                MODEL_DIM,
                ff_dim,
                &ff_out_w,
                quant,
            )?;

            let m_gate_f = next_mod();
            let x_next = if !has_out && b + 1 == b_end {
                "out0".to_string()
            } else {
                format!("b{b}_x_out")
            };
            g.add_layer(
                "KsrGateAdd",
                &format!("b{b}_gate_f"),
                &[&sp_f[0], &ff_y, &m_gate_f],
                &[&x_next],
                &format!("0={r_gate_f} 1=-1"),
            );
            cur = x_next;
        }

        if has_out {
            let r_out_shift = row_cursor;
            let r_out_scale1 = row_cursor + 1;
            let m_out = next_mod();
            g.add_layer(
                "KsrAdaLN",
                "out_adaln",
                &[&cur, &m_out],
                &["out_normed"],
                &format!("0={r_out_shift} 1={r_out_scale1} 2=1.0e-5"),
            );
            let (_, ow) = st.read_f32("out_layer.out_layer.weight")?;
            let (_, ob) = st.read_f32("out_layer.out_layer.bias")?;
            g.add_gemm("out_proj", "out_normed", "out0", 64, MODEL_DIM, &ow, Some(&ob), true)?;
        }

        assert_eq!(mod_use_idx, mod_uses, "mod_sp count mismatch in dit_{sg_idx}");
        let stats = g.finish(&param_path)?;
        stats.report(&format!("dit_{sg_idx}"));
        println!("  [OK] {}", param_path.display());
    }

    Ok(())
}
