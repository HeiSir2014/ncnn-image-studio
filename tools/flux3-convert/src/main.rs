mod ncnn_writer;
mod safetensors;
mod text_encoder;
mod transformer;
mod vae;

use crate::ncnn_writer::{load_calib_file, QuantMode};
use crate::safetensors::SafeTensorsFile;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn usage() -> ! {
    eprintln!(
        "Usage: flux3-convert --src <flux3-klein-fp8-src-dir> --out <output-dir> [options]\n\
         \n\
         Options:\n\
           --dit <file>           Override DiT safetensors path\n\
           --text-encoder <file>  Override Text Encoder safetensors path\n\
           --vae <file>           Override VAE safetensors path\n\
           --quant <q4|q4sq|q8|q8sq|fp16>    DiT quantization mode (default: q4)\n\
           --te-quant <q4|q4sq|q8|q8sq|fp16> Text Encoder quantization mode (default: q4)\n\
           --calib <file>                    SmoothQuant activation calib .bin (from H3_CALIB_OUT)\n\
           --alpha <float>                   SmoothQuant alpha (default: 0.5)\n\
           --only <all|dit|te|vae>           Convert only selected component (default: all)\n"
    );
    std::process::exit(1);
}

fn copy_tokenizer(src_dir: &Path, out_dir: &Path) -> Result<(), String> {
    let tok_src = src_dir.join("text_encoder");
    let tok_dst = out_dir.join("tokenizer");
    fs::create_dir_all(&tok_dst).map_err(|e| format!("create {}: {e}", tok_dst.display()))?;
    for name in [
        "vocab.json",
        "merges.txt",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.json",
    ] {
        let s = tok_src.join(name);
        if s.exists() {
            fs::copy(&s, tok_dst.join(name))
                .map_err(|e| format!("copy {}: {e}", s.display()))?;
        }
    }
    // Emit vocab.txt (one token per line ordered by token id) for C++ BpeTokenizer
    let vj = tok_src.join("vocab.json");
    if vj.exists() {
        let raw = fs::read_to_string(&vj).map_err(|e| format!("read vocab.json: {e}"))?;
        let map: std::collections::HashMap<String, usize> =
            serde_json::from_str(&raw).map_err(|e| format!("parse vocab.json: {e}"))?;
        let max_id = map.values().copied().max().unwrap_or(0);
        let mut lines = vec![String::new(); max_id + 1];
        for (tok, id) in map {
            lines[id] = tok;
        }
        let vt_path = tok_dst.join("vocab.txt");
        fs::write(&vt_path, lines.join("\n") + "\n")
            .map_err(|e| format!("write vocab.txt: {e}"))?;
    }
    println!("  [OK] tokenizer copied to {}", tok_dst.display());
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut src_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut dit_path: Option<PathBuf> = None;
    let mut te_path: Option<PathBuf> = None;
    let mut vae_path: Option<PathBuf> = None;
    let mut dit_quant = QuantMode::Q4;
    let mut te_quant = QuantMode::Q4;
    let mut calib_path: Option<PathBuf> = None;
    let mut alpha: f32 = 0.5;
    let mut only = "all".to_string();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--src" if i + 1 < args.len() => {
                src_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--dit" if i + 1 < args.len() => {
                dit_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--text-encoder" if i + 1 < args.len() => {
                te_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--vae" if i + 1 < args.len() => {
                vae_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--quant" if i + 1 < args.len() => {
                dit_quant = QuantMode::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                });
                i += 2;
            }
            "--te-quant" if i + 1 < args.len() => {
                te_quant = QuantMode::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                });
                i += 2;
            }
            "--calib" if i + 1 < args.len() => {
                calib_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--alpha" if i + 1 < args.len() => {
                alpha = args[i + 1].parse().unwrap_or(0.5);
                i += 2;
            }
            "--only" if i + 1 < args.len() => {
                only = args[i + 1].to_ascii_lowercase();
                i += 2;
            }
            _ => usage(),
        }
    }

    let out_dir = out_dir.unwrap_or_else(|| usage());
    fs::create_dir_all(&out_dir).expect("failed to create output directory");

    if let Some(ref sd) = src_dir {
        if dit_path.is_none() {
            dit_path = Some(sd.join("flux-3-image-klein-FP8.safetensors"));
        }
        if te_path.is_none() {
            te_path = Some(sd.join("flux-3-image-klein-text_encoder-FP8.safetensors"));
        }
        if vae_path.is_none() {
            vae_path = Some(sd.join("vae/diffusion_pytorch_model.safetensors"));
        }
    }

    let calib = calib_path.as_ref().map(|p| {
        load_calib_file(p).unwrap_or_else(|e| {
            eprintln!("Error loading calib: {e}");
            std::process::exit(1);
        })
    });

    let t0 = Instant::now();
    println!(
        "=== flux3-convert (dit={dit_quant:?}, te={te_quant:?}, alpha={alpha}, only={only}) -> {} ===",
        out_dir.display()
    );

    if only == "all" || only == "te" {
        if let Some(ref sd) = src_dir {
            copy_tokenizer(sd, &out_dir).unwrap_or_else(|e| {
                eprintln!("Tokenizer copy failed: {e}");
                std::process::exit(1);
            });
        }
        let p = te_path.as_ref().expect("--text-encoder or --src required");
        println!("[1/3] Converting Text Encoder: {}", p.display());
        let st = SafeTensorsFile::open(p).unwrap_or_else(|e| {
            eprintln!("Error: {e}");
            std::process::exit(1);
        });
        text_encoder::convert_text_encoder(&st, &out_dir, te_quant, calib.as_ref(), alpha).unwrap_or_else(|e| {
            eprintln!("Text Encoder convert failed: {e}");
            std::process::exit(1);
        });
    }

    if only == "all" || only == "vae" {
        let p = vae_path.as_ref().expect("--vae or --src required");
        println!("[2/3] Converting FLUX.2 32ch VAE: {}", p.display());
        let st = SafeTensorsFile::open(p).unwrap_or_else(|e| {
            eprintln!("Error: {e}");
            std::process::exit(1);
        });
        vae::convert_vae(&st, &out_dir).unwrap_or_else(|e| {
            eprintln!("VAE convert failed: {e}");
            std::process::exit(1);
        });
    }

    if only == "all" || only == "dit" {
        let p = dit_path.as_ref().expect("--dit or --src required");
        println!("[3/3] Converting FLUX.3 5.6B DiT: {}", p.display());
        let st = SafeTensorsFile::open(p).unwrap_or_else(|e| {
            eprintln!("Error: {e}");
            std::process::exit(1);
        });
        transformer::convert_transformer(&st, &out_dir, dit_quant, calib.as_ref(), alpha).unwrap_or_else(|e| {
            eprintln!("DiT convert failed: {e}");
            std::process::exit(1);
        });
    }

    println!("=== Done in {:.1}s ===", t0.elapsed().as_secs_f64());
}
