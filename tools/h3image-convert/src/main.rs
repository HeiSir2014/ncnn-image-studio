mod ncnn_writer;
mod safetensors;
mod text_encoder;
mod transformer;
mod vae;
mod vision;

use crate::ncnn_writer::QuantMode;
use crate::safetensors::SafeTensorsFile;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn parse_quant(s: &str) -> Result<QuantMode, String> {
    QuantMode::parse(s)
}

fn copy_processor(tokenizer_dir: &Path, added_tokens: &Path, out_dir: &Path) -> Result<(), String> {
    let proc_dir = out_dir.join("processor");
    fs::create_dir_all(&proc_dir).map_err(|e| format!("mkdir {:?}: {e}", proc_dir))?;
    let merges_src = tokenizer_dir.join("merges.txt");
    fs::copy(&merges_src, proc_dir.join("merges.txt"))
        .map_err(|e| format!("copy {:?}: {e}", merges_src))?;
    let added_text = fs::read_to_string(added_tokens)
        .map_err(|e| format!("read {:?}: {e}", added_tokens))?;
    fs::write(proc_dir.join("added_tokens.txt"), &added_text)
        .map_err(|e| format!("write added_tokens.txt: {e}"))?;
    let vocab_src = tokenizer_dir.join("vocab.txt");
    let mut vocab_text = fs::read_to_string(&vocab_src)
        .map_err(|e| format!("read {:?}: {e}", vocab_src))?;
    if vocab_text.lines().count() < 151669 {
        if !vocab_text.ends_with('\n') {
            vocab_text.push('\n');
        }
        vocab_text.push_str(&added_text);
    }
    fs::write(proc_dir.join("vocab.txt"), vocab_text)
        .map_err(|e| format!("write vocab.txt: {e}"))?;
    println!("[processor] wrote vocab.txt (with added tokens), merges.txt, added_tokens.txt");
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut dit_path: Option<PathBuf> = None;
    let mut te_path: Option<PathBuf> = None;
    let mut vae_path: Option<PathBuf> = None;
    let mut tokenizer_dir: Option<PathBuf> = None;
    let mut added_tokens: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut te_quant = QuantMode::Q4;
    let mut dit_quant = QuantMode::Q4;
    let mut ffn_quant: Option<QuantMode> = None;
    let mut only: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dit" => {
                i += 1;
                dit_path = Some(PathBuf::from(&args[i]));
            }
            "--text-encoder" => {
                i += 1;
                te_path = Some(PathBuf::from(&args[i]));
            }
            "--vae" => {
                i += 1;
                vae_path = Some(PathBuf::from(&args[i]));
            }
            "--tokenizer-dir" => {
                i += 1;
                tokenizer_dir = Some(PathBuf::from(&args[i]));
            }
            "--added-tokens" => {
                i += 1;
                added_tokens = Some(PathBuf::from(&args[i]));
            }
            "--out" => {
                i += 1;
                out_dir = Some(PathBuf::from(&args[i]));
            }
            "--te-quant" => {
                i += 1;
                te_quant = parse_quant(&args[i]).expect("invalid --te-quant");
            }
            "--dit-quant" => {
                i += 1;
                dit_quant = parse_quant(&args[i]).expect("invalid --dit-quant");
            }
            "--ffn-quant" => {
                i += 1;
                ffn_quant = Some(parse_quant(&args[i]).expect("invalid --ffn-quant"));
            }
            "--only" => {
                i += 1;
                only = Some(args[i].clone());
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(1);
            }
        }
        i += 1;
    }

    let out_dir = out_dir.expect("--out is required");
    fs::create_dir_all(&out_dir).expect("cannot create output directory");
    let t0 = Instant::now();

    let run = |name: &str| -> bool {
        match &only {
            None => true,
            Some(sel) => sel.split(',').any(|s| s.trim() == name),
        }
    };

    if run("processor") {
        if let (Some(tok), Some(added)) = (&tokenizer_dir, &added_tokens) {
            copy_processor(tok, added, &out_dir).expect("processor copy failed");
        }
    }

    if run("vae") {
        if let Some(p) = &vae_path {
            let t = Instant::now();
            let st = SafeTensorsFile::open(p).expect("open vae safetensors");
            vae::convert_vae(&st, &out_dir).expect("convert vae failed");
            println!("[vae] elapsed {:.1}s", t.elapsed().as_secs_f64());
        }
    }

    if run("vision") || run("text_encoder") {
        if let Some(p) = &te_path {
            let st = SafeTensorsFile::open(p).expect("open text_encoder safetensors");
            if run("vision") {
                let t = Instant::now();
                vision::convert_vision(&st, &out_dir).expect("convert vision failed");
                println!("[vision] elapsed {:.1}s", t.elapsed().as_secs_f64());
            }
            if run("text_encoder") {
                let t = Instant::now();
                text_encoder::convert_text_encoder(&st, &out_dir, te_quant)
                    .expect("convert text_encoder failed");
                println!("[text_encoder] elapsed {:.1}s", t.elapsed().as_secs_f64());
            }
        }
    }

    if run("transformer") {
        if let Some(p) = &dit_path {
            let t = Instant::now();
            let st = SafeTensorsFile::open(p).expect("open dit safetensors");
            let eff_ffn = ffn_quant.unwrap_or(dit_quant);
            transformer::convert_transformer(&st, &out_dir, dit_quant, eff_ffn)
                .expect("convert transformer failed");
            println!("[transformer] elapsed {:.1}s", t.elapsed().as_secs_f64());
        }
    } else if run("modulations") {
        if let Some(p) = &dit_path {
            let t = Instant::now();
            let st = SafeTensorsFile::open(p).expect("open dit safetensors");
            transformer::bake_fixed_modulations(&st, &out_dir)
                .expect("bake fixed modulations failed");
            println!("[modulations] elapsed {:.1}s", t.elapsed().as_secs_f64());
        }
    }

    println!("All done in {:.1}s", t0.elapsed().as_secs_f64());
}
