mod controlnet;
mod ncnn_writer;
mod safetensors;
mod text_encoder;
mod transformer;
mod vae;
mod vision;

use crate::ncnn_writer::QuantMode;
use crate::safetensors::SafeTensorsFile;
use crate::transformer::{DitQuantMode, LoraSpec};
use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn print_usage() {
    eprintln!(
        r#"qwenimage-convert — Zero-Python Rust converter for Qwen-Image-2.1 (ComfyUI safetensors -> ncnn)

Usage:
  qwenimage-convert [OPTIONS] --out <output_dir>

Inputs (provide any subset you want to convert):
  --dit <path>                ComfyUI Qwen-Image-2.1 DiT safetensors (BF16 / FP8 / INT8-convrot)
  --vae <path>                ComfyUI Qwen-Image-2.1 4ch RGBA VAE safetensors
  --text-encoder <path>       ComfyUI Qwen3-VL-8B safetensors (converts both text_encoder + vision)
  --controlnet <path>         ComfyUI Qwen-Image-2.1-Fun-Controlnet-Union safetensors
  --processor-dir <dir>       Optional directory containing vocab.txt & merges.txt to copy into processor/

Quantization & LoRA:
  --dit-quant <mode>          bf16 | q8 | q4 (default: q4, edge blocks Q8_0 + middle Q4_1) | q4-all
  --te-quant <mode>           bf16 | q8 | q4 (default: q4)
  --controlnet-quant <mode>   bf16 | q8 | q4 (default: q4)
  --lora <path>[:<scale>]     Offline merge LoRA into DiT before quantizing (repeatable, default scale=1.0)

Filtering:
  --only <list>               Comma-separated subset: transformer,vae,text_encoder,vision,controlnet,processor
"#
    );
}

fn parse_lora_arg(raw: &str) -> Result<(PathBuf, f32), String> {
    if let Some(idx) = raw.rfind(':') {
        let maybe_scale = &raw[idx + 1..];
        if let Ok(scale) = maybe_scale.parse::<f32>() {
            return Ok((PathBuf::from(&raw[..idx]), scale));
        }
    }
    Ok((PathBuf::from(raw), 1.0))
}

fn copy_processor(src_dir: &Path, out_dir: &Path) -> Result<(), String> {
    let dst_dir = out_dir.join("processor");
    fs::create_dir_all(&dst_dir).map_err(|e| format!("mkdir {}: {e}", dst_dir.display()))?;
    for fname in ["vocab.txt", "merges.txt"] {
        let src = src_dir.join(fname);
        if src.exists() {
            let dst = dst_dir.join(fname);
            fs::copy(&src, &dst)
                .map_err(|e| format!("copy {} -> {}: {e}", src.display(), dst.display()))?;
        }
    }
    println!("[Processor] Copied tokenizer files to {}", dst_dir.display());
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return Ok(());
    }

    let mut dit_path: Option<PathBuf> = None;
    let mut vae_path: Option<PathBuf> = None;
    let mut te_path: Option<PathBuf> = None;
    let mut cn_path: Option<PathBuf> = None;
    let mut proc_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut dit_quant = DitQuantMode::Q4Dynamic;
    let mut te_quant = QuantMode::Q4;
    let mut cn_quant = QuantMode::Q4;
    let mut lora_args: Vec<(PathBuf, f32)> = Vec::new();
    let mut only: Option<HashSet<String>> = None;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |i: &mut usize, name: &str| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match flag {
            "--dit" => dit_path = Some(PathBuf::from(next(&mut i, "--dit")?)),
            "--vae" => vae_path = Some(PathBuf::from(next(&mut i, "--vae")?)),
            "--text-encoder" => te_path = Some(PathBuf::from(next(&mut i, "--text-encoder")?)),
            "--controlnet" => cn_path = Some(PathBuf::from(next(&mut i, "--controlnet")?)),
            "--processor-dir" => proc_dir = Some(PathBuf::from(next(&mut i, "--processor-dir")?)),
            "--out" => out_dir = Some(PathBuf::from(next(&mut i, "--out")?)),
            "--dit-quant" => dit_quant = DitQuantMode::parse(&next(&mut i, "--dit-quant")?)?,
            "--te-quant" => te_quant = QuantMode::parse(&next(&mut i, "--te-quant")?)?,
            "--controlnet-quant" => cn_quant = QuantMode::parse(&next(&mut i, "--controlnet-quant")?)?,
            "--lora" => lora_args.push(parse_lora_arg(&next(&mut i, "--lora")?)?),
            "--only" => {
                let list = next(&mut i, "--only")?;
                let set: HashSet<String> = list
                    .split(',')
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty())
                    .collect();
                only = Some(set);
            }
            other => return Err(format!("unknown argument '{other}' (use --help)")),
        }
        i += 1;
    }

    let out_dir = out_dir.ok_or_else(|| "missing required --out <output_dir>".to_string())?;
    fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;

    let want = |name: &str| -> bool {
        match &only {
            None => true,
            Some(set) => set.contains(name),
        }
    };

    let t_total = Instant::now();

    if let Some(p) = &dit_path {
        if want("transformer") {
            let mut loras = Vec::with_capacity(lora_args.len());
            for (lp, scale) in &lora_args {
                println!("[LoRA] Loading {} (scale={scale})", lp.display());
                loras.push(LoraSpec {
                    name: lp.display().to_string(),
                    file: SafeTensorsFile::open(lp)?,
                    scale: *scale,
                });
            }
            transformer::convert_transformer(p, &out_dir, dit_quant, &loras)?;
        }
    }

    if let Some(p) = &vae_path {
        if want("vae") {
            vae::convert_vae(p, &out_dir)?;
        }
    }

    if let Some(p) = &te_path {
        if want("text_encoder") {
            text_encoder::convert_text_encoder(p, &out_dir, te_quant)?;
        }
        if want("vision") {
            vision::convert_vision(p, &out_dir)?;
        }
    }

    if let Some(p) = &cn_path {
        if want("controlnet") {
            controlnet::convert_controlnet(p, &out_dir, cn_quant)?;
        }
    }

    if let Some(p) = &proc_dir {
        if want("processor") {
            copy_processor(p, &out_dir)?;
        }
    }

    println!(
        "\n[Done] Qwen-Image-2.1 conversion finished in {:.1}s -> {}",
        t_total.elapsed().as_secs_f32(),
        out_dir.display()
    );
    Ok(())
}
