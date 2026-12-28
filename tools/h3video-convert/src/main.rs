mod audio_vae;
mod ncnn_writer;
mod safetensors;
mod transformer;
mod video_vae;

use ncnn_writer::QuantMode;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn print_usage() {
    eprintln!(
        "Usage: h3video-convert --out <DIR> [options]\n\
         Options:\n\
           --fl2va <path>        FL2VA DiT safetensors\n\
           --ref2va <path>       Ref2VA DiT safetensors\n\
           --video-vae <path>    Video VAE safetensors\n\
           --audio-vae <path>    Audio VAE safetensors\n\
           --h3image-dir <path>  Existing models/h3image dir to link processor/text_encoder/vision\n\
           --dit-quant <mode>    bf16 | q8 | q8sq | q4 | q4sq | q2 (default: q4)\n\
           --ffn-quant <mode>    Override quant for DiT FFN fc1/fc2 (e.g. q2 for Attn-Q4+FFN-Q2)\n\
           --vae-quant <mode>    fp32 | q8 | q8sq | q4 | q4sq (default: q4)\n\
           --fl2va-lora <path>   Optional ComfyUI LoRA merged into FL2VA before quantization\n\
           --ref2va-lora <path>  Optional ComfyUI LoRA merged into Ref2VA before quantization\n\
           --lora-scale <float>  LoRA merge strength (default: 1.0)\n\
           --only <comp>         fl2va | ref2va | video_vae | audio_vae | links (optional)\n"
    );
}

fn link_shared_dir(src: &Path, dst: &Path) -> Result<(), String> {
    if !src.exists() {
        return Err(format!("shared source directory does not exist: {}", src.display()));
    }
    if dst.exists() {
        println!("  [link] {} already exists, skipping", dst.display());
        return Ok(());
    }
    #[cfg(windows)]
    {
        let status = Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(dst)
            .arg(src)
            .status()
            .map_err(|e| format!("mklink /J failed: {e}"))?;
        if !status.success() {
            return Err(format!("mklink /J {} -> {} failed", dst.display(), src.display()));
        }
    }
    #[cfg(not(windows))]
    {
        std::os::unix::fs::symlink(src, dst)
            .map_err(|e| format!("symlink {} -> {}: {e}", dst.display(), src.display()))?;
    }
    println!("  [link] {} -> {}", dst.display(), src.display());
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("[h3video-convert] ERROR: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Err("missing arguments".into());
    }

    let mut out_dir: Option<PathBuf> = None;
    let mut fl2va_path: Option<PathBuf> = None;
    let mut ref2va_path: Option<PathBuf> = None;
    let mut video_vae_path: Option<PathBuf> = None;
    let mut audio_vae_path: Option<PathBuf> = None;
    let mut h3image_dir: Option<PathBuf> = None;
    let mut dit_quant = QuantMode::Q4;
    let mut ffn_quant: Option<QuantMode> = None;
    let mut vae_quant: Option<QuantMode> = Some(QuantMode::Q4);
    let mut fl2va_lora: Option<PathBuf> = None;
    let mut ref2va_lora: Option<PathBuf> = None;
    let mut lora_scale: f32 = 1.0;
    let mut only: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                out_dir = Some(PathBuf::from(args.get(i).ok_or("--out requires a path")?));
            }
            "--fl2va" => {
                i += 1;
                fl2va_path = Some(PathBuf::from(args.get(i).ok_or("--fl2va requires a path")?));
            }
            "--ref2va" => {
                i += 1;
                ref2va_path = Some(PathBuf::from(args.get(i).ok_or("--ref2va requires a path")?));
            }
            "--video-vae" => {
                i += 1;
                video_vae_path = Some(PathBuf::from(args.get(i).ok_or("--video-vae requires a path")?));
            }
            "--audio-vae" => {
                i += 1;
                audio_vae_path = Some(PathBuf::from(args.get(i).ok_or("--audio-vae requires a path")?));
            }
            "--h3image-dir" => {
                i += 1;
                h3image_dir = Some(PathBuf::from(args.get(i).ok_or("--h3image-dir requires a path")?));
            }
            "--dit-quant" => {
                i += 1;
                dit_quant = QuantMode::parse(args.get(i).ok_or("--dit-quant requires a value")?)?;
            }
            "--ffn-quant" => {
                i += 1;
                ffn_quant = Some(QuantMode::parse(args.get(i).ok_or("--ffn-quant requires a value")?)?);
            }
            "--vae-quant" => {
                i += 1;
                let v = args.get(i).ok_or("--vae-quant requires a value")?;
                vae_quant = if v.eq_ignore_ascii_case("fp32") {
                    None
                } else {
                    Some(QuantMode::parse(v)?)
                };
            }
            "--fl2va-lora" => {
                i += 1;
                fl2va_lora = Some(PathBuf::from(args.get(i).ok_or("--fl2va-lora requires a path")?));
            }
            "--ref2va-lora" => {
                i += 1;
                ref2va_lora = Some(PathBuf::from(args.get(i).ok_or("--ref2va-lora requires a path")?));
            }
            "--lora-scale" => {
                i += 1;
                lora_scale = args
                    .get(i)
                    .ok_or("--lora-scale requires a float")?
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --lora-scale: {e}"))?;
            }
            "--only" => {
                i += 1;
                only = Some(args.get(i).ok_or("--only requires a value")?.to_ascii_lowercase());
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let out_dir = out_dir.ok_or("--out is required")?;
    fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;

    let should_run = |name: &str| match &only {
        Some(o) => o == name,
        None => true,
    };

    if should_run("links") {
        if let Some(src_root) = &h3image_dir {
            println!("[h3video-convert] Linking shared processor/text_encoder/vision from {}", src_root.display());
            for sub in ["processor", "text_encoder", "vision"] {
                link_shared_dir(&src_root.join(sub), &out_dir.join(sub))?;
            }
        }
    }

    if should_run("audio_vae") {
        if let Some(p) = &audio_vae_path {
            audio_vae::convert_audio_vae(p, &out_dir)?;
        }
    }

    if should_run("video_vae") {
        if let Some(p) = &video_vae_path {
            video_vae::convert_video_vae(p, &out_dir, vae_quant)?;
        }
    }

    let eff_ffn_quant = ffn_quant.unwrap_or(dit_quant);

    if should_run("fl2va") {
        if let Some(p) = &fl2va_path {
            transformer::convert_transformer(p, &out_dir, "fl2va", dit_quant, eff_ffn_quant, fl2va_lora.as_deref(), lora_scale)?;
        }
    }

    if should_run("ref2va") {
        if let Some(p) = &ref2va_path {
            transformer::convert_transformer(p, &out_dir, "ref2va", dit_quant, eff_ffn_quant, ref2va_lora.as_deref(), lora_scale)?;
        }
    }

    println!("[h3video-convert] ALL DONE -> {}", out_dir.display());
    Ok(())
}
