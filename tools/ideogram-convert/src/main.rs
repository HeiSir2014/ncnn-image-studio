mod ncnn_writer;
mod safetensors;
mod text_encoder;
mod transformer;
mod vae;

use ncnn_writer::{load_calib_file, QuantMode};
use safetensors::SafeTensorsFile;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

fn print_usage() {
    eprintln!(
        "Usage: ideogram-convert --out <DIR> [options]\n\
         Options:\n\
           --dit <path>          Ideogram 4.6 DiT safetensors (int8_convrot or bf16)\n\
           --text-encoder <path> Qwen3-VL-8B safetensors (int8_convrot or bf16)\n\
           --vae <path>          flux2-vae.safetensors\n\
           --dit-quant <mode>    fp16 | q8 | q8sq | q4 | q4sq (default: q8sq)\n\
           --ffn-quant <mode>    Override FFN quant (default: same as --dit-quant)\n\
           --te-quant <mode>     fp16 | q8 | q8sq | q4 | q4sq (default: q4sq)\n\
           --calib <path>        Optional SmoothQuant calibration file\n\
           --smooth-alpha <f32>  SmoothQuant alpha (default: 0.5)\n\
           --only <comp>         dit | te | vae (optional)\n"
    );
}

fn main() {
    if let Err(e) = run() {
        eprintln!("[ideogram-convert] ERROR: {e}");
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
    let mut dit_path: Option<PathBuf> = None;
    let mut te_path: Option<PathBuf> = None;
    let mut vae_path: Option<PathBuf> = None;
    let mut dit_quant = QuantMode::Q8Sq;
    let mut ffn_quant: Option<QuantMode> = None;
    let mut te_quant = QuantMode::Q4Sq;
    let mut calib_path: Option<PathBuf> = None;
    let mut smooth_alpha: f32 = 0.5;
    let mut only: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => { i += 1; out_dir = Some(PathBuf::from(args.get(i).ok_or("--out requires path")?)); }
            "--dit" => { i += 1; dit_path = Some(PathBuf::from(args.get(i).ok_or("--dit requires path")?)); }
            "--text-encoder" => { i += 1; te_path = Some(PathBuf::from(args.get(i).ok_or("--text-encoder requires path")?)); }
            "--vae" => { i += 1; vae_path = Some(PathBuf::from(args.get(i).ok_or("--vae requires path")?)); }
            "--dit-quant" => { i += 1; dit_quant = QuantMode::parse(args.get(i).ok_or("--dit-quant requires value")?)?; }
            "--ffn-quant" => { i += 1; ffn_quant = Some(QuantMode::parse(args.get(i).ok_or("--ffn-quant requires value")?)?); }
            "--te-quant" => { i += 1; te_quant = QuantMode::parse(args.get(i).ok_or("--te-quant requires value")?)?; }
            "--calib" => { i += 1; calib_path = Some(PathBuf::from(args.get(i).ok_or("--calib requires path")?)); }
            "--smooth-alpha" => { i += 1; smooth_alpha = args.get(i).ok_or("--smooth-alpha requires f32")?.parse().map_err(|e| format!("{e}"))?; }
            "--only" => { i += 1; only = Some(args.get(i).ok_or("--only requires value")?.to_ascii_lowercase()); }
            "-h" | "--help" => { print_usage(); return Ok(()); }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let out_dir = out_dir.ok_or("--out is required")?;
    fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let calib = match &calib_path {
        Some(p) => Some(load_calib_file(p)?),
        None => None,
    };
    let should = |name: &str| match &only {
        Some(o) => o == name,
        None => true,
    };

    let t0 = Instant::now();
    if should("vae") {
        if let Some(p) = &vae_path {
            println!("[ideogram-convert] Converting Flux2 VAE from {}", p.display());
            let st = SafeTensorsFile::open(p)?;
            vae::convert_vae(&st, &out_dir)?;
        }
    }
    if should("te") {
        if let Some(p) = &te_path {
            println!("[ideogram-convert] Converting Qwen3-VL-8B TE ({:?}) from {}", te_quant, p.display());
            let st = SafeTensorsFile::open(p)?;
            text_encoder::convert_text_encoder(&st, &out_dir, te_quant, calib.as_ref(), smooth_alpha)?;
        }
    }
    if should("dit") {
        if let Some(p) = &dit_path {
            let eff_ffn = ffn_quant.unwrap_or(dit_quant);
            println!(
                "[ideogram-convert] Converting Ideogram 4.6 DiT (attn={:?}, ffn={:?}) from {}",
                dit_quant, eff_ffn, p.display()
            );
            let st = SafeTensorsFile::open(p)?;
            transformer::convert_transformer(&st, &out_dir, dit_quant, eff_ffn, calib.as_ref(), smooth_alpha)?;
        }
    }

    println!("[ideogram-convert] ALL DONE in {:.1}s -> {}", t0.elapsed().as_secs_f64(), out_dir.display());
    Ok(())
}
