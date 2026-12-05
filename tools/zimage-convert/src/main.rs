mod ncnn_writer;
mod safetensors;
mod text_encoder;
mod transformer;
mod vae;

use ncnn_writer::QuantMode;
use safetensors::SafeTensorsFile;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn print_usage() {
    eprintln!(
        "Usage: zimage-convert --dit <path> --text-encoder <path> --vae <path> --tokenizer-dir <dir> --out <dir> [--te-quant q4|q8|fp16] [--dit-quant q8|q4|fp16]\n\
         Env fallbacks: ZIMAGE_DIT, ZIMAGE_TE, ZIMAGE_VAE, ZIMAGE_TOK_DIR, ZIMAGE_OUT"
    );
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();

    let mut dit_path: Option<PathBuf> = env::var_os("ZIMAGE_DIT").map(PathBuf::from);
    let mut te_path: Option<PathBuf> = env::var_os("ZIMAGE_TE").map(PathBuf::from);
    let mut vae_path: Option<PathBuf> = env::var_os("ZIMAGE_VAE").map(PathBuf::from);
    let mut tok_dir: Option<PathBuf> = env::var_os("ZIMAGE_TOK_DIR").map(PathBuf::from);
    let mut out_dir: PathBuf = env::var_os("ZIMAGE_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/z-image-turbo"));
    let mut te_quant = QuantMode::Q4;
    let mut dit_quant = QuantMode::Q8;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--dit" => {
                i += 1;
                dit_path = Some(PathBuf::from(args.get(i).ok_or("missing --dit value")?));
            }
            "--text-encoder" => {
                i += 1;
                te_path = Some(PathBuf::from(args.get(i).ok_or("missing --text-encoder value")?));
            }
            "--vae" => {
                i += 1;
                vae_path = Some(PathBuf::from(args.get(i).ok_or("missing --vae value")?));
            }
            "--tokenizer-dir" => {
                i += 1;
                tok_dir = Some(PathBuf::from(args.get(i).ok_or("missing --tokenizer-dir value")?));
            }
            "--out" => {
                i += 1;
                out_dir = PathBuf::from(args.get(i).ok_or("missing --out value")?);
            }
            "--te-quant" => {
                i += 1;
                te_quant = QuantMode::parse(args.get(i).ok_or("missing --te-quant value")?)?;
            }
            "--dit-quant" => {
                i += 1;
                dit_quant = QuantMode::parse(args.get(i).ok_or("missing --dit-quant value")?)?;
            }
            other => {
                print_usage();
                return Err(format!("unknown argument: {other}"));
            }
        }
        i += 1;
    }

    let dit_path = dit_path.ok_or_else(|| {
        print_usage();
        "missing --dit <z_image_turbo.safetensors>".to_string()
    })?;
    let te_path = te_path.ok_or_else(|| {
        print_usage();
        "missing --text-encoder <qwen_3_4b.safetensors>".to_string()
    })?;
    let vae_path = vae_path.ok_or_else(|| {
        print_usage();
        "missing --vae <ae.safetensors>".to_string()
    })?;
    let tok_dir = tok_dir.ok_or_else(|| {
        print_usage();
        "missing --tokenizer-dir <dir containing vocab.txt & merges.txt>".to_string()
    })?;

    fs::create_dir_all(&out_dir).map_err(|e| format!("failed to create {}: {e}", out_dir.display()))?;

    let t0 = Instant::now();
    println!("=== Pure-Rust Z-Image-Turbo -> ncnn Converter ===");
    println!("Output directory: {}", out_dir.display());

    // 1. Copy tokenizer vocab.txt and merges.txt
    copy_if_present(&tok_dir.join("vocab.txt"), &out_dir.join("vocab.txt"))?;
    copy_if_present(&tok_dir.join("merges.txt"), &out_dir.join("merges.txt"))?;
    println!("[1/4] Tokenizer vocab.txt & merges.txt copied");

    // 2. Convert VAE decoder
    let t_vae = Instant::now();
    println!("[2/4] Converting VAE decoder from {} ...", vae_path.display());
    let vae_st = SafeTensorsFile::open(&vae_path)?;
    vae::convert_vae(&vae_st, &out_dir)?;
    drop(vae_st);
    println!("      Done in {:.2}s", t_vae.elapsed().as_secs_f64());

    // 3. Convert Qwen3-4B text encoder (layers 0..=34)
    let t_te = Instant::now();
    println!("[3/4] Converting Qwen3-4B text encoder ({te_quant:?}) from {} ...", te_path.display());
    let te_st = SafeTensorsFile::open(&te_path)?;
    text_encoder::convert_text_encoder(&te_st, &out_dir, te_quant)?;
    drop(te_st);
    println!("      Done in {:.2}s", t_te.elapsed().as_secs_f64());

    // 4. Convert Z-Image-Turbo DiT (7 subgraphs)
    let t_dit = Instant::now();
    println!("[4/4] Converting Z-Image-Turbo DiT ({dit_quant:?}) from {} ...", dit_path.display());
    let dit_st = SafeTensorsFile::open(&dit_path)?;
    transformer::convert_all_transformer(&dit_st, &out_dir, dit_quant)?;
    drop(dit_st);
    println!("      Done in {:.2}s", t_dit.elapsed().as_secs_f64());

    println!("=== All done in {:.2}s ===", t0.elapsed().as_secs_f64());
    Ok(())
}

fn copy_if_present(src: &Path, dst: &Path) -> Result<(), String> {
    if !src.exists() {
        return Err(format!("missing tokenizer file: {}", src.display()));
    }
    fs::copy(src, dst)
        .map_err(|e| format!("failed to copy {} -> {}: {e}", src.display(), dst.display()))?;
    Ok(())
}
