mod ncnn_writer;
mod safetensors;
mod transformer;
mod vae;

use ncnn_writer::QuantMode;
use safetensors::SafeTensorsFile;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;
use transformer::TransformerConfig;

fn usage() {
    eprintln!(
        "Usage: kandinsky-sr-convert --input <src_dir> --output <out_dir> [--quant q8sq|q4sq|q8|fp16]"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut input_dir: Option<PathBuf> = None;
    let mut output_dir: Option<PathBuf> = None;
    let mut quant = QuantMode::Q8Sq;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => {
                i += 1;
                if i < args.len() {
                    input_dir = Some(PathBuf::from(&args[i]));
                }
            }
            "--output" | "-o" => {
                i += 1;
                if i < args.len() {
                    output_dir = Some(PathBuf::from(&args[i]));
                }
            }
            "--quant" | "-q" => {
                i += 1;
                if i < args.len() {
                    quant = QuantMode::parse(&args[i]).unwrap_or_else(|e| {
                        eprintln!("Error: {e}");
                        std::process::exit(1);
                    });
                }
            }
            "-h" | "--help" => {
                usage();
                return;
            }
            other => {
                eprintln!("Unknown arg: {other}");
                usage();
                std::process::exit(1);
            }
        }
        i += 1;
    }

    let (Some(in_dir), Some(out_dir)) = (input_dir, output_dir) else {
        usage();
        std::process::exit(1);
    };

    let t0 = Instant::now();
    fs::create_dir_all(&out_dir).unwrap_or_else(|e| {
        eprintln!("Failed to create {}: {e}", out_dir.display());
        std::process::exit(1);
    });

    println!(
        "Converting Kandinsky-ImageSR-2.0-Flash: {} -> {} (quant={:?})",
        in_dir.display(),
        out_dir.display(),
        quant
    );

    // 1. Convert FLUX.1-schnell 16ch VAE
    let vae_path = in_dir.join("vae").join("diffusion_pytorch_model.safetensors");
    println!("[1/2] Converting VAE from {}...", vae_path.display());
    let vae_st = SafeTensorsFile::open(&vae_path).unwrap_or_else(|e| {
        eprintln!("Error opening VAE: {e}");
        std::process::exit(1);
    });
    vae::convert_vae(&vae_st, &out_dir).unwrap_or_else(|e| {
        eprintln!("Error converting VAE: {e}");
        std::process::exit(1);
    });

    // 2. Convert 47-block Flash DiT
    let cfg_path = in_dir.join("transformer").join("config.json");
    let cfg_str = fs::read_to_string(&cfg_path).unwrap_or_else(|e| {
        eprintln!("Error reading {}: {e}", cfg_path.display());
        std::process::exit(1);
    });
    let cfg: TransformerConfig = serde_json::from_str(&cfg_str).unwrap_or_else(|e| {
        eprintln!("Error parsing {}: {e}", cfg_path.display());
        std::process::exit(1);
    });

    let tr_path = in_dir.join("transformer").join("diffusion_pytorch_model.safetensors");
    println!("[2/2] Converting 47-block Flash DiT from {}...", tr_path.display());
    let tr_st = SafeTensorsFile::open(&tr_path).unwrap_or_else(|e| {
        eprintln!("Error opening transformer: {e}");
        std::process::exit(1);
    });
    transformer::convert_transformer(&tr_st, &cfg, &out_dir, quant).unwrap_or_else(|e| {
        eprintln!("Error converting transformer: {e}");
        std::process::exit(1);
    });

    println!("Done in {:.2}s!", t0.elapsed().as_secs_f64());
}
