//! CLI subprocess backend wrapping `qwenimage-ncnn-vulkan.exe`.
//! Enables immediate end-to-end OpenAI/MiniMax API testing using the official
//! prebuilt binary while the persistent C ABI DLL (`c_abi.rs`) is being built.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use uuid::Uuid;

use crate::c_abi::QiTimings;
use crate::{InternalImage, InternalRequest, InternalResponse};

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub struct CliBackend {
    pub bin_path: PathBuf,
    pub model_dir: PathBuf,
    pub gpu_id: Option<i32>,
    pub work_dir: PathBuf,
}

impl CliBackend {
    pub fn new(bin_path: PathBuf, model_dir: PathBuf, gpu_id: Option<i32>) -> Result<Self, String> {
        if !bin_path.exists() {
            return Err(format!("CLI binary not found: {}", bin_path.display()));
        }
        let work_dir = std::env::temp_dir().join("qwenimage-ncnn-server");
        fs::create_dir_all(&work_dir)
            .map_err(|e| format!("failed to create temp work dir '{}': {e}", work_dir.display()))?;

        Ok(Self {
            bin_path,
            model_dir,
            gpu_id,
            work_dir,
        })
    }

    pub fn generate(&self, req: &InternalRequest) -> Result<InternalResponse, String> {
        let job_id = Uuid::new_v4().to_string();
        let job_dir = self.work_dir.join(&job_id);
        fs::create_dir_all(&job_dir).map_err(|e| format!("failed to create job dir: {e}"))?;
        let _cleanup_guard = TempDirGuard(job_dir.clone());

        let ext = match req.output_format.to_ascii_lowercase().as_str() {
            "jpg" | "jpeg" => "jpg",
            "webp" => "webp",
            _ => "png",
        };
        let out_path = job_dir.join(format!("out.{ext}"));

        let mut cmd = Command::new(&self.bin_path);
        cmd.arg("-m")
            .arg(&self.model_dir)
            .arg("-p")
            .arg(&req.prompt)
            .arg("-o")
            .arg(&out_path)
            .arg("-s")
            .arg(format!("{},{}", req.width, req.height))
            .arg("-b")
            .arg(req.batch.max(1).to_string());

        if let Some(neg) = req.negative_prompt.as_deref().filter(|s| !s.is_empty()) {
            cmd.arg("-n").arg(neg);
        }
        if (req.guidance_scale - 1.0).abs() > f32::EPSILON {
            cmd.arg("-w").arg(format!("{}", req.guidance_scale));
        }
        if req.steps > 0 {
            cmd.arg("-l").arg(req.steps.to_string());
        }
        if req.seed > 0 {
            cmd.arg("-r").arg(req.seed.to_string());
        }
        if let Some(gpu) = self.gpu_id {
            cmd.arg("-g").arg(gpu.to_string());
        }
        if let Some(lora) = req.lora_path.as_deref().filter(|s| !s.is_empty()) {
            cmd.arg("--lora")
                .arg(lora)
                .arg("--lora-scale")
                .arg(format!("{}", req.lora_scale));
        }
        if let Some(ctrl_img) = req.control_image_path.as_deref().filter(|s| !s.is_empty()) {
            cmd.arg("-c")
                .arg(ctrl_img)
                .arg("--control-scale")
                .arg(format!("{}", req.control_scale));
            if let Some(ctrl_net) = req.controlnet_path.as_deref().filter(|s| !s.is_empty()) {
                cmd.arg("--controlnet").arg(ctrl_net);
            }
        }

        // Write inline reference image buffers to temp files with sniffed extension
        let mut ref_paths: Vec<PathBuf> = req.ref_image_paths.iter().map(PathBuf::from).collect();
        for (idx, bytes) in req.ref_image_buffers.iter().enumerate() {
            let ref_ext = detect_image_ext(bytes);
            let p = job_dir.join(format!("ref_{idx}.{ref_ext}"));
            fs::write(&p, bytes).map_err(|e| format!("failed to write ref image {idx}: {e}"))?;
            ref_paths.push(p);
        }
        for p in &ref_paths {
            cmd.arg("-i").arg(p);
        }

        let started = Instant::now();
        let output = cmd
            .output()
            .map_err(|e| format!("failed to execute '{}': {e}", self.bin_path.display()))?;
        let wall_ms = started.elapsed().as_secs_f64() * 1000.0;

        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        let combined_log = format!("{stdout}\n{stderr}");

        if !output.status.success() {
            return Err(format!(
                "qwenimage-ncnn-vulkan exited with {}: {}",
                output.status,
                combined_log.trim()
            ));
        }

        let mut timings = parse_timings(&combined_log);
        if timings.total_ms <= 0.0 {
            timings.total_ms = wall_ms;
        }

        let batch = req.batch.max(1) as usize;
        let mut images = Vec::with_capacity(batch);
        if batch == 1 {
            let bytes = fs::read(&out_path)
                .map_err(|e| format!("failed to read generated image '{}': {e}", out_path.display()))?;
            images.push(InternalImage {
                bytes,
                width: req.width,
                height: req.height,
                seed: req.seed,
            });
        } else {
            for i in 0..batch {
                let p = job_dir.join(format!("out-{i}.{ext}"));
                let bytes = fs::read(&p)
                    .map_err(|e| format!("failed to read batch image '{}': {e}", p.display()))?;
                images.push(InternalImage {
                    bytes,
                    width: req.width,
                    height: req.height,
                    seed: req.seed.wrapping_add(i as u64),
                });
            }
        }

        Ok(InternalResponse {
            images,
            timings,
            raw_log: combined_log,
        })
    }
}

fn detect_image_ext(bytes: &[u8]) -> &'static str {
    if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        "jpg"
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "webp"
    } else if bytes.len() >= 8 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" {
        "png"
    } else if bytes.len() >= 2 && &bytes[0..2] == b"BM" {
        "bmp"
    } else {
        "png"
    }
}

fn parse_timings(log: &str) -> QiTimings {
    let mut t = QiTimings::default();
    for line in log.lines() {
        let trimmed = line.trim();
        if let Some(v) = parse_ms_line(trimmed, "vision encoder:") {
            t.vision_ms = v;
        } else if let Some(v) = parse_ms_line(trimmed, "text encoder:") {
            t.text_encoder_ms = v;
        } else if let Some(v) = parse_ms_line(trimmed, "vae encoder:") {
            t.vae_encoder_ms = v;
        } else if let Some(v) = parse_ms_line(trimmed, "transformer:") {
            t.transformer_ms = v;
        } else if let Some(v) = parse_ms_line(trimmed, "vae decoder:") {
            t.vae_decoder_ms = v;
        } else if let Some(v) = parse_ms_line(trimmed, "total:") {
            t.total_ms = v;
        }
    }
    t
}

fn parse_ms_line(line: &str, prefix: &str) -> Option<f64> {
    let rest = line.strip_prefix(prefix)?.trim();
    let num_str = rest.strip_suffix("ms")?.trim();
    num_str.parse::<f64>().ok()
}
