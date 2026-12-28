#![deny(clippy::all)]

mod audio_codec;
mod c_abi;
mod cli_backend;
mod cutout_abi;
mod face_abi;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use napi::bindgen_prelude::*;
use napi::threadsafe_function::{ErrorStrategy, ThreadsafeFunction, ThreadsafeFunctionCallMode};
use napi::JsFunction;
use napi_derive::napi;

use c_abi::{CApiBackend, QiTimings};
use cli_backend::CliBackend;
use cutout_abi::{CutoutCApiBackend, InternalCutoutRequest, InternalCutoutResponse};
use face_abi::{FaceCApiBackend, InternalFaceRequest, InternalFaceResponse};

#[napi(object)]
#[derive(Clone)]
pub struct NativeLogEntry {
    pub timestamp_ms: f64,
    pub level: String,
    pub source: String,
    pub tag: String,
    pub message: String,
}

static LOG_SINK: OnceLock<Mutex<Option<ThreadsafeFunction<NativeLogEntry, ErrorStrategy::Fatal>>>> =
    OnceLock::new();

fn level_to_str(level: i32) -> &'static str {
    match level {
        0 => "debug",
        1 => "info",
        2 => "warn",
        _ => "error",
    }
}

pub(crate) fn emit_native_log(level: i32, source: &str, tag: &str, message: &str) {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    let entry = NativeLogEntry {
        timestamp_ms: ts,
        level: level_to_str(level).to_string(),
        source: source.to_string(),
        tag: tag.to_string(),
        message: message.to_string(),
    };
    let cell = LOG_SINK.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = cell.lock() {
        if let Some(tsfn) = guard.as_ref() {
            let _ = tsfn.call(entry, ThreadsafeFunctionCallMode::NonBlocking);
            return;
        }
    }
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "[{source}:{tag}] {message}");
}

/// Register (or clear when null/undefined) an application-level log handler.
/// The native addon remains storage-agnostic and only streams structured log events.
#[napi]
pub fn set_log_handler(env: Env, callback: Option<JsFunction>) -> Result<()> {
    let cell = LOG_SINK.get_or_init(|| Mutex::new(None));
    let mut guard = cell
        .lock()
        .map_err(|_| Error::from_reason("log sink mutex poisoned"))?;
    match callback {
        Some(func) => {
            let mut tsfn: ThreadsafeFunction<NativeLogEntry, ErrorStrategy::Fatal> = func
                .create_threadsafe_function(4096, |ctx| {
                    Ok(vec![ctx.value])
                })?;
            // Do not keep the Node/Bun event loop alive solely because a log handler is attached.
            let _ = tsfn.unref(&env);
            *guard = Some(tsfn);
        }
        None => {
            *guard = None;
        }
    }
    Ok(())
}

#[napi(object)]
pub struct EngineConfig {
    /// "cli" (prebuilt executable) or "c_api" (persistent qwenimage_c.dll)
    pub backend: String,
    /// Path to model folder (e.g. ./models/qwenimage21-q4-base-4step)
    pub model_dir: String,
    /// Path to qwenimage-ncnn-vulkan.exe (required when backend == "cli")
    pub bin_path: Option<String>,
    /// Path to qwenimage_c.dll (required when backend == "c_api")
    pub dll_path: Option<String>,
    /// GPU index (-1 = CPU, omit or 233 = auto)
    pub gpu_id: Option<i32>,
    /// Keep models resident in VRAM/RAM when using c_api
    pub keep_resident: Option<bool>,
    /// Auto-unload VRAM after N idle seconds (0 = never unload, default = 300)
    pub idle_unload_sec: Option<u32>,
}

#[napi(object)]
pub struct GenerateOptions {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub guidance_scale: Option<f64>,
    pub width: Option<i32>,
    pub height: Option<i32>,
    pub steps: Option<i32>,
    pub batch: Option<i32>,
    pub seed: Option<i64>,
    /// "png", "jpeg", or "webp"
    pub output_format: Option<String>,
    pub lora_path: Option<String>,
    pub lora_scale: Option<f64>,
    pub control_image_path: Option<String>,
    pub controlnet_path: Option<String>,
    pub control_scale: Option<f64>,
    /// Optional reference image file paths (for editing)
    pub ref_image_paths: Option<Vec<String>>,
    /// Optional inline reference image buffers (PNG/JPEG/WebP bytes from HTTP upload)
    pub ref_image_buffers: Option<Vec<Buffer>>,
    /// Optional precomputed QIC1 condition blob from a remote encoder worker
    pub precomputed_condition_data: Option<Buffer>,
    /// Deterministic cache key for KV cache & condition_cache reuse
    pub precomputed_condition_key: Option<String>,
    /// True if the precomputed condition is for Edit mode (false for T2I)
    pub precomputed_condition_is_edit: Option<bool>,
}

#[napi(object)]
pub struct StageTimings {
    pub vision_ms: f64,
    pub text_encoder_ms: f64,
    pub vae_encoder_ms: f64,
    pub transformer_ms: f64,
    pub vae_decoder_ms: f64,
    pub total_ms: f64,
}

#[napi(object)]
pub struct GeneratedImage {
    pub data: Buffer,
    pub width: i32,
    pub height: i32,
    pub seed: i64,
}

#[napi(object)]
pub struct GenerateResult {
    pub images: Vec<GeneratedImage>,
    pub timings: StageTimings,
    pub backend: String,
}

#[napi(object)]
pub struct EncodeConditionResult {
    pub condition_data: Buffer,
    pub condition_key: String,
    pub is_edit: bool,
    pub timings: StageTimings,
    pub backend: String,
}

#[napi(object)]
pub struct EngineStatus {
    pub backend: String,
    pub model_dir: String,
    pub queued_jobs: u32,
    pub ready: bool,
    pub models_loaded: bool,
    pub idle_unload_sec: u32,
}

pub struct InternalRequest {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub guidance_scale: f32,
    pub width: i32,
    pub height: i32,
    pub steps: i32,
    pub batch: i32,
    pub seed: u64,
    pub output_format: String,
    pub lora_path: Option<String>,
    pub lora_scale: f32,
    pub control_image_path: Option<String>,
    pub controlnet_path: Option<String>,
    pub control_scale: f32,
    pub ref_image_paths: Vec<String>,
    pub ref_image_buffers: Vec<Vec<u8>>,
    pub precomputed_condition_data: Option<Vec<u8>>,
    pub precomputed_condition_key: Option<String>,
    pub precomputed_condition_is_edit: bool,
}

pub struct InternalEncodeResponse {
    pub condition_data: Vec<u8>,
    pub condition_key: String,
    pub is_edit: bool,
    pub timings: QiTimings,
}

pub struct InternalImage {
    pub bytes: Vec<u8>,
    pub width: i32,
    pub height: i32,
    pub seed: u64,
}

pub struct InternalResponse {
    pub images: Vec<InternalImage>,
    pub timings: QiTimings,
    #[allow(dead_code)]
    pub raw_log: String,
}

enum WorkerBackend {
    Cli(CliBackend),
    CApi(CApiBackend),
}

struct QueueGuard(Arc<AtomicUsize>);

impl Drop for QueueGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

struct WorkerJob {
    req: InternalRequest,
    reply: mpsc::Sender<std::result::Result<InternalResponse, String>>,
    _guard: QueueGuard,
}

struct EncodeJob {
    req: InternalRequest,
    reply: mpsc::Sender<std::result::Result<InternalEncodeResponse, String>>,
    _guard: QueueGuard,
}

enum WorkerCommand {
    Generate(Box<WorkerJob>),
    EncodeCondition(Box<EncodeJob>),
    HasCondition {
        key: String,
        is_edit: bool,
        reply: mpsc::Sender<bool>,
    },
    Unload(mpsc::Sender<()>),
}

#[napi]
pub struct QwenEngine {
    backend_name: String,
    model_dir: String,
    tx: mpsc::Sender<WorkerCommand>,
    queued: Arc<AtomicUsize>,
    models_loaded: Arc<AtomicBool>,
    idle_unload_sec: u32,
    cancel_slot: Arc<Mutex<Option<c_abi::CancelHandle>>>,
}

#[napi]
impl QwenEngine {
    #[napi(constructor)]
    pub fn new(config: EngineConfig) -> Result<Self> {
        let backend_name = config.backend.to_ascii_lowercase();
        let model_dir = config.model_dir.clone();
        let idle_unload_sec = config.idle_unload_sec.unwrap_or(300);

        let (init_tx, init_rx) = mpsc::channel::<std::result::Result<Arc<Mutex<Option<c_abi::CancelHandle>>>, String>>();
        let (job_tx, job_rx) = mpsc::channel::<WorkerCommand>();
        let queued = Arc::new(AtomicUsize::new(0));
        let models_loaded = Arc::new(AtomicBool::new(false));
        let loaded_worker = Arc::clone(&models_loaded);

        let backend_mode = backend_name.clone();
        thread::Builder::new()
            .name("qwenimage-gpu-worker".to_string())
            .spawn(move || {
                let backend_res = match backend_mode.as_str() {
                    "c_api" => {
                        let dll = match config.dll_path {
                            Some(p) => PathBuf::from(p),
                            None => {
                                let _ = init_tx.send(Err("dll_path is required for c_api backend".into()));
                                return;
                            }
                        };
                        CApiBackend::load(
                            &dll,
                            &config.model_dir,
                            config.gpu_id.unwrap_or(233),
                            config.keep_resident.unwrap_or(true),
                        )
                        .map(WorkerBackend::CApi)
                    }
                    "cli" => {
                        let bin = match config.bin_path {
                            Some(p) => PathBuf::from(p),
                            None => {
                                let _ = init_tx.send(Err("bin_path is required for cli backend".into()));
                                return;
                            }
                        };
                        CliBackend::new(bin, PathBuf::from(&config.model_dir), config.gpu_id)
                            .map(WorkerBackend::Cli)
                    }
                    other => Err(format!("unsupported backend '{other}', expected 'cli' or 'c_api'")),
                };

                let mut backend = match backend_res {
                    Ok(b) => {
                        let slot = match &b {
                            WorkerBackend::CApi(api) => api.cancel_slot(),
                            WorkerBackend::Cli(_) => Arc::new(Mutex::new(None)),
                        };
                        let _ = init_tx.send(Ok(slot));
                        b
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };

                loop {
                    let next_cmd = if idle_unload_sec > 0 && loaded_worker.load(Ordering::SeqCst) {
                        match job_rx.recv_timeout(Duration::from_secs(idle_unload_sec as u64)) {
                            Ok(cmd) => Some(cmd),
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                if let WorkerBackend::CApi(api) = &mut backend {
                                    if api.is_loaded() {
                                        emit_native_log(
                                            1,
                                            "rust",
                                            "worker",
                                            &format!("idle for {}s, unloading VRAM models", idle_unload_sec),
                                        );
                                        api.unload();
                                    }
                                    loaded_worker.store(api.is_loaded(), Ordering::SeqCst);
                                }
                                continue;
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => None,
                        }
                    } else {
                        job_rx.recv().ok()
                    };

                    let Some(cmd) = next_cmd else {
                        break;
                    };

                    match cmd {
                        WorkerCommand::Generate(job) => {
                            let result = match &mut backend {
                                WorkerBackend::Cli(cli) => cli.generate(&job.req),
                                WorkerBackend::CApi(api) => {
                                    let r = api.generate(&job.req);
                                    loaded_worker.store(api.is_loaded(), Ordering::SeqCst);
                                    r
                                }
                            };
                            let _ = job.reply.send(result);
                        }
                        WorkerCommand::EncodeCondition(job) => {
                            let result = match &mut backend {
                                WorkerBackend::Cli(_) => {
                                    Err("encode_condition is only supported on c_api backend".to_string())
                                }
                                WorkerBackend::CApi(api) => {
                                    let r = api.encode_condition(&job.req);
                                    loaded_worker.store(api.is_loaded(), Ordering::SeqCst);
                                    r
                                }
                            };
                            let _ = job.reply.send(result);
                        }
                        WorkerCommand::HasCondition { key, is_edit, reply } => {
                            let hit = match &backend {
                                WorkerBackend::Cli(_) => false,
                                WorkerBackend::CApi(api) => api.has_condition(&key, is_edit),
                            };
                            let _ = reply.send(hit);
                        }
                        WorkerCommand::Unload(done_tx) => {
                            if let WorkerBackend::CApi(api) = &mut backend {
                                api.unload();
                                loaded_worker.store(api.is_loaded(), Ordering::SeqCst);
                            }
                            let _ = done_tx.send(());
                        }
                    }
                }
            })
            .map_err(|e| Error::from_reason(format!("failed to spawn GPU worker thread: {e}")))?;

        match init_rx.recv() {
            Ok(Ok(cancel_slot)) => Ok(Self {
                backend_name,
                model_dir,
                tx: job_tx,
                queued,
                models_loaded,
                idle_unload_sec,
                cancel_slot,
            }),
            Ok(Err(e)) => Err(Error::from_reason(e)),
            Err(e) => Err(Error::from_reason(format!("worker init channel closed: {e}"))),
        }
    }

    #[napi]
    pub fn cancel_current(&self) {
        if let Ok(guard) = self.cancel_slot.lock() {
            if let Some(handle) = guard.as_ref() {
                handle.cancel();
            }
        }
    }

    #[napi]
    pub fn status(&self) -> EngineStatus {
        EngineStatus {
            backend: self.backend_name.clone(),
            model_dir: self.model_dir.clone(),
            queued_jobs: self.queued.load(Ordering::SeqCst) as u32,
            ready: true,
            models_loaded: self.models_loaded.load(Ordering::SeqCst),
            idle_unload_sec: self.idle_unload_sec,
        }
    }

    #[napi]
    pub fn unload(&self) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.tx
            .send(WorkerCommand::Unload(tx))
            .map_err(|e| Error::from_reason(format!("GPU worker unavailable: {e}")))?;
        rx.recv()
            .map_err(|e| Error::from_reason(format!("GPU worker failed during unload: {e}")))
    }

    #[napi(ts_return_type = "Promise<GenerateResult>")]
    pub fn generate(&self, options: GenerateOptions) -> AsyncTask<GenerateTask> {
        let internal_req = InternalRequest {
            prompt: options.prompt,
            negative_prompt: options.negative_prompt,
            guidance_scale: options.guidance_scale.unwrap_or(1.0) as f32,
            width: options.width.unwrap_or(1024),
            height: options.height.unwrap_or(1024),
            steps: options.steps.unwrap_or(0),
            batch: options.batch.unwrap_or(1).max(1),
            seed: options.seed.unwrap_or(0).max(0) as u64,
            output_format: options.output_format.unwrap_or_else(|| "png".to_string()),
            lora_path: options.lora_path,
            lora_scale: options.lora_scale.unwrap_or(1.0) as f32,
            control_image_path: options.control_image_path,
            controlnet_path: options.controlnet_path,
            control_scale: options.control_scale.unwrap_or(1.0) as f32,
            ref_image_paths: options.ref_image_paths.unwrap_or_default(),
            ref_image_buffers: options
                .ref_image_buffers
                .unwrap_or_default()
                .into_iter()
                .map(|b| b.to_vec())
                .collect(),
            precomputed_condition_data: options.precomputed_condition_data.map(|b| b.to_vec()),
            precomputed_condition_key: options.precomputed_condition_key,
            precomputed_condition_is_edit: options.precomputed_condition_is_edit.unwrap_or(false),
        };

        self.queued.fetch_add(1, Ordering::SeqCst);
        let guard = QueueGuard(Arc::clone(&self.queued));
        AsyncTask::new(GenerateTask {
            tx: self.tx.clone(),
            guard: Some(guard),
            backend_name: self.backend_name.clone(),
            req: Some(internal_req),
        })
    }

    #[napi(ts_return_type = "Promise<EncodeConditionResult>")]
    pub fn encode_condition(&self, options: GenerateOptions) -> AsyncTask<EncodeTask> {
        let internal_req = InternalRequest {
            prompt: options.prompt,
            negative_prompt: options.negative_prompt,
            guidance_scale: options.guidance_scale.unwrap_or(1.0) as f32,
            width: options.width.unwrap_or(1024),
            height: options.height.unwrap_or(1024),
            steps: options.steps.unwrap_or(0),
            batch: options.batch.unwrap_or(1).max(1),
            seed: options.seed.unwrap_or(0).max(0) as u64,
            output_format: options.output_format.unwrap_or_else(|| "png".to_string()),
            lora_path: None,
            lora_scale: 1.0,
            control_image_path: None,
            controlnet_path: None,
            control_scale: 1.0,
            ref_image_paths: options.ref_image_paths.unwrap_or_default(),
            ref_image_buffers: options
                .ref_image_buffers
                .unwrap_or_default()
                .into_iter()
                .map(|b| b.to_vec())
                .collect(),
            precomputed_condition_data: None,
            precomputed_condition_key: options.precomputed_condition_key,
            precomputed_condition_is_edit: options.precomputed_condition_is_edit.unwrap_or(false),
        };

        self.queued.fetch_add(1, Ordering::SeqCst);
        let guard = QueueGuard(Arc::clone(&self.queued));
        AsyncTask::new(EncodeTask {
            tx: self.tx.clone(),
            guard: Some(guard),
            backend_name: self.backend_name.clone(),
            req: Some(internal_req),
        })
    }

    #[napi]
    pub fn has_condition(&self, condition_key: String, is_edit: bool) -> Result<bool> {
        let (tx, rx) = mpsc::channel();
        self.tx
            .send(WorkerCommand::HasCondition {
                key: condition_key,
                is_edit,
                reply: tx,
            })
            .map_err(|e| Error::from_reason(format!("GPU worker unavailable: {e}")))?;
        rx.recv()
            .map_err(|e| Error::from_reason(format!("GPU worker failed during has_condition: {e}")))
    }
}

pub struct EncodeTask {
    tx: mpsc::Sender<WorkerCommand>,
    guard: Option<QueueGuard>,
    backend_name: String,
    req: Option<InternalRequest>,
}

#[napi]
impl Task for EncodeTask {
    type Output = InternalEncodeResponse;
    type JsValue = EncodeConditionResult;

    fn compute(&mut self) -> Result<Self::Output> {
        let req = self
            .req
            .take()
            .ok_or_else(|| Error::from_reason("internal encode request already consumed"))?;
        let guard = self
            .guard
            .take()
            .ok_or_else(|| Error::from_reason("queue guard already consumed"))?;
        let (reply_tx, reply_rx) = mpsc::channel();
        if let Err(e) = self.tx.send(WorkerCommand::EncodeCondition(Box::new(EncodeJob {
            req,
            reply: reply_tx,
            _guard: guard,
        }))) {
            return Err(Error::from_reason(format!("GPU worker unavailable: {e}")));
        }

        match reply_rx.recv() {
            Ok(Ok(resp)) => Ok(resp),
            Ok(Err(msg)) => Err(Error::from_reason(msg)),
            Err(e) => Err(Error::from_reason(format!("GPU worker crashed: {e}"))),
        }
    }

    fn resolve(&mut self, _env: Env, output: Self::Output) -> Result<Self::JsValue> {
        Ok(EncodeConditionResult {
            condition_data: Buffer::from(output.condition_data),
            condition_key: output.condition_key,
            is_edit: output.is_edit,
            timings: StageTimings {
                vision_ms: output.timings.vision_ms,
                text_encoder_ms: output.timings.text_encoder_ms,
                vae_encoder_ms: output.timings.vae_encoder_ms,
                transformer_ms: output.timings.transformer_ms,
                vae_decoder_ms: output.timings.vae_decoder_ms,
                total_ms: output.timings.total_ms,
            },
            backend: self.backend_name.clone(),
        })
    }
}

pub struct GenerateTask {
    tx: mpsc::Sender<WorkerCommand>,
    guard: Option<QueueGuard>,
    backend_name: String,
    req: Option<InternalRequest>,
}

#[napi]
impl Task for GenerateTask {
    type Output = InternalResponse;
    type JsValue = GenerateResult;

    fn compute(&mut self) -> Result<Self::Output> {
        let req = self
            .req
            .take()
            .ok_or_else(|| Error::from_reason("internal request already consumed"))?;
        let guard = self
            .guard
            .take()
            .ok_or_else(|| Error::from_reason("queue guard already consumed"))?;
        let (reply_tx, reply_rx) = mpsc::channel();
        if let Err(e) = self.tx.send(WorkerCommand::Generate(Box::new(WorkerJob {
            req,
            reply: reply_tx,
            _guard: guard,
        }))) {
            return Err(Error::from_reason(format!("GPU worker unavailable: {e}")));
        }

        match reply_rx.recv() {
            Ok(Ok(resp)) => Ok(resp),
            Ok(Err(msg)) => Err(Error::from_reason(msg)),
            Err(e) => Err(Error::from_reason(format!("GPU worker crashed: {e}"))),
        }
    }

    fn resolve(&mut self, _env: Env, output: Self::Output) -> Result<Self::JsValue> {
        let images = output
            .images
            .into_iter()
            .map(|img| GeneratedImage {
                data: Buffer::from(img.bytes),
                width: img.width,
                height: img.height,
                seed: img.seed as i64,
            })
            .collect();

        Ok(GenerateResult {
            images,
            timings: StageTimings {
                vision_ms: output.timings.vision_ms,
                text_encoder_ms: output.timings.text_encoder_ms,
                vae_encoder_ms: output.timings.vae_encoder_ms,
                transformer_ms: output.timings.transformer_ms,
                vae_decoder_ms: output.timings.vae_decoder_ms,
                total_ms: output.timings.total_ms,
            },
            backend: self.backend_name.clone(),
        })
    }
}

/* ── BiRefNet Cutout N-API Engine ────────────────────────────────────────── */

#[napi(object)]
pub struct CutoutEngineConfig {
    /// Path to BiRefNet_dynamic model directory (containing the 5 ncnn files)
    pub model_dir: String,
    /// Path to qwenimage_c.dll / libqwenimage_c.so / libqwenimage_c.dylib
    pub dll_path: String,
    /// GPU index (-1 = CPU, omit or 233 = auto)
    pub gpu_id: Option<i32>,
    /// CPU thread count for DeformableConv2D fallback (0 or omit = 8)
    pub num_threads: Option<i32>,
    /// Keep models resident across calls (default true)
    pub keep_resident: Option<bool>,
    /// Auto-unload VRAM after N idle seconds (0 = never unload, default = 300)
    pub idle_unload_sec: Option<u32>,
}

#[napi(object)]
pub struct CutoutOptions {
    /// Encoded input image bytes (JPEG/PNG/WebP)
    pub image_buffer: Buffer,
    /// "white" (default) or "transparent"
    pub bg: Option<String>,
    /// Optional output format override: "jpeg", "png", or "webp"
    pub output_format: Option<String>,
    /// When true, also return grayscale PNG mask buffer
    pub return_mask: Option<bool>,
}

#[napi(object)]
pub struct CutoutTimings {
    pub load_ms: f64,
    pub preprocess_ms: f64,
    pub bb_full_ms: f64,
    pub bb_half_ms: f64,
    pub decoder_ms: f64,
    pub postprocess_ms: f64,
    pub total_ms: f64,
}

#[napi(object)]
pub struct CutoutResult {
    pub data: Buffer,
    pub content_type: String,
    pub mask_data: Option<Buffer>,
    pub width: i32,
    pub height: i32,
    pub foreground_ratio: f64,
    pub timings: CutoutTimings,
    pub model: String,
}

#[napi(object)]
pub struct CutoutEngineStatus {
    pub model_dir: String,
    pub queued_jobs: u32,
    pub ready: bool,
    pub models_loaded: bool,
    pub idle_unload_sec: u32,
}

struct CutoutJob {
    req: InternalCutoutRequest,
    reply: mpsc::Sender<std::result::Result<InternalCutoutResponse, String>>,
    _guard: QueueGuard,
}

enum CutoutCommand {
    Run(Box<CutoutJob>),
    Unload(mpsc::Sender<()>),
}

#[napi]
pub struct CutoutEngine {
    model_dir: String,
    tx: mpsc::Sender<CutoutCommand>,
    queued: Arc<AtomicUsize>,
    models_loaded: Arc<AtomicBool>,
    idle_unload_sec: u32,
}

#[napi]
impl CutoutEngine {
    #[napi(constructor)]
    pub fn new(config: CutoutEngineConfig) -> Result<Self> {
        let model_dir = config.model_dir.clone();
        let idle_unload_sec = config.idle_unload_sec.unwrap_or(300);

        let (init_tx, init_rx) = mpsc::channel::<std::result::Result<(), String>>();
        let (job_tx, job_rx) = mpsc::channel::<CutoutCommand>();
        let queued = Arc::new(AtomicUsize::new(0));
        let models_loaded = Arc::new(AtomicBool::new(false));
        let loaded_worker = Arc::clone(&models_loaded);

        thread::Builder::new()
            .name("birefnet-cutout-worker".to_string())
            .spawn(move || {
                let dll = PathBuf::from(&config.dll_path);
                let mut backend = match CutoutCApiBackend::load(
                    &dll,
                    &config.model_dir,
                    config.gpu_id.unwrap_or(233),
                    config.num_threads.unwrap_or(0),
                    config.keep_resident.unwrap_or(true),
                ) {
                    Ok(b) => {
                        let _ = init_tx.send(Ok(()));
                        b
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };

                loop {
                    let next_cmd = if idle_unload_sec > 0 && loaded_worker.load(Ordering::SeqCst) {
                        match job_rx.recv_timeout(Duration::from_secs(idle_unload_sec as u64)) {
                            Ok(cmd) => Some(cmd),
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                if backend.is_loaded() {
                                    emit_native_log(
                                        1,
                                        "rust",
                                        "cutout",
                                        &format!("idle for {}s, unloading BiRefNet models", idle_unload_sec),
                                    );
                                    backend.unload();
                                }
                                loaded_worker.store(backend.is_loaded(), Ordering::SeqCst);
                                continue;
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => None,
                        }
                    } else {
                        job_rx.recv().ok()
                    };

                    let Some(cmd) = next_cmd else {
                        break;
                    };

                    match cmd {
                        CutoutCommand::Run(job) => {
                            let res = backend.run(&job.req);
                            loaded_worker.store(backend.is_loaded(), Ordering::SeqCst);
                            let _ = job.reply.send(res);
                        }
                        CutoutCommand::Unload(done_tx) => {
                            backend.unload();
                            loaded_worker.store(backend.is_loaded(), Ordering::SeqCst);
                            let _ = done_tx.send(());
                        }
                    }
                }
            })
            .map_err(|e| Error::from_reason(format!("failed to spawn cutout worker thread: {e}")))?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                model_dir,
                tx: job_tx,
                queued,
                models_loaded,
                idle_unload_sec,
            }),
            Ok(Err(e)) => Err(Error::from_reason(e)),
            Err(e) => Err(Error::from_reason(format!("cutout worker init channel closed: {e}"))),
        }
    }

    #[napi]
    pub fn status(&self) -> CutoutEngineStatus {
        CutoutEngineStatus {
            model_dir: self.model_dir.clone(),
            queued_jobs: self.queued.load(Ordering::SeqCst) as u32,
            ready: true,
            models_loaded: self.models_loaded.load(Ordering::SeqCst),
            idle_unload_sec: self.idle_unload_sec,
        }
    }

    #[napi]
    pub fn unload(&self) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.tx
            .send(CutoutCommand::Unload(tx))
            .map_err(|e| Error::from_reason(format!("cutout worker unavailable: {e}")))?;
        rx.recv()
            .map_err(|e| Error::from_reason(format!("cutout worker failed during unload: {e}")))
    }

    #[napi(ts_return_type = "Promise<CutoutResult>")]
    pub fn cutout(&self, options: CutoutOptions) -> AsyncTask<CutoutTask> {
        let internal_req = InternalCutoutRequest {
            image_data: options.image_buffer.to_vec(),
            bg: options.bg.unwrap_or_else(|| "white".to_string()),
            output_format: options.output_format,
            return_mask: options.return_mask.unwrap_or(false),
        };

        self.queued.fetch_add(1, Ordering::SeqCst);
        let guard = QueueGuard(Arc::clone(&self.queued));
        AsyncTask::new(CutoutTask {
            tx: self.tx.clone(),
            guard: Some(guard),
            req: Some(internal_req),
        })
    }
}

pub struct CutoutTask {
    tx: mpsc::Sender<CutoutCommand>,
    guard: Option<QueueGuard>,
    req: Option<InternalCutoutRequest>,
}

#[napi]
impl Task for CutoutTask {
    type Output = InternalCutoutResponse;
    type JsValue = CutoutResult;

    fn compute(&mut self) -> Result<Self::Output> {
        let req = self
            .req
            .take()
            .ok_or_else(|| Error::from_reason("cutout request already consumed"))?;
        let guard = self
            .guard
            .take()
            .ok_or_else(|| Error::from_reason("cutout queue guard already consumed"))?;
        let (reply_tx, reply_rx) = mpsc::channel();
        if let Err(e) = self.tx.send(CutoutCommand::Run(Box::new(CutoutJob {
            req,
            reply: reply_tx,
            _guard: guard,
        }))) {
            return Err(Error::from_reason(format!("cutout worker unavailable: {e}")));
        }

        match reply_rx.recv() {
            Ok(Ok(resp)) => Ok(resp),
            Ok(Err(msg)) => Err(Error::from_reason(msg)),
            Err(e) => Err(Error::from_reason(format!("cutout worker crashed: {e}"))),
        }
    }

    fn resolve(&mut self, _env: Env, output: Self::Output) -> Result<Self::JsValue> {
        Ok(CutoutResult {
            data: Buffer::from(output.image_bytes),
            content_type: output.content_type,
            mask_data: output.mask_bytes.map(Buffer::from),
            width: output.width,
            height: output.height,
            foreground_ratio: output.foreground_ratio,
            timings: CutoutTimings {
                load_ms: output.timings.load_ms,
                preprocess_ms: output.timings.preprocess_ms,
                bb_full_ms: output.timings.bb_full_ms,
                bb_half_ms: output.timings.bb_half_ms,
                decoder_ms: output.timings.decoder_ms,
                postprocess_ms: output.timings.postprocess_ms,
                total_ms: output.timings.total_ms,
            },
            model: "birefnet_dynamic_ncnn_fp16".to_string(),
        })
    }
}

/* ── Dual-Core Face Engine (SCRFD-10G + LVFace-B ViT + glintr100 CNN) ────── */

#[napi(object)]
pub struct FaceEngineConfig {
    pub model_dir: String,
    pub dll_path: String,
    /// GPU index (-1 = CPU default for zero VRAM contention, >=0 = Vulkan GPU)
    pub gpu_id: Option<i32>,
    pub num_threads: Option<i32>,
    pub keep_resident: Option<bool>,
    pub idle_unload_sec: Option<u32>,
}

#[napi(object)]
pub struct FaceDetectOptions {
    pub image_buffer: Buffer,
    pub score_threshold: Option<f64>,
    pub nms_threshold: Option<f64>,
    pub max_faces: Option<i32>,
    pub extract_embeddings: Option<bool>,
}

#[napi(object)]
pub struct DetectedFaceItem {
    pub bbox: Vec<f64>,
    pub det_score: f64,
    pub face_height_ratio: f64,
    pub landmarks: Vec<f64>,
    pub vit_embedding: Option<Vec<f64>>,
    pub vit_raw_norm: f64,
    pub cnn_embedding: Option<Vec<f64>>,
    pub cnn_raw_norm: f64,
}

#[napi(object)]
pub struct FaceTimings {
    pub load_ms: f64,
    pub decode_ms: f64,
    pub detect_ms: f64,
    pub vit_ms: f64,
    pub cnn_ms: f64,
    pub total_ms: f64,
}

#[napi(object)]
pub struct FaceDetectResult {
    pub pack_id: String,
    pub width: i32,
    pub height: i32,
    pub has_vit: bool,
    pub has_cnn: bool,
    pub faces: Vec<DetectedFaceItem>,
    pub timings: FaceTimings,
}

#[napi(object)]
pub struct FaceEngineStatus {
    pub model_dir: String,
    pub queued_jobs: u32,
    pub ready: bool,
    pub models_loaded: bool,
    pub idle_unload_sec: u32,
}

struct FaceJob {
    req: InternalFaceRequest,
    reply: mpsc::Sender<std::result::Result<InternalFaceResponse, String>>,
    _guard: QueueGuard,
}

enum FaceCommand {
    Detect(Box<FaceJob>),
    Unload(mpsc::Sender<()>),
}

#[napi]
pub struct FaceEngine {
    model_dir: String,
    tx: mpsc::Sender<FaceCommand>,
    queued: Arc<AtomicUsize>,
    models_loaded: Arc<AtomicBool>,
    idle_unload_sec: u32,
}

#[napi]
impl FaceEngine {
    #[napi(constructor)]
    pub fn new(config: FaceEngineConfig) -> Result<Self> {
        let model_dir = config.model_dir.clone();
        let idle_unload_sec = config.idle_unload_sec.unwrap_or(600);

        let (init_tx, init_rx) = mpsc::channel::<std::result::Result<(), String>>();
        let (job_tx, job_rx) = mpsc::channel::<FaceCommand>();
        let queued = Arc::new(AtomicUsize::new(0));
        let models_loaded = Arc::new(AtomicBool::new(false));
        let loaded_worker = Arc::clone(&models_loaded);

        thread::Builder::new()
            .name("ncnn-face-worker".to_string())
            .spawn(move || {
                let dll = PathBuf::from(&config.dll_path);
                let mut backend = match FaceCApiBackend::load(
                    &dll,
                    &config.model_dir,
                    config.gpu_id.unwrap_or(-1),
                    config.num_threads.unwrap_or(0),
                    config.keep_resident.unwrap_or(true),
                ) {
                    Ok(b) => {
                        let _ = init_tx.send(Ok(()));
                        b
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };

                loop {
                    let next_cmd = if idle_unload_sec > 0 && loaded_worker.load(Ordering::SeqCst) {
                        match job_rx.recv_timeout(Duration::from_secs(idle_unload_sec as u64)) {
                            Ok(cmd) => Some(cmd),
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                if backend.is_loaded() {
                                    emit_native_log(
                                        1,
                                        "rust",
                                        "face",
                                        &format!("idle for {}s, unloading face engine models", idle_unload_sec),
                                    );
                                    backend.unload();
                                }
                                loaded_worker.store(backend.is_loaded(), Ordering::SeqCst);
                                continue;
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => None,
                        }
                    } else {
                        job_rx.recv().ok()
                    };

                    let Some(cmd) = next_cmd else {
                        break;
                    };

                    match cmd {
                        FaceCommand::Detect(job) => {
                            let res = backend.detect(&job.req);
                            loaded_worker.store(backend.is_loaded(), Ordering::SeqCst);
                            let _ = job.reply.send(res);
                        }
                        FaceCommand::Unload(done_tx) => {
                            backend.unload();
                            loaded_worker.store(backend.is_loaded(), Ordering::SeqCst);
                            let _ = done_tx.send(());
                        }
                    }
                }
            })
            .map_err(|e| Error::from_reason(format!("failed to spawn face worker thread: {e}")))?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                model_dir,
                tx: job_tx,
                queued,
                models_loaded,
                idle_unload_sec,
            }),
            Ok(Err(e)) => Err(Error::from_reason(e)),
            Err(e) => Err(Error::from_reason(format!("face worker init channel closed: {e}"))),
        }
    }

    #[napi]
    pub fn status(&self) -> FaceEngineStatus {
        FaceEngineStatus {
            model_dir: self.model_dir.clone(),
            queued_jobs: self.queued.load(Ordering::SeqCst) as u32,
            ready: true,
            models_loaded: self.models_loaded.load(Ordering::SeqCst),
            idle_unload_sec: self.idle_unload_sec,
        }
    }

    #[napi]
    pub fn unload(&self) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.tx
            .send(FaceCommand::Unload(tx))
            .map_err(|e| Error::from_reason(format!("face worker unavailable: {e}")))?;
        rx.recv()
            .map_err(|e| Error::from_reason(format!("face worker failed during unload: {e}")))
    }

    #[napi(ts_return_type = "Promise<FaceDetectResult>")]
    pub fn detect(&self, options: FaceDetectOptions) -> AsyncTask<FaceTask> {
        let internal_req = InternalFaceRequest {
            image_data: options.image_buffer.to_vec(),
            score_threshold: options.score_threshold.unwrap_or(0.5) as f32,
            nms_threshold: options.nms_threshold.unwrap_or(0.4) as f32,
            max_faces: options.max_faces.unwrap_or(16),
            extract_embeddings: options.extract_embeddings.unwrap_or(true),
        };

        self.queued.fetch_add(1, Ordering::SeqCst);
        let guard = QueueGuard(Arc::clone(&self.queued));
        AsyncTask::new(FaceTask {
            tx: self.tx.clone(),
            guard: Some(guard),
            req: Some(internal_req),
        })
    }
}

pub struct FaceTask {
    tx: mpsc::Sender<FaceCommand>,
    guard: Option<QueueGuard>,
    req: Option<InternalFaceRequest>,
}

#[napi]
impl Task for FaceTask {
    type Output = InternalFaceResponse;
    type JsValue = FaceDetectResult;

    fn compute(&mut self) -> Result<Self::Output> {
        let req = self
            .req
            .take()
            .ok_or_else(|| Error::from_reason("face request already consumed"))?;
        let guard = self
            .guard
            .take()
            .ok_or_else(|| Error::from_reason("face queue guard already consumed"))?;
        let (reply_tx, reply_rx) = mpsc::channel();
        if let Err(e) = self.tx.send(FaceCommand::Detect(Box::new(FaceJob {
            req,
            reply: reply_tx,
            _guard: guard,
        }))) {
            return Err(Error::from_reason(format!("face worker unavailable: {e}")));
        }

        match reply_rx.recv() {
            Ok(Ok(resp)) => Ok(resp),
            Ok(Err(msg)) => Err(Error::from_reason(msg)),
            Err(e) => Err(Error::from_reason(format!("face worker crashed: {e}"))),
        }
    }

    fn resolve(&mut self, _env: Env, output: Self::Output) -> Result<Self::JsValue> {
        Ok(FaceDetectResult {
            pack_id: output.pack_id,
            width: output.width,
            height: output.height,
            has_vit: output.has_vit,
            has_cnn: output.has_cnn,
            faces: output
                .faces
                .into_iter()
                .map(|f| DetectedFaceItem {
                    bbox: vec![f.x1, f.y1, f.x2, f.y2],
                    det_score: f.det_score,
                    face_height_ratio: f.face_height_ratio,
                    landmarks: f.landmarks,
                    vit_embedding: f.vit_embedding,
                    vit_raw_norm: f.vit_raw_norm,
                    cnn_embedding: f.cnn_embedding,
                    cnn_raw_norm: f.cnn_raw_norm,
                })
                .collect(),
            timings: FaceTimings {
                load_ms: output.timings.load_ms,
                decode_ms: output.timings.decode_ms,
                detect_ms: output.timings.detect_ms,
                vit_ms: output.timings.vit_ms,
                cnn_ms: output.timings.cnn_ms,
                total_ms: output.timings.total_ms,
            },
        })
    }
}

/// Hint the OS to reclaim freed heap / working-set pages back to system RAM after heavy GPU/model unloads.
#[napi]
pub fn trim_process_memory() -> bool {
    #[cfg(target_os = "windows")]
    {
        extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn SetProcessWorkingSetSize(
                process: *mut std::ffi::c_void,
                min_size: usize,
                max_size: usize,
            ) -> i32;
        }
        unsafe { SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX) != 0 }
    }
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        unsafe { malloc_trim(0) != 0 }
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        false
    }
}
