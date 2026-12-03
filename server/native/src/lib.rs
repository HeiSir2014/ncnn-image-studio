#![deny(clippy::all)]

mod c_abi;
mod cli_backend;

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

enum WorkerCommand {
    Generate(Box<WorkerJob>),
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
