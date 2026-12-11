//! 1:1 FFI bindings for `qwenimage-ncnn-vulkan/src/c_api.h`.
//! Dynamically loads `qwenimage_c.dll` (or `.so`/`.dylib`) at runtime via `libloading`
//! so the Rust addon compiles cleanly even before the C++ DLL is built.

use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use libloading::{Library, Symbol};

// Track log-callback refcount per loaded DLL (`fn_set_log as usize`) so switching between
// qwenimage_c / h3image_c / zimage_c / flux3_c never drops or skips another DLL's callback.
static LOG_CB_REFCOUNT: OnceLock<Mutex<HashMap<usize, usize>>> = OnceLock::new();

// Pin every loaded Vulkan engine DLL for the lifetime of the process so GC-triggered drops
// never call FreeLibrary()/dlclose() on a static libncnn Vulkan ICD while another engine is active.
// VRAM and RAM are still 100% freed by qi_engine_unload() / qi_engine_destroy().
static LOADED_LIBS: OnceLock<Mutex<HashMap<PathBuf, Arc<Library>>>> = OnceLock::new();

pub(crate) fn load_library_pinned(dll_path: &Path) -> Result<Arc<Library>, String> {
    let key = std::fs::canonicalize(dll_path).unwrap_or_else(|_| dll_path.to_path_buf());
    let mu = LOADED_LIBS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = mu.lock().map_err(|_| "loaded library cache mutex poisoned".to_string())?;
    if let Some(existing) = map.get(&key) {
        return Ok(Arc::clone(existing));
    }
    let lib = unsafe {
        Library::new(dll_path)
            .map_err(|e| format!("failed to load C ABI library '{}': {e}", dll_path.display()))?
    };
    let arc = Arc::new(lib);
    map.insert(key, Arc::clone(&arc));
    Ok(arc)
}

#[repr(C)]
pub struct QiEngine {
    _private: [u8; 0],
}

#[repr(C)]
pub struct QiEngineConfig {
    pub model_dir: *const c_char,
    pub gpu_id: i32,
    pub low_vram: i32,
    pub num_threads: i32,
    pub keep_resident: i32,
}

#[repr(C)]
pub struct QiBufferView {
    pub data: *const u8,
    pub size: usize,
}

#[repr(C)]
pub struct QiGenerateRequest {
    pub prompt: *const c_char,
    pub negative_prompt: *const c_char,
    pub guidance_scale: f32,
    pub width: i32,
    pub height: i32,
    pub steps: i32,
    pub batch: i32,
    pub seed: u64,
    pub output_format: *const c_char,
    pub lora_path: *const c_char,
    pub lora_scale: f32,
    pub control_image: *const c_char,
    pub controlnet_path: *const c_char,
    pub control_scale: f32,
    pub ref_images: *const *const c_char,
    pub ref_image_count: i32,
    pub ref_image_buffers: *const QiBufferView,
    pub ref_image_buffer_count: i32,
    pub precomputed_condition_data: *const u8,
    pub precomputed_condition_size: usize,
    pub precomputed_condition_key: *const c_char,
    pub precomputed_condition_is_edit: i32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct QiTimings {
    pub vision_ms: f64,
    pub text_encoder_ms: f64,
    pub vae_encoder_ms: f64,
    pub transformer_ms: f64,
    pub vae_decoder_ms: f64,
    pub total_ms: f64,
}

#[repr(C)]
pub struct QiImageItem {
    pub data: *mut u8,
    pub size: usize,
    pub width: i32,
    pub height: i32,
    pub seed: u64,
}

#[repr(C)]
pub struct QiGenerateResult {
    pub status_code: i32,
    pub error_message: *mut c_char,
    pub images: *mut QiImageItem,
    pub image_count: i32,
    pub timings: QiTimings,
}

impl Default for QiGenerateResult {
    fn default() -> Self {
        Self {
            status_code: 0,
            error_message: ptr::null_mut(),
            images: ptr::null_mut(),
            image_count: 0,
            timings: QiTimings::default(),
        }
    }
}

#[repr(C)]
pub struct QiEncodeResult {
    pub status_code: i32,
    pub error_message: *mut c_char,
    pub condition_data: *mut u8,
    pub condition_size: usize,
    pub condition_key: *mut c_char,
    pub is_edit: i32,
    pub timings: QiTimings,
}

impl Default for QiEncodeResult {
    fn default() -> Self {
        Self {
            status_code: 0,
            error_message: ptr::null_mut(),
            condition_data: ptr::null_mut(),
            condition_size: 0,
            condition_key: ptr::null_mut(),
            is_edit: 0,
            timings: QiTimings::default(),
        }
    }
}

pub type QiProgressCb = Option<extern "C" fn(step: i32, total_steps: i32, user_data: *mut c_void)>;
pub type QiLogCb = Option<unsafe extern "C" fn(level: i32, tag: *const c_char, message: *const c_char, user_data: *mut c_void)>;

type FnSetLogCallback = unsafe extern "C" fn(QiLogCb, *mut c_void);
type FnEngineCreate = unsafe extern "C" fn(*const QiEngineConfig, *mut c_char, usize) -> *mut QiEngine;
type FnEngineDestroy = unsafe extern "C" fn(*mut QiEngine);
type FnEngineUnload = unsafe extern "C" fn(*mut QiEngine);
type FnEngineIsLoaded = unsafe extern "C" fn(*mut QiEngine) -> i32;
type FnEngineCancel = unsafe extern "C" fn(*mut QiEngine);
type FnEngineGenerate = unsafe extern "C" fn(
    *mut QiEngine,
    *const QiGenerateRequest,
    QiProgressCb,
    *mut c_void,
    *mut QiGenerateResult,
) -> i32;
type FnResultFree = unsafe extern "C" fn(*mut QiGenerateResult);
type FnEngineEncodeCondition =
    unsafe extern "C" fn(*mut QiEngine, *const QiGenerateRequest, *mut QiEncodeResult) -> i32;
type FnEncodeResultFree = unsafe extern "C" fn(*mut QiEncodeResult);
type FnEngineHasCondition = unsafe extern "C" fn(*mut QiEngine, *const c_char, i32) -> i32;

unsafe extern "C" fn cpp_log_trampoline(
    level: i32,
    tag: *const c_char,
    message: *const c_char,
    _user_data: *mut c_void,
) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let tag_str = if tag.is_null() {
            "cpp"
        } else {
            CStr::from_ptr(tag).to_str().unwrap_or("cpp")
        };
        let msg_str = if message.is_null() {
            ""
        } else {
            CStr::from_ptr(message).to_str().unwrap_or("")
        };
        crate::emit_native_log(level, "cpp", tag_str, msg_str);
    }));
}

pub struct CancelHandle {
    engine: *mut QiEngine,
    fn_cancel: FnEngineCancel,
}

unsafe impl Send for CancelHandle {}
unsafe impl Sync for CancelHandle {}

impl CancelHandle {
    pub fn cancel(&self) {
        if !self.engine.is_null() {
            unsafe {
                (self.fn_cancel)(self.engine);
            }
        }
    }
}

pub struct CApiBackend {
    _lib: Arc<Library>,
    engine: *mut QiEngine,
    fn_set_log: Option<FnSetLogCallback>,
    fn_destroy: FnEngineDestroy,
    fn_unload: Option<FnEngineUnload>,
    fn_is_loaded: Option<FnEngineIsLoaded>,
    fn_generate: FnEngineGenerate,
    fn_result_free: FnResultFree,
    fn_encode_condition: Option<FnEngineEncodeCondition>,
    fn_encode_result_free: Option<FnEncodeResultFree>,
    fn_has_condition: Option<FnEngineHasCondition>,
    cancel_slot: Arc<Mutex<Option<CancelHandle>>>,
}

// Safety: Engine is exclusively owned and accessed by the single dedicated GPU worker thread.
unsafe impl Send for CApiBackend {}

impl CApiBackend {
    pub fn load(dll_path: &Path, model_dir: &str, gpu_id: i32, keep_resident: bool) -> Result<Self, String> {
        unsafe {
            let lib = load_library_pinned(dll_path)?;

            let fn_set_log: Option<FnSetLogCallback> = lib
                .get::<FnSetLogCallback>(b"qi_set_log_callback\0")
                .ok()
                .map(|s| *s);
            if let Some(f) = fn_set_log {
                let mu = LOG_CB_REFCOUNT.get_or_init(|| Mutex::new(HashMap::new()));
                if let Ok(mut map) = mu.lock() {
                    let entry = map.entry(f as usize).or_insert(0);
                    if *entry == 0 {
                        f(Some(cpp_log_trampoline), ptr::null_mut());
                    }
                    *entry += 1;
                }
            }

            let fn_create: Symbol<FnEngineCreate> = lib
                .get(b"qi_engine_create\0")
                .map_err(|e| format!("missing symbol qi_engine_create: {e}"))?;
            let fn_destroy: FnEngineDestroy = *lib
                .get::<FnEngineDestroy>(b"qi_engine_destroy\0")
                .map_err(|e| format!("missing symbol qi_engine_destroy: {e}"))?;
            let fn_unload: Option<FnEngineUnload> = lib
                .get::<FnEngineUnload>(b"qi_engine_unload\0")
                .ok()
                .map(|s| *s);
            let fn_is_loaded: Option<FnEngineIsLoaded> = lib
                .get::<FnEngineIsLoaded>(b"qi_engine_is_loaded\0")
                .ok()
                .map(|s| *s);
            let fn_cancel: Option<FnEngineCancel> = lib
                .get::<FnEngineCancel>(b"qi_engine_cancel\0")
                .ok()
                .map(|s| *s);
            let fn_generate: FnEngineGenerate = *lib
                .get::<FnEngineGenerate>(b"qi_engine_generate\0")
                .map_err(|e| format!("missing symbol qi_engine_generate: {e}"))?;
            let fn_result_free: FnResultFree = *lib
                .get::<FnResultFree>(b"qi_result_free\0")
                .map_err(|e| format!("missing symbol qi_result_free: {e}"))?;
            let fn_encode_condition: Option<FnEngineEncodeCondition> = lib
                .get::<FnEngineEncodeCondition>(b"qi_engine_encode_condition\0")
                .ok()
                .map(|s| *s);
            let fn_encode_result_free: Option<FnEncodeResultFree> = lib
                .get::<FnEncodeResultFree>(b"qi_encode_result_free\0")
                .ok()
                .map(|s| *s);
            let fn_has_condition: Option<FnEngineHasCondition> = lib
                .get::<FnEngineHasCondition>(b"qi_engine_has_condition\0")
                .ok()
                .map(|s| *s);

            let c_model_dir = CString::new(model_dir).map_err(|e| e.to_string())?;
            let cfg = QiEngineConfig {
                model_dir: c_model_dir.as_ptr(),
                gpu_id,
                low_vram: -1,
                num_threads: 0,
                keep_resident: if keep_resident { 1 } else { 0 },
            };

            let mut err_buf = vec![0u8; 512];
            let engine = fn_create(&cfg, err_buf.as_mut_ptr() as *mut c_char, err_buf.len());
            if engine.is_null() {
                if let Some(f) = fn_set_log {
                    let mu = LOG_CB_REFCOUNT.get_or_init(|| Mutex::new(HashMap::new()));
                    if let Ok(mut map) = mu.lock() {
                        if let Some(cnt) = map.get_mut(&(f as usize)) {
                            *cnt = cnt.saturating_sub(1);
                            if *cnt == 0 {
                                f(None, ptr::null_mut());
                                map.remove(&(f as usize));
                            }
                        }
                    }
                }
                if let Some(last) = err_buf.last_mut() {
                    *last = 0;
                }
                let msg = CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned();
                return Err(if msg.is_empty() {
                    "qi_engine_create returned null".to_string()
                } else {
                    msg
                });
            }

            let cancel_slot = Arc::new(Mutex::new(fn_cancel.map(|f| CancelHandle {
                engine,
                fn_cancel: f,
            })));

            Ok(Self {
                _lib: lib,
                engine,
                fn_set_log,
                fn_destroy,
                fn_unload,
                fn_is_loaded,
                fn_generate,
                fn_result_free,
                fn_encode_condition,
                fn_encode_result_free,
                fn_has_condition,
                cancel_slot,
            })
        }
    }

    pub fn cancel_slot(&self) -> Arc<Mutex<Option<CancelHandle>>> {
        Arc::clone(&self.cancel_slot)
    }

    pub fn unload(&mut self) {
        if let Some(f) = self.fn_unload {
            unsafe { f(self.engine) };
        }
    }

    pub fn is_loaded(&self) -> bool {
        if let Some(f) = self.fn_is_loaded {
            unsafe { f(self.engine) != 0 }
        } else {
            false
        }
    }

    pub fn generate(&mut self, req: &crate::InternalRequest) -> Result<crate::InternalResponse, String> {
        let c_prompt = CString::new(req.prompt.as_str()).map_err(|e| e.to_string())?;
        let c_neg = req
            .negative_prompt
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(CString::new)
            .transpose()
            .map_err(|e| e.to_string())?;
        let c_fmt = CString::new(req.output_format.as_str()).map_err(|e| e.to_string())?;
        let c_lora = req
            .lora_path
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(CString::new)
            .transpose()
            .map_err(|e| e.to_string())?;
        let c_ctrl_img = req
            .control_image_path
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(CString::new)
            .transpose()
            .map_err(|e| e.to_string())?;
        let c_ctrl_net = req
            .controlnet_path
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(CString::new)
            .transpose()
            .map_err(|e| e.to_string())?;

        let c_refs: Vec<CString> = req
            .ref_image_paths
            .iter()
            .map(|p| CString::new(p.as_str()))
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())?;
        let ref_ptrs: Vec<*const c_char> = c_refs.iter().map(|s| s.as_ptr()).collect();
        let ref_buf_views: Vec<QiBufferView> = req
            .ref_image_buffers
            .iter()
            .map(|b| QiBufferView {
                data: b.as_ptr(),
                size: b.len(),
            })
            .collect();

        let c_precomp_key = req
            .precomputed_condition_key
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(CString::new)
            .transpose()
            .map_err(|e| e.to_string())?;
        let (precomp_data_ptr, precomp_data_len) = match req.precomputed_condition_data.as_ref() {
            Some(buf) if !buf.is_empty() => (buf.as_ptr(), buf.len()),
            _ => (ptr::null(), 0),
        };

        let c_req = QiGenerateRequest {
            prompt: c_prompt.as_ptr(),
            negative_prompt: c_neg.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            guidance_scale: req.guidance_scale,
            width: req.width,
            height: req.height,
            steps: req.steps,
            batch: req.batch,
            seed: req.seed,
            output_format: c_fmt.as_ptr(),
            lora_path: c_lora.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            lora_scale: req.lora_scale,
            control_image: c_ctrl_img.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            controlnet_path: c_ctrl_net.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            control_scale: req.control_scale,
            ref_images: if ref_ptrs.is_empty() { ptr::null() } else { ref_ptrs.as_ptr() },
            ref_image_count: ref_ptrs.len() as i32,
            ref_image_buffers: if ref_buf_views.is_empty() {
                ptr::null()
            } else {
                ref_buf_views.as_ptr()
            },
            ref_image_buffer_count: ref_buf_views.len() as i32,
            precomputed_condition_data: precomp_data_ptr,
            precomputed_condition_size: precomp_data_len,
            precomputed_condition_key: c_precomp_key.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            precomputed_condition_is_edit: if req.precomputed_condition_is_edit { 1 } else { 0 },
        };

        let mut c_res = QiGenerateResult::default();
        unsafe {
            let rc = (self.fn_generate)(self.engine, &c_req, None, ptr::null_mut(), &mut c_res);
            if rc != 0 || c_res.status_code != 0 {
                let err = if !c_res.error_message.is_null() {
                    CStr::from_ptr(c_res.error_message).to_string_lossy().into_owned()
                } else {
                    format!("qi_engine_generate failed with code {rc}/{}", c_res.status_code)
                };
                (self.fn_result_free)(&mut c_res);
                return Err(err);
            }

            let mut images = Vec::with_capacity(c_res.image_count.max(0) as usize);
            if !c_res.images.is_null() && c_res.image_count > 0 {
                let slice = std::slice::from_raw_parts(c_res.images, c_res.image_count as usize);
                for item in slice {
                    let bytes = if !item.data.is_null() && item.size > 0 {
                        std::slice::from_raw_parts(item.data, item.size).to_vec()
                    } else {
                        Vec::new()
                    };
                    images.push(crate::InternalImage {
                        bytes,
                        width: item.width,
                        height: item.height,
                        seed: item.seed,
                    });
                }
            }

            let timings = c_res.timings;
            (self.fn_result_free)(&mut c_res);

            Ok(crate::InternalResponse {
                images,
                timings,
                raw_log: String::new(),
            })
        }
    }

    pub fn has_condition(&self, condition_key: &str, is_edit: bool) -> bool {
        let Some(f) = self.fn_has_condition else {
            return false;
        };
        let Ok(c_key) = CString::new(condition_key) else {
            return false;
        };
        unsafe { f(self.engine, c_key.as_ptr(), if is_edit { 1 } else { 0 }) != 0 }
    }

    pub fn encode_condition(
        &mut self,
        req: &crate::InternalRequest,
    ) -> Result<crate::InternalEncodeResponse, String> {
        let fn_encode = self
            .fn_encode_condition
            .ok_or_else(|| "qwenimage_c library does not export qi_engine_encode_condition".to_string())?;
        let fn_free = self
            .fn_encode_result_free
            .ok_or_else(|| "qwenimage_c library does not export qi_encode_result_free".to_string())?;

        let c_prompt = CString::new(req.prompt.as_str()).map_err(|e| e.to_string())?;
        let c_neg = req
            .negative_prompt
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(CString::new)
            .transpose()
            .map_err(|e| e.to_string())?;
        let c_fmt = CString::new(req.output_format.as_str()).map_err(|e| e.to_string())?;
        let c_refs: Vec<CString> = req
            .ref_image_paths
            .iter()
            .map(|p| CString::new(p.as_str()))
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())?;
        let ref_ptrs: Vec<*const c_char> = c_refs.iter().map(|s| s.as_ptr()).collect();
        let ref_buf_views: Vec<QiBufferView> = req
            .ref_image_buffers
            .iter()
            .map(|b| QiBufferView {
                data: b.as_ptr(),
                size: b.len(),
            })
            .collect();
        let c_precomp_key = req
            .precomputed_condition_key
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(CString::new)
            .transpose()
            .map_err(|e| e.to_string())?;

        let c_req = QiGenerateRequest {
            prompt: c_prompt.as_ptr(),
            negative_prompt: c_neg.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            guidance_scale: req.guidance_scale,
            width: req.width,
            height: req.height,
            steps: req.steps,
            batch: req.batch,
            seed: req.seed,
            output_format: c_fmt.as_ptr(),
            lora_path: ptr::null(),
            lora_scale: 1.0,
            control_image: ptr::null(),
            controlnet_path: ptr::null(),
            control_scale: 1.0,
            ref_images: if ref_ptrs.is_empty() { ptr::null() } else { ref_ptrs.as_ptr() },
            ref_image_count: ref_ptrs.len() as i32,
            ref_image_buffers: if ref_buf_views.is_empty() {
                ptr::null()
            } else {
                ref_buf_views.as_ptr()
            },
            ref_image_buffer_count: ref_buf_views.len() as i32,
            precomputed_condition_data: ptr::null(),
            precomputed_condition_size: 0,
            precomputed_condition_key: c_precomp_key.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            precomputed_condition_is_edit: if req.precomputed_condition_is_edit { 1 } else { 0 },
        };

        let mut c_res = QiEncodeResult::default();
        unsafe {
            let rc = fn_encode(self.engine, &c_req, &mut c_res);
            if rc != 0 || c_res.status_code != 0 {
                let err = if !c_res.error_message.is_null() {
                    CStr::from_ptr(c_res.error_message).to_string_lossy().into_owned()
                } else {
                    format!("qi_engine_encode_condition failed with code {rc}/{}", c_res.status_code)
                };
                fn_free(&mut c_res);
                return Err(err);
            }

            let condition_data = if !c_res.condition_data.is_null() && c_res.condition_size > 0 {
                std::slice::from_raw_parts(c_res.condition_data, c_res.condition_size).to_vec()
            } else {
                Vec::new()
            };
            let condition_key = if !c_res.condition_key.is_null() {
                CStr::from_ptr(c_res.condition_key).to_string_lossy().into_owned()
            } else {
                String::new()
            };
            let is_edit = c_res.is_edit != 0;
            let timings = c_res.timings;
            fn_free(&mut c_res);

            Ok(crate::InternalEncodeResponse {
                condition_data,
                condition_key,
                is_edit,
                timings,
            })
        }
    }
}

impl Drop for CApiBackend {
    fn drop(&mut self) {
        if let Ok(mut slot) = self.cancel_slot.lock() {
            *slot = None;
        }
        if !self.engine.is_null() {
            unsafe {
                (self.fn_destroy)(self.engine);
            }
            self.engine = ptr::null_mut();
        }
        if let Some(f) = self.fn_set_log {
            let mu = LOG_CB_REFCOUNT.get_or_init(|| Mutex::new(HashMap::new()));
            if let Ok(mut map) = mu.lock() {
                if let Some(cnt) = map.get_mut(&(f as usize)) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        unsafe {
                            f(None, ptr::null_mut());
                        }
                        map.remove(&(f as usize));
                    }
                }
            }
        }
    }
}
