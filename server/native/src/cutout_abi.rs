//! 1:1 FFI bindings for `qi_cutout_*` in `qwenimage-ncnn-vulkan/src/c_api.h`.
//! Dynamically loads `qwenimage_c.dll` (or `.so`/`.dylib`) at runtime via `libloading`.

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;
use std::ptr;

use libloading::{Library, Symbol};

#[repr(C)]
pub struct QiCutoutEngine {
    _private: [u8; 0],
}

#[repr(C)]
pub struct QiCutoutConfig {
    pub model_dir: *const c_char,
    pub gpu_id: i32,
    pub num_threads: i32,
    pub keep_resident: i32,
}

#[repr(C)]
pub struct QiCutoutRequest {
    pub image_data: *const u8,
    pub image_size: usize,
    pub bg: *const c_char,
    pub output_format: *const c_char,
    pub return_mask: i32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct QiCutoutTimings {
    pub load_ms: f64,
    pub preprocess_ms: f64,
    pub bb_full_ms: f64,
    pub bb_half_ms: f64,
    pub decoder_ms: f64,
    pub postprocess_ms: f64,
    pub total_ms: f64,
}

#[repr(C)]
pub struct QiCutoutResult {
    pub status_code: i32,
    pub error_message: *mut c_char,
    pub image_data: *mut u8,
    pub image_size: usize,
    pub content_type: *mut c_char,
    pub mask_data: *mut u8,
    pub mask_size: usize,
    pub width: i32,
    pub height: i32,
    pub foreground_ratio: f32,
    pub timings: QiCutoutTimings,
}

impl Default for QiCutoutResult {
    fn default() -> Self {
        Self {
            status_code: 0,
            error_message: ptr::null_mut(),
            image_data: ptr::null_mut(),
            image_size: 0,
            content_type: ptr::null_mut(),
            mask_data: ptr::null_mut(),
            mask_size: 0,
            width: 0,
            height: 0,
            foreground_ratio: 0.0,
            timings: QiCutoutTimings::default(),
        }
    }
}

pub type QiLogCb = Option<unsafe extern "C" fn(level: i32, tag: *const c_char, message: *const c_char, user_data: *mut c_void)>;

type FnSetLogCallback = unsafe extern "C" fn(QiLogCb, *mut c_void);
type FnCutoutCreate = unsafe extern "C" fn(*const QiCutoutConfig, *mut c_char, usize) -> *mut QiCutoutEngine;
type FnCutoutDestroy = unsafe extern "C" fn(*mut QiCutoutEngine);
type FnCutoutUnload = unsafe extern "C" fn(*mut QiCutoutEngine);
type FnCutoutIsLoaded = unsafe extern "C" fn(*mut QiCutoutEngine) -> i32;
type FnCutoutRun = unsafe extern "C" fn(*mut QiCutoutEngine, *const QiCutoutRequest, *mut QiCutoutResult) -> i32;
type FnCutoutResultFree = unsafe extern "C" fn(*mut QiCutoutResult);

unsafe extern "C" fn cutout_log_trampoline(
    level: i32,
    tag: *const c_char,
    message: *const c_char,
    _user_data: *mut c_void,
) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let tag_str = if tag.is_null() {
            "cutout"
        } else {
            CStr::from_ptr(tag).to_str().unwrap_or("cutout")
        };
        let msg_str = if message.is_null() {
            ""
        } else {
            CStr::from_ptr(message).to_str().unwrap_or("")
        };
        crate::emit_native_log(level, "cpp", tag_str, msg_str);
    }));
}

pub struct InternalCutoutRequest {
    pub image_data: Vec<u8>,
    pub bg: String,
    pub output_format: Option<String>,
    pub return_mask: bool,
}

pub struct InternalCutoutResponse {
    pub image_bytes: Vec<u8>,
    pub content_type: String,
    pub mask_bytes: Option<Vec<u8>>,
    pub width: i32,
    pub height: i32,
    pub foreground_ratio: f64,
    pub timings: QiCutoutTimings,
}

pub struct CutoutCApiBackend {
    _lib: Library,
    engine: *mut QiCutoutEngine,
    fn_destroy: FnCutoutDestroy,
    fn_unload: Option<FnCutoutUnload>,
    fn_is_loaded: Option<FnCutoutIsLoaded>,
    fn_run: FnCutoutRun,
    fn_result_free: FnCutoutResultFree,
}

// Safety: Engine is exclusively owned and accessed by the dedicated cutout worker thread.
unsafe impl Send for CutoutCApiBackend {}

impl CutoutCApiBackend {
    pub fn load(
        dll_path: &Path,
        model_dir: &str,
        gpu_id: i32,
        num_threads: i32,
        keep_resident: bool,
    ) -> Result<Self, String> {
        unsafe {
            let lib = Library::new(dll_path)
                .map_err(|e| format!("failed to load C ABI library '{}': {e}", dll_path.display()))?;

            if let Ok(fn_set_log) = lib.get::<FnSetLogCallback>(b"qi_set_log_callback\0") {
                (*fn_set_log)(Some(cutout_log_trampoline), ptr::null_mut());
            }

            let fn_create: Symbol<FnCutoutCreate> = lib
                .get(b"qi_cutout_create\0")
                .map_err(|e| format!("missing symbol qi_cutout_create (rebuild qwenimage_c): {e}"))?;
            let fn_destroy: FnCutoutDestroy = *lib
                .get::<FnCutoutDestroy>(b"qi_cutout_destroy\0")
                .map_err(|e| format!("missing symbol qi_cutout_destroy: {e}"))?;
            let fn_unload: Option<FnCutoutUnload> = lib
                .get::<FnCutoutUnload>(b"qi_cutout_unload\0")
                .ok()
                .map(|s| *s);
            let fn_is_loaded: Option<FnCutoutIsLoaded> = lib
                .get::<FnCutoutIsLoaded>(b"qi_cutout_is_loaded\0")
                .ok()
                .map(|s| *s);
            let fn_run: FnCutoutRun = *lib
                .get::<FnCutoutRun>(b"qi_cutout_run\0")
                .map_err(|e| format!("missing symbol qi_cutout_run: {e}"))?;
            let fn_result_free: FnCutoutResultFree = *lib
                .get::<FnCutoutResultFree>(b"qi_cutout_result_free\0")
                .map_err(|e| format!("missing symbol qi_cutout_result_free: {e}"))?;

            let c_model_dir = CString::new(model_dir).map_err(|e| e.to_string())?;
            let cfg = QiCutoutConfig {
                model_dir: c_model_dir.as_ptr(),
                gpu_id,
                num_threads,
                keep_resident: if keep_resident { 1 } else { 0 },
            };

            let mut err_buf = vec![0u8; 512];
            let engine = fn_create(&cfg, err_buf.as_mut_ptr() as *mut c_char, err_buf.len());
            if engine.is_null() {
                if let Some(last) = err_buf.last_mut() {
                    *last = 0;
                }
                let msg = CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned();
                return Err(if msg.is_empty() {
                    "qi_cutout_create returned null".to_string()
                } else {
                    msg
                });
            }

            Ok(Self {
                _lib: lib,
                engine,
                fn_destroy,
                fn_unload,
                fn_is_loaded,
                fn_run,
                fn_result_free,
            })
        }
    }

    pub fn is_loaded(&self) -> bool {
        if self.engine.is_null() {
            return false;
        }
        if let Some(f) = self.fn_is_loaded {
            unsafe { f(self.engine) != 0 }
        } else {
            false
        }
    }

    pub fn unload(&mut self) {
        if !self.engine.is_null() {
            if let Some(f) = self.fn_unload {
                unsafe { f(self.engine) };
            }
        }
    }

    pub fn run(&mut self, req: &InternalCutoutRequest) -> Result<InternalCutoutResponse, String> {
        if self.engine.is_null() {
            return Err("cutout engine is null".to_string());
        }
        let c_bg = CString::new(req.bg.as_str()).map_err(|e| e.to_string())?;
        let c_fmt = match &req.output_format {
            Some(s) if !s.is_empty() => Some(CString::new(s.as_str()).map_err(|e| e.to_string())?),
            _ => None,
        };

        let creq = QiCutoutRequest {
            image_data: req.image_data.as_ptr(),
            image_size: req.image_data.len(),
            bg: c_bg.as_ptr(),
            output_format: c_fmt.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            return_mask: if req.return_mask { 1 } else { 0 },
        };

        let mut cresult = QiCutoutResult::default();
        let rc = unsafe { (self.fn_run)(self.engine, &creq, &mut cresult) };

        struct ResultGuard {
            ptr: *mut QiCutoutResult,
            free_fn: FnCutoutResultFree,
        }
        impl Drop for ResultGuard {
            fn drop(&mut self) {
                unsafe { (self.free_fn)(self.ptr) };
            }
        }
        let _guard = ResultGuard {
            ptr: &mut cresult,
            free_fn: self.fn_result_free,
        };

        if rc != 0 || cresult.status_code != 0 {
            let msg = if !cresult.error_message.is_null() {
                unsafe {
                    CStr::from_ptr(cresult.error_message)
                        .to_string_lossy()
                        .into_owned()
                }
            } else {
                format!("qi_cutout_run failed with code {rc}")
            };
            return Err(msg);
        }

        if cresult.image_data.is_null() || cresult.image_size == 0 {
            return Err("qi_cutout_run returned empty image".to_string());
        }

        let image_bytes =
            unsafe { std::slice::from_raw_parts(cresult.image_data, cresult.image_size).to_vec() };
        let content_type = if !cresult.content_type.is_null() {
            unsafe {
                CStr::from_ptr(cresult.content_type)
                    .to_string_lossy()
                    .into_owned()
            }
        } else {
            "image/jpeg".to_string()
        };
        let mask_bytes = if !cresult.mask_data.is_null() && cresult.mask_size > 0 {
            Some(unsafe { std::slice::from_raw_parts(cresult.mask_data, cresult.mask_size).to_vec() })
        } else {
            None
        };

        Ok(InternalCutoutResponse {
            image_bytes,
            content_type,
            mask_bytes,
            width: cresult.width,
            height: cresult.height,
            foreground_ratio: cresult.foreground_ratio as f64,
            timings: cresult.timings,
        })
    }
}

impl Drop for CutoutCApiBackend {
    fn drop(&mut self) {
        if !self.engine.is_null() {
            unsafe { (self.fn_destroy)(self.engine) };
            self.engine = ptr::null_mut();
        }
    }
}
