//! 1:1 FFI bindings for `qi_face_*` in `qwenimage-ncnn-vulkan/src/c_api.h`.
//! Dynamically loads `qwenimage_c.dll` (or `.so`/`.dylib`) at runtime via `libloading`.

use std::ffi::{c_char, CStr, CString};
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use libloading::{Library, Symbol};

use crate::c_abi::load_library_pinned;

#[repr(C)]
pub struct QiFaceEngine {
    _private: [u8; 0],
}

#[repr(C)]
pub struct QiFaceConfig {
    pub model_dir: *const c_char,
    pub gpu_id: i32,
    pub num_threads: i32,
    pub keep_resident: i32,
}

#[repr(C)]
pub struct QiFaceRequest {
    pub image_data: *const u8,
    pub image_size: usize,
    pub score_threshold: f32,
    pub nms_threshold: f32,
    pub max_faces: i32,
    pub extract_embeddings: i32,
}

#[repr(C)]
pub struct QiFaceItem {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub det_score: f32,
    pub face_height_ratio: f32,
    pub landmarks: [f32; 10],
    pub vit_embedding: *mut f32,
    pub vit_dim: i32,
    pub vit_raw_norm: f32,
    pub cnn_embedding: *mut f32,
    pub cnn_dim: i32,
    pub cnn_raw_norm: f32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct QiFaceTimings {
    pub load_ms: f64,
    pub decode_ms: f64,
    pub detect_ms: f64,
    pub vit_ms: f64,
    pub cnn_ms: f64,
    pub total_ms: f64,
}

#[repr(C)]
pub struct QiFaceResult {
    pub status_code: i32,
    pub error_message: *mut c_char,
    pub pack_id: *mut c_char,
    pub width: i32,
    pub height: i32,
    pub has_vit: i32,
    pub has_cnn: i32,
    pub faces: *mut QiFaceItem,
    pub face_count: i32,
    pub timings: QiFaceTimings,
}

impl Default for QiFaceResult {
    fn default() -> Self {
        Self {
            status_code: 0,
            error_message: ptr::null_mut(),
            pack_id: ptr::null_mut(),
            width: 0,
            height: 0,
            has_vit: 0,
            has_cnn: 0,
            faces: ptr::null_mut(),
            face_count: 0,
            timings: QiFaceTimings::default(),
        }
    }
}

type FnFaceCreate =
    unsafe extern "C" fn(*const QiFaceConfig, *mut c_char, usize) -> *mut QiFaceEngine;
type FnFaceDestroy = unsafe extern "C" fn(*mut QiFaceEngine);
type FnFaceUnload = unsafe extern "C" fn(*mut QiFaceEngine);
type FnFaceIsLoaded = unsafe extern "C" fn(*mut QiFaceEngine) -> i32;
type FnFaceDetect =
    unsafe extern "C" fn(*mut QiFaceEngine, *const QiFaceRequest, *mut QiFaceResult) -> i32;
type FnFaceResultFree = unsafe extern "C" fn(*mut QiFaceResult);

pub struct InternalFaceRequest {
    pub image_data: Vec<u8>,
    pub score_threshold: f32,
    pub nms_threshold: f32,
    pub max_faces: i32,
    pub extract_embeddings: bool,
}

pub struct InternalDetectedFace {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
    pub det_score: f64,
    pub face_height_ratio: f64,
    pub landmarks: Vec<f64>,
    pub vit_embedding: Option<Vec<f64>>,
    pub vit_raw_norm: f64,
    pub cnn_embedding: Option<Vec<f64>>,
    pub cnn_raw_norm: f64,
}

pub struct InternalFaceResponse {
    pub pack_id: String,
    pub width: i32,
    pub height: i32,
    pub has_vit: bool,
    pub has_cnn: bool,
    pub faces: Vec<InternalDetectedFace>,
    pub timings: QiFaceTimings,
}

pub struct FaceCApiBackend {
    _lib: Arc<Library>,
    engine: *mut QiFaceEngine,
    fn_destroy: FnFaceDestroy,
    fn_unload: Option<FnFaceUnload>,
    fn_is_loaded: Option<FnFaceIsLoaded>,
    fn_detect: FnFaceDetect,
    fn_result_free: FnFaceResultFree,
}

// Safety: Engine is exclusively owned and accessed by the dedicated face worker thread.
unsafe impl Send for FaceCApiBackend {}

impl FaceCApiBackend {
    pub fn load(
        dll_path: &Path,
        model_dir: &str,
        gpu_id: i32,
        num_threads: i32,
        keep_resident: bool,
    ) -> Result<Self, String> {
        unsafe {
            let lib = load_library_pinned(dll_path)?;

            let fn_create: Symbol<FnFaceCreate> = lib
                .get(b"qi_face_create\0")
                .map_err(|e| format!("missing symbol qi_face_create (rebuild qwenimage_c): {e}"))?;
            let fn_destroy: FnFaceDestroy = *lib
                .get::<FnFaceDestroy>(b"qi_face_destroy\0")
                .map_err(|e| format!("missing symbol qi_face_destroy: {e}"))?;
            let fn_unload: Option<FnFaceUnload> = lib
                .get::<FnFaceUnload>(b"qi_face_unload\0")
                .ok()
                .map(|s| *s);
            let fn_is_loaded: Option<FnFaceIsLoaded> = lib
                .get::<FnFaceIsLoaded>(b"qi_face_is_loaded\0")
                .ok()
                .map(|s| *s);
            let fn_detect: FnFaceDetect = *lib
                .get::<FnFaceDetect>(b"qi_face_detect\0")
                .map_err(|e| format!("missing symbol qi_face_detect: {e}"))?;
            let fn_result_free: FnFaceResultFree = *lib
                .get::<FnFaceResultFree>(b"qi_face_result_free\0")
                .map_err(|e| format!("missing symbol qi_face_result_free: {e}"))?;

            let c_model_dir = CString::new(model_dir).map_err(|e| e.to_string())?;
            let cfg = QiFaceConfig {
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
                    "qi_face_create returned null".to_string()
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
                fn_detect,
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

    pub fn detect(&mut self, req: &InternalFaceRequest) -> Result<InternalFaceResponse, String> {
        if self.engine.is_null() {
            return Err("face engine is null".to_string());
        }

        let creq = QiFaceRequest {
            image_data: req.image_data.as_ptr(),
            image_size: req.image_data.len(),
            score_threshold: req.score_threshold,
            nms_threshold: req.nms_threshold,
            max_faces: req.max_faces,
            extract_embeddings: if req.extract_embeddings { 1 } else { 0 },
        };

        let mut cresult = QiFaceResult::default();
        let rc = unsafe { (self.fn_detect)(self.engine, &creq, &mut cresult) };

        struct ResultGuard {
            ptr: *mut QiFaceResult,
            free_fn: FnFaceResultFree,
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
                format!("qi_face_detect failed with code {rc}")
            };
            return Err(msg);
        }

        let pack_id = if !cresult.pack_id.is_null() {
            unsafe {
                CStr::from_ptr(cresult.pack_id)
                    .to_string_lossy()
                    .into_owned()
            }
        } else {
            "face-dual-lvfaceb-glintr100-ncnn".to_string()
        };

        let mut faces = Vec::new();
        if !cresult.faces.is_null() && cresult.face_count > 0 {
            let slice =
                unsafe { std::slice::from_raw_parts(cresult.faces, cresult.face_count as usize) };
            faces.reserve(slice.len());
            for item in slice {
                let vit_embedding = if !item.vit_embedding.is_null() && item.vit_dim > 0 {
                    let s = unsafe {
                        std::slice::from_raw_parts(item.vit_embedding, item.vit_dim as usize)
                    };
                    Some(s.iter().map(|&v| v as f64).collect())
                } else {
                    None
                };
                let cnn_embedding = if !item.cnn_embedding.is_null() && item.cnn_dim > 0 {
                    let s = unsafe {
                        std::slice::from_raw_parts(item.cnn_embedding, item.cnn_dim as usize)
                    };
                    Some(s.iter().map(|&v| v as f64).collect())
                } else {
                    None
                };
                faces.push(InternalDetectedFace {
                    x1: item.x1 as f64,
                    y1: item.y1 as f64,
                    x2: item.x2 as f64,
                    y2: item.y2 as f64,
                    det_score: item.det_score as f64,
                    face_height_ratio: item.face_height_ratio as f64,
                    landmarks: item.landmarks.iter().map(|&v| v as f64).collect(),
                    vit_embedding,
                    vit_raw_norm: item.vit_raw_norm as f64,
                    cnn_embedding,
                    cnn_raw_norm: item.cnn_raw_norm as f64,
                });
            }
        }

        Ok(InternalFaceResponse {
            pack_id,
            width: cresult.width,
            height: cresult.height,
            has_vit: cresult.has_vit != 0,
            has_cnn: cresult.has_cnn != 0,
            faces,
            timings: cresult.timings,
        })
    }
}

impl Drop for FaceCApiBackend {
    fn drop(&mut self) {
        if !self.engine.is_null() {
            unsafe { (self.fn_destroy)(self.engine) };
            self.engine = ptr::null_mut();
        }
    }
}
