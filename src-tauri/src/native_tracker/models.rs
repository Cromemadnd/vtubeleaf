#[cfg(target_os = "macos")]
use crate::native_tracker::assets::locate_coreml_package;
use crate::native_tracker::{
    assets::locate_model,
    math::{crop_rotated, sigmoid, solve_head_pnp, warp_affine_rgb, Landmark},
};
use ort::{
    environment::Environment,
    ep,
    session::{builder::GraphOptimizationLevel, Session},
    value::Tensor,
};
use std::path::Path;
use std::sync::OnceLock;

// Exact 146 face landmark indices expected by MediaPipe's FaceBlendshapesGraph.
pub const FACE_SUBSET: [usize; 146] = [
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65,
    66, 67, 70, 78, 80, 81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136,
    144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172,
    173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251, 263, 267, 269, 270, 276, 282, 283,
    284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324,
    332, 334, 336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385,
    386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472,
    473, 474, 475, 476, 477,
];

pub const BLENDSHAPES: [&str; 52] = [
    "_neutral",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
];

const COCO_TO_PREVIEW: [usize; 17] = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
const PROBPOSE_MEAN: [f32; 3] = [123.675, 116.28, 103.53];
const PROBPOSE_STD: [f32; 3] = [58.395, 57.12, 57.375];
const RTMDET_MEAN: [f32; 3] = [103.53, 116.28, 123.675];
const RTMDET_STD: [f32; 3] = [57.375, 57.12, 58.395];

static ORT_ENV: OnceLock<Environment> = OnceLock::new();

fn ort_env() -> Result<&'static Environment, String> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .with_name("VTubeLeaf")
        .build()
        .map_err(|e| format!("ORT init error: {e}"))?;
    let _ = ORT_ENV.set(env);
    Ok(ORT_ENV.get().expect("ORT_ENV initialized"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendChoice {
    CoreMlCpu,
    CoreMlGpu,
    CoreMlAne,
    OnnxCpu,
    OnnxGpu,
}

impl BackendChoice {
    pub fn parse(backend: &str, device: &str) -> Self {
        let dev = device.to_ascii_uppercase();
        if backend.eq_ignore_ascii_case("onnx") {
            match dev.as_str() {
                "CPU" => Self::OnnxCpu,
                _ => Self::OnnxGpu,
            }
        } else {
            match dev.as_str() {
                "CPU" => Self::CoreMlCpu,
                "GPU" => Self::CoreMlGpu,
                _ => Self::CoreMlAne,
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod coreml_ffi {
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::path::Path;

    extern "C" {
        fn vtubeleaf_coreml_load(
            package_path: *const c_char,
            cache_dir: *const c_char,
            compute_unit: i32,
            out_err: *mut *mut c_char,
        ) -> *mut c_void;
        fn vtubeleaf_coreml_unload(handle: *mut c_void);
        fn vtubeleaf_coreml_free_string(ptr: *mut c_char);
        fn vtubeleaf_coreml_predict(
            handle: *mut c_void,
            input_data: *const f32,
            input_shape: *const i32,
            input_rank: i32,
            output_names: *const *const c_char,
            output_buffers: *const *mut f32,
            output_caps: *const i32,
            output_lens: *mut i32,
            output_count: i32,
            out_err: *mut *mut c_char,
        ) -> i32;
    }

    fn take_err(err: *mut c_char, fallback: &str) -> String {
        if err.is_null() {
            return fallback.to_string();
        }
        let msg = unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned();
        unsafe { vtubeleaf_coreml_free_string(err) };
        msg
    }

    pub struct CoreMLSession {
        handle: *mut c_void,
    }

    unsafe impl Send for CoreMLSession {}

    impl CoreMLSession {
        pub fn load(package: &Path, cache_dir: &Path, compute_unit: i32) -> Result<Self, String> {
            let pkg_c = CString::new(package.to_string_lossy().as_bytes())
                .map_err(|_| "Invalid package path".to_string())?;
            let cache_c = CString::new(cache_dir.to_string_lossy().as_bytes())
                .map_err(|_| "Invalid cache path".to_string())?;
            let mut err: *mut c_char = std::ptr::null_mut();
            let handle =
                unsafe { vtubeleaf_coreml_load(pkg_c.as_ptr(), cache_c.as_ptr(), compute_unit, &mut err) };
            if handle.is_null() {
                return Err(take_err(err, "CoreML load failed"));
            }
            Ok(Self { handle })
        }

        pub fn run(
            &mut self,
            shape: &[usize],
            input: &[f32],
            outputs: &[(&str, usize)],
        ) -> Result<Vec<Vec<f32>>, String> {
            let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
            let c_names: Vec<CString> = outputs
                .iter()
                .map(|&(name, _)| CString::new(name).unwrap())
                .collect();
            let name_ptrs: Vec<*const c_char> = c_names.iter().map(|c| c.as_ptr()).collect();
            let mut bufs: Vec<Vec<f32>> = outputs.iter().map(|&(_, cap)| vec![0.0f32; cap]).collect();
            let buf_ptrs: Vec<*mut f32> = bufs.iter_mut().map(|b| b.as_mut_ptr()).collect();
            let caps: Vec<i32> = outputs.iter().map(|&(_, cap)| cap as i32).collect();
            let mut lens = vec![0i32; outputs.len()];
            let mut err: *mut c_char = std::ptr::null_mut();
            let rc = unsafe {
                vtubeleaf_coreml_predict(
                    self.handle,
                    input.as_ptr(),
                    shape_i32.as_ptr(),
                    shape_i32.len() as i32,
                    name_ptrs.as_ptr(),
                    buf_ptrs.as_ptr(),
                    caps.as_ptr(),
                    lens.as_mut_ptr(),
                    outputs.len() as i32,
                    &mut err,
                )
            };
            if rc != 0 {
                return Err(take_err(err, "CoreML predict failed"));
            }
            for (buf, len) in bufs.iter_mut().zip(lens.into_iter()) {
                buf.truncate(len.max(0) as usize);
            }
            Ok(bufs)
        }
    }

    impl Drop for CoreMLSession {
        fn drop(&mut self) {
            unsafe { vtubeleaf_coreml_unload(self.handle) };
        }
    }
}

enum ModelRunner {
    #[cfg(target_os = "macos")]
    CoreML(coreml_ffi::CoreMLSession),
    Onnx(Session),
}

impl ModelRunner {
    fn load(data_dir: &Path, stem: &str, choice: BackendChoice) -> Result<Self, String> {
        match choice {
            BackendChoice::CoreMlCpu | BackendChoice::CoreMlGpu | BackendChoice::CoreMlAne => {
                #[cfg(target_os = "macos")]
                {
                    let unit = match choice {
                        BackendChoice::CoreMlCpu => 0,
                        BackendChoice::CoreMlGpu => 1,
                        _ => 2,
                    };
                    let pkg = locate_coreml_package(data_dir, stem).ok_or_else(|| {
                        format!("Missing CoreML package: {stem}.mlpackage")
                    })?;
                    let cache_dir = data_dir.join("coreml_cache");
                    let session = coreml_ffi::CoreMLSession::load(&pkg, &cache_dir, unit)?;
                    Ok(Self::CoreML(session))
                }
                #[cfg(not(target_os = "macos"))]
                {
                    let _ = (data_dir, stem);
                    Err("CoreML is only available on macOS. Switch tracking engine to ONNX.".to_string())
                }
            }
            BackendChoice::OnnxCpu | BackendChoice::OnnxGpu => {
                let onnx_name = format!("{stem}.onnx");
                let path = locate_model(data_dir, &onnx_name)
                    .ok_or_else(|| format!("Missing required model: {onnx_name}"))?;
                let use_gpu = choice == BackendChoice::OnnxGpu;
                Ok(Self::Onnx(build_onnx_session(&path, use_gpu)?))
            }
        }
    }

    #[allow(dead_code)]
    fn backend_label(&self) -> &'static str {
        match self {
            #[cfg(target_os = "macos")]
            Self::CoreML(_) => "CoreML-ANE",
            Self::Onnx(_) => "ONNX",
        }
    }

    fn run(
        &mut self,
        onnx_input_name: &str,
        shape: &[usize],
        data: Vec<f32>,
        outputs: &[(&str, usize)],
    ) -> Result<Vec<Vec<f32>>, String> {
        match self {
            #[cfg(target_os = "macos")]
            Self::CoreML(sess) => sess.run(shape, &data, outputs),
            Self::Onnx(sess) => {
                let tensor = Tensor::from_array((shape.to_vec(), data))
                    .map_err(|e| format!("ORT tensor error: {e}"))?;
                let res = sess
                    .run(ort::inputs![onnx_input_name => tensor])
                    .map_err(|e| format!("ORT run error: {e}"))?;
                let mut out = Vec::with_capacity(outputs.len());
                for &(name, _) in outputs {
                    let (_, slice) = res[name]
                        .try_extract_tensor::<f32>()
                        .map_err(|e| format!("ORT output '{name}' error: {e}"))?;
                    out.push(slice.to_vec());
                }
                Ok(out)
            }
        }
    }
}

fn build_onnx_session(path: &Path, use_gpu: bool) -> Result<Session, String> {
    let env = ort_env()?;
    let make_builder = || -> Result<ort::session::builder::SessionBuilder, String> {
        Session::builder(env)
            .map_err(|e| format!("ORT builder error: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| format!("ORT opt error: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| format!("ORT threads error: {e}"))
    };

    if use_gpu {
        #[cfg(windows)]
        let gpu_providers = vec![ep::DirectML::default().build(), ep::CPU::default().build()];
        #[cfg(target_os = "linux")]
        let gpu_providers = vec![ep::CUDA::default().build(), ep::CPU::default().build()];
        #[cfg(target_os = "macos")]
        let gpu_providers = vec![
            ep::CoreML::default()
                .with_model_format(ep::coreml::ModelFormat::MLProgram)
                .with_compute_units(ep::coreml::ComputeUnits::CPUAndGPU)
                .build(),
            ep::CPU::default().build(),
        ];

        if let Ok(mut builder) = make_builder().and_then(|b| {
            b.with_execution_providers(gpu_providers)
                .map_err(|e| format!("ORT GPU provider error: {e}"))
        }) {
            if let Ok(session) = builder.commit_from_file(path) {
                return Ok(session);
            }
        }
    }

    let mut builder = make_builder()?
        .with_execution_providers(vec![ep::CPU::default().build()])
        .map_err(|e| format!("ORT CPU provider error: {e}"))?;
    builder
        .commit_from_file(path)
        .map_err(|e| format!("Failed to load {}: {e}", path.display()))
}

fn generate_anchors(size: usize, layers: &[(usize, usize)]) -> Vec<[f64; 2]> {
    let mut out = Vec::new();
    for &(stride, repeats) in layers {
        let grid = size.div_ceil(stride);
        for y in 0..grid {
            for x in 0..grid {
                for _ in 0..repeats {
                    out.push([(x as f64 + 0.5) / grid as f64, (y as f64 + 0.5) / grid as f64]);
                }
            }
        }
    }
    out
}

fn rgb_to_nchw(rgb: &[u8], w: usize, h: usize, signed: bool) -> Vec<f32> {
    let n = w * h;
    let mut out = vec![0.0f32; 3 * n];
    let scale = if signed { 2.0 / 255.0 } else { 1.0 / 255.0 };
    let bias = if signed { -1.0 } else { 0.0 };
    for i in 0..n {
        out[i] = rgb[i * 3] as f32 * scale + bias;
        out[n + i] = rgb[i * 3 + 1] as f32 * scale + bias;
        out[2 * n + i] = rgb[i * 3 + 2] as f32 * scale + bias;
    }
    out
}

fn project_landmarks(values: &[f32], stride: usize, affine: [[f64; 3]; 2], w: f64, h: f64) -> Vec<Landmark> {
    let count = values.len() / stride;
    let z_scale = (affine[0][0].hypot(affine[1][0])) / w;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = i * stride;
        let px = values[base] as f64;
        let py = values[base + 1] as f64;
        let x = (px * affine[0][0] + py * affine[0][1] + affine[0][2]) / w;
        let y = (px * affine[1][0] + py * affine[1][1] + affine[1][2]) / h;
        let z = values[base + 2] as f64 * z_scale;
        let vis = if stride > 3 { sigmoid(values[base + 3]) } else { 1.0 };
        out.push(Landmark {
            x: x as f32,
            y: y as f32,
            z: z as f32,
            visibility: vis,
            tracked: true,
            presence: vis,
        });
    }
    out
}

pub struct FaceOutput {
    pub landmarks: Vec<Landmark>,
    pub blendshapes: [f32; 52],
    pub matrix: Option<[[f64; 4]; 4]>,
}

pub struct HandOutput {
    pub landmarks: Vec<Landmark>,
    pub world: Vec<Landmark>,
    pub is_right: bool,
    pub score: f32,
}

#[derive(Clone, Copy)]
struct Roi {
    center: [f64; 2],
    side: f64,
    rotation: f64,
}

pub struct NativeModels {
    face_detector: ModelRunner,
    face_landmarks: ModelRunner,
    face_blendshapes: ModelRunner,
    pose_detector: Option<ModelRunner>,
    probpose: Option<ModelRunner>,
    rtmdet_hand: Option<ModelRunner>,
    hand_landmarks: Option<ModelRunner>,
    face_anchors: Vec<[f64; 2]>,
    pose_anchors: Vec<[f64; 2]>,
    face_roi: Option<Roi>,
    head_pose: Option<([f64; 3], [f64; 3])>,
    hand_rois: Vec<Roi>,
    joint_confidence: f32,
    hand_confidence: f32,
}

impl NativeModels {
    pub fn load(
        data_dir: &Path,
        choice: BackendChoice,
        upper_body: bool,
        hand_tracking: bool,
        joint_confidence: f32,
        hand_confidence: f32,
    ) -> Result<Self, String> {
        let face_detector = ModelRunner::load(data_dir, "face_detector", choice)?;
        let face_landmarks = ModelRunner::load(data_dir, "face_landmarks", choice)?;
        let face_blendshapes = ModelRunner::load(data_dir, "face_blendshapes", choice)?;
        let (pose_detector, probpose) = if upper_body {
            (
                Some(ModelRunner::load(data_dir, "pose_detector", choice)?),
                Some(ModelRunner::load(data_dir, "probpose_s", choice)?),
            )
        } else {
            (None, None)
        };
        let (rtmdet_hand, hand_landmarks) = if hand_tracking {
            (
                Some(ModelRunner::load(data_dir, "rtmdet_nano_hand", choice)?),
                Some(ModelRunner::load(data_dir, "hand_landmarks", choice)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            face_detector,
            face_landmarks,
            face_blendshapes,
            pose_detector,
            probpose,
            rtmdet_hand,
            hand_landmarks,
            face_anchors: generate_anchors(128, &[(8, 2), (16, 6)]),
            pose_anchors: generate_anchors(224, &[(8, 2), (16, 2), (32, 6)]),
            face_roi: None,
            head_pose: None,
            hand_rois: Vec::new(),
            joint_confidence,
            hand_confidence,
        })
    }

    fn detect_single(
        runner: &mut ModelRunner,
        input_name: &str,
        reg_name: &str,
        cls_name: &str,
        cols: usize,
        rgb: &[u8],
        w: usize,
        h: usize,
        size: usize,
        anchors: &[[f64; 2]],
        minimum: f32,
    ) -> Option<([f64; 2], [f64; 2], Vec<[f64; 2]>)> {
        let side = w.max(h) as f64;
        let ox = (w as f64 - side) * 0.5;
        let oy = (h as f64 - side) * 0.5;
        let sc = side / size as f64;
        let affine = [[sc, 0.0, ox], [0.0, sc, oy]];
        let img = warp_affine_rgb(rgb, w, h, affine, size, size, [0, 0, 0]);
        let outputs = runner
            .run(
                input_name,
                &[1, 3, size, size],
                rgb_to_nchw(&img, size, size, true),
                &[(reg_name, anchors.len() * cols), (cls_name, anchors.len())],
            )
            .ok()?;
        let reg_data = &outputs[0];
        let cls_data = &outputs[1];
        let mut best_idx = None;
        let mut best_score = minimum;
        for (i, &logit) in cls_data.iter().enumerate().take(anchors.len()) {
            let s = sigmoid(logit);
            if s >= best_score {
                best_score = s;
                best_idx = Some(i);
            }
        }
        let idx = best_idx?;
        let base = idx * cols;
        if base + cols > reg_data.len() {
            return None;
        }
        let off_x = anchors[idx][0] * side + ox;
        let off_y = anchors[idx][1] * side + oy;
        let cx = reg_data[base] as f64 * sc + off_x;
        let cy = reg_data[base + 1] as f64 * sc + off_y;
        let bw = reg_data[base + 2] as f64 * sc;
        let bh = reg_data[base + 3] as f64 * sc;
        let mut pts = Vec::new();
        let mut k = 4;
        while k + 1 < cols {
            pts.push([
                reg_data[base + k] as f64 * sc + off_x,
                reg_data[base + k + 1] as f64 * sc + off_y,
            ]);
            k += 2;
        }
        Some(([cx, cy], [bw, bh], pts))
    }

    fn detect_face_roi(&mut self, rgb: &[u8], w: usize, h: usize) -> Option<Roi> {
        let (center, dims, pts) = Self::detect_single(
            &mut self.face_detector,
            "input",
            "regressors",
            "classificators",
            16,
            rgb,
            w,
            h,
            128,
            &self.face_anchors,
            0.5,
        )?;
        let side = dims[0].max(dims[1]) * 1.5;
        if side <= 0.0 || pts.len() < 2 {
            return None;
        }
        let rot = (pts[1][1] - pts[0][1]).atan2(pts[1][0] - pts[0][0]);
        Some(Roi { center, side, rotation: rot })
    }

    fn run_face_landmarks(&mut self, rgb: &[u8], w: usize, h: usize, roi: Roi) -> Option<Vec<Landmark>> {
        let (cropped, affine) = crop_rotated(rgb, w, h, roi.center, roi.side, roi.rotation, 256);
        let outputs = self
            .face_landmarks
            .run(
                "input_12",
                &[1, 3, 256, 256],
                rgb_to_nchw(&cropped, 256, 256, false),
                &[("Identity", 1434), ("Identity_1", 1)],
            )
            .ok()?;
        let lm_data = &outputs[0];
        let score_data = &outputs[1];
        if score_data.is_empty() || sigmoid(score_data[0]) < 0.5 {
            return None;
        }
        Some(project_landmarks(lm_data, 3, affine, w as f64, h as f64))
    }

    pub fn infer_face(&mut self, rgb: &[u8], w: usize, h: usize) -> Option<FaceOutput> {
        let from_cache = self.face_roi.is_some();
        let roi = match self.face_roi {
            Some(r) => r,
            None => self.detect_face_roi(rgb, w, h)?,
        };
        let landmarks = match self.run_face_landmarks(rgb, w, h, roi) {
            Some(lm) => lm,
            None => {
                self.face_roi = None;
                self.head_pose = None;
                if !from_cache {
                    return None;
                }
                let fresh = self.detect_face_roi(rgb, w, h)?;
                self.run_face_landmarks(rgb, w, h, fresh)?
            }
        };
        if landmarks.len() < 478 {
            return None;
        }
        let xy: Vec<[f32; 2]> = landmarks
            .iter()
            .map(|p| [p.x * w as f32, p.y * h as f32])
            .collect();
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for pt in &xy[..468] {
            let (x, y) = (pt[0] as f64, pt[1] as f64);
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
        let next_side = (max_x - min_x).max(max_y - min_y) * 1.5;
        if next_side > 16.0 && min_x.is_finite() && max_x.is_finite() {
            let rot = ((xy[263][1] - xy[33][1]) as f64).atan2((xy[263][0] - xy[33][0]) as f64);
            self.face_roi = Some(Roi {
                center: [(min_x + max_x) * 0.5, (min_y + max_y) * 0.5],
                side: next_side,
                rotation: rot,
            });
        } else {
            self.face_roi = None;
        }

        let mut subset = Vec::with_capacity(146 * 2);
        for &idx in &FACE_SUBSET {
            subset.push(xy[idx][0]);
            subset.push(xy[idx][1]);
        }
        let mut blendshapes = [0.0f32; 52];
        if let Ok(outputs) = self.face_blendshapes.run(
            "serving_default_input_points:0",
            &[1, 146, 2],
            subset,
            &[("StatefulPartitionedCall:0", 52)],
        ) {
            for (dst, &src) in blendshapes.iter_mut().zip(outputs[0].iter()) {
                *dst = src.clamp(0.0, 1.0);
            }
        }
        let (matrix, next_pose) = match solve_head_pnp(&xy, w as f64, h as f64, self.head_pose) {
            Some((m, pose)) => (Some(m), Some(pose)),
            None => (None, None),
        };
        self.head_pose = next_pose;
        Some(FaceOutput {
            landmarks,
            blendshapes,
            matrix,
        })
    }

    pub fn infer_pose(&mut self, rgb: &[u8], w: usize, h: usize) -> Vec<Landmark> {
        let (Some(det), Some(prob)) = (&mut self.pose_detector, &mut self.probpose) else {
            return Vec::new();
        };
        let Some((_, _, pts)) = Self::detect_single(
            det,
            "input_1",
            "Identity",
            "Identity_1",
            12,
            rgb,
            w,
            h,
            224,
            &self.pose_anchors,
            0.6,
        ) else {
            return Vec::new();
        };
        if pts.len() < 2 {
            return Vec::new();
        }
        let center = pts[0];
        let radius = (pts[1][0] - center[0]).hypot(pts[1][1] - center[1]);
        let lx = (center[0] - radius).max(0.0);
        let ly = (center[1] - radius).max(0.0);
        let hx = (center[0] + radius).min(w as f64);
        let hy = (center[1] + radius).min(h as f64);
        if hx <= lx || hy <= ly {
            return Vec::new();
        }
        let cx = (lx + hx) * 0.5;
        let cy = (ly + hy) * 0.5;
        let height = (hy - ly).max((hx - lx) * 4.0 / 3.0) * 1.25;
        let width = height * 3.0 / 4.0;
        let ox = cx - width * 0.5;
        let oy = cy - height * 0.5;
        let sx = width / 192.0;
        let sy = height / 256.0;
        let affine = [[sx, 0.0, ox], [0.0, sy, oy]];
        let crop = warp_affine_rgb(rgb, w, h, affine, 192, 256, [0, 0, 0]);
        let n = 192 * 256;
        let mut tensor_data = vec![0.0f32; 3 * n];
        for i in 0..n {
            tensor_data[i] = (crop[i * 3] as f32 - PROBPOSE_MEAN[0]) / PROBPOSE_STD[0];
            tensor_data[n + i] = (crop[i * 3 + 1] as f32 - PROBPOSE_MEAN[1]) / PROBPOSE_STD[1];
            tensor_data[2 * n + i] = (crop[i * 3 + 2] as f32 - PROBPOSE_MEAN[2]) / PROBPOSE_STD[2];
        }
        let Ok(outputs) = prob.run(
            "image",
            &[1, 3, 256, 192],
            tensor_data,
            &[("heatmaps", 17 * 64 * 48), ("presence", 17), ("visibility", 17)],
        ) else {
            return Vec::new();
        };
        let hm = &outputs[0];
        let present = &outputs[1];
        let visible = &outputs[2];
        if hm.len() < 17 * 64 * 48 || present.len() < 17 || visible.len() < 17 {
            return Vec::new();
        }
        let mut landmarks = vec![Landmark::untracked(); 33];
        let plane = 64 * 48;
        for (k, &dst_idx) in COCO_TO_PREVIEW.iter().enumerate() {
            let slice = &hm[k * plane..(k + 1) * plane];
            let mut best = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &v) in slice.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best = idx;
                }
            }
            let r = best / 48;
            let c = best % 48;
            let mut sub_c = c as f64;
            let mut sub_r = r as f64;
            if c > 0 && c < 47 {
                let denom = 2.0 * slice[r * 48 + c] - slice[r * 48 + c + 1] - slice[r * 48 + c - 1];
                if denom > 1e-6 {
                    sub_c += ((0.5 * (slice[r * 48 + c + 1] - slice[r * 48 + c - 1]) / denom) as f64)
                        .clamp(-0.5, 0.5);
                }
            }
            if r > 0 && r < 63 {
                let denom = 2.0 * slice[r * 48 + c] - slice[(r + 1) * 48 + c] - slice[(r - 1) * 48 + c];
                if denom > 1e-6 {
                    sub_r += ((0.5 * (slice[(r + 1) * 48 + c] - slice[(r - 1) * 48 + c]) / denom) as f64)
                        .clamp(-0.5, 0.5);
                }
            }
            let x = ((sub_c / 47.0 * 192.0) * sx + ox) / w as f64;
            let y = ((sub_r / 63.0 * 256.0) * sy + oy) / h as f64;
            let conf = if dst_idx == 13 || dst_idx == 14 {
                self.joint_confidence
            } else {
                0.5
            };
            let pres = present[k];
            let vis = visible[k];
            let primary = (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y);
            let tracked = primary && pres.min(vis) >= conf;
            landmarks[dst_idx] = Landmark {
                x: x as f32,
                y: y as f32,
                z: 0.0,
                visibility: vis,
                tracked,
                presence: pres,
            };
        }
        landmarks
    }

    fn detect_rtmdet_hands(&mut self, rgb: &[u8], w: usize, h: usize) -> Vec<Roi> {
        let Some(det) = &mut self.rtmdet_hand else {
            return Vec::new();
        };
        let scale = (320.0 / w as f64).min(320.0 / h as f64);
        let affine = [[1.0 / scale, 0.0, 0.0], [0.0, 1.0 / scale, 0.0]];
        let img = warp_affine_rgb(rgb, w, h, affine, 320, 320, [114, 114, 114]);
        let n = 320 * 320;
        let mut tensor_data = vec![0.0f32; 3 * n];
        for i in 0..n {
            // RTMDet expects BGR normalized with ImageNet BGR mean/std.
            tensor_data[i] = (img[i * 3 + 2] as f32 - RTMDET_MEAN[0]) / RTMDET_STD[0];
            tensor_data[n + i] = (img[i * 3 + 1] as f32 - RTMDET_MEAN[1]) / RTMDET_STD[1];
            tensor_data[2 * n + i] = (img[i * 3] as f32 - RTMDET_MEAN[2]) / RTMDET_STD[2];
        }
        let Ok(outputs) = det.run(
            "image",
            &[1, 3, 320, 320],
            tensor_data,
            &[("scores", 2100), ("boxes", 2100 * 4)],
        ) else {
            return Vec::new();
        };
        let scores = &outputs[0];
        let boxes = &outputs[1];
        if boxes.len() < scores.len() * 4 {
            return Vec::new();
        }
        let mut cands: Vec<(usize, f32)> = scores
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s >= 0.45)
            .map(|(i, &s)| (i, s))
            .collect();
        cands.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut selected: Vec<[f64; 4]> = Vec::new();
        for (idx, _) in cands {
            if selected.len() >= 2 {
                break;
            }
            let b = [
                boxes[idx * 4] as f64,
                boxes[idx * 4 + 1] as f64,
                boxes[idx * 4 + 2] as f64,
                boxes[idx * 4 + 3] as f64,
            ];
            let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
            let dup = selected.iter().any(|a| {
                let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
                let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
                let inter = iw * ih;
                let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
                inter / (area_a + area_b - inter).max(1e-6) > 0.45
            });
            if !dup {
                selected.push(b);
            }
        }
        selected
            .into_iter()
            .filter_map(|b| {
                let x1 = b[0] / scale;
                let y1 = b[1] / scale;
                let x2 = b[2] / scale;
                let y2 = b[3] / scale;
                let side = (x2 - x1).max(y2 - y1) * 1.65;
                (side > 8.0).then_some(Roi {
                    center: [(x1 + x2) * 0.5, (y1 + y2) * 0.5],
                    side,
                    rotation: 0.0,
                })
            })
            .collect()
    }

    fn infer_hand_roi(&mut self, rgb: &[u8], w: usize, h: usize, roi: Roi) -> Option<(HandOutput, Roi)> {
        let model = self.hand_landmarks.as_mut()?;
        let (cropped, affine) = crop_rotated(rgb, w, h, roi.center, roi.side, roi.rotation, 224);
        let outputs = model
            .run(
                "input_1",
                &[1, 3, 224, 224],
                rgb_to_nchw(&cropped, 224, 224, false),
                &[
                    ("Identity", 63),
                    ("Identity_1", 1),
                    ("Identity_2", 1),
                    ("Identity_3", 63),
                ],
            )
            .ok()?;
        let lm_raw = &outputs[0];
        let pres = &outputs[1];
        let hand_raw = &outputs[2];
        let world_raw = &outputs[3];
        if pres.is_empty() || pres[0] < self.hand_confidence || lm_raw.len() < 63 || hand_raw.is_empty() || world_raw.len() < 63 {
            return None;
        }
        let mut lm_scaled = lm_raw.to_vec();
        for i in 0..21 {
            lm_scaled[i * 3 + 2] /= 0.4;
        }
        let mut landmarks = project_landmarks(&lm_scaled, 3, affine, w as f64, h as f64);
        let mut any_visible = false;
        for lm in &mut landmarks {
            lm.tracked = lm.in_frame() && lm.z.is_finite();
            any_visible |= lm.tracked;
        }
        if !any_visible {
            return None;
        }
        let (c, s) = (roi.rotation.cos() as f32, roi.rotation.sin() as f32);
        let mut world = Vec::with_capacity(21);
        for i in 0..21 {
            let x = world_raw[i * 3];
            let y = world_raw[i * 3 + 1];
            let z = world_raw[i * 3 + 2];
            world.push(Landmark {
                x: x * c - y * s,
                y: x * s + y * c,
                z,
                visibility: 1.0,
                tracked: true,
                presence: 1.0,
            });
        }
        let right_prob = hand_raw[0].clamp(0.0, 1.0);
        let (is_right, score) = if right_prob >= 0.5 {
            (true, right_prob)
        } else {
            (false, 1.0 - right_prob)
        };
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for p in &landmarks {
            let (px, py) = (p.x as f64 * w as f64, p.y as f64 * h as f64);
            min_x = min_x.min(px);
            min_y = min_y.min(py);
            max_x = max_x.max(px);
            max_y = max_y.max(py);
        }
        let next_side = ((max_x - min_x).max(max_y - min_y) * 2.0).max(24.0);
        let ax = (landmarks[9].x - landmarks[0].x) as f64 * w as f64;
        let ay = (landmarks[9].y - landmarks[0].y) as f64 * h as f64;
        let next_rot = if ax != 0.0 || ay != 0.0 {
            ay.atan2(ax) + std::f64::consts::FRAC_PI_2
        } else {
            roi.rotation
        };
        let next_roi = Roi {
            center: [(min_x + max_x) * 0.5, (min_y + max_y) * 0.5],
            side: next_side,
            rotation: next_rot,
        };
        Some((
            HandOutput {
                landmarks,
                world,
                is_right,
                score,
            },
            next_roi,
        ))
    }

    pub fn infer_hands(&mut self, rgb: &[u8], w: usize, h: usize) -> Vec<HandOutput> {
        if self.hand_landmarks.is_none() {
            return Vec::new();
        }
        let prev = std::mem::take(&mut self.hand_rois);
        let mut results: Vec<(HandOutput, Roi)> = Vec::new();
        let overlaps = |c: [f64; 2], s: f64, list: &[(HandOutput, Roi)], factor: f64| {
            list.iter().any(|(_, r)| {
                (c[0] - r.center[0]).hypot(c[1] - r.center[1]) < factor * s.max(r.side)
            })
        };
        for roi in prev {
            if let Some((hand, next_roi)) = self.infer_hand_roi(rgb, w, h, roi) {
                if !overlaps(next_roi.center, next_roi.side, &results, 0.35) {
                    results.push((hand, next_roi));
                }
            }
        }
        if results.len() < 2 {
            for roi in self.detect_rtmdet_hands(rgb, w, h) {
                if results.len() >= 2 {
                    break;
                }
                if overlaps(roi.center, roi.side, &results, 0.5) {
                    continue;
                }
                if let Some((hand, next_roi)) = self.infer_hand_roi(rgb, w, h, roi) {
                    if !overlaps(next_roi.center, next_roi.side, &results, 0.35) {
                        results.push((hand, next_roi));
                    }
                }
            }
        }
        self.hand_rois = results.iter().map(|(_, r)| *r).collect();
        results.into_iter().map(|(h, _)| h).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore]
    fn diagnose_ort_models() {
        let dir = Path::new("/tmp/vtubeleaf-test-data");
        let mut models = NativeModels::load(dir, BackendChoice::CoreMlAne, true, true, 0.7, 0.8).expect("load failed");
        let mut pts = Vec::with_capacity(146 * 2);
        for i in 0..146 {
            pts.push(400.0 + (i % 12) as f32 * 15.0);
            pts.push(200.0 + (i / 12) as f32 * 15.0);
        }
        let bs = models
            .face_blendshapes
            .run("serving_default_input_points:0", &[1, 146, 2], pts, &[("StatefulPartitionedCall:0", 52)])
            .expect("face_blendshapes");
        eprintln!("RS face_blendshapes[:10]: {:?}", &bs[0][..10]);

        let mut img = vec![0.0f32; 3 * 256 * 256];
        for c in 0..3 {
            for y in 0..256 {
                let v = (y + c * 30) as f32 / 350.0;
                for x in 0..256 {
                    img[c * 256 * 256 + y * 256 + x] = v;
                }
            }
        }
        let fl = models
            .face_landmarks
            .run("input_12", &[1, 3, 256, 256], img, &[("Identity", 1434), ("Identity_1", 1)])
            .expect("face_landmarks");
        eprintln!("RS face_landmarks Identity[:9]: {:?}", &fl[0][..9]);
        eprintln!("RS face_landmarks Identity_1: {}", fl[1][0]);

        let mut fd_img = vec![0.0f32; 3 * 128 * 128];
        for i in 0..fd_img.len() {
            fd_img[i] = ((i % 128) as f32 / 64.0) - 1.0;
        }
        let fd = models
            .face_detector
            .run("input", &[1, 3, 128, 128], fd_img, &[("regressors", 896 * 16), ("classificators", 896)])
            .expect("face_detector");
        eprintln!("RS face_det cls[:5]={:?} cls[890..896]={:?}", &fd[1][..5], &fd[1][890..896]);
        eprintln!("RS face_det reg[0..4]={:?} reg[16..20]={:?}", &fd[0][0..4], &fd[0][16..20]);

        let rtm = models
            .rtmdet_hand
            .as_mut()
            .unwrap()
            .run("image", &[1, 3, 320, 320], vec![0.0; 3 * 320 * 320], &[("scores", 2100), ("boxes", 2100 * 4)])
            .expect("rtmdet_hand");
        eprintln!("RS rtmdet scores[:4]={:?} boxes[0..8]={:?}", &rtm[0][..4], &rtm[1][..8]);
    }
}
