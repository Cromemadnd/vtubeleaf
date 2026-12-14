pub mod assets;
pub mod math;
pub mod models;

use crate::native_tracker::{
    math::{angle2, elbow_ik_3d, ArmCalibrator, Landmark, LandmarkKalman},
    models::{BackendChoice, FaceOutput, HandOutput, NativeModels, BLENDSHAPES, FACE_SUBSET},
};
#[cfg(not(target_os = "macos"))]
use nokhwa::{
    pixel_format::RgbFormat,
    utils::{CameraIndex, RequestedFormat, RequestedFormatType},
    Camera,
};
use serde_json::{json, Map, Value};
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Condvar, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[cfg(target_os = "macos")]
mod macos_capture {
    use super::*;
    use std::ffi::c_void;

    type FrameCallback = extern "C" fn(*mut c_void, *const u8, u32, u32);

    extern "C" {
        fn vtubeleaf_capture_start(
            camera_index: u32,
            callback: FrameCallback,
            context: *mut c_void,
        ) -> *mut c_void;
        fn vtubeleaf_capture_stop(handle: *mut c_void);
    }

    pub struct SharedFrame {
        pub state: Mutex<(Vec<u8>, usize, usize, u64)>,
        pub notify: Condvar,
    }

    extern "C" fn on_frame(ctx: *mut c_void, ptr: *const u8, width: u32, height: u32) {
        if ctx.is_null() || ptr.is_null() || width == 0 || height == 0 {
            return;
        }
        let shared = unsafe { &*(ctx as *const SharedFrame) };
        let len = (width as usize) * (height as usize) * 3;
        let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
        if let Ok(mut guard) = shared.state.lock() {
            guard.0.clear();
            guard.0.extend_from_slice(slice);
            guard.1 = width as usize;
            guard.2 = height as usize;
            guard.3 = guard.3.wrapping_add(1);
            shared.notify.notify_one();
        }
    }

    pub struct MacCamera {
        handle: *mut c_void,
        shared: Box<SharedFrame>,
    }

    unsafe impl Send for MacCamera {}

    impl MacCamera {
        pub fn start(camera_index: u32) -> Result<Self, String> {
            let shared = Box::new(SharedFrame {
                state: Mutex::new((Vec::new(), 0, 0, 0)),
                notify: Condvar::new(),
            });
            let ctx = (&*shared as *const SharedFrame) as *mut c_void;
            let handle = unsafe { vtubeleaf_capture_start(camera_index, on_frame, ctx) };
            if handle.is_null() {
                return Err(format!(
                    "Cannot open camera {camera_index}. Check macOS camera permission."
                ));
            }
            Ok(Self { handle, shared })
        }

        pub fn next_frame(&self, last_seq: &mut u64, dst: &mut Vec<u8>) -> Option<(usize, usize)> {
            let guard = self.shared.state.lock().ok()?;
            let (guard, _) = self
                .shared
                .notify
                .wait_timeout_while(guard, Duration::from_millis(100), |s| s.3 == *last_seq)
                .ok()?;
            if guard.3 == *last_seq || guard.1 == 0 || guard.2 == 0 {
                return None;
            }
            *last_seq = guard.3;
            dst.clear();
            dst.extend_from_slice(&guard.0);
            Some((guard.1, guard.2))
        }
    }

    impl Drop for MacCamera {
        fn drop(&mut self) {
            unsafe { vtubeleaf_capture_stop(self.handle) };
        }
    }
}

struct Cadence {
    period_ms: f64,
    next_ms: Option<f64>,
}

impl Cadence {
    fn new(fps: u32) -> Self {
        Self {
            period_ms: 1000.0 / (fps.max(1) as f64),
            next_ms: None,
        }
    }

    fn due(&mut self, ts: f64) -> bool {
        match self.next_ms {
            None => {
                self.next_ms = Some(ts + self.period_ms);
                true
            }
            Some(next) if ts >= next + self.period_ms => {
                self.next_ms = Some(ts + self.period_ms);
                true
            }
            Some(next) if ts + 0.001 < next => false,
            Some(next) => {
                self.next_ms = Some(next + self.period_ms);
                true
            }
        }
    }
}

fn r3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn build_face_json(face: &FaceOutput, out: &mut Map<String, Value>) {
    let Some(m) = face.matrix else { return };
    let score = |name: &str| -> f64 {
        BLENDSHAPES
            .iter()
            .position(|&n| n == name)
            .map(|i| face.blendshapes[i] as f64)
            .unwrap_or(0.0)
            .clamp(0.0, 1.0)
    };
    let brow_l = (score("browInnerUp") + score("browOuterUpLeft") - score("browDownLeft")).clamp(-1.0, 1.0);
    let brow_r = (score("browInnerUp") + score("browOuterUpRight") - score("browDownRight")).clamp(-1.0, 1.0);
    out.insert("yaw".into(), json!((-m[2][0]).clamp(-1.0, 1.0).asin().to_degrees()));
    out.insert("pitch".into(), json!(-m[2][1].atan2(m[2][2]).to_degrees()));
    out.insert("roll".into(), json!(-m[1][0].atan2(m[0][0]).to_degrees()));
    out.insert("eyeLeft".into(), json!(1.0 - score("eyeBlinkLeft")));
    out.insert("eyeRight".into(), json!(1.0 - score("eyeBlinkRight")));
    out.insert("mouthOpen".into(), json!(score("jawOpen")));
    out.insert("mouthSmile".into(), json!((score("mouthSmileLeft") + score("mouthSmileRight")) * 0.5));
    out.insert(
        "gazeX".into(),
        json!((score("eyeLookOutLeft") - score("eyeLookInLeft") + score("eyeLookInRight") - score("eyeLookOutRight")) * 0.5),
    );
    out.insert(
        "gazeY".into(),
        json!((score("eyeLookUpLeft") + score("eyeLookUpRight") - score("eyeLookDownLeft") - score("eyeLookDownRight")) * 0.5),
    );
    out.insert("browLeft".into(), json!(brow_l));
    out.insert("browRight".into(), json!(brow_r));
    out.insert("brows".into(), json!((brow_l + brow_r) * 0.5));
    out.insert("mouthX".into(), json!(score("mouthRight") - score("mouthLeft")));
    out.insert("cheekPuff".into(), json!(score("cheekPuff")));
    out.insert("positionX".into(), json!(m[0][3] / 10.0));
    out.insert("positionY".into(), json!(m[1][3] / 10.0));
    out.insert("positionZ".into(), json!(m[2][3] / 10.0));
}

fn finger_straightness(pts: &[Landmark], a: usize, b: usize, c: usize) -> f64 {
    let ab = [
        (pts[a].x - pts[b].x) as f64,
        (pts[a].y - pts[b].y) as f64,
        (pts[a].z - pts[b].z) as f64,
    ];
    let cb = [
        (pts[c].x - pts[b].x) as f64,
        (pts[c].y - pts[b].y) as f64,
        (pts[c].z - pts[b].z) as f64,
    ];
    let na = (ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]).sqrt();
    let nc = (cb[0] * cb[0] + cb[1] * cb[1] + cb[2] * cb[2]).sqrt();
    if na < 1e-6 || nc < 1e-6 {
        return 0.0;
    }
    let dot = (ab[0] * cb[0] + ab[1] * cb[1] + ab[2] * cb[2]) / (na * nc);
    ((dot.clamp(-1.0, 1.0).acos().to_degrees() / 90.0) - 1.0).clamp(0.0, 1.0)
}

fn build_hand_json(hands: &[HandOutput], out: &mut Map<String, Value>) {
    out.insert("handLeftFound".into(), json!(0.0));
    out.insert("handRightFound".into(), json!(0.0));
    let mut best_scores = [0.0f32; 2];
    for h in hands {
        if h.landmarks.len() < 21 || h.score < 0.6 {
            continue;
        }
        let side = if h.is_right { 1 } else { 0 };
        if h.score <= best_scores[side] {
            continue;
        }
        best_scores[side] = h.score;
        let prefix = if h.is_right { "handRight" } else { "handLeft" };
        let palm_idxs = [0usize, 5, 9, 13, 17];
        let cx = palm_idxs.iter().map(|&i| h.landmarks[i].x as f64).sum::<f64>() / 5.0;
        let cy = palm_idxs.iter().map(|&i| h.landmarks[i].y as f64).sum::<f64>() / 5.0;
        let w = h.landmarks[0];
        let m = h.landmarks[9];
        let dist_wm = ((w.x - m.x) as f64).hypot((w.y - m.y) as f64);
        out.insert(format!("{prefix}Found"), json!(1.0));
        out.insert(format!("{prefix}X"), json!(((cx - 0.5) * 2.0).clamp(-1.0, 1.0)));
        out.insert(format!("{prefix}Y"), json!(((0.5 - cy) * 2.0).clamp(-1.0, 1.0)));
        out.insert(format!("{prefix}Z"), json!(((dist_wm - 0.2) * 5.0).clamp(-1.0, 1.0)));
        out.insert(
            format!("{prefix}Angle"),
            json!((((m.x - w.x) as f64).atan2((w.y - m.y) as f64) / std::f64::consts::PI).clamp(-1.0, 1.0)),
        );
        let geom = if h.world.len() == 21 { &h.world } else { &h.landmarks };
        let across = [
            (geom[5].x - geom[17].x) as f64,
            (geom[5].y - geom[17].y) as f64,
            (geom[5].z - geom[17].z) as f64,
        ];
        let along = [
            (geom[9].x - geom[0].x) as f64,
            (geom[9].y - geom[0].y) as f64,
            (geom[9].z - geom[0].z) as f64,
        ];
        let nx = across[1] * along[2] - across[2] * along[1];
        let ny = across[2] * along[0] - across[0] * along[2];
        let nz = across[0] * along[1] - across[1] * along[0];
        let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
        if nlen > 1e-6 {
            let sign = if h.is_right { 1.0 } else { -1.0 };
            out.insert(format!("{prefix}PalmFacing"), json!((sign * nz / nlen).clamp(-1.0, 1.0)));
        }
        let finger_names = ["Thumb", "Index", "Middle", "Ring", "Little"];
        let bases = [1usize, 5, 9, 13, 17];
        let mut open_sum = 0.0;
        for (&name, &base) in finger_names.iter().zip(bases.iter()) {
            let v = 0.5 * (finger_straightness(geom, base, base + 1, base + 2)
                + finger_straightness(geom, base + 1, base + 2, base + 3));
            out.insert(format!("{prefix}{name}"), json!(v));
            open_sum += v;
        }
        out.insert(format!("{prefix}Open"), json!(open_sum / 5.0));
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_arms_and_body(
    pose: &[Landmark],
    hands: &[HandOutput],
    face: &[Landmark],
    aspect: f64,
    cal: &mut ArmCalibrator,
    joint_confidence: f32,
    out: &mut Map<String, Value>,
) -> (Vec<[[f64; 2]; 2]>, Vec<[[f64; 2]; 2]>) {
    let mut forearms = Vec::new();
    let mut estimated_segs = Vec::new();
    if pose.len() < 25 {
        return (forearms, estimated_segs);
    }
    let (nose, lsh, rsh) = (pose[0], pose[11], pose[12]);
    if !nose.tracked || !lsh.tracked || !rsh.tracked || !nose.in_frame() || !lsh.in_frame() || !rsh.in_frame() {
        return (forearms, estimated_segs);
    }
    let dx = (lsh.x - rsh.x) as f64 * aspect;
    let dy = (lsh.y - rsh.y) as f64;
    let width = dx.hypot(dy);
    if width < 1e-4 {
        return (forearms, estimated_segs);
    }
    out.insert("bodyRoll".into(), json!(dy.atan2(dx).to_degrees().clamp(-90.0, 90.0)));
    let proj = |p: Landmark| -> [f64; 2] {
        [
            ((p.x - nose.x) as f64 * aspect) / width,
            (p.y - nose.y) as f64 / width,
        ]
    };
    let unproj = |p: [f64; 2]| -> [f64; 2] {
        [
            p[0] * width / aspect + nose.x as f64,
            p[1] * width + nose.y as f64,
        ]
    };
    let lsh_p = proj(lsh);
    let rsh_p = proj(rsh);
    let mid_sh = [(lsh_p[0] + rsh_p[0]) * 0.5, (lsh_p[1] + rsh_p[1]) * 0.5];
    let chin = face.get(152).filter(|p| p.tracked && p.in_frame()).map(|&p| proj(p));

    let mut side_hands: [Option<&HandOutput>; 2] = [None, None];
    for h in hands {
        if h.landmarks.len() >= 21 && h.score >= 0.6 && h.landmarks[0].in_frame() {
            let idx = if h.is_right { 1 } else { 0 };
            if side_hands[idx].is_none_or(|prev| h.score > prev.score) {
                side_hands[idx] = Some(h);
            }
        }
    }

    let frame_bottom_y = (1.02 - nose.y as f64) / width;
    for (side, side_name) in [(0usize, "Left"), (1usize, "Right")] {
        let sign = if side == 0 { -1.0 } else { 1.0 };
        let sh_p = if side == 0 { lsh_p } else { rsh_p };
        let elb_lm = pose[13 + side];
        let mut elb_p = (elb_lm.tracked && elb_lm.in_frame()).then(|| proj(elb_lm));
        let (mut wr_p, palm, palm_len) = if let Some(h) = side_hands[side] {
            let w0 = proj(h.landmarks[0]);
            let roots = [5usize, 9, 13, 17].map(|i| proj(h.landmarks[i]));
            let cx = (w0[0] + roots.iter().map(|r| r[0]).sum::<f64>()) / 5.0;
            let cy = (w0[1] + roots.iter().map(|r| r[1]).sum::<f64>()) / 5.0;
            let palm_v = [cx - w0[0], cy - w0[1]];
            let plen = (roots[1][0] - w0[0]).hypot(roots[1][1] - w0[1]);
            (Some(w0), Some(palm_v), Some(plen))
        } else {
            (None, None, None)
        };

        let mut is_estimated = false;
        if let (Some(e), Some(w)) = (elb_p, wr_p) {
            let ulen = (e[0] - sh_p[0]).hypot(e[1] - sh_p[1]);
            let llen = (w[0] - e[0]).hypot(w[1] - e[1]);
            if ulen > 1e-4 && llen > 1e-4 {
                cal.record(side, ulen, llen, palm_len);
                forearms.push([
                    [r3(elb_lm.x as f64), r3(elb_lm.y as f64)],
                    [r3(side_hands[side].unwrap().landmarks[0].x as f64), r3(side_hands[side].unwrap().landmarks[0].y as f64)],
                ]);
            }
        } else if elb_p.is_none() {
            if let Some(w) = wr_p {
                let (upper_len, lower_len, palm_ref) = cal.get(side);
                let out_x = if sh_p[0] >= mid_sh[0] { 1.0 } else { -1.0 };
                let palm_scale = palm_len.map(|p| p / palm_ref).unwrap_or(1.0);
                let hint = elb_lm.is_finite_xy().then(|| proj(elb_lm)).filter(|h| {
                    (h[0] - sh_p[0]).hypot(h[1] - sh_p[1]) <= 1.6 * upper_len
                });
                let conf = elb_lm.visibility.min(elb_lm.presence);
                let min_y = (!elb_lm.is_finite_xy() || elb_lm.y >= 0.95 || conf < 0.35)
                    .then_some(frame_bottom_y);
                if let Some((mut e_ik, w_ik)) = elbow_ik_3d(
                    sh_p, w, upper_len, lower_len, out_x, palm, palm_scale, hint, min_y,
                ) {
                    if let Some(h_pt) = hint.filter(|_| elb_lm.in_frame()) {
                        if conf >= 0.35 && conf < joint_confidence {
                            let alpha = ((conf - 0.35) / (joint_confidence - 0.35).max(1e-3)) as f64;
                            e_ik[0] = (1.0 - alpha) * e_ik[0] + alpha * h_pt[0];
                            e_ik[1] = (1.0 - alpha) * e_ik[1] + alpha * h_pt[1];
                        }
                    }
                    elb_p = Some(e_ik);
                    wr_p = Some(w_ik);
                    is_estimated = true;
                }
            }
        }

        if let Some(e) = elb_p {
            let upper = [e[0] - sh_p[0], e[1] - sh_p[1]];
            if upper[0].hypot(upper[1]) > 1e-5 {
                out.insert(format!("shoulderAngle{side_name}"), json!(sign * angle2([0.0, 1.0], upper)));
                if let Some(w) = wr_p {
                    let lower = [w[0] - e[0], w[1] - e[1]];
                    if lower[0].hypot(lower[1]) > 1e-5 {
                        out.insert(format!("elbowAngle{side_name}"), json!(sign * angle2(upper, lower)));
                        if let Some(p) = palm {
                            if p[0].hypot(p[1]) > 1e-5 {
                                out.insert(format!("wristAngle{side_name}"), json!(sign * angle2(lower, p)));
                            }
                        }
                    }
                    if is_estimated {
                        let s_img = unproj(sh_p);
                        let e_img = unproj(e);
                        let w_img = unproj(w);
                        estimated_segs.push([[r3(s_img[0]), r3(s_img[1])], [r3(e_img[0]), r3(e_img[1])]]);
                        estimated_segs.push([[r3(e_img[0]), r3(e_img[1])], [r3(w_img[0]), r3(w_img[1])]]);
                    }
                }
            }
        }
        if let Some(ch) = chin {
            out.insert(format!("shoulderShrug{side_name}"), json!(ch[1] - sh_p[1]));
        }
    }
    (forearms, estimated_segs)
}

pub struct NativeTracker {
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl NativeTracker {
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        data_dir: PathBuf,
        backend: &str,
        device: &str,
        camera_index: u32,
        fps: u32,
        body_fps: u32,
        hand_fps: u32,
        upper_body: bool,
        hand_tracking: bool,
        on_frame: impl Fn(Value) + Send + 'static,
        on_error: impl Fn(String) + Send + 'static,
    ) -> Result<Self, String> {
        let choice = BackendChoice::parse(backend, device);
        if matches!(choice, BackendChoice::OnnxCpu | BackendChoice::OnnxGpu) {
            let status = assets::check_status(&data_dir);
            if !status.ready {
                let names: Vec<&str> = status.missing.iter().map(|m| m.name).collect();
                return Err(format!("Missing native ONNX models: {}", names.join(", ")));
            }
        }
        let mut models = NativeModels::load(&data_dir, choice, upper_body, hand_tracking, 0.7, 0.8)?;
        let stop = Arc::new(AtomicBool::new(false));
        let cancelled = Arc::clone(&stop);

        let worker = thread::spawn(move || {
            #[cfg(target_os = "macos")]
            let cam = match macos_capture::MacCamera::start(camera_index) {
                Ok(c) => c,
                Err(e) => {
                    on_error(e);
                    return;
                }
            };
            #[cfg(not(target_os = "macos"))]
            let mut cam = {
                let req = RequestedFormat::new::<RgbFormat>(RequestedFormatType::None);
                let mut c = match Camera::new(CameraIndex::Index(camera_index), req) {
                    Ok(c) => c,
                    Err(e) => {
                        on_error(format!("Cannot open camera {camera_index}: {e}"));
                        return;
                    }
                };
                if let Err(e) = c.open_stream() {
                    on_error(format!("Cannot start camera stream: {e}"));
                    return;
                }
                c
            };

            let started = Instant::now();
            let mut face_cad = Cadence::new(fps);
            let mut body_cad = Cadence::new(body_fps);
            let mut hand_cad = Cadence::new(hand_fps);
            let mut face_kf = LandmarkKalman::new(fps as f64);
            let mut pose_kf = LandmarkKalman::new(body_fps as f64);
            let mut hand_kf = [LandmarkKalman::new(hand_fps as f64), LandmarkKalman::new(hand_fps as f64)];
            let mut cal = ArmCalibrator::default();

            let mut last_face: Option<FaceOutput> = None;
            let mut last_pose: Vec<Landmark> = Vec::new();
            let mut last_hands: Vec<HandOutput> = Vec::new();
            #[cfg(target_os = "macos")]
            let mut frame_seq: u64 = 0;
            let mut rgb_buf: Vec<u8> = Vec::new();

            while !cancelled.load(Ordering::SeqCst) {
                #[cfg(target_os = "macos")]
                let (w, h) = match cam.next_frame(&mut frame_seq, &mut rgb_buf) {
                    Some(dims) => dims,
                    None => continue,
                };
                #[cfg(not(target_os = "macos"))]
                let (w, h) = {
                    let frame = match cam.frame() {
                        Ok(f) => f,
                        Err(_) => {
                            thread::sleep(Duration::from_millis(5));
                            continue;
                        }
                    };
                    let Ok(decoded) = frame.decode_image::<RgbFormat>() else {
                        continue;
                    };
                    let (w, h) = (decoded.width() as usize, decoded.height() as usize);
                    if w == 0 || h == 0 {
                        continue;
                    }
                    rgb_buf.clear();
                    rgb_buf.extend_from_slice(decoded.as_raw());
                    (w, h)
                };
                let rgb = rgb_buf.as_slice();
                let ts = started.elapsed().as_secs_f64() * 1000.0;
                let aspect = w as f64 / h as f64;

                if face_cad.due(ts) {
                    if let Some(mut f) = models.infer_face(rgb, w, h) {
                        f.landmarks = face_kf.update(&f.landmarks, ts, true);
                        last_face = Some(f);
                    } else {
                        last_face = None;
                    }
                }
                if upper_body && body_cad.due(ts) {
                    let raw = models.infer_pose(rgb, w, h);
                    last_pose = pose_kf.update(&raw, ts, true);
                }
                if hand_tracking && hand_cad.due(ts) {
                    let mut raw_hands = models.infer_hands(rgb, w, h);
                    for hand in &mut raw_hands {
                        let slot = if hand.is_right { 1 } else { 0 };
                        hand.landmarks = hand_kf[slot].update(&hand.landmarks, ts, true);
                    }
                    last_hands = raw_hands;
                }

                let mut payload = Map::new();
                if let Some(ref f) = last_face {
                    build_face_json(f, &mut payload);
                }
                let (forearms, estimated) = if upper_body {
                    let face_lms = last_face.as_ref().map(|f| f.landmarks.as_slice()).unwrap_or(&[]);
                    solve_arms_and_body(
                        &last_pose,
                        if hand_tracking { &last_hands } else { &[] },
                        face_lms,
                        aspect,
                        &mut cal,
                        0.7,
                        &mut payload,
                    )
                } else {
                    (Vec::new(), Vec::new())
                };
                if hand_tracking {
                    build_hand_json(&last_hands, &mut payload);
                }

                if !payload.is_empty() {
                    let face_pts: Vec<[f64; 2]> = last_face
                        .as_ref()
                        .map(|f| {
                            FACE_SUBSET
                                .iter()
                                .filter_map(|&i| f.landmarks.get(i))
                                .filter(|p| p.tracked && p.is_finite_xy())
                                .map(|p| [r3(p.x as f64), r3(p.y as f64)])
                                .collect()
                        })
                        .unwrap_or_default();
                    let mut pose_map = Map::new();
                    for i in [0usize, 11, 12, 13, 14, 23, 24] {
                        if let Some(p) = last_pose.get(i).filter(|p| p.tracked && p.in_frame()) {
                            pose_map.insert(i.to_string(), json!([r3(p.x as f64), r3(p.y as f64)]));
                        }
                    }
                    let hands_prev: Vec<Vec<Value>> = last_hands
                        .iter()
                        .map(|hand| {
                            hand.landmarks
                                .iter()
                                .map(|p| {
                                    if p.tracked && p.is_finite_xy() {
                                        json!([r3(p.x as f64), r3(p.y as f64)])
                                    } else {
                                        Value::Null
                                    }
                                })
                                .collect()
                        })
                        .collect();
                    payload.insert(
                        "_preview".into(),
                        json!({
                            "aspect": (aspect * 10000.0).round() / 10000.0,
                            "face": face_pts,
                            "pose": pose_map,
                            "hands": hands_prev,
                            "forearms": forearms,
                            "estimated": estimated,
                        }),
                    );
                    on_frame(Value::Object(payload));
                }
            }
            #[cfg(not(target_os = "macos"))]
            let _ = cam.stop_stream();
        });

        Ok(Self {
            stop,
            worker: Some(worker),
        })
    }
}

impl Drop for NativeTracker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
