use std::collections::VecDeque;

#[derive(Clone, Copy, Debug)]
pub struct Landmark {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub visibility: f32,
    pub tracked: bool,
    pub presence: f32,
}

impl Landmark {
    pub fn untracked() -> Self {
        Self {
            x: f32::NAN,
            y: f32::NAN,
            z: 0.0,
            visibility: 0.0,
            tracked: false,
            presence: 0.0,
        }
    }

    pub fn is_finite_xy(&self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    pub fn in_frame(&self) -> bool {
        self.is_finite_xy() && self.x >= 0.0 && self.x <= 1.0 && self.y >= 0.0 && self.y <= 1.0
    }
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-80.0, 80.0)).exp())
}

/// Inverse bilinear affine warp matching OpenCV's `cv2.warpAffine(..., WARP_INVERSE_MAP | INTER_LINEAR)`.
/// `affine` maps output pixel `(ox, oy)` -> source pixel `(sx, sy)`:
///   `sx = affine[0][0] * ox + affine[0][1] * oy + affine[0][2]`
///   `sy = affine[1][0] * ox + affine[1][1] * oy + affine[1][2]`
pub fn warp_affine_rgb(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    affine: [[f64; 3]; 2],
    dst_w: usize,
    dst_h: usize,
    pad: [u8; 3],
) -> Vec<u8> {
    let mut out = vec![0u8; dst_w * dst_h * 3];
    let sw = src_w as i32;
    let sh = src_h as i32;
    for oy in 0..dst_h {
        let fy = oy as f64;
        for ox in 0..dst_w {
            let fx = ox as f64;
            let sx = affine[0][0] * fx + affine[0][1] * fy + affine[0][2];
            let sy = affine[1][0] * fx + affine[1][1] * fy + affine[1][2];
            let dst_idx = (oy * dst_w + ox) * 3;
            if sx < 0.0 || sy < 0.0 || sx > (src_w - 1) as f64 || sy > (src_h - 1) as f64 {
                out[dst_idx] = pad[0];
                out[dst_idx + 1] = pad[1];
                out[dst_idx + 2] = pad[2];
                continue;
            }
            let x0 = sx.floor() as i32;
            let y0 = sy.floor() as i32;
            let x1 = (x0 + 1).min(sw - 1);
            let y1 = (y0 + 1).min(sh - 1);
            let wx = (sx - x0 as f64) as f32;
            let wy = (sy - y0 as f64) as f32;
            let i00 = ((y0 as usize) * src_w + (x0 as usize)) * 3;
            let i10 = ((y0 as usize) * src_w + (x1 as usize)) * 3;
            let i01 = ((y1 as usize) * src_w + (x0 as usize)) * 3;
            let i11 = ((y1 as usize) * src_w + (x1 as usize)) * 3;
            for c in 0..3 {
                let top = rgb[i00 + c] as f32 * (1.0 - wx) + rgb[i10 + c] as f32 * wx;
                let bot = rgb[i01 + c] as f32 * (1.0 - wx) + rgb[i11 + c] as f32 * wx;
                out[dst_idx + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

pub fn crop_rotated(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    center: [f64; 2],
    side: f64,
    rotation: f64,
    dst_size: usize,
) -> (Vec<u8>, [[f64; 3]; 2]) {
    let c = rotation.cos();
    let s = rotation.sin();
    let sc = side / dst_size as f64;
    let a00 = c * sc;
    let a01 = -s * sc;
    let a10 = s * sc;
    let a11 = c * sc;
    let half = dst_size as f64 * 0.5;
    let tx = center[0] - (a00 * half + a01 * half);
    let ty = center[1] - (a10 * half + a11 * half);
    let affine = [[a00, a01, tx], [a10, a11, ty]];
    let cropped = warp_affine_rgb(rgb, src_w, src_h, affine, dst_size, dst_size, [0, 0, 0]);
    (cropped, affine)
}

// Stable canonical face vertices (cm) matching MediaPipe's canonical_face_model.obj.
pub const HEAD_INDICES: [usize; 11] = [1, 33, 263, 61, 291, 152, 10, 133, 362, 234, 454];
pub const HEAD_POINTS: [[f64; 3]; 11] = [
    [0.0, -1.126865, 7.475604],
    [-4.445859, 2.663991, 3.173422],
    [4.445859, 2.663991, 3.173422],
    [-2.456206, -4.342621, 4.283884],
    [2.456206, -4.342621, 4.283884],
    [0.0, -9.403378, 4.264492],
    [0.0, 8.261778, 4.481535],
    [-1.856432, 2.585245, 3.757904],
    [1.856432, 2.585245, 3.757904],
    [-7.664182, 0.673132, -2.435867],
    [7.664182, 0.673132, -2.435867],
];

fn rodrigues(r: [f64; 3]) -> [[f64; 3]; 3] {
    let theta = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
    if theta < 1e-10 {
        return [[1.0, -r[2], r[1]], [r[2], 1.0, -r[0]], [-r[1], r[0], 1.0]];
    }
    let (kx, ky, kz) = (r[0] / theta, r[1] / theta, r[2] / theta);
    let c = theta.cos();
    let s = theta.sin();
    let t = 1.0 - c;
    [
        [c + kx * kx * t, kx * ky * t - kz * s, kx * kz * t + ky * s],
        [ky * kx * t + kz * s, c + ky * ky * t, ky * kz * t - kx * s],
        [kz * kx * t - ky * s, kz * ky * t + kx * s, c + kz * kz * t],
    ]
}

fn solve_6x6(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> Option<[f64; 6]> {
    for col in 0..6 {
        let mut pivot = col;
        for row in (col + 1)..6 {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        if a[pivot][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        let diag = a[col][col];
        for j in col..6 {
            a[col][j] /= diag;
        }
        b[col] /= diag;
        for row in 0..6 {
            if row == col {
                continue;
            }
            let factor = a[row][col];
            for j in col..6 {
                a[row][j] -= factor * a[col][j];
            }
            b[row] -= factor * b[col];
        }
    }
    Some(b)
}

/// Pure-Rust Levenberg-Marquardt PnP solver matching `cv2.solvePnP(..., SOLVEPNP_ITERATIVE)`.
pub fn solve_head_pnp(
    xy: &[[f32; 2]],
    w: f64,
    h: f64,
    previous: Option<([f64; 3], [f64; 3])>,
) -> Option<([[f64; 4]; 4], ([f64; 3], [f64; 3]))> {
    if xy.len() <= 454 {
        return None;
    }
    let focal = w.max(h);
    let cx = w * 0.5;
    let cy = h * 0.5;
    let mut obs = [[0.0f64; 2]; 11];
    for (k, &idx) in HEAD_INDICES.iter().enumerate() {
        let pt = xy[idx];
        if !pt[0].is_finite() || !pt[1].is_finite() {
            return None;
        }
        obs[k] = [pt[0] as f64, pt[1] as f64];
    }

    // Initial guess: either previous frame pose or front-facing head at z ~ 60 cm.
    let mut p = if let Some((r, t)) = previous {
        [r[0], r[1], r[2], t[0], t[1], t[2]]
    } else {
        // Estimate depth from eye-corner pixel distance (~8.9 cm canonical).
        let eye_px = ((obs[2][0] - obs[1][0]).powi(2) + (obs[2][1] - obs[1][1]).powi(2))
            .sqrt()
            .max(10.0);
        let z0 = (focal * 8.89 / eye_px).clamp(20.0, 200.0);
        let x0 = (obs[0][0] - cx) * z0 / focal;
        let y0 = (obs[0][1] - cy) * z0 / focal;
        [std::f64::consts::PI, 0.0, 0.0, x0, y0, z0]
    };

    let project_residuals = |state: &[f64; 6]| -> Option<([f64; 22], f64)> {
        let r = rodrigues([state[0], state[1], state[2]]);
        let mut res = [0.0f64; 22];
        let mut cost = 0.0;
        for k in 0..11 {
            let pt = HEAD_POINTS[k];
            let xc = r[0][0] * pt[0] + r[0][1] * pt[1] + r[0][2] * pt[2] + state[3];
            let yc = r[1][0] * pt[0] + r[1][1] * pt[1] + r[1][2] * pt[2] + state[4];
            let zc = r[2][0] * pt[0] + r[2][1] * pt[1] + r[2][2] * pt[2] + state[5];
            if zc <= 1.0 {
                return None;
            }
            let u = focal * (xc / zc) + cx;
            let v = focal * (yc / zc) + cy;
            res[2 * k] = u - obs[k][0];
            res[2 * k + 1] = v - obs[k][1];
            cost += res[2 * k].powi(2) + res[2 * k + 1].powi(2);
        }
        Some((res, cost))
    };

    let mut lambda = 1e-2;
    let (mut cur_res, mut cur_cost) = project_residuals(&p)?;
    let eps = 1e-5;
    for _ in 0..16 {
        let mut j = [[0.0f64; 6]; 22];
        for d in 0..6 {
            let mut p2 = p;
            p2[d] += eps;
            let Some((r2, _)) = project_residuals(&p2) else {
                return None;
            };
            for i in 0..22 {
                j[i][d] = (r2[i] - cur_res[i]) / eps;
            }
        }
        let mut jtj = [[0.0f64; 6]; 6];
        let mut jtr = [0.0f64; 6];
        for i in 0..22 {
            for a in 0..6 {
                jtr[a] -= j[i][a] * cur_res[i];
                for b in 0..6 {
                    jtj[a][b] += j[i][a] * j[i][b];
                }
            }
        }
        for d in 0..6 {
            jtj[d][d] += lambda * (jtj[d][d].max(1.0));
        }
        let Some(step) = solve_6x6(jtj, jtr) else {
            break;
        };
        let mut next = p;
        for d in 0..6 {
            next[d] += step[d];
        }
        if let Some((next_res, next_cost)) = project_residuals(&next) {
            if next_cost < cur_cost {
                let delta = cur_cost - next_cost;
                p = next;
                cur_res = next_res;
                cur_cost = next_cost;
                lambda = (lambda * 0.5).max(1e-6);
                if delta < 1e-6 {
                    break;
                }
            } else {
                lambda = (lambda * 4.0).min(1e4);
            }
        } else {
            lambda = (lambda * 4.0).min(1e4);
        }
    }
    if p[5] <= 1.0 || !p.iter().all(|v| v.is_finite()) {
        return None;
    }
    let rot = rodrigues([p[0], p[1], p[2]]);
    // Apply flip = diag(1, -1, -1) to convert OpenCV camera frame to MediaPipe face matrix frame.
    let mut m = [[0.0f64; 4]; 4];
    m[0] = [rot[0][0], rot[0][1], rot[0][2], p[3]];
    m[1] = [-rot[1][0], -rot[1][1], -rot[1][2], -p[4]];
    m[2] = [-rot[2][0], -rot[2][1], -rot[2][2], -p[5]];
    m[3] = [0.0, 0.0, 0.0, 1.0];
    Some((m, ([p[0], p[1], p[2]], [p[3], p[4], p[5]])))
}

/// Velocity-adaptive constant-velocity Kalman filter for landmark arrays.
pub struct LandmarkKalman {
    max_gap: f64,
    measurement_variance: f64,
    acceleration_noise: f64,
    previous_time: Option<f64>,
    active: Vec<bool>,
    position: Vec<[f64; 3]>,
    velocity: Vec<[f64; 3]>,
    pos_cov: Vec<f64>,
    cross_cov: Vec<f64>,
    vel_cov: Vec<f64>,
}

impl LandmarkKalman {
    pub fn new(fps: f64) -> Self {
        Self {
            max_gap: (3.0 / fps.max(1.0)).max(0.5),
            measurement_variance: 0.008 * 0.008,
            acceleration_noise: 0.010,
            previous_time: None,
            active: Vec::new(),
            position: Vec::new(),
            velocity: Vec::new(),
            pos_cov: Vec::new(),
            cross_cov: Vec::new(),
            vel_cov: Vec::new(),
        }
    }

    pub fn update(&mut self, landmarks: &[Landmark], timestamp_ms: f64, image_space: bool) -> Vec<Landmark> {
        let n = landmarks.len();
        let dt = self
            .previous_time
            .map(|prev| (timestamp_ms - prev) / 1000.0)
            .unwrap_or(0.0);
        self.previous_time = Some(timestamp_ms);
        if n != self.active.len() || !(dt > 0.0 && dt <= self.max_gap) {
            self.active = vec![false; n];
            self.position = vec![[0.0; 3]; n];
            self.velocity = vec![[0.0; 3]; n];
            self.pos_cov = vec![0.0; n];
            self.cross_cov = vec![0.0; n];
            self.vel_cov = vec![0.0; n];
        }

        let mut out = landmarks.to_vec();
        let q = self.acceleration_noise;
        for i in 0..n {
            let lm = landmarks[i];
            let valid = lm.tracked
                && lm.x.is_finite()
                && lm.y.is_finite()
                && lm.z.is_finite()
                && (!image_space || lm.in_frame());
            if !valid {
                self.active[i] = false;
                continue;
            }
            let meas = [lm.x as f64, lm.y as f64, lm.z as f64];
            if !self.active[i] {
                self.position[i] = meas;
                self.velocity[i] = [0.0; 3];
                self.pos_cov[i] = self.measurement_variance;
                self.cross_cov[i] = 0.0;
                self.vel_cov[i] = 0.04;
                self.active[i] = true;
                continue;
            }
            let pc = self.pos_cov[i]
                + 2.0 * dt * self.cross_cov[i]
                + dt * dt * self.vel_cov[i]
                + q * dt.powi(3) / 3.0;
            let cc = self.cross_cov[i] + dt * self.vel_cov[i] + q * dt * dt / 2.0;
            let vc = self.vel_cov[i] + q * dt;
            let pred = [
                self.position[i][0] + dt * self.velocity[i][0],
                self.position[i][1] + dt * self.velocity[i][1],
                self.position[i][2] + dt * self.velocity[i][2],
            ];
            let res = [meas[0] - pred[0], meas[1] - pred[1], meas[2] - pred[2]];
            let speed = (res[0] * res[0] + res[1] * res[1] + res[2] * res[2]).sqrt() / dt.max(1e-3);
            let scale = 1.0 / (1.0 + (speed / 0.18).powi(2));
            let meas_var = self.measurement_variance * (0.25 + 1.5 * scale);
            let rvar = pc + meas_var;
            let pg = pc / rvar;
            let vg = cc / rvar;
            for c in 0..3 {
                self.position[i][c] = pred[c] + pg * res[c];
                self.velocity[i][c] += vg * res[c];
            }
            self.pos_cov[i] = (1.0 - pg) * pc;
            self.cross_cov[i] = (1.0 - pg) * cc;
            self.vel_cov[i] = vc - vg * cc;

            let filt = self.position[i];
            if !image_space || (filt[0] >= 0.0 && filt[0] <= 1.0 && filt[1] >= 0.0 && filt[1] <= 1.0) {
                out[i].x = filt[0] as f32;
                out[i].y = filt[1] as f32;
                out[i].z = filt[2] as f32;
            }
        }
        out
    }
}

#[derive(Default)]
pub struct ArmCalibrator {
    upper: [VecDeque<f64>; 2],
    lower: [VecDeque<f64>; 2],
    palm: [VecDeque<f64>; 2],
}

impl ArmCalibrator {
    pub fn record(&mut self, side: usize, upper_len: f64, lower_len: f64, palm_len: Option<f64>) {
        self.upper[side].push_back(upper_len);
        self.lower[side].push_back(lower_len);
        if self.upper[side].len() > 90 {
            self.upper[side].pop_front();
            self.lower[side].pop_front();
        }
        if let Some(p) = palm_len.filter(|&v| v > 0.04) {
            self.palm[side].push_back(p);
            if self.palm[side].len() > 90 {
                self.palm[side].pop_front();
            }
        }
    }

    pub fn get(&self, side: usize) -> (f64, f64, f64) {
        let pct = |q: &VecDeque<f64>, p: f64, lo: f64, hi: f64, def: f64| -> f64 {
            if q.is_empty() {
                return def;
            }
            let mut v: Vec<f64> = q.iter().copied().collect();
            v.sort_by(|a, b| a.total_cmp(b));
            let idx = ((v.len() - 1) as f64 * p).round() as usize;
            v[idx.min(v.len() - 1)].clamp(lo, hi)
        };
        (
            pct(&self.upper[side], 0.9, 0.55, 1.35, 0.88),
            pct(&self.lower[side], 0.9, 0.45, 1.25, 0.78),
            pct(&self.palm[side], 0.5, 0.12, 0.45, 0.24),
        )
    }
}

fn unit3(v: [f64; 3]) -> Option<[f64; 3]> {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (n > 1e-6).then_some([v[0] / n, v[1] / n, v[2] / n])
}

fn unit2(v: [f64; 2]) -> Option<[f64; 2]> {
    let n = (v[0] * v[0] + v[1] * v[1]).sqrt();
    (n > 1e-6).then_some([v[0] / n, v[1] / n])
}

pub fn angle2(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] * b[1] - a[1] * b[0]).atan2(a[0] * b[0] + a[1] * b[1]).to_degrees()
}

/// 3D two-bone arm IK with gravity pole, ribcage exclusion, palm forearm prior, and OOB constraints.
#[allow(clippy::too_many_arguments)]
pub fn elbow_ik_3d(
    shoulder: [f64; 2],
    wrist: [f64; 2],
    upper: f64,
    lower: f64,
    out_x: f64,
    palm: Option<[f64; 2]>,
    palm_scale: f64,
    elbow_hint: Option<[f64; 2]>,
    min_elbow_y: Option<f64>,
) -> Option<([f64; 2], [f64; 2])> {
    let z_wrist = ((palm_scale - 1.0) * 1.15).clamp(-0.35, 0.95);
    let s3 = [shoulder[0], shoulder[1], 0.0];
    let w3 = [wrist[0], wrist[1], z_wrist];
    let delta = [w3[0] - s3[0], w3[1] - s3[1], w3[2] - s3[2]];
    let dist = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
    if dist < 1e-6 {
        return None;
    }
    let minimum = (upper - lower).abs() + 1e-4;
    let maximum = upper + lower - 1e-4;
    let reach = dist.clamp(minimum, maximum);
    let axis = [delta[0] / dist, delta[1] / dist, delta[2] / dist];
    let along = (reach * reach + upper * upper - lower * lower) / (2.0 * reach);
    let radius = (upper * upper - along * along).max(0.0).sqrt();
    let center = [
        s3[0] + axis[0] * along,
        s3[1] + axis[1] * along,
        s3[2] + axis[2] * along,
    ];

    let wrist_out = (wrist[0] - shoulder[0]) * out_x;
    let min_out = if wrist_out >= -0.2 {
        -0.05
    } else {
        (wrist_out * 0.45).max(-0.35)
    };

    let g = unit3([0.45 * out_x, 1.0, -0.45]).unwrap_or([0.0, 1.0, 0.0]);
    let mut pole = [1.4 * g[0], 1.4 * g[1], 1.4 * g[2]];

    if let Some(p) = palm {
        let p_norm = (p[0] * p[0] + p[1] * p[1]).sqrt();
        if let Some(pdir) = unit2(p).filter(|_| p_norm > 0.04) {
            let mut tx = wrist[0] - pdir[0] * (0.75 * lower);
            let ty = wrist[1] - pdir[1] * (0.75 * lower);
            if (tx - shoulder[0]) * out_x < min_out {
                tx = shoulder[0] + min_out * out_x;
            }
            if let Some(vp) = unit3([tx - center[0], ty - center[1], -0.25]) {
                for c in 0..3 {
                    pole[c] += 0.65 * vp[c];
                }
            }
        }
    }

    if let Some(hint) = elbow_hint {
        let mut hx = hint[0];
        if (hx - shoulder[0]) * out_x < min_out {
            hx = shoulder[0] + min_out * out_x;
        }
        if let Some(vh) = unit3([hx - center[0], hint[1] - center[1], -0.25]) {
            for c in 0..3 {
                pole[c] += 2.4 * vh[c];
            }
        }
    }

    let dot = pole[0] * axis[0] + pole[1] * axis[1] + pole[2] * axis[2];
    let perp = [pole[0] - dot * axis[0], pole[1] - dot * axis[1], pole[2] - dot * axis[2]];
    let elbow_3d = if let Some(pd) = unit3(perp) {
        [
            center[0] + radius * pd[0],
            center[1] + radius * pd[1],
            center[2] + radius * pd[2],
        ]
    } else {
        center
    };

    let mut elbow_2d = [elbow_3d[0], elbow_3d[1]];
    if let Some(hint) = elbow_hint {
        elbow_2d[0] = 0.6 * elbow_2d[0] + 0.4 * hint[0];
        elbow_2d[1] = 0.6 * elbow_2d[1] + 0.4 * hint[1];
    }
    if (elbow_2d[0] - shoulder[0]) * out_x < min_out {
        elbow_2d[0] = shoulder[0] + min_out * out_x;
    }
    if let Some(my) = min_elbow_y {
        if elbow_2d[1] < my {
            elbow_2d[1] = my;
        }
    }
    let dx = elbow_2d[0] - shoulder[0];
    let dy = elbow_2d[1] - shoulder[1];
    let sd = (dx * dx + dy * dy).sqrt();
    if sd > upper * 1.15 {
        let k = (upper * 1.15) / sd;
        elbow_2d = [shoulder[0] + dx * k, shoulder[1] + dy * k];
    }
    let solved_wrist = if dist > maximum {
        [s3[0] + axis[0] * reach, s3[1] + axis[1] * reach]
    } else {
        wrist
    };
    Some((elbow_2d, solved_wrist))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elbow_ik_excludes_ribcage_on_waving_hand() {
        let sh = [-0.5, 0.45];
        let wr = [-0.82, 0.58];
        let palm = [-0.25, -0.30];
        let (elb, _) = elbow_ik_3d(sh, wr, 0.88, 0.78, -1.0, Some(palm), 1.5, None, Some(1.35))
            .expect("expected IK solution");
        assert!((elb[0] - sh[0]) * (-1.0) >= -0.06);
        assert!(elb[1] > sh[1] + 0.7);
    }

    #[test]
    fn kalman_tracks_ramp_with_minimal_lag() {
        let mut kf = LandmarkKalman::new(30.0);
        let mut lag = 0.0;
        for i in 0..30 {
            let target = 0.2 + i as f32 * 0.01;
            let lm = Landmark {
                x: target,
                y: 0.5,
                z: 0.0,
                visibility: 1.0,
                tracked: true,
                presence: 1.0,
            };
            let out = kf.update(&[lm], i as f64 * 33.33, true);
            lag = (target - out[0].x).abs();
        }
        assert!(lag < 0.01, "expected low lag, got {lag}");
    }
}
