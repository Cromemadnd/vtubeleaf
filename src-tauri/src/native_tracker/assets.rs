use futures_util::StreamExt;
use serde::Serialize;
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

pub const DEFAULT_MODEL_BASE_URL: &str =
    "https://github.com/moonrailgun/vtubeleaf/releases/download/native-models-v1";

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelSpec {
    pub name: &'static str,
    pub approx_mb: f64,
    pub required_for: &'static str,
}

pub const NATIVE_MODELS: &[ModelSpec] = &[
    ModelSpec {
        name: "face_detector.onnx",
        approx_mb: 0.4,
        required_for: "face",
    },
    ModelSpec {
        name: "face_landmarks.onnx",
        approx_mb: 4.8,
        required_for: "face",
    },
    ModelSpec {
        name: "face_blendshapes.onnx",
        approx_mb: 1.8,
        required_for: "face",
    },
    ModelSpec {
        name: "pose_detector.onnx",
        approx_mb: 11.6,
        required_for: "body",
    },
    ModelSpec {
        name: "probpose_s.onnx",
        approx_mb: 123.0,
        required_for: "body",
    },
    ModelSpec {
        name: "rtmdet_nano_hand.onnx",
        approx_mb: 3.9,
        required_for: "hands",
    },
    ModelSpec {
        name: "hand_landmarks.onnx",
        approx_mb: 10.6,
        required_for: "hands",
    },
];

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NativeModelStatus {
    pub ready: bool,
    pub model_dir: String,
    pub missing: Vec<ModelSpec>,
    pub present: Vec<String>,
    pub total_missing_mb: f64,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadProgress {
    pub file: String,
    pub index: usize,
    pub total: usize,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub percent: f64,
}

pub fn app_model_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("native_models")
}

fn dev_model_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(env_dir) = std::env::var("VTUBELEAF_NATIVE_MODELS_DIR") {
        dirs.push(PathBuf::from(env_dir));
    }
    dirs.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tracking-preview/models"));
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..8 {
            if let Some(d) = cur {
                dirs.push(d.join("tracking-preview/models"));
                cur = d.parent();
            }
        }
    }
    dirs
}

pub fn locate_model(data_dir: &Path, name: &str) -> Option<PathBuf> {
    let primary = app_model_dir(data_dir).join(name);
    if primary.is_file() {
        return Some(primary);
    }
    for dir in dev_model_dirs() {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[cfg(target_os = "macos")]
pub fn locate_coreml_package(data_dir: &Path, stem: &str) -> Option<PathBuf> {
    let pkg = format!("{stem}.mlpackage");
    let primary = app_model_dir(data_dir).join(&pkg);
    if primary.is_dir() {
        return Some(primary);
    }
    for dir in dev_model_dirs() {
        let candidate = dir.join(&pkg);
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    None
}

pub fn check_status(data_dir: &Path) -> NativeModelStatus {
    let dir = app_model_dir(data_dir);
    let mut missing = Vec::new();
    let mut present = Vec::new();
    let mut total_missing_mb = 0.0;
    for spec in NATIVE_MODELS {
        if locate_model(data_dir, spec.name).is_some() {
            present.push(spec.name.to_string());
        } else {
            total_missing_mb += spec.approx_mb;
            missing.push(spec.clone());
        }
    }
    NativeModelStatus {
        ready: missing.is_empty(),
        model_dir: dir.display().to_string(),
        missing,
        present,
        total_missing_mb: (total_missing_mb * 10.0).round() / 10.0,
    }
}

pub async fn download_missing(
    data_dir: &Path,
    base_url: Option<&str>,
    on_progress: impl Fn(DownloadProgress) + Send + Sync,
) -> Result<NativeModelStatus, String> {
    let status = check_status(data_dir);
    if status.ready {
        return Ok(status);
    }
    let dest_dir = app_model_dir(data_dir);
    fs::create_dir_all(&dest_dir).map_err(|e| format!("Failed to create model directory: {e}"))?;

    let env_base = std::env::var("VTUBELEAF_NATIVE_MODEL_BASE_URL").ok();
    let base = base_url
        .or(env_base.as_deref())
        .unwrap_or(DEFAULT_MODEL_BASE_URL)
        .trim_end_matches('/');

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(300))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let total = status.missing.len();
    for (idx, spec) in status.missing.iter().enumerate() {
        let dest = dest_dir.join(spec.name);
        let tmp = dest_dir.join(format!("{}.part", spec.name));
        let url = format!("{base}/{}", spec.name);
        let response = client
            .get(&url)
            .send()
            .await
            .map_err(|e| format!("Download failed for {}: {e}", spec.name))?;
        if !response.status().is_success() {
            return Err(format!(
                "Download failed for {} (HTTP {}): {url}",
                spec.name,
                response.status()
            ));
        }
        let total_bytes = response.content_length();
        let mut file =
            fs::File::create(&tmp).map_err(|e| format!("Cannot create {}: {e}", tmp.display()))?;
        let mut downloaded: u64 = 0;
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let bytes = chunk.map_err(|e| format!("Stream error for {}: {e}", spec.name))?;
            file.write_all(&bytes)
                .map_err(|e| format!("Write error for {}: {e}", spec.name))?;
            downloaded += bytes.len() as u64;
            let file_pct = total_bytes
                .filter(|&t| t > 0)
                .map(|t| (downloaded as f64 / t as f64).min(1.0))
                .unwrap_or(0.5);
            let overall = ((idx as f64 + file_pct) / total as f64) * 100.0;
            on_progress(DownloadProgress {
                file: spec.name.to_string(),
                index: idx + 1,
                total,
                downloaded_bytes: downloaded,
                total_bytes,
                percent: (overall * 10.0).round() / 10.0,
            });
        }
        file.flush()
            .map_err(|e| format!("Flush error for {}: {e}", spec.name))?;
        drop(file);
        fs::rename(&tmp, &dest)
            .map_err(|e| format!("Finalize error for {}: {e}", spec.name))?;
    }
    Ok(check_status(data_dir))
}
