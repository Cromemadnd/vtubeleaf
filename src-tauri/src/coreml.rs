use crate::locale;
use serde_json::Value;
use std::{
    io::{BufRead, BufReader, Read},
    path::PathBuf,
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const PREFIX: &str = "VTUBELEAF_COREML ";

fn venv_python(dir: &PathBuf) -> PathBuf {
    if cfg!(windows) {
        dir.join(".venv/Scripts/python.exe")
    } else {
        dir.join(".venv/bin/python")
    }
}

fn resolve_preview_dir() -> Result<PathBuf, String> {
    let mut candidates = Vec::new();
    if let Ok(env_dir) = std::env::var("VTUBELEAF_COREML_DIR") {
        candidates.push(PathBuf::from(env_dir));
    }
    candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tracking-preview"));
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent();
        for _ in 0..8 {
            if let Some(current) = dir {
                candidates.push(current.join("tracking-preview"));
                dir = current.parent();
            }
        }
    }
    for dir in candidates {
        if dir.join("bridge.py").is_file() && venv_python(&dir).is_file() {
            return Ok(dir);
        }
    }
    Err(locale::text([
        "Local accelerated tracking environment not found (expected tracking-preview/.venv and bridge.py)",
        "未找到本机加速追踪环境（需要 tracking-preview/.venv 和 bridge.py）",
        "ローカル高速トラッキング環境が見つかりません（tracking-preview/.venv と bridge.py が必要です）",
        "No se encontró el entorno local acelerado (se requiere tracking-preview/.venv y bridge.py)",
        "Environnement local accéléré introuvable (tracking-preview/.venv et bridge.py requis)",
    ])
    .into())
}

pub struct Tracker {
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl Tracker {
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        camera: u32,
        fps: u32,
        body_fps: u32,
        hand_fps: u32,
        upper_body: bool,
        hand_tracking: bool,
        on_frame: impl Fn(Value) + Send + 'static,
        on_error: impl Fn(String) + Send + 'static,
    ) -> Result<Self, String> {
        if camera > 32 || fps == 0 || fps > 120 {
            return Err(locale::text([
                "Invalid camera number or frame rate",
                "摄像头编号或帧率无效",
                "カメラ番号またはフレームレートが無効です",
                "Número de cámara o velocidad de fotogramas no válidos",
                "Numéro de caméra ou fréquence d’images invalide",
            ])
            .into());
        }
        let dir = resolve_preview_dir()?;
        let python = venv_python(&dir);
        let bridge = dir.join("bridge.py");
        let backend = if cfg!(target_os = "macos") {
            "coreml-ane"
        } else {
            "onnx-auto"
        };
        let mut command = Command::new(&python);
        command
            .current_dir(&dir)
            .arg(&bridge)
            .arg("--backend")
            .arg(backend)
            .arg("--camera")
            .arg(camera.to_string())
            .arg("--camera-fps")
            .arg(fps.to_string())
            .arg("--face-fps")
            .arg(fps.to_string())
            .arg("--body-fps")
            .arg(body_fps.max(1).to_string())
            .arg("--hand-fps")
            .arg(hand_fps.max(1).to_string());
        if upper_body {
            command.arg("--upper-body");
        }
        if hand_tracking {
            command.arg("--hand-tracking");
        }
        Self::spawn(
            command,
            Duration::from_secs(45),
            Duration::from_secs(10),
            on_frame,
            on_error,
        )
    }

    fn spawn(
        mut command: Command,
        startup_timeout: Duration,
        frame_timeout: Duration,
        on_frame: impl Fn(Value) + Send + 'static,
        on_error: impl Fn(String) + Send + 'static,
    ) -> Result<Self, String> {
        let mut child = command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|error| {
                format!(
                    "{}{error}",
                    locale::text([
                        "Could not start Core ML tracking: ",
                        "无法启动 Core ML 追踪：",
                        "Core ML トラッキングを起動できません：",
                        "No se pudo iniciar el seguimiento Core ML: ",
                        "Impossible de démarrer le suivi Core ML : ",
                    ])
                )
            })?;
        let stdout = child.stdout.take().expect("stdout was piped");
        let stop = Arc::new(AtomicBool::new(false));
        let cancelled = Arc::clone(&stop);
        let worker = thread::spawn(move || {
            let (send, receive) = mpsc::sync_channel::<Result<Value, String>>(2);
            let reader = thread::spawn(move || {
                let mut input = BufReader::new(stdout);
                loop {
                    let mut line = String::new();
                    match input.by_ref().take(32769).read_line(&mut line) {
                        Ok(0) => break,
                        Ok(_) if line.len() <= 32768 => {
                            let Some(json) = line.strip_prefix(PREFIX) else {
                                continue;
                            };
                            let packet = serde_json::from_str::<Value>(json).map_err(|_| {
                                locale::text([
                                    "Core ML tracking sent invalid data",
                                    "Core ML 追踪输出了无效数据",
                                    "Core ML トラッキングが無効なデータを出力しました",
                                    "El seguimiento Core ML envió datos no válidos",
                                    "Le suivi Core ML a envoyé des données invalides",
                                ])
                                .to_string()
                            });
                            let failed = packet.is_err();
                            if send.send(packet).is_err() || failed {
                                break;
                            }
                        }
                        _ => break,
                    }
                }
            });
            let mut last_frame = Instant::now();
            let mut timeout = startup_timeout;
            let mut error = None;
            while !cancelled.load(Ordering::SeqCst) {
                match receive.recv_timeout(Duration::from_millis(100)) {
                    Ok(Ok(value)) => {
                        if cancelled.load(Ordering::SeqCst) {
                            break;
                        }
                        if let Some(msg) = value.get("error").and_then(Value::as_str) {
                            error = Some(msg.chars().take(512).collect::<String>());
                            break;
                        }
                        if value.get("ready") == Some(&Value::Bool(true)) {
                            last_frame = Instant::now();
                            timeout = frame_timeout;
                            continue;
                        }
                        last_frame = Instant::now();
                        timeout = frame_timeout;
                        on_frame(value);
                    }
                    Ok(Err(message)) => {
                        error = Some(message);
                        break;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if last_frame.elapsed() >= timeout {
                            error = Some(
                                locale::text([
                                    "Core ML tracking timed out waiting for frames",
                                    "Core ML 追踪等待画面超时",
                                    "Core ML トラッキングがフレーム待機でタイムアウトしました",
                                    "El seguimiento Core ML agotó el tiempo de espera",
                                    "Le suivi Core ML a expiré en attendant des images",
                                ])
                                .into(),
                            );
                            break;
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        if !cancelled.load(Ordering::SeqCst) {
                            error = Some(
                                locale::text([
                                    "Core ML tracking process exited unexpectedly",
                                    "Core ML 追踪进程意外退出",
                                    "Core ML トラッキングプロセスが予期せず終了しました",
                                    "El proceso Core ML se cerró inesperadamente",
                                    "Le processus Core ML s’est arrêté de façon inattendue",
                                ])
                                .into(),
                            );
                        }
                        break;
                    }
                }
            }
            let _ = child.kill();
            let _ = child.wait();
            drop(receive);
            let _ = reader.join();
            if let Some(message) = error {
                if !cancelled.load(Ordering::SeqCst) {
                    on_error(message);
                }
            }
        });
        Ok(Self {
            stop,
            worker: Some(worker),
        })
    }
}

impl Drop for Tracker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
