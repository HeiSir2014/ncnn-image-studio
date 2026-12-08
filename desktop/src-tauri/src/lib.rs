use serde::Serialize;
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;
use tauri::{Manager, RunEvent};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

struct ServerGuard(Mutex<Option<Child>>);

#[derive(Serialize)]
struct GpuStatus {
    available: bool,
    name: String,
    vram_used_mb: u32,
    vram_total_mb: u32,
    temp_c: u32,
    util_pct: u32,
}

fn locate_repo_root() -> Option<PathBuf> {
    if let Ok(env_root) = std::env::var("NCNN_STUDIO_ROOT") {
        let p = PathBuf::from(env_root);
        if p.join("server").join("src").join("index.ts").exists() {
            return Some(p);
        }
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.to_path_buf());
        }
    }

    for start in candidates {
        let mut cur = Some(start.as_path());
        while let Some(dir) = cur {
            if dir.join("server").join("src").join("index.ts").exists() {
                return Some(dir.to_path_buf());
            }
            cur = dir.parent();
        }
    }
    None
}

fn is_server_listening() -> bool {
    TcpStream::connect_timeout(
        &"127.0.0.1:8787".parse().unwrap(),
        Duration::from_millis(250),
    )
    .is_ok()
}

fn spawn_local_server() -> Option<Child> {
    if is_server_listening() {
        return None;
    }
    let root = locate_repo_root()?;
    let server_dir = root.join("server");
    if !server_dir.exists() {
        return None;
    }

    let mut cmd = Command::new("bun");
    cmd.args(["src/index.ts"])
        .current_dir(&server_dir)
        .env("QI_DESKTOP_MODE", "1")
        .env("QI_AUTH_REQUIRED", "0")
        .env("HOST", "127.0.0.1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd.spawn().ok()?;
    for _ in 0..35 {
        if is_server_listening() {
            break;
        }
        if let Ok(Some(_)) = child.try_wait() {
            return None;
        }
        std::thread::sleep(Duration::from_millis(150));
    }
    Some(child)
}

#[tauri::command]
fn get_gpu_status() -> GpuStatus {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,memory.used,memory.total,temperature.gpu,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]);

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    if let Ok(output) = cmd.output() {
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            if let Some(first_line) = stdout.lines().next() {
                let parts: Vec<&str> = first_line.split(',').map(|s| s.trim()).collect();
                if parts.len() >= 5 {
                    return GpuStatus {
                        available: true,
                        name: parts[0].to_string(),
                        vram_used_mb: parts[1].parse().unwrap_or(0),
                        vram_total_mb: parts[2].parse().unwrap_or(0),
                        temp_c: parts[3].parse().unwrap_or(0),
                        util_pct: parts[4].parse().unwrap_or(0),
                    };
                }
            }
        }
    }

    GpuStatus {
        available: false,
        name: "Vulkan GPU".to_string(),
        vram_used_mb: 0,
        vram_total_mb: 0,
        temp_c: 0,
        util_pct: 0,
    }
}

#[tauri::command]
fn open_outputs_folder() -> Result<(), String> {
    let root = locate_repo_root().ok_or_else(|| "Cannot locate studio workspace root".to_string())?;
    let outputs = root.join("outputs");
    if !outputs.exists() {
        std::fs::create_dir_all(&outputs).map_err(|e| e.to_string())?;
    }

    #[cfg(windows)]
    {
        Command::new("explorer")
            .arg(&outputs)
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(&outputs)
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        Command::new("xdg-open")
            .arg(&outputs)
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .manage(ServerGuard(Mutex::new(None)))
        .invoke_handler(tauri::generate_handler![
            get_gpu_status,
            open_outputs_folder
        ])
        .setup(|app| {
            let child = spawn_local_server();
            if let Ok(mut guard) = app.state::<ServerGuard>().0.lock() {
                *guard = child;
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building ncnn-image-studio desktop app");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            if let Ok(mut guard) = app_handle.state::<ServerGuard>().0.lock() {
                if let Some(mut child) = guard.take() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
        }
    });
}
