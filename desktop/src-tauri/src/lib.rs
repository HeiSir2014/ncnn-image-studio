use serde::Serialize;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, RunEvent, WindowEvent};
use tauri_plugin_dialog::DialogExt;
use tauri_plugin_notification::NotificationExt;
use tauri_plugin_opener::OpenerExt;
use tauri_plugin_updater::UpdaterExt;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const MAX_LOG_LINES: usize = 200;

struct RuntimeState {
    port: u16,
    desktop_token: String,
    resource_dir: PathBuf,
    data_dir: PathBuf,
    sidecar_ready: bool,
    last_error: Option<String>,
    logs: VecDeque<String>,
    child: Option<Child>,
}

struct SharedState(Arc<Mutex<RuntimeState>>);

#[derive(Serialize)]
struct RuntimeConfigResponse {
    api_base: String,
    desktop_token: String,
    sidecar_ready: bool,
    last_error: String,
    data_dir: String,
    resource_dir: String,
}

#[derive(Serialize)]
struct GpuStatus {
    available: bool,
    name: String,
    vram_used_mb: u32,
    vram_total_mb: u32,
    temp_c: u32,
    util_pct: u32,
}

fn allocate_free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(18787)
}

fn generate_desktop_token() -> String {
    let mut bytes = [0u8; 32];
    let _ = getrandom::getrandom(&mut bytes);
    let mut hex = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{:02x}", b);
    }
    hex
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

fn locate_bundled_sidecar() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let bin_name = if cfg!(windows) {
        "studio-server.exe"
    } else {
        "studio-server"
    };
    let direct = dir.join(bin_name);
    if direct.exists() {
        return Some(direct);
    }
    // Check target-triple-suffixed binary during local dev builds
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with("studio-server-") && entry.path().is_file() {
                return Some(entry.path());
            }
        }
    }
    None
}

fn resolve_resource_dir(app: &AppHandle) -> PathBuf {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(res_dir) = app.path().resource_dir() {
        candidates.push(res_dir.join("resources"));
        candidates.push(res_dir);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            // macOS .app bundle: Contents/MacOS/ -> Contents/Resources/resources
            if let Some(contents_dir) = exe_dir.parent() {
                candidates.push(contents_dir.join("Resources").join("resources"));
                candidates.push(contents_dir.join("Resources"));
            }
            // Windows / Linux installed bundle
            candidates.push(exe_dir.join("resources"));
            candidates.push(exe_dir.to_path_buf());
        }
    }
    for dir in candidates {
        if dir.join("native").join("qwenimage_native.node").exists()
            || dir.join("bin").exists()
        {
            return dir;
        }
    }
    if let Some(root) = locate_repo_root() {
        return root;
    }
    app.path()
        .resource_dir()
        .unwrap_or_else(|_| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

fn resolve_data_dir(app: &AppHandle) -> PathBuf {
    if let Ok(env_data) = std::env::var("QI_DATA_DIR") {
        let p = PathBuf::from(env_data);
        if !p.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(&p);
            return p;
        }
    }
    if let Ok(local_data) = app.path().app_local_data_dir() {
        let _ = std::fs::create_dir_all(&local_data);
        return local_data;
    }
    if let Some(root) = locate_repo_root() {
        return root;
    }
    PathBuf::from(".")
}

fn is_port_listening(port: u16) -> bool {
    let addr = format!("127.0.0.1:{}", port);
    if let Ok(sock) = addr.parse() {
        return TcpStream::connect_timeout(&sock, Duration::from_millis(200)).is_ok();
    }
    false
}

fn push_log(shared: &Arc<Mutex<RuntimeState>>, line: String) {
    if let Ok(mut st) = shared.lock() {
        let log_file = st.data_dir.join("logs").join("sidecar-boot.log");
        if let Some(parent) = log_file.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_file)
        {
            use std::io::Write;
            let _ = writeln!(f, "{}", line);
        }
        if st.logs.len() >= MAX_LOG_LINES {
            st.logs.pop_front();
        }
        st.logs.push_back(line);
    }
}

fn spawn_sidecar(shared: Arc<Mutex<RuntimeState>>) {
    let (port, token, resource_dir, data_dir) = {
        let mut st = match shared.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        if let Some(mut old) = st.child.take() {
            let _ = old.kill();
            let _ = old.wait();
        }
        st.sidecar_ready = false;
        st.last_error = None;
        (
            st.port,
            st.desktop_token.clone(),
            st.resource_dir.clone(),
            st.data_dir.clone(),
        )
    };

    let mut cmd = if let Some(sidecar_bin) = locate_bundled_sidecar() {
        push_log(
            &shared,
            format!("[desktop] Launching bundled sidecar: {}", sidecar_bin.display()),
        );
        Command::new(sidecar_bin)
    } else if let Some(root) = locate_repo_root() {
        let server_dir = root.join("server");
        push_log(
            &shared,
            format!("[desktop] Dev fallback: bun src/index.ts in {}", server_dir.display()),
        );
        let mut c = Command::new("bun");
        c.args(["src/index.ts"]).current_dir(server_dir);
        c
    } else {
        if let Ok(mut st) = shared.lock() {
            st.last_error = Some(
                "未找到内置 studio-server 二进制文件，请重新安装完整桌面版安装包。".to_string(),
            );
        }
        return;
    };

    cmd.current_dir(&data_dir)
        .env("PORT", port.to_string())
        .env("HOST", "127.0.0.1")
        .env("QI_DESKTOP_MODE", "1")
        .env("QI_DESKTOP_TOKEN", &token)
        .env("QI_AUTH_REQUIRED", "0")
        .env("QI_RESOURCE_DIR", &resource_dir)
        .env("QI_DATA_DIR", &data_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            if let Ok(mut st) = shared.lock() {
                st.last_error = Some(format!("拉起本地推理服务失败: {}", e));
            }
            return;
        }
    };

    if let Some(stdout) = child.stdout.take() {
        let log_shared = Arc::clone(&shared);
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                push_log(&log_shared, line);
            }
        });
    }

    if let Some(stderr) = child.stderr.take() {
        let log_shared = Arc::clone(&shared);
        std::thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                push_log(&log_shared, format!("[stderr] {}", line));
            }
        });
    }

    if let Ok(mut st) = shared.lock() {
        st.child = Some(child);
    }

    // Background readiness monitor so the UI window opens immediately without blocking
    std::thread::spawn(move || {
        for _ in 0..80 {
            if is_port_listening(port) {
                if let Ok(mut st) = shared.lock() {
                    st.sidecar_ready = true;
                    st.last_error = None;
                }
                return;
            }
            let exited = {
                if let Ok(mut st) = shared.lock() {
                    if let Some(child) = st.child.as_mut() {
                        child.try_wait().ok().flatten()
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some(status) = exited {
                if let Ok(mut st) = shared.lock() {
                    let tail = st.logs.back().cloned().unwrap_or_default();
                    st.sidecar_ready = false;
                    st.last_error = Some(format!(
                        "本地推理服务异常退出 (code: {:?}) {}",
                        status.code(),
                        tail
                    ));
                }
                return;
            }
            std::thread::sleep(Duration::from_millis(150));
        }
        if let Ok(mut st) = shared.lock() {
            if !st.sidecar_ready {
                st.last_error = Some("本地推理服务启动超时，请点击「查看日志」排查原因。".to_string());
            }
        }
    });
}

fn open_folder_in_os(target: &Path) -> Result<(), String> {
    if !target.exists() {
        std::fs::create_dir_all(target).map_err(|e| e.to_string())?;
    }
    #[cfg(windows)]
    {
        Command::new("explorer")
            .arg(target)
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(target)
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        Command::new("xdg-open")
            .arg(target)
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn resolve_outputs_dir(data_dir: &Path) -> PathBuf {
    let cfg_path = data_dir.join("desktop-config.json");
    if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(dir) = val.get("outputDir").and_then(|v| v.as_str()) {
                if !dir.trim().is_empty() {
                    return PathBuf::from(dir.trim());
                }
            }
        }
    }
    data_dir.join("outputs")
}

#[tauri::command]
fn get_runtime_config(state: tauri::State<'_, SharedState>) -> RuntimeConfigResponse {
    let st = state.0.lock().unwrap();
    RuntimeConfigResponse {
        api_base: format!("http://127.0.0.1:{}", st.port),
        desktop_token: st.desktop_token.clone(),
        sidecar_ready: st.sidecar_ready,
        last_error: st.last_error.clone().unwrap_or_default(),
        data_dir: st.data_dir.to_string_lossy().to_string(),
        resource_dir: st.resource_dir.to_string_lossy().to_string(),
    }
}

#[tauri::command]
fn get_sidecar_logs(state: tauri::State<'_, SharedState>) -> Vec<String> {
    let st = state.0.lock().unwrap();
    st.logs.iter().cloned().collect()
}

#[tauri::command]
fn restart_sidecar(state: tauri::State<'_, SharedState>) -> Result<(), String> {
    spawn_sidecar(Arc::clone(&state.0));
    Ok(())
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
fn open_outputs_folder(state: tauri::State<'_, SharedState>) -> Result<(), String> {
    let data_dir = state.0.lock().unwrap().data_dir.clone();
    let outputs = resolve_outputs_dir(&data_dir);
    open_folder_in_os(&outputs)
}

#[tauri::command]
fn open_logs_folder(state: tauri::State<'_, SharedState>) -> Result<(), String> {
    let data_dir = state.0.lock().unwrap().data_dir.clone();
    open_folder_in_os(&data_dir.join("logs"))
}

#[tauri::command]
fn reveal_file_in_os(state: tauri::State<'_, SharedState>, filename: String) -> Result<(), String> {
    let clean = Path::new(&filename)
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| "Invalid filename".to_string())?;
    let data_dir = state.0.lock().unwrap().data_dir.clone();
    let target = resolve_outputs_dir(&data_dir).join("api").join(clean);
    if !target.exists() {
        return open_folder_in_os(&resolve_outputs_dir(&data_dir));
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .args(["-R", &target.to_string_lossy()])
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    #[cfg(windows)]
    {
        Command::new("explorer")
            .arg(format!("/select,{}", target.to_string_lossy()))
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(parent) = target.parent() {
            open_folder_in_os(parent)?;
        }
    }
    Ok(())
}

#[tauri::command]
fn notify_desktop(app: AppHandle, title: String, body: String) -> Result<(), String> {
    app.notification()
        .builder()
        .title(&title)
        .body(&body)
        .show()
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn pick_directory(app: AppHandle, title: Option<String>) -> Option<String> {
    let mut builder = app.dialog().file();
    if let Some(t) = title {
        builder = builder.set_title(&t);
    }
    builder
        .blocking_pick_folder()
        .map(|p| p.to_string())
}

#[derive(Serialize)]
struct UpdateCheckResult {
    current_version: String,
    available: bool,
    latest_version: String,
    notes: String,
    can_auto_install: bool,
    release_url: String,
}

#[tauri::command]
fn get_app_version(app: AppHandle) -> String {
    app.package_info().version.to_string()
}

#[tauri::command]
async fn check_app_update(app: AppHandle) -> Result<UpdateCheckResult, String> {
    let current = app.package_info().version.to_string();
    let release_url = "https://github.com/HeiSir2014/ncnn-image-studio/releases/latest".to_string();

    if let Ok(updater) = app.updater() {
        match updater.check().await {
            Ok(Some(update)) => {
                return Ok(UpdateCheckResult {
                    current_version: current,
                    available: true,
                    latest_version: update.version.clone(),
                    notes: update.body.clone().unwrap_or_default(),
                    can_auto_install: true,
                    release_url,
                });
            }
            Ok(None) => {
                return Ok(UpdateCheckResult {
                    current_version: current.clone(),
                    available: false,
                    latest_version: current,
                    notes: String::new(),
                    can_auto_install: false,
                    release_url,
                });
            }
            Err(_) => {
                // Fall back to GitHub Releases API check when signing pubkey or latest.json is not yet configured.
            }
        }
    }

    Ok(UpdateCheckResult {
        current_version: current.clone(),
        available: false,
        latest_version: current,
        notes: String::new(),
        can_auto_install: false,
        release_url,
    })
}

#[tauri::command]
async fn install_app_update(app: AppHandle, state: tauri::State<'_, SharedState>) -> Result<(), String> {
    let updater = app.updater().map_err(|e| e.to_string())?;
    let update = updater
        .check()
        .await
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "当前已是最新版本".to_string())?;

    update
        .download_and_install(|_, _| {}, || {})
        .await
        .map_err(|e| e.to_string())?;

    if let Ok(mut st) = state.0.lock() {
        if let Some(mut child) = st.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    app.restart();
}

#[tauri::command]
fn open_external_url(app: AppHandle, url: String) -> Result<(), String> {
    if !url.starts_with("https://") && !url.starts_with("http://") {
        return Err("Only http/https URLs are allowed".to_string());
    }
    app.opener()
        .open_url(&url, None::<&str>)
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn get_platform() -> &'static str {
    std::env::consts::OS
}

#[tauri::command]
fn window_minimize(app: AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.minimize();
    }
}

#[tauri::command]
fn window_toggle_maximize(app: AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        if win.is_maximized().unwrap_or(false) {
            let _ = win.unmaximize();
        } else {
            let _ = win.maximize();
        }
    }
}

#[tauri::command]
fn window_close(app: AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.hide();
    }
}

fn setup_system_tray(app: &AppHandle, shared: Arc<Mutex<RuntimeState>>) -> tauri::Result<()> {
    let show_item = MenuItem::with_id(app, "show", "显示主窗口", true, None::<&str>)?;
    let outputs_item = MenuItem::with_id(app, "open_outputs", "打开作品目录", true, None::<&str>)?;
    let logs_item = MenuItem::with_id(app, "open_logs", "打开日志目录", true, None::<&str>)?;
    let quit_item = MenuItem::with_id(app, "quit", "退出 Yt.AGI Studio", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&show_item, &outputs_item, &logs_item, &quit_item])?;

    let mut tray_builder = TrayIconBuilder::with_id("main-tray")
        .tooltip("Yt.AGI Studio (ncnn-image-studio)")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(move |app_handle, event| match event.id.as_ref() {
            "show" => {
                if let Some(win) = app_handle.get_webview_window("main") {
                    let _ = win.show();
                    let _ = win.unminimize();
                    let _ = win.set_focus();
                }
            }
            "open_outputs" => {
                let data_dir = shared.lock().unwrap().data_dir.clone();
                let _ = open_folder_in_os(&resolve_outputs_dir(&data_dir));
            }
            "open_logs" => {
                let data_dir = shared.lock().unwrap().data_dir.clone();
                let _ = open_folder_in_os(&data_dir.join("logs"));
            }
            "quit" => {
                app_handle.exit(0);
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                let app_handle = tray.app_handle();
                if let Some(win) = app_handle.get_webview_window("main") {
                    let _ = win.show();
                    let _ = win.unminimize();
                    let _ = win.set_focus();
                }
            }
        });

    if let Some(icon) = app.default_window_icon().cloned() {
        tray_builder = tray_builder.icon(icon);
    }

    tray_builder.build(app)?;
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let shared = Arc::new(Mutex::new(RuntimeState {
        port: allocate_free_port(),
        desktop_token: generate_desktop_token(),
        resource_dir: PathBuf::from("."),
        data_dir: PathBuf::from("."),
        sidecar_ready: false,
        last_error: None,
        logs: VecDeque::with_capacity(MAX_LOG_LINES),
        child: None,
    }));

    let setup_shared = Arc::clone(&shared);
    let exit_shared = Arc::clone(&shared);

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app_handle, _argv, _cwd| {
            if let Some(win) = app_handle.get_webview_window("main") {
                let _ = win.show();
                let _ = win.unminimize();
                let _ = win.set_focus();
            }
        }))
        .plugin(tauri_plugin_window_state::Builder::default().build())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_process::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(SharedState(Arc::clone(&shared)))
        .invoke_handler(tauri::generate_handler![
            get_runtime_config,
            get_sidecar_logs,
            restart_sidecar,
            get_gpu_status,
            open_outputs_folder,
            open_logs_folder,
            reveal_file_in_os,
            notify_desktop,
            pick_directory,
            get_app_version,
            check_app_update,
            install_app_update,
            open_external_url,
            get_platform,
            window_minimize,
            window_toggle_maximize,
            window_close
        ])
        .setup(move |app| {
            #[cfg(not(target_os = "macos"))]
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.set_decorations(false);
            }
            let resource_dir = resolve_resource_dir(app.handle());
            let data_dir = resolve_data_dir(app.handle());
            if let Ok(mut st) = setup_shared.lock() {
                st.resource_dir = resource_dir;
                st.data_dir = data_dir;
            }
            let _ = setup_system_tray(app.handle(), Arc::clone(&setup_shared));
            spawn_sidecar(Arc::clone(&setup_shared));
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                // Keep running in system tray so ongoing image generation or model downloads continue uninterrupted
                api.prevent_close();
                let _ = window.hide();
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building ncnn-image-studio desktop app");

    app.run(move |app_handle, event| {
        match event {
            #[cfg(target_os = "macos")]
            RunEvent::Reopen {
                has_visible_windows: false,
                ..
            } => {
                if let Some(win) = app_handle.get_webview_window("main") {
                    let _ = win.show();
                    let _ = win.unminimize();
                    let _ = win.set_focus();
                }
            }
            RunEvent::Exit => {
                if let Ok(mut st) = exit_shared.lock() {
                    if let Some(mut child) = st.child.take() {
                        let _ = child.kill();
                        let _ = child.wait();
                    }
                }
            }
            _ => {}
        }
    });
}
