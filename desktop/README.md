# ncnn-image-studio Desktop (Tauri v2)

Standalone native desktop shell for **ncnn-image-studio**, built with **Tauri v2 (Rust)** and reusing the existing `server/ui/` Studio WebUI (zero duplicate frontend).

## Features

- **Auto-managed local Studio server**: automatically connects to `http://127.0.0.1:8787` or spawns `bun run start` from `../server` in the background, and cleans up the child process on window exit.
- **Native GPU telemetry bar**: polls `nvidia-smi` via Rust Tauri IPC (`get_gpu_status`) to show live GPU model, VRAM usage, temperature, and utilization inside the Studio status bar (graceful fallback on non-NVIDIA Vulkan GPUs).
- **One-click Outputs folder**: opens `<repo>/outputs` directly in Windows Explorer / macOS Finder / Linux file manager (`open_outputs_folder`).
- **Built-in 3D Box Stage (`🧊 3D 舞台`)**: full Three.js scene editor with `.glb/.gltf` free 3D model import, DeepSeek natural-language scene builder, and one-click ControlNet Depth / Edit Reference export.

## Prerequisites

- [Rust](https://rustup.rs/) (stable toolchain)
- [Bun](https://bun.sh/) (`>= 1.1`)
- Platform WebView (WebView2 is preinstalled on Windows 10/11)

## Development

```bash
cd desktop
bun install
bun run dev
```

If `server` is not already running on `127.0.0.1:8787`, the Tauri shell spawns it automatically (or start `cd server && bun run start` separately for live logs).

## Build Installer

```bash
cd desktop
bun install
bun run build
```

Output installers are written to `desktop/src-tauri/target/release/bundle/`.
