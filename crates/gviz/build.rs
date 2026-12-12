//! Build script generating platform application icons from `pviz.jpg`:
//! - Windows: multi-resolution PNG-in-ICO embedded directly into `g-viz.exe`
//!   via `winresource` (Explorer, Taskbar, Alt-Tab, shortcuts).
//! - macOS: multi-resolution `.icns` and `Info.plist` embedded into `g-viz`
//!   (`__TEXT,__info_plist`) plus a ready-to-launch `target/<profile>/g-viz.app`
//!   bundle so launching from Finder opens the GUI app directly without a
//!   Terminal window (runtime Dock/window icon is also set via SDL3).
//! - Linux / other Unix: 256×256 PNG written to `OUT_DIR/g-viz.png` and copied
//!   next to the binary in `target/<profile>/g-viz.png` alongside a ready-to-use
//!   `target/<profile>/g-viz.desktop` launcher (runtime X11/Wayland window icon
//!   is also set via SDL3).

use std::env;
use std::fs::{self, File};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};

use image::imageops::FilterType;
use image::{DynamicImage, ImageFormat};

const ICON_SRC: &str = "../gviz-viz/assets/pviz.jpg";

fn main() {
    println!("cargo:rerun-if-changed={ICON_SRC}");
    println!("cargo:rerun-if-changed=build.rs");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let icon_path = manifest_dir.join(ICON_SRC);
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let profile_dir = find_profile_dir(&out_dir);

    let img = image::open(&icon_path)
        .unwrap_or_else(|e| panic!("failed to load icon source {}: {e}", icon_path.display()));
    // Center-crop to a square so icons never stretch or distort.
    let square = crop_square(&img);

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    match target_os.as_str() {
        "windows" => {
            let ico_path = out_dir.join("g-viz.ico");
            write_ico(&square, &ico_path, &[16, 32, 48, 64, 128, 256])
                .expect("failed to write g-viz.ico");
            embed_windows_icon(&ico_path);
        }
        "macos" => {
            let icns_path = out_dir.join("g-viz.icns");
            write_icns(&square, &icns_path).expect("failed to write g-viz.icns");
            let version = env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.0.0".to_string());
            let plist_contents = render_info_plist(&version);
            let plist_path = out_dir.join("Info.plist");
            fs::write(&plist_path, &plist_contents).expect("failed to write Info.plist");

            // Embed Info.plist in the `g-viz` Mach-O binary so even CLI launches
            // carry bundle metadata and macOS TCC audio/mic usage descriptions.
            println!(
                "cargo:rustc-link-arg-bin=g-viz=-Wl,-sectcreate,__TEXT,__info_plist,{}",
                plist_path.display()
            );

            if let Some(dir) = profile_dir {
                let _ = fs::copy(&icns_path, dir.join("g-viz.icns"));
                let _ = write_macos_app_bundle(&dir, &icns_path, &plist_contents);
            }
        }
        _ => {
            let png_path = out_dir.join("g-viz.png");
            write_png(&square, &png_path, 256).expect("failed to write g-viz.png");
            if let Some(dir) = profile_dir {
                let dest_png = dir.join("g-viz.png");
                if fs::copy(&png_path, &dest_png).is_ok() {
                    let _ = write_desktop_entry(&dir, &dest_png);
                }
            }
        }
    }
}

/// Resolve `target/<profile>` (or `target/<triple>/<profile>`) from Cargo's
/// `OUT_DIR` across both legacy (`.../<profile>/build/<crate>-<hash>/out`) and
/// modern (`.../<profile>/build/<crate>/<hash>/out`) Cargo layouts.
fn find_profile_dir(out_dir: &Path) -> Option<PathBuf> {
    out_dir
        .ancestors()
        .find(|p| p.file_name().and_then(|n| n.to_str()) == Some("build"))
        .and_then(Path::parent)
        .map(Path::to_path_buf)
}

fn render_info_plist(version: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>g-viz</string>
    <key>CFBundleExecutable</key>
    <string>g-viz</string>
    <key>CFBundleIconFile</key>
    <string>g-viz.icns</string>
    <key>CFBundleIdentifier</key>
    <string>org.pviz.g-viz</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>g-viz</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>{version}</string>
    <key>CFBundleVersion</key>
    <string>{version}</string>
    <key>LSMinimumSystemVersion</key>
    <string>12.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSSupportsAutomaticGraphicsSwitching</key>
    <true/>
    <key>NSAudioCaptureUsageDescription</key>
    <string>g-viz captures system audio to drive real-time visualizations.</string>
    <key>NSMicrophoneUsageDescription</key>
    <string>g-viz captures microphone input to drive real-time visualizations.</string>
</dict>
</plist>
"#
    )
}

/// Create a ready-to-launch `target/<profile>/g-viz.app` bundle next to the
/// binary so double-clicking in Finder launches the GUI without opening a
/// Terminal window (matching Windows `windows_subsystem` and Linux `.desktop`).
fn write_macos_app_bundle(
    profile_dir: &Path,
    icns_path: &Path,
    plist_contents: &str,
) -> std::io::Result<()> {
    let contents_dir = profile_dir.join("g-viz.app").join("Contents");
    let macos_dir = contents_dir.join("MacOS");
    let frameworks_dir = contents_dir.join("Frameworks");
    let resources_dir = contents_dir.join("Resources");

    fs::create_dir_all(&macos_dir)?;
    fs::create_dir_all(&frameworks_dir)?;
    fs::create_dir_all(&resources_dir)?;

    fs::write(contents_dir.join("Info.plist"), plist_contents)?;
    fs::copy(icns_path, resources_dir.join("g-viz.icns"))?;

    #[cfg(unix)]
    {
        replace_symlink(Path::new("../../../g-viz"), &macos_dir.join("g-viz"))?;
        replace_symlink(
            Path::new("../../../libSDL3.0.dylib"),
            &frameworks_dir.join("libSDL3.0.dylib"),
        )?;
    }

    Ok(())
}

#[cfg(unix)]
fn replace_symlink(target: &Path, link_path: &Path) -> std::io::Result<()> {
    if link_path.symlink_metadata().is_ok() {
        fs::remove_file(link_path)?;
    }
    std::os::unix::fs::symlink(target, link_path)
}

fn write_desktop_entry(profile_dir: &Path, icon_path: &Path) -> std::io::Result<()> {
    let bin_path = profile_dir.join("g-viz");
    let contents = format!(
        "[Desktop Entry]\n\
         Type=Application\n\
         Name=g-viz\n\
         Comment=GPU-accelerated audio visualizer (p-viz ecosystem)\n\
         Exec={}\n\
         Icon={}\n\
         Terminal=false\n\
         Categories=AudioVideo;Audio;Music;\n\
         StartupWMClass=g-viz\n",
        bin_path.display(),
        icon_path.display(),
    );
    fs::write(profile_dir.join("g-viz.desktop"), contents)
}

fn crop_square(img: &DynamicImage) -> DynamicImage {
    let w = img.width();
    let h = img.height();
    let side = w.min(h);
    let x = (w - side) / 2;
    let y = (h - side) / 2;
    img.crop_imm(x, y, side, side)
}

fn encode_resized_png(img: &DynamicImage, size: u32) -> Result<Vec<u8>, image::ImageError> {
    let resized = img.resize_exact(size, size, FilterType::Lanczos3);
    let mut buf = Cursor::new(Vec::new());
    resized.write_to(&mut buf, ImageFormat::Png)?;
    Ok(buf.into_inner())
}

fn write_png(img: &DynamicImage, path: &Path, size: u32) -> std::io::Result<()> {
    let bytes = encode_resized_png(img, size).map_err(std::io::Error::other)?;
    fs::write(path, bytes)
}

/// Write a standard Windows ICO container with PNG-compressed RGBA frames
/// (supported on Windows Vista and later for all icon sizes up to 256×256).
fn write_ico(img: &DynamicImage, path: &Path, sizes: &[u32]) -> std::io::Result<()> {
    let mut frames = Vec::with_capacity(sizes.len());
    for &sz in sizes {
        let png = encode_resized_png(img, sz).map_err(std::io::Error::other)?;
        frames.push((sz, png));
    }

    let count = frames.len() as u16;
    let mut file = File::create(path)?;
    // ICONDIR header: reserved (0), type (1 = ICO), count
    file.write_all(&0u16.to_le_bytes())?;
    file.write_all(&1u16.to_le_bytes())?;
    file.write_all(&count.to_le_bytes())?;

    let mut offset: u32 = 6 + (frames.len() as u32) * 16;
    for &(sz, ref png) in &frames {
        let dim = if sz >= 256 { 0u8 } else { sz as u8 };
        file.write_all(&[
            dim, dim, // width, height (0 encodes 256)
            0,   // color count (0 for >= 8bpp)
            0,   // reserved
        ])?;
        file.write_all(&1u16.to_le_bytes())?; // color planes
        file.write_all(&32u16.to_le_bytes())?; // bits per pixel
        file.write_all(&(png.len() as u32).to_le_bytes())?;
        file.write_all(&offset.to_le_bytes())?;
        offset = offset
            .checked_add(png.len() as u32)
            .expect("ICO size overflow");
    }

    for (_, png) in &frames {
        file.write_all(png)?;
    }
    Ok(())
}

/// Write a standard macOS `.icns` container with PNG icon chunks
/// (`ic07` = 128×128, `ic08` = 256×256, `ic09` = 512×512).
fn write_icns(img: &DynamicImage, path: &Path) -> std::io::Result<()> {
    const CHUNKS: [([u8; 4], u32); 3] = [(*b"ic07", 128), (*b"ic08", 256), (*b"ic09", 512)];
    let mut payload = Vec::new();
    for (tag, sz) in CHUNKS {
        let png = encode_resized_png(img, sz).map_err(std::io::Error::other)?;
        let chunk_len = (8 + png.len()) as u32;
        payload.extend_from_slice(&tag);
        payload.extend_from_slice(&chunk_len.to_be_bytes());
        payload.extend_from_slice(&png);
    }

    let total_len = (8 + payload.len()) as u32;
    let mut file = File::create(path)?;
    file.write_all(b"icns")?;
    file.write_all(&total_len.to_be_bytes())?;
    file.write_all(&payload)?;
    Ok(())
}

#[cfg(target_os = "windows")]
fn embed_windows_icon(ico_path: &Path) {
    let mut res = winresource::WindowsResource::new();
    res.set_icon(ico_path.to_str().expect("UTF-8 icon path"));
    res.compile()
        .expect("failed to compile Windows icon resource");
}

#[cfg(not(target_os = "windows"))]
fn embed_windows_icon(_ico_path: &Path) {
    // Cross-compiling to Windows from a non-Windows host requires a Windows RC toolchain;
    // native Windows builds embed the generated ICO via `winresource`.
}
