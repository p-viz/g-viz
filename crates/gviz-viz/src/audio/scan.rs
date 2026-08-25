use std::ffi::OsStr;
use std::path::Path;
use std::time::Duration;

use crate::audio::AudioEngine;
use crate::audio::AudioFormat;
use crate::engine::state::EngineState;

pub const DEFAULT_MUSIC_FOLDER: &str = "music";

/// Scan a directory for supported audio files.
pub fn scan_audio_files(dir: &Path, recursive: bool) -> Vec<String> {
    const SUPPORTED: &[&str] = &[
        "mp3", "flac", "wav", "ogg", "m4a", "mp4", "aac", "mod", "xm", "s3m", "it", "sid",
    ];
    let mut files = Vec::new();

    let entries: Vec<_> = match std::fs::read_dir(dir) {
        Ok(rd) => rd.filter_map(|e| e.ok()).collect(),
        Err(e) => {
            tracing::warn!("Error reading directory {}: {}", dir.display(), e);
            return files;
        }
    };

    for entry in &entries {
        let path = entry.path();
        if path.is_dir() && recursive {
            let sub_files = scan_audio_files(&path, true);
            files.extend(sub_files);
        } else if path.is_file() {
            let ext = path
                .extension()
                .and_then(OsStr::to_str)
                .map(|s| s.to_lowercase())
                .unwrap_or_default();
            if SUPPORTED.contains(&ext.as_str()) {
                files.push(path.to_string_lossy().to_string());
            }
        }
    }

    files.sort_by_key(|a| a.to_lowercase());
    files
}

/// Check for a default `music/` folder and attempt to load audio from it.
/// Returns `true` if a playlist was successfully loaded, `false` otherwise.
pub fn load_default_music(state: &mut EngineState, audio: &mut AudioEngine) -> bool {
    let music_path = std::path::PathBuf::from(DEFAULT_MUSIC_FOLDER);
    if !music_path.is_dir() {
        return false;
    }
    let files = scan_audio_files(&music_path, true);
    if files.is_empty() {
        tracing::info!(
            "Default music folder '{}' found but contains no supported audio files",
            DEFAULT_MUSIC_FOLDER
        );
        return false;
    }
    state.set_playlist(files);
    let first = state.playlist.playlist[0].clone();
    state.playlist.current_file = Some(first.clone());
    match audio.load(&first) {
        Ok(format) => {
            state.playlist.track_duration = duration_from_format(&format);
            state.playlist.track_format = Some(format);
            state.playlist.track_meta = audio.get_track_meta();
            state.transition(crate::engine::state::AppState::Playing);
            if let Err(e) = audio.play() {
                tracing::error!("Failed to start playback: {}", e);
            }
            tracing::info!(
                "Loaded {} file(s) from default music folder",
                state.playlist.playlist.len()
            );
            true
        }
        Err(e) => {
            tracing::error!(
                "Failed to load first track from default music folder: {}",
                e
            );
            false
        }
    }
}

/// Parse a .m3u playlist file, returning a list of absolute file paths.
///
/// - One path per line
/// - Lines starting with `#` are skipped (comments, EXTINF, etc.)
/// - Blank lines are skipped
/// - Relative paths are resolved against the .m3u file's parent directory
/// - URL entries (http://, https://) are skipped with a warning
pub fn parse_m3u(path: &Path) -> Vec<String> {
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!("Error reading playlist {}: {}", path.display(), e);
            return Vec::new();
        }
    };

    let parent = path.parent().unwrap_or(Path::new("."));
    let parent_canon_opt = std::fs::canonicalize(parent).ok();
    const SUPPORTED: &[&str] = &[
        "mp3", "flac", "wav", "ogg", "m4a", "mp4", "aac", "mod", "xm", "s3m", "it", "sid",
    ];
    let mut files = Vec::new();

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            tracing::warn!("Skipping URL entry in playlist: {}", trimmed);
            continue;
        }

        let resolved = if Path::new(trimmed).is_absolute() {
            Path::new(trimmed).to_path_buf()
        } else {
            parent.join(trimmed)
        };

        let resolved_canon = match std::fs::canonicalize(&resolved) {
            Ok(p) => p,
            Err(_) => {
                tracing::warn!("File not found in playlist: {}", resolved.display());
                continue;
            }
        };

        if let Some(ref pc) = parent_canon_opt
            && !resolved_canon.starts_with(pc)
        {
            tracing::warn!("Skipping playlist entry outside parent dir: {}", trimmed);
            continue;
        }

        let ext = resolved_canon
            .extension()
            .and_then(OsStr::to_str)
            .map(|s| s.to_lowercase())
            .unwrap_or_default();
        if !SUPPORTED.contains(&ext.as_str()) {
            tracing::warn!(
                "Skipping unsupported file type in playlist: {} (ext: {})",
                resolved_canon.display(),
                ext
            );
            continue;
        }

        files.push(resolved_canon.to_string_lossy().to_string());
    }

    files
}

pub fn duration_from_format(format: &AudioFormat) -> Option<Duration> {
    if format.sample_rate > 0 {
        Some(Duration::from_secs_f64(
            format.total_samples as f64 / format.sample_rate as f64,
        ))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    fn temp_playlist_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("t_viz_test_{}", name));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_parse_m3u_confinement_rejects_escape() {
        let dir = temp_playlist_dir("confinement_escape");
        let playlist = dir.join("test.m3u");

        // Create a valid mp3 in the dir so the relative entry resolves
        let valid_mp3 = dir.join("song.mp3");
        fs::write(&valid_mp3, b"fake").unwrap();

        // The escape entry points outside the playlist dir
        fs::write(&playlist, "../../../somewhere/else/secret.mp3\nsong.mp3\n").unwrap();

        let result = parse_m3u(&playlist);
        // The escape entry is rejected; the valid entry is kept
        assert_eq!(result.len(), 1, "only the valid entry should be included");
        assert!(
            result[0].contains("song.mp3"),
            "the valid entry should be song.mp3"
        );

        // Cleanup
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_parse_m3u_canonicalizes_absolute() {
        let dir = temp_playlist_dir("canonicalize_absolute");
        let playlist = dir.join("test.m3u");

        // Create a dummy mp3 so we can reference it by absolute path
        let dummy = dir.join("track.mp3");
        fs::write(&dummy, b"fake").unwrap();
        let abs_path = dummy.to_string_lossy().to_string();
        fs::write(&playlist, format!("{}\n", abs_path)).unwrap();

        let result = parse_m3u(&playlist);
        assert_eq!(result.len(), 1, "the absolute entry should be found");
        assert!(
            !result[0].contains(".."),
            "canonicalized path should not contain '..': {}",
            result[0]
        );
        assert!(
            result[0].contains("t_viz_test_"),
            "should contain the temp dir name: {}",
            result[0]
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
