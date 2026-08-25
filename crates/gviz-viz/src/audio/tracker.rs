use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Duration;

use xmrs::core::module::Module;
use xmrs::tracker::format::ModuleFormat;
use xmrsplayer::prelude::*;

use crate::audio::loader::{AudioDecoderBackend, AudioError, AudioFormat, LoadedAudio, TrackMeta};
use crate::audio::seek::SeekError;

/// Pure-Rust audio backend for Amiga MOD and tracker formats (XM, S3M, IT) using `xmrs` and `xmrsplayer`.
pub struct TrackerBackend {
    player: XmrsPlayer<'static>,
    _module: Box<Module>,
}

// Safety: `player` only references `_module`, which is pinned on the heap via `Box`
// and dropped after `player`.
unsafe impl Send for TrackerBackend {}

impl TrackerBackend {
    /// Attempt to load a tracker module from a file path.
    pub fn load_file(path: &str) -> Result<(LoadedAudio, TrackMeta), AudioError> {
        let mut file = File::open(path).map_err(|_| AudioError::NotFound)?;
        let mut data = Vec::new();
        file.read_to_end(&mut data)
            .map_err(|e| AudioError::Format(e.to_string()))?;

        let ext = Path::new(path)
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_lowercase());

        Self::load_bytes(&data, ext.as_deref(), path)
    }

    /// Load a tracker module from raw memory bytes with an optional extension hint.
    pub fn load_bytes(
        data: &[u8],
        ext_hint: Option<&str>,
        source_name: &str,
    ) -> Result<(LoadedAudio, TrackMeta), AudioError> {
        let module = match ext_hint {
            Some("mod") => Module::load_mod(data).or_else(|_| Module::load(data)),
            Some("xm") => Module::load_xm(data).or_else(|_| Module::load(data)),
            Some("s3m") => Module::load_s3m(data).or_else(|_| Module::load(data)),
            Some("it") => Module::load_it(data).or_else(|_| Module::load(data)),
            _ => Module::load(data),
        }
        .map_err(|e| {
            AudioError::UnsupportedFormat(format!("Failed to parse tracker module: {:?}", e))
        })?;

        let codec_name = match module.origin {
            Some(ModuleFormat::Mod) => "MOD".to_string(),
            Some(ModuleFormat::Xm) => "XM".to_string(),
            Some(ModuleFormat::S3m) => "S3M".to_string(),
            Some(ModuleFormat::It) => "IT".to_string(),
            _ => ext_hint
                .map(|e| e.to_uppercase())
                .unwrap_or_else(|| "MOD".to_string()),
        };

        let title = if !module.name.trim().is_empty() {
            module.name.trim().to_string()
        } else {
            Path::new(source_name)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Module")
                .to_string()
        };

        let track_meta = TrackMeta {
            title,
            album: match module.origin {
                Some(ModuleFormat::Mod) => "Amiga ProTracker".to_string(),
                Some(ModuleFormat::Xm) => "FastTracker II".to_string(),
                Some(ModuleFormat::S3m) => "Scream Tracker 3".to_string(),
                Some(ModuleFormat::It) => "Impulse Tracker".to_string(),
                _ => "Tracker Module".to_string(),
            },
            artist: String::new(),
        };

        let sample_rate = 44100u32;
        let channels = 2u16;

        let boxed_module = Box::new(module);
        let module_ref: &'static Module = unsafe { &*(&*boxed_module as *const Module) };
        let mut player = XmrsPlayer::new(module_ref, sample_rate, 0);
        player.set_max_loop_count(1);

        let duration_secs = player.duration_seconds();
        let total_samples = if duration_secs > 0.0 {
            (duration_secs * sample_rate as f64) as u64
        } else {
            0
        };

        let format = AudioFormat {
            sample_rate,
            channels,
            total_samples,
            codec_name,
        };

        let backend = Box::new(TrackerBackend {
            player,
            _module: boxed_module,
        });

        Ok((
            LoadedAudio {
                format,
                backend,
                total_samples,
            },
            track_meta,
        ))
    }
}

impl AudioDecoderBackend for TrackerBackend {
    fn next_chunk(&mut self, max_frames: usize) -> Result<Option<Vec<f32>>, AudioError> {
        let mut samples = Vec::with_capacity(max_frames * 2);
        for _ in 0..max_frames {
            match self.player.sample(true) {
                Some((left, right)) => {
                    samples.push(left as f32 / 32768.0);
                    samples.push(right as f32 / 32768.0);
                }
                None => {
                    if samples.is_empty() {
                        return Ok(None);
                    }
                    break;
                }
            }
        }
        Ok(Some(samples))
    }

    fn seek(&mut self, target: Duration) -> Result<Duration, SeekError> {
        let secs = target.as_secs_f64();
        if self.player.seek_seconds(secs) {
            let actual_secs = self.player.position_seconds();
            Ok(Duration::from_secs_f64(actual_secs))
        } else {
            Err(SeekError::InvalidPosition)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_synthetic_mod() -> Vec<u8> {
        let mut data = vec![0u8; 1084 + 1024 + 4];
        let title = b"Synthetic Amiga MOD";
        data[0..title.len()].copy_from_slice(title);

        // 1st sample header (offset 20..50)
        let sname = b"Test Sample";
        data[20..20 + sname.len()].copy_from_slice(sname);
        data[42] = 0;
        data[43] = 2; // length = 2 words = 4 bytes
        data[45] = 64; // volume = 64

        data[950] = 1; // 1 song position
        data[951] = 127;
        data[952] = 0; // pattern 0

        // Tag: M.K. (ProTracker 4ch)
        data[1080..1084].copy_from_slice(b"M.K.");

        // Pattern 0: row 0 note
        data[1084] = 0x11; // sample 1 high nibble, period 0x1xx
        data[1085] = 0xAC; // period 0xAC -> 428
        data[1086] = 0x00;
        data[1087] = 0x00;

        // Sample PCM data (4 bytes)
        data[2108] = 0;
        data[2109] = 64;
        data[2110] = 0;
        data[2111] = 192;

        data
    }

    #[test]
    fn test_tracker_backend_invalid_data() {
        let dummy = b"not a valid tracker module";
        let result = TrackerBackend::load_bytes(dummy, Some("mod"), "dummy.mod");
        assert!(result.is_err());
    }

    #[test]
    fn test_tracker_backend_synthetic_mod() {
        let mod_data = create_synthetic_mod();
        let result = TrackerBackend::load_bytes(&mod_data, Some("mod"), "test.mod");
        assert!(
            result.is_ok(),
            "Failed to load synthetic MOD: {:?}",
            result.err()
        );

        let (mut loaded, meta) = result.unwrap();
        assert_eq!(meta.title, "Synthetic Amiga MOD");
        assert_eq!(meta.album, "Amiga ProTracker");
        assert_eq!(loaded.format.codec_name, "MOD");
        assert_eq!(loaded.format.channels, 2);
        assert_eq!(loaded.format.sample_rate, 44100);

        // Decode chunks
        let chunk = loaded.backend.next_chunk(1024);
        assert!(chunk.is_ok());
        let samples = chunk.unwrap();
        assert!(samples.is_some());
        let samples_vec = samples.unwrap();
        assert!(!samples_vec.is_empty());
        // Verify stereo pairs
        assert_eq!(samples_vec.len() % 2, 0);

        // Seek test
        let seek_res = loaded.backend.seek(Duration::from_secs(0));
        assert!(seek_res.is_ok());
    }

    #[test]
    fn test_audio_loader_with_synthetic_mod() {
        let mod_data = create_synthetic_mod();
        let dir = std::env::temp_dir().join(format!("t_viz_mod_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("tune.mod");
        std::fs::write(&path, &mod_data).expect("write mod file");

        let loader = crate::audio::AudioLoader::new();
        let res = loader.load(path.to_str().unwrap());
        assert!(
            res.is_ok(),
            "AudioLoader should successfully load .mod file"
        );

        let (loaded, meta) = res.unwrap();
        assert_eq!(meta.title, "Synthetic Amiga MOD");
        assert_eq!(loaded.format.codec_name, "MOD");

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn test_audio_engine_with_synthetic_mod() {
        let mod_data = create_synthetic_mod();
        let dir =
            std::env::temp_dir().join(format!("t_viz_engine_mod_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("tune.mod");
        std::fs::write(&path, &mod_data).expect("write mod file");

        let mut engine = crate::audio::AudioEngine::new();
        let res = engine.load(path.to_str().unwrap());
        assert!(res.is_ok(), "AudioEngine should load MOD file");

        let format = res.unwrap();
        assert_eq!(format.codec_name, "MOD");
        assert_eq!(format.sample_rate, 44100);
        assert_eq!(format.channels, 2);

        let meta = engine.get_track_meta();
        assert!(meta.is_some());
        assert_eq!(meta.unwrap().title, "Synthetic Amiga MOD");

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }
}
