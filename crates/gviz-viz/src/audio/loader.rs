use std::fs::File;
use std::path::Path;

use symphonia::core::codecs::audio::well_known::*;
use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader, TrackType};
use symphonia::core::meta::MetadataOptions;

/// Error types for audio loading operations.
#[derive(Debug)]
pub enum AudioError {
    /// File not found at the given path.
    NotFound,
    /// Error during decoding.
    Decode(String),
    /// Error parsing format metadata.
    Format(String),
    /// Audio format is not supported by symphonia.
    UnsupportedFormat(String),
}

impl std::fmt::Display for AudioError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AudioError::NotFound => write!(f, "audio file not found"),
            AudioError::Decode(msg) => write!(f, "decode error: {}", msg),
            AudioError::Format(msg) => write!(f, "format error: {}", msg),
            AudioError::UnsupportedFormat(msg) => write!(f, "unsupported format: {}", msg),
        }
    }
}

impl std::error::Error for AudioError {}

/// Audio format metadata extracted from a loaded file.
#[derive(Debug, Clone)]
pub struct AudioFormat {
    pub sample_rate: u32,
    pub channels: u16,
    pub total_samples: u64,
    pub codec_name: String,
}

/// Metadata extracted from ID3/Vorbis/RIFF tags during audio probe.
#[derive(Debug, Clone, Default)]
pub struct TrackMeta {
    pub title: String,
    pub album: String,
    pub artist: String,
}

use std::time::Duration;

use crate::audio::seek::SeekError;
use crate::audio::tracker::TrackerBackend;

/// Trait for audio decoders / audio sources that produce interleaved f32 PCM samples.
pub trait AudioDecoderBackend: Send {
    /// Read the next chunk of interleaved f32 samples.
    /// Returns:
    /// - `Ok(Some(samples))` for new audio samples.
    /// - `Ok(None)` when the stream/song ends.
    /// - `Err(AudioError)` on unrecoverable decode error.
    fn next_chunk(&mut self, max_frames: usize) -> Result<Option<Vec<f32>>, AudioError>;

    /// Seek to a target duration. Returns the actual duration reached.
    fn seek(&mut self, target: Duration) -> Result<Duration, SeekError>;
}

/// Metadata returned after loading an audio file.
/// Contains the decoder backend for streaming playback.
pub struct LoadedAudio {
    pub format: AudioFormat,
    pub backend: Box<dyn AudioDecoderBackend>,
    pub total_samples: u64,
}

/// Symphonia decoder backend for compressed & container audio (MP3, FLAC, OGG, WAV, AAC, M4A).
pub struct SymphoniaBackend {
    pub decoder: Box<dyn AudioDecoder>,
    pub format_reader: Box<dyn FormatReader>,
    pub track_id: u32,
    pub time_base: Option<symphonia::core::units::TimeBase>,
}

impl AudioDecoderBackend for SymphoniaBackend {
    fn next_chunk(&mut self, _max_frames: usize) -> Result<Option<Vec<f32>>, AudioError> {
        loop {
            let packet = match self.format_reader.next_packet() {
                Ok(Some(pkt)) => pkt,
                Ok(None) => return Ok(None),
                Err(SymphoniaError::IoError(ref err))
                    if err.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    return Ok(None);
                }
                Err(SymphoniaError::ResetRequired) => {
                    self.decoder.reset();
                    continue;
                }
                Err(e) => {
                    return Err(AudioError::Decode(e.to_string()));
                }
            };

            if packet.track_id != self.track_id {
                continue;
            }

            let samples = decode_packet_to_f32(&mut *self.decoder, &packet)?;
            return Ok(Some(samples));
        }
    }

    fn seek(&mut self, target: Duration) -> Result<Duration, SeekError> {
        let seconds = target.as_secs_f64();
        let time = symphonia::core::units::Time::try_from_secs_f64(seconds).unwrap_or_default();
        let seek_result = self.format_reader.seek(
            symphonia::core::formats::SeekMode::Accurate,
            symphonia::core::formats::SeekTo::Time {
                time,
                track_id: Some(self.track_id),
            },
        );

        let seeked_to = match seek_result {
            Ok(seeked) => seeked,
            Err(symphonia::core::errors::Error::Unsupported(_)) => {
                return Err(SeekError::UnsupportedSeek);
            }
            Err(e) => {
                return Err(SeekError::DecodeError(e.to_string()));
            }
        };

        let time_base = self
            .time_base
            .ok_or_else(|| SeekError::DecodeError("no time base found".to_string()))?;
        let time = time_base
            .calc_time(seeked_to.actual_ts)
            .ok_or_else(|| SeekError::DecodeError("time calculation overflow".to_string()))?;
        let actual_duration = Duration::from_secs_f64(time.as_secs_f64());

        self.decoder.reset();
        Ok(actual_duration)
    }
}

/// Loads audio files using symphonia or tracker module decoders.
pub struct AudioLoader;

impl AudioLoader {
    /// Create a new AudioLoader.
    pub fn new() -> Self {
        Self
    }

    /// Load an audio file from the given path.
    ///
    /// Checks format/extension and routes to either Symphonia or the pure-Rust
    /// Tracker backend (for Amiga MOD, XM, S3M, IT).
    pub fn load(&self, path: &str) -> Result<(LoadedAudio, TrackMeta), AudioError> {
        let ext = Path::new(path)
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_lowercase());

        // Fast path for tracker module extensions
        if let Some(ref e) = ext
            && (e == "mod" || e == "xm" || e == "s3m" || e == "it")
        {
            return TrackerBackend::load_file(path);
        }

        // Fast path for Commodore 64 SID files
        if let Some(ref e) = ext
            && e == "sid"
        {
            return crate::audio::sid::SidBackend::load_file(path);
        }

        // 1. Open file for symphonia decoding
        let file = File::open(path).map_err(|_| AudioError::NotFound)?;
        let mss = symphonia::core::io::MediaSourceStream::new(Box::new(file), Default::default());

        // 2. Probe format using file extension hint
        let mut hint = Hint::new();
        if let Some(ref ext_str) = ext {
            hint.with_extension(ext_str);
        }

        let fmt_opts: FormatOptions = Default::default();
        let meta_opts: MetadataOptions = Default::default();

        let mut format_reader = match symphonia::default::get_probe()
            .probe(&hint, mss, fmt_opts, meta_opts)
        {
            Ok(fr) => fr,
            Err(e) => {
                // Fallback attempt with tracker module or SID loader on format failure
                if let Ok(loaded_tracker) = TrackerBackend::load_file(path) {
                    return Ok(loaded_tracker);
                }
                if let Ok(loaded_sid) = crate::audio::sid::SidBackend::load_file(path) {
                    return Ok(loaded_sid);
                }
                return Err(match e {
                    SymphoniaError::Unsupported(_) => AudioError::UnsupportedFormat(e.to_string()),
                    SymphoniaError::IoError(_) => AudioError::Format(e.to_string()),
                    _ => AudioError::Format(e.to_string()),
                });
            }
        };

        // Extract metadata from format reader (populated during probing).
        let mut track_meta = TrackMeta::default();
        if let Some(metadata) = format_reader.metadata().current() {
            for tag in &metadata.media.tags {
                if let Some(std_tag) = &tag.std {
                    match std_tag {
                        symphonia::core::meta::StandardTag::TrackTitle(v) => {
                            track_meta.title = v.to_string();
                        }
                        symphonia::core::meta::StandardTag::Artist(v) => {
                            track_meta.artist = v.to_string();
                        }
                        symphonia::core::meta::StandardTag::Album(v) => {
                            track_meta.album = v.to_string();
                        }
                        _ => {}
                    }
                }
            }
        }

        // 3. Get default audio track
        let track = format_reader
            .default_track(TrackType::Audio)
            .ok_or_else(|| AudioError::Format("no default audio track found".to_string()))?;

        let track_id = track.id;
        let time_base = track.time_base;

        // 4. Extract AudioFormat from track codec params
        let codec_params = track.codec_params.as_ref().and_then(|cp| cp.audio());

        let sample_rate = codec_params.and_then(|cp| cp.sample_rate).unwrap_or(44100);
        let channels = codec_params
            .and_then(|cp| cp.channels.as_ref())
            .map(|c| c.count() as u16)
            .unwrap_or(2);

        // Calculate total samples from duration/num_frames and time_base
        let mut total_samples =
            if let (Some(time_base), Some(duration_frames)) = (track.time_base, track.num_frames) {
                time_base
                    .calc_time(symphonia::core::units::Timestamp::from(
                        duration_frames as i64,
                    ))
                    .map(|time| (time.as_secs_f64() * sample_rate as f64) as u64)
                    .unwrap_or(0)
            } else {
                0
            };

        // Fallback to track.duration if total_samples is 0 (useful for formats like M4A/AAC in Symphonia 0.6)
        if total_samples == 0
            && let (Some(time_base), Some(duration)) = (track.time_base, track.duration)
        {
            total_samples = time_base
                .calc_time(symphonia::core::units::Timestamp::from(
                    duration.get() as i64
                ))
                .map(|time| (time.as_secs_f64() * sample_rate as f64) as u64)
                .unwrap_or(0);
        }

        // Fall back to num_frames if total_samples is still 0
        if total_samples == 0 {
            total_samples = track.num_frames.unwrap_or(0);
        }

        // Extract codec name from track codec params
        let codec_name =
            if let Some(audio_params) = track.codec_params.as_ref().and_then(|cp| cp.audio()) {
                match audio_params.codec {
                    CODEC_ID_MP3 => "MP3".to_string(),
                    CODEC_ID_FLAC => "FLAC".to_string(),
                    CODEC_ID_AAC => "AAC".to_string(),
                    CODEC_ID_ALAC => "ALAC".to_string(),
                    CODEC_ID_VORBIS => "Vorbis".to_string(),
                    CODEC_ID_OPUS => "Opus".to_string(),
                    id if id == CODEC_ID_PCM_S16LE
                        || id == CODEC_ID_PCM_S16BE
                        || id == CODEC_ID_PCM_S24LE
                        || id == CODEC_ID_PCM_S24BE
                        || id == CODEC_ID_PCM_S32LE
                        || id == CODEC_ID_PCM_S32BE
                        || id == CODEC_ID_PCM_F32LE
                        || id == CODEC_ID_PCM_F32BE
                        || id == CODEC_ID_PCM_U8 =>
                    {
                        "PCM".to_string()
                    }
                    _ => "Audio".to_string(),
                }
            } else {
                "Audio".to_string()
            };

        let audio_format = AudioFormat {
            sample_rate,
            channels,
            total_samples,
            codec_name,
        };

        // 5. Create decoder
        let dec_opts: AudioDecoderOptions = Default::default();
        let decoder = symphonia::default::get_codecs()
            .make_audio_decoder(
                track
                    .codec_params
                    .as_ref()
                    .ok_or_else(|| AudioError::Format("missing codec params".to_string()))?
                    .audio()
                    .ok_or_else(|| AudioError::Format("track is not audio".to_string()))?,
                &dec_opts,
            )
            .map_err(|e| AudioError::Decode(e.to_string()))?;

        let backend = Box::new(SymphoniaBackend {
            decoder,
            format_reader,
            track_id,
            time_base,
        });

        Ok((
            LoadedAudio {
                format: audio_format,
                backend,
                total_samples,
            },
            track_meta,
        ))
    }
}

impl Default for AudioLoader {
    fn default() -> Self {
        Self::new()
    }
}

/// Decode a single packet into interleaved f32 samples.
/// Returns None if the decoded data is not PCM f32.
pub fn decode_packet_to_f32(
    decoder: &mut dyn AudioDecoder,
    packet: &symphonia::core::packet::Packet,
) -> Result<Vec<f32>, AudioError> {
    let audio_buf = decoder
        .decode(packet)
        .map_err(|e| AudioError::Decode(e.to_string()))?;

    let n_frames = audio_buf.frames();
    if n_frames == 0 {
        return Ok(Vec::new());
    }

    let n_channels = audio_buf.spec().channels().count();
    let n_samples = n_frames * n_channels;

    let mut samples = Vec::with_capacity(n_samples);
    audio_buf.copy_to_vec_interleaved(&mut samples);

    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// Write a minimal valid PCM WAV file to the given path.
    #[allow(unused)]
    fn write_test_wav(path: &Path, sample_rate: u32, channels: u16) -> std::io::Result<()> {
        let bits_per_sample: u16 = 16;
        let num_samples: u32 = 8;
        let data_size = num_samples * channels as u32 * (bits_per_sample as u32 / 8);
        let file_size = 36 + data_size;

        let mut buf = Vec::new();
        // RIFF header
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(file_size).to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        // fmt chunk
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&channels.to_le_bytes());
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        // byte_rate
        buf.extend_from_slice(
            &(sample_rate * channels as u32 * (bits_per_sample as u32 / 8)).to_le_bytes(),
        );
        // block_align
        buf.extend_from_slice(&(channels * bits_per_sample / 8).to_le_bytes());
        buf.extend_from_slice(&bits_per_sample.to_le_bytes());
        // data chunk
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_size.to_le_bytes());
        // 8 samples of silence (16-bit PCM = 0)
        for _ in 0..num_samples {
            buf.extend_from_slice(&0i16.to_le_bytes());
        }
        std::fs::write(path, &buf)
    }

    #[test]
    fn test_loader_synthetic_wav_44100_mono() {
        let dir = std::env::temp_dir().join(format!("t_viz_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("test_44100_mono.wav");

        write_test_wav(&path, 44100, 1).expect("failed to write test WAV");

        let loader = AudioLoader::new();
        let result = loader.load(path.to_str().unwrap());
        assert!(result.is_ok());

        let (loaded, _meta) = result.unwrap();
        assert_eq!(loaded.format.sample_rate, 44100);
        assert_eq!(loaded.format.channels, 1);
        assert!(
            loaded.format.total_samples > 0,
            "total_samples should be > 0"
        );

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn test_loader_file_not_found() {
        let loader = AudioLoader::new();
        let result = loader.load("C:\\non_existent_file_xyz.wav");
        assert!(result.is_err());
        assert!(matches!(result, Err(AudioError::NotFound)));
    }

    #[test]
    fn test_loader_txt_as_audio() {
        let dir = std::env::temp_dir().join(format!("t_viz_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("not_audio.wav");

        std::fs::write(&path, b"not a real audio file").expect("failed to write test file");

        let loader = AudioLoader::new();
        let result = loader.load(path.to_str().unwrap());
        assert!(result.is_err(), "expected Err, got Ok");

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn test_loader_synthetic_wav_different_rate() {
        let dir = std::env::temp_dir().join(format!("t_viz_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("test_22050_stereo.wav");

        write_test_wav(&path, 22050, 2).expect("failed to write test WAV");

        let loader = AudioLoader::new();
        let result = loader.load(path.to_str().unwrap());
        assert!(result.is_ok());

        let (loaded, _meta) = result.unwrap();
        assert_eq!(loaded.format.sample_rate, 22050);
        assert_eq!(loaded.format.channels, 2);

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }
}
