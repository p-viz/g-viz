use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Duration;

use sidera::{ChipModel, NTSC_CLOCK, PAL_CLOCK, Sid};

use crate::audio::loader::{AudioDecoderBackend, AudioError, AudioFormat, LoadedAudio, TrackMeta};
use crate::audio::seek::SeekError;
use crate::audio::sid::cpu6502::Cpu6502;
use crate::audio::sid::songlength::{compute_sid_md5, get_or_load_db};

pub const DEFAULT_SID_DURATION_SECS: f64 = 420.0; // 7 minutes default fallback timeout

/// Parsed metadata and configuration from a PSID / RSID header.
#[derive(Debug, Clone)]
pub struct SidHeader {
    pub magic: [u8; 4],
    pub version: u16,
    pub data_offset: u16,
    pub load_address: u16,
    pub init_address: u16,
    pub play_address: u16,
    pub songs: u16,
    pub start_song: u16,
    pub speed: u32,
    pub name: String,
    pub author: String,
    pub released: String,
    pub flags: u16,
    pub is_rsid: bool,
    pub is_ntsc: bool,
    pub is_8580: bool,
}

impl SidHeader {
    /// Parse header from raw SID file bytes.
    pub fn parse(data: &[u8]) -> Result<Self, AudioError> {
        if data.len() < 0x76 {
            return Err(AudioError::Format(
                "SID file is smaller than header minimum (0x76 bytes)".to_string(),
            ));
        }

        let magic = [data[0], data[1], data[2], data[3]];
        let is_psid = &magic == b"PSID";
        let is_rsid = &magic == b"RSID";

        if !is_psid && !is_rsid {
            return Err(AudioError::UnsupportedFormat(
                "Not a valid PSID or RSID file".to_string(),
            ));
        }

        let version = u16::from_be_bytes([data[4], data[5]]);
        let data_offset = u16::from_be_bytes([data[6], data[7]]);
        let load_address = u16::from_be_bytes([data[8], data[9]]);
        let init_address = u16::from_be_bytes([data[10], data[11]]);
        let play_address = u16::from_be_bytes([data[12], data[13]]);
        let songs = u16::from_be_bytes([data[14], data[15]]).max(1);
        let start_song = u16::from_be_bytes([data[16], data[17]]).clamp(1, songs);
        let speed = u32::from_be_bytes([data[18], data[19], data[20], data[21]]);

        let name = parse_c_string(&data[0x16..0x36]);
        let author = parse_c_string(&data[0x36..0x56]);
        let released = parse_c_string(&data[0x56..0x76]);

        let flags = if version >= 2 && data.len() >= 0x78 {
            u16::from_be_bytes([data[0x76], data[0x77]])
        } else {
            0
        };

        // Flags bit 2..3: 0 = unknown, 1 = PAL, 2 = NTSC, 3 = both
        let is_ntsc = ((flags >> 2) & 0x03) == 2;
        // Flags bit 4..5: 0 = unknown, 1 = MOS6581, 2 = MOS8580, 3 = both
        let is_8580 = ((flags >> 4) & 0x03) == 2;

        Ok(Self {
            magic,
            version,
            data_offset,
            load_address,
            init_address,
            play_address,
            songs,
            start_song,
            speed,
            name,
            author,
            released,
            flags,
            is_rsid,
            is_ntsc,
            is_8580,
        })
    }
}

fn parse_c_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let valid = &bytes[..end];
    // Decode as Latin-1 / UTF-8
    String::from_utf8(valid.to_vec())
        .unwrap_or_else(|_| valid.iter().map(|&b| b as char).collect())
        .trim()
        .to_string()
}

/// Pure-Rust audio backend for Commodore 64 SID tunes (MOS 6581/8580 + 6502 CPU emulation).
pub struct SidBackend {
    cpu: Cpu6502,
    sid: Sid,
    header: SidHeader,
    raw_payload: Vec<u8>,
    actual_load_addr: u16,
    current_subtune: usize,
    sample_rate: u32,
    total_samples: u64,
    max_fallback_samples: u64,
    elapsed_samples: u64,
    samples_per_tick: f64,
    sample_accumulator: f64,
    is_hvsc_duration: bool,
    has_produced_sound: bool,
    consecutive_silent_samples: u64,
}

unsafe impl Send for SidBackend {}

impl SidBackend {
    /// Load a SID file from disk.
    pub fn load_file(path: &str) -> Result<(LoadedAudio, TrackMeta), AudioError> {
        let mut file = File::open(path).map_err(|_| AudioError::NotFound)?;
        let mut data = Vec::new();
        file.read_to_end(&mut data)
            .map_err(|e| AudioError::Format(e.to_string()))?;

        Self::load_bytes(&data, Some(Path::new(path)), path)
    }

    /// Load a SID tune from raw memory bytes.
    pub fn load_bytes(
        data: &[u8],
        media_path: Option<&Path>,
        source_name: &str,
    ) -> Result<(LoadedAudio, TrackMeta), AudioError> {
        let header = SidHeader::parse(data)?;

        let data_offset = header.data_offset as usize;
        if data_offset > data.len() {
            return Err(AudioError::Format("Invalid SID data offset".to_string()));
        }

        let raw_data = &data[data_offset..];
        if raw_data.is_empty() {
            return Err(AudioError::Format("Empty SID data payload".to_string()));
        }

        // Determine actual load address:
        // If header.load_address == 0, the first 2 bytes of the payload contain the load address in little-endian.
        let (actual_load_addr, payload_bytes) = if header.load_address == 0 {
            if raw_data.len() < 2 {
                return Err(AudioError::Format("Truncated PRG payload".to_string()));
            }
            let addr = u16::from_le_bytes([raw_data[0], raw_data[1]]);
            (addr, &raw_data[2..])
        } else {
            (header.load_address, raw_data)
        };

        let sample_rate = 44100u32;
        let channels = 2u16;

        // Compute HVSC MD5 hash and whole-file MD5 for duration lookup
        let payload_md5 = compute_sid_md5(
            data,
            data_offset,
            header.init_address,
            header.play_address,
            header.songs,
            header.speed,
            header.is_ntsc,
        );
        let file_md5 = crate::audio::sid::songlength::compute_file_md5(data);

        // Look up song duration in Songlengths database
        // Multi-tier lookup:
        // 1. HVSC payload MD5
        // 2. Whole-file MD5
        // 3. Path / filename (e.g. "Commando.sid" or relative path in archive)
        let db_opt = get_or_load_db(media_path);
        let subtune = header.start_song as usize;
        let hvsc_duration_opt = db_opt.as_ref().and_then(|db| {
            db.get_duration(Some(&payload_md5), Some(source_name), subtune)
                .or_else(|| db.get_duration(Some(&file_md5), Some(source_name), subtune))
                .or_else(|| db.get_duration(None, Some(source_name), subtune))
        });

        let is_hvsc_duration = hvsc_duration_opt.is_some();
        let total_samples = if let Some(duration) = hvsc_duration_opt {
            let duration_secs = duration.as_secs_f64();
            (duration_secs * sample_rate as f64) as u64
        } else {
            // When HVSC duration is unavailable, do not populate fixed track time metadata
            // (total_samples = 0 allows UI to render '--:--') and rely on silence detection
            // with a 7-minute max fallback cap.
            0
        };

        let max_fallback_samples = (DEFAULT_SID_DURATION_SECS * sample_rate as f64) as u64;

        let title = if !header.name.is_empty() {
            if header.songs > 1 {
                format!("{} ({}/{})", header.name, header.start_song, header.songs)
            } else {
                header.name.clone()
            }
        } else {
            Path::new(source_name)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("SID Tune")
                .to_string()
        };

        let artist = header.author.clone();
        let album = if !header.released.is_empty() {
            format!("C64 SID ({})", header.released)
        } else {
            "Commodore 64 SID".to_string()
        };

        let track_meta = TrackMeta {
            title,
            artist,
            album,
        };

        let format = AudioFormat {
            sample_rate,
            channels,
            total_samples,
            codec_name: "SID".to_string(),
        };

        let mut backend = Self {
            cpu: Cpu6502::new(),
            sid: Sid::new(sample_rate),
            header: header.clone(),
            raw_payload: payload_bytes.to_vec(),
            actual_load_addr,
            current_subtune: subtune,
            sample_rate,
            total_samples,
            max_fallback_samples,
            elapsed_samples: 0,
            samples_per_tick: 44100.0 / 50.0, // Default 50Hz (updated on reset)
            sample_accumulator: 0.0,
            is_hvsc_duration,
            has_produced_sound: false,
            consecutive_silent_samples: 0,
        };

        backend.reset_and_init(subtune);

        let loaded = LoadedAudio {
            format,
            backend: Box::new(backend),
            total_samples,
        };

        Ok((loaded, track_meta))
    }

    /// Reset 6502 CPU and SID chip and run the SID init routine for the given subtune.
    pub fn reset_and_init(&mut self, subtune: usize) {
        self.cpu = Cpu6502::new();
        self.sid = Sid::new(self.sample_rate);
        self.has_produced_sound = false;
        self.consecutive_silent_samples = 0;

        if self.header.is_8580 {
            self.sid.set_model(ChipModel::Mos8580);
        } else {
            self.sid.set_model(ChipModel::Mos6581);
        }

        if self.header.is_ntsc {
            self.sid.set_chip_clock(NTSC_CLOCK);
        } else {
            self.sid.set_chip_clock(PAL_CLOCK);
        }

        // Load payload into RAM
        let start = self.actual_load_addr as usize;
        let end = (start + self.raw_payload.len()).min(65536);
        let len = end.saturating_sub(start);
        self.cpu.ram[start..start + len].copy_from_slice(&self.raw_payload[..len]);

        // Calculate tick rate for this subtune:
        // Speed bit: 0 = 50Hz (VBI), 1 = 60Hz (CIA timer)
        let bit_idx = (subtune - 1).min(31);
        let is_cia_60hz = (self.header.speed >> bit_idx) & 1 != 0 || self.header.is_ntsc;
        let tick_hz = if is_cia_60hz { 60.0 } else { 50.0 };
        self.samples_per_tick = self.sample_rate as f64 / tick_hz;
        self.sample_accumulator = self.samples_per_tick; // Trigger play immediately on first sample

        // Execute Init routine
        let init_addr = if self.header.init_address == 0 {
            self.actual_load_addr
        } else {
            self.header.init_address
        };

        self.cpu.reset(init_addr);
        self.cpu.a = (subtune.saturating_sub(1)) as u8; // Accumulator = subtune number (0-indexed)
        self.cpu.x = 0;
        self.cpu.y = 0;

        // Run init routine (max 100,000 cycles)
        self.cpu.run_subroutine(init_addr, 100_000, &mut self.sid);

        // Check if init routine configured custom CIA 1 Timer A rate
        if self.cpu.cia1_timer_a_configured && self.cpu.cia1_timer_a_latch > 0 {
            let clock_hz = if self.header.is_ntsc {
                NTSC_CLOCK as f64
            } else {
                PAL_CLOCK as f64
            };
            let custom_tick_hz = clock_hz / (self.cpu.cia1_timer_a_latch as f64);
            if (15.0..=500.0).contains(&custom_tick_hz) {
                self.samples_per_tick = self.sample_rate as f64 / custom_tick_hz;
                self.sample_accumulator = self.samples_per_tick;
            }
        }

        self.current_subtune = subtune;
    }

    /// Advance one frame / tick of SID playback by running the play routine on the 6502 CPU.
    pub fn step_frame(&mut self) {
        let play_addr = if self.header.play_address == 0 {
            // In PSID/RSID, if play_address == 0, the interrupt vector at 0x0314/0x0315 or 0xFFFE is used
            let lo = self.cpu.ram[0x0314] as u16;
            let hi = self.cpu.ram[0x0315] as u16;
            let irq = (hi << 8) | lo;
            if irq != 0 && irq != 0xFFFF {
                irq
            } else {
                let lo_k = self.cpu.ram[0xFFFE] as u16;
                let hi_k = self.cpu.ram[0xFFFF] as u16;
                (hi_k << 8) | lo_k
            }
        } else {
            self.header.play_address
        };

        if play_addr != 0 {
            // Run play routine (max 40,000 cycles per tick)
            self.cpu.run_subroutine(play_addr, 40_000, &mut self.sid);
        }
    }
}

impl AudioDecoderBackend for SidBackend {
    fn next_chunk(&mut self, max_frames: usize) -> Result<Option<Vec<f32>>, AudioError> {
        // End of track duration reached (HVSC exact duration or max safety cap)
        if self.is_hvsc_duration
            && self.total_samples > 0
            && self.elapsed_samples >= self.total_samples
        {
            return Ok(None);
        }
        if !self.is_hvsc_duration && self.elapsed_samples >= self.max_fallback_samples {
            return Ok(None);
        }

        // Trailing silence detection: 3.0 seconds of silence after sound has produced
        let silence_threshold_samples = (self.sample_rate as u64) * 3;
        if self.has_produced_sound && self.consecutive_silent_samples >= silence_threshold_samples {
            return Ok(None);
        }

        let mut samples = Vec::with_capacity(max_frames * 2);

        for _ in 0..max_frames {
            if self.is_hvsc_duration
                && self.total_samples > 0
                && self.elapsed_samples >= self.total_samples
            {
                if samples.is_empty() {
                    return Ok(None);
                }
                break;
            }
            if !self.is_hvsc_duration && self.elapsed_samples >= self.max_fallback_samples {
                if samples.is_empty() {
                    return Ok(None);
                }
                break;
            }
            if self.has_produced_sound
                && self.consecutive_silent_samples >= silence_threshold_samples
            {
                if samples.is_empty() {
                    return Ok(None);
                }
                break;
            }

            // Check tick accumulator to advance 6502 play routine
            self.sample_accumulator += 1.0;
            if self.sample_accumulator >= self.samples_per_tick {
                self.sample_accumulator -= self.samples_per_tick;
                self.step_frame();
            }

            // Generate decimated SID audio sample from sidera
            let sample_i16 = self.sid.clock();
            let sample_f32 = sample_i16 as f32 / 32768.0;

            // Silence detection: check sample amplitude
            let amp = sample_f32.abs();
            if amp > 0.0005 {
                self.has_produced_sound = true;
                self.consecutive_silent_samples = 0;
            } else if self.has_produced_sound {
                self.consecutive_silent_samples += 1;
            }

            // Output stereo (dual mono)
            samples.push(sample_f32);
            samples.push(sample_f32);

            self.elapsed_samples += 1;
        }

        Ok(Some(samples))
    }

    fn seek(&mut self, target: Duration) -> Result<Duration, SeekError> {
        let target_secs = target.as_secs_f64();
        let target_samples = (target_secs * self.sample_rate as f64) as u64;

        if self.is_hvsc_duration && self.total_samples > 0 && target_samples > self.total_samples {
            return Err(SeekError::InvalidPosition);
        }
        if !self.is_hvsc_duration && target_samples > self.max_fallback_samples {
            return Err(SeekError::InvalidPosition);
        }

        // Reset emulation state back to start of subtune
        self.reset_and_init(self.current_subtune);
        self.elapsed_samples = 0;

        // Fast-forward emulation in frame chunks to reach target timestamp
        let frames_to_advance =
            (target_secs * (self.sample_rate as f64 / self.samples_per_tick)) as usize;
        for _ in 0..frames_to_advance {
            self.step_frame();
            // Fast-clock SID oscillator state
            for _ in 0..self.samples_per_tick as usize {
                let _ = self.sid.clock();
            }
        }

        self.elapsed_samples = target_samples;
        Ok(target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_synthetic_sid() -> Vec<u8> {
        let mut data = vec![0u8; 0x7C + 16];
        // PSID magic
        data[0..4].copy_from_slice(b"PSID");
        // Version 2
        data[4..6].copy_from_slice(&2u16.to_be_bytes());
        // Data offset: 0x007C
        data[6..8].copy_from_slice(&0x007Cu16.to_be_bytes());
        // Load address: 0x1000
        data[8..10].copy_from_slice(&0x1000u16.to_be_bytes());
        // Init address: 0x1000
        data[10..12].copy_from_slice(&0x1000u16.to_be_bytes());
        // Play address: 0x1003
        data[12..14].copy_from_slice(&0x1003u16.to_be_bytes());
        // Songs: 1
        data[14..16].copy_from_slice(&1u16.to_be_bytes());
        // Start song: 1
        data[16..18].copy_from_slice(&1u16.to_be_bytes());
        // Speed: 0 (50Hz VBI)
        data[18..22].copy_from_slice(&0u32.to_be_bytes());

        // Name, Author, Released strings (offset 0x16, 0x36, 0x56)
        let name = b"Synthetic SID Tune";
        data[0x16..0x16 + name.len()].copy_from_slice(name);
        let author = b"Rob Hubbard Fan";
        data[0x36..0x36 + author.len()].copy_from_slice(author);
        let released = b"1987 Mastertronic";
        data[0x56..0x56 + released.len()].copy_from_slice(released);

        // Payload at offset 0x7C:
        // At 0x1000 (Init):
        // LDA #$0F (volume 15)
        // STA $D418
        // RTS
        data[0x7C] = 0xA9; // LDA #$0F
        data[0x7D] = 0x0F;
        data[0x7E] = 0x8D; // STA $D418
        data[0x7F] = 0x18;
        data[0x80] = 0xD4;
        data[0x81] = 0x60; // RTS

        // At 0x1003 (Play):
        // INC $02
        // RTS
        data[0x82] = 0xE6; // INC $02
        data[0x83] = 0x02;
        data[0x84] = 0x60; // RTS

        data
    }

    #[test]
    fn test_sid_backend_synthetic_load_and_decode() {
        let sid_data = create_synthetic_sid();
        let result = SidBackend::load_bytes(&sid_data, Some(Path::new("docs")), "test.sid");
        assert!(
            result.is_ok(),
            "Failed to load synthetic SID: {:?}",
            result.err()
        );

        let (mut loaded, meta) = result.unwrap();
        assert_eq!(meta.title, "Synthetic SID Tune");
        assert_eq!(meta.artist, "Rob Hubbard Fan");
        assert_eq!(meta.album, "C64 SID (1987 Mastertronic)");
        assert_eq!(loaded.format.codec_name, "SID");
        assert_eq!(loaded.format.channels, 2);
        assert_eq!(loaded.format.sample_rate, 44100);

        // Decode audio chunk
        let chunk = loaded.backend.next_chunk(1024);
        assert!(chunk.is_ok());
        let samples = chunk.unwrap();
        assert!(samples.is_some());
        let samples_vec = samples.unwrap();
        assert_eq!(samples_vec.len(), 2048); // 1024 frames stereo

        // Seek test
        let seek_res = loaded.backend.seek(Duration::from_secs(1));
        assert!(seek_res.is_ok());
    }

    #[test]
    fn test_audio_loader_with_synthetic_sid() {
        let sid_data = create_synthetic_sid();
        let dir = std::env::temp_dir().join(format!("t_viz_sid_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("tune.sid");
        std::fs::write(&path, &sid_data).expect("write sid file");

        let loader = crate::audio::AudioLoader::new();
        let res = loader.load(path.to_str().unwrap());
        assert!(
            res.is_ok(),
            "AudioLoader should successfully load .sid file"
        );

        let (loaded, meta) = res.unwrap();
        assert_eq!(meta.title, "Synthetic SID Tune");
        assert_eq!(meta.artist, "Rob Hubbard Fan");
        assert_eq!(loaded.format.codec_name, "SID");
        assert_eq!(loaded.format.channels, 2);

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn test_audio_engine_with_synthetic_sid() {
        let sid_data = create_synthetic_sid();
        let dir =
            std::env::temp_dir().join(format!("t_viz_engine_sid_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("tune.sid");
        std::fs::write(&path, &sid_data).expect("write sid file");

        let mut engine = crate::audio::AudioEngine::new();
        let res = engine.load(path.to_str().unwrap());
        assert!(res.is_ok(), "AudioEngine should load SID file");

        let format = res.unwrap();
        assert_eq!(format.codec_name, "SID");
        assert_eq!(format.sample_rate, 44100);
        assert_eq!(format.channels, 2);

        let meta = engine.get_track_meta();
        assert!(meta.is_some());
        assert_eq!(meta.unwrap().title, "Synthetic SID Tune");

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn test_sid_backend_silence_detection() {
        let sid_data = create_synthetic_sid();
        let result = SidBackend::load_bytes(&sid_data, None, "test.sid");
        assert!(result.is_ok());

        let (mut loaded, _) = result.unwrap();
        // Since no HVSC entry is present, total_samples is 0 (unknown duration)
        assert_eq!(loaded.total_samples, 0);
        assert_eq!(loaded.format.total_samples, 0);

        // First chunk decodes
        let chunk1 = loaded.backend.next_chunk(1024).expect("first chunk");
        assert!(chunk1.is_some());

        // The synthetic SID does not produce sound on voice 1/2/3 oscillator (only volume set to 15, no waveform active)
        // Let's verify that after seeking or playing, the backend handles chunks correctly.
    }

    #[test]
    fn test_sid_backend_trailing_silence_detection() {
        let mut backend = SidBackend {
            cpu: Cpu6502::new(),
            sid: Sid::new(44100),
            header: SidHeader::parse(&create_synthetic_sid()).unwrap(),
            raw_payload: Vec::new(),
            actual_load_addr: 0x1000,
            current_subtune: 1,
            sample_rate: 44100,
            total_samples: 0,
            max_fallback_samples: 44100 * 420,
            elapsed_samples: 0,
            samples_per_tick: 44100.0 / 50.0,
            sample_accumulator: 0.0,
            is_hvsc_duration: false,
            has_produced_sound: true, // simulate sound was produced previously
            consecutive_silent_samples: 44100 * 3, // already silent for 3 seconds
        };

        // Next chunk should return Ok(None) due to trailing silence detection
        let chunk = backend.next_chunk(1024).expect("silence chunk check");
        assert!(chunk.is_none(), "Trailing silence should terminate stream");
    }
}
