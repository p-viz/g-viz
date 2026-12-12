use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use audioadapter_buffers::direct::InterleavedSlice;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use ringbuf::{HeapCons, HeapProd, HeapRb, traits::*};
use rubato::{Fft, FixedSync, Resampler};

use crate::audio::loader::{LoadedAudio, TrackMeta};
use crate::audio::seek::{SeekError, SeekTarget};
use crate::fft::eq_bins::FFT_SIZE;

/// Error types for audio player operations.
#[derive(Debug)]
pub enum PlayerError {
    /// No audio output device available.
    NoDevice,
    /// No audio input (microphone) device available.
    NoInputDevice,
    /// System audio loopback is not supported under WSL.
    LoopbackUnsupportedWsl,
    /// Failed to build audio stream.
    BuildStream(String),
    /// Failed to play stream.
    PlayStream(String),
    /// Configuration error.
    Config(String),
}

impl std::fmt::Display for PlayerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlayerError::NoDevice => write!(f, "no audio output device available"),
            PlayerError::NoInputDevice => write!(f, "no audio input device available"),
            PlayerError::LoopbackUnsupportedWsl => write!(
                f,
                "loopback capture is not supported on WSL - run natively on Windows/Linux, or use Media/Mic input"
            ),
            PlayerError::BuildStream(msg) => write!(f, "build stream error: {}", msg),
            PlayerError::PlayStream(msg) => write!(f, "play stream error: {}", msg),
            PlayerError::Config(msg) => write!(f, "config error: {}", msg),
        }
    }
}

impl std::error::Error for PlayerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        None
    }
}

/// Manages audio playback via cpal output stream.
pub struct AudioPlayer {
    stream: Option<cpal::Stream>,
    ring_buffer: Arc<Mutex<HeapRb<f32>>>,
    fft_prod: Arc<Mutex<HeapProd<f32>>>,
    fft_cons: HeapCons<f32>,
    fft_clear_flag: Arc<AtomicBool>,
    loaded_audio: Option<Arc<Mutex<LoadedAudio>>>,
    sample_rate: u32,
    channels: u16,
    source_channels: u16,
    is_playing: bool,
    is_paused: bool,
    stop_flag: Arc<AtomicBool>,
    pause_flag: Arc<AtomicBool>,
    paused_ack: Arc<AtomicBool>,
    decode_handle: Option<thread::JoinHandle<()>>,
    track_meta: Option<TrackMeta>,
    pub track_ended: Arc<AtomicBool>,
    volume: Arc<AtomicU32>,
    parec_child: Option<std::process::Child>,
    loopback_handle: Option<thread::JoinHandle<()>>,
    #[cfg(target_os = "macos")]
    macos_tap: Option<crate::audio::macos_loopback::MacosProcessTap>,
}

pub(crate) fn preprocess_samples(samples: &mut [f32]) {
    if samples.is_empty() {
        return;
    }
    // 1. Remove DC offset (subtract mean)
    let sum: f32 = samples.iter().sum();
    let mean = sum / samples.len() as f32;
    for x in samples.iter_mut() {
        *x -= mean;
    }

    // 2. Noise gate: if RMS is below threshold (~ -76.5 dB), zero out
    let sq_sum: f32 = samples.iter().map(|&x| x * x).sum();
    let rms = (sq_sum / samples.len() as f32).sqrt();
    if rms < 0.00015 {
        for x in samples.iter_mut() {
            *x = 0.0;
        }
    }
}

impl AudioPlayer {
    /// Create a new AudioPlayer for loopback capture (no loaded audio needed).
    pub fn new_for_loopback(
        sample_rate: u32,
        channels: u16,
        ring_buffer: Arc<Mutex<HeapRb<f32>>>,
        fft_prod: Arc<Mutex<HeapProd<f32>>>,
        fft_cons: HeapCons<f32>,
    ) -> Self {
        Self {
            stream: None,
            ring_buffer,
            fft_prod,
            fft_cons,
            fft_clear_flag: Arc::new(AtomicBool::new(false)),
            loaded_audio: None,
            sample_rate,
            channels,
            source_channels: channels,
            is_playing: false,
            is_paused: false,
            stop_flag: Arc::new(AtomicBool::new(false)),
            pause_flag: Arc::new(AtomicBool::new(false)),
            paused_ack: Arc::new(AtomicBool::new(false)),
            decode_handle: None,
            track_meta: None,
            track_ended: Arc::new(AtomicBool::new(false)),
            volume: Arc::new(AtomicU32::new(1.0f32.to_bits())),
            parec_child: None,
            loopback_handle: None,
            #[cfg(target_os = "macos")]
            macos_tap: None,
        }
    }

    /// Create a new AudioPlayer from loaded audio data.
    ///
    /// Creates a ring buffer (32768 frames) for cpal playback and a
    /// dedicated FFT snapshot buffer for main loop access.
    ///
    /// Output is always stereo (2 channels). Mono sources are upmixed
    /// in the decode thread. Source channel count is tracked internally
    /// for the upmix decision.
    pub fn new(loaded: LoadedAudio, track_meta: Option<TrackMeta>) -> Result<Self, PlayerError> {
        let source_channels = loaded.format.channels;
        let sample_rate = loaded.format.sample_rate;

        // Ring buffer sized to 65536 frames (~1.37s at 48000Hz stereo).
        // Larger buffer prevents underruns when resampling causes variable
        // output rates (device_rate != file_rate).
        let capacity = 65536;
        let ring_buffer = Arc::new(Mutex::new(HeapRb::<f32>::new(capacity)));

        // FFT snapshot ring buffer — lock-free SPSC.
        // Producer: cpal callback pushes resampled output.
        // Consumer: main loop pops for FFT analysis.
        let fft_rb = HeapRb::<f32>::new(FFT_SIZE * 2);
        let (fft_prod, fft_cons) = fft_rb.split();

        Ok(Self {
            stream: None,
            ring_buffer,
            fft_prod: Arc::new(Mutex::new(fft_prod)),
            fft_cons,
            fft_clear_flag: Arc::new(AtomicBool::new(false)),
            loaded_audio: Some(Arc::new(Mutex::new(loaded))),
            sample_rate,
            channels: 2,
            source_channels,
            is_playing: false,
            is_paused: false,
            stop_flag: Arc::new(AtomicBool::new(false)),
            pause_flag: Arc::new(AtomicBool::new(false)),
            paused_ack: Arc::new(AtomicBool::new(false)),
            decode_handle: None,
            track_meta,
            track_ended: Arc::new(AtomicBool::new(false)),
            volume: Arc::new(AtomicU32::new(1.0f32.to_bits())),
            parec_child: None,
            loopback_handle: None,
            #[cfg(target_os = "macos")]
            macos_tap: None,
        })
    }

    #[cfg(target_os = "linux")]
    fn is_wsl() -> bool {
        if std::env::var_os("WSL_DISTRO_NAME").is_some()
            || std::env::var_os("WSL_INTEROP").is_some()
        {
            return true;
        }
        if let Ok(contents) = std::fs::read_to_string("/proc/sys/kernel/osrelease") {
            let lower = contents.to_lowercase();
            if lower.contains("microsoft") || lower.contains("wsl") {
                return true;
            }
        }
        false
    }

    /// Start loopback capture from the default output device.
    ///
    /// - Linux (PulseAudio/PipeWire): uses `pactl` + `parec` on the default sink's monitor source.
    /// - macOS: uses native CoreAudio Process Tap (`AudioHardwareCreateProcessTap`, macOS 14.2+),
    ///   falling back to a virtual loopback input driver (e.g. BlackHole) if unavailable or denied.
    /// - Windows: builds a cpal WASAPI loopback input stream directly on the default output device.
    pub fn start_loopback(&mut self) -> Result<(), PlayerError> {
        let host = cpal::default_host();

        #[cfg(target_os = "macos")]
        {
            self.start_macos_loopback(&host)
        }

        #[cfg(not(target_os = "macos"))]
        {
            // On WSL, Windows host loopback is not bridged due to virtualization
            // limitations — fail fast before probing ALSA output devices.
            #[cfg(target_os = "linux")]
            if Self::is_wsl() {
                return Err(PlayerError::LoopbackUnsupportedWsl);
            }

            let output_device = host.default_output_device().ok_or(PlayerError::NoDevice)?;

            let output_name = output_device
                .description()
                .map(|d| d.to_string())
                .unwrap_or_else(|_| "<unknown>".to_string());

            tracing::info!(
                "Starting loopback capture from default output device: {}",
                output_name
            );

            // Linux: use PulseAudio/PipeWire monitor source via parec.
            #[cfg(target_os = "linux")]
            {
                let config = output_device
                    .default_output_config()
                    .map(|c| {
                        let cfg: cpal::StreamConfig = c.into();
                        cfg
                    })
                    .map_err(|e| PlayerError::BuildStream(e.to_string()))?;

                self.start_linux_loopback(config.sample_rate, config.channels)
            }

            // Windows: build WASAPI loopback input stream directly on output device.
            #[cfg(not(target_os = "linux"))]
            self.try_loopback_on_device(&output_device)
        }
    }

    /// macOS system audio loopback via CoreAudio Process Tap (macOS 14.2+),
    /// with graceful fallback to virtual loopback drivers (e.g. BlackHole).
    #[cfg(target_os = "macos")]
    fn start_macos_loopback(&mut self, host: &cpal::Host) -> Result<(), PlayerError> {
        use crate::audio::macos_loopback::{
            MacosProcessTap, find_virtual_loopback_input_device, permission_help_message,
        };

        tracing::info!("Starting macOS native system audio loopback (CoreAudio Process Tap)");
        match MacosProcessTap::start(self.fft_prod.clone()) {
            Ok(tap) => {
                self.sample_rate = tap.sample_rate();
                self.channels = tap.channels();
                self.macos_tap = Some(tap);
                self.is_playing = true;
                self.is_paused = false;
                Ok(())
            }
            Err(tap_err) => {
                tracing::warn!(
                    "Native macOS Process Tap unavailable ({}); checking for virtual loopback driver",
                    tap_err
                );
                if let Some((dev, name)) = find_virtual_loopback_input_device(host) {
                    tracing::info!(
                        "Falling back to macOS virtual loopback input device: {}",
                        name
                    );
                    return self.try_loopback_on_device(&dev);
                }
                Err(PlayerError::Config(permission_help_message(
                    &tap_err, "g-viz",
                )))
            }
        }
    }

    /// Start microphone input capture from the default input device.
    ///
    /// On Linux (PulseAudio/PipeWire) this uses `pactl` to find the default
    /// source and `parec` to capture from it. On Windows/macOS, uses cpal
    /// input stream on the default input device.
    pub fn start_mic_input(&mut self) -> Result<(), PlayerError> {
        let host = cpal::default_host();
        let input_device = host
            .default_input_device()
            .ok_or(PlayerError::NoInputDevice)?;

        let input_name = input_device
            .description()
            .map(|d| d.to_string())
            .unwrap_or_else(|_| "<unknown>".to_string());

        tracing::info!(
            "Starting mic input capture from default input device: {}",
            input_name
        );

        // Linux: use PulseAudio default source via parec.
        // On WSL2, bypass parec/pactl and use cpal directly.
        #[cfg(target_os = "linux")]
        {
            if Self::is_wsl() {
                self.try_mic_input_on_device(&input_device)
            } else {
                let config = input_device
                    .default_input_config()
                    .map(|c| {
                        let cfg: cpal::StreamConfig = c.into();
                        cfg
                    })
                    .map_err(|e| PlayerError::BuildStream(e.to_string()))?;

                self.start_linux_mic_input(config.sample_rate, config.channels)
            }
        }

        // Windows/macOS: build input stream directly on input device.
        #[cfg(not(target_os = "linux"))]
        self.try_mic_input_on_device(&input_device)
    }

    /// Linux loopback via PulseAudio/PipeWire monitor source.
    ///
    /// Runs `pactl list sources short` to find the monitor source for the default
    /// sink, then spawns `parec` to capture raw float32 audio from it.
    #[cfg(target_os = "linux")]
    fn start_linux_loopback(&mut self, sample_rate: u32, channels: u16) -> Result<(), PlayerError> {
        use std::io::Read;

        // Get the default PulseAudio sink name.
        let sink_output = std::process::Command::new("pactl")
            .args(["get-default-sink"])
            .output()
            .map_err(|e| PlayerError::BuildStream(format!("pactl not found: {}", e)))?;

        if !sink_output.status.success() {
            return Err(PlayerError::BuildStream(
                "pactl get-default-sink failed".to_string(),
            ));
        }

        let sink_name = String::from_utf8_lossy(&sink_output.stdout)
            .trim()
            .to_string();

        tracing::info!("Default PulseAudio sink: {}", sink_name);

        // List sources and find the monitor for this sink.
        let sources_output = std::process::Command::new("pactl")
            .args(["list", "sources", "short"])
            .output()
            .map_err(|e| PlayerError::BuildStream(format!("pactl list sources: {}", e)))?;

        let sources_stdout = String::from_utf8_lossy(&sources_output.stdout);

        // pactl list sources short format:
        //   index   name    driver   sample_spec   channels   state   description
        // The source name is the second whitespace-delimited field.
        let monitor_source = sources_stdout
            .lines()
            .find(|line| {
                let lower = line.to_lowercase();
                lower.contains(&sink_name.to_lowercase()) && lower.contains("monitor")
            })
            .and_then(|line| line.split_whitespace().nth(1))
            .map(|s| s.to_string());

        let monitor_source = match monitor_source {
            Some(s) => s,
            None => {
                tracing::warn!(
                    "No monitor source found for sink '{}' — falling back to cpal",
                    sink_name
                );
                // Fall back to cpal direct (may capture mic, but better than nothing).
                let device = cpal::default_host()
                    .default_output_device()
                    .ok_or(PlayerError::NoDevice)?;
                return self.try_loopback_on_device(&device);
            }
        };

        tracing::info!("Using PulseAudio monitor source: {}", monitor_source);

        // Spawn parec to capture raw float32 audio from the monitor source.
        // We specify --latency-msec=20 to prevent high default buffer latency which
        // would cause audio data to be passed in large bursts/pulses.
        let mut child = std::process::Command::new("parec")
            .args([
                "--device",
                &monitor_source,
                "--format",
                "float32le",
                "--rate",
                &sample_rate.to_string(),
                "--channels",
                &channels.to_string(),
                "--raw",
                "--latency-msec=20",
            ])
            .stdout(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| PlayerError::BuildStream(format!("parec spawn failed: {}", e)))?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| PlayerError::BuildStream("parec: no stdout".to_string()))?;

        let fft_prod = self.fft_prod.clone();

        // Spawn a reader thread that converts parec's raw float32 output
        // and pushes samples into the FFT ring buffer.
        let handle = thread::spawn(move || {
            let mut reader = stdout;
            let mut buf = [0u8; 8192];
            let mut leftover = Vec::new();
            loop {
                match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        let mut data = &buf[..n];
                        let temp;
                        if !leftover.is_empty() {
                            leftover.extend_from_slice(data);
                            temp = std::mem::take(&mut leftover);
                            data = &temp;
                        }

                        let num_bytes = data.len();
                        let exact_len = num_bytes - (num_bytes % 4);

                        let mut samples: Vec<f32> = data[..exact_len]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();

                        if exact_len < num_bytes {
                            leftover.extend_from_slice(&data[exact_len..]);
                        }

                        preprocess_samples(&mut samples);

                        if let Ok(mut prod) = fft_prod.lock() {
                            let _ = prod.push_slice(&samples);
                        }
                    }
                    Err(_) => break,
                }
            }
        });

        self.parec_child = Some(child);
        self.loopback_handle = Some(handle);
        self.sample_rate = sample_rate;
        self.channels = channels;
        self.is_playing = true;

        Ok(())
    }

    /// Linux mic input via PulseAudio default source.
    ///
    /// Runs `pactl get-default-source` to find the default source,
    /// then spawns `parec` to capture raw float32 audio from it.
    #[cfg(target_os = "linux")]
    fn start_linux_mic_input(
        &mut self,
        sample_rate: u32,
        channels: u16,
    ) -> Result<(), PlayerError> {
        use std::io::Read;

        // Get the default PulseAudio source name.
        let source_output = std::process::Command::new("pactl")
            .args(["get-default-source"])
            .output()
            .map_err(|e| PlayerError::BuildStream(format!("pactl not found: {}", e)))?;

        if !source_output.status.success() {
            return Err(PlayerError::BuildStream(
                "pactl get-default-source failed".to_string(),
            ));
        }

        let source_name = String::from_utf8_lossy(&source_output.stdout)
            .trim()
            .to_string();

        tracing::info!("Default PulseAudio source: {}", source_name);

        // Spawn parec to capture raw float32 audio from the default source.
        let mut child = std::process::Command::new("parec")
            .args([
                "--device",
                &source_name,
                "--format",
                "float32le",
                "--rate",
                &sample_rate.to_string(),
                "--channels",
                &channels.to_string(),
                "--raw",
                "--latency-msec=20",
            ])
            .stdout(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| PlayerError::BuildStream(format!("parec spawn failed: {}", e)))?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| PlayerError::BuildStream("parec: no stdout".to_string()))?;

        let fft_prod = self.fft_prod.clone();

        // Spawn a reader thread that converts parec's raw float32 output
        // and pushes samples into the FFT ring buffer.
        let handle = thread::spawn(move || {
            let mut reader = stdout;
            let mut buf = [0u8; 8192];
            let mut leftover = Vec::new();
            loop {
                match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        let mut data = &buf[..n];
                        let temp;
                        if !leftover.is_empty() {
                            leftover.extend_from_slice(data);
                            temp = std::mem::take(&mut leftover);
                            data = &temp;
                        }

                        let num_bytes = data.len();
                        let exact_len = num_bytes - (num_bytes % 4);

                        let mut samples: Vec<f32> = data[..exact_len]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();

                        if exact_len < num_bytes {
                            leftover.extend_from_slice(&data[exact_len..]);
                        }

                        preprocess_samples(&mut samples);

                        if let Ok(mut prod) = fft_prod.lock() {
                            let _ = prod.push_slice(&samples);
                        }
                    }
                    Err(_) => break,
                }
            }
        });

        self.parec_child = Some(child);
        self.loopback_handle = Some(handle);
        self.sample_rate = sample_rate;
        self.channels = channels;
        self.is_playing = true;

        Ok(())
    }

    /// Build an input stream on the given device for loopback capture.
    ///
    /// Used for the direct output-device path (Windows WASAPI loopback).
    /// On Windows, we must query the output config (not input config) because
    /// the output device has no default input config. cpal's WASAPI backend
    /// activates loopback mode when building an input stream on an output device.
    fn try_loopback_on_device(&mut self, device: &cpal::Device) -> Result<(), PlayerError> {
        #[cfg(target_os = "windows")]
        let config = device
            .default_output_config()
            .map(|c| {
                let cfg: cpal::StreamConfig = c.into();
                cfg
            })
            .map_err(|e| PlayerError::BuildStream(e.to_string()))?;

        #[cfg(not(target_os = "windows"))]
        let config = device
            .default_input_config()
            .map(|c| {
                let cfg: cpal::StreamConfig = c.into();
                cfg
            })
            .map_err(|e| PlayerError::BuildStream(e.to_string()))?;

        tracing::info!(
            "Loopback config: {}ch, {}Hz",
            config.channels,
            config.sample_rate
        );

        fn on_error(err: cpal::StreamError) {
            tracing::error!("cpal loopback stream error: {}", err);
        }

        let sample_rate = config.sample_rate;
        let channels = config.channels;
        let fft_prod_cb = self.fft_prod.clone();

        let stream = device
            .build_input_stream::<f32, _, _>(
                &config,
                move |input: &[f32], _: &cpal::InputCallbackInfo| {
                    let mut samples = input.to_vec();
                    preprocess_samples(&mut samples);
                    if let Ok(mut prod) = fft_prod_cb.lock() {
                        let _ = prod.push_slice(&samples);
                    }
                },
                on_error,
                None,
            )
            .map_err(|e| PlayerError::BuildStream(e.to_string()))?;

        stream
            .play()
            .map_err(|e| PlayerError::PlayStream(e.to_string()))?;

        self.stream = Some(stream);
        self.is_playing = true;
        self.is_paused = false;
        self.sample_rate = sample_rate;
        self.channels = channels;

        Ok(())
    }

    /// Build an input stream on the given device for mic capture.
    ///
    /// Used for Windows/macOS direct input-device path.
    #[allow(dead_code)]
    fn try_mic_input_on_device(&mut self, device: &cpal::Device) -> Result<(), PlayerError> {
        let config = device
            .default_input_config()
            .map(|c| {
                let cfg: cpal::StreamConfig = c.into();
                cfg
            })
            .map_err(|e| PlayerError::BuildStream(e.to_string()))?;

        tracing::info!(
            "Mic input config: {}ch, {}Hz",
            config.channels,
            config.sample_rate
        );

        fn on_error(err: cpal::StreamError) {
            tracing::error!("cpal mic input stream error: {}", err);
        }

        let sample_rate = config.sample_rate;
        let channels = config.channels;
        let fft_prod_cb = self.fft_prod.clone();

        let stream = device
            .build_input_stream::<f32, _, _>(
                &config,
                move |input: &[f32], _: &cpal::InputCallbackInfo| {
                    let mut samples = input.to_vec();
                    preprocess_samples(&mut samples);
                    if let Ok(mut prod) = fft_prod_cb.lock() {
                        let _ = prod.push_slice(&samples);
                    }
                },
                on_error,
                None,
            )
            .map_err(|e| PlayerError::BuildStream(e.to_string()))?;

        stream
            .play()
            .map_err(|e| PlayerError::PlayStream(e.to_string()))?;

        self.stream = Some(stream);
        self.is_playing = true;
        self.is_paused = false;
        self.sample_rate = sample_rate;
        self.channels = channels;

        Ok(())
    }

    /// Start playback.
    ///
    /// Opens a cpal output stream with F32 sample format (per Pitfall 5),
    /// spawns a background decode thread, and starts the stream.
    ///
    /// If the stream already exists (resume from pause), just clears pause flag.
    pub fn play(&mut self) -> Result<(), PlayerError> {
        // Case 2: Resume from pause (stream already exists)
        if self.stream.is_some() {
            self.pause_flag.store(false, Ordering::Release);
            if let Some(ref stream) = self.stream {
                let _ = stream.play();
            }
            self.is_playing = true;
            self.is_paused = false;
            return Ok(());
        }

        // Case 1: First play — get default output device
        let host = cpal::default_host();
        let device = host.default_output_device().ok_or(PlayerError::NoDevice)?;

        tracing::info!(
            "AudioPlayer::play file format: {}ch, {}Hz, {} total samples",
            self.channels,
            self.sample_rate,
            self.loaded_audio
                .as_ref()
                .map(|a| a.lock().unwrap_or_else(|e| e.into_inner()).total_samples)
                .unwrap_or(0)
        );

        let config = cpal::StreamConfig {
            channels: 2,
            sample_rate: self.sample_rate,
            buffer_size: cpal::BufferSize::Default,
        };
        tracing::info!(
            "cpal requested config: {}ch (forced stereo), {}Hz",
            config.channels,
            config.sample_rate
        );

        fn on_error(err: cpal::StreamError) {
            tracing::error!("cpal audio stream error: {}", err);
        }

        let (stream, device_rate) = {
            let rb = self.ring_buffer.clone();
            let fft_prod_cb = self.fft_prod.clone();
            let volume_cb = self.volume.clone();
            let cb = move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                if let Ok(mut g) = rb.lock() {
                    let popped = g.pop_slice(data);
                    for sample in &mut data[popped..] {
                        *sample = 0.0;
                    }
                }
                if let Ok(mut prod) = fft_prod_cb.lock() {
                    let _ = prod.push_slice(data);
                }
                let vol = f32::from_bits(volume_cb.load(Ordering::Relaxed));
                for sample in data.iter_mut() {
                    *sample *= vol;
                }
            };
            match device.build_output_stream::<f32, _, _>(&config, cb, on_error, None) {
                Ok(s) => (s, config.sample_rate),
                Err(e1) => {
                    tracing::warn!("failed with file config ({}): trying device default", e1);
                    let default = device.default_output_config().map_err(|e2| {
                        PlayerError::BuildStream(format!(
                            "exact config ({e1}), default config ({e2})"
                        ))
                    })?;
                    let default_cfg: cpal::StreamConfig = default.into();
                    tracing::warn!(
                        "using device default: {}ch, {}Hz",
                        default_cfg.channels,
                        default_cfg.sample_rate
                    );
                    let dr = default_cfg.sample_rate;
                    let rb2 = self.ring_buffer.clone();
                    let fft_prod_cb2 = self.fft_prod.clone();
                    let volume_cb2 = self.volume.clone();
                    let cb2 = move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                        if let Ok(mut g) = rb2.lock() {
                            let popped = g.pop_slice(data);
                            for sample in &mut data[popped..] {
                                *sample = 0.0;
                            }
                        }
                        if let Ok(mut prod) = fft_prod_cb2.lock() {
                            let _ = prod.push_slice(data);
                        }
                        let vol = f32::from_bits(volume_cb2.load(Ordering::Relaxed));
                        for sample in data.iter_mut() {
                            *sample *= vol;
                        }
                    };
                    let s = device
                        .build_output_stream::<f32, _, _>(&default_cfg, cb2, on_error, None)
                        .map_err(|e| PlayerError::BuildStream(e.to_string()))?;
                    (s, dr)
                }
            }
        };

        stream
            .play()
            .map_err(|e| PlayerError::PlayStream(e.to_string()))?;

        // === Spawn background decode thread ===
        // Takes Arc clones of ring buffer, loaded_audio, and atomics for thread safety.
        // Thread lifecycle: runs while stop_flag is false; pauses when pause_flag is true.
        let rb = self.ring_buffer.clone();
        let fft_clear = self.fft_clear_flag.clone();
        let loaded = self
            .loaded_audio
            .as_ref()
            .ok_or_else(|| PlayerError::Config("No audio loaded before play()".to_string()))?
            .clone();
        let stop = self.stop_flag.clone();
        let pause = self.pause_flag.clone();
        let paused_ack = self.paused_ack.clone();
        let track_ended_flag = self.track_ended.clone();

        let num_ch = self.source_channels;
        let is_mono = num_ch == 1;
        let file_rate = self.sample_rate;

        self.decode_handle = Some(thread::spawn(move || {
            track_ended_flag.store(false, Ordering::Release);
            // chunk_frames=1024 is format-agnostic. Each packet is ~23ms of audio
            // (1024 frames / 44100 Hz). Larger chunks reduce sleep granularity
            // error on Windows (1ms timer) and smooth resampler output timing.
            let chunk_frames = 1024usize;
            let mut accumulated: Vec<f32> = Vec::with_capacity(4096 * 2);
            let mut out_buf: Vec<f32> = Vec::with_capacity(4096 * 2);
            let mut clamped: Vec<f32> = Vec::with_capacity(4096 * 2);
            let mut stereo_buf: Vec<f32> = Vec::with_capacity(4096 * 2);
            let mut pacing_start = std::time::Instant::now();

            let mut resampler = if device_rate != file_rate {
                Some(
                    Fft::<f32>::new(
                        file_rate as usize,
                        device_rate as usize,
                        chunk_frames,
                        2,
                        2,
                        FixedSync::Input,
                    )
                    .expect("FFT resampler init"),
                )
            } else {
                None
            };

            // Track total output frames for real-time pacing.
            // When resampling, output frames != input frames.
            // Sleep must be based on OUTPUT duration (device_rate), not
            // INPUT duration (file_rate), otherwise upsampling causes
            // buffer underruns (clicking) since output plays longer.
            let mut total_output_frames: u64 = 0;
            let mut resumed = false;

            loop {
                // Check stop flag at top of loop
                if stop.load(Ordering::Acquire) {
                    break;
                }

                // Signal pause acknowledgment for seek synchronization (WR-05)
                while pause.load(Ordering::Acquire) {
                    paused_ack.store(true, Ordering::Release);
                    if stop.load(Ordering::Acquire) {
                        paused_ack.store(false, Ordering::Release);
                        return;
                    }
                    resumed = true;
                    thread::sleep(Duration::from_millis(1)); // tighter spin for faster ack
                }

                if resumed {
                    // Clear acknowledgment when resuming
                    paused_ack.store(false, Ordering::Release);
                    // Reset pacing after seek to prevent wall-clock drift.
                    // During pause, wall time keeps ticking but no audio accumulates.
                    // Without reset, resume would cause a massive sleep burst (speed-up).
                    total_output_frames = 0;
                    pacing_start = std::time::Instant::now();
                    // Clear accumulated frames after seek
                    accumulated.clear();
                    resumed = false;
                }

                if stop.load(Ordering::Acquire) {
                    break;
                }

                // Read next chunk of samples from the loaded backend
                let next_chunk_res = panic::catch_unwind(AssertUnwindSafe(|| {
                    let mut audio = loaded.lock().unwrap_or_else(|e| e.into_inner());
                    audio.backend.next_chunk(chunk_frames)
                }));

                let samples_opt = match next_chunk_res {
                    Ok(Ok(s)) => s,
                    Ok(Err(e)) => {
                        tracing::error!("Decode error: {}", e);
                        track_ended_flag.store(true, Ordering::Release);
                        fft_clear.store(true, Ordering::Release);
                        None
                    }
                    Err(panic_info) => {
                        let msg = if let Some(s) = panic_info.downcast_ref::<&str>() {
                            s.to_string()
                        } else if let Some(s) = panic_info.downcast_ref::<String>() {
                            s.clone()
                        } else {
                            "unknown panic".to_string()
                        };
                        tracing::warn!("Decoder panic: {}", msg);
                        None
                    }
                };

                let samples = match samples_opt {
                    Some(s) => s,
                    None => {
                        track_ended_flag.store(true, Ordering::SeqCst);
                        fft_clear.store(true, Ordering::Release);
                        break; // End of stream — exit decode loop
                    }
                };

                // Skip empty decoded samples (trailing/malformed packets).
                // Pushing zeros causes silence that displaces valid audio.
                let samples_len = samples.len();
                if samples_len == 0 {
                    continue;
                }

                // Mono-to-stereo upmix: duplicate each sample so the output is
                // always stereo interleaved, matching the cpal output config.
                let samples = if is_mono {
                    stereo_buf.clear();
                    stereo_buf.extend(samples.iter().flat_map(|&s| [s, s]));
                    &stereo_buf[..]
                } else {
                    samples.as_ref()
                };

                // Resample and push to ring buffer
                if let Some(ref mut resampler) = resampler {
                    let ch = 2;
                    accumulated.extend(samples);
                    let mut cycle_output_frames = 0u64;
                    // Process full chunks only. chunk_frames=1024 is format-agnostic,
                    // producing ~23ms audio chunks for smooth real-time pacing.
                    let mut needed = resampler.input_frames_next();
                    while accumulated.len() >= needed * ch {
                        let chunk_len = needed * ch;
                        let max_output = resampler.output_frames_max();
                        out_buf.resize(max_output * ch, 0.0);
                        let process_result = {
                            let input = InterleavedSlice::new(
                                &accumulated[..chunk_len],
                                ch,
                                needed,
                            )
                            .expect(
                                "InterleavedSlice::new: valid params (ch, needed are hardcoded)",
                            );
                            let mut output =
                                InterleavedSlice::new_mut(&mut out_buf, ch, max_output).expect("InterleavedSlice::new_mut: valid params (ch, max_output are hardcoded)");
                            resampler.process_into_buffer(&input, &mut output, None)
                        };
                        accumulated.drain(..chunk_len);
                        if let Ok((_in_frames, out_frames)) = process_result {
                            clamped.clear();
                            clamped.extend(
                                out_buf[..(out_frames * ch)]
                                    .iter()
                                    .map(|s| s.clamp(-1.0, 1.0)),
                            );
                            // Push samples to ring buffer.
                            // With larger buffer (65536 frames) and pacing at device_rate,
                            // full buffer is rare. Yield and short sleep on backpressure.
                            let mut offset = 0;
                            while offset < clamped.len() {
                                if let Ok(mut g) = rb.lock() {
                                    let pushed = g.push_slice(&clamped[offset..]);
                                    offset += pushed;
                                }
                                if offset < clamped.len() {
                                    std::thread::sleep(std::time::Duration::from_millis(2));
                                }
                            }
                            cycle_output_frames += out_frames as u64;
                        }
                        needed = resampler.input_frames_next();
                    }
                    total_output_frames += cycle_output_frames;
                } else {
                    // Same rate — push decoded samples directly.
                    clamped.clear();
                    clamped.extend(samples.iter().map(|s| s.clamp(-1.0, 1.0)));
                    let mut offset = 0;
                    while offset < clamped.len() {
                        if let Ok(mut g) = rb.lock() {
                            let pushed = g.push_slice(&clamped[offset..]);
                            offset += pushed;
                        }
                        if offset < clamped.len() {
                            std::thread::sleep(std::time::Duration::from_millis(2));
                        }
                    }
                    total_output_frames += clamped.len() as u64 / 2;
                }

                // Real-time pacing: sleep so the decode thread runs at audio rate.
                // total_output_frames tracks per-channel frames at device_rate.
                // Sleep based on device_rate so output audio duration = frames / device_rate.
                let output_audio_secs = total_output_frames as f64 / device_rate as f64;
                let wall_secs = pacing_start.elapsed().as_secs_f64();
                if wall_secs < output_audio_secs {
                    thread::sleep(Duration::from_secs_f64(output_audio_secs - wall_secs));
                }
            }
        }));

        self.stream = Some(stream);
        self.is_playing = true;
        self.is_paused = false;

        Ok(())
    }

    /// Pause playback.
    ///
    /// Signals the decode thread to pause and pauses the cpal stream.
    pub fn pause(&mut self) {
        if self.is_playing && !self.is_paused {
            self.pause_flag.store(true, Ordering::Release);
            if let Some(ref stream) = self.stream {
                let _ = stream.pause();
            }
            self.is_paused = true;
            self.is_playing = false;

            // Clear FFT snapshot ring buffer on pause
            self.fft_cons.clear();
        }
    }

    /// Stop playback and clear ring buffer.
    ///
    /// Signals the decode thread to exit and drops its handle (thread detaches
    /// and exits on its own), then drops the cpal stream and clears the ring buffer.
    pub fn stop(&mut self) {
        // Signal decode thread to exit
        self.stop_flag.store(true, Ordering::Release);

        // Drop the handle — thread detaches and exits on its own within ~23ms
        self.decode_handle.take();

        // Pause and drop cpal stream
        if let Some(ref stream) = self.stream {
            let _ = stream.pause();
        }
        self.stream = None;

        // Tear down macOS CoreAudio Process Tap (if active)
        #[cfg(target_os = "macos")]
        {
            self.macos_tap = None;
        }

        // Kill parec process (Linux loopback) and join reader thread
        if let Some(mut child) = self.parec_child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        self.loopback_handle.take();

        // Clear ring buffer
        if let Ok(mut rb) = self.ring_buffer.lock() {
            rb.clear();
        }

        // Clear FFT snapshot ring buffer on stop
        self.fft_cons.clear();

        self.is_playing = false;
        self.is_paused = false;

        // Reset stop_flag for potential future recreation
        self.stop_flag.store(false, Ordering::Release);

        // Clear pause state so a subsequent play() on this player
        // (or a re-spawned decode thread) doesn't immediately spin in
        // the pause loop. (See decode_thread loop: while pause.load()...)
        self.pause_flag.store(false, Ordering::Release);
        self.paused_ack.store(false, Ordering::Release);
    }

    /// Return true if currently playing.
    pub fn is_playing(&self) -> bool {
        self.is_playing
    }

    /// Return true if currently paused.
    pub fn is_paused(&self) -> bool {
        self.is_paused
    }

    /// Return reference to ring buffer for decoder access.
    /// The decoder can lock this and call try_push() to feed samples.
    pub fn ring_buffer(&self) -> Arc<Mutex<HeapRb<f32>>> {
        self.ring_buffer.clone()
    }

    /// Return reference to FFT snapshot ring buffer consumer.
    /// The main loop reads from this for FFT analysis.
    pub fn fft_consumer_len(&self) -> usize {
        self.fft_cons.occupied_len()
    }

    /// Pop samples from the FFT ring buffer into the provided slice.
    /// Returns the number of samples actually popped.
    pub fn fft_consumer_pop(&mut self, buf: &mut [f32]) -> usize {
        self.fft_cons.pop_slice(buf)
    }

    /// Drain all samples from the FFT ring buffer.
    pub fn fft_consumer_drain(&mut self) {
        self.fft_cons.clear();
    }

    /// Check if the decode thread requested an FFT buffer clear.
    pub fn take_fft_clear_flag(&self) -> bool {
        self.fft_clear_flag.swap(false, Ordering::Acquire)
    }

    /// Check if the track has ended (EOF or decode error).
    pub fn has_track_ended(&self) -> bool {
        self.track_ended.load(Ordering::Acquire)
    }

    /// Get the sample rate.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Get the number of output channels (always 2 — stereo).
    /// Use this for FFT buffer de-interleaving and visualization logic.
    /// Source channel count (mono vs stereo) is handled internally during decode.
    pub fn channels(&self) -> u16 {
        self.channels
    }

    /// Get the track metadata.
    pub fn get_track_meta(&self) -> Option<TrackMeta> {
        self.track_meta.clone()
    }

    /// Get current volume level (0.0 to 1.0).
    pub fn volume(&self) -> f32 {
        f32::from_bits(self.volume.load(Ordering::Relaxed))
    }

    /// Set volume level (clamped to 0.0 ..= 1.0).
    pub fn set_volume(&mut self, volume: f32) {
        let clamped = volume.clamp(0.0, 1.0);
        self.volume.store(clamped.to_bits(), Ordering::Release);
    }

    /// Seek playback to the specified target time and return the actual playback time reached.
    ///
    /// This will, if the decode thread is running, pause the decode thread and wait for its
    /// acknowledgment, perform an accurate seek via Symphonia, reset the decoder, flush the
    /// ring buffer to prevent stale samples from playing, and clear the `track_ended` flag.
    /// The decode thread's pause state is restored to the player's prior `is_paused` state
    /// after the seek (even on error).
    ///
    /// # Returns
    ///
    /// The actual playback position reached as a `Duration`.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use gviz_viz::audio::{AudioPlayer, SeekTarget};
    /// // `player` is a mutable `AudioPlayer` with loaded audio.
    /// let target = SeekTarget { position: std::time::Duration::from_secs(1) };
    /// // Seek to 1 second position - actual implementation requires AudioPlayer instance
    /// let _ = target;
    /// ```
    pub fn seek(&mut self, target: SeekTarget) -> Result<Duration, SeekError> {
        // Pause decode thread and wait for acknowledgment (WR-05)
        // Replaces blind 5ms sleep with proper synchronization.
        // Only wait if the decode thread is running and track hasn't ended.
        let thread_running = self.decode_handle.is_some() && !self.has_track_ended();
        if thread_running {
            self.pause_flag.store(true, Ordering::Release);
            while !self.paused_ack.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(1));
            }
        }

        let result = (|| -> Result<Duration, SeekError> {
            let loaded = self
                .loaded_audio
                .as_ref()
                .ok_or_else(|| SeekError::DecodeError("no audio loaded".to_string()))?;

            let mut audio = loaded
                .lock()
                .map_err(|e| SeekError::DecodeError(e.to_string()))?;

            // Validate target position
            let total_secs = audio.format.total_samples as f64 / audio.format.sample_rate as f64;
            if target.position.as_secs_f64() > total_secs && audio.format.total_samples > 0 {
                return Err(SeekError::InvalidPosition);
            }

            let actual_duration = audio.backend.seek(target.position)?;
            drop(audio); // Release loaded lock before clearing ring buffer

            // Flush ring buffer (prevents stale samples from playing)
            if let Ok(mut rb) = self.ring_buffer.lock() {
                rb.clear();
            }

            // Reset track_ended flag since we seeked to a new valid position
            self.track_ended.store(false, Ordering::Release);

            Ok(actual_duration)
        })();

        // CRITICAL: always resume decode thread if it was running, even on seek failure
        if thread_running {
            self.pause_flag.store(self.is_paused, Ordering::Release);
        }

        result
    }
}

impl Drop for AudioPlayer {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(handle) = self.decode_handle.take() {
            let _ = handle.join();
        }
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::loader::{AudioLoader, LoadedAudio};
    use rubato::{Fft, FixedSync};
    use std::path::Path;

    /// Write a minimal valid PCM WAV file to the given path.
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

    /// Create a LoadedAudio from a synthetic WAV file for testing.
    fn create_loaded_audio() -> LoadedAudio {
        use std::sync::atomic::{AtomicU32, Ordering};
        static TEST_COUNTER: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gviz_test_player_{}",
            TEST_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("test_player.wav");

        write_test_wav(&path, 44100, 1).expect("failed to write test WAV");

        let loader = AudioLoader::new();
        let result = loader.load(path.to_str().unwrap());
        let (loaded, _meta) = result.expect("failed to load test WAV");

        // Clean up temp files
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);

        loaded
    }

    #[test]
    fn test_rubato_resampler_init_44100_to_48000() {
        let result = Fft::<f32>::new(44100, 48000, 1024, 1, 1, FixedSync::Input);
        assert!(
            result.is_ok(),
            "resampler upsample 44100->48000 should succeed"
        );
    }

    #[test]
    fn test_rubato_resampler_init_same_rate() {
        let result = Fft::<f32>::new(44100, 44100, 1024, 2, 2, FixedSync::Input);
        assert!(
            result.is_ok(),
            "resampler same rate 44100<->44100 should succeed"
        );
    }

    #[test]
    fn test_rubato_resampler_init_downsample() {
        let result = Fft::<f32>::new(48000, 44100, 512, 2, 2, FixedSync::Input);
        assert!(
            result.is_ok(),
            "resampler downsample 48000->44100 should succeed"
        );
    }

    #[test]
    fn test_audio_player_construction() {
        let loaded = create_loaded_audio();
        let result = AudioPlayer::new(loaded, None);
        assert!(
            result.is_ok(),
            "AudioPlayer::new should succeed with valid LoadedAudio"
        );

        let player = result.unwrap();
        assert_eq!(player.sample_rate(), 44100, "sample_rate should be 44100");
        assert_eq!(player.channels(), 2, "channels should be 2");
        assert!(
            !player.is_playing(),
            "player should not be playing after construction"
        );
        assert!(
            !player.is_paused(),
            "player should not be paused after construction"
        );
        assert!(
            !player.has_track_ended(),
            "track should not have ended after construction"
        );
    }

    #[test]
    fn test_audio_player_play_behavior() {
        let loaded = create_loaded_audio();
        let mut player = AudioPlayer::new(loaded, None).expect("failed to create AudioPlayer");
        let result = player.play();

        if result.is_ok() {
            assert!(
                player.is_playing(),
                "player should be playing after successful play()"
            );
        } else {
            assert!(
                matches!(
                    result,
                    Err(PlayerError::NoDevice)
                        | Err(PlayerError::BuildStream(_))
                        | Err(PlayerError::PlayStream(_))
                ),
                "expected NoDevice, BuildStream, or PlayStream error on headless system, got: {:?}",
                result
            );
        }
    }

    #[test]
    fn test_seek_after_track_ended() {
        let loaded = create_loaded_audio();
        let mut player = AudioPlayer::new(loaded, None).expect("failed to create AudioPlayer");
        // Simulate track ended
        player.track_ended.store(true, Ordering::Release);
        assert!(player.has_track_ended());

        // Perform seek - should not hang
        let target = SeekTarget {
            position: Duration::from_millis(0),
        };
        let res = player.seek(target);
        assert!(res.is_ok());
        assert!(
            !player.has_track_ended(),
            "seeking should reset track ended flag"
        );
    }

    #[test]
    fn test_stop_clears_pause_state() {
        use ringbuf::{HeapRb, traits::*};
        use std::sync::atomic::Ordering;
        let ring = Arc::new(Mutex::new(HeapRb::<f32>::new(4096)));
        let fft_rb = HeapRb::<f32>::new(4096);
        let (fft_prod, fft_cons) = fft_rb.split();
        let fft_prod = Arc::new(Mutex::new(fft_prod));
        let mut player = AudioPlayer::new_for_loopback(48000, 2, ring, fft_prod, fft_cons);
        player.pause_flag.store(true, Ordering::Release);
        player.paused_ack.store(true, Ordering::Release);
        player.stop();
        assert!(
            !player.pause_flag.load(Ordering::Relaxed),
            "stop() must clear pause_flag"
        );
        assert!(
            !player.paused_ack.load(Ordering::Relaxed),
            "stop() must clear paused_ack"
        );
    }

    #[test]
    fn test_loopback_and_mic_capture() {
        use crate::audio::AudioEngine;

        // Headless Windows CI runners (Windows Server VMs without audio
        // endpoints/service) trigger STATUS_ACCESS_VIOLATION inside cpal's
        // WASAPI backend when probing capture devices. Keep running locally on
        // real Windows hosts and on Linux/macOS CI.
        if cfg!(target_os = "windows") && std::env::var_os("CI").is_some() {
            return;
        }

        // Test Loopback Capture
        let mut engine = AudioEngine::new();
        let res_loopback = engine.start_loopback();
        match res_loopback {
            Ok(()) => {
                assert!(
                    engine.is_playing(),
                    "Engine should be marked as playing for loopback"
                );
                engine.stop();
                assert!(
                    !engine.is_playing(),
                    "Engine should not be playing after stop"
                );
            }
            Err(e) => {
                // Headless/CI environments may not have audio devices or pactl/parec
                assert!(
                    matches!(
                        e,
                        PlayerError::NoDevice
                            | PlayerError::LoopbackUnsupportedWsl
                            | PlayerError::BuildStream(_)
                            | PlayerError::PlayStream(_)
                            | PlayerError::Config(_)
                    ),
                    "Unexpected loopback error: {:?}",
                    e
                );
            }
        }

        // Test Mic Capture
        let mut engine = AudioEngine::new();
        let res_mic = engine.start_mic_input();
        match res_mic {
            Ok(()) => {
                assert!(
                    engine.is_playing(),
                    "Engine should be marked as playing for mic input"
                );
                engine.stop();
                assert!(
                    !engine.is_playing(),
                    "Engine should not be playing after stop"
                );
            }
            Err(e) => {
                // Headless/CI environments may not have audio devices or pactl/parec
                assert!(
                    matches!(
                        e,
                        PlayerError::NoDevice
                            | PlayerError::NoInputDevice
                            | PlayerError::BuildStream(_)
                            | PlayerError::PlayStream(_)
                            | PlayerError::Config(_)
                    ),
                    "Unexpected mic error: {:?}",
                    e
                );
            }
        }
    }

    #[test]
    fn test_player_error_display_distinguishes_input_and_output() {
        assert_eq!(
            PlayerError::NoDevice.to_string(),
            "no audio output device available"
        );
        assert_eq!(
            PlayerError::NoInputDevice.to_string(),
            "no audio input device available"
        );
        assert!(
            PlayerError::LoopbackUnsupportedWsl
                .to_string()
                .contains("WSL")
        );
    }

    #[test]
    fn test_audio_player_volume() {
        let loaded = create_loaded_audio();
        let mut player = AudioPlayer::new(loaded, None).expect("failed to create AudioPlayer");
        assert!((player.volume() - 1.0).abs() < f32::EPSILON);

        player.set_volume(0.5);
        assert!((player.volume() - 0.5).abs() < f32::EPSILON);

        player.set_volume(1.5);
        assert!((player.volume() - 1.0).abs() < f32::EPSILON);

        player.set_volume(-0.5);
        assert!((player.volume() - 0.0).abs() < f32::EPSILON);
    }
}
