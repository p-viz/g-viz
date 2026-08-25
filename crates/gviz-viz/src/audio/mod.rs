pub mod loader;
pub mod player;
pub mod scan;
pub mod seek;
pub mod sid;
pub mod tracker;

pub use loader::{
    AudioDecoderBackend, AudioError, AudioFormat, AudioLoader, LoadedAudio, TrackMeta,
};
pub use player::{AudioPlayer, PlayerError};
pub use scan::*;
pub use seek::{SeekError, SeekTarget};
pub use sid::{
    SidBackend, SidHeader, SonglengthDb, find_songlengths_file, get_or_load_db,
    set_custom_songlengths_path,
};
pub use tracker::TrackerBackend;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use ringbuf::{HeapCons, HeapProd, HeapRb, traits::*};

/// Unified audio engine that orchestrates loading, playback, and seeking.
pub struct AudioEngine {
    loader: AudioLoader,
    player: Option<AudioPlayer>,
    dummy_buffer: Arc<Mutex<HeapRb<f32>>>,
    _dummy_fft_prod: Arc<Mutex<HeapProd<f32>>>,
    dummy_fft_cons: Option<HeapCons<f32>>,
}

impl AudioEngine {
    /// Create a new empty AudioEngine.
    pub fn new() -> Self {
        let fft_rb = HeapRb::<f32>::new(4096);
        let (dummy_fft_prod, dummy_fft_cons) = fft_rb.split();
        Self {
            loader: AudioLoader::new(),
            player: None,
            dummy_buffer: Arc::new(Mutex::new(HeapRb::<f32>::new(4096))),
            _dummy_fft_prod: Arc::new(Mutex::new(dummy_fft_prod)),
            dummy_fft_cons: Some(dummy_fft_cons),
        }
    }

    /// Load an audio file from the given filesystem path and prepare it for playback.
    ///
    /// This clears any existing player, decodes the file via the loader, creates an
    /// `AudioPlayer` for the decoded audio, stores that player on the engine, and
    /// returns the audio's `AudioFormat`. Loader errors are propagated; player
    /// construction failures are converted to `AudioError::Decode`.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use gviz_viz::audio::AudioEngine;
    /// let mut engine = AudioEngine::new();
    /// let format = engine.load("path/to/track.mp3").expect("failed to load audio");
    /// // `format` contains the loaded audio's format (sample rate, channels, etc.)
    /// ```
    pub fn load(&mut self, path: &str) -> Result<AudioFormat, AudioError> {
        // Clear current player first so we don't leave a stale player on failure
        self.player = None;

        let (loaded, meta) = self.loader.load(path)?;
        let format = loaded.format.clone();

        // Create player from loaded audio (moves loaded into player)
        let player =
            AudioPlayer::new(loaded, Some(meta)).map_err(|e| AudioError::Decode(e.to_string()))?;

        self.player = Some(player);

        Ok(format)
    }

    /// Start playback.
    pub fn play(&mut self) -> Result<(), PlayerError> {
        self.player
            .as_mut()
            .ok_or_else(|| PlayerError::Config("no audio loaded".to_string()))?
            .play()
    }

    /// Pause playback.
    pub fn pause(&mut self) {
        if let Some(ref mut player) = self.player {
            player.pause();
        }
    }

    /// Stop audio playback if a player is present.
    ///
    /// This is a no-op when no player has been created or loaded.
    ///
    /// # Examples
    ///
    /// ```
    /// use gviz_viz::audio::AudioEngine;
    /// let mut engine = AudioEngine::new();
    /// // safe to call even when nothing is loaded
    /// engine.stop();
    /// assert!(!engine.is_playing());
    /// ```
    pub fn stop(&mut self) {
        if let Some(ref mut player) = self.player {
            player.stop();
        }
    }

    /// Start loopback capture from the default output device.
    ///
    /// Creates an input stream on the default output device (WASAPI loopback on Windows)
    /// to capture system audio. No audio file needs to be loaded.
    pub fn start_loopback(&mut self) -> Result<(), PlayerError> {
        // Clear any existing player
        self.player = None;

        // Create a minimal AudioPlayer for loopback
        let sample_rate = 48000;
        let channels = 2;
        let capacity = 65536;
        let ring_buffer = Arc::new(Mutex::new(HeapRb::<f32>::new(capacity)));
        let fft_rb = HeapRb::<f32>::new(crate::fft::eq_bins::FFT_SIZE * 2);
        let (fft_prod, fft_cons) = fft_rb.split();
        let fft_prod = Arc::new(Mutex::new(fft_prod));

        let loopback_player =
            AudioPlayer::new_for_loopback(sample_rate, channels, ring_buffer, fft_prod, fft_cons);

        self.player = Some(loopback_player);
        self.player.as_mut().unwrap().start_loopback()
    }

    /// Start microphone input capture from the default input device.
    ///
    /// Creates an input stream on the default input device to capture
    /// microphone audio. No audio file needs to be loaded.
    pub fn start_mic_input(&mut self) -> Result<(), PlayerError> {
        // Clear any existing player
        self.player = None;

        // Create a minimal AudioPlayer for mic input
        let sample_rate = 48000;
        let channels = 2;
        let capacity = 65536;
        let ring_buffer = Arc::new(Mutex::new(HeapRb::<f32>::new(capacity)));
        let fft_rb = HeapRb::<f32>::new(crate::fft::eq_bins::FFT_SIZE * 2);
        let (fft_prod, fft_cons) = fft_rb.split();
        let fft_prod = Arc::new(Mutex::new(fft_prod));

        let mic_player =
            AudioPlayer::new_for_loopback(sample_rate, channels, ring_buffer, fft_prod, fft_cons);

        self.player = Some(mic_player);
        self.player.as_mut().unwrap().start_mic_input()
    }

    /// Seek the active player to the specified playback position.
    ///
    /// Returns the resulting playback position after seeking on success, or a `SeekError` if no
    /// player exists or the seek operation fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    /// use gviz_viz::audio::AudioEngine;
    /// let mut engine = AudioEngine::default();
    /// // No audio loaded, so seeking fails.
    /// let res = engine.seek(Duration::from_secs(1));
    /// assert!(res.is_err());
    /// ```
    pub fn seek(&mut self, position: Duration) -> Result<Duration, SeekError> {
        let player = self
            .player
            .as_mut()
            .ok_or_else(|| SeekError::DecodeError("no player created".to_string()))?;

        let target = SeekTarget { position };
        player.seek(target)
    }

    /// Return true if currently playing.
    pub fn is_playing(&self) -> bool {
        self.player
            .as_ref()
            .map(|p| p.is_playing())
            .unwrap_or(false)
    }

    /// Expose ring buffer reference for cpal playback callback.
    /// Falls back to an empty dummy buffer when no audio is loaded (demo mode).
    pub fn player_ring_buffer(&self) -> Arc<Mutex<HeapRb<f32>>> {
        self.player
            .as_ref()
            .map(|p| p.ring_buffer())
            .unwrap_or_else(|| self.dummy_buffer.clone())
    }

    /// Get the sample rate of the currently loaded audio, or 44100 if no audio loaded.
    pub fn sample_rate(&self) -> u32 {
        self.player
            .as_ref()
            .map(|p| p.sample_rate())
            .unwrap_or(44100)
    }

    /// Get the number of channels of the currently loaded audio, or 2 if no audio loaded.
    pub fn channels(&self) -> u16 {
        self.player.as_ref().map(|p| p.channels()).unwrap_or(2)
    }

    /// Check if the current track has ended (EOF detected by decode thread).
    pub fn track_ended(&self) -> bool {
        self.player
            .as_ref()
            .map(|p| p.has_track_ended())
            .unwrap_or(false)
    }

    /// Get the number of samples available in the FFT ring buffer.
    /// Falls back to 0 when no audio is loaded.
    pub fn fft_consumer_len(&self) -> usize {
        self.player
            .as_ref()
            .map(|p| p.fft_consumer_len())
            .unwrap_or_else(|| {
                self.dummy_fft_cons
                    .as_ref()
                    .map(|c| c.occupied_len())
                    .unwrap_or(0)
            })
    }

    /// Pop samples from the FFT ring buffer into the provided slice.
    /// Returns the number of samples actually popped.
    pub fn fft_consumer_pop(&mut self, buf: &mut [f32]) -> usize {
        if let Some(ref mut player) = self.player {
            player.fft_consumer_pop(buf)
        } else if let Some(ref mut cons) = self.dummy_fft_cons {
            cons.pop_slice(buf)
        } else {
            0
        }
    }

    /// Drain all samples from the FFT ring buffer.
    pub fn fft_consumer_drain(&mut self) {
        if let Some(ref mut player) = self.player {
            player.fft_consumer_drain();
        } else if let Some(ref mut cons) = self.dummy_fft_cons {
            cons.clear();
        }
    }

    /// Check if the decode thread requested an FFT buffer clear.
    pub fn take_fft_clear_flag(&self) -> bool {
        self.player
            .as_ref()
            .map(|p| p.take_fft_clear_flag())
            .unwrap_or(false)
    }

    /// Get the track metadata of the currently loaded audio.
    pub fn get_track_meta(&self) -> Option<crate::audio::TrackMeta> {
        self.player.as_ref().and_then(|p| p.get_track_meta())
    }
}

impl Default for AudioEngine {
    fn default() -> Self {
        Self::new()
    }
}
