use crate::fft::features::AudioFeatures;
use bytemuck::Zeroable;

/// When set, `rand_frame` is derived deterministically from `(seed, time)`
/// instead of `rand::random()`. Used by the golden-diff harness so the
/// rewriter and contract paths see identical per-frame random uniforms;
/// runtime (None) keeps the current per-frame randomisation.
static RAND_FRAME_SEED: std::sync::Mutex<Option<u64>> = std::sync::Mutex::new(None);

/// Enable/disable deterministic `rand_frame` (see [`RAND_FRAME_SEED`]).
pub fn set_rand_frame_seed(seed: Option<u64>) {
    *RAND_FRAME_SEED.lock().unwrap_or_else(|e| e.into_inner()) = seed;
}

/// SplitMix64 finaliser: deterministic unit value for `(seed, time, k)`.
fn det_rand_unit(seed: u64, time: f32, k: u32) -> f32 {
    let mut x = seed ^ (time.to_bits() as u64) ^ (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 11) as f32 / (1u64 << 53) as f32
}

/// Deterministic — or, at runtime, random — `rand_frame` for one frame.
fn make_rand_frame(time: f32) -> [f32; 4] {
    if let Some(seed) = *RAND_FRAME_SEED.lock().unwrap_or_else(|e| e.into_inner()) {
        [
            det_rand_unit(seed, time, 1),
            det_rand_unit(seed, time, 2),
            det_rand_unit(seed, time, 3),
            det_rand_unit(seed, time, 4),
        ]
    } else {
        [
            rand::random::<f32>(),
            rand::random::<f32>(),
            rand::random::<f32>(),
            rand::random::<f32>(),
        ]
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ShaderUniforms {
    pub bass: f32,
    pub mid: f32,
    pub treble: f32,
    pub total_energy: f32,
    pub spectral_flux: f32,
    pub beat: u32,
    pub time: f32,
    pub delta_time: f32,
    pub resolution: [f32; 2],
    pub bass_att: f32,
    pub mid_att: f32,
    pub treble_att: f32,
    pub total_energy_att: f32,
    pub i_audio_level_l: f32,
    pub i_audio_level_r: f32,
    pub i_audio: f32,
    pub i_date_year: f32,
    pub i_date_month: f32,
    pub i_date_day: f32,
    pub i_date_seconds: f32,
    // Contract amendment (timeline): preset progress 0..1 + frames since
    // preset start. Formerly part of the implicit padding; total struct
    // size and every frozen offset are unchanged (92..96 stays padding).
    pub progress: f32,
    pub frame: u32,
    // std140: vec4[10] requires 16-byte alignment → offset 96
    pub _ichan_pad: [u8; 4],
    pub i_channel_resolution: [[f32; 4]; 10],
    pub i_mouse: [f32; 4],
    pub i_mouse_button: u32,
    pub i_sample_rate: f32,
    pub _pad: [f32; 2],
    pub rand_frame: [f32; 4],
}

impl Default for ShaderUniforms {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl ShaderUniforms {
    pub fn update(&mut self, features: &AudioFeatures, time: f32, dt: f32, resolution: (u32, u32)) {
        self.update_with_milkdrop(features, time, dt, resolution, false);
    }

    pub fn update_with_milkdrop(
        &mut self,
        features: &AudioFeatures,
        time: f32,
        dt: f32,
        resolution: (u32, u32),
        is_milkdrop: bool,
    ) {
        if is_milkdrop {
            self.bass = features.bass_rel;
            self.mid = features.mid_rel;
            self.treble = features.treble_rel;
            self.total_energy = features.total_energy_rel;
            self.i_audio = features.total_energy_rel;
            self.bass_att = features.bass_att;
            self.mid_att = features.mid_att;
            self.treble_att = features.treble_att;
            self.total_energy_att = features.total_energy_att;
        } else {
            self.bass = features.bass;
            self.mid = features.mid;
            self.treble = features.treble;
            self.total_energy = features.total_energy;
            self.i_audio = features.total_energy;
            self.bass_att = features.bass;
            self.mid_att = features.mid;
            self.treble_att = features.treble;
            self.total_energy_att = features.total_energy;
        }
        self.spectral_flux = features.spectral_flux;
        self.beat = if features.beat { 1 } else { 0 };
        self.time = time;
        self.delta_time = dt;
        self.resolution = [resolution.0 as f32, resolution.1 as f32];
        self.i_audio_level_l = features.i_audio_level[0];
        self.i_audio_level_r = features.i_audio_level[1];
        self.i_date_year = features.i_date[0];
        self.i_date_month = features.i_date[1];
        self.i_date_day = features.i_date[2];
        self.i_date_seconds = features.i_date[3];
        self._ichan_pad = [0u8; 4];
        // Audio texture is 512×2 (from Phase 21)
        self.i_channel_resolution[0] = [512.0, 2.0, 0.0, 0.0];
        for slot in self.i_channel_resolution.iter_mut().skip(1) {
            *slot = [0.0, 0.0, 0.0, 0.0];
        }
        self.i_mouse = [0.0, 0.0, 0.0, 0.0];
        self.i_mouse_button = 0;
        self.i_sample_rate = 44100.0;
        self._pad = [0.0; 2];
        self.rand_frame = make_rand_frame(time);
    }
}

const _: () = assert!(std::mem::size_of::<ShaderUniforms>().is_multiple_of(16));

/// Uniform data for the transition shader.
/// Separate from ShaderUniforms because the transition shader has its own bind group.
#[repr(C)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TransitionUniforms {
    pub transition: f32,
    pub mode: u32,
    pub resolution: [f32; 2],
}

impl TransitionUniforms {
    pub fn new(transition: f32, mode: u32, resolution: (u32, u32)) -> Self {
        Self {
            transition,
            mode,
            resolution: [resolution.0 as f32, resolution.1 as f32],
        }
    }
}

const _: () = assert!(std::mem::size_of::<TransitionUniforms>() == 16);

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::{Pod, Zeroable};

    #[test]
    fn test_shader_uniforms_default() {
        let u = ShaderUniforms::default();
        assert_eq!(u.resolution, [0.0; 2]);
        assert_eq!(u.time, 0.0);
        assert_eq!(u.bass, 0.0);
    }

    #[test]
    fn test_shader_uniforms_bytemuck_traits() {
        fn assert_pod_zeroable<T: Pod + Zeroable>() {}
        assert_pod_zeroable::<ShaderUniforms>();
    }

    #[test]
    fn test_shader_uniforms_std140_alignment() {
        assert_eq!(std::mem::size_of::<ShaderUniforms>() % 16, 0);
    }
}
