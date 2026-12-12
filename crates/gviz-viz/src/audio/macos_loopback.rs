//! Native macOS system audio loopback via CoreAudio Process Tap (macOS 14.2+).
//!
//! Creates a global stereo CoreAudio Process Tap (`AudioHardwareCreateProcessTap`)
//! wrapped in a private tap-only aggregate device (`AudioHardwareCreateAggregateDevice`),
//! and captures audio frames via `AudioDeviceCreateIOProcID` / `AudioDeviceStart`.
//!
//! Kept in lock-step with `t-viz/src/audio/macos_loopback.rs`.
//!
//! Compared to `cpal`'s internal CoreAudio loopback helper, this implementation:
//! - Works for ALL output devices (including duplex devices like AirPods / USB
//!   interfaces where `supports_input()` would otherwise open the microphone),
//! - Properly checks the `OSStatus` returned by `AudioHardwareCreateProcessTap`,
//! - Handles both interleaved and non-interleaved float32 buffers without
//!   blocking or allocating on the CoreAudio realtime thread, and
//! - Degrades gracefully on macOS < 14.2 or when System Audio Recording permission
//!   is denied (allowing fallback to virtual loopback drivers like BlackHole).

use std::ffi::{CStr, c_void};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait};
use objc2::AnyThread;
use objc2::rc::Retained;
use objc2::runtime::AnyClass;
use objc2_core_audio::{
    AudioDeviceCreateIOProcID, AudioDeviceDestroyIOProcID, AudioDeviceIOProcID, AudioDeviceStart,
    AudioDeviceStop, AudioHardwareCreateAggregateDevice, AudioHardwareCreateProcessTap,
    AudioHardwareDestroyAggregateDevice, AudioHardwareDestroyProcessTap,
    AudioObjectGetPropertyData, AudioObjectID, AudioObjectPropertyAddress, CATapDescription,
    CATapMuteBehavior, kAudioAggregateDeviceIsPrivateKey, kAudioAggregateDeviceNameKey,
    kAudioAggregateDeviceTapAutoStartKey, kAudioAggregateDeviceTapListKey,
    kAudioAggregateDeviceUIDKey, kAudioHardwareNoError, kAudioObjectPropertyElementMain,
    kAudioObjectPropertyScopeGlobal, kAudioSubTapDriftCompensationKey, kAudioSubTapUIDKey,
    kAudioTapPropertyFormat,
};
use objc2_core_audio_types::{
    AudioBuffer, AudioBufferList, AudioStreamBasicDescription, AudioTimeStamp,
    kAudioFormatFlagIsFloat, kAudioFormatFlagIsNonInterleaved,
};
use objc2_core_foundation::{
    CFArray, CFDictionary, CFMutableDictionary, CFRetained, CFString, kCFAllocatorDefault,
    kCFTypeArrayCallBacks, kCFTypeDictionaryKeyCallBacks, kCFTypeDictionaryValueCallBacks,
};
use objc2_foundation::{NSArray, NSNumber, NSString, ns_string};
use ringbuf::{HeapProd, traits::*};

use crate::audio::player::preprocess_samples;

/// Known macOS virtual loopback audio driver name substrings (case-insensitive).
const VIRTUAL_LOOPBACK_PATTERNS: &[&str] = &[
    "blackhole",
    "loopback",
    "soundflower",
    "vb-cable",
    "background music",
];

/// State shared with the CoreAudio IOProc callback.
struct TapCallbackState {
    fft_prod: Arc<Mutex<HeapProd<f32>>>,
    scratch: Vec<f32>,
    is_non_interleaved: bool,
}

/// Active macOS CoreAudio Process Tap capturing system-wide stereo audio output.
///
/// Destroys the IOProc, private aggregate device, and process tap cleanly on drop.
pub struct MacosProcessTap {
    tap_id: AudioObjectID,
    aggregate_device_id: AudioObjectID,
    io_proc_id: AudioDeviceIOProcID,
    callback_state: *mut TapCallbackState,
    sample_rate: u32,
    channels: u16,
}

// SAFETY: CoreAudio HAL object IDs, IOProc IDs, and the uniquely owned
// `TapCallbackState` (containing `Arc<Mutex<HeapProd<f32>>>`) can safely move
// across threads; CoreAudio teardown APIs are thread-safe.
unsafe impl Send for MacosProcessTap {}

/// RAII cleanup helper during `MacosProcessTap::start` so partial failures never
/// leak CoreAudio taps, aggregate devices, IOProcs, or heap allocations.
struct SetupGuard {
    tap_id: Option<AudioObjectID>,
    aggregate_device_id: Option<AudioObjectID>,
    io_proc_id: Option<AudioDeviceIOProcID>,
    callback_state: Option<*mut TapCallbackState>,
    started: bool,
}

impl SetupGuard {
    fn new() -> Self {
        Self {
            tap_id: None,
            aggregate_device_id: None,
            io_proc_id: None,
            callback_state: None,
            started: false,
        }
    }

    fn disarm(&mut self) {
        self.tap_id = None;
        self.aggregate_device_id = None;
        self.io_proc_id = None;
        self.callback_state = None;
        self.started = false;
    }
}

impl Drop for SetupGuard {
    fn drop(&mut self) {
        if let Some(agg_id) = self.aggregate_device_id {
            if let Some(proc_id) = self.io_proc_id {
                if self.started {
                    // SAFETY: `agg_id` and `proc_id` are valid active handles.
                    unsafe {
                        let _ = AudioDeviceStop(agg_id, proc_id);
                    }
                }
                // SAFETY: `proc_id` is stopped and registered on `agg_id`.
                unsafe {
                    let _ = AudioDeviceDestroyIOProcID(agg_id, proc_id);
                }
            }
            // SAFETY: `agg_id` was created by `AudioHardwareCreateAggregateDevice`.
            unsafe {
                let _ = AudioHardwareDestroyAggregateDevice(agg_id);
            }
        }
        if let Some(state_ptr) = self.callback_state {
            // SAFETY: IOProc has been stopped and destroyed, so no callback can
            // access `state_ptr` anymore.
            unsafe {
                drop(Box::from_raw(state_ptr));
            }
        }
        if let Some(tap_id) = self.tap_id {
            // SAFETY: `tap_id` was created by `AudioHardwareCreateProcessTap`.
            unsafe {
                let _ = AudioHardwareDestroyProcessTap(tap_id);
            }
        }
    }
}

impl MacosProcessTap {
    /// Start capturing global stereo system audio output into `fft_prod`.
    pub fn start(fft_prod: Arc<Mutex<HeapProd<f32>>>) -> Result<Self, String> {
        if AnyClass::get(c"CATapDescription").is_none() {
            return Err("CoreAudio Process Tap requires macOS 14.2 or later".to_string());
        }

        let mut guard = SetupGuard::new();

        // 1. Describe a global stereo mixdown tap of all system processes (unmuted).
        let processes = NSArray::new();
        // SAFETY: `CATapDescription` class availability was checked above.
        let tap_desc = unsafe {
            let desc = CATapDescription::initStereoGlobalTapButExcludeProcesses(
                CATapDescription::alloc(),
                &processes,
            );
            desc.setMuteBehavior(CATapMuteBehavior::Unmuted);
            desc.setPrivate(true);
            desc.setName(ns_string!("p-viz System Audio Tap"));
            desc
        };

        // 2. Create the CoreAudio Process Tap and verify OSStatus.
        let mut tap_id: AudioObjectID = 0;
        // SAFETY: `tap_desc` is a valid `CATapDescription` and `tap_id` is initialized.
        let status = unsafe { AudioHardwareCreateProcessTap(Some(tap_desc.as_ref()), &mut tap_id) };
        if status != kAudioHardwareNoError || tap_id == 0 {
            return Err(format!(
                "AudioHardwareCreateProcessTap failed ({})",
                format_os_status(status)
            ));
        }
        guard.tap_id = Some(tap_id);

        // 3. Query the tap's audio stream format (sample rate & layout).
        let (sample_rate, is_non_interleaved) = query_tap_format(tap_id);
        tracing::info!(
            "macOS CoreAudio Process Tap created (id={}, {}Hz, {}) — if silent, allow Screen & System Audio Recording in System Settings -> Privacy & Security",
            tap_id,
            sample_rate,
            if is_non_interleaved {
                "non-interleaved"
            } else {
                "interleaved"
            }
        );

        // 4. Create a private tap-only aggregate device reading from the tap.
        // SAFETY: `tap_desc` was initialized above and owns a valid UUID.
        let tap_uid = unsafe { tap_desc.UUID().UUIDString() };
        let agg_props = create_aggregate_device_properties(&tap_uid);
        let mut aggregate_device_id: AudioObjectID = 0;
        // SAFETY: `agg_props` is a valid CFDictionary and `aggregate_device_id` is a valid out-pointer.
        let status = unsafe {
            AudioHardwareCreateAggregateDevice(
                agg_props.as_ref(),
                NonNull::from(&mut aggregate_device_id),
            )
        };
        if status != kAudioHardwareNoError || aggregate_device_id == 0 {
            return Err(format!(
                "AudioHardwareCreateAggregateDevice failed ({})",
                format_os_status(status)
            ));
        }
        guard.aggregate_device_id = Some(aggregate_device_id);

        // 5. Register a realtime-safe IOProc callback on the aggregate device.
        let state = Box::new(TapCallbackState {
            fft_prod,
            scratch: Vec::with_capacity(2048),
            is_non_interleaved,
        });
        let state_ptr = Box::into_raw(state);
        guard.callback_state = Some(state_ptr);

        let mut io_proc_id: AudioDeviceIOProcID = None;
        // SAFETY: `aggregate_device_id` is valid, `tap_io_proc` matches `AudioDeviceIOProc`,
        // and `state_ptr` outlives the IOProc (enforced by `SetupGuard` and `Drop`).
        let status = unsafe {
            AudioDeviceCreateIOProcID(
                aggregate_device_id,
                Some(tap_io_proc),
                state_ptr as *mut c_void,
                NonNull::from(&mut io_proc_id),
            )
        };
        if status != kAudioHardwareNoError || io_proc_id.is_none() {
            return Err(format!(
                "AudioDeviceCreateIOProcID failed ({})",
                format_os_status(status)
            ));
        }
        guard.io_proc_id = Some(io_proc_id);

        // 6. Start audio capture on the aggregate device.
        // SAFETY: `aggregate_device_id` and `io_proc_id` were created above.
        let status = unsafe { AudioDeviceStart(aggregate_device_id, io_proc_id) };
        if status != kAudioHardwareNoError {
            return Err(format!(
                "AudioDeviceStart failed ({})",
                format_os_status(status)
            ));
        }
        guard.started = true;

        guard.disarm();
        Ok(Self {
            tap_id,
            aggregate_device_id,
            io_proc_id,
            callback_state: state_ptr,
            sample_rate,
            channels: 2,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> u16 {
        self.channels
    }
}

impl Drop for MacosProcessTap {
    fn drop(&mut self) {
        // SAFETY: Stop IO first (synchronous in CoreAudio — waits for any
        // in-flight IOProc to return), then destroy IOProc, then free callback
        // state, then destroy aggregate device and process tap.
        unsafe {
            let _ = AudioDeviceStop(self.aggregate_device_id, self.io_proc_id);
            let _ = AudioDeviceDestroyIOProcID(self.aggregate_device_id, self.io_proc_id);
            if !self.callback_state.is_null() {
                drop(Box::from_raw(self.callback_state));
                self.callback_state = std::ptr::null_mut();
            }
            let _ = AudioHardwareDestroyAggregateDevice(self.aggregate_device_id);
            let _ = AudioHardwareDestroyProcessTap(self.tap_id);
        }
    }
}

fn query_tap_format(tap_id: AudioObjectID) -> (u32, bool) {
    let mut asbd = AudioStreamBasicDescription {
        mSampleRate: 0.0,
        mFormatID: 0,
        mFormatFlags: 0,
        mBytesPerPacket: 0,
        mFramesPerPacket: 0,
        mBytesPerFrame: 0,
        mChannelsPerFrame: 0,
        mBitsPerChannel: 0,
        mReserved: 0,
    };
    let mut size = std::mem::size_of::<AudioStreamBasicDescription>() as u32;
    let addr = AudioObjectPropertyAddress {
        mSelector: kAudioTapPropertyFormat,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain,
    };
    // SAFETY: `tap_id` is a valid tap object ID; `asbd` and `size` are valid pointers.
    let status = unsafe {
        AudioObjectGetPropertyData(
            tap_id,
            NonNull::from(&addr),
            0,
            std::ptr::null(),
            NonNull::from(&mut size),
            NonNull::from(&mut asbd).cast(),
        )
    };
    if status == kAudioHardwareNoError && asbd.mSampleRate > 0.0 {
        let is_float = (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0;
        let is_non_interleaved = (asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0;
        if !is_float {
            tracing::warn!(
                "macOS Process Tap format flags 0x{:x} do not advertise float32",
                asbd.mFormatFlags
            );
        }
        (asbd.mSampleRate.round() as u32, is_non_interleaved)
    } else {
        tracing::warn!(
            "Failed to query macOS Process Tap format ({}); defaulting to 48000 Hz interleaved",
            format_os_status(status)
        );
        (48000, false)
    }
}

fn to_cfstring(cstr: &'static CStr) -> CFRetained<CFString> {
    CFString::from_str(cstr.to_str().expect("CoreAudio key must be valid UTF-8"))
}

fn create_aggregate_device_properties(tap_uid: &Retained<NSString>) -> CFRetained<CFDictionary> {
    let agg_uid_str = format!("org.pviz.system-audio-tap.{tap_uid}");

    let sub_tap_uid_key = to_cfstring(kAudioSubTapUIDKey);
    let drift_key = to_cfstring(kAudioSubTapDriftCompensationKey);
    let yes_num = NSNumber::initWithBool(NSNumber::alloc(), true);

    // SAFETY: Standard CoreFoundation dictionary/array creation using standard
    // CFType callbacks (which retain keys and values upon insertion).
    let tap_dict = unsafe {
        let dict = CFMutableDictionary::new(
            kCFAllocatorDefault,
            2,
            &kCFTypeDictionaryKeyCallBacks,
            &kCFTypeDictionaryValueCallBacks,
        )
        .expect("CFMutableDictionary::new failed");

        CFMutableDictionary::set_value(
            Some(dict.as_ref()),
            (&*sub_tap_uid_key as *const CFString).cast::<c_void>(),
            (&**tap_uid as *const NSString).cast::<c_void>(),
        );
        CFMutableDictionary::set_value(
            Some(dict.as_ref()),
            (&*drift_key as *const CFString).cast::<c_void>(),
            (&*yes_num as *const NSNumber).cast::<c_void>(),
        );
        dict
    };

    let tap_entries = [(&*tap_dict as *const CFMutableDictionary).cast::<c_void>()];
    // SAFETY: `tap_entries` contains a valid retained CFMutableDictionary pointer.
    let tap_list = unsafe {
        CFArray::new(
            kCFAllocatorDefault,
            tap_entries.as_ptr() as *mut *const c_void,
            tap_entries.len() as isize,
            &kCFTypeArrayCallBacks,
        )
        .expect("CFArray::new failed")
    };

    let name_key = to_cfstring(kAudioAggregateDeviceNameKey);
    let uid_key = to_cfstring(kAudioAggregateDeviceUIDKey);
    let tap_list_key = to_cfstring(kAudioAggregateDeviceTapListKey);
    let auto_start_key = to_cfstring(kAudioAggregateDeviceTapAutoStartKey);
    let is_private_key = to_cfstring(kAudioAggregateDeviceIsPrivateKey);

    let name_val = CFString::from_str("p-viz System Audio Tap");
    let uid_val = CFString::from_str(&agg_uid_str);
    let auto_start_val = NSNumber::initWithBool(NSNumber::alloc(), true);
    let is_private_val = NSNumber::initWithBool(NSNumber::alloc(), true);

    // SAFETY: Standard CoreFoundation dictionary construction; all values stay
    // alive until after `set_value` retains them.
    unsafe {
        let dict = CFMutableDictionary::new(
            kCFAllocatorDefault,
            5,
            &kCFTypeDictionaryKeyCallBacks,
            &kCFTypeDictionaryValueCallBacks,
        )
        .expect("CFMutableDictionary::new failed");

        CFMutableDictionary::set_value(
            Some(dict.as_ref()),
            (&*name_key as *const CFString).cast::<c_void>(),
            (&*name_val as *const CFString).cast::<c_void>(),
        );
        CFMutableDictionary::set_value(
            Some(dict.as_ref()),
            (&*uid_key as *const CFString).cast::<c_void>(),
            (&*uid_val as *const CFString).cast::<c_void>(),
        );
        CFMutableDictionary::set_value(
            Some(dict.as_ref()),
            (&*tap_list_key as *const CFString).cast::<c_void>(),
            (&*tap_list as *const CFArray).cast::<c_void>(),
        );
        CFMutableDictionary::set_value(
            Some(dict.as_ref()),
            (&*auto_start_key as *const CFString).cast::<c_void>(),
            (&*auto_start_val as *const NSNumber).cast::<c_void>(),
        );
        CFMutableDictionary::set_value(
            Some(dict.as_ref()),
            (&*is_private_key as *const CFString).cast::<c_void>(),
            (&*is_private_val as *const NSNumber).cast::<c_void>(),
        );

        CFRetained::cast_unchecked::<CFDictionary>(dict)
    }
}

unsafe extern "C-unwind" fn tap_io_proc(
    _in_device: AudioObjectID,
    _in_now: NonNull<AudioTimeStamp>,
    in_input_data: NonNull<AudioBufferList>,
    _in_input_time: NonNull<AudioTimeStamp>,
    _out_output_data: NonNull<AudioBufferList>,
    _in_output_time: NonNull<AudioTimeStamp>,
    in_client_data: *mut c_void,
) -> i32 {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if in_client_data.is_null() {
            return;
        }
        // SAFETY: `in_client_data` points to the uniquely owned `TapCallbackState`
        // that lives until after `AudioDeviceStop` and `AudioDeviceDestroyIOProcID`.
        // CoreAudio invokes a given IOProc serially per IO cycle.
        let state = unsafe { &mut *(in_client_data as *mut TapCallbackState) };
        let abl = unsafe { in_input_data.as_ref() };
        let num_buffers = abl.mNumberBuffers as usize;
        if num_buffers == 0 {
            return;
        }
        // SAFETY: CoreAudio lays out `mNumberBuffers` contiguous `AudioBuffer`
        // structs starting at `abl.mBuffers[0]`.
        let buffers = unsafe { std::slice::from_raw_parts(abl.mBuffers.as_ptr(), num_buffers) };

        extract_stereo_f32_from_buffers(buffers, state.is_non_interleaved, &mut state.scratch);
        if state.scratch.is_empty() {
            return;
        }
        preprocess_samples(&mut state.scratch);
        if let Ok(mut prod) = state.fft_prod.try_lock() {
            let _ = prod.push_slice(&state.scratch);
        }
    }));
    kAudioHardwareNoError
}

/// Extract interleaved stereo `f32` samples from CoreAudio `AudioBuffer` entries
/// into `out`, normalizing mono, multi-channel interleaved, and planar layouts.
fn extract_stereo_f32_from_buffers(
    buffers: &[AudioBuffer],
    is_non_interleaved: bool,
    out: &mut Vec<f32>,
) {
    out.clear();
    if buffers.is_empty() {
        return;
    }

    if is_non_interleaved || buffers.len() >= 2 {
        let left = buffer_as_f32_slice(&buffers[0]);
        let right = if buffers.len() >= 2 {
            buffer_as_f32_slice(&buffers[1])
        } else {
            left
        };
        let frames = left.len().min(right.len());
        out.reserve(frames * 2);
        for i in 0..frames {
            out.push(left[i]);
            out.push(right[i]);
        }
        return;
    }

    let buf = &buffers[0];
    let raw = buffer_as_f32_slice(buf);
    let ch = (buf.mNumberChannels as usize).max(1);
    normalize_interleaved_to_stereo(raw, ch, out);
}

fn buffer_as_f32_slice(buf: &AudioBuffer) -> &[f32] {
    if buf.mData.is_null() {
        return &[];
    }
    let count = buf.mDataByteSize as usize / std::mem::size_of::<f32>();
    if count == 0 {
        return &[];
    }
    // SAFETY: CoreAudio provides a valid float32 buffer of `mDataByteSize` bytes
    // for the duration of the IOProc callback.
    unsafe { std::slice::from_raw_parts(buf.mData as *const f32, count) }
}

/// Normalize an interleaved `channels`-channel f32 slice into interleaved stereo
/// (`[L0, R0, L1, R1, ...]`).
fn normalize_interleaved_to_stereo(raw: &[f32], channels: usize, out: &mut Vec<f32>) {
    out.clear();
    match channels {
        0 => {}
        1 => {
            out.reserve(raw.len() * 2);
            for &s in raw {
                out.push(s);
                out.push(s);
            }
        }
        2 => {
            let even_len = raw.len() - (raw.len() % 2);
            out.extend_from_slice(&raw[..even_len]);
        }
        ch => {
            let frames = raw.len() / ch;
            out.reserve(frames * 2);
            for frame in raw.chunks_exact(ch) {
                out.push(frame[0]);
                out.push(frame[1]);
            }
        }
    }
}

/// Return true if a CoreAudio device description matches a known macOS virtual
/// loopback driver (e.g. BlackHole, Loopback, Soundflower, VB-Cable).
pub fn is_virtual_loopback_device_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    VIRTUAL_LOOPBACK_PATTERNS
        .iter()
        .any(|pat| lower.contains(pat))
}

/// Search `cpal` input devices for a virtual loopback driver (fallback when
/// native CoreAudio Process Tap is unavailable or permission is denied).
pub fn find_virtual_loopback_input_device(host: &cpal::Host) -> Option<(cpal::Device, String)> {
    let devices = host.input_devices().ok()?;
    for dev in devices {
        let name = dev.description().map(|d| d.to_string()).unwrap_or_default();
        if is_virtual_loopback_device_name(&name) {
            return Some((dev, name));
        }
    }
    None
}

/// Format a CoreAudio `OSStatus` with its numeric value and printable FourCC
/// code (when applicable, e.g. `'nope'`).
pub fn format_os_status(status: i32) -> String {
    let bytes = status.to_be_bytes();
    if bytes.iter().all(|b| b.is_ascii_graphic())
        && let Ok(fourcc) = std::str::from_utf8(&bytes)
    {
        return format!("OSStatus {status} ('{fourcc}')");
    }
    format!("OSStatus {status}")
}

/// Construct an actionable error message when macOS loopback cannot start.
pub fn permission_help_message(tap_err: &str, app_name: &str) -> String {
    format!(
        "macOS system audio loopback failed ({tap_err}). \
         On macOS 14.2+, grant System Audio Recording permission for {app_name} in \
         System Settings -> Privacy & Security -> Screen & System Audio Recording and restart. \
         On older macOS or as an alternative, install a virtual loopback driver such as BlackHole."
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_interleaved_handles_mono_stereo_and_multichannel() {
        let mut out = Vec::new();

        normalize_interleaved_to_stereo(&[0.25, -0.5], 1, &mut out);
        assert_eq!(out, vec![0.25, 0.25, -0.5, -0.5]);

        normalize_interleaved_to_stereo(&[0.1, 0.2, 0.3, 0.4], 2, &mut out);
        assert_eq!(out, vec![0.1, 0.2, 0.3, 0.4]);

        normalize_interleaved_to_stereo(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 4, &mut out);
        assert_eq!(out, vec![1.0, 2.0, 5.0, 6.0]);
    }

    #[test]
    fn extract_stereo_handles_planar_buffers() {
        let mut left = [0.1f32, 0.3, 0.5];
        let mut right = [0.2f32, 0.4, 0.6];
        let buffers = [
            AudioBuffer {
                mNumberChannels: 1,
                mDataByteSize: std::mem::size_of_val(&left) as u32,
                mData: left.as_mut_ptr().cast::<c_void>(),
            },
            AudioBuffer {
                mNumberChannels: 1,
                mDataByteSize: std::mem::size_of_val(&right) as u32,
                mData: right.as_mut_ptr().cast::<c_void>(),
            },
        ];
        let mut out = Vec::new();
        extract_stereo_f32_from_buffers(&buffers, true, &mut out);
        assert_eq!(out, vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]);
    }

    #[test]
    fn virtual_loopback_name_detection() {
        assert!(is_virtual_loopback_device_name("BlackHole 2ch"));
        assert!(is_virtual_loopback_device_name("BlackHole 16ch"));
        assert!(is_virtual_loopback_device_name("Loopback Audio"));
        assert!(is_virtual_loopback_device_name("Soundflower (2ch)"));
        assert!(is_virtual_loopback_device_name("VB-Cable"));
        assert!(is_virtual_loopback_device_name("Background Music"));
        assert!(!is_virtual_loopback_device_name("MacBook Pro Microphone"));
        assert!(!is_virtual_loopback_device_name("Mac mini Speakers"));
    }

    #[test]
    fn format_os_status_decodes_fourcc() {
        assert_eq!(
            format_os_status(0x6e6f_7065),
            "OSStatus 1852797029 ('nope')"
        );
        assert_eq!(format_os_status(-50), "OSStatus -50");
    }

    #[test]
    fn permission_help_mentions_settings_and_blackhole() {
        let msg = permission_help_message("OSStatus 1852797029 ('nope')", "g-viz");
        assert!(msg.contains("Screen & System Audio Recording"));
        assert!(msg.contains("BlackHole"));
        assert!(msg.contains("g-viz"));
    }

    #[test]
    fn macos_process_tap_lifecycle_smoke() {
        use ringbuf::HeapRb;
        let rb = HeapRb::<f32>::new(8192);
        let (prod, mut cons) = rb.split();
        let prod = Arc::new(Mutex::new(prod));

        match MacosProcessTap::start(prod) {
            Ok(tap) => {
                assert!(tap.sample_rate() > 0, "sample rate must be positive");
                assert_eq!(tap.channels(), 2, "tap output must be stereo");
                // Allow a few CoreAudio IO cycles to fire and verify callback stability.
                std::thread::sleep(std::time::Duration::from_millis(80));
                let mut buf = [0.0f32; 256];
                let _ = cons.pop_slice(&mut buf);
                drop(tap);
            }
            Err(err) => {
                // Headless CI runners or environments without System Audio Recording
                // permission return an actionable error rather than panicking.
                assert!(!err.is_empty());
            }
        }
    }
}
