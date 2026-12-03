//! Keyboard shortcut map — mirrored 1:1 from t-viz
//! (`t-viz/src/controls/input.rs`) so both input options stay available:
//! the UI buttons/widgets and this keyboard set.
//!
//! Mapping (lowercase = audio/quit/info, uppercase = presets, as in t-viz):
//! - `Space` / `p` → play/pause
//! - `-` → volume down            `=` / `+` → volume up
//! - `m` → mute/unmute
//! - `s` → audio shuffle          `r` → audio repeat
//! - `n` → next track             `b` → previous track
//! - `[` → seek backward 5 s      `]` → seek forward 5 s
//! - `i` → toggle info bar        `f` → cycle FFT sensitivity
//! - `F` / `F11` → toggle fullscreen
//! - `q` / `Ctrl-C` → quit
//! - `S` → preset shuffle         `R` → preset advance-mode cycle
//!   (t-viz's preset lock maps onto g-viz's Off/Sequential/Shuffle cycle)
//! - `{` → previous preset        `}` → next preset
//!
//! "Plain" mirrors crossterm's `KeyModifiers::NONE`: no Shift/Ctrl/Alt/GUI.
//! NumLock/CapsLock state is ignored, unlike a raw `Mod::NOMOD` equality test.

use sdl3::keyboard::{Keycode, Mod};

const PLAIN_MASK: Mod = Mod::LSHIFTMOD
    .union(Mod::RSHIFTMOD)
    .union(Mod::LCTRLMOD)
    .union(Mod::RCTRLMOD)
    .union(Mod::LALTMOD)
    .union(Mod::RALTMOD)
    .union(Mod::LGUIMOD)
    .union(Mod::RGUIMOD);

/// Actions derivable from a key press.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Command {
    Quit,
    PlayPause,
    SeekForward,
    SeekBackward,
    NextTrack,
    PreviousTrack,
    VolumeUp,
    VolumeDown,
    ToggleMute,
    ToggleFullscreen,
    CycleSensitivity,
    ToggleInfo,
    ToggleShuffle,
    ToggleRepeat,
    /// Cycle preset auto-advance mode (Off → Sequential → Shuffle).
    PresetModeCycle,
    PresetShuffle,
    PresetPrev,
    PresetNext,
}

impl Command {
    /// Returns true if this command can repeat when the key is held down.
    pub fn allows_repeat(self) -> bool {
        matches!(
            self,
            Command::VolumeUp | Command::VolumeDown | Command::SeekForward | Command::SeekBackward
        )
    }
}

fn plain(mods: Mod) -> bool {
    (mods & PLAIN_MASK).is_empty()
}

fn plain_or_shift(mods: Mod) -> bool {
    let ctrl_alt_gui =
        Mod::LCTRLMOD | Mod::RCTRLMOD | Mod::LALTMOD | Mod::RALTMOD | Mod::LGUIMOD | Mod::RGUIMOD;
    !mods.intersects(ctrl_alt_gui)
}

/// Map a key press to a command. SDL keycodes are layout-mapped and
/// case-insensitive (`Shift+S` still yields `Keycode::S` with a SHIFT
/// modifier), so shifted-letter preset keys fall through the `plain`
/// guards exactly like t-viz's uppercase-with-SHIFT matches.
pub fn map_key(code: Keycode, mods: Mod) -> Option<Command> {
    match code {
        // Quit: q plain (Ctrl-C handled below).
        Keycode::Q if plain(mods) => Some(Command::Quit),
        Keycode::C if mods.intersects(Mod::LCTRLMOD | Mod::RCTRLMOD) => Some(Command::Quit),
        // Audio transport + modes.
        Keycode::Space | Keycode::P if plain(mods) => Some(Command::PlayPause),
        Keycode::Minus | Keycode::KpMinus if plain_or_shift(mods) => Some(Command::VolumeDown),
        Keycode::Equals | Keycode::Plus | Keycode::KpPlus if plain_or_shift(mods) => {
            Some(Command::VolumeUp)
        }
        Keycode::M if plain(mods) => Some(Command::ToggleMute),
        Keycode::F if plain(mods) => Some(Command::CycleSensitivity),
        Keycode::F11 if plain(mods) => Some(Command::ToggleFullscreen),
        Keycode::F if plain_or_shift(mods) => Some(Command::ToggleFullscreen),
        Keycode::S if plain(mods) => Some(Command::ToggleShuffle),
        Keycode::R if plain(mods) => Some(Command::ToggleRepeat),
        Keycode::N if plain(mods) => Some(Command::NextTrack),
        Keycode::B if plain(mods) => Some(Command::PreviousTrack),
        Keycode::LeftBracket if plain(mods) => Some(Command::SeekBackward),
        Keycode::RightBracket if plain(mods) => Some(Command::SeekForward),
        Keycode::I if plain_or_shift(mods) => Some(Command::ToggleInfo),
        // Shifted preset controls — block Ctrl/Alt/GUI combos so system/app
        // shortcuts like Ctrl+R don't accidentally fire preset commands.
        Keycode::R if plain_or_shift(mods) => Some(Command::PresetModeCycle),
        Keycode::S if plain_or_shift(mods) => Some(Command::PresetShuffle),
        Keycode::LeftBrace if plain_or_shift(mods) => Some(Command::PresetPrev),
        Keycode::RightBrace if plain_or_shift(mods) => Some(Command::PresetNext),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NONE: Mod = Mod::NOMOD;
    const NUM: Mod = Mod::NUMMOD;
    const SHIFT: Mod = Mod::LSHIFTMOD;
    const CTRL: Mod = Mod::LCTRLMOD;

    #[test]
    fn audio_keys_plain() {
        assert_eq!(map_key(Keycode::Space, NONE), Some(Command::PlayPause));
        assert_eq!(map_key(Keycode::P, NONE), Some(Command::PlayPause));
        assert_eq!(map_key(Keycode::M, NONE), Some(Command::ToggleMute));
        assert_eq!(map_key(Keycode::F, NONE), Some(Command::CycleSensitivity));
        assert_eq!(map_key(Keycode::F, SHIFT), Some(Command::ToggleFullscreen));
        assert_eq!(map_key(Keycode::F11, NONE), Some(Command::ToggleFullscreen));
        assert_eq!(map_key(Keycode::S, NONE), Some(Command::ToggleShuffle));
        assert_eq!(map_key(Keycode::R, NONE), Some(Command::ToggleRepeat));
        assert_eq!(map_key(Keycode::N, NONE), Some(Command::NextTrack));
        assert_eq!(map_key(Keycode::B, NONE), Some(Command::PreviousTrack));
        assert_eq!(
            map_key(Keycode::LeftBracket, NONE),
            Some(Command::SeekBackward)
        );
        assert_eq!(
            map_key(Keycode::RightBracket, NONE),
            Some(Command::SeekForward)
        );
        assert_eq!(map_key(Keycode::Minus, NONE), Some(Command::VolumeDown));
        assert_eq!(map_key(Keycode::Equals, NONE), Some(Command::VolumeUp));
        assert_eq!(map_key(Keycode::I, NONE), Some(Command::ToggleInfo));
        assert_eq!(map_key(Keycode::I, SHIFT), Some(Command::ToggleInfo));
    }

    #[test]
    fn numlock_and_capslock_do_not_block_plain_keys() {
        assert_eq!(map_key(Keycode::P, NUM), Some(Command::PlayPause));
        assert_eq!(
            map_key(Keycode::I, NUM | Mod::CAPSMOD),
            Some(Command::ToggleInfo)
        );
        assert_eq!(map_key(Keycode::Minus, NUM), Some(Command::VolumeDown));
        assert_eq!(map_key(Keycode::Equals, NUM), Some(Command::VolumeUp));
    }

    #[test]
    fn shift_modifiers_block_audio_keys() {
        // Shifted letters fall through to the preset arms (t-viz parity).
        assert_eq!(map_key(Keycode::S, SHIFT), Some(Command::PresetShuffle));
        assert_eq!(map_key(Keycode::P, SHIFT), None);
        assert_eq!(map_key(Keycode::N, SHIFT), None);
        assert_eq!(map_key(Keycode::B, Mod::LALTMOD), None);
    }

    #[test]
    fn preset_keys_require_shift_not_ctrl() {
        assert_eq!(map_key(Keycode::S, SHIFT), Some(Command::PresetShuffle));
        assert_eq!(map_key(Keycode::R, SHIFT), Some(Command::PresetModeCycle));
        assert_eq!(map_key(Keycode::R, CTRL), None);
        assert_eq!(map_key(Keycode::S, CTRL), None);
        assert_eq!(
            map_key(Keycode::LeftBrace, SHIFT),
            Some(Command::PresetPrev)
        );
        assert_eq!(
            map_key(Keycode::RightBrace, SHIFT),
            Some(Command::PresetNext)
        );
        // Braces are usually Shift+[ / Shift+] on UK layouts; the shifted
        // keycode carries SHIFT but still maps (t-viz parity).
        assert_eq!(map_key(Keycode::LeftBrace, NONE), Some(Command::PresetPrev));
    }

    #[test]
    fn quit_mappings() {
        assert_eq!(map_key(Keycode::Q, NONE), Some(Command::Quit));
        assert_eq!(map_key(Keycode::Q, NUM), Some(Command::Quit));
        assert_eq!(map_key(Keycode::C, CTRL), Some(Command::Quit));
        assert_eq!(map_key(Keycode::C, Mod::RCTRLMOD), Some(Command::Quit));
        // q with ctrl is unmapped; c without ctrl is unmapped.
        assert_eq!(map_key(Keycode::Q, CTRL), None);
        assert_eq!(map_key(Keycode::C, NONE), None);
    }

    #[test]
    fn arrows_and_unmapped_keys_are_ignored() {
        assert_eq!(map_key(Keycode::Left, NONE), None);
        assert_eq!(map_key(Keycode::Right, NONE), None);
        assert_eq!(map_key(Keycode::Z, NONE), None);
        assert_eq!(map_key(Keycode::Return, NONE), None);
    }

    #[test]
    fn repeat_allowances() {
        assert!(Command::VolumeUp.allows_repeat());
        assert!(Command::VolumeDown.allows_repeat());
        assert!(Command::SeekForward.allows_repeat());
        assert!(Command::SeekBackward.allows_repeat());
        assert!(!Command::PlayPause.allows_repeat());
        assert!(!Command::ToggleInfo.allows_repeat());
        assert!(!Command::Quit.allows_repeat());
        assert!(!Command::ToggleShuffle.allows_repeat());
    }
}
