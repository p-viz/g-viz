//! Native file and folder dialogs owned by the shell.
//!
//! Platform dispatch:
//! - **macOS:** launched on the main thread via SDL3's
//!   `SDL_ShowFileDialogWithProperties`, which attaches a non-blocking
//!   AppKit sheet (`NSOpenPanel::beginSheetModalForWindow:completionHandler:`)
//!   to the active SDL3 window. Rendering and event polling continue at full
//!   framerate while the sheet is open, and `on_result` runs on a background
//!   worker thread so directory scanning never hitches the UI.
//! - **Windows / Linux:** dispatched on a background worker thread via `rfd`
//!   so blocking OS dialogs never stall the SDL/render loop.

use crate::logger;
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

/// Guards against opening multiple native file dialogs simultaneously.
static DIALOG_ACTIVE: AtomicBool = AtomicBool::new(false);

struct DialogGuard;

impl DialogGuard {
    fn try_acquire() -> Option<Self> {
        DIALOG_ACTIVE
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .ok()
            .map(|_| Self)
    }
}

impl Drop for DialogGuard {
    fn drop(&mut self) {
        DIALOG_ACTIVE.store(false, Ordering::SeqCst);
    }
}

/// File extension filter for open-file dialogs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DialogFilter {
    pub name: String,
    pub extensions: Vec<String>,
}

impl DialogFilter {
    pub fn new(name: impl Into<String>, extensions: &[&str]) -> Self {
        Self {
            name: name.into(),
            extensions: extensions.iter().map(|s| (*s).to_owned()).collect(),
        }
    }
}

/// Kind of native dialog to open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DialogKind {
    OpenFile { filters: Vec<DialogFilter> },
    OpenFolder,
}

/// Callback invoked off the render thread once the user chooses a path or
/// cancels (`None`).
pub type DialogCallback = Box<dyn FnOnce(Option<PathBuf>) + Send + 'static>;

/// Request returned in [`crate::app::UiActions::dialog`] for the shell to
/// present a native file or folder picker.
pub struct DialogRequest {
    pub title: String,
    pub kind: DialogKind,
    pub on_result: DialogCallback,
}

impl fmt::Debug for DialogRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DialogRequest")
            .field("title", &self.title)
            .field("kind", &self.kind)
            .finish_non_exhaustive()
    }
}

impl DialogRequest {
    /// Request a single-file open dialog with the given title and extension
    /// filters.
    pub fn open_file<F>(title: impl Into<String>, filters: Vec<DialogFilter>, on_result: F) -> Self
    where
        F: FnOnce(Option<PathBuf>) + Send + 'static,
    {
        Self {
            title: title.into(),
            kind: DialogKind::OpenFile { filters },
            on_result: Box::new(on_result),
        }
    }

    /// Request a single-folder open dialog with the given title.
    pub fn open_folder<F>(title: impl Into<String>, on_result: F) -> Self
    where
        F: FnOnce(Option<PathBuf>) + Send + 'static,
    {
        Self {
            title: title.into(),
            kind: DialogKind::OpenFolder,
            on_result: Box::new(on_result),
        }
    }
}

/// Format extension list into an SDL3 semicolon-separated filter pattern
/// (e.g. `["mp3", ".flac"]` -> `"mp3;flac"`), returning `None` if no valid
/// extensions remain.
pub(crate) fn format_sdl_pattern(extensions: &[String]) -> Option<String> {
    let cleaned: Vec<&str> = extensions
        .iter()
        .map(|ext| ext.trim().trim_start_matches('.'))
        .filter(|ext| !ext.is_empty())
        .collect();
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.join(";"))
    }
}

/// Present `request` using the platform-appropriate non-blocking native dialog.
///
/// Must be called from the main thread (inside [`crate::app::Application`]).
pub fn show(window: Option<&sdl3::video::Window>, request: DialogRequest) {
    let Some(guard) = DialogGuard::try_acquire() else {
        logger::debug("File dialog already active; ignoring request");
        return;
    };

    #[cfg(target_os = "macos")]
    show_macos_sdl(window, request, guard);

    #[cfg(not(target_os = "macos"))]
    {
        let _ = window;
        show_rfd_background(request, guard);
    }
}

#[cfg(target_os = "macos")]
fn show_macos_sdl(
    window: Option<&sdl3::video::Window>,
    request: DialogRequest,
    guard: DialogGuard,
) {
    use sdl3::sys::dialog::{
        SDL_DialogFileFilter, SDL_FILEDIALOG_OPENFILE, SDL_FILEDIALOG_OPENFOLDER,
        SDL_PROP_FILE_DIALOG_FILTERS_POINTER, SDL_PROP_FILE_DIALOG_MANY_BOOLEAN,
        SDL_PROP_FILE_DIALOG_NFILTERS_NUMBER, SDL_PROP_FILE_DIALOG_TITLE_STRING,
        SDL_PROP_FILE_DIALOG_WINDOW_POINTER, SDL_ShowFileDialogWithProperties,
    };
    use sdl3::sys::properties::{
        SDL_CreateProperties, SDL_DestroyProperties, SDL_SetBooleanProperty, SDL_SetNumberProperty,
        SDL_SetPointerProperty, SDL_SetStringProperty,
    };
    use std::ffi::{CStr, CString, c_char, c_int, c_void};

    struct MacosDialogContext {
        on_result: Option<DialogCallback>,
        _guard: DialogGuard,
        // Keep CStrings and SDL_DialogFileFilter array alive until SDL invokes
        // the callback (per SDL_ShowFileDialogWithProperties contract).
        _filter_strings: Vec<(CString, CString)>,
        c_filters: Vec<SDL_DialogFileFilter>,
    }

    unsafe extern "C" fn on_sdl_dialog(
        userdata: *mut c_void,
        filelist: *const *const c_char,
        _filter: c_int,
    ) {
        // Never unwind across the C FFI boundary.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if userdata.is_null() {
                return;
            }
            // SAFETY: `userdata` was allocated via `Box::into_raw` in
            // `show_macos_sdl` and SDL guarantees the callback runs at most once.
            let mut ctx = unsafe { Box::from_raw(userdata as *mut MacosDialogContext) };

            let picked: Option<PathBuf> = if filelist.is_null() {
                let err = sdl3::get_error();
                logger::error(format!("Native file dialog error: {err}"));
                None
            } else {
                // SAFETY: Non-null `filelist` is a NULL-terminated array of
                // UTF-8 C strings valid for the duration of this callback.
                let first = unsafe { *filelist };
                if first.is_null() {
                    None
                } else {
                    let cstr = unsafe { CStr::from_ptr(first) };
                    match cstr.to_str() {
                        Ok(path) if !path.is_empty() => Some(PathBuf::from(path)),
                        Ok(_) => None,
                        Err(e) => {
                            logger::error(format!("Invalid UTF-8 path from file dialog: {e}"));
                            None
                        }
                    }
                }
            };

            let on_result = ctx.on_result.take();
            // Release DIALOG_ACTIVE before dispatching potentially long work
            // (e.g. recursive folder scanning) on a background thread.
            drop(ctx);

            if let Some(cb) = on_result
                && let Err(e) = std::thread::Builder::new()
                    .name("gviz-dialog-result".to_owned())
                    .spawn(move || cb(picked))
            {
                logger::error(format!("Failed to spawn dialog result thread: {e}"));
            }
        }));
    }

    let (dialog_type, filter_strings) = match request.kind {
        DialogKind::OpenFile { filters } => {
            let mut pairs = Vec::with_capacity(filters.len());
            for filter in filters {
                let Some(pattern) = format_sdl_pattern(&filter.extensions) else {
                    continue;
                };
                if let (Ok(name), Ok(pat)) = (CString::new(filter.name), CString::new(pattern)) {
                    pairs.push((name, pat));
                }
            }
            (SDL_FILEDIALOG_OPENFILE, pairs)
        }
        DialogKind::OpenFolder => (SDL_FILEDIALOG_OPENFOLDER, Vec::new()),
    };

    let c_filters: Vec<SDL_DialogFileFilter> = filter_strings
        .iter()
        .map(|(name, pat)| SDL_DialogFileFilter {
            name: name.as_ptr(),
            pattern: pat.as_ptr(),
        })
        .collect();

    let title_cstr = CString::new(request.title).ok();

    let ctx = Box::new(MacosDialogContext {
        on_result: Some(request.on_result),
        _guard: guard,
        _filter_strings: filter_strings,
        c_filters,
    });

    let filters_ptr = if ctx.c_filters.is_empty() {
        std::ptr::null_mut()
    } else {
        ctx.c_filters.as_ptr() as *mut c_void
    };
    let nfilters = ctx.c_filters.len() as i64;

    // SAFETY: Called on the main thread while SDL is initialized. All pointers
    // passed via properties remain valid for `SDL_ShowFileDialogWithProperties`
    // (strings are copied by SDL; `ctx` and its filter buffers remain heap-pinned
    // until reclaimed in `on_sdl_dialog`).
    unsafe {
        let props = SDL_CreateProperties();
        if props.0 == 0 {
            logger::error(format!(
                "Failed to create SDL dialog properties: {}",
                sdl3::get_error()
            ));
            // Drop `ctx` (which releases `guard`) and bail cleanly.
            return;
        }

        if let Some(win) = window {
            SDL_SetPointerProperty(
                props,
                SDL_PROP_FILE_DIALOG_WINDOW_POINTER,
                win.raw() as *mut c_void,
            );
        }
        if let Some(ref title) = title_cstr {
            SDL_SetStringProperty(props, SDL_PROP_FILE_DIALOG_TITLE_STRING, title.as_ptr());
        }
        SDL_SetBooleanProperty(props, SDL_PROP_FILE_DIALOG_MANY_BOOLEAN, false);
        if !filters_ptr.is_null() {
            SDL_SetPointerProperty(props, SDL_PROP_FILE_DIALOG_FILTERS_POINTER, filters_ptr);
            SDL_SetNumberProperty(props, SDL_PROP_FILE_DIALOG_NFILTERS_NUMBER, nfilters);
        }

        let userdata = Box::into_raw(ctx) as *mut c_void;
        SDL_ShowFileDialogWithProperties(dialog_type, Some(on_sdl_dialog), userdata, props);
        SDL_DestroyProperties(props);
    }
}

#[cfg(not(target_os = "macos"))]
fn show_rfd_background(request: DialogRequest, guard: DialogGuard) {
    if let Err(e) = std::thread::Builder::new()
        .name("gviz-file-dialog".to_owned())
        .spawn(move || {
            let _guard = guard;
            let mut dlg = rfd::FileDialog::new().set_title(&request.title);
            let picked = match request.kind {
                DialogKind::OpenFile { filters } => {
                    for filter in &filters {
                        let exts: Vec<&str> =
                            filter.extensions.iter().map(String::as_str).collect();
                        dlg = dlg.add_filter(&filter.name, &exts);
                    }
                    dlg.pick_file()
                }
                DialogKind::OpenFolder => dlg.pick_folder(),
            };
            (request.on_result)(picked);
        })
    {
        logger::error(format!("Failed to spawn file dialog thread: {e}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_sdl_pattern_joins_clean_extensions() {
        let exts = vec![
            "mp3".to_owned(),
            ".flac".to_owned(),
            " wav ".to_owned(),
            "".to_owned(),
            ".".to_owned(),
        ];
        assert_eq!(format_sdl_pattern(&exts).as_deref(), Some("mp3;flac;wav"));
    }

    #[test]
    fn format_sdl_pattern_returns_none_when_empty() {
        assert_eq!(format_sdl_pattern(&[]), None);
        assert_eq!(format_sdl_pattern(&["".to_owned(), " . ".to_owned()]), None);
    }

    #[test]
    fn dialog_request_builders_preserve_fields() {
        let filter = DialogFilter::new("Presets", &["wgsl", "milk"]);
        let file_req = DialogRequest::open_file("Open preset", vec![filter.clone()], |_| {});
        assert_eq!(file_req.title, "Open preset");
        assert_eq!(
            file_req.kind,
            DialogKind::OpenFile {
                filters: vec![filter]
            }
        );

        let dir_req = DialogRequest::open_folder("Open folder", |_| {});
        assert_eq!(dir_req.title, "Open folder");
        assert_eq!(dir_req.kind, DialogKind::OpenFolder);
    }

    #[test]
    fn dialog_guard_serializes_active_dialogs() {
        let first = DialogGuard::try_acquire().expect("first guard should acquire");
        assert!(
            DialogGuard::try_acquire().is_none(),
            "second guard must fail while first is alive"
        );
        drop(first);
        let second = DialogGuard::try_acquire().expect("guard should re-acquire after drop");
        drop(second);
    }
}
