//! Thread-safe ring-buffer logger (port of VSIUI `src/core/logger.*`).

use std::collections::VecDeque;
use std::io::Write;
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Mutex, Once, OnceLock};

/// Maximum retained messages (parity with the C++ `kMaxMessages`).
pub const MAX_MESSAGES: usize = 1000;

/// Severity levels, mirroring the C++ `LogLevel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Info,
    Warning,
    Error,
    Debug,
}

impl From<log::Level> for LogLevel {
    fn from(level: log::Level) -> Self {
        match level {
            log::Level::Error => LogLevel::Error,
            log::Level::Warn => LogLevel::Warning,
            log::Level::Info => LogLevel::Info,
            log::Level::Debug | log::Level::Trace => LogLevel::Debug,
        }
    }
}

/// A single captured log entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogMessage {
    pub level: LogLevel,
    pub text: String,
}

/// Terminal prefix strings (byte-identical to the C++ output).
pub fn prefix(level: LogLevel) -> &'static str {
    match level {
        LogLevel::Info => "[INFO] ",
        LogLevel::Warning => "[WARN] ",
        LogLevel::Error => "[ERR]  ",
        LogLevel::Debug => "[DBG]  ",
    }
}

/// Bounded, thread-safe message ring.
pub struct LogBuffer {
    inner: Mutex<VecDeque<LogMessage>>,
    capacity: usize,
}

impl LogBuffer {
    pub fn new(capacity: usize) -> Self {
        Self {
            inner: Mutex::new(VecDeque::with_capacity(capacity.min(MAX_MESSAGES))),
            capacity,
        }
    }

    /// Append a message, evicting the oldest beyond `capacity`,
    /// and mirror it to the terminal asynchronously without ever blocking
    /// the caller (prevents hangs when launched from a desktop shortcut with
    /// an unread stdout/stderr pipe).
    pub fn push(&self, level: LogLevel, text: &str) {
        let msg = LogMessage {
            level,
            text: text.to_owned(),
        };
        mirror_to_stdio(level, &msg.text);

        let mut queue = self.inner.lock().expect("logger mutex poisoned");
        if queue.len() >= self.capacity {
            queue.pop_front();
        }
        queue.push_back(msg);
    }

    /// Consistent copy of the current messages (for UI rendering).
    pub fn snapshot(&self) -> Vec<LogMessage> {
        self.inner
            .lock()
            .expect("logger mutex poisoned")
            .iter()
            .cloned()
            .collect()
    }

    pub fn clear(&self) {
        self.inner.lock().expect("logger mutex poisoned").clear();
    }

    pub fn len(&self) -> usize {
        self.inner.lock().expect("logger mutex poisoned").len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for LogBuffer {
    fn default() -> Self {
        Self::new(MAX_MESSAGES)
    }
}

static GLOBAL_BUFFER: OnceLock<LogBuffer> = OnceLock::new();
static INSTALL_ONCE: Once = Once::new();
static STDIO_TX: OnceLock<SyncSender<(LogLevel, String)>> = OnceLock::new();

/// Non-blocking stdio mirror: writes happen on a dedicated daemon thread fed by
/// a bounded channel. If stdout/stderr is connected to an unread OS pipe (common
/// under desktop launchers), `try_send` drops excess mirror lines instead of
/// stalling the UI/render thread, and broken-pipe write errors are swallowed.
fn mirror_to_stdio(level: LogLevel, text: &str) {
    let tx = STDIO_TX.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<(LogLevel, String)>(512);
        let _ = std::thread::Builder::new()
            .name("gviz-stdio-log".into())
            .spawn(move || {
                let mut out = std::io::stdout();
                let mut err = std::io::stderr();
                while let Ok((lvl, line)) = rx.recv() {
                    let _ = match lvl {
                        LogLevel::Error => writeln!(err, "{}{}", prefix(lvl), line),
                        _ => writeln!(out, "{}{}", prefix(lvl), line),
                    };
                }
            });
        tx
    });
    let _ = tx.try_send((level, text.to_owned()));
}

fn global_buffer() -> &'static LogBuffer {
    GLOBAL_BUFFER.get_or_init(LogBuffer::default)
}

struct FacadeLogger;

impl log::Log for FacadeLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        // Capture external-crate logs at Info and above only: wgpu/naga emit
        // per-instruction validation traces at Debug that flood the ring
        // buffer during shader compilation. Our own logger::debug() pushes
        // directly to the buffer and is unaffected by this gate.
        metadata.level() <= log::Level::Info
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            global_buffer().push(LogLevel::from(record.level()), &record.args().to_string());
        }
    }

    fn flush(&self) {}
}

/// Install the ring-buffer logger as the process-wide `log` implementation
/// and route our own macros through it. Safe to call more than once.
pub fn init() {
    INSTALL_ONCE.call_once(|| {
        let _ = log::set_boxed_logger(Box::new(FacadeLogger));
        log::set_max_level(log::LevelFilter::Debug);
    });
}

#[cfg(test)]
fn init_for_tests() {
    // Tests may run before/without the real app bootstrap; install directly.
    init();
}

/// Push a message through the global buffer (mirrors `Logger::Log`).
pub fn log_message(level: LogLevel, message: &str) {
    global_buffer().push(level, message);
}

pub fn info(message: impl AsRef<str>) {
    log_message(LogLevel::Info, message.as_ref());
}

pub fn warning(message: impl AsRef<str>) {
    log_message(LogLevel::Warning, message.as_ref());
}

pub fn error(message: impl AsRef<str>) {
    log_message(LogLevel::Error, message.as_ref());
}

pub fn debug(message: impl AsRef<str>) {
    log_message(LogLevel::Debug, message.as_ref());
}

/// Snapshot of the global buffer (mirrors `Logger::GetMessages`).
pub fn messages() -> Vec<LogMessage> {
    global_buffer().snapshot()
}

/// Clear the global buffer (mirrors `Logger::Clear`).
pub fn clear() {
    global_buffer().clear();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn prefixes_match_cxx_output_exactly() {
        assert_eq!(prefix(LogLevel::Info), "[INFO] ");
        assert_eq!(prefix(LogLevel::Warning), "[WARN] ");
        assert_eq!(prefix(LogLevel::Error), "[ERR]  ");
        assert_eq!(prefix(LogLevel::Debug), "[DBG]  ");
    }

    #[test]
    fn buffer_keeps_insertion_order_and_content() {
        let buf = LogBuffer::new(10);
        buf.push(LogLevel::Info, "first");
        buf.push(LogLevel::Error, "second");

        let msgs = buf.snapshot();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].level, LogLevel::Info);
        assert_eq!(msgs[0].text, "first");
        assert_eq!(msgs[1].level, LogLevel::Error);
        assert_eq!(msgs[1].text, "second");
    }

    #[test]
    fn buffer_evicts_oldest_beyond_capacity() {
        let buf = LogBuffer::new(3);
        for i in 0..5 {
            buf.push(LogLevel::Debug, &format!("m{i}"));
        }

        let msgs = buf.snapshot();
        assert_eq!(msgs.len(), 3);
        assert_eq!(
            texts(&msgs),
            vec!["m2".to_owned(), "m3".to_owned(), "m4".to_owned()]
        );
    }

    #[test]
    fn clear_empties_buffer() {
        let buf = LogBuffer::new(4);
        buf.push(LogLevel::Info, "bye");
        buf.clear();
        assert!(buf.snapshot().is_empty());
    }

    #[test]
    fn concurrent_pushes_never_exceed_capacity_or_lose_all() {
        let buf = Arc::new(LogBuffer::new(1000));
        let handles: Vec<_> = (0..4)
            .map(|t| {
                let b = Arc::clone(&buf);
                thread::spawn(move || {
                    for i in 0..500 {
                        b.push(LogLevel::Info, &format!("t{t}-m{i}"));
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(buf.snapshot().len(), 1000);
    }

    #[test]
    fn log_level_from_log_crate_maps_all_variants() {
        use log::Level;
        assert_eq!(LogLevel::from(Level::Error), LogLevel::Error);
        assert_eq!(LogLevel::from(Level::Warn), LogLevel::Warning);
        assert_eq!(LogLevel::from(Level::Info), LogLevel::Info);
        assert_eq!(LogLevel::from(Level::Debug), LogLevel::Debug);
        assert_eq!(LogLevel::from(Level::Trace), LogLevel::Debug);
    }

    #[test]
    fn global_facade_routes_through_ring_buffer() {
        // Install once; subsequent calls are no-ops.
        init_for_tests();
        info("hello facade");
        error("boom facade");

        let msgs = messages();
        assert!(msgs.iter().any(|m| m.text.contains("hello facade")));
        assert!(
            msgs.iter()
                .any(|m| m.text == "boom facade" && m.level == LogLevel::Error)
        );
    }

    fn texts(msgs: &[LogMessage]) -> Vec<String> {
        msgs.iter().map(|m| m.text.clone()).collect()
    }
}
