use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};
use std::time::Duration;

use md5::{Digest, Md5};

/// A parsed HVSC Songlengths database mapping SID MD5 hashes, relative paths, and filenames to per-subtune durations.
#[derive(Debug, Default, Clone)]
pub struct SonglengthDb {
    /// Maps 16-byte MD5 digest to list of durations for subtunes (1-indexed subtunes map to 0-indexed vector)
    entries_by_hash: HashMap<[u8; 16], Vec<Duration>>,
    /// Maps normalized lowercase relative path (e.g. "musicians/h/hubbard_rob/commando.sid") to durations
    entries_by_path: HashMap<String, Vec<Duration>>,
    /// Maps lowercase filename (e.g. "commando.sid") to durations
    entries_by_filename: HashMap<String, Vec<Duration>>,
}

static GLOBAL_SONGLENGTH_DB: OnceLock<RwLock<Option<SonglengthDb>>> = OnceLock::new();
static CUSTOM_DB_PATH: OnceLock<RwLock<Option<PathBuf>>> = OnceLock::new();

impl SonglengthDb {
    /// Create an empty database.
    pub fn new() -> Self {
        Self {
            entries_by_hash: HashMap::new(),
            entries_by_path: HashMap::new(),
            entries_by_filename: HashMap::new(),
        }
    }

    /// Load and parse Songlengths database from any reader implementing BufRead.
    pub fn load_from_reader<R: BufRead>(reader: R) -> std::io::Result<Self> {
        let mut entries_by_hash = HashMap::new();
        let mut entries_by_path = HashMap::new();
        let mut entries_by_filename = HashMap::new();

        let mut current_path: Option<String> = None;

        for line_res in reader.lines() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            // Check for section header like "[Database]" or section path like "[/DEMOS/0-9/10_Orbyte.sid]"
            if trimmed.starts_with('[') && trimmed.ends_with(']') {
                let inner = &trimmed[1..trimmed.len() - 1].trim();
                if inner.eq_ignore_ascii_case("database") {
                    continue;
                }
                current_path = Some(normalize_sid_path(inner));
                continue;
            }

            // Check for path comment like "; /MUSICIANS/H/Hubbard_Rob/Commando.sid"
            if let Some(comment_body) = trimmed.strip_prefix(';') {
                let comment_body = comment_body.trim();
                if comment_body.ends_with(".sid")
                    || comment_body.contains('/')
                    || comment_body.contains('\\')
                {
                    current_path = Some(normalize_sid_path(comment_body));
                }
                continue;
            }

            // Parse entry line: "<md5_hash>=<times...>" or "<times...>" (in older Songlengths.txt)
            let (hash_opt, times_str) = if let Some((hash_str, times)) = trimmed.split_once('=') {
                let hash_str = hash_str.trim();
                let hash_bytes = if hash_str.len() == 32 {
                    hex_to_16bytes(hash_str).ok()
                } else {
                    None
                };
                (hash_bytes, times.trim())
            } else {
                (None, trimmed)
            };

            let durations = parse_durations_list(times_str);
            if durations.is_empty() {
                continue;
            }

            if let Some(hash_bytes) = hash_opt {
                entries_by_hash.insert(hash_bytes, durations.clone());
            }

            if let Some(ref rel_path) = current_path {
                entries_by_path.insert(rel_path.clone(), durations.clone());

                // Index by filename (e.g. "commando.sid")
                if let Some(filename) = rel_path.split('/').next_back() {
                    let fn_lower = filename.to_lowercase();
                    entries_by_filename
                        .entry(fn_lower)
                        .or_insert_with(|| durations.clone());
                }
            }
        }

        Ok(Self {
            entries_by_hash,
            entries_by_path,
            entries_by_filename,
        })
    }

    /// Load and parse a `Songlengths.md5` or `Songlengths.txt` file from disk.
    pub fn load_from_file(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let db = Self::load_from_reader(reader)?;

        tracing::info!(
            "Loaded SID song length database: {} hashes, {} paths, {} unique filenames from {}",
            db.entries_by_hash.len(),
            db.entries_by_path.len(),
            db.entries_by_filename.len(),
            path.display()
        );

        Ok(db)
    }

    /// Parse Songlengths database from a string slice.
    pub fn load_from_str(content: &str) -> Self {
        Self::load_from_reader(content.as_bytes()).unwrap_or_default()
    }

    /// Look up the duration for a given SID track by MD5 hash, file path, and subtune (1-indexed).
    pub fn get_duration(
        &self,
        md5_hash: Option<&[u8; 16]>,
        file_path_or_name: Option<&str>,
        subtune: usize,
    ) -> Option<Duration> {
        // 1. Try MD5 hash lookup
        if let Some(hash) = md5_hash
            && let Some(list) = self.entries_by_hash.get(hash)
        {
            return get_subtune_duration(list, subtune);
        }

        // 2. Try file path / filename lookup
        if let Some(raw_path) = file_path_or_name {
            let normalized = normalize_sid_path(raw_path);

            // Check exact relative path match
            if let Some(list) = self.entries_by_path.get(&normalized) {
                return get_subtune_duration(list, subtune);
            }

            // Check if any relative path in DB matches the end of the given path
            for (db_path, list) in &self.entries_by_path {
                if normalized.ends_with(db_path) {
                    return get_subtune_duration(list, subtune);
                }
            }

            // Check filename basename match (e.g. "commando.sid")
            if let Some(filename) = normalized.split('/').next_back()
                && let Some(list) = self.entries_by_filename.get(filename)
            {
                return get_subtune_duration(list, subtune);
            }
        }

        None
    }

    /// Number of hash entries in the database.
    pub fn len(&self) -> usize {
        self.entries_by_hash
            .len()
            .max(self.entries_by_filename.len())
    }

    /// Returns true if empty.
    pub fn is_empty(&self) -> bool {
        self.entries_by_hash.is_empty() && self.entries_by_filename.is_empty()
    }
}

fn get_subtune_duration(list: &[Duration], subtune: usize) -> Option<Duration> {
    if subtune == 0 {
        list.first().copied()
    } else {
        list.get(subtune - 1)
            .copied()
            .or_else(|| list.first().copied())
    }
}

/// Normalize path for lookup: forward slashes, lowercase, strip leading slashes.
pub fn normalize_sid_path(p: &str) -> String {
    let forward = p.replace('\\', "/");
    let trimmed = forward.trim().trim_start_matches('/');
    trimmed.to_lowercase()
}

/// Helper to set custom database path from CLI or config.
pub fn set_custom_songlengths_path(path: PathBuf) {
    let cell = CUSTOM_DB_PATH.get_or_init(|| RwLock::new(None));
    if let Ok(mut lock) = cell.write() {
        *lock = Some(path);
    }
}

/// Locate and get or load the global SonglengthDb.
pub fn get_or_load_db(media_path: Option<&Path>) -> Option<SonglengthDb> {
    let global = GLOBAL_SONGLENGTH_DB.get_or_init(|| RwLock::new(None));

    // Fast path: already loaded
    if let Ok(lock) = global.read()
        && let Some(ref db) = *lock
    {
        return Some(db.clone());
    }

    // Attempt to discover Songlengths.md5 path
    let discovered_path = find_songlengths_file(media_path)?;
    match SonglengthDb::load_from_file(&discovered_path) {
        Ok(db) => {
            if let Ok(mut lock) = global.write() {
                *lock = Some(db.clone());
            }
            Some(db)
        }
        Err(e) => {
            tracing::warn!(
                "Failed to load Songlengths.md5 at {}: {}",
                discovered_path.display(),
                e
            );
            None
        }
    }
}

/// Search candidate paths for `Songlengths.md5` or `Songlengths.txt`.
pub fn find_songlengths_file(media_path: Option<&Path>) -> Option<PathBuf> {
    // 1. Check custom path from CLI/config
    if let Some(custom) = CUSTOM_DB_PATH.get()
        && let Ok(lock) = custom.read()
        && let Some(ref p) = *lock
        && p.is_file()
    {
        return Some(p.clone());
    }

    let candidates = [
        "Songlengths.md5",
        "Songlengths.txt",
        "DOCUMENTS/Songlengths.md5",
        "DOCUMENTS/Songlengths.txt",
        "docs/Songlengths.md5",
        "docs/Songlengths.txt",
    ];

    // 2. Check in media file directory and parent dirs (e.g. HVSC root)
    if let Some(mp) = media_path {
        let mut cur = if mp.is_file() { mp.parent() } else { Some(mp) };

        for _ in 0..4 {
            if let Some(dir) = cur {
                for candidate in &candidates {
                    let path = dir.join(candidate);
                    if path.is_file() {
                        return Some(path);
                    }
                }
                cur = dir.parent();
            } else {
                break;
            }
        }
    }

    // 3. Check relative to current working directory
    for candidate in &candidates {
        let path = PathBuf::from(candidate);
        if path.is_file() {
            return Some(path);
        }
    }

    None
}

/// Parse space-separated duration strings (e.g. "3:55.594 1:01.288 0:06") into Vec<Duration>.
pub fn parse_durations_list(times_str: &str) -> Vec<Duration> {
    let mut result = Vec::new();
    for token in times_str.split_whitespace() {
        if let Some(dur) = parse_single_duration(token) {
            result.push(dur);
        }
    }
    result
}

/// Parse a single timestamp format like "M:SS", "M:SS.fraction", or "SS".
pub fn parse_single_duration(s: &str) -> Option<Duration> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }

    if let Some((mins_str, secs_str)) = trimmed.split_once(':') {
        let mins: f64 = mins_str.parse().ok()?;
        let secs: f64 = secs_str.parse().ok()?;
        let total_secs = mins * 60.0 + secs;
        if total_secs >= 0.0 {
            Some(Duration::from_secs_f64(total_secs))
        } else {
            None
        }
    } else if let Ok(secs) = trimmed.parse::<f64>() {
        if secs >= 0.0 {
            Some(Duration::from_secs_f64(secs))
        } else {
            None
        }
    } else {
        None
    }
}

/// A small error type for parsing a 32-character hex string.
#[derive(Debug)]
pub struct HexParseError;

/// Convert a 32-character hex string into a 16-byte array.
pub fn hex_to_16bytes(s: &str) -> Result<[u8; 16], HexParseError> {
    if s.len() != 32 {
        return Err(HexParseError);
    }
    let mut bytes = [0u8; 16];
    for i in 0..16 {
        let byte_str = &s[i * 2..i * 2 + 2];
        bytes[i] = u8::from_str_radix(byte_str, 16).map_err(|_| HexParseError)?;
    }
    Ok(bytes)
}

/// Compute the standard HVSC MD5 checksum for a SID file payload.
pub fn compute_sid_md5(
    data: &[u8],
    data_offset: usize,
    init_addr: u16,
    play_addr: u16,
    songs: u16,
    speed_bits: u32,
    is_ntsc: bool,
) -> [u8; 16] {
    let mut hasher = Md5::new();

    // 1. Data payload
    if data_offset < data.len() {
        hasher.update(&data[data_offset..]);
    }

    // 2. Init address (little-endian)
    hasher.update(init_addr.to_le_bytes());

    // 3. Play address (little-endian)
    hasher.update(play_addr.to_le_bytes());

    // 4. Songs count (little-endian)
    hasher.update(songs.to_le_bytes());

    // 5. Per-song speed bytes
    for song_idx in 0..songs {
        let bit = if song_idx < 32 {
            (speed_bits >> song_idx) & 1
        } else {
            (speed_bits >> 31) & 1
        };

        let speed_byte = if is_ntsc || bit != 0 { 60u8 } else { 0u8 };
        hasher.update([speed_byte]);
    }

    let result = hasher.finalize();
    let mut hash = [0u8; 16];
    hash.copy_from_slice(&result);
    hash
}

/// Compute whole-file MD5 checksum.
pub fn compute_file_md5(data: &[u8]) -> [u8; 16] {
    let mut hasher = Md5::new();
    hasher.update(data);
    let result = hasher.finalize();
    let mut hash = [0u8; 16];
    hash.copy_from_slice(&result);
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_single_duration() {
        assert_eq!(parse_single_duration("1:17"), Some(Duration::from_secs(77)));
        assert_eq!(
            parse_single_duration("4:33.108"),
            Some(Duration::from_secs_f64(273.108))
        );
        assert_eq!(
            parse_single_duration("0:40.923"),
            Some(Duration::from_secs_f64(40.923))
        );
        assert_eq!(parse_single_duration("45"), Some(Duration::from_secs(45)));
    }

    #[test]
    fn test_parse_durations_list() {
        let list = parse_durations_list("5:17 1:00 0:42");
        assert_eq!(list.len(), 3);
        assert_eq!(list[0], Duration::from_secs(317));
        assert_eq!(list[1], Duration::from_secs(60));
        assert_eq!(list[2], Duration::from_secs(42));
    }

    #[test]
    fn test_hex_to_16bytes() {
        let hex = "6d019ecba831a9f853675aac29a61c10";
        let bytes = hex_to_16bytes(hex).expect("valid hex");
        assert_eq!(bytes[0], 0x6d);
        assert_eq!(bytes[1], 0x01);
        assert_eq!(bytes[15], 0x10);
    }

    #[test]
    fn test_find_songlengths_file() {
        let dir = std::env::temp_dir().join(format!("t_viz_songlen_find_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let sl_path = dir.join("Songlengths.md5");
        std::fs::write(&sl_path, "dummy").expect("write dummy Songlengths.md5");

        let found = find_songlengths_file(Some(&dir));
        assert_eq!(
            found,
            Some(sl_path.clone()),
            "Should find Songlengths.md5 in directory"
        );

        let _ = std::fs::remove_file(&sl_path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn test_load_real_songlengths_md5_hash_and_filename() {
        // Read Commando.sid test fixture
        let fixture_path = Path::new("tests/fixtures/sid/Commando.sid");
        assert!(
            fixture_path.is_file(),
            "Fixture tests/fixtures/sid/Commando.sid must exist"
        );

        let sid_data = std::fs::read(fixture_path).expect("read Commando.sid fixture");
        let header = crate::audio::sid::backend::SidHeader::parse(&sid_data)
            .expect("parse Commando.sid header");
        assert_eq!(header.name, "Commando");
        assert_eq!(header.author, "Rob Hubbard");
        assert_eq!(header.songs, 19);

        // Whole-file MD5 matches the HVSC Songlengths database key for Commando.sid
        let file_md5 = compute_file_md5(&sid_data);
        let expected_hash = hex_to_16bytes("6d019ecba831a9f853675aac29a61c10").unwrap();
        assert_eq!(
            file_md5, expected_hash,
            "Commando.sid file MD5 hash should match HVSC entry"
        );

        // Database snippet for Commando.sid
        let snippet = "\
; /MUSICIANS/H/Hubbard_Rob/Commando.sid
6d019ecba831a9f853675aac29a61c10=3:55.594 1:01.288 0:06 0:01.124 0:00.645 0:00.964 0:04.435 0:01.882 0:03.518 0:05.592 0:03.5 0:01.922 0:02.879 0:00.804 0:01.124 0:02.7 0:02.281 0:01.503 0:00.824
";
        let db = SonglengthDb::load_from_str(snippet);
        assert!(
            !db.is_empty(),
            "Database should contain parsed Commando.sid entries"
        );

        // 1. Commando.sid hash lookup using computed file MD5 from fixture file
        let dur1 = db.get_duration(Some(&file_md5), None, 1);
        assert!(dur1.is_some(), "Subtune 1 duration should be found by hash");
        assert_eq!(dur1.unwrap(), Duration::from_secs_f64(235.594));

        // 2. Commando.sid filename lookup (standalone filename without full HVSC path)
        let dur_fn = db.get_duration(None, Some("Commando.sid"), 1);
        assert!(
            dur_fn.is_some(),
            "Subtune 1 duration should be found by filename"
        );
        assert_eq!(dur_fn.unwrap(), Duration::from_secs_f64(235.594));

        // 3. Commando.sid relative path lookup
        let dur_path = db.get_duration(None, Some("MUSICIANS/H/Hubbard_Rob/Commando.sid"), 2);
        assert!(
            dur_path.is_some(),
            "Subtune 2 duration should be found by path"
        );
        assert_eq!(dur_path.unwrap(), Duration::from_secs_f64(61.288));

        // 4. Case-insensitive basename lookup from local path
        let dur_local = db.get_duration(None, Some("C:\\Users\\user\\Music\\commando.sid"), 1);
        assert!(
            dur_local.is_some(),
            "Subtune 1 duration should be found by local filepath"
        );
        assert_eq!(dur_local.unwrap(), Duration::from_secs_f64(235.594));

        // 5. Additional subtune duration lookup (subtune 3)
        let dur3 = db.get_duration(Some(&file_md5), None, 3);
        assert_eq!(dur3, Some(Duration::from_secs(6)));
    }
}
