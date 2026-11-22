use std::fs;
use std::io::Read;
use std::path::Path;
use zip::ZipArchive;

pub fn read_zip_entry(zip_path: &Path, ext: &str) -> Result<(String, String), String> {
    let file = fs::File::open(zip_path)
        .map_err(|e| format!("Failed to open {}: {}", zip_path.display(), e))?;
    let mut archive = ZipArchive::new(file)
        .map_err(|e| format!("Failed to read zip {}: {}", zip_path.display(), e))?;

    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Failed to read zip entry: {}", e))?;
        let name = entry
            .name()
            .map_err(|e| format!("Failed to read zip entry name: {}", e))?
            .into_owned();
        if name.ends_with(ext) && !entry.is_dir() {
            let mut buf = Vec::new();
            entry.read_to_end(&mut buf).map_err(|e| {
                format!("Failed to read {} from {}: {}", name, zip_path.display(), e)
            })?;
            let content = String::from_utf8_lossy(&buf).into_owned();
            return Ok((name, content));
        }
    }
    Err(format!("No '{}' file found in {}", ext, zip_path.display()))
}

pub fn read_shader_from_zip(
    zip_path: &Path,
) -> Result<(String, String, super::ShaderFormat), String> {
    let ext = zip_path.extension().and_then(|e| e.to_str()).unwrap_or("");

    if ext != "zip" {
        return Err(format!("Not a zip file: {}", zip_path.display()));
    }

    if let Ok((name, content)) = read_zip_entry(zip_path, ".json") {
        if content.contains("\"renderpass\"")
            && content.contains("\"code\"")
            && content.contains("mainImage")
        {
            return Ok((name, content, super::ShaderFormat::GlslShaderToy));
        }
        return Ok((name, content, super::ShaderFormat::Unknown));
    }

    if let Ok((name, content)) = read_zip_entry(zip_path, ".fs") {
        return Ok((name, content, super::ShaderFormat::GlslGeneric));
    }

    Err(format!(
        "No recognizable shader file (.json/.fs) in {}",
        zip_path.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_read_zip_entry_not_a_zip() {
        let result = read_zip_entry(Path::new("nonexistent.zip"), ".json");
        assert!(result.is_err());
    }

    #[test]
    fn test_read_shader_from_zip_non_zip_ext() {
        let result = read_shader_from_zip(Path::new("test.glsl"));
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Not a zip file"));
    }
}
