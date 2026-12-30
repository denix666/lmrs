use crate::catalog::ModelSpec;
use crate::config::model_path;
use crate::hardware::{free_space_for, human_bytes};
use anyhow::{Context, Result, anyhow, bail};
use futures_util::StreamExt;
use std::fs::{self, File, OpenOptions};
use std::io::{IsTerminal, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Download a catalog model into `models_dir` with resume support.
/// Returns the final path. Progress is printed to stderr.
pub async fn download_model(spec: &ModelSpec, models_dir: &Path) -> Result<PathBuf> {
    let final_path = model_path(models_dir, spec.id);
    if is_downloaded(spec, models_dir) {
        eprintln!(
            "{} is already downloaded: {}",
            spec.id,
            final_path.display()
        );
        return Ok(final_path);
    }

    // A stale file with the wrong size is replaced.
    if final_path.exists() {
        let actual = fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0);
        if actual != spec.size_bytes {
            eprintln!(
                "Existing {} has unexpected size {} (expected {}), re-downloading",
                final_path.display(),
                actual,
                spec.size_bytes
            );
            fs::remove_file(&final_path)
                .with_context(|| format!("failed to remove {}", final_path.display()))?;
        }
    }

    let part_path = models_dir.join(format!("{}.part", spec.id));
    let mut existing = match fs::metadata(&part_path) {
        Ok(m) => m.len(),
        Err(_) => 0,
    };
    if existing > spec.size_bytes {
        fs::remove_file(&part_path).ok();
        existing = 0;
    }

    let free = free_space_for(models_dir)?;
    let remaining = spec.size_bytes.saturating_sub(existing);
    if free < remaining + 64 * 1024 * 1024 {
        bail!(
            "not enough disk space in {}: need {}, available {}",
            models_dir.display(),
            human_bytes(remaining),
            human_bytes(free)
        );
    }

    let url = format!(
        "https://huggingface.co/{}/resolve/main/{}",
        spec.repo, spec.filename
    );
    let client = reqwest::Client::builder()
        .user_agent(concat!(
            env!("CARGO_PKG_NAME"),
            "/",
            env!("CARGO_PKG_VERSION")
        ))
        .build()
        .context("failed to build HTTP client")?;
    let mut request = client.get(&url);
    if existing > 0 {
        request = request.header(reqwest::header::RANGE, format!("bytes={existing}-"));
    }
    let response = request
        .send()
        .await
        .with_context(|| format!("failed to request {url}"))?;
    let status = response.status();
    if !status.is_success() {
        bail!("download failed for {}: HTTP {}", spec.id, status);
    }

    let mut file = if existing > 0 && status == reqwest::StatusCode::PARTIAL_CONTENT {
        let mut f = OpenOptions::new()
            .write(true)
            .open(&part_path)
            .with_context(|| format!("failed to open {}", part_path.display()))?;
        f.seek(SeekFrom::Start(existing))?;
        f
    } else {
        // Server ignored Range or this is a fresh download.
        existing = 0;
        OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&part_path)
            .with_context(|| format!("failed to create {}", part_path.display()))?
    };

    eprintln!(
        "Downloading {} ({}) from huggingface.co/{}{}",
        spec.name,
        human_bytes(spec.size_bytes),
        spec.repo,
        if existing > 0 {
            format!(" (resuming at {})", human_bytes(existing))
        } else {
            String::new()
        }
    );

    let is_tty = std::io::stderr().is_terminal();
    let started = Instant::now();
    let mut last_print = Instant::now();
    let mut downloaded = existing;
    let mut stream = response.bytes_stream();
    let mut last_error: Option<anyhow::Error> = None;
    while let Some(chunk) = stream.next().await {
        match chunk {
            Ok(bytes) => {
                if let Err(e) = file.write_all(&bytes) {
                    last_error = Some(anyhow!("write failed: {e}"));
                    break;
                }
                downloaded += bytes.len() as u64;
                if last_print.elapsed() >= Duration::from_millis(200) {
                    let pct = downloaded as f64 / spec.size_bytes as f64 * 100.0;
                    let speed = (downloaded.saturating_sub(existing)) as f64
                        / started.elapsed().as_secs_f64().max(0.001);
                    let line = format!(
                        "  {:>5.1}%  {} / {}  {}/s",
                        pct,
                        human_bytes(downloaded),
                        human_bytes(spec.size_bytes),
                        human_bytes(speed as u64),
                    );
                    if is_tty {
                        eprint!("\r{line}   ");
                    } else {
                        eprintln!("{line}");
                    }
                    let _ = std::io::stderr().flush();
                    last_print = Instant::now();
                }
            }
            Err(e) => {
                last_error = Some(anyhow!("network error: {e}"));
                break;
            }
        }
    }
    if is_tty {
        eprintln!();
    }
    file.flush().ok();
    drop(file);

    if let Some(err) = last_error {
        bail!(
            "download of {} interrupted after {} (partial file kept at {}, rerun to resume): {err}",
            spec.id,
            human_bytes(downloaded),
            part_path.display()
        );
    }
    if downloaded != spec.size_bytes {
        bail!(
            "download of {} finished with size {} but expected {}",
            spec.id,
            downloaded,
            spec.size_bytes
        );
    }

    // Basic GGUF sanity check before publishing the file.
    let mut magic = [0u8; 4];
    {
        use std::io::Read;
        let mut f = File::open(&part_path)?;
        f.read_exact(&mut magic)
            .context("downloaded file is too small to be a GGUF model")?;
    }
    if &magic != b"GGUF" {
        bail!(
            "downloaded file {} does not start with GGUF magic",
            part_path.display()
        );
    }

    fs::rename(&part_path, &final_path).with_context(|| {
        format!(
            "failed to rename {} to {}",
            part_path.display(),
            final_path.display()
        )
    })?;
    eprintln!("Saved {} to {}", spec.id, final_path.display());
    Ok(final_path)
}

/// Check that the model file exists with the expected size.
pub fn is_downloaded(spec: &ModelSpec, models_dir: &Path) -> bool {
    fs::metadata(model_path(models_dir, spec.id))
        .map(|m| m.is_file() && m.len() == spec.size_bytes)
        .unwrap_or(false)
}
