use crate::model::{ForwardGroup, Model};
use crate::sampler::{Sampler, SamplingParams};
use crate::tokenizer::ByteDecoder;
use anyhow::{Context, Result, ensure};
use std::path::Path;
use std::time::Instant;

use crate::engine::PREFILL_CHUNK;

/// Initialize the global rayon thread pool once.
pub fn init_threads(threads: usize) {
    crate::kernels::configure_compute_thread();
    let n = threads.max(1);
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .start_handler(|_| crate::kernels::configure_compute_thread())
        .build_global();
}

/// Tokenize a simple chat prompt for benchmarking.
fn bench_prompt_text(
    target_tokens: usize,
    mistral: Option<crate::mistral::Format>,
) -> Result<String> {
    let base = "The quick brown fox jumps over the lazy dog. ";
    let mut user = String::from("Please answer briefly and accurately. ");
    let mut words = user.split_whitespace().count();
    let step = base.split_whitespace().count();
    while words < target_tokens.max(8) {
        user.push_str(base);
        words += step;
    }
    if let Some(format) = mistral {
        let message = serde_json::from_value(serde_json::json!({"role":"user", "content":user}))?;
        crate::mistral::render(format, &[message], None)
    } else {
        Ok(format!(
            "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ))
    }
}

pub struct BenchResult {
    pub prompt_tokens: usize,
    pub decode_steps: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub text: String,
    pub memory: crate::memory::MemoryPlan,
}

pub fn run_bench(
    model_path: &Path,
    gen_tokens: usize,
    prompt_tokens: usize,
    threads: usize,
    backend: crate::backend::Backend,
    gpu_device: usize,
    options: crate::options::ContextOptions,
    context: Option<usize>,
) -> Result<BenchResult> {
    run_profile(
        model_path,
        gen_tokens,
        prompt_tokens,
        threads,
        backend,
        gpu_device,
        options,
        context,
        1,
    )
}

pub fn run_profile(
    model_path: &Path,
    gen_tokens: usize,
    prompt_tokens: usize,
    threads: usize,
    backend: crate::backend::Backend,
    gpu_device: usize,
    options: crate::options::ContextOptions,
    context: Option<usize>,
    slots: usize,
) -> Result<BenchResult> {
    ensure!(slots > 0, "benchmark needs at least one slot");
    init_threads(threads);
    if std::env::var_os("LMRS_PROFILE").is_some() {
        crate::model::PROFILE.store(true, std::sync::atomic::Ordering::Relaxed);
        crate::model::prof_reset();
    }
    let t_load = Instant::now();
    let mut model = Model::open(model_path, 64)?;
    let prompt_text = bench_prompt_text(prompt_tokens, model.tok.mistral_format())?;
    let tokens = model.tok.encode(&prompt_text);
    let needed = tokens
        .len()
        .checked_add(gen_tokens.max(1))
        .context("benchmark length overflow")?;
    let ctx = context.unwrap_or(needed.max(64));
    ensure!(
        needed <= ctx,
        "benchmark requires {needed} tokens, configured context is {ctx}"
    );
    model.set_context(ctx, options)?;
    model.set_backend(backend, gpu_device, slots)?;
    let memory = model
        .memory_plan
        .clone()
        .context("missing benchmark memory plan")?;
    let load_secs = t_load.elapsed().as_secs_f64();
    eprintln!("Benchmark backend: {}", model.backend_name());
    let mut kv = (0..slots)
        .map(|_| model.new_cache(ctx))
        .collect::<Result<Vec<_>>>()?;

    let mut sampler = Sampler::new(Some(42));
    let params = SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        repetition_penalty: 1.0,
        seed: None,
    };

    // Prefill in chunks.
    let t_prefill = Instant::now();
    let mut pos = 0usize;
    let mut logits = vec![0f32; model.cfg.vocab_size];
    let mut chunk_idx = 0usize;
    let total_chunks = tokens.len().div_ceil(PREFILL_CHUNK);
    while pos < tokens.len() {
        let end = (pos + PREFILL_CHUNK).min(tokens.len());
        let last = end == tokens.len();
        let out = model.forward(
            &mut kv,
            &[ForwardGroup {
                slot: 0,
                tokens: &tokens[pos..end],
                start_pos: pos,
            }],
            &[last],
        )?;
        if let Some(Some(l)) = out.into_iter().next() {
            logits = l;
        }
        pos = end;
        chunk_idx += 1;
        eprintln!(
            "  prefill chunk {chunk_idx}/{total_chunks} ({pos}/{} tokens)",
            tokens.len()
        );
    }
    let prefill_secs = t_prefill.elapsed().as_secs_f64();
    let prefill_tps = tokens.len() as f64 / prefill_secs.max(1e-9);
    if std::env::var_os("LMRS_PROFILE").is_some() {
        eprintln!("Prefill compute profile:");
        crate::model::prof_report();
        crate::model::prof_reset();
    }

    let mut decoder = ByteDecoder::new();
    let mut text = String::new();
    let mut generated = Vec::new();
    let mut next = sampler.sample(&logits, &params, &generated);
    let t_decode = Instant::now();
    let mut pos = tokens.len();
    let mut count = 0usize;
    let mut decode_steps = 0usize;
    while count < gen_tokens {
        if model.tok.is_eos(next) {
            break;
        }
        generated.push(next);
        text.push_str(&decoder.push(model.tok.token_to_bytes(next)));
        count += 1;
        if count >= gen_tokens || pos >= ctx {
            break;
        }
        let out = model.forward(
            &mut kv,
            &[ForwardGroup {
                slot: 0,
                tokens: &[next],
                start_pos: pos,
            }],
            &[true],
        )?;
        pos += 1;
        logits = out.into_iter().next().unwrap().unwrap();
        next = sampler.sample(&logits, &params, &generated);
        decode_steps += 1;
    }
    let decode_secs = t_decode.elapsed().as_secs_f64();
    text.push_str(&decoder.finish());

    eprintln!("Model loaded in {load_secs:.2}s");
    eprintln!(
        "Prompt: {} tokens, prefill {:.2}s ({:.1} tok/s)",
        tokens.len(),
        prefill_secs,
        prefill_tps
    );
    eprintln!(
        "Decode: {} steps in {:.2}s ({:.2} tok/s); {} generated tokens including the prefill token",
        decode_steps,
        decode_secs,
        decode_steps as f64 / decode_secs.max(1e-9),
        count,
    );
    if std::env::var_os("LMRS_PROFILE").is_some() {
        crate::model::prof_report();
    }
    Ok(BenchResult {
        prompt_tokens: tokens.len(),
        decode_steps,
        prefill_secs,
        decode_secs,
        text,
        memory,
    })
}
