//! Single-threaded scheduler owning the model and KV caches, with batched
//! decode across slots and chunked prefill.

use crate::bench::init_threads;
use crate::constraints::{GuidanceFactory, OutputConstraint};
use crate::model::{ForwardGroup, KvCache, Model};
use crate::parser::{Delta, OutputParser, StopGate};
use crate::sampler::{Sampler, SamplingParams};
use crate::serving::{EventSender, Failure, Runtime, ServingOptions};
use crate::tokenizer::{ByteDecoder, Tokenizer};
use anyhow::{Result, bail};
use std::cmp::Reverse;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::{Receiver, Sender, channel, error::TryRecvError};

/// Large batches amortize weight dequantization and GEMM packing. Reduce the
/// chunk while another slot is decoding to keep streamed output responsive.
pub const PREFILL_CHUNK: usize = 128;
const RESPONSIVE_PREFILL_CHUNK: usize = 32;

pub struct GenerationRequest {
    pub initial_reasoning: bool,
    pub tool_schemas: Vec<serde_json::Value>,
    /// History IDs reserved by formats with compact tool-call identifiers.
    pub prior_tool_call_ids: Vec<String>,
    pub id: String,
    pub prompt_tokens: Vec<u32>,
    pub turn_checkpoint: Option<usize>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub stop: Vec<String>,
    pub events: EventSender,
    pub constraint: Option<OutputConstraint>,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Delta(Delta),
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
    },
    Error(Failure),
}

#[derive(Debug, Clone)]
pub struct EngineInfo {
    pub architecture: String,
    pub rope: crate::rope::RopeInfo,
    pub memory: Option<crate::memory::MemoryPlan>,
    pub backend: String,
    pub device: Option<String>,
    pub model_id: String,
    pub max_ctx: usize,
    pub slots: usize,
}

pub struct EngineHandle {
    tx: Option<Sender<QueuedRequest>>,
    worker: Option<std::thread::JoinHandle<()>>,
    pub info: Arc<EngineInfo>,
    pub tokenizer: Arc<Tokenizer>,
    pub runtime: Arc<Runtime>,
    pub constraints: Arc<GuidanceFactory>,
}

struct QueuedRequest {
    request: GenerationRequest,
    submitted: Instant,
}

impl EngineHandle {
    pub async fn submit(&self, request: GenerationRequest) -> std::result::Result<(), Failure> {
        if !self.is_ready() {
            return Err(Failure::new(
                "engine_unavailable",
                "inference engine is not accepting requests",
            ));
        }
        let context = request.events.context().clone();
        if !context.reserve_tokens(request.prompt_tokens.len()) {
            context.finish("rejected");
            return Err(Failure::new(
                "server_overloaded",
                "buffered prompt token limit reached",
            ));
        }
        context.queue();
        self.tx
            .as_ref()
            .unwrap()
            .try_send(QueuedRequest {
                request,
                submitted: Instant::now(),
            })
            .map_err(|_| {
                context.finish("rejected");
                Failure::new(
                    "server_overloaded",
                    "inference queue is full or unavailable",
                )
            })
    }

    pub fn is_ready(&self) -> bool {
        !self.runtime.stopping.load(Ordering::Acquire)
            && self.tx.as_ref().is_some_and(|tx| !tx.is_closed())
            && self
                .worker
                .as_ref()
                .is_some_and(|worker| !worker.is_finished())
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        self.runtime.stopping.store(true, Ordering::Release);
        // Close admission, then wait for the owner of model/CUDA resources.
        // A detached CUDA destructor racing process exit can crash the driver.
        drop(self.tx.take());
        if let Some(worker) = self.worker.take() {
            if worker.join().is_err() {
                eprintln!("inference worker terminated unexpectedly during shutdown");
            }
        }
    }
}

enum Phase {
    Prefill {
        tokens: Vec<u32>,
        processed: usize,
    },
    Decode {
        pending: Option<u32>,
        next_pos: usize,
    },
}

struct GenState {
    id: String,
    started: Instant,
    last_progress: Instant,
    status: &'static str,
    events: EventSender,
    prefill_finished: Option<Instant>,
    first_output: bool,
    generated_bytes: usize,
    prompt_len: usize,
    cached_tokens: usize,
    turn_checkpoint: Option<usize>,
    max_tokens: usize,
    sampling: SamplingParams,
    sampler: Sampler,
    stop_gate: StopGate,
    parser: OutputParser,
    decoder: ByteDecoder,
    generated: Vec<u32>,
    completion_tokens: usize,
    phase: Phase,
    constraint: Option<OutputConstraint>,
    metrics_recorded: bool,
    masked_logits: Vec<f32>,
}

impl GenState {
    fn is_cancelled(&self) -> bool {
        self.events.is_closed()
    }
    fn record_metrics(&mut self) {
        if self.metrics_recorded {
            return;
        }
        let context = self.events.context();
        if let Some(finished) = self.prefill_finished {
            context.runtime.observe("decode", finished.elapsed());
        }
        context.record_generation(
            self.completion_tokens,
            self.cached_tokens,
            self.parser.tool_parse_stats(),
        );
        self.metrics_recorded = true;
    }
}

impl Drop for GenState {
    fn drop(&mut self) {
        self.record_metrics();
        let context = self.events.context();
        context.finish(self.status);
        eprintln!(
            "[engine] id={} status={} prompt_tokens={} cached_tokens={} completion_tokens={} elapsed={:.2}s",
            self.id,
            self.status,
            self.prompt_len,
            self.cached_tokens,
            self.completion_tokens,
            self.started.elapsed().as_secs_f64(),
        );
    }
}

enum TokenOutcome {
    Continue,
    Finished,
}

enum StepOutcome {
    Continue,
    Finished,
    Cancelled,
}

/// Spawn the inference scheduler thread. `threads == 0` selects logical CPUs.
#[cfg(test)]
pub fn spawn_engine(
    model: Model,
    model_id: String,
    n_slots: usize,
    threads: usize,
) -> Result<EngineHandle> {
    spawn_engine_with_options(model, model_id, n_slots, threads, ServingOptions::default())
}

pub fn spawn_engine_with_options(
    model: Model,
    model_id: String,
    n_slots: usize,
    threads: usize,
    serving: ServingOptions,
) -> Result<EngineHandle> {
    let hw_threads = if threads > 0 {
        threads
    } else {
        crate::hardware::Hardware::detect().default_threads()
    };
    init_threads(hw_threads);

    let n_ctx = model.max_ctx;
    let n_slots = n_slots.max(1);
    let kvs: Vec<KvCache> = (0..n_slots)
        .map(|_| model.new_cache(n_ctx))
        .collect::<Result<_>>()?;
    let info = Arc::new(EngineInfo {
        architecture: model.gguf.arch().to_string(),
        rope: model.rope.info.clone(),
        memory: model.memory_plan.clone(),
        backend: model.backend_name().to_string(),
        device: model.device_name(),
        model_id,
        max_ctx: n_ctx,
        slots: n_slots,
    });
    let tokenizer = model.tok.clone();
    let runtime = Runtime::new(serving, n_ctx, n_slots)?;
    let (tx, rx) = channel::<QueuedRequest>(runtime.limits.request_limit);
    let worker_runtime = runtime.clone();
    let worker = std::thread::Builder::new()
        .name("lmrs-engine".to_string())
        .spawn(move || scheduler_loop(model, kvs, rx, worker_runtime))
        .map_err(|e| anyhow::anyhow!("failed to spawn engine thread: {e}"))?;
    Ok(EngineHandle {
        tx: Some(tx),
        worker: Some(worker),
        info,
        tokenizer,
        runtime,
        constraints: Arc::new(GuidanceFactory::default()),
    })
}

fn scheduler_loop(
    model: Model,
    mut kvs: Vec<KvCache>,
    mut rx: Receiver<QueuedRequest>,
    runtime: Arc<Runtime>,
) {
    crate::kernels::configure_compute_thread();
    let n_slots = kvs.len();
    let n_ctx = model.max_ctx;
    let mut gens: Vec<Option<GenState>> = (0..n_slots).map(|_| None).collect();
    let mut queue: VecDeque<QueuedRequest> = VecDeque::new();
    // Only tokens whose complete forward pass succeeded are represented here.
    // Idle slots retain their K/V data; no extra full-sized cache is allocated.
    let mut prefixes: Vec<Vec<u32>> = vec![Vec::new(); n_slots];

    loop {
        if runtime.stopping.load(Ordering::Acquire) {
            rx.close();
        }
        loop {
            match rx.try_recv() {
                Ok(req) => queue.push_back(req),
                Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
            }
        }

        queue.retain(|queued| {
            let events = &queued.request.events;
            if events.is_closed() {
                return false;
            }
            if queued.submitted.elapsed()
                >= Duration::from_millis(runtime.limits.options.queue_timeout_ms)
            {
                events.fail(Failure::new(
                    "queue_timeout",
                    "request expired while waiting for an inference slot",
                ));
                return false;
            }
            if events.context().expired() {
                events.fail(Failure::new("request_timeout", "request deadline exceeded"));
                return false;
            }
            true
        });

        // Release disconnected slots before matching queued requests to their
        // retained prefixes, so cancellation does not force a cache miss.
        for g in &mut gens {
            if let Some(state) = g.as_ref() {
                if state.events.context().expired() {
                    state
                        .events
                        .fail(Failure::new("request_timeout", "request deadline exceeded"));
                }
            }
            if g.as_ref().is_some_and(GenState::is_cancelled) {
                *g = None;
            }
        }

        // Admit queued requests into free slots.
        loop {
            let Some(next) = queue.front() else {
                break;
            };
            let available = (0..n_slots).filter(|&si| gens[si].is_none());
            let Some((free, cached_tokens)) = choose_prefix_slot_with(
                &prefixes,
                available,
                &next.request.prompt_tokens,
                |slot, matched| model.reusable_prefix(&kvs[slot], matched),
            ) else {
                break;
            };
            let Some(queued) = queue.pop_front() else {
                break;
            };
            let req = queued.request;
            if req.events.is_closed() {
                continue;
            }
            let prompt_len = req.prompt_tokens.len();
            let max_gen = n_ctx.saturating_sub(prompt_len);
            let bad_token = req
                .prompt_tokens
                .iter()
                .find(|&&t| t as usize >= model.cfg.vocab_size)
                .copied();
            let error = if prompt_len == 0 {
                Some("prompt is empty".to_string())
            } else if bad_token.is_some() {
                Some(format!(
                    "prompt contains token id {} outside vocabulary (size {})",
                    bad_token.unwrap(),
                    model.cfg.vocab_size
                ))
            } else if max_gen == 0 {
                Some(format!(
                    "prompt is {prompt_len} tokens, which fills the {n_ctx}-token context; shorten the prompt"
                ))
            } else if req
                .turn_checkpoint
                .is_some_and(|p| p == 0 || p >= prompt_len)
            {
                Some("turn checkpoint must be inside the prompt".to_string())
            } else if req.max_tokens == 0 {
                Some("max_tokens must be at least 1".to_string())
            } else {
                None
            };
            if let Some(msg) = error {
                req.events.fail(msg.into());
                continue;
            }
            let max_tokens = req.max_tokens.min(max_gen);
            req.events
                .context()
                .runtime
                .observe("queue", queued.submitted.elapsed());
            if !req.events.context().start() {
                continue;
            }
            let restore_started = Instant::now();
            if let Err(error) = model.restore_cache(&mut kvs, free, cached_tokens) {
                prefixes[free].clear();
                req.events.fail(Failure::from(format!(
                    "cannot restore prefix state: {error:#}"
                )));
                continue;
            }
            req.events
                .context()
                .runtime
                .observe("cache_restore", restore_started.elapsed());
            prefixes[free].truncate(cached_tokens);
            let sampler = Sampler::new(req.sampling.seed);
            let mut parser = model.tok.protocol().parser(
                req.initial_reasoning,
                &req.tool_schemas,
                req.constraint.as_ref().is_some_and(|c| c.json_output),
            );
            parser.reserve_tool_call_ids(&req.prior_tool_call_ids);
            let slot_state = GenState {
                id: req.id,
                started: Instant::now(),
                last_progress: Instant::now(),
                status: "cancelled",
                events: req.events,
                prefill_finished: None,
                first_output: false,
                generated_bytes: 0,
                prompt_len,
                cached_tokens,
                turn_checkpoint: req.turn_checkpoint,
                max_tokens,
                sampling: req.sampling,
                sampler,
                stop_gate: StopGate::new(req.stop),
                parser,
                decoder: ByteDecoder::new(),
                generated: Vec::new(),
                completion_tokens: 0,
                constraint: req.constraint,
                metrics_recorded: false,
                masked_logits: Vec::new(),
                phase: Phase::Prefill {
                    tokens: req.prompt_tokens,
                    processed: cached_tokens,
                },
            };
            eprintln!(
                "[engine] id={} slot={} cached_tokens={} prefill={}/{}",
                slot_state.id, free, cached_tokens, cached_tokens, prompt_len
            );
            gens[free] = Some(slot_state);
        }

        if gens.iter().all(|g| g.is_none()) && queue.is_empty() {
            match rx.blocking_recv() {
                Some(req) => {
                    queue.push_back(req);
                    continue;
                }
                None => break,
            }
        }

        // One prefill chunk per slot in prefill phase.
        let prefill_chunk = if gens
            .iter()
            .flatten()
            .any(|g| matches!(g.phase, Phase::Decode { .. }))
        {
            RESPONSIVE_PREFILL_CHUNK
        } else {
            PREFILL_CHUNK
        };
        for si in 0..n_slots {
            let is_prefill = matches!(
                gens[si].as_ref().map(|g| &g.phase),
                Some(Phase::Prefill { .. })
            );
            if !is_prefill {
                continue;
            }
            let outcome = {
                let g = gens[si].as_mut().unwrap();
                match step_prefill(&model, &mut kvs, si, &mut prefixes[si], g, prefill_chunk) {
                    Ok(outcome) => outcome,
                    Err(err) => {
                        // A failed forward may have overwritten only some layers.
                        prefixes[si].clear();
                        g.status = "error";
                        g.events.fail(format!("inference error: {err:#}").into());
                        StepOutcome::Finished
                    }
                }
            };
            if matches!(outcome, StepOutcome::Finished | StepOutcome::Cancelled) {
                gens[si] = None;
            }
        }

        // Batched decode across all slots that have a pending token.
        let mut decode_slots: Vec<usize> = Vec::new();
        let mut decode_tokens: Vec<u32> = Vec::new();
        let mut decode_pos: Vec<usize> = Vec::new();
        for si in 0..n_slots {
            let mut cancelled = false;
            let mut need_length_finish = false;
            if let Some(g) = gens[si].as_ref() {
                if let Phase::Decode {
                    pending: Some(tok),
                    next_pos,
                } = &g.phase
                {
                    if g.is_cancelled() {
                        cancelled = true;
                    } else if *next_pos >= kvs[si].max_ctx {
                        need_length_finish = true;
                    } else {
                        decode_slots.push(si);
                        decode_tokens.push(*tok);
                        decode_pos.push(*next_pos);
                    }
                }
            }
            if cancelled {
                gens[si] = None;
            } else if need_length_finish {
                if let Some(g) = gens[si].as_mut() {
                    finish_gen(g, "length");
                }
                gens[si] = None;
            }
        }

        if !decode_slots.is_empty() {
            let groups: Vec<ForwardGroup> = decode_slots
                .iter()
                .enumerate()
                .map(|(j, &si)| ForwardGroup {
                    slot: si,
                    tokens: std::slice::from_ref(&decode_tokens[j]),
                    start_pos: decode_pos[j],
                })
                .collect();
            let want = vec![true; decode_slots.len()];
            match model.forward(&mut kvs, &groups, &want) {
                Ok(logits_all) => {
                    for (j, &si) in decode_slots.iter().enumerate() {
                        debug_assert_eq!(prefixes[si].len(), decode_pos[j]);
                        prefixes[si].push(decode_tokens[j]);
                        let Some(g) = gens[si].as_mut() else {
                            continue;
                        };
                        let Some(Some(logits)) = logits_all.get(j) else {
                            prefixes[si].clear();
                            g.status = "error";
                            g.events.fail(
                                "inference error: no logits produced for decode"
                                    .to_string()
                                    .into(),
                            );
                            gens[si] = None;
                            continue;
                        };
                        let token = match sample_next(g, logits) {
                            Ok(token) => token,
                            Err(error) => {
                                g.status = "error";
                                g.events
                                    .fail(Failure::new("generation_error", error.to_string()));
                                gens[si] = None;
                                continue;
                            }
                        };
                        match process_token(&model, g, token) {
                            TokenOutcome::Continue => {
                                g.phase = Phase::Decode {
                                    pending: Some(token),
                                    next_pos: decode_pos[j] + 1,
                                };
                            }
                            TokenOutcome::Finished => {
                                gens[si] = None;
                            }
                        }
                    }
                }
                Err(err) => {
                    let msg = format!("inference error: {err:#}");
                    for &si in &decode_slots {
                        prefixes[si].clear();
                        if let Some(g) = gens[si].as_mut() {
                            g.status = "error";
                            g.events.fail(msg.clone().into());
                        }
                        gens[si] = None;
                    }
                }
            }
        }
    }
}

/// Select the longest reusable prefix among idle slots. Preserve a long cache
/// when a short, unrelated request (such as title generation) needs a slot.
#[cfg(test)]
fn choose_prefix_slot(
    prefixes: &[Vec<u32>],
    available: impl Iterator<Item = usize>,
    prompt: &[u32],
) -> Option<(usize, usize)> {
    choose_prefix_slot_with(prefixes, available, prompt, |_, matched| matched)
}

fn choose_prefix_slot_with(
    prefixes: &[Vec<u32>],
    available: impl Iterator<Item = usize>,
    prompt: &[u32],
    usable: impl Fn(usize, usize) -> usize,
) -> Option<(usize, usize)> {
    available
        .map(|si| {
            // Recompute at least the last prompt token to obtain fresh logits.
            let matched = prefixes[si]
                .iter()
                .zip(prompt)
                .take_while(|(a, b)| a == b)
                .count()
                .min(prompt.len().saturating_sub(1));
            (si, usable(si, matched))
        })
        .max_by_key(|&(si, matched)| {
            // ChatML and generic system openings match even unrelated requests.
            // Do not evict a long useful cache for such a tiny hit when a
            // shorter/empty idle slot exists. Exact short repeats still win.
            let useful = if matched >= 64 || matched + 1 == prompt.len() {
                matched
            } else {
                0
            };
            (useful, Reverse(prefixes[si].len()), Reverse(si))
        })
}

fn step_prefill(
    model: &Model,
    kvs: &mut [KvCache],
    slot: usize,
    prefix: &mut Vec<u32>,
    slot_state: &mut GenState,
    chunk_size: usize,
) -> Result<StepOutcome> {
    if slot_state.is_cancelled() {
        return Ok(StepOutcome::Cancelled);
    }
    let (start, end, last) = match &slot_state.phase {
        Phase::Prefill { tokens, processed } => {
            let start = *processed;
            let mut end = (start + chunk_size).min(tokens.len());
            if let Some(boundary) = slot_state.turn_checkpoint {
                if start < boundary && boundary < end {
                    end = boundary;
                }
            }
            // Preserve a recurrent checkpoint immediately before the final
            // prompt token, so an exact repeat can recompute only that token.
            if model.hybrid.is_some() && end == tokens.len() && end - start > 1 {
                end -= 1;
            }
            (start, end, end == tokens.len())
        }
        _ => bail!("step_prefill called outside prefill phase"),
    };
    let tokens_slice = match &slot_state.phase {
        Phase::Prefill { tokens, .. } => &tokens[start..end],
        _ => unreachable!(),
    };
    // Preserve global slot IDs: the CUDA backend owns all slot caches itself.
    if slot_state.turn_checkpoint == Some(start) {
        model.checkpoint_turn(kvs, slot, start)?;
    }
    model.checkpoint_cache(kvs, slot, start)?;
    let out = model.forward(
        kvs,
        &[ForwardGroup {
            slot,
            tokens: tokens_slice,
            start_pos: start,
        }],
        &[last],
    )?;
    debug_assert_eq!(prefix.len(), start);
    prefix.extend_from_slice(tokens_slice);
    if let Phase::Prefill { processed, .. } = &mut slot_state.phase {
        *processed = end;
    }
    if last || slot_state.last_progress.elapsed() >= Duration::from_secs(5) {
        let elapsed = slot_state.started.elapsed().as_secs_f64();
        eprintln!(
            "[engine] id={} prefill={}/{} elapsed={:.2}s speed={:.1}tok/s",
            slot_state.id,
            end,
            slot_state.prompt_len,
            elapsed,
            (end - slot_state.cached_tokens) as f64 / elapsed.max(1e-9)
        );
        slot_state.last_progress = Instant::now();
    }
    if !last {
        return Ok(StepOutcome::Continue);
    }
    slot_state.prefill_finished = Some(Instant::now());
    slot_state
        .events
        .context()
        .runtime
        .observe("prefill", slot_state.started.elapsed());
    let logits = out
        .into_iter()
        .next()
        .flatten()
        .ok_or_else(|| anyhow::anyhow!("prefill completed without logits"))?;
    if slot_state.is_cancelled() {
        return Ok(StepOutcome::Cancelled);
    }
    let token = sample_next(slot_state, &logits)?;
    match process_token(model, slot_state, token) {
        TokenOutcome::Continue => {
            let prompt_len = slot_state.prompt_len;
            slot_state.phase = Phase::Decode {
                pending: Some(token),
                next_pos: prompt_len,
            };
            Ok(StepOutcome::Continue)
        }
        TokenOutcome::Finished => {
            if slot_state.is_cancelled() {
                Ok(StepOutcome::Cancelled)
            } else {
                Ok(StepOutcome::Finished)
            }
        }
    }
}

fn sample_next(state: &mut GenState, logits: &[f32]) -> Result<u32> {
    anyhow::ensure!(
        !logits.is_empty() && logits.iter().all(|v| v.is_finite()),
        "model produced non-finite or empty logits"
    );
    if let Some(constraint) = &mut state.constraint {
        let started = Instant::now();
        state.masked_logits.clear();
        state.masked_logits.extend_from_slice(logits);
        constraint.mask(&mut state.masked_logits)?;
        let token = state
            .sampler
            .sample(&state.masked_logits, &state.sampling, &state.generated);
        constraint.consume(token)?;
        state
            .events
            .context()
            .runtime
            .observe("constraint", started.elapsed());
        Ok(token)
    } else {
        Ok(state
            .sampler
            .sample(logits, &state.sampling, &state.generated))
    }
}

fn process_token(model: &Model, slot_state: &mut GenState, token: u32) -> TokenOutcome {
    if slot_state.is_cancelled() {
        return TokenOutcome::Finished;
    }
    if slot_state.completion_tokens == 0 {
        let context = slot_state.events.context();
        context
            .runtime
            .observe("time_to_first_token", context.received.elapsed());
    }
    if std::env::var_os("LMRS_TRACE_TOKENS").is_some() {
        eprintln!(
            "[engine] id={} token={} type={} bytes={:?}",
            slot_state.id,
            token,
            model.tok.token_type(token),
            model.tok.token_to_bytes(token)
        );
    }
    if model.tok.is_eos(token) {
        finish_gen(slot_state, "stop");
        return TokenOutcome::Finished;
    }
    slot_state.completion_tokens += 1;
    if slot_state.last_progress.elapsed() >= Duration::from_secs(5) {
        eprintln!(
            "[engine] id={} decode={}/{} elapsed={:.2}s",
            slot_state.id,
            slot_state.completion_tokens,
            slot_state.max_tokens,
            slot_state.started.elapsed().as_secs_f64()
        );
        slot_state.last_progress = Instant::now();
    }
    slot_state.generated.push(token);
    let bytes = model.tok.token_to_bytes(token);
    slot_state.generated_bytes = slot_state.generated_bytes.saturating_add(bytes.len());
    if slot_state.generated_bytes
        > slot_state
            .events
            .context()
            .runtime
            .limits
            .options
            .max_output_bytes
    {
        slot_state.events.fail(Failure::new(
            "output_limit",
            "generated output byte limit reached",
        ));
        slot_state.status = "error";
        return TokenOutcome::Finished;
    }
    let text = slot_state.decoder.push(bytes);
    let mut stopped = false;
    if !text.is_empty() {
        let (safe, hit) = slot_state.stop_gate.push(&text);
        if !safe.is_empty() {
            let deltas = slot_state.parser.feed(&safe);
            emit_deltas(slot_state, deltas);
        }
        stopped = hit;
    }
    if stopped {
        finish_gen(slot_state, "stop");
        return TokenOutcome::Finished;
    }
    if slot_state.completion_tokens >= slot_state.max_tokens {
        finish_gen(slot_state, "length");
        return TokenOutcome::Finished;
    }
    TokenOutcome::Continue
}

fn finish_gen(slot_state: &mut GenState, reason: &str) {
    if slot_state.is_cancelled() {
        return;
    }
    if reason == "stop" {
        if let Some(constraint) = &mut slot_state.constraint {
            if slot_state.stop_gate.is_stopped() || !constraint.accepting().unwrap_or(false) {
                slot_state.status = "error";
                slot_state.events.fail(Failure::new(
                    "constraint_incomplete",
                    "generation ended before its output constraint was satisfied",
                ));
                return;
            }
        }
    }
    slot_state.status = "completed";
    let tail = slot_state.decoder.finish();
    if !tail.is_empty() {
        let (safe, hit) = slot_state.stop_gate.push(&tail);
        if !safe.is_empty() {
            let deltas = slot_state.parser.feed(&safe);
            emit_deltas(slot_state, deltas);
        }
        let _ = hit;
    }
    let held = slot_state.stop_gate.flush();
    if !held.is_empty() {
        let deltas = slot_state.parser.feed(&held);
        emit_deltas(slot_state, deltas);
    }
    let deltas = slot_state
        .parser
        .finish_with_eos(reason == "stop" && !slot_state.stop_gate.is_stopped());
    emit_deltas(slot_state, deltas);
    if slot_state.is_cancelled() {
        return;
    }
    if reason == "stop" {
        if let Some(constraint) = &slot_state.constraint {
            if let Err(error) = constraint.validate_complete() {
                slot_state.status = "error";
                slot_state
                    .events
                    .fail(Failure::new("constraint_validation", error.to_string()));
                return;
            }
        }
    }
    let tool_stats = slot_state.parser.tool_parse_stats();
    if tool_stats.repaired > 0 || tool_stats.malformed > 0 || tool_stats.unknown > 0 {
        eprintln!(
            "[engine] id={} repaired_tool_calls={} malformed_tool_calls={} unknown_tool_calls={}",
            slot_state.id, tool_stats.repaired, tool_stats.malformed, tool_stats.unknown
        );
    }
    let final_reason = if slot_state.parser.tool_calls() > 0 && reason == "stop" {
        "tool_calls".to_string()
    } else {
        reason.to_string()
    };
    slot_state.record_metrics();
    if slot_state
        .events
        .send(StreamEvent::Done {
            finish_reason: final_reason,
            prompt_tokens: slot_state.prompt_len,
            completion_tokens: slot_state.completion_tokens,
            cached_tokens: slot_state.cached_tokens,
        })
        .is_err()
    {
        slot_state.status = "error";
    }
}

fn emit_deltas(slot_state: &mut GenState, deltas: Vec<Delta>) {
    for delta in deltas {
        if let Some(constraint) = &mut slot_state.constraint {
            if let Err(error) = constraint.observe(&delta) {
                slot_state.status = "error";
                slot_state
                    .events
                    .fail(Failure::new("constraint_validation", error.to_string()));
                break;
            }
        }
        if !slot_state.first_output {
            let context = slot_state.events.context();
            context
                .runtime
                .observe("time_to_first_output", context.received.elapsed());
            slot_state.first_output = true;
        }
        if slot_state.events.send(StreamEvent::Delta(delta)).is_err() {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovered_tool_call_finishes_as_tool_calls_instead_of_stop() {
        let (events, mut receiver) = crate::serving::test_channel();
        let mut state = GenState {
            id: "tool-recovery".into(),
            started: Instant::now(),
            last_progress: Instant::now(),
            status: "running",
            events,
            prefill_finished: None,
            first_output: false,
            generated_bytes: 0,
            prompt_len: 16,
            cached_tokens: 0,
            turn_checkpoint: None,
            max_tokens: 128,
            sampling: SamplingParams::default(),
            sampler: Sampler::new(Some(1)),
            stop_gate: StopGate::new(Vec::new()),
            parser: OutputParser::for_request(
                false,
                &[
                    serde_json::json!({"function":{"name":"question","parameters":{"type":"object"}}}),
                ],
            ),
            decoder: ByteDecoder::new(),
            generated: Vec::new(),
            constraint: None,
            metrics_recorded: false,
            masked_logits: Vec::new(),
            completion_tokens: 8,
            phase: Phase::Decode {
                pending: None,
                next_pos: 16,
            },
        };
        let deltas = state
            .parser
            .feed("<tool_call>{\"name\":\"question\",\"arguments\":{\"questions\":[]}</tool_call>");
        emit_deltas(&mut state, deltas);
        finish_gen(&mut state, "stop");
        assert!(
            matches!(receiver.try_recv().unwrap(),StreamEvent::Delta(Delta::ToolCall{name,..}) if name=="question")
        );
        assert!(
            matches!(receiver.try_recv().unwrap(),StreamEvent::Done{finish_reason,..} if finish_reason=="tool_calls")
        );
        assert!(receiver.try_recv().is_err());
        assert_eq!(state.parser.tool_parse_stats().repaired, 1);
    }

    async fn hybrid_cache_roundtrip(backend: crate::backend::Backend, dense: bool) {
        let path = if dense {
            crate::test_fixture::hybrid_dense_model(true)
        } else {
            crate::test_fixture::hybrid_model(true)
        };
        let options = crate::options::ContextOptions {
            gpu_memory_mib: Some(512),
            ram_memory_mib: Some(2048),
            ..Default::default()
        };
        let mut model = Model::open_with_options(&path, 64, options).unwrap();
        model.set_backend(backend, 0, 1).unwrap();
        let engine = spawn_engine(model, "hybrid-test".into(), 1, 4).unwrap();
        async fn generate(engine: &EngineHandle, prompt_tokens: Vec<u32>) -> (String, usize) {
            let (events, mut rx) = crate::serving::test_channel();
            engine
                .submit(GenerationRequest {
                    id: "hybrid-prefix".into(),
                    constraint: None,
                    initial_reasoning: false,
                    tool_schemas: Vec::new(),
                    prior_tool_call_ids: Vec::new(),
                    prompt_tokens,
                    turn_checkpoint: None,
                    max_tokens: 4,
                    sampling: SamplingParams {
                        temperature: 0.0,
                        ..Default::default()
                    },
                    stop: Vec::new(),
                    events,
                })
                .await
                .unwrap();
            let mut text = String::new();
            loop {
                match tokio::time::timeout(Duration::from_secs(30), rx.recv())
                    .await
                    .unwrap()
                    .unwrap()
                {
                    StreamEvent::Delta(Delta::Content(s) | Delta::Reasoning(s)) => {
                        text.push_str(&s)
                    }
                    StreamEvent::Done { cached_tokens, .. } => return (text, cached_tokens),
                    StreamEvent::Error(e) => panic!("{e}"),
                    _ => {}
                }
            }
        }
        let tokens: Vec<_> = (40..59).collect();
        let cold = generate(&engine, tokens.clone()).await;
        assert_eq!(cold.1, 0);
        let warm = generate(&engine, tokens.clone()).await;
        assert_eq!(warm.0, cold.0);
        assert_eq!(warm.1, tokens.len() - 1);
        let short = generate(&engine, tokens[..8].to_vec()).await;
        assert_eq!(short.1, 0);
        let mut changed = tokens;
        changed[2] = 100;
        assert_eq!(generate(&engine, changed).await.1, 0);
        drop(engine);
    }

    #[tokio::test]
    async fn hybrid_scheduler_restores_recurrent_prefixes() {
        hybrid_cache_roundtrip(crate::backend::Backend::Cpu, false).await;
    }

    #[tokio::test]
    async fn dense_hybrid_scheduler_restores_recurrent_prefixes() {
        hybrid_cache_roundtrip(crate::backend::Backend::Cpu, true).await;
    }

    #[tokio::test]
    async fn hybrid_chat_continuations_preserve_turn_checkpoint_across_tool_rounds() {
        chat_continuation_regression(
            crate::backend::Backend::Cpu,
            crate::options::GpuLayers::default(),
        )
        .await;
    }

    #[cfg(feature = "cuda")]
    #[tokio::test]
    #[ignore = "requires CUDA; generated dense hybrid model"]
    async fn cuda_hybrid_chat_continuations_preserve_turn_checkpoint_across_tool_rounds() {
        chat_continuation_regression(
            crate::backend::Backend::Cuda,
            crate::options::GpuLayers::default(),
        )
        .await;
    }

    #[cfg(feature = "cuda")]
    #[tokio::test]
    #[ignore = "requires CUDA; mixed CPU/GPU dialogue and tool-round cache reuse"]
    async fn cuda_mixed_chat_continuations_preserve_turn_checkpoint() {
        chat_continuation_regression(
            crate::backend::Backend::Cuda,
            crate::options::GpuLayers::Count(2),
        )
        .await;
    }

    async fn chat_continuation_regression(
        backend: crate::backend::Backend,
        gpu_layers: crate::options::GpuLayers,
    ) {
        use crate::chat::{Message, render_qwen35};
        use serde_json::json;

        async fn generate(
            engine: &EngineHandle,
            messages: &[Message],
        ) -> (String, usize, usize, usize) {
            let rendered = render_qwen35(messages, None, false, false).unwrap();
            let tokens = engine.tokenizer.encode(&rendered.text);
            let boundary = engine
                .tokenizer
                .encode(&rendered.text[..rendered.turn_prefix_bytes]);
            let boundary = boundary
                .iter()
                .zip(&tokens)
                .take_while(|(a, b)| a == b)
                .count();
            let length = tokens.len();
            let (events, mut rx) = crate::serving::test_channel();
            engine
                .submit(GenerationRequest {
                    id: "chat-turn-checkpoint".into(),
                    constraint: None,
                    initial_reasoning: false,
                    tool_schemas: Vec::new(),
                    prior_tool_call_ids: Vec::new(),
                    prompt_tokens: tokens,
                    turn_checkpoint: Some(boundary),
                    max_tokens: 4,
                    sampling: SamplingParams {
                        temperature: 0.0,
                        ..Default::default()
                    },
                    stop: Vec::new(),
                    events,
                })
                .await
                .unwrap();
            let mut text = String::new();
            loop {
                match tokio::time::timeout(Duration::from_secs(30), rx.recv())
                    .await
                    .unwrap()
                    .unwrap()
                {
                    StreamEvent::Delta(Delta::Content(s) | Delta::Reasoning(s)) => {
                        text.push_str(&s)
                    }
                    StreamEvent::Done { cached_tokens, .. } => {
                        return (text, cached_tokens, boundary, length);
                    }
                    StreamEvent::Error(e) => panic!("{e}"),
                    _ => {}
                }
            }
        }

        let path = crate::test_fixture::hybrid_dense_model(true);
        let open = || {
            let mut model = Model::open(&path, 4096).unwrap();
            model.context_options.gpu_layers = gpu_layers;
            model.set_backend(backend, 0, 1).unwrap();
            spawn_engine(model, "turn-test".into(), 1, 4).unwrap()
        };
        let engine = open();
        let mut history = vec![
            json!({"role":"system","content":"Keep the stable instructions. ".repeat(12)}),
            json!({"role":"user","content":"Hello"}),
        ];
        let messages = |history: &Vec<serde_json::Value>| {
            serde_json::from_value::<Vec<Message>>(json!(history)).unwrap()
        };
        let initial = generate(&engine, &messages(&history)).await;
        assert_eq!(initial.1, 0);
        assert!(initial.2 >= 64);
        let repeated = generate(&engine, &messages(&history)).await;
        assert_eq!(repeated.0, initial.0);
        assert_eq!(repeated.1, initial.3 - 1);

        history.extend([
            json!({"role":"assistant","content":"Hello!"}),
            json!({"role":"user","content":"Look up the weather"}),
        ]);
        let next = generate(&engine, &messages(&history)).await;
        assert_eq!(next.1, initial.2);
        assert_eq!(next.0, generate(&open(), &messages(&history)).await.0);
        let turn_boundary = next.2;
        let mut previous_length = next.3;
        for city in ["Vilnius", "Riga"] {
            history.extend([
                json!({"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"weather","arguments":{"city":city}}}]}),
                json!({"role":"tool","content":"7 degrees, cloudy"}),
            ]);
            let tool = generate(&engine, &messages(&history)).await;
            assert_eq!(tool.2, turn_boundary);
            assert_eq!(tool.1, previous_length - 1);
            assert_eq!(tool.0, generate(&open(), &messages(&history)).await.0);
            previous_length = tool.3;
        }
        history.extend([
            json!({"role":"assistant","content":"It is cloudy."}),
            json!({"role":"user","content":"What was the temperature?"}),
        ]);
        let next = generate(&engine, &messages(&history)).await;
        assert_eq!(
            next.1, turn_boundary,
            "new user turn must rewind before the first tool-call reasoning block"
        );
        assert_eq!(next.0, generate(&open(), &messages(&history)).await.0);
        history[0]["content"] = json!("Different system instructions.");
        let changed = generate(&engine, &messages(&history)).await;
        assert_eq!(changed.1, 0);
        assert_eq!(changed.0, generate(&open(), &messages(&history)).await.0);
    }

    #[cfg(feature = "cuda")]
    #[tokio::test]
    #[ignore = "requires CUDA; generated hybrid fixture"]
    async fn cuda_hybrid_scheduler_restores_recurrent_prefixes() {
        hybrid_cache_roundtrip(crate::backend::Backend::Cuda, false).await;
    }

    #[cfg(feature = "cuda")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "requires CUDA and LMRS_TEST_MODEL"]
    async fn cuda_scheduler_preserves_slots_and_joins_worker() {
        async fn generate(engine: &EngineHandle, messages: serde_json::Value) -> (String, usize) {
            let messages: Vec<crate::chat::Message> = serde_json::from_value(messages).unwrap();
            let prompt = crate::chat::render_prompt(&messages, None, false);
            let (events, mut receiver) = crate::serving::test_channel();
            engine
                .submit(GenerationRequest {
                    initial_reasoning: false,
                    constraint: None,
                    tool_schemas: Vec::new(),
                    prior_tool_call_ids: Vec::new(),
                    id: "gpu-slot-regression".into(),
                    prompt_tokens: engine.tokenizer.encode(&prompt),
                    turn_checkpoint: None,
                    max_tokens: 64,
                    sampling: SamplingParams {
                        temperature: 0.0,
                        ..Default::default()
                    },
                    stop: vec![],
                    events,
                })
                .await
                .unwrap();
            let mut text = String::new();
            loop {
                match tokio::time::timeout(Duration::from_secs(30), receiver.recv())
                    .await
                    .unwrap()
                    .unwrap()
                {
                    StreamEvent::Delta(Delta::Content(t)) => text.push_str(&t),
                    StreamEvent::Done { cached_tokens, .. } => return (text, cached_tokens),
                    StreamEvent::Error(e) => panic!("{e}"),
                    _ => {}
                }
            }
        }
        let path = std::env::var("LMRS_TEST_MODEL").unwrap();
        let mut model = Model::open(std::path::Path::new(&path), 512).unwrap();
        model
            .set_backend(crate::backend::Backend::Cuda, 0, 2)
            .unwrap();
        let engine = spawn_engine(model, "test".into(), 2, 4).unwrap();
        let a = serde_json::json!([{"role":"user","content":"hello"}]);
        let first = generate(&engine, a.clone()).await;
        assert!(!first.0.is_empty());
        let b = serde_json::json!([
            {"role":"system","content":format!("Reply to the user briefly. Notes: {}", "A river flows through the town. ".repeat(30))},
            {"role":"user","content":"hello"}
        ]);
        generate(&engine, b).await;
        let repeat = generate(&engine, a).await;
        assert_eq!(repeat.0, first.0, "prefill in slot 1 corrupted slot 0");
        assert!(repeat.1 > 0);
        let counter = serde_json::json!([{"role":"user","content":"Continue the sequence up to 100: 1, 2, 3, 4,"}]);
        let (a, b) = tokio::join!(
            generate(&engine, counter.clone()),
            generate(&engine, counter)
        );
        assert_eq!(
            a.0, b.0,
            "identical inputs diverged across concurrent slots"
        );
        // Drop must wait for CUDA resources to be destroyed on the engine thread.
        drop(engine);
    }

    #[test]
    fn cache_selects_longest_idle_prefix_and_recomputes_last_token() {
        let prefixes = vec![vec![1, 2, 3, 4, 5], vec![9, 8]];
        assert_eq!(
            choose_prefix_slot(&prefixes, 0..2, &[1, 2, 3, 7]),
            Some((0, 3))
        );
        assert_eq!(
            choose_prefix_slot(&prefixes, 0..2, &[1, 2, 3]),
            Some((0, 2))
        );
        assert_eq!(
            choose_prefix_slot(&prefixes, 0..2, &[1, 2, 3, 4, 5]),
            Some((0, 4))
        );
        assert_eq!(
            choose_prefix_slot(&prefixes, 0..2, &[1, 2, 3, 4, 5, 6]),
            Some((0, 5))
        );
        // Slot 0 is busy: even its perfect match must not be reused/overwritten.
        assert_eq!(
            choose_prefix_slot(&prefixes, 1..2, &[1, 2, 3]),
            Some((1, 0))
        );
        assert_eq!(choose_prefix_slot(&prefixes, 0..0, &[1, 2, 3]), None);
        // An unrelated title request should evict the shorter cache.
        assert_eq!(choose_prefix_slot(&prefixes, 0..2, &[7, 6]), Some((1, 0)));
        assert_eq!(choose_prefix_slot(&prefixes, 0..2, &[1]), Some((1, 0)));
        let prefixes = vec![vec![1; 1000], vec![]];
        assert_eq!(
            choose_prefix_slot(&prefixes, 0..2, &[1, 1, 2, 3]),
            Some((1, 0))
        );
        assert_eq!(choose_prefix_slot(&prefixes, 0..2, &[1, 1]), Some((0, 1)));
    }
}
