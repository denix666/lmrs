//! Bounded serving resources and payload-free runtime diagnostics.
use crate::engine::StreamEvent;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};
use tokio::sync::{Semaphore, mpsc};

const MIB: usize = 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServingOptions {
    pub max_requests: Option<usize>,
    pub max_input_bytes: usize,
    pub max_prompt_tokens: Option<usize>,
    pub max_request_bytes: Option<usize>,
    pub max_output_bytes: usize,
    pub output_buffer_bytes: usize,
    pub output_buffer_events: usize,
    pub body_timeout_ms: u64,
    pub queue_timeout_ms: u64,
    pub request_timeout_ms: u64,
    pub preprocess_workers: usize,
}

impl Default for ServingOptions {
    fn default() -> Self {
        Self {
            max_requests: None,
            max_input_bytes: 128 * MIB,
            max_prompt_tokens: None,
            max_request_bytes: None,
            max_output_bytes: 16 * MIB,
            output_buffer_bytes: 2 * MIB,
            output_buffer_events: 512,
            body_timeout_ms: 30_000,
            queue_timeout_ms: 120_000,
            request_timeout_ms: 3_600_000,
            preprocess_workers: 2,
        }
    }
}

impl ServingOptions {
    pub fn validate(&self) -> Result<()> {
        for value in [
            self.max_requests,
            self.max_prompt_tokens,
            self.max_request_bytes,
        ] {
            ensure!(value != Some(0), "serving limits must be positive");
        }
        ensure!(
            self.max_input_bytes > 0
                && self.max_output_bytes > 0
                && self.output_buffer_bytes > 0
                && self.output_buffer_events > 0
                && self.preprocess_workers > 0
                && self.preprocess_workers <= 256,
            "invalid serving memory/concurrency limits"
        );
        ensure!(
            self.max_requests.is_none_or(|n| n <= 65536) && self.output_buffer_events <= 1_000_000,
            "serving channel capacity exceeds supported limit"
        );
        ensure!(
            self.body_timeout_ms > 0
                && self.queue_timeout_ms > 0
                && self.request_timeout_ms > 0
                && self.body_timeout_ms <= 86_400_000
                && self.queue_timeout_ms <= 86_400_000
                && self.request_timeout_ms <= 604_800_000,
            "invalid serving timeouts"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Limits {
    #[serde(flatten)]
    pub options: ServingOptions,
    pub request_limit: usize,
    pub prompt_token_limit: usize,
    pub request_byte_limit: usize,
}

#[derive(Debug, Clone)]
pub struct Failure {
    pub code: &'static str,
    pub message: String,
}

impl Failure {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl From<String> for Failure {
    fn from(message: String) -> Self {
        Self::new("inference_error", message)
    }
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for Failure {}

// Fixed buckets keep diagnostics bounded independently of request volume.
const BUCKETS_MS: [u64; 17] = [
    1, 2, 5, 10, 20, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000, 60000, 300000, 3600000,
];

#[derive(Debug, Default)]
struct Histogram {
    buckets: [u64; 18],
    count: u64,
    total_ms: f64,
    max_ms: f64,
}

impl Histogram {
    fn observe(&mut self, duration: Duration) {
        let ms = duration.as_secs_f64() * 1000.0;
        let bucket = BUCKETS_MS
            .iter()
            .position(|&bound| ms <= bound as f64)
            .unwrap_or(17);
        self.buckets[bucket] += 1;
        self.count += 1;
        self.total_ms += ms;
        self.max_ms = self.max_ms.max(ms);
    }
    fn snapshot(&self) -> Value {
        let percentile = |fraction: f64| {
            if self.count == 0 {
                return None;
            }
            let target = (self.count as f64 * fraction).ceil() as u64;
            let mut count = 0;
            for (index, bucket) in self.buckets.iter().enumerate() {
                count += bucket;
                if count >= target {
                    return BUCKETS_MS.get(index).copied();
                }
            }
            None
        };
        json!({"count":self.count,"sum_ms":self.total_ms,"max_ms":self.max_ms,
            "p50_upper_bound_ms":percentile(0.5),"p95_upper_bound_ms":percentile(0.95),
            "bucket_upper_bounds_ms":BUCKETS_MS,"buckets":self.buckets,
            "overflow_bucket_index":17})
    }
}

#[derive(Debug)]
pub struct Runtime {
    pub limits: Limits,
    pub preprocessing: Arc<Semaphore>,
    pub stopping: AtomicBool,
    inflight: AtomicUsize,
    input_bytes: AtomicUsize,
    prompt_tokens: AtomicUsize,
    queued: AtomicUsize,
    active: AtomicUsize,
    accepted: AtomicU64,
    rejected: AtomicU64,
    completed: AtomicU64,
    cancelled: AtomicU64,
    failed: AtomicU64,
    generated: AtomicU64,
    cached: AtomicU64,
    repaired: AtomicU64,
    malformed: AtomicU64,
    unknown: AtomicU64,
    timings: Mutex<BTreeMap<&'static str, Histogram>>,
}

fn reserve(counter: &AtomicUsize, amount: usize, limit: usize) -> bool {
    let mut used = counter.load(Ordering::Acquire);
    loop {
        let Some(next) = used.checked_add(amount).filter(|&sum| sum <= limit) else {
            return false;
        };
        match counter.compare_exchange_weak(used, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return true,
            Err(actual) => used = actual,
        }
    }
}

impl Runtime {
    pub fn new(options: ServingOptions, context: usize, slots: usize) -> Result<Arc<Self>> {
        options.validate()?;
        ensure!(
            context > 0 && slots > 0 && slots <= 65528,
            "invalid serving context/slot dimensions"
        );
        let request_limit = options.max_requests.unwrap_or(slots.saturating_add(8));
        let prompt_token_limit = options
            .max_prompt_tokens
            .unwrap_or(context.saturating_mul(slots.saturating_add(2)));
        let request_byte_limit = options
            .max_request_bytes
            .unwrap_or(context.saturating_mul(128).clamp(2 * MIB, 64 * MIB));
        Ok(Arc::new(Self {
            preprocessing: Arc::new(Semaphore::new(options.preprocess_workers)),
            limits: Limits {
                options,
                request_limit,
                prompt_token_limit,
                request_byte_limit,
            },
            stopping: AtomicBool::new(false),
            inflight: AtomicUsize::new(0),
            input_bytes: AtomicUsize::new(0),
            prompt_tokens: AtomicUsize::new(0),
            queued: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            accepted: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            cancelled: AtomicU64::new(0),
            failed: AtomicU64::new(0),
            generated: AtomicU64::new(0),
            cached: AtomicU64::new(0),
            repaired: AtomicU64::new(0),
            malformed: AtomicU64::new(0),
            unknown: AtomicU64::new(0),
            timings: Mutex::new(BTreeMap::new()),
        }))
    }

    pub fn admit(
        self: &Arc<Self>,
        id: String,
    ) -> std::result::Result<Arc<RequestContext>, Failure> {
        if self.stopping.load(Ordering::Acquire) {
            return Err(Failure::new(
                "engine_unavailable",
                "server is shutting down",
            ));
        }
        if !reserve(&self.inflight, 1, self.limits.request_limit) {
            self.rejected.fetch_add(1, Ordering::Relaxed);
            return Err(Failure::new(
                "server_overloaded",
                "concurrent request limit reached",
            ));
        }
        self.accepted.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::new(RequestContext {
            id,
            runtime: self.clone(),
            received: Instant::now(),
            input_bytes: AtomicUsize::new(0),
            prompt_tokens: AtomicUsize::new(0),
            phase: AtomicUsize::new(0),
            transition: Mutex::new(()),
            queued_at: Mutex::new(None),
            terminal: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
        }))
    }

    pub fn observe(&self, name: &'static str, duration: Duration) {
        self.timings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(name)
            .or_default()
            .observe(duration);
    }

    pub fn snapshot(&self) -> Value {
        let timings = self
            .timings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(name, h)| (*name, h.snapshot()))
            .collect::<BTreeMap<_, _>>();
        let rss = std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|text| {
                text.lines()
                    .find(|line| line.starts_with("VmRSS:"))
                    .and_then(|line| line.split_whitespace().nth(1))
                    .and_then(|n| n.parse::<u64>().ok())
                    .map(|kb| kb * 1024)
            });
        json!({"limits":self.limits,"inflight_requests":self.inflight.load(Ordering::Relaxed),
            "queued_requests":self.queued.load(Ordering::Relaxed),"active_requests":self.active.load(Ordering::Relaxed),
            "reserved_input_bytes":self.input_bytes.load(Ordering::Relaxed),"reserved_prompt_tokens":self.prompt_tokens.load(Ordering::Relaxed),
            "accepted_requests":self.accepted.load(Ordering::Relaxed),"rejected_requests":self.rejected.load(Ordering::Relaxed),
            "completed_requests":self.completed.load(Ordering::Relaxed),"cancelled_requests":self.cancelled.load(Ordering::Relaxed),
            "failed_requests":self.failed.load(Ordering::Relaxed),"generated_tokens":self.generated.load(Ordering::Relaxed),
            "cached_tokens":self.cached.load(Ordering::Relaxed),"repaired_tool_calls":self.repaired.load(Ordering::Relaxed),
            "malformed_tool_calls":self.malformed.load(Ordering::Relaxed),"unknown_tool_calls":self.unknown.load(Ordering::Relaxed),
            "timings":timings,"process_rss_bytes":rss})
    }
}

#[derive(Debug)]
pub struct RequestContext {
    pub id: String,
    pub runtime: Arc<Runtime>,
    pub received: Instant,
    input_bytes: AtomicUsize,
    prompt_tokens: AtomicUsize,
    phase: AtomicUsize,
    transition: Mutex<()>,
    queued_at: Mutex<Option<Instant>>,
    terminal: AtomicBool,
    cancelled: AtomicBool,
}

impl RequestContext {
    pub fn reserve_input(&self, bytes: usize) -> bool {
        if !reserve(
            &self.runtime.input_bytes,
            bytes,
            self.runtime.limits.options.max_input_bytes,
        ) {
            return false;
        }
        self.input_bytes.fetch_add(bytes, Ordering::Relaxed);
        true
    }
    pub fn reserve_tokens(&self, tokens: usize) -> bool {
        if !reserve(
            &self.runtime.prompt_tokens,
            tokens,
            self.runtime.limits.prompt_token_limit,
        ) {
            return false;
        }
        self.prompt_tokens.fetch_add(tokens, Ordering::Relaxed);
        true
    }
    pub fn queue(&self) {
        let _transition = self.transition.lock().unwrap_or_else(|e| e.into_inner());
        *self.queued_at.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
        self.runtime.queued.fetch_add(1, Ordering::Relaxed);
        self.phase.store(1, Ordering::Release);
    }
    pub fn start(&self) -> bool {
        let _transition = self.transition.lock().unwrap_or_else(|e| e.into_inner());
        if self.terminal.load(Ordering::Acquire) || self.phase.load(Ordering::Acquire) != 1 {
            return false;
        }
        if self.phase.swap(2, Ordering::AcqRel) == 1 {
            self.runtime.queued.fetch_sub(1, Ordering::Relaxed);
        }
        self.runtime.active.fetch_add(1, Ordering::Relaxed);
        true
    }
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire) || self.runtime.stopping.load(Ordering::Acquire)
    }
    pub fn expired(&self) -> bool {
        self.received.elapsed()
            >= Duration::from_millis(self.runtime.limits.options.request_timeout_ms)
    }
    fn remaining(&self) -> Duration {
        let request = Duration::from_millis(self.runtime.limits.options.request_timeout_ms)
            .saturating_sub(self.received.elapsed());
        if self.phase.load(Ordering::Acquire) != 1 {
            return request;
        }
        let queued_at = self.queued_at.lock().unwrap_or_else(|e| e.into_inner());
        queued_at
            .map(|at| {
                request.min(
                    Duration::from_millis(self.runtime.limits.options.queue_timeout_ms)
                        .saturating_sub(at.elapsed()),
                )
            })
            .unwrap_or(request)
    }

    fn deadline_failure(&self) -> Option<Failure> {
        if self.expired() {
            return Some(Failure::new("request_timeout", "request deadline exceeded"));
        }
        if self.phase.load(Ordering::Acquire) == 1 && self.remaining().is_zero() {
            return Some(Failure::new(
                "queue_timeout",
                "request expired while waiting for an inference slot",
            ));
        }
        None
    }

    pub fn finish(&self, outcome: &str) -> bool {
        let _transition = self.transition.lock().unwrap_or_else(|e| e.into_inner());
        if self.terminal.swap(true, Ordering::AcqRel) {
            return false;
        }
        match self.phase.swap(3, Ordering::AcqRel) {
            1 => {
                self.runtime.queued.fetch_sub(1, Ordering::Relaxed);
            }
            2 => {
                self.runtime.active.fetch_sub(1, Ordering::Relaxed);
            }
            _ => {}
        }
        match outcome {
            "completed" => &self.runtime.completed,
            "cancelled" => &self.runtime.cancelled,
            "rejected" => &self.runtime.rejected,
            _ => &self.runtime.failed,
        }
        .fetch_add(1, Ordering::Relaxed);
        self.runtime.observe("request", self.received.elapsed());
        eprintln!(
            "[request] id={} status={} total_ms={:.3}",
            self.id,
            outcome,
            self.received.elapsed().as_secs_f64() * 1000.0
        );
        true
    }
    pub fn record_generation(
        &self,
        generated: usize,
        cached: usize,
        stats: crate::parser::ToolParseStats,
    ) {
        self.runtime
            .generated
            .fetch_add(generated as u64, Ordering::Relaxed);
        self.runtime
            .cached
            .fetch_add(cached as u64, Ordering::Relaxed);
        self.runtime
            .repaired
            .fetch_add(stats.repaired as u64, Ordering::Relaxed);
        self.runtime
            .malformed
            .fetch_add(stats.malformed as u64, Ordering::Relaxed);
        self.runtime
            .unknown
            .fetch_add(stats.unknown as u64, Ordering::Relaxed);
    }
}

impl Drop for RequestContext {
    fn drop(&mut self) {
        self.finish("cancelled");
        self.runtime
            .input_bytes
            .fetch_sub(self.input_bytes.load(Ordering::Relaxed), Ordering::Relaxed);
        self.runtime.prompt_tokens.fetch_sub(
            self.prompt_tokens.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.runtime.inflight.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Debug)]
struct OutputState {
    bytes: AtomicUsize,
    failed: Mutex<Option<Failure>>,
    context: Arc<RequestContext>,
    notify: tokio::sync::Notify,
}

#[derive(Debug)]
struct Envelope {
    event: Option<StreamEvent>,
    size: usize,
    state: Arc<OutputState>,
}

impl Drop for Envelope {
    fn drop(&mut self) {
        self.state.bytes.fetch_sub(self.size, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone)]
pub struct EventSender {
    tx: mpsc::Sender<Envelope>,
    state: Arc<OutputState>,
}

pub struct EventReceiver {
    rx: mpsc::Receiver<Envelope>,
    state: Arc<OutputState>,
    terminated: bool,
}

pub fn event_channel(context: Arc<RequestContext>) -> (EventSender, EventReceiver) {
    let (tx, rx) = mpsc::channel(context.runtime.limits.options.output_buffer_events);
    let state = Arc::new(OutputState {
        bytes: AtomicUsize::new(0),
        failed: Mutex::new(None),
        context,
        notify: tokio::sync::Notify::new(),
    });
    (
        EventSender {
            tx,
            state: state.clone(),
        },
        EventReceiver {
            rx,
            state,
            terminated: false,
        },
    )
}

impl EventSender {
    pub fn context(&self) -> &Arc<RequestContext> {
        &self.state.context
    }
    pub fn is_closed(&self) -> bool {
        self.tx.is_closed() || self.state.context.is_cancelled()
    }
    pub fn fail(&self, failure: Failure) {
        let mut slot = self.state.failed.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(failure);
        }
        self.state.context.finish("error");
        self.state.context.cancel();
        self.state.notify.notify_one();
    }
    pub fn send(&self, event: StreamEvent) -> std::result::Result<(), ()> {
        if self.is_closed() {
            return Err(());
        }
        let size = match &event {
            StreamEvent::Delta(
                crate::parser::Delta::Content(s) | crate::parser::Delta::Reasoning(s),
            ) => s.capacity(),
            StreamEvent::Delta(crate::parser::Delta::ToolCall {
                id,
                name,
                arguments,
                ..
            }) => id
                .capacity()
                .saturating_add(name.capacity())
                .saturating_add(arguments.capacity()),
            StreamEvent::Done { finish_reason, .. } => finish_reason.capacity(),
            StreamEvent::Error(failure) => failure.message.capacity(),
        }
        .saturating_add(std::mem::size_of::<Envelope>());
        if !reserve(
            &self.state.bytes,
            size,
            self.state
                .context
                .runtime
                .limits
                .options
                .output_buffer_bytes,
        ) {
            self.fail(Failure::new(
                "slow_consumer",
                "output buffer byte limit reached",
            ));
            return Err(());
        }
        let envelope = Envelope {
            event: Some(event),
            size,
            state: self.state.clone(),
        };
        let permit = match self.tx.try_reserve() {
            Ok(permit) => permit,
            Err(_) => {
                if !self.tx.is_closed() {
                    self.fail(Failure::new(
                        "slow_consumer",
                        "output buffer event limit reached",
                    ));
                }
                return Err(());
            }
        };
        if matches!(envelope.event.as_ref(), Some(StreamEvent::Done { .. }))
            && !self.state.context.finish("completed")
        {
            return Err(());
        }
        permit.send(envelope);
        Ok(())
    }
}

impl EventReceiver {
    pub async fn recv(&mut self) -> Option<StreamEvent> {
        if self.terminated {
            return None;
        }
        loop {
            if self
                .state
                .failed
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_some()
            {
                self.rx.close();
            }
            let remaining = self.state.context.remaining();
            tokio::select! {
                event = self.rx.recv() => {
                    return match event {
                        Some(mut envelope) => envelope.event.take(),
                        None => {
                            self.terminated = true;
                            self.state.failed.lock().unwrap_or_else(|e| e.into_inner()).take().map(StreamEvent::Error)
                        }
                    };
                }
                _ = self.state.notify.notified() => {}
                _ = tokio::time::sleep(remaining) => {
                    let Some(failure) = self.state.context.deadline_failure() else { continue; };
                    self.terminated = true;
                    self.rx.close();
                    self.state.context.cancel();
                    self.state.context.finish("error");
                    return Some(StreamEvent::Error(failure));
                }
            }
        }
    }
    #[cfg(test)]
    pub fn try_recv(&mut self) -> std::result::Result<StreamEvent, mpsc::error::TryRecvError> {
        self.rx
            .try_recv()
            .map(|mut envelope| envelope.event.take().unwrap())
    }
}

impl Drop for EventReceiver {
    fn drop(&mut self) {
        self.state.context.cancel();
    }
}

#[cfg(test)]
pub fn test_channel() -> (EventSender, EventReceiver) {
    let runtime = Runtime::new(ServingOptions::default(), 65536, 2).unwrap();
    event_channel(runtime.admit("test".into()).unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::Delta;

    #[test]
    fn starting_and_expiring_a_queued_request_cannot_leak_active_slots() {
        let runtime = Runtime::new(ServingOptions::default(), 128, 1).unwrap();
        for _ in 0..100 {
            let request = runtime.admit("race".into()).unwrap();
            request.queue();
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    request.start();
                });
                scope.spawn(|| {
                    request.finish("error");
                });
            });
            assert!(!request.start());
            assert_eq!(runtime.snapshot()["queued_requests"], 0);
            assert_eq!(runtime.snapshot()["active_requests"], 0);
        }
    }

    #[tokio::test]
    async fn slow_consumer_is_bounded_and_failure_survives_a_full_queue() {
        let options = ServingOptions {
            output_buffer_events: 1,
            ..Default::default()
        };
        let runtime = Runtime::new(options, 128, 1).unwrap();
        let (tx, mut rx) = event_channel(runtime.admit("slow".into()).unwrap());
        let (healthy, mut healthy_rx) = event_channel(runtime.admit("healthy".into()).unwrap());
        tx.send(StreamEvent::Delta(Delta::Content("one".into())))
            .unwrap();
        assert!(
            tx.send(StreamEvent::Delta(Delta::Content("two".into())))
                .is_err()
        );
        assert!(tx.is_closed());
        assert!(matches!(rx.recv().await, Some(StreamEvent::Delta(_))));
        assert!(
            matches!(rx.recv().await, Some(StreamEvent::Error(e)) if e.code == "slow_consumer")
        );
        assert!(rx.recv().await.is_none());
        assert!(!healthy.is_closed());
        healthy
            .send(StreamEvent::Delta(Delta::Content("healthy".into())))
            .unwrap();
        assert!(matches!(
            healthy_rx.recv().await,
            Some(StreamEvent::Delta(_))
        ));
        drop((tx, healthy, healthy_rx));
        drop(rx);
        assert_eq!(runtime.snapshot()["inflight_requests"], 0);
        assert_eq!(runtime.snapshot()["failed_requests"], 1);
    }

    #[tokio::test]
    async fn queue_and_request_deadlines_do_not_wait_for_the_compute_worker() {
        let runtime = Runtime::new(
            ServingOptions {
                queue_timeout_ms: 1,
                request_timeout_ms: 1000,
                ..Default::default()
            },
            128,
            1,
        )
        .unwrap();
        let request = runtime.admit("queued".into()).unwrap();
        request.queue();
        *request.queued_at.lock().unwrap() = Some(Instant::now() - Duration::from_secs(1));
        let (tx, mut rx) = event_channel(request.clone());
        assert!(
            matches!(rx.recv().await, Some(StreamEvent::Error(error)) if error.code == "queue_timeout")
        );
        assert!(tx.is_closed());
        assert_eq!(runtime.snapshot()["queued_requests"], 0);
        drop((tx, rx, request));

        let mut request = runtime.admit("active".into()).unwrap();
        Arc::get_mut(&mut request).unwrap().received = Instant::now() - Duration::from_secs(2);
        request.queue();
        request.start();
        let (tx, mut rx) = event_channel(request);
        assert!(
            matches!(rx.recv().await, Some(StreamEvent::Error(error)) if error.code == "request_timeout")
        );
        assert!(tx.is_closed());
        assert_eq!(runtime.snapshot()["active_requests"], 0);
    }

    #[tokio::test]
    async fn output_byte_budget_counts_large_single_tool_events() {
        let runtime = Runtime::new(
            ServingOptions {
                output_buffer_bytes: 128,
                ..Default::default()
            },
            128,
            1,
        )
        .unwrap();
        let (tx, mut rx) = event_channel(runtime.admit("large-tool".into()).unwrap());
        assert!(
            tx.send(StreamEvent::Delta(Delta::ToolCall {
                index: 0,
                id: "id".into(),
                name: "tool".into(),
                arguments: "x".repeat(512)
            }))
            .is_err()
        );
        assert!(
            matches!(rx.recv().await, Some(StreamEvent::Error(error)) if error.code == "slow_consumer")
        );
        assert_eq!(tx.state.bytes.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn budgets_are_atomic_and_released_after_all_owners_finish() {
        let runtime = Runtime::new(
            ServingOptions {
                max_requests: Some(1),
                max_input_bytes: 10,
                max_prompt_tokens: Some(5),
                ..Default::default()
            },
            128,
            1,
        )
        .unwrap();
        let request = runtime.admit("one".into()).unwrap();
        assert!(runtime.admit("two".into()).is_err());
        assert!(request.reserve_input(10));
        assert!(!request.reserve_input(1));
        assert!(request.reserve_tokens(5));
        assert!(!request.reserve_tokens(usize::MAX));
        request.queue();
        request.start();
        request.finish("completed");
        let copy = request.clone();
        drop(request);
        assert!(runtime.admit("three".into()).is_err());
        drop(copy);
        let next = runtime.admit("four".into()).unwrap();
        assert!(next.reserve_input(10));
        assert!(next.reserve_tokens(5));
        assert_eq!(runtime.snapshot()["active_requests"], 0);
        assert_eq!(runtime.snapshot()["completed_requests"], 1);
    }
}
