use std::collections::HashSet;
use std::time::{SystemTime, UNIX_EPOCH};

pub const DEFAULT_TEMPERATURE: f64 = 1.0;

pub fn valid_temperature(value: f64) -> bool {
    value.is_finite() && (0.0..=2.0).contains(&value)
}

pub fn parse_temperature(input: &str) -> Result<f64, String> {
    let value = input
        .parse::<f64>()
        .map_err(|_| "temperature must be a number between 0 and 2")?;
    if !valid_temperature(value) {
        return Err("temperature must be finite and between 0 and 2".into());
    }
    Ok(value)
}

/// Sampling parameters compatible with OpenAI request knobs plus Qwen extras.
#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: DEFAULT_TEMPERATURE as f32,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            seed: None,
        }
    }
}

/// Small deterministic PRNG (xorshift64*) — sufficient for token sampling.
pub struct Sampler {
    state: u64,
    work: Vec<f32>,
    probabilities: Vec<(f32, u32)>,
    sort_scratch: Vec<(f32, u32)>,
    seen: HashSet<usize>,
}

impl Sampler {
    pub fn new(seed: Option<u64>) -> Self {
        let seed = seed.unwrap_or_else(|| {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9E3779B97F4A7C15);
            nanos ^ (std::process::id() as u64).rotate_left(32)
        });
        let mut s = Self {
            state: seed ^ 0x2545F4914F6CDD1D,
            work: Vec::new(),
            probabilities: Vec::new(),
            sort_scratch: Vec::new(),
            seen: HashSet::new(),
        };
        if s.state == 0 {
            s.state = 0x9E3779B97F4A7C15;
        }
        s.next_u64();
        s
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    /// Uniform in [0, 1).
    fn uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    pub fn sample(
        &mut self,
        logits: &[f32],
        params: &SamplingParams,
        recent_tokens: &[u32],
    ) -> u32 {
        let n = logits.len();
        debug_assert!(n > 0);
        let greedy = params.temperature <= 0.0 || params.top_k == 1;
        if greedy && (params.repetition_penalty == 1.0 || recent_tokens.is_empty()) {
            return argmax(logits);
        }
        self.work.clear();
        self.work.extend_from_slice(logits);

        if params.repetition_penalty != 1.0 && !recent_tokens.is_empty() {
            let p = params.repetition_penalty;
            self.seen.clear();
            for &tok in recent_tokens.iter().rev().take(256) {
                let idx = tok as usize;
                if idx < n && self.seen.insert(idx) {
                    if self.work[idx] > 0.0 {
                        self.work[idx] /= p;
                    } else {
                        self.work[idx] *= p;
                    }
                }
            }
        }

        if greedy {
            return argmax(&self.work);
        }

        let temp = params.temperature.max(1e-6);
        let mut max_logit = f32::NEG_INFINITY;
        for &v in &self.work {
            if v > max_logit {
                max_logit = v;
            }
        }

        // Fast path: plain categorical sampling without top-k/top-p truncation.
        if params.top_k == 0 && params.top_p >= 0.9999 {
            let mut total = 0.0f64;
            for v in self.work.iter_mut() {
                let e = ((*v - max_logit) / temp) as f64;
                let e = e.exp();
                *v = e as f32;
                total += e;
            }
            let target = self.uniform() as f64 * total;
            let mut acc = 0.0f64;
            for (i, &w) in self.work.iter().enumerate() {
                acc += w as f64;
                if w > 0.0 && acc > target {
                    return i as u32;
                }
            }
            return self.work.iter().rposition(|w| *w > 0.0).unwrap_or(0) as u32;
        }

        // Build sorted candidate list by probability descending.
        self.probabilities.clear();
        self.probabilities.extend(
            self.work
                .iter()
                .enumerate()
                .map(|(i, &v)| (((v - max_logit) / temp).exp(), i as u32)),
        );
        let finite = self.probabilities.iter().all(|(p, _)| p.is_finite());
        if finite && params.top_k > 0 && params.top_k < n {
            // The ID tie-break preserves the old stable sort's vocabulary order.
            self.probabilities
                .select_nth_unstable_by(params.top_k, probability_order);
            self.probabilities.truncate(params.top_k);
            self.probabilities.sort_unstable_by(probability_order);
        } else if finite && n >= 4096 {
            radix_probabilities(&mut self.probabilities, &mut self.sort_scratch);
        } else {
            self.probabilities
                .sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        }
        if params.top_k > 0 {
            self.probabilities.truncate(params.top_k);
        }
        let total: f64 = self.probabilities.iter().map(|(p, _)| *p as f64).sum();
        if total <= 0.0 || !total.is_finite() {
            return argmax(&self.work);
        }
        let top_p = params.top_p.clamp(1e-6, 1.0);
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for (p, _) in self.probabilities.iter() {
            cum += *p as f64 / total;
            keep += 1;
            if cum >= top_p as f64 {
                break;
            }
        }
        let keep = keep.max(1);
        let kept_total: f64 = self.probabilities[..keep]
            .iter()
            .map(|(p, _)| *p as f64)
            .sum();
        let target = self.uniform() as f64 * kept_total;
        let mut acc = 0.0f64;
        for &(p, id) in &self.probabilities[..keep] {
            acc += p as f64;
            if p > 0.0 && acc > target {
                return id;
            }
        }
        argmax(&self.work)
    }
}

fn probability_order(a: &(f32, u32), b: &(f32, u32)) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
}

/// Nonnegative finite f32 probabilities sort by their IEEE bits. Stable byte
/// passes retain ascending token IDs for ties and the original summation order.
fn radix_probabilities(values: &mut Vec<(f32, u32)>, scratch: &mut Vec<(f32, u32)>) {
    scratch.resize(values.len(), (0.0, 0));
    for shift in [0, 8, 16, 24] {
        let mut positions = [0usize; 256];
        for &(probability, _) in values.iter() {
            positions[((!probability.to_bits() >> shift) & 255) as usize] += 1;
        }
        let mut offset = 0;
        for position in &mut positions {
            let count = *position;
            *position = offset;
            offset += count;
        }
        for &value in values.iter() {
            let bucket = ((!value.0.to_bits() >> shift) & 255) as usize;
            scratch[positions[bucket]] = value;
            positions[bucket] += 1;
        }
        std::mem::swap(values, scratch);
    }
}

fn argmax(values: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    // Frozen 0.2.8 allocation/full-sort path, used as the sampling oracle.
    fn reference(
        sampler: &mut Sampler,
        logits: &[f32],
        params: &SamplingParams,
        recent: &[u32],
    ) -> u32 {
        let mut work = logits.to_vec();
        if params.repetition_penalty != 1.0 && !recent.is_empty() {
            let mut seen = HashSet::new();
            for &token in recent.iter().rev().take(256) {
                let i = token as usize;
                if i < work.len() && seen.insert(i) {
                    if work[i] > 0.0 {
                        work[i] /= params.repetition_penalty;
                    } else {
                        work[i] *= params.repetition_penalty;
                    }
                }
            }
        }
        if params.temperature <= 0.0 || params.top_k == 1 {
            return argmax(&work);
        }
        let temperature = params.temperature.max(1e-6);
        let mut maximum = f32::NEG_INFINITY;
        for &value in &work {
            if value > maximum {
                maximum = value;
            }
        }
        if params.top_k == 0 && params.top_p >= 0.9999 {
            let mut total = 0.0f64;
            for value in &mut work {
                let probability = (((*value - maximum) / temperature) as f64).exp();
                *value = probability as f32;
                total += probability;
            }
            let target = sampler.uniform() as f64 * total;
            let mut sum = 0.0;
            for (i, &probability) in work.iter().enumerate() {
                sum += probability as f64;
                if probability > 0.0 && sum > target {
                    return i as u32;
                }
            }
            return work.iter().rposition(|p| *p > 0.0).unwrap_or(0) as u32;
        }
        let mut probabilities = work
            .iter()
            .enumerate()
            .map(|(i, &value)| (((value - maximum) / temperature).exp(), i as u32))
            .collect::<Vec<_>>();
        probabilities.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        if params.top_k > 0 && params.top_k < probabilities.len() {
            probabilities.truncate(params.top_k);
        }
        let total: f64 = probabilities.iter().map(|(p, _)| *p as f64).sum();
        if total <= 0.0 || !total.is_finite() {
            return argmax(&work);
        }
        let mut cumulative = 0.0;
        let mut keep = 0;
        for (p, _) in &probabilities {
            cumulative += *p as f64 / total;
            keep += 1;
            if cumulative >= params.top_p.clamp(1e-6, 1.0) as f64 {
                break;
            }
        }
        probabilities.truncate(keep.max(1));
        let total: f64 = probabilities.iter().map(|(p, _)| *p as f64).sum();
        let target = sampler.uniform() as f64 * total;
        let mut sum = 0.0;
        for (p, id) in probabilities {
            sum += p as f64;
            if p > 0.0 && sum > target {
                return id;
            }
        }
        argmax(&work)
    }

    fn settings() -> Vec<SamplingParams> {
        [
            (0.0, 0, 1.0, 1.0),
            (0.7, 1, 0.95, 1.2),
            (0.4, 0, 1.0, 1.0),
            (0.7, 40, 0.95, 1.0),
            (0.7, 0, 0.95, 1.2),
            (1.0, 128, 0.3, 0.8),
            (1.0, 0, 0.1, 1.0),
        ]
        .into_iter()
        .map(
            |(temperature, top_k, top_p, repetition_penalty)| SamplingParams {
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                seed: None,
            },
        )
        .collect()
    }

    #[test]
    fn optimized_sampling_matches_reference_tokens_and_random_state() {
        for size in [1, 127, 4096, 8192, 128000] {
            for ties in [false, true] {
                let logits = (0..size)
                    .map(|i| {
                        if i % 13 == 12 {
                            f32::NEG_INFINITY
                        } else if ties {
                            (i % 7) as f32
                        } else {
                            ((i * 7919 % 104729) as f32 * 0.01).sin() * 8.0
                        }
                    })
                    .collect::<Vec<_>>();
                for params in settings() {
                    for seed in [42, 2027] {
                        let mut old = Sampler::new(Some(seed));
                        let mut new = Sampler::new(Some(seed));
                        let recent = [0, 1, 3, 1, 19, 900000];
                        for _ in 0..4 {
                            assert_eq!(
                                new.sample(&logits, &params, &recent),
                                reference(&mut old, &logits, &params, &recent),
                                "size={size}, params={params:?}"
                            );
                            assert_eq!(new.state, old.state);
                        }
                    }
                }
            }
        }
        let mut greedy = Sampler::new(Some(42));
        greedy.sample(
            &[1.0, 2.0],
            &SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            &[],
        );
        assert_eq!(greedy.work.capacity(), 0);
        let recent = (0..600).map(|i| (i % 300) as u32).collect::<Vec<_>>();
        let mut old = Sampler::new(Some(2027));
        let mut new = Sampler::new(Some(2027));
        for size in [300, 8192, 127, 4096] {
            let logits = (0..size)
                .map(|i| if i % 5 == 0 { -1000.0 } else { (i % 17) as f32 })
                .collect::<Vec<_>>();
            for params in settings() {
                assert_eq!(
                    new.sample(&logits, &params, &recent),
                    reference(&mut old, &logits, &params, &recent)
                );
                assert_eq!(new.state, old.state);
            }
        }
    }

    #[test]
    #[ignore = "release CPU microbenchmark for sampling paths; reports baseline and optimized timings"]
    fn benchmark_sampling_paths() {
        use std::{hint::black_box, time::Instant};
        let logits = (0..128000)
            .map(|i| ((i * 7919 % 104729) as f32 * 0.01).sin() * 8.0)
            .collect::<Vec<_>>();
        for params in settings() {
            let mut old = Sampler::new(Some(42));
            let mut new = Sampler::new(Some(42));
            let recent = [1, 3, 19, 128, 999];
            assert_eq!(
                reference(&mut old, &logits, &params, &recent),
                new.sample(&logits, &params, &recent)
            );
            let start = Instant::now();
            let mut a = 0u32;
            for _ in 0..128 {
                a ^= black_box(reference(&mut old, black_box(&logits), &params, &recent));
            }
            let baseline = start.elapsed().as_secs_f64();
            let start = Instant::now();
            let mut b = 0u32;
            for _ in 0..128 {
                b ^= black_box(new.sample(black_box(&logits), &params, &recent));
            }
            let optimized = start.elapsed().as_secs_f64();
            assert_eq!(a, b);
            println!(
                "SAMPLER temperature={} top_k={} top_p={} penalty={} baseline_us={:.2} optimized_us={:.2} speedup={:.3}",
                params.temperature,
                params.top_k,
                params.top_p,
                params.repetition_penalty,
                baseline * 1e6 / 128.0,
                optimized * 1e6 / 128.0,
                baseline / optimized
            );
        }
    }
    #[test]
    fn zero_random_draw_cannot_select_a_masked_token() {
        for top_p in [1.0, 0.9] {
            let mut sampler = Sampler::new(Some(1));
            sampler.state = 0;
            assert_eq!(
                sampler.sample(
                    &[f32::NEG_INFINITY, 3.0, f32::NEG_INFINITY],
                    &SamplingParams {
                        top_p,
                        ..Default::default()
                    },
                    &[]
                ),
                1
            );
        }
    }
}
