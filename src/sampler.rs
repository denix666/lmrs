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
        let mut work: Vec<f32> = logits.to_vec();

        if params.repetition_penalty != 1.0 && !recent_tokens.is_empty() {
            let p = params.repetition_penalty;
            let mut seen = HashSet::new();
            for &tok in recent_tokens.iter().rev().take(256) {
                let idx = tok as usize;
                if idx < n && seen.insert(idx) {
                    if work[idx] > 0.0 {
                        work[idx] /= p;
                    } else {
                        work[idx] *= p;
                    }
                }
            }
        }

        let greedy = params.temperature <= 0.0 || params.top_k == 1;
        if greedy {
            return argmax(&work);
        }

        let temp = params.temperature.max(1e-6);
        let mut max_logit = f32::NEG_INFINITY;
        for &v in &work {
            if v > max_logit {
                max_logit = v;
            }
        }

        // Fast path: plain categorical sampling without top-k/top-p truncation.
        if params.top_k == 0 && params.top_p >= 0.9999 {
            let mut total = 0.0f64;
            for v in work.iter_mut() {
                let e = ((*v - max_logit) / temp) as f64;
                let e = e.exp();
                *v = e as f32;
                total += e;
            }
            let target = self.uniform() as f64 * total;
            let mut acc = 0.0f64;
            for (i, &w) in work.iter().enumerate() {
                acc += w as f64;
                if w > 0.0 && acc > target {
                    return i as u32;
                }
            }
            return work.iter().rposition(|w| *w > 0.0).unwrap_or(0) as u32;
        }

        // Build sorted candidate list by probability descending.
        let mut probs: Vec<(f32, u32)> = work
            .iter()
            .enumerate()
            .map(|(i, &v)| (((v - max_logit) / temp).exp(), i as u32))
            .collect();
        probs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        if params.top_k > 0 && params.top_k < probs.len() {
            probs.truncate(params.top_k);
        }
        let total: f64 = probs.iter().map(|(p, _)| *p as f64).sum();
        if total <= 0.0 || !total.is_finite() {
            return argmax(&work);
        }
        let top_p = params.top_p.clamp(1e-6, 1.0);
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for (p, _) in probs.iter() {
            cum += *p as f64 / total;
            keep += 1;
            if cum >= top_p as f64 {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let kept_total: f64 = probs.iter().map(|(p, _)| *p as f64).sum();
        let target = self.uniform() as f64 * kept_total;
        let mut acc = 0.0f64;
        for (p, id) in probs {
            acc += p as f64;
            if p > 0.0 && acc > target {
                return id;
            }
        }
        argmax(&work)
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
    #[test]
    fn zero_random_draw_cannot_select_a_masked_token() {
        for top_p in [1.0, 0.9] {
            let mut sampler = Sampler { state: 0 };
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
