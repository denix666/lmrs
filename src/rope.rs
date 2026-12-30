//! Static RoPE policies. Tables cover only the current token batch, so their
//! memory use does not grow with the configured context capacity.
use crate::{
    gguf::Gguf,
    options::{ContextOptions, RopeScaling},
};
use anyhow::{Result, ensure};
use serde::Serialize;

#[derive(Debug, Clone)]
pub struct RopeMetadata {
    pub context: usize,
    pub original_context: usize,
    pub scaling: RopeScaling,
    pub factor: f64,
    pub attention_factor: Option<f64>,
}

impl RopeMetadata {
    pub fn from_gguf(g: &Gguf, context: usize) -> Result<Self> {
        let key = format!("{}.rope.scaling.type", g.arch());
        let scaling = match g.get_str(&key).unwrap_or("none") {
            "none" => RopeScaling::None,
            "linear" => RopeScaling::Linear,
            "yarn" => RopeScaling::Yarn,
            value => anyhow::bail!("unsupported GGUF RoPE scaling {value:?}"),
        };
        let factor = g.arch_f64("rope.scaling.factor").unwrap_or(1.0);
        ensure!(
            factor.is_finite() && factor >= 1.0,
            "invalid GGUF RoPE factor"
        );
        let original_context = g
            .arch_u32("rope.scaling.original_context_length")
            .map(|n| n as usize)
            .unwrap_or_else(|| {
                if scaling != RopeScaling::None {
                    (context as f64 / factor) as usize
                } else if context == 40960 && g.arch() == "qwen3" {
                    32768
                } else {
                    context
                }
            });
        ensure!(original_context > 0, "invalid original RoPE context");
        Ok(Self {
            context,
            original_context,
            scaling,
            factor,
            attention_factor: g.arch_f64("rope.scaling.attn_factor"),
        })
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct RopeInfo {
    pub scaling: RopeScaling,
    pub factor: f64,
    pub original_context: usize,
    pub model_context: usize,
    pub attention_factor: f64,
}

#[derive(Debug, Clone)]
pub struct Rope {
    pub info: RopeInfo,
    inv_freq: Vec<f64>,
}

impl Rope {
    pub fn new(
        dim: usize,
        theta: f32,
        context: usize,
        meta: &RopeMetadata,
        options: &ContextOptions,
    ) -> Result<Self> {
        options.validate()?;
        ensure!(
            dim > 0 && dim % 2 == 0 && theta.is_finite() && theta > 1.0,
            "invalid rotary dimensions/base"
        );
        ensure!(
            context > 0 && context <= u32::MAX as usize,
            "context exceeds supported position range"
        );
        let original = options.rope_original_ctx.unwrap_or(meta.original_context);
        let scaling = match options.rope_scaling {
            RopeScaling::Auto if meta.scaling != RopeScaling::None => meta.scaling,
            RopeScaling::Auto if context > meta.context => RopeScaling::Yarn,
            RopeScaling::Auto => RopeScaling::None,
            value => value,
        };
        let factor = if scaling == RopeScaling::None {
            ensure!(
                context
                    <= if meta.scaling == RopeScaling::None {
                        meta.context
                    } else {
                        original
                    },
                "context {context} exceeds unscaled model support; select --rope-scaling auto, yarn or linear"
            );
            ensure!(
                options.rope_factor.is_none_or(|v| v == 1.0),
                "rope_factor needs linear or yarn scaling"
            );
            1.0
        } else {
            let factor = options
                .rope_factor
                .unwrap_or((context as f64 / original as f64).max(meta.factor).max(1.0));
            ensure!(
                factor * original as f64 + 1e-6 >= context as f64,
                "rope_factor does not cover requested context"
            );
            factor
        };
        let attention_factor = if scaling == RopeScaling::Yarn {
            options
                .yarn_attention_factor
                .or(if factor == meta.factor && scaling == meta.scaling {
                    meta.attention_factor
                } else {
                    None
                })
                .unwrap_or(1.0 + 0.1 * factor.ln())
        } else {
            1.0
        };
        ensure!(
            attention_factor.is_finite() && attention_factor > 0.0,
            "invalid RoPE attention factor"
        );
        let correction = |rotations: f64| {
            dim as f64 * (original as f64 / (rotations * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * (theta as f64).ln())
        };
        let low = correction(options.yarn_beta_fast).floor().max(0.0);
        let mut high = correction(options.yarn_beta_slow)
            .ceil()
            .min((dim - 1) as f64);
        if low == high {
            high += 0.001;
        }
        let inv_freq = (0..dim / 2)
            .map(|i| {
                let base = 1.0 / (theta as f64).powf(2.0 * i as f64 / dim as f64);
                match scaling {
                    RopeScaling::None => base,
                    RopeScaling::Linear => base / factor,
                    RopeScaling::Yarn => {
                        let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                        base * (1.0 - ramp) + base / factor * ramp
                    }
                    RopeScaling::Auto => unreachable!(),
                }
            })
            .collect();
        Ok(Self {
            info: RopeInfo {
                scaling,
                factor,
                original_context: original,
                model_context: meta.context,
                attention_factor,
            },
            inv_freq,
        })
    }

    pub fn batch(&self, positions: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let mut cos = Vec::with_capacity(positions.len() * self.inv_freq.len());
        let mut sin = Vec::with_capacity(cos.capacity());
        for &position in positions {
            for &freq in &self.inv_freq {
                let (s, c) = (position as f64 * freq).sin_cos();
                cos.push((c * self.info.attention_factor) as f32);
                sin.push((s * self.info.attention_factor) as f32);
            }
        }
        (cos, sin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn meta() -> RopeMetadata {
        RopeMetadata {
            context: 40960,
            original_context: 32768,
            scaling: RopeScaling::None,
            factor: 1.0,
            attention_factor: None,
        }
    }
    #[test]
    fn native_rope_and_linear_scale_match_direct_angles() {
        let native = Rope::new(128, 1e6, 40960, &meta(), &ContextOptions::default()).unwrap();
        let (c, s) = native.batch(&[0, 17, 32767]);
        for (row, p) in [0, 17, 32767].into_iter().enumerate() {
            for i in 0..64 {
                let angle = p as f64 / 1e6f64.powf(2.0 * i as f64 / 128.0);
                assert!((c[row * 64 + i] as f64 - angle.cos()).abs() < 1e-6);
                assert!((s[row * 64 + i] as f64 - angle.sin()).abs() < 1e-6);
            }
        }
        let linear = Rope::new(
            128,
            1e6,
            131072,
            &meta(),
            &ContextOptions {
                rope_scaling: RopeScaling::Linear,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(native.batch(&[2000]).0, linear.batch(&[8000]).0);
    }
    #[test]
    fn yarn_preserves_high_frequencies_and_scales_low_frequencies() {
        let rope = Rope::new(128, 1e6, 131072, &meta(), &ContextOptions::default()).unwrap();
        assert_eq!(rope.info.scaling, RopeScaling::Yarn);
        assert_eq!(rope.info.factor, 4.0);
        assert!((rope.inv_freq[0] - 1.0).abs() < 1e-12);
        // Transformers YaRN reference: beta=32/1 gives ramp bounds 23..40.
        assert!((rope.inv_freq[32] - 0.0006029411764705882).abs() < 1e-12);
        assert!((rope.inv_freq[63] - 1e6f64.powf(-126.0 / 128.0) / 4.0).abs() < 1e-12);
        assert!((rope.info.attention_factor - (1.0 + 0.1 * 4f64.ln())).abs() < 1e-12);
        let large = Rope::new(128, 1e6, 524288, &meta(), &ContextOptions::default()).unwrap();
        assert_eq!(large.info.factor, 16.0);
        let (c, s) = large.batch(&[524287]);
        assert_eq!(c.len(), 64);
        assert!(c.iter().chain(&s).all(|x| x.is_finite()));
        assert!(
            Rope::new(
                128,
                1e6,
                524288,
                &meta(),
                &ContextOptions {
                    rope_scaling: RopeScaling::None,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
}
