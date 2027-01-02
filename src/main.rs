#![allow(unsafe_op_in_unsafe_fn)]

mod backend;
mod bench;
mod cache;
mod calibration;
mod catalog;
mod chat;
mod config;
mod constraints;
#[cfg(feature = "cuda")]
mod cuda;
mod download;
mod engine;
mod gguf;
mod hardware;
mod hybrid;
mod kernels;
mod memory;
mod minicpm5;
mod mistral;
mod model;
mod optimize;
mod options;
mod parser;
#[cfg(any(feature = "cuda", test))]
mod placement;
mod protocol;
mod quality;
mod quant;
mod rope;
mod sampler;
mod schema;
mod sentencepiece;
mod server;
mod serving;
mod startup;
#[cfg(test)]
mod test_fixture;
mod token_cache;
mod tokenizer;

use anyhow::{Context, Result, anyhow, bail};
use catalog::{CATALOG, ModelSpec};
use clap::{Parser, Subcommand};
use config::Config;
use hardware::{Hardware, human_bytes};
use startup::ServerArgs;
use std::path::Path;

#[derive(Parser, Debug)]
#[command(
    name = "lmrs",
    version,
    about = "Fast local LLM inference server written in pure Rust",
    args_conflicts_with_subcommands = true
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
    #[command(flatten)]
    server: ServerArgs,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Internal isolated optimization worker (JSON request/result on stdio)
    #[command(hide = true)]
    OptimizeProbe,
    /// Internal isolated temperature-calibration worker
    #[command(hide = true)]
    OptimizeTemperatureProbe,
    /// Evaluate a model/task profile in an isolated worker without changing saved settings
    Evaluate(calibration::EvalArgs),
    /// Detect hardware and show recommended models
    Detect {
        /// Context size to use for memory estimates
        #[arg(long, default_value_t = 16384, value_parser=options::parse_context)]
        ctx_size: usize,
        /// Number of parallel generation slots
        #[arg(long, default_value_t = 2)]
        slots: usize,
    },
    /// List catalog models with download/fit status
    Models {
        #[arg(long, default_value_t = 16384, value_parser=options::parse_context)]
        ctx_size: usize,
        #[arg(long, default_value_t = 2)]
        slots: usize,
    },
    /// Download a model from Hugging Face into the models directory
    Pull {
        /// Catalog model id (see `lmrs models`)
        model: String,
    },
    /// Start the server using saved settings, or select a model on first launch
    Serve(ServerArgs),
    /// Select a model (downloading if needed), save config and start the server
    Run {
        /// Catalog model id or path to a local GGUF file
        #[arg(value_name = "MODEL", conflicts_with_all = ["model", "select_model"])]
        selection: String,
        #[command(flatten)]
        options: ServerArgs,
    },
    /// Benchmark prompt processing and token generation locally
    Bench {
        #[command(flatten)]
        context_options: options::ContextArgs,
        #[arg(long, value_parser=options::parse_context)]
        ctx_size: Option<usize>,
        /// Compute backend for this benchmark
        #[arg(long, value_enum)]
        backend: Option<backend::Backend>,
        #[arg(long)]
        gpu_device: Option<usize>,
        #[arg(long)]
        model: Option<String>,
        /// Number of tokens to generate
        #[arg(long, default_value_t = 64)]
        tokens: usize,
        /// Prompt length to synthesize (in tokens) for prefill benchmark
        #[arg(long, default_value_t = 128, value_parser=options::parse_context)]
        prompt_tokens: usize,
        /// Worker threads (0 = auto: all logical CPUs)
        #[arg(long, default_value_t = 0)]
        threads: usize,
    },
    /// Inspect a GGUF file (metadata, tensors, tokenizer)
    Inspect { model: String },
    /// Tokenize a prompt with a model's tokenizer and show token ids/pieces
    Tokenize {
        model: String,
        #[arg(long)]
        text: String,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let Some(command) = cli.command else {
        return startup::run(cli.server);
    };
    match command {
        Commands::OptimizeProbe => optimize::probe(),
        Commands::OptimizeTemperatureProbe => calibration::probe(),
        Commands::Evaluate(args) => calibration::run_evaluation(args),
        Commands::Detect { ctx_size, slots } => cmd_detect(ctx_size, slots),
        Commands::Models { ctx_size, slots } => cmd_models(ctx_size, slots),
        Commands::Pull { model } => cmd_pull(&model),
        Commands::Serve(options) => startup::run(options),
        Commands::Run {
            selection,
            mut options,
        } => {
            options.model = Some(selection);
            startup::run(options)
        }
        Commands::Bench {
            context_options,
            ctx_size,
            backend,
            gpu_device,
            model,
            tokens,
            prompt_tokens,
            threads,
        } => cmd_bench(
            model.as_deref(),
            tokens,
            prompt_tokens,
            threads,
            backend,
            gpu_device,
            context_options,
            ctx_size,
        ),
        Commands::Inspect { model } => cmd_inspect(&model),
        Commands::Tokenize { model, text } => cmd_tokenize(&model, &text),
    }
}

fn cmd_detect(ctx_size: usize, slots: usize) -> Result<()> {
    let hw = Hardware::detect();
    println!("Hardware:");
    for line in hw.summary_lines() {
        println!("  {line}");
    }
    let models_dir = config::ensure_models_dir()?;
    println!("\nRecommended models (ctx={ctx_size}, slots={slots}):");
    print_model_table(&hw, ctx_size, slots, &models_dir, true)?;
    println!("\nRun `lmrs pull <model-id>` to download, then `lmrs run <model-id>`.");
    Ok(())
}

fn cmd_models(ctx_size: usize, slots: usize) -> Result<()> {
    let hw = Hardware::detect();
    let models_dir = config::ensure_models_dir()?;
    print_model_table(&hw, ctx_size, slots, &models_dir, false)
}

fn print_model_table(
    hw: &Hardware,
    ctx_size: usize,
    slots: usize,
    models_dir: &Path,
    recommended_only: bool,
) -> Result<()> {
    let list: Vec<&'static ModelSpec> = if recommended_only {
        catalog::recommendations(hw, ctx_size, slots)
    } else {
        CATALOG.iter().collect()
    };
    if list.is_empty() {
        println!("  (no catalog model fits into available RAM)");
        return Ok(());
    }
    println!(
        "  {:<20} {:>8} {:>7} {:>10} {:>9} {:>10}  {}",
        "id", "params", "quant", "disk", "RAM need", "est tok/s", "status"
    );
    let limit = hw.mem_available_bytes as f64 * 0.90;
    for m in list {
        let need = catalog::required_ram_bytes(m, ctx_size, slots);
        let fits = need as f64 <= limit;
        let downloaded = download::is_downloaded(m, models_dir);
        let est = hw.est_tokens_per_sec(m.size_bytes);
        let status = match (downloaded, fits) {
            (true, true) => "downloaded, fits".to_string(),
            (true, false) => "downloaded, may not fit".to_string(),
            (false, true) if m.recurrent_layers > 0 => "fits, benchmark recommended".to_string(),
            (false, true) => {
                if est >= 15.0 {
                    "fits, >=15 tok/s".to_string()
                } else {
                    "fits, <15 tok/s".to_string()
                }
            }
            (false, false) => "may not fit".to_string(),
        };
        let speed = if m.recurrent_layers > 0 {
            "bench".to_string()
        } else {
            format!("{est:.1}")
        };
        println!(
            "  {:<20} {:>7.1}B {:>7} {:>10} {:>9} {:>10}  {}",
            m.id,
            m.params_b,
            m.quant,
            human_bytes(m.size_bytes),
            human_bytes(need),
            speed,
            status
        );
        println!(
            "    catalog context: {}; license: {}; {}",
            m.context, m.license, m.description
        );
    }
    Ok(())
}

fn cmd_pull(model: &str) -> Result<()> {
    let spec = catalog::find_model(model)
        .ok_or_else(|| anyhow!("unknown model {model:?}; run `lmrs models` to list ids"))?;
    let models_dir = config::ensure_models_dir()?;
    let rt = tokio::runtime::Runtime::new().context("failed to start async runtime")?;
    rt.block_on(async { download::download_model(spec, &models_dir).await })?;
    Ok(())
}

fn cmd_bench(
    model: Option<&str>,
    tokens: usize,
    prompt_tokens: usize,
    threads: usize,
    backend: Option<backend::Backend>,
    gpu_device: Option<usize>,
    options: options::ContextArgs,
    ctx_size: Option<usize>,
) -> Result<()> {
    let mut cfg = Config::load()?;
    options.apply(&mut cfg.context);
    let query = match model {
        Some(m) => m.to_string(),
        None => cfg.model.clone().ok_or_else(|| {
            anyhow!("no model specified; pass --model <id> or run `lmrs run <id>` first")
        })?,
    };
    let path = resolve_model_path(&query)?;
    let threads = if threads > 0 {
        threads
    } else if cfg.threads > 0 {
        cfg.threads
    } else {
        Hardware::detect().default_threads()
    };
    eprintln!(
        "Benchmarking {} with {} threads (gen={} tokens, prompt~{} tokens)",
        query, threads, tokens, prompt_tokens
    );
    let res = bench::run_bench(
        &path,
        tokens,
        prompt_tokens,
        threads,
        backend.unwrap_or(cfg.backend),
        gpu_device.unwrap_or(cfg.gpu_device),
        cfg.context,
        ctx_size,
    )?;
    println!("\n--- generated ---\n{}", res.text);
    println!(
        "\nprefill: {:.1} tok/s, decode: {:.2} tok/s",
        res.prompt_tokens as f64 / res.prefill_secs.max(1e-9),
        res.decode_steps as f64 / res.decode_secs.max(1e-9)
    );
    Ok(())
}

fn resolve_model_path(query: &str) -> Result<std::path::PathBuf> {
    let models_dir = config::ensure_models_dir()?;
    if let Some(spec) = catalog::find_model(query) {
        let path = config::model_path(&models_dir, spec.id);
        if path.exists() {
            return Ok(path);
        }
        bail!(
            "model {} is not downloaded; run `lmrs pull {}`",
            spec.id,
            spec.id
        );
    }
    let direct = Path::new(query);
    if direct.exists() {
        return Ok(direct.to_path_buf());
    }
    bail!("unknown model {query:?}; run `lmrs models` to list ids")
}

fn cmd_inspect(model: &str) -> Result<()> {
    let path = resolve_model_path(model)?;
    let g = gguf::Gguf::open(&path)?;
    println!("File: {}", path.display());
    println!("GGUF version: {}", g.version);
    println!("Architecture: {}", g.arch());
    println!("Tensors: {}", g.tensors.len());
    println!("Metadata:");
    for (k, v) in &g.metadata {
        let repr = match v {
            gguf::MetaValue::Array(arr) => format!("<array of {} items>", arr.len()),
            gguf::MetaValue::String(s) if s.len() > 100 => {
                format!("<string of {} chars>", s.len())
            }
            other => format!("{other:?}"),
        };
        println!("  {k} = {repr}");
    }
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    println!(
        "Tokenizer: vocab={}, eos={:?}, bos={:?}, add_bos={}",
        tok.vocab_size(),
        tok.eos_ids(),
        tok.bos_id(),
        g.get_bool("tokenizer.ggml.add_bos_token").unwrap_or(false)
    );
    Ok(())
}

fn cmd_tokenize(model: &str, text: &str) -> Result<()> {
    let path = resolve_model_path(model)?;
    let g = gguf::Gguf::open(&path)?;
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let ids = tok.encode(text);
    println!("tokens: {} ids", ids.len());
    for &id in &ids {
        let bytes = tok.token_bytes(id);
        println!("  {id:>6}  {:?}", String::from_utf8_lossy(bytes));
    }
    let decoded = tok.decode(&ids);
    println!(
        "roundtrip: {}",
        if decoded == text { "OK" } else { "MISMATCH" }
    );
    if decoded != text {
        println!("decoded: {decoded:?}");
    }
    Ok(())
}

#[cfg(test)]
mod cli_tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn optimize_is_explicit_and_rejects_manual_compute_overrides() {
        let cli =
            Cli::try_parse_from(["lmrs", "--optimize", "--ctx-size", "32k", "--port", "9090"])
                .unwrap();
        assert!(cli.server.optimize);
        assert_eq!(cli.server.ctx_size, Some(32768));
        for arguments in [
            vec!["lmrs", "--optimize", "--backend", "cpu"],
            vec!["lmrs", "--optimize", "--threads", "2"],
            vec!["lmrs", "--optimize", "--temperature", "0.2"],
            vec!["lmrs", "--optimize", "--memory-plan"],
            vec!["lmrs", "--optimize", "--model", "example", "--threads", "2"],
            vec!["lmrs", "run", "example", "--optimize", "--select-model"],
        ] {
            assert!(Cli::try_parse_from(arguments).is_err());
        }
    }

    #[test]
    fn optimize_accepts_fixed_catalog_and_local_models_in_all_entrypoints() {
        for selection in ["qwen3.5-9b-q4_k_m", "./models/custom model.gguf"] {
            for prefix in [
                vec!["lmrs"],
                vec!["lmrs", "serve"],
                vec!["lmrs", "run", selection],
            ] {
                let mut args = prefix.clone();
                args.extend(["--optimize", "--ctx-size", "64k"]);
                if prefix.len() < 3 {
                    args.extend(["--model", selection]);
                }
                let cli = Cli::try_parse_from(args).unwrap();
                let options = match cli.command {
                    None => cli.server,
                    Some(Commands::Serve(options)) => options,
                    Some(Commands::Run {
                        selection: parsed,
                        mut options,
                    }) => {
                        assert_eq!(parsed, selection);
                        options.model = Some(parsed);
                        options
                    }
                    _ => panic!("expected server command"),
                };
                assert!(options.optimize);
                assert_eq!(options.model.as_deref(), Some(selection));
                assert_eq!(options.ctx_size, Some(65536));
            }
        }
    }

    #[test]
    fn server_temperature_parses_zero_and_rejects_nonfinite_or_out_of_range_values() {
        let cli = Cli::try_parse_from(["lmrs", "--temperature", "0"]).unwrap();
        assert_eq!(cli.server.temperature, Some(0.0));
        for value in ["nan", "inf", "-0.1", "2.1", "text"] {
            assert!(Cli::try_parse_from(["lmrs", "--temperature", value]).is_err());
        }
        let cli = Cli::try_parse_from(["lmrs", "serve", "--temperature", "0.2"]).unwrap();
        assert!(
            matches!(cli.command, Some(Commands::Serve(options)) if options.temperature == Some(0.2))
        );
    }

    #[test]
    fn default_serve_and_run_parse_consistent_server_options() {
        Cli::command().debug_assert();
        let cli = Cli::try_parse_from(["lmrs"]).unwrap();
        assert!(cli.command.is_none() && cli.server.model.is_none());
        let cli = Cli::try_parse_from(["lmrs", "--port", "9090", "--thinking"]).unwrap();
        assert_eq!(cli.server.port, Some(9090));
        assert!(cli.server.thinking);
        let cli = Cli::try_parse_from([
            "lmrs",
            "serve",
            "--model",
            "qwen3-0.6b-q8_0",
            "--threads",
            "0",
            "--no-thinking",
        ])
        .unwrap();
        let Some(Commands::Serve(args)) = cli.command else {
            panic!("expected serve")
        };
        assert_eq!(args.model.as_deref(), Some("qwen3-0.6b-q8_0"));
        assert_eq!(args.threads, Some(0));
        assert!(args.no_thinking);
        let cli =
            Cli::try_parse_from(["lmrs", "run", "qwen3-0.6b-q8_0", "--port", "8081"]).unwrap();
        let Some(Commands::Run { selection, options }) = cli.command else {
            panic!("expected run")
        };
        assert_eq!(selection, "qwen3-0.6b-q8_0");
        assert_eq!(options.port, Some(8081));
        assert!(Cli::try_parse_from(["lmrs", "--thinking", "--no-thinking"]).is_err());
        assert!(Cli::try_parse_from(["lmrs", "serve", "--model", "a", "--select-model"]).is_err());
        assert!(Cli::try_parse_from(["lmrs", "run", "a", "--model", "b"]).is_err());
        let cli = Cli::try_parse_from([
            "lmrs",
            "serve",
            "--ctx-size",
            "512k",
            "--rope-scaling",
            "yarn",
            "--rope-original-ctx",
            "32k",
            "--ram-offload",
            "--kv-cache-type",
            "q8",
            "--gpu-weight-type",
            "q8",
            "--memory-plan",
        ])
        .unwrap();
        let Some(Commands::Serve(args)) = cli.command else {
            panic!("expected serve")
        };
        assert_eq!(args.ctx_size, Some(524288));
        assert_eq!(
            args.context_options.rope_original_ctx.unwrap().0,
            Some(32768)
        );
        assert!(args.context_options.ram_offload && args.memory_plan);
        assert!(Cli::try_parse_from(["lmrs", "--ram-offload", "--no-ram-offload"]).is_err());
        let cli = Cli::try_parse_from([
            "lmrs",
            "serve",
            "--gpu-devices",
            "1,0",
            "--gpu-split",
            "expert",
            "--gpu-memory-mib-per-device",
            "4096,8192",
            "--gpu-layer-split",
            "auto",
        ])
        .unwrap();
        let Some(Commands::Serve(args)) = cli.command else {
            panic!("expected serve")
        };
        let mut options = options::ContextOptions {
            gpu_layer_split: vec![14, 14],
            ..Default::default()
        };
        args.context_options.apply(&mut options);
        assert_eq!(options.gpu_devices.as_deref(), Some("1,0"));
        assert_eq!(options.gpu_split, options::GpuSplit::Expert);
        assert_eq!(options.gpu_memory_mib_per_device, [4096, 8192]);
        assert!(options.gpu_layer_split.is_empty());
        options.validate().unwrap();
        assert!(
            Cli::try_parse_from(["lmrs", "serve", "--gpu-devices", "0,1", "--gpu-device", "0"])
                .is_err()
        );
    }
}
