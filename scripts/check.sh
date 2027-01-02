#!/usr/bin/env bash
set -euo pipefail

export RUSTFLAGS="${RUSTFLAGS:-} -D warnings"
cargo fmt --all -- --check
cargo check --locked --all-targets --no-default-features
cargo test --locked --release --no-default-features
cargo check --locked --all-targets --features cuda
cargo test --locked --release --features cuda
cargo build --locked --release --features cuda
git diff --check
