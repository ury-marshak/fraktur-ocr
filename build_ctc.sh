#!/bin/bash
# Run from the repository root after sourcing kraken-env.sh.
set -eu
export CARGO_HOME="$PWD/tmp/cargo" CARGO_TARGET_DIR="$PWD/tmp/ctc-target"
export PYO3_PYTHON="$PWD/.venv/bin/python3"
mkdir -p tmp/port
cargo rustc --release --locked --manifest-path eynollah_rust/Cargo.toml --lib -- -C link-arg=-undefined -C link-arg=dynamic_lookup
cp "$CARGO_TARGET_DIR/release/libeynollah_ctc.dylib" tmp/port/eynollah_ctc.so.new
mv tmp/port/eynollah_ctc.so.new tmp/port/eynollah_ctc.so
