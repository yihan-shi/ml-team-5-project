
##  Rust Setup and Dataset Preparation

> **Warning:** Due to missing packages in Dartmouth Lab's environment, the Rust executable will not compile on Coursera Labs. It runs faster than Python and is recommended for local development.

### 1. Install Rust
```bash
cd ~/workspace
mkdir -p ~/workspace/rust/cargo ~/workspace/rust/rustup
export CARGO_HOME=$HOME/workspace/rust/cargo
export RUSTUP_HOME=$HOME/workspace/rust/rustup
export PATH="$CARGO_HOME/bin:$PATH"
curl https://sh.rustup.rs -sSf -o rustup.sh
sh rustup.sh -y --no-modify-path --profile minimal --default-toolchain stable
. "$HOME/.cargo/env"
```

### 2. Prepare Data
```bash
# Download and extract images
./download_and_extract.sh

# Alternative: Manual steps
# curl -L -o US_Pictures.zip "https://zenodo.org/records/7669442/files/US_Pictures.zip?download=1"
# unzip US_Pictures.zip
# mv US_Pictures Raw-Imageset
```

### 3. Build and Run
```bash
cd ml-team-5-project/Rust-Data-Preprocessing
cargo build --release

./target/release/Data-Preprocessing \
  --input "/path/to/Raw-Imageset" \
  --output "/path/to/Processed-Imageset" \
  --size 512 \
  --dog-sigmas 4,6,8,10,12 \
  --clahe-clip 1.4 \
  --nlm-h 6.0
```
