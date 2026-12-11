#!/usr/bin/env bash
# Sets up and runs the headless 4-strategy SPH neighbor-search benchmark
# (src/bench.rs) on a fresh Linux machine, for a second-hardware datapoint
# to compare against the Apple M2 numbers in paper/paper.tex.
#
# Usage: curl -fsSL <raw-url-of-this-file> | bash
#    or: ./run_bench_linux.sh   (after cloning the repo yourself)
#
# What it does, in order:
#   1. Checks for a GPU + a working Vulkan driver (the one thing that
#      actually failed when we tried this on a Kaggle cloud GPU container --
#      a real desktop Linux install is much more likely to already have
#      this working, since Mesa ships Vulkan support out of the box on most
#      distros, and NVIDIA's proprietary driver package includes it too).
#   2. Installs Rust via rustup if it's not already on PATH.
#   3. Clones (or reuses) the project repo.
#   4. Builds in release mode and runs `--bench`.
#   5. Prints exactly what to send back: two CSVs plus basic system info.
set -euo pipefail

REPO_URL="https://github.com/Anshrk/cgvr_el.git"
REPO_DIR="cgvr_el"

echo "=== Step 1: checking for a usable Vulkan driver ==="
if ! command -v vulkaninfo >/dev/null 2>&1; then
    echo "vulkaninfo not found -- installing the Vulkan loader + tools."
    if command -v apt-get >/dev/null 2>&1; then
        sudo apt-get update -qq
        sudo apt-get install -y -qq libvulkan1 vulkan-tools
    elif command -v dnf >/dev/null 2>&1; then
        sudo dnf install -y vulkan-loader vulkan-tools
    elif command -v pacman >/dev/null 2>&1; then
        # Arch: the loader + tools alone are not enough, unlike Ubuntu/Fedora --
        # you also need the GPU-vendor-specific Vulkan ICD package, which a
        # minimal Arch install usually doesn't pull in automatically. Guess it
        # from lspci. And never run `pacman -Sy` without `-u`: partial upgrades
        # (syncing the database without upgrading the whole system) are
        # explicitly unsupported on Arch and can break dependency resolution.
        PKGS=(vulkan-icd-loader vulkan-tools)
        GPU_INFO=""
        if command -v lspci >/dev/null 2>&1; then
            GPU_INFO=$(lspci | grep -iE "vga|3d|display" || true)
        fi
        echo "Detected GPU(s):"
        echo "${GPU_INFO:-"  (lspci not available -- install pciutils to auto-detect, or install the right ICD package yourself: vulkan-radeon for AMD, vulkan-intel for Intel, nvidia-utils for NVIDIA with the proprietary driver)"}"
        # `|| true` on each: under `set -e`, a standalone `grep && cmd` line
        # exits the whole script the moment grep doesn't match (e.g. an AMD
        # box fails the nvidia check) -- not what we want, since these are
        # just optional additions to PKGS, not a hard requirement.
        echo "$GPU_INFO" | grep -qi nvidia && PKGS+=(nvidia-utils) || true
        echo "$GPU_INFO" | grep -qi amd     && PKGS+=(vulkan-radeon) || true
        echo "$GPU_INFO" | grep -qi intel   && PKGS+=(vulkan-intel) || true
        echo "Installing (full sync+upgrade, as pacman requires): ${PKGS[*]}"
        sudo pacman -Syu --noconfirm --needed "${PKGS[@]}"
    else
        echo "Unrecognized package manager. Install a Vulkan loader + vulkan-tools"
        echo "(or vulkaninfo) manually, then re-run this script."
        exit 1
    fi
fi

echo
echo "--- vulkaninfo --summary (look for a real GPU name below, not just llvmpipe) ---"
if ! vulkaninfo --summary 2>&1 | tee /tmp/vulkaninfo_summary.txt; then
    echo
    echo "vulkaninfo failed to create an instance -- no working Vulkan ICD was found."
    echo "This is the exact failure mode we hit on a Kaggle cloud GPU container; on a"
    echo "real desktop/laptop it usually means the GPU driver itself (NVIDIA"
    echo "proprietary driver, or Mesa for AMD/Intel) isn't installed or is missing its"
    echo "Vulkan component. Install/update your GPU driver, then re-run this script."
    echo "Don't spend hours chasing this -- if a normal driver install doesn't fix it"
    echo "quickly, it's not worth pursuing further for this benchmark."
    exit 1
fi
if ! grep -qi "GPU id" /tmp/vulkaninfo_summary.txt; then
    echo
    echo "WARNING: vulkaninfo ran but didn't report a device list in the expected"
    echo "format. Scroll up and check it actually lists your real GPU (not just"
    echo "'llvmpipe', which is a CPU software fallback and not a useful benchmark)."
fi

echo
echo "=== Step 2: checking for Rust ==="
if ! command -v cargo >/dev/null 2>&1; then
    echo "Installing Rust via rustup..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    source "$HOME/.cargo/env"
else
    echo "Rust already installed: $(cargo --version)"
fi

echo
echo "=== Step 3: getting the code ==="
if [ -d "$REPO_DIR" ]; then
    echo "$REPO_DIR already exists, pulling latest..."
    (cd "$REPO_DIR" && git pull)
else
    git clone "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"

echo
echo "=== Step 4: building (release) ==="
cargo build --release

echo
echo "=== Step 5: running the benchmark (headless, no window needed) ==="
echo "This takes several minutes -- it runs 3 seeded repetitions across 6 particle"
echo "counts (up to ~99k particles) for all 4 neighbor-search strategies."
./target/release/cgvr --bench

echo
echo "=== Done ==="
echo "Send these back:"
echo "  - $(pwd)/benchmark_results.csv"
echo "  - $(pwd)/benchmark_accuracy.csv"
echo "  - The output of: uname -a && lscpu | grep 'Model name' && (lspci | grep -i vga; lspci | grep -i nvidia)"
echo
echo "--- system info (copy this along with the two CSVs) ---"
uname -a
if command -v lscpu >/dev/null 2>&1; then lscpu | grep "Model name" || true; fi
if command -v lspci >/dev/null 2>&1; then lspci | grep -iE "vga|3d|display" || true; fi
head -1 /tmp/vulkaninfo_summary.txt 2>/dev/null || true
