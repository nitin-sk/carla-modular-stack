#!/usr/bin/env bash
# check_setup.sh: rerunnable system audit (Phase 0). Read-only; never needs sudo.
# Prints PASS/WARN/FAIL lines; compare with docs/SYSTEM_REPORT.md after driver/OS updates.
set -u
pass() { printf '  \e[32mPASS\e[0m  %s\n' "$*"; }
warn() { printf '  \e[33mWARN\e[0m  %s\n' "$*"; }
fail() { printf '  \e[31mFAIL\e[0m  %s\n' "$*"; }

echo "== OS / kernel";  . /etc/os-release; pass "$PRETTY_NAME, kernel $(uname -r)"

echo "== NVIDIA driver / GPU"
if command -v nvidia-smi >/dev/null && q=$(nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader 2>/dev/null); then
  pass "$q"
  drv=$(echo "$q" | awk -F', ' '{print $2}' | cut -d. -f1)
  [ "$drv" -ge 570 ] || fail "driver $drv < 570: Blackwell unsupported"
else fail "nvidia-smi not working"; fi

echo "== PRIME / session"
command -v prime-select >/dev/null && pass "prime-select: $(prime-select query)" || warn "prime-select missing"
echo "        session: ${XDG_SESSION_TYPE:-unknown}"

echo "== OpenGL renderer"
if command -v glxinfo >/dev/null; then
  # On a hybrid laptop the desktop default is the iGPU; that's normal. What matters is that
  # PRIME offload reaches the NVIDIA GPU. (CARLA itself uses Vulkan, not GL.)
  r=$(glxinfo -B 2>/dev/null | grep 'OpenGL renderer' | cut -d: -f2-)
  echo "        desktop default GL renderer:$r"
  r=$(__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia glxinfo -B 2>/dev/null | grep 'OpenGL renderer' | cut -d: -f2-)
  [[ "$r" == *NVIDIA* ]] && pass "PRIME offload GL renderer:$r" || fail "PRIME offload renderer is '$r' (want NVIDIA)"
else warn "glxinfo missing (sudo apt install mesa-utils)"; fi

echo "== Vulkan devices"
if command -v vulkaninfo >/dev/null; then
  # Device ORDER matters: UE4 takes device 0. Here Intel enumerates first, hence D-002.
  vulkaninfo --summary 2>/dev/null | grep -E 'deviceName' | sed 's/^ */        device: /'
  v=$(VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|deviceType')
  n=$(echo "$v" | grep -c deviceName)
  [ "$n" -eq 1 ] && echo "$v" | grep -q NVIDIA && echo "$v" | grep -q DISCRETE_GPU \
    && pass "with VK_ICD_FILENAMES=nvidia_icd.json: exactly 1 device, the NVIDIA dGPU" \
    || fail "VK_ICD_FILENAMES pinning does not yield exactly one NVIDIA device"
else warn "vulkaninfo missing (sudo apt install vulkan-tools)"; fi

echo "== CPU / RAM / disk"
pass "$(lscpu | grep 'Model name' | cut -d: -f2 | xargs), $(nproc) threads"
pass "RAM $(free -h | awk '/Mem:/{print $2}'), swap $(free -h | awk '/Swap:/{print $2}')"
avail=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)
[ "$avail" -ge 100 ] && pass "disk free ${avail}G" || warn "disk free only ${avail}G"

echo "== Toolchain"
for t in gcc cmake git; do command -v $t >/dev/null && pass "$($t --version | head -1)" || fail "$t missing"; done
command -v conda >/dev/null || [ -x "$HOME/miniforge3/bin/conda" ] && pass "conda present" || fail "conda missing"

echo "== CARLA"
CR=${CARLA_ROOT:-$HOME/av/carla}
[ -x "$CR/CarlaUE4.sh" ] && pass "CARLA at $CR" || fail "no CarlaUE4.sh in $CR"
pgrep -f CarlaUE4-Linux >/dev/null && warn "CARLA server currently running (pid $(pgrep -f CarlaUE4-Linux | head -1))" || pass "no CARLA server running"

echo "== Python env 'av'"
if [ -x "$HOME/miniforge3/envs/av/bin/python" ]; then
  "$HOME/miniforge3/envs/av/bin/python" - <<'EOF'
import importlib
try:
    import carla; print("  \033[32mPASS\033[0m  carla client import")
except Exception as e: print("  \033[31mFAIL\033[0m  carla import:", e)
try:
    import torch
    ok = torch.cuda.is_available() and "sm_120" in torch.cuda.get_arch_list()
    tag = "\033[32mPASS\033[0m" if ok else "\033[31mFAIL\033[0m"
    print(f"  {tag}  torch {torch.__version__}, cuda={torch.cuda.is_available()}, sm_120={'sm_120' in torch.cuda.get_arch_list()}")
except Exception as e: print("  \033[31mFAIL\033[0m  torch:", e)
EOF
else fail "env 'av' missing"; fi
