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
  r=$(glxinfo -B 2>/dev/null | grep 'OpenGL renderer' | cut -d: -f2-)
  [[ "$r" == *NVIDIA* ]] && pass "$r" || fail "renderer is '$r' (want NVIDIA)"
else warn "glxinfo missing (sudo apt install mesa-utils)"; fi

echo "== Vulkan devices"
if command -v vulkaninfo >/dev/null; then
  v=$(vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|deviceType' | paste - - | sed 's/  */ /g')
  echo "$v" | sed 's/^/        /'
  echo "$v" | grep -q 'DISCRETE_GPU.*NVIDIA\|NVIDIA.*DISCRETE_GPU' && pass "NVIDIA discrete GPU visible to Vulkan" || fail "no NVIDIA discrete Vulkan device"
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
