#!/usr/bin/env bash
# Idempotent development-environment setup for the dlapplication distributed
# deep-learning framework. Safe to re-run: every step converges to the same state.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DLPLATFORM_DIR="${DLPLATFORM_DIR:-$HOME/dlplatform-dev}"
DLPLATFORM_REPO="https://github.com/lasalr/dlplatform.git"

echo "==> Installing system packages (RabbitMQ message broker)"
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -qq
sudo apt-get install -y --no-install-recommends rabbitmq-server

echo "==> Installing Python dependencies"
PIP=(python3 -m pip install --break-system-packages)
"${PIP[@]}" numpy pika Pillow six scikit-learn pytest
# CPU-only PyTorch build; the framework selects CPU vs GPU tensors at runtime.
"${PIP[@]}" torch torchvision --index-url https://download.pytorch.org/whl/cpu

echo "==> Fetching the DLplatform core package"
if [ -d "$DLPLATFORM_DIR/.git" ]; then
  git -C "$DLPLATFORM_DIR" fetch --depth 1 origin HEAD
  git -C "$DLPLATFORM_DIR" reset --hard FETCH_HEAD
else
  rm -rf "$DLPLATFORM_DIR"
  git clone --depth 1 "$DLPLATFORM_REPO" "$DLPLATFORM_DIR"
fi

# Upstream bug present in every published DLplatform fork: Learner.isAlive() references
# an undefined `self_stop` instead of `self._stop`, which raises NameError and crashes
# every worker's main loop. Patch it so experiments can run end-to-end.
LEARNER_PY="$DLPLATFORM_DIR/DLplatform/learning/learner.py"
if grep -q "return not self_stop" "$LEARNER_PY"; then
  sed -i 's/return not self_stop/return not self._stop/' "$LEARNER_PY"
  echo "    patched DLplatform Learner.isAlive typo (self_stop -> self._stop)"
fi

echo "==> Installing DLplatform as an editable package"
"${PIP[@]}" -e "$DLPLATFORM_DIR"

echo "==> Making the dlapplication packages (environments, dlutils) importable"
SITE="$(python3 -c 'import site; print(site.getusersitepackages())')"
mkdir -p "$SITE"
echo "$REPO_ROOT" > "$SITE/dlapplication.pth"

echo "==> Setup complete. Start RabbitMQ with .cursor/start.sh before running experiments."
