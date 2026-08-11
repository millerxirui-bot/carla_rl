#!/usr/bin/env bash
# One-time provisioning for the CARLA 0.9.16 RL environment.
# Installs uv (no sudo), creates a venv on system Python 3.12, installs
# Python deps, and pulls the CARLA docker image.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

CARLA_TAG="carlasim/carla:0.9.16"

echo "==> [1/4] Installing uv (to ~/.local/bin, no sudo)"
if command -v uv >/dev/null 2>&1; then
  echo "    uv already installed: $(uv --version)"
else
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  hash -r
  echo "    installed: $(uv --version)"
fi

echo "==> [2/4] Creating venv from system Python 3.12"
# uv venv uses the system python3.12 (no pip needed on the host).
uv venv --python 3.12 .venv

echo "==> [3/4] Installing Python dependencies"
uv pip install --python .venv/bin/python -r requirements.txt

echo "==> [4/4] Pulling CARLA docker image: $CARLA_TAG"
# Use plain docker if the user is in the docker group, else fall back to sudo.
if docker ps >/dev/null 2>&1; then
  docker pull "$CARLA_TAG"
else
  echo "    (docker needs sudo — your password may be prompted)"
  sudo docker pull "$CARLA_TAG"
fi

cat <<'EOF'

================================================================
  Setup complete.
----------------------------------------------------------------
  One-time only: add yourself to the docker group so the server
  starts without sudo, then RE-LOGIN (close & reopen this shell
  / VSCode) for it to take effect:

      sudo usermod -aG docker $USER

  (Until you re-login, run_server.sh will keep using sudo.)
================================================================

Next steps:
  1. bash run_server.sh        # start the CARLA server (GPU)
  2. uv run --python .venv/bin/python python smoke_test.py   # verify
EOF
