#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV_DIR="${VENV_DIR:-${APP_DIR}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "${APP_DIR}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Error: ${PYTHON_BIN} not found in PATH" >&2
  exit 1
fi

if [ ! -d "${VENV_DIR}" ]; then
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .

if [ ! -f "${APP_DIR}/.env" ] && [ -f "${APP_DIR}/.env.example" ]; then
  cp "${APP_DIR}/.env.example" "${APP_DIR}/.env"
  chmod 600 "${APP_DIR}/.env"
fi

coflow --help >/dev/null
python -m unittest discover -s tests -p "test_*.py" -v

if [ "${1:-}" = "--install-systemd" ]; then
  if [ "$(id -u)" -ne 0 ]; then
    echo "Run with sudo for --install-systemd" >&2
    exit 1
  fi
  sed "s|/opt/coflow|${APP_DIR}|g" deploy/coflow.service > /etc/systemd/system/coflow.service
  systemctl daemon-reload
  systemctl enable coflow.service
  echo "Installed /etc/systemd/system/coflow.service"
fi

echo "CoFlow deployment ready in ${APP_DIR}"
