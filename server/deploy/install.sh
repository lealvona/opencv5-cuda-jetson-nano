#!/usr/bin/env bash
# ============================================================================
#  Install the durable systemd units for the Jetson live vision server, so it
#  starts on boot, restarts on failure, and re-applies power-sensor/fan/clock
#  access every boot. LAN-facing on :8800.
#
#  Usage (from this directory):
#     SRV=$HOME/dnn/server \
#     CVPY=$HOME/venv/bin/python \
#     ENGINE=$HOME/resnet50_fp16.trt \
#     ./install.sh
# ============================================================================
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"

SRV="${SRV:-$HOME/dnn/server}"                        # dir holding live_server.py + dnn_worker.py
CVPY="${CVPY:-$HOME/venv/bin/python}"                 # Python with OpenCV 5 (cv2)
ENGINE="${ENGINE:-$HOME/resnet50_fp16.trt}"           # classification engine
DET_ENGINE="${DET_ENGINE:-$HOME/dnn/yolov5n_fp16.trt}" # detection engine (optional; skipped if absent)
RUNAS="${SUDO_USER:-$USER}"                           # service user (a normal user, not root)

echo "[install] user=$RUNAS srv=$SRV cvpy=$CVPY engine=$ENGINE"
sudo install -m0755 "$here/jetson-vision-guard.sh" /usr/local/sbin/jetson-vision-guard.sh

for u in jetson-vision-guard jetson-dnn-worker jetson-live-server; do
  sed -e "s|__USER__|$RUNAS|g" -e "s|__SRV__|$SRV|g" \
      -e "s|__CVPY__|$CVPY|g" -e "s|__ENGINE__|$ENGINE|g" -e "s|__DET_ENGINE__|$DET_ENGINE|g" \
      "$here/$u.service" | sudo tee "/etc/systemd/system/$u.service" >/dev/null
done

sudo systemctl daemon-reload
sudo systemctl enable --now jetson-vision-guard jetson-dnn-worker jetson-live-server
sleep 3
systemctl is-active jetson-vision-guard jetson-dnn-worker jetson-live-server || true
echo "[install] done — open  http://$(hostname -I | awk '{print $1}'):8800  (or http://$(hostname).local:8800)"
