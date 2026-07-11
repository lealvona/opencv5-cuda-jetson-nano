# Durable deployment (systemd)

Make the live vision server start on boot, restart on failure, and stay LAN‑facing.

Three units:

| Unit | Type | Role |
|---|---|---|
| `jetson-vision-guard.service` | oneshot | pins max clocks; makes the INA3221 power monitor readable and the fan + GPU clock writable by the non‑root server (so the brownout governor works). Runs `jetson-vision-guard.sh`. |
| `jetson-dnn-worker.service` | service | the TensorRT DNN worker on `127.0.0.1:8781` |
| `jetson-live-server.service` | service | the OpenCV‑5 live server on `0.0.0.0:8800`, after the worker |

## Install

```bash
cd server/deploy
SRV=$HOME/dnn/server \
CVPY=$HOME/opencv5-venv/bin/python \
ENGINE=$HOME/dnn/resnet50_fp16.trt \
./install.sh
```

The `.service` files ship with `__USER__ / __SRV__ / __CVPY__ / __ENGINE__`
placeholders; `install.sh` substitutes them (no usernames or private paths are
committed). It enables all three units and starts them immediately.

Then browse to `http://<jetson-ip>:8800` from any machine on the LAN.

## Verify it survives a reboot

```bash
sudo reboot
# ~30s later:
systemctl is-active jetson-vision-guard jetson-dnn-worker jetson-live-server   # all: active
curl -s http://localhost:8800/api/stats                                        # src:"power", v_in_v:...
```
