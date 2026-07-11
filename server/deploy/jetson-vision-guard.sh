#!/bin/sh
# Prepare a Jetson Nano for the live vision server, on every boot:
#   * pin max clocks (jetson_clocks)
#   * make the onboard INA3221 power monitor READABLE by a non-root server,
#     so it can run its closed-loop brownout governor (5V rail voltage + power)
#   * make the PWM fan and GPU devfreq WRITABLE, so the server can drive the fan
#     and power-limit the GPU clock during heavy (DNN) work.
# Idempotent; safe if any node is absent. Installed to /usr/local/sbin/ and run
# by jetson-vision-guard.service (oneshot) at boot.
/usr/bin/jetson_clocks 2>/dev/null || true

# INA3221 (rail voltage / current / power) — device 0x40 on an i2c bus
for d in /sys/bus/i2c/devices/*-0040/iio:device0 \
         /sys/devices/*/*.i2c/i2c-*/*-0040/iio:device0; do
  [ -e "$d/in_voltage0_input" ] && \
    chmod a+r "$d"/in_voltage*_input "$d"/in_power*_input "$d"/in_current*_input 2>/dev/null || true
done

# PWM fan
[ -e /sys/devices/pwm-fan/target_pwm ] && chmod a+w /sys/devices/pwm-fan/target_pwm 2>/dev/null || true

# GPU devfreq (clock power-limiting)
for f in /sys/devices/gpu.0/devfreq/*.gpu/min_freq /sys/devices/gpu.0/devfreq/*.gpu/max_freq; do
  [ -e "$f" ] && chmod a+w "$f" 2>/dev/null || true
done
exit 0
