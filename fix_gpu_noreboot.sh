#!/usr/bin/env bash
# No-reboot NVIDIA loader for kernel 7.0.0-34 under Secure Boot.
# Strategy: the freshly-built (unsigned) nvidia.ko at /usr/src/nvidia-595.84/
# was rejected by Secure Boot. This script generates a Machine Owner Key,
# signs all 5 modules with it, adds the key to the .secondary_trusted_keys
# keyring AT RUNTIME (no reboot, no MokManager) -- possible because this
# kernel has CONFIG_SECONDARY_TRUSTED_KEYRING=y and does NOT set
# SECONDARY_TRUSTED_KEYRING_SIGNED_BY_BUILTIN -- then installs + modprobes.
#
# Run with:  sudo bash fix_gpu_noreboot.sh
set -uo pipefail

KVER=$(uname -r)
KSRC=/lib/modules/$KVER/build
NVDIR=/usr/src/nvidia-595.84
KEYDIR=/root/nvidia-live-mok
SIG_HASH=sha512   # matches CONFIG_MODULE_SIG_SHA512=y
MODS="nvidia nvidia-uvm nvidia-modeset nvidia-drm nvidia-peermem"

log() { printf '\n[%s] %s\n' "$(date +%T)" "$*"; }

log "[1/7] install keyutils + openssl (no reboot)"
apt-get update -qq && apt-get install -y -qq keyutils openssl >/dev/null
command -v keyctl >/dev/null || { echo "FAIL: keyctl not installed"; exit 1; }

log "[2/7] generate MOK keypair"
mkdir -p "$KEYDIR"
if [ ! -f "$KEYDIR/MOK.der" ] || [ ! -f "$KEYDIR/MOK.priv" ]; then
  openssl req -new -x509 -newkey rsa:4096 -keyout "$KEYDIR/MOK.priv" \
    -out "$KEYDIR/MOK.der" -nodes -days 3650 \
    -subj "/CN=Live NVIDIA Module Signing $(date +%F)/" 2>/dev/null
  echo "  created $KEYDIR/MOK.{priv,der}"
else
  echo "  reusing existing keypair in $KEYDIR"
fi

log "[3/7] sign all 5 nvidia modules with the MOK"
SIGNFILE="$KSRC/scripts/sign-file"
[ -x "$SIGNFILE" ] || { echo "FAIL: sign-file not found at $SIGNFILE"; exit 1; }
for m in $MODS; do
  ko="$NVDIR/$m.ko"
  [ -f "$ko" ] || { echo "FAIL: $ko missing -- run the make build first"; exit 1; }
  "$SIGNFILE" "$SIG_HASH" "$KEYDIR/MOK.priv" "$KEYDIR/MOK.der" "$ko" 2>/dev/null
  sig=$(modinfo -F sig "$ko" 2>/dev/null)
  [ -n "$sig" ] && echo "  signed $m.ko" || echo "  WARN: $m.ko sig empty"
done

log "[4/7] add key to .secondary_trusted_keys (RUNTIME, no reboot) -- the critical step"
# %:secondary is the kernel's secondary trusted keyring; module-sig verification trusts it.
ADDOUT=$(cat "$KEYDIR/MOK.der" | keyctl padd asymmetric "nvidia_live_mok" %:secondary 2>&1) || true
echo "  keyctl padd output: $ADDOUT"
# verify the key actually landed
KEYLIST=$(keyctl show %:secondary 2>&1)
echo "$KEYLIST" | grep -q "nvidia_live_mok\|asymmetric" || {
  echo "FAIL: key was NOT accepted into %:secondary -- runtime enrollment is blocked on this kernel."
  echo "  Signed modules + key are saved in $KEYDIR for a future 'mokutil --import' (needs a reboot)."
  echo "  Aborting before modprobe."
  exit 2
}
echo "  OK -- key is in the secondary trusted keyring."

log "[5/7] install signed modules into /lib/modules (updates/ takes priority) + depmod"
DEST="/lib/modules/$KVER/updates/nvidia-live"
mkdir -p "$DEST"
cp "$NVDIR"/*.ko "$DEST/"
depmod -a "$KVER" 2>/dev/null || depmod "$KVER"
echo "  installed signed modules to $DEST"

log "[6/7] modprobe"
modprobe -r nvidia_peermem nvidia_drm nvidia_modeset nvidia_uvm nvidia 2>/dev/null || true
modprobe nvidia && modprobe nvidia_uvm && modprobe nvidia_modeset && modprobe nvidia_drm 2>&1 || {
  echo "FAIL: modprobe nvidia failed even after signing+enrollment. dmesg tail:"
  dmesg | grep -i nvidia | tail -10
  exit 3
}
lsmod | grep -q '^nvidia ' && echo "  nvidia module loaded" || { echo "FAIL: nvidia not in lsmod"; exit 3; }

log "[7/7] nvidia-smi"
nvidia-smi | head -20
echo
echo "=== DONE: if a GPU table printed above, the GPU is live with NO reboot. ==="
