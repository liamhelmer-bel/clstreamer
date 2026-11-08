#!/usr/bin/env bash
# Run: bash scripts/grant-rocm-access.sh [username]
# Grants GPU device access, not general sudo privileges.
set -euo pipefail

rocm_user="${1:-openclaw}"
getent passwd "$rocm_user" >/dev/null || { echo "Unknown user: $rocm_user" >&2; exit 1; }
getent group render >/dev/null || { echo 'The render group is missing.' >&2; exit 1; }
rocm_devices=(/dev/kfd /dev/dri/renderD128)
for device in "${rocm_devices[@]}"; do
    [[ -c "$device" ]] || { echo "Missing device: $device" >&2; exit 1; }
done

if ! command -v setfacl >/dev/null 2>&1; then
    sudo apt-get install -y acl
fi

# Persistent group membership, picked up by new login sessions.
sudo usermod -aG render "$rocm_user"

# Immediate access for already-running sessions, including this Codex process.
# These ACLs last until the devices are recreated, typically at reboot.
sudo setfacl -m "u:${rocm_user}:rw" "${rocm_devices[@]}"

getfacl -p "${rocm_devices[@]}"
echo "GPU device access granted to $rocm_user. Existing sessions can use the ACLs now."
echo 'After a reboot, use a fresh login session to pick up render group membership.'
echo 'Verify with: /opt/rocm/bin/rocminfo'
