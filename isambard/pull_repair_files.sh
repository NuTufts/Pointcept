#!/bin/bash
# Pull replacement copies of corrupted MC h5 files from Isambard back to
# Tufts. RUNS AT TUFTS (Tufts is behind a VPN; ssh must originate here).
#
#   ./pull_repair_files.sh [broken_isambard_list] [dest_dir]
#
# Defaults:
#   list  lartpc/filelists/h5_integrity_broken_isambard.txt
#   dest  data_repair/from_isambard/<YYYYmmdd>/   (quarantine, NOT the
#         production tree -- installation is a separate, explicit step,
#         see install_repair_files.sh)
#
# Context (STATUS_AND_HANDOFF.md section 3c): the 2026-08-19 in-place label
# completion left 5 files truncated/heap-corrupted. Isambard holds the
# pre-completion bytes inside the merged squashfs image, whose entries are
# the same files under a `/data/inter_NNNN/...` prefix.
#
# NOTE ON PROVENANCE: these copies predate the label completion -- they
# carry the ORIGINAL schema (no `label_completed`, original `hasmatch`).
# Harmless for Sonata SSL (the loss never reads labels); if schema-uniform
# labels are wanted later, re-run the slicer for these files instead.
#
# ISAMBARD SSH: short-lived (~12 h) clifton certificate. If ssh fails with
# "kex_exchange_identification: Connection closed", run `./clifton auth`
# (repo root, interactive browser OIDC -- human only) and retry.

set -euo pipefail

ISAMBARD=${ISAMBARD_SSH:-u6jo.aip2.isambard}
REPO=${LOCAL_REPO:-/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept}
# Merged image holding the pre-completion dataset, and the remote scratch
# dir the extracted files are staged into before rsync.
SQSH=${ISAMBARD_SQSH:-/projects/u6jo/datasets/combined_pretrain-sonata-v7-extbnb-larmatch.sqsh}
REMOTE_STAGE=${REMOTE_STAGE:-/projects/u6jo/scratch/repair_pull}
CONTAINER_REMOTE=${CONTAINER_REMOTE:-/projects/u6jo/containers/pointcept_cuml.sif}

LIST=${1:-${REPO}/lartpc/filelists/h5_integrity_broken_isambard.txt}
DEST=${2:-${REPO}/data_repair/from_isambard/$(date +%Y%m%d)}

[ -s "$LIST" ] || { echo "empty or missing list: $LIST" >&2; exit 1; }
N=$(grep -c . "$LIST")
echo "[pull] $N files listed in $(basename "$LIST")"
echo "[pull] remote image: $SQSH"
echo "[pull] dest:         $DEST"

echo "[pull] checking ssh to ${ISAMBARD} ..."
ssh -o BatchMode=yes -o ConnectTimeout=15 "$ISAMBARD" true 2>/dev/null || {
    echo "ssh to ${ISAMBARD} failed -- renew the certificate:" >&2
    echo "    cd ${REPO} && ./clifton auth" >&2
    exit 2
}

# Paths inside the squashfs image = list paths minus the leading /data/.
# Build the extract list remotely so quoting stays simple.
sed 's|^/data/||' "$LIST" > /tmp/repair_inside_paths.$$
trap 'rm -f /tmp/repair_inside_paths.$$' EXIT
scp -q /tmp/repair_inside_paths.$$ "${ISAMBARD}:${REMOTE_STAGE}.paths" 2>/dev/null || {
    ssh "$ISAMBARD" "mkdir -p $(dirname "$REMOTE_STAGE")"
    scp -q /tmp/repair_inside_paths.$$ "${ISAMBARD}:${REMOTE_STAGE}.paths"
}

echo "[pull] extracting on Isambard (mount image read-only, copy out) ..."
ssh "$ISAMBARD" bash -s <<REMOTE
set -euo pipefail
SQSH="$SQSH"; STAGE="$REMOTE_STAGE"; PATHS="${REMOTE_STAGE}.paths"
SIF="$CONTAINER_REMOTE"
rm -rf "\$STAGE"; mkdir -p "\$STAGE"

copy_out () {   # \$1 = mount root
    local root="\$1" n=0
    while read -r rel; do
        [ -n "\$rel" ] || continue
        if [ -f "\$root/\$rel" ]; then
            mkdir -p "\$STAGE/\$(dirname "\$rel")"
            cp -p "\$root/\$rel" "\$STAGE/\$rel"
            n=\$((n+1))
        else
            echo "  MISSING IN IMAGE: \$rel" >&2
        fi
    done < "\$PATHS"
    echo "  copied \$n file(s)"
}

if command -v squashfuse >/dev/null 2>&1; then
    echo "  using squashfuse"
    MNT=\$(mktemp -d)
    squashfuse "\$SQSH" "\$MNT"
    trap 'fusermount -u "\$MNT" 2>/dev/null || umount "\$MNT" 2>/dev/null; rmdir "\$MNT"' EXIT
    copy_out "\$MNT"
elif [ -f "\$SIF" ] && command -v apptainer >/dev/null 2>&1; then
    # Apptainer ships squashfuse_ll internally (isambard/README.md)
    echo "  using apptainer image-src bind"
    apptainer exec --bind "\$SQSH":/data:image-src=/,ro \\
        --bind "\$STAGE":/stage --bind "\$PATHS":/paths.txt "\$SIF" \\
        bash -c 'while read -r rel; do [ -n "\$rel" ] || continue;
                 if [ -f "/data/\$rel" ]; then mkdir -p "/stage/\$(dirname "\$rel")";
                 cp -p "/data/\$rel" "/stage/\$rel"; else
                 echo "  MISSING IN IMAGE: \$rel" >&2; fi; done < /paths.txt'
elif command -v unsquashfs.static >/dev/null 2>&1 || command -v unsquashfs >/dev/null 2>&1; then
    UNSQ=\$(command -v unsquashfs.static || command -v unsquashfs)
    echo "  using \$UNSQ"
    \$UNSQ -f -d "\$STAGE" -e \$(tr '\n' ' ' < "\$PATHS") "\$SQSH" >/dev/null
else
    echo "no extraction tool on Isambard (squashfuse / apptainer+sif / unsquashfs)" >&2
    exit 3
fi
echo "[remote] staged files:"
find "\$STAGE" -name '*.h5' -printf '  %s  %p\n' | sort
REMOTE

echo "[pull] rsyncing to ${DEST} ..."
mkdir -p "$DEST"
rsync -av --info=progress2 "${ISAMBARD}:${REMOTE_STAGE}/" "${DEST}/"

echo "[pull] verifying pulled files open with h5py ..."
CONTAINER=${CONTAINER:-/cluster/tufts/wongjiradlabnu/larbys/containers/pointcept_cuml.sif}
find "$DEST" -name '*.h5' > "${DEST}/.pulled_list.txt"
apptainer exec --bind /cluster:/cluster "$CONTAINER" python3 \
    "${REPO}/lartpc/filelists/check_h5_integrity.py" \
    --list "${DEST}/.pulled_list.txt" --out-prefix "${DEST}/verify" --workers 4

echo
echo "[pull] done. Pulled files are in:"
echo "    $DEST"
echo "Review ${DEST}/verify_report.txt (broken must be 0), then install with:"
echo "    ./install_repair_files.sh $DEST"
