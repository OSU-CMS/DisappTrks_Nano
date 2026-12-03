#!/bin/bash
# Deliver one finished output directory to the group EOS area, mirroring its analysis_output path:
#   pocket_coffea/analysis_output/<era>/[...]/<name>/  ->  /store/group/lpcdisapptrks/disapptrks_output/<era>/[...]/<name>/
# Runs on the LPC host (not in the container). Needs a valid grid proxy and write access to the lpcdisapptrks area.
# Refuses if the output is incomplete (COMPLETENESS.txt from check_complete.py) or already exists on EOS.
#
# usage: bash pocket_coffea/jobs/push_output.sh analysis_output/2024/tau_mu_pveto_dedx_wp_2.0_2.5_puppi_jetid_v1
set -eo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT/pocket_coffea"
OUT=${1:?usage: push_output.sh analysis_output/<era>/<name>}
OUT=${OUT%/}
export X509_USER_PROXY=${X509_USER_PROXY:-/uscms/home/$USER/x509up_u$(id -u)}
[ -f "$OUT/output_all.coffea" ] || { echo "no $OUT/output_all.coffea"; exit 1; }
grep -qx COMPLETE "$OUT/COMPLETENESS.txt" 2>/dev/null || { echo "$OUT not marked COMPLETE (run jobs/check_complete.py)"; exit 1; }
REL=${OUT#analysis_output/}
DEST=/store/group/lpcdisapptrks/disapptrks_output/$REL
if eos root://cmseos.fnal.gov ls "$DEST/output_all.coffea" >/dev/null 2>&1; then
  echo "$DEST already exists on EOS -- not overwriting"; exit 1
fi
{ echo "delivered_by: $USER"; echo "delivered_at: $(date -Is)"; echo "node: $(hostname)";
  echo "commit: $(git -C "$ROOT" rev-parse HEAD)"; echo "source: $ROOT/pocket_coffea/$OUT"; cat "$OUT/COMPLETENESS.txt"; } > "$OUT/DELIVERED.txt"
eos root://cmseos.fnal.gov mkdir -p "$DEST"
LOG=${OUT//\//_}.log
for f in output_all.coffea skimmed_dataset_definition.json config.json parameters_dump.yaml logfile.log COMPLETENESS.txt DELIVERED.txt; do
  [ -f "$OUT/$f" ] && xrdcp -s "$OUT/$f" "root://cmseos.fnal.gov/$DEST/$f"
done
[ -f "$LOG" ] && xrdcp -s "$LOG" "root://cmseos.fnal.gov/$DEST/job.log"
eos root://cmseos.fnal.gov ls -l "$DEST"
echo "DELIVERED $DEST"
