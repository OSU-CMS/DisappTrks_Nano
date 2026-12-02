#!/bin/bash
# Run one job script from pocket_coffea/jobs/ inside the PocketCoffea LPC container (the non-interactive ./shell
# recipe). Works for any user: the checkout is found from this file's location, the proxy from $USER / id -u.
#
# Usage, on an el9 LPC login node, inside tmux, from anywhere:
#   ENVSPEC="CHAIN=tau ERAS=2024" LOG=tau_2024 bash <checkout>/pocket_coffea/jobs/launch.sh run_lepton_bkg.sh
# ENVSPEC: space-separated VAR=value pairs passed into the container (no spaces inside a value).
# Chain log: pocket_coffea/jobs/logs/$LOG.log (default: the script name).
# Start two containers at least 120 s apart: simultaneous starts corrupt the shared .env editable install.
set -eo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
RUN=${1:?usage: launch.sh <script in pocket_coffea/jobs/>}
[ -f "pocket_coffea/jobs/$RUN" ] || { echo "no pocket_coffea/jobs/$RUN"; exit 1; }
[ -f .bashrc ] || { echo "run ./setup_lpc.sh in $ROOT first"; exit 1; }
mkdir -p pocket_coffea/jobs/logs
export COFFEA_IMAGE_FULL=$(realpath /cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest)
export APPTAINER_BINDPATH=/uscmst1b_scratch,/cvmfs,/cvmfs/grid.cern.ch/etc/grid-security:/etc/grid-security,/etc/condor/config.d/01_cmslpc_interactive,/usr/local/bin/cmslpc-local-conf.py:/usr/local/bin/cmslpc-local-conf.py.orig,.cmslpc-local-conf:/usr/local/bin/cmslpc-local-conf.py
echo "launch $RUN on $(hostname) at $(date) by $USER, commit $(git rev-parse --short HEAD), ENVSPEC='${ENVSPEC:-}'" \
  | tee -a "pocket_coffea/jobs/logs/${LOG:-${RUN%.sh}}.log"
env ${ENVSPEC:-} HOST_NODE=$(hostname) APPTAINER_SHELL=$(which bash) \
  apptainer exec -B "$ROOT":/srv -B "/uscms/home/$USER" --pwd /srv "$COFFEA_IMAGE_FULL" \
  /bin/bash "/srv/pocket_coffea/jobs/$RUN" 2>&1 | tee -a "pocket_coffea/jobs/logs/${LOG:-${RUN%.sh}}.log"
