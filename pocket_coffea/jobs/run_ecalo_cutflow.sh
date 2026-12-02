#!/bin/bash
# E_calo systematic study + cutflow on the merged Z->mumu skims (fake_tracks, zmumu control), DISAPPTRKS_ECALO_STUDY=1
# and DISAPPTRKS_ECALO_CUTFLOW=1. Runs inside the container (via launch.sh). Generalized from Matt's
# claude_scratch/ecalo_cutflow/run_ecalo_cutflow.sh; same flags and tags.
#
#   JOBS="2023D|data,2023D|dy,..."   data = merged Muon Z skim (DATA_Muon); dy = merged DY50 MC Z skim (2022-2023 only)
#   SMOKE=1                          1 file, iterative executor, tag smoke
# Output: pocket_coffea/analysis_output/<era>/fake_tracks/zmumu_ecalocf_<data|dy>_${TAG:-v2}/ ; skipped if it exists.
# v2 (2026-12-02): E_calo study variant 3 (Run 2 probe definition) and a 4-bin layer axis; v1 outputs lack them.
# Skim definitions come from the inputs bundle (analysis_output/<era>/z_control_skim/*_merged/).
source /srv/.bashrc >/dev/null 2>&1
export X509_USER_PROXY=${X509_USER_PROXY:-/uscms/home/$(id -un)/x509up_u$(id -u)}
cd /srv/pocket_coffea
TAG=${TAG:-v2}; [ "$SMOKE" = 1 ] && TAG=smoke
declare -A YEAR=([2022CD]=2022_preEE [2022EFG]=2022_postEE [2023C]=2023_preBPix [2023D]=2023_postBPix [2024]=2024 [2025]=2025 [2026]=2026)
FAKE="DISAPPTRKS_ENABLE_FAKE_SIDEBAND_HISTOGRAMS=0 DISAPPTRKS_FAKE_TRACK_REQUIRE_DEDX_CUT=1 DISAPPTRKS_REQUIRE_FIDUCIAL_MAPS=1 DISAPPTRKS_DEDX_MAX_OVER_MEDIAN=2.0,2.5 DISAPPTRKS_ECALO_STUDY=1 DISAPPTRKS_ECALO_CUTFLOW=1"
MAP2023C=/srv/pocket_coffea/data/fiducial_maps/muon_fiducial_map_2023C_puppi_v1.json
IFS=, read -ra LIST <<< "${JOBS:?set JOBS}"
for j in "${LIST[@]}"; do
  IFS="|" read era kind <<< "$j"
  mapenv=""; [ $era = 2023C ] && mapenv="DISAPPTRKS_MUON_FIDUCIAL_MAP_JSON=$MAP2023C"
  if [ $kind = data ]; then
    json=analysis_output/${era}/z_control_skim/zmumu_v1_merged/skimmed_dataset_definition.json; sample=DATA_Muon
  else
    json=analysis_output/${era}/z_control_skim/zmumu_dy50_v1_merged/skimmed_dataset_definition.json; sample=MC_DYto2L
  fi
  [ -f "$json" ] || { echo "MISSING $json -- unpack the inputs bundle (see jobs/README.md)"; exit 1; }
  out=analysis_output/${era}/fake_tracks/zmumu_ecalocf_${kind}_${TAG}
  if [ -e "$out/output_all.coffea" ]; then echo "SKIP $out (exists)"; continue; fi
  if [ "$SMOKE" = 1 ]; then
    execopts="--executor iterative --limit-files 1"
  else
    nf=$(python -c "import json; print(sum(len(v['files']) for v in json.load(open('$json')).values()))")
    so=$(( nf / 4 )); [ $so -lt 30 ] && so=30; [ $so -gt 100 ] && so=100
    execopts="--executor dask@lpc --executor-custom-setup executors_lpc.py --custom-run-options run_options_lpc_dask.yaml --scaleout $so --queue workday"
  fi
  echo "=== START $era $kind $(date)"
  env DISAPPTRKS_PUPPI_METNOMU=1 DISAPPTRKS_CATEGORY_MODE=fake_tracks DISAPPTRKS_FAKE_TRACK_CONTROL=zmumu $FAKE $mapenv \
      DISAPPTRKS_DATASET_JSON=$json DISAPPTRKS_DATASET_SAMPLE=$sample DISAPPTRKS_DATASET_YEAR=${YEAR[$era]} \
    python -m pocket_coffea.scripts.runner run --cfg config.py --outputdir $out $execopts > ${out//\//_}.log 2>&1
  rc=$?
  echo "=== END $era $kind exit=$rc $(date)"
  [ $rc = 0 ] && python jobs/check_complete.py "$out" "$json"
done
echo "ALL_DONE_ecalocf"
