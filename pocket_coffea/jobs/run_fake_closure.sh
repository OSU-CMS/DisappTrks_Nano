#!/bin/bash
# Fake-track MC closure (SR-only method, AN truth definition): fake_tracks mode with DISAPPTRKS_FAKE_MC_CLOSURE=1 on the
# background-MC closure skims (mc_closure_skim) or the merged DY Z skims. Runs inside the container.
#   JOBS="<era>|<control>|<sample group>|<skim tag>,..."
#       control basic | zmumu | zee ; skim tag: v1 = mc_closure_skim/<group>_v1 ; dy50 = z_control_skim/<control>_dy50_v1_merged
#   SMOKE=1 -> iterative executor, 1 file per dataset; output tag smoke
# Same flags as the data SR-only runs (run_srfake.sh): dE/dx (2.0, 2.5), fiducial maps, PUPPI MET-no-mu.
source /srv/.bashrc >/dev/null 2>&1
export X509_USER_PROXY=${X509_USER_PROXY:-/uscms/home/$(id -un)/x509up_u$(id -u)}
cd /srv/pocket_coffea
TAG=${TAG:-fakeclosure_v1}; [ "$SMOKE" = 1 ] && TAG=fakeclosure_smoke
declare -A YEAR=([2022CD]=2022_preEE [2022EFG]=2022_postEE [2023C]=2023_preBPix [2023D]=2023_postBPix)
FAKE="DISAPPTRKS_ENABLE_FAKE_SIDEBAND_HISTOGRAMS=0 DISAPPTRKS_FAKE_TRACK_REQUIRE_DEDX_CUT=1 DISAPPTRKS_REQUIRE_FIDUCIAL_MAPS=1 DISAPPTRKS_DEDX_MAX_OVER_MEDIAN=2.0,2.5 DISAPPTRKS_FAKE_MC_CLOSURE=1"
MAP2023C=/srv/pocket_coffea/data/fiducial_maps/muon_fiducial_map_2023C_puppi_v1.json
IFS=, read -ra LIST <<< "${JOBS:?set JOBS}"
for j in "${LIST[@]}"; do
  IFS="|" read era control sample skim <<< "$j"
  mapenv=""; [ $era = 2023C ] && mapenv="DISAPPTRKS_MUON_FIDUCIAL_MAP_JSON=$MAP2023C"
  case $skim in
    dy50) json=analysis_output/${era}/z_control_skim/${control}_dy50_v1_merged/skimmed_dataset_definition.json ;;
    *)    json=analysis_output/${era}/mc_closure_skim/${sample}_${skim}/skimmed_dataset_definition.json ;;
  esac
  [ -f "$json" ] || { echo "MISSING $json"; continue; }
  out=analysis_output/${era}/fake_tracks/closure_${control}_${sample}_${skim}_${TAG}
  if [ -e "$out/output_all.coffea" ]; then echo "SKIP $out (exists)"; continue; fi
  if [ "$SMOKE" = 1 ]; then
    execopts="--executor iterative --limit-files 2"
  else
    nf=$(python -c "import json; print(sum(len(v['files']) for v in json.load(open('$json')).values()))")
    so=$(( nf / 20 )); [ $so -lt 20 ] && so=20; [ $so -gt 100 ] && so=100
    execopts="--executor dask@lpc --executor-custom-setup executors_lpc.py --custom-run-options run_options_lpc_dask.yaml --scaleout $so --queue workday"
  fi
  echo "=== START $era $control $sample $skim $(date)"
  env DISAPPTRKS_PUPPI_METNOMU=1 DISAPPTRKS_CATEGORY_MODE=fake_tracks DISAPPTRKS_FAKE_TRACK_CONTROL=$control $FAKE $mapenv \
      DISAPPTRKS_DATASET_JSON=$json DISAPPTRKS_DATASET_SAMPLE=$sample DISAPPTRKS_DATASET_YEAR=${YEAR[$era]} \
    python -m pocket_coffea.scripts.runner run --cfg config.py --outputdir $out $execopts > ${out//\//_}.log 2>&1
  rc=$?
  echo "=== END $era $control $sample exit=$rc $(date)"
  [ $rc = 0 ] && [ "$SMOKE" != 1 ] && python jobs/check_complete.py "$out" "$json"
done
echo "ALL_DONE_fake_closure"
