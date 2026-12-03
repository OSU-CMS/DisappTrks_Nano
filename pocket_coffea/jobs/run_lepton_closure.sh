#!/bin/bash
# Lepton-background MC closure (Run 2 relaxed selection, DISAPPTRKS_LEPTON_MC_CLOSURE=1) on background MC. Runs inside
# the container (via launch.sh). Same dE/dx WP, PUPPI MET-no-mu and fiducial maps as the data lepton jobs
# (run_lepton_bkg.sh), plus the MC missing-hits (hit-drop) correction, as in the Run 2 closure.
#   JOBS="<era>|<mode>|<sample group>,..."
#     P_veto (DY):   muon_pveto electron_pveto tau_mu_pveto tau_ele_pveto              with MC_DYto2L
#     N_ctrl etc.:   muon_pmiss_poffline electron_pmiss_poffline tau_pmiss_poffline tau_trigger_probability  with MC_TT
#     observed:      search_region                                                     with MC_TT
#   INPUT=skim (default): analysis_output/<era>/mc_closure_skim/<group>_v1/skimmed_dataset_definition.json
#   INPUT=nano: datasets/eos_<era>_BkgMC_OSUv3.json (full NanoAOD)
#   SMOKE=1 -> iterative executor, 1 file, 1 chunk, tag smoke (forces INPUT=nano: no skim needed)
source /srv/.bashrc >/dev/null 2>&1
export X509_USER_PROXY=${X509_USER_PROXY:-/uscms/home/$(id -un)/x509up_u$(id -u)}
cd /srv/pocket_coffea
TAG=${TAG:-lepclosure_v1}; INPUT=${INPUT:-skim}
[ "$SMOKE" = 1 ] && { TAG=lepclosure_smoke; INPUT=nano; }
declare -A YEAR=([2022CD]=2022_preEE [2022EFG]=2022_postEE [2023C]=2023_preBPix [2023D]=2023_postBPix)
COMMON="DISAPPTRKS_DEDX_MAX_OVER_MEDIAN=2.0,2.5 DISAPPTRKS_PUPPI_METNOMU=1 DISAPPTRKS_REQUIRE_FIDUCIAL_MAPS=1 DISAPPTRKS_LEPTON_MC_CLOSURE=1 DISAPPTRKS_MISSING_HITS_CORRECTION=1"
IFS=, read -ra LIST <<< "${JOBS:?set JOBS}"
for j in "${LIST[@]}"; do
  IFS="|" read era mode sample <<< "$j"
  mapenv=""; [ $era = 2023C ] && mapenv="DISAPPTRKS_MUON_FIDUCIAL_MAP_JSON=/srv/pocket_coffea/data/fiducial_maps/muon_fiducial_map_2023C_puppi_v1.json"
  extra=""; case $mode in *_pveto) extra="DISAPPTRKS_ENABLE_PVETO_DIAGNOSTICS=0" ;; esac
  if [ "$INPUT" = nano ]; then json=datasets/eos_${era}_BkgMC_OSUv3.json
  else json=analysis_output/${era}/mc_closure_skim/${sample}_v1/skimmed_dataset_definition.json; fi
  [ -f "$json" ] || { echo "MISSING $json"; continue; }
  out=analysis_output/${era}/lepton_closure/${mode}_${sample}_${TAG}
  if [ -e "$out/output_all.coffea" ]; then echo "SKIP $out (exists)"; continue; fi
  if [ "$SMOKE" = 1 ]; then
    execopts="--executor iterative --limit-files 1 --limit-chunks 1"
  else
    nf=$(python -c "import json; print(sum(len(v['files']) for v in json.load(open('$json')).values() if v['metadata']['sample'] == '$sample'))")
    so=$(( nf / 10 )); [ $so -lt 20 ] && so=20; [ $so -gt 100 ] && so=100
    execopts="--executor dask@lpc --executor-custom-setup executors_lpc.py --custom-run-options run_options_lpc_dask.yaml --scaleout $so --queue workday"
  fi
  echo "=== START $era $mode $sample $(date)"
  env $COMMON DISAPPTRKS_CATEGORY_MODE=$mode $extra $mapenv \
      DISAPPTRKS_DATASET_JSON=$json DISAPPTRKS_DATASET_SAMPLE=$sample DISAPPTRKS_DATASET_YEAR=${YEAR[$era]} \
    python -m pocket_coffea.scripts.runner run --cfg config.py --outputdir $out $execopts > ${out//\//_}.log 2>&1
  rc=$?
  echo "=== END $era $mode $sample exit=$rc $(date)"
  [ $rc = 0 ] && [ "$SMOKE" != 1 ] && python jobs/check_complete.py "$out" "$json"
done
echo "ALL_DONE_lepton_closure"
