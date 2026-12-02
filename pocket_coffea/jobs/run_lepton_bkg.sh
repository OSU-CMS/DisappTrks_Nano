#!/bin/bash
# Lepton-background inputs at the final dE/dx working point (max/median, NL4/NL5) = (2.0, 2.5), all data eras.
# Runs inside the container (via launch.sh). Generalized from Matt's claude_scratch/dedx_scan/run_lepton_dedx_wp*.sh;
# same environment flags and output tags, so outputs are interchangeable with Matt's.
#
#   CHAIN=electron|muon|tau      required
#   MODES=a,b                    optional subset of the chain's modes (default: all)
#   ERAS=2024,2025               optional subset (default: 2022CD 2022EFG 2023C 2023D 2024 2025 2026)
#   W3=1                         electron_pveto / muon_pveto also fill the W3 lepton-veto-SF counts, tag ..._w3_v1
#   SMOKE=1                      1 file, iterative executor, tag suffix _smoke (check a new setup first)
#   SCALEOUT_MAX=100             cap on dask workers
#   AN_HISTS=1                   also fill the opt-in AN-figure histograms: P_veto KS (*_pveto,
#                                DISAPPTRKS_PVETO_KS_HISTOGRAMS) and scaled-down MET (electron/tau pmiss_poffline,
#                                DISAPPTRKS_SCALED_MET_HISTOGRAMS); every other histogram is unchanged
#   TAG_SUFFIX=_anhists          appended to every output tag: use it to rerun periods whose output already exists
# Output: pocket_coffea/analysis_output/<era>/<mode>_<tag>/ ; skipped if output_all.coffea exists.
# Modes: electron: electron_pveto, electron_pmiss_poffline (EGamma); muon: muon_pveto, muon_pmiss_poffline (Muon);
#        tau: tau_mu_pveto (Muon), tau_ele_pveto (EGamma), tau_pmiss_poffline (Muon).
# tau_trigger_probability has no dE/dx cut and is not rerun (its _dedx_puppi_jetid_v1 output is reused).
source /srv/.bashrc >/dev/null 2>&1
export X509_USER_PROXY=${X509_USER_PROXY:-/uscms/home/$(id -un)/x509up_u$(id -u)}
cd /srv/pocket_coffea
WP=2.0,2.5
TAG=dedx_wp_2.0_2.5_puppi_jetid_v1
TAGW3=dedx_wp_2.0_2.5_puppi_jetid_w3_v1
[ "$SMOKE" = 1 ] && TAG=${TAG}_smoke && TAGW3=${TAGW3}_smoke
declare -A YEAR=([2022CD]=2022_preEE [2022EFG]=2022_postEE [2023C]=2023_preBPix [2023D]=2023_postBPix [2024]=2024 [2025]=2025 [2026]=2026)
FID="DISAPPTRKS_REQUIRE_FIDUCIAL_MAPS=1"
PVETO="DISAPPTRKS_ENABLE_PVETO_DIAGNOSTICS=0 $FID"
if [ "$W3" = 1 ]; then PV_TAG=$TAGW3; PV_ENV="$PVETO DISAPPTRKS_W3_VETO_SF_DATA=1"; else PV_TAG=$TAG; PV_ENV=$PVETO; fi
case "$CHAIN" in  # outdir-name|mode|PD|tag|extra env
  electron) JOBS=("electron_pveto|EGamma|$PV_TAG|$PV_ENV" "electron_pmiss_poffline|EGamma|$TAG|") ;;
  muon) JOBS=("muon_pveto|Muon|$PV_TAG|$PV_ENV" "muon_pmiss_poffline|Muon|$TAG|") ;;
  tau) JOBS=("tau_mu_pveto|Muon|$TAG|$PVETO" "tau_ele_pveto|EGamma|$TAG|$PVETO" "tau_pmiss_poffline|Muon|$TAG|") ;;
  *) echo "CHAIN must be electron|muon|tau"; exit 1 ;;
esac
ERA_LIST=${ERAS:-2022CD,2022EFG,2023C,2023D,2024,2025,2026}
for j in "${JOBS[@]}"; do
  IFS="|" read mode pd tag extra <<< "$j"
  if [ -n "$MODES" ] && [[ ",$MODES," != *",$mode,"* ]]; then continue; fi
  tag=${tag}${TAG_SUFFIX}
  anenv=""
  if [ "$AN_HISTS" = 1 ]; then
    case $mode in
      *_pveto) anenv="DISAPPTRKS_PVETO_KS_HISTOGRAMS=1" ;;
      electron_pmiss_poffline|tau_pmiss_poffline) anenv="DISAPPTRKS_SCALED_MET_HISTOGRAMS=1" ;;
    esac
  fi
  for era in ${ERA_LIST//,/ }; do
    mapenv=""
    [ $era = 2023C ] && mapenv="DISAPPTRKS_MUON_FIDUCIAL_MAP_JSON=/srv/pocket_coffea/data/fiducial_maps/muon_fiducial_map_2023C_puppi_v1.json"
    json=datasets/eos_${era}_${pd}_OSUv2.json
    out=analysis_output/${era}/${mode}_${tag}
    [ -f "$json" ] || { echo "MISSING $json -- unpack the inputs bundle (see jobs/README.md)"; exit 1; }
    if [ -e "$out/output_all.coffea" ]; then echo "SKIP $out (exists)"; continue; fi
    if [ "$SMOKE" = 1 ]; then
      execopts="--executor iterative --limit-files 1"
    else
      nf=$(python -c "import json; print(sum(len(v['files']) for v in json.load(open('$json')).values()))")
      so=$(( nf / 4 )); [ $so -lt 30 ] && so=30; [ $so -gt ${SCALEOUT_MAX:-100} ] && so=${SCALEOUT_MAX:-100}
      execopts="--executor dask@lpc --executor-custom-setup executors_lpc.py --custom-run-options run_options_lpc_dask.yaml --scaleout $so --queue workday"
    fi
    echo "=== START $era $mode $tag $(date)"
    env DISAPPTRKS_DEDX_MAX_OVER_MEDIAN=$WP DISAPPTRKS_PUPPI_METNOMU=1 DISAPPTRKS_CATEGORY_MODE=$mode $extra $anenv $mapenv \
        DISAPPTRKS_DATASET_JSON=$json DISAPPTRKS_DATASET_SAMPLE=DATA_${pd} DISAPPTRKS_DATASET_YEAR=${YEAR[$era]} \
      python -m pocket_coffea.scripts.runner run --cfg config.py --outputdir $out $execopts > ${out//\//_}.log 2>&1
    rc=$?
    echo "=== END $era $mode exit=$rc $(date)"
    [ $rc = 0 ] && python jobs/check_complete.py "$out" "$json"
  done
done
echo "ALL_DONE_lepton_$CHAIN"
