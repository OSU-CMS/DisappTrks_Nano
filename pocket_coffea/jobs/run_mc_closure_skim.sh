#!/bin/bash
# Background-MC closure skim (category mode mc_closure_skim): events passing the MET trigger OR, IsoMu24, Ele32 or the
# year's mu+tau cross trigger (W->lnu: MET trigger OR only), with unused collections dropped. Input for the fake-track
# and lepton-background MC closure tests. Runs inside the container (via launch.sh).
#
#   JOBS="<era>|<sample group>,..."   eras 2022CD 2022EFG 2023C 2023D; groups MC_Zto2Nu MC_TT MC_WtoLNu MC_QCD
#                                     MC_SingleTop MC_Diboson MC_DYto2L (one runner job per era and group)
#   SMOKE=1                           first file of each dataset in the group, iterative executor, tag smoke
# Skimmed ROOT files -> root://cmseos.fnal.gov//store/group/lpcdisapptrks/disapptrks_output/skims/<era>/mc_closure_${TAG}/<group>/
# Bookkeeping (skimmed_dataset_definition.json, output_all.coffea) -> analysis_output/<era>/mc_closure_skim/<group>_${TAG}/
# Skipped if the bookkeeping already exists; refuses to write into an existing EOS directory.
source /srv/.bashrc >/dev/null 2>&1
export X509_USER_PROXY=${X509_USER_PROXY:-/uscms/home/$(id -un)/x509up_u$(id -u)}
cd /srv/pocket_coffea
TAG=${TAG:-v1}; [ "$SMOKE" = 1 ] && TAG=smoke_$(id -un)
declare -A YEAR=([2022CD]=2022_preEE [2022EFG]=2022_postEE [2023C]=2023_preBPix [2023D]=2023_postBPix)
EOSB=root://cmseos.fnal.gov//store/group/lpcdisapptrks/disapptrks_output/skims
IFS=, read -ra LIST <<< "${JOBS:?set JOBS}"
for j in "${LIST[@]}"; do
  IFS="|" read era sample <<< "$j"
  [ -n "${YEAR[$era]}" ] || { echo "unknown era $era"; exit 1; }
  json=datasets/eos_${era}_BkgMC_OSUv3.json
  [ -f "$json" ] || { echo "MISSING $json"; exit 1; }
  out=analysis_output/${era}/mc_closure_skim/${sample}_${TAG}
  dest=$EOSB/${era}/mc_closure_${TAG}/${sample}
  if [ -e "$out/skimmed_dataset_definition.json" ]; then
    # Finished before the per-group check (5f0ef98) and still marked INCOMPLETE: recheck against this group's
    # datasets only, without reprocessing.
    if [ "$SMOKE" != 1 ] && [ -f "$out/output_all.coffea" ] && ! grep -qx COMPLETE "$out/COMPLETENESS.txt" 2>/dev/null; then
      echo "RECHECK $out"
      python -c "import json; d = json.load(open('$json')); json.dump({k: v for k, v in d.items() if v['metadata']['sample'] == '$sample'}, open('$out/group_definition.json', 'w'), indent=1)"
      python jobs/check_complete.py "$out" "$out/group_definition.json"
    else
      echo "SKIP $out (exists)"
    fi
    continue
  fi
  if xrdfs root://cmseos.fnal.gov ls "${dest#root://cmseos.fnal.gov/}" >/dev/null 2>&1; then
    echo "REFUSE: $dest already exists on EOS (a previous attempt?) -- ask Matt before removing it"; continue
  fi
  mkdir -p "$out"
  if [ "$SMOKE" = 1 ]; then
    python - <<PY
import json, uproot
d = json.load(open('$json'))
d = {k: v for k, v in d.items() if v['metadata']['sample'] == '$sample'}
for v in d.values():
    v['files'] = v['files'][:1]
    v['metadata']['nevents'] = str(uproot.open(v['files'][0])['Events'].num_entries)
json.dump(d, open('$out/input_definition.json', 'w'), indent=1)
PY
    json=$out/input_definition.json
    execopts="--executor iterative"
  else
    nf=$(python -c "import json; print(sum(len(v['files']) for v in json.load(open('$json')).values() if v['metadata']['sample'] == '$sample'))")
    so=$(( nf / 4 )); [ $so -lt 30 ] && so=30; [ $so -gt 150 ] && so=150
    execopts="--executor dask@lpc --executor-custom-setup executors_lpc.py --custom-run-options run_options_lpc_mc_closure_skim.yaml --scaleout $so --queue workday"
  fi
  echo "=== START $era $sample -> $dest $(date)"
  env DISAPPTRKS_PUPPI_METNOMU=1 DISAPPTRKS_CATEGORY_MODE=mc_closure_skim DISAPPTRKS_SKIM_OUTPUT=$dest \
      DISAPPTRKS_DATASET_JSON=$json DISAPPTRKS_DATASET_SAMPLE=$sample DISAPPTRKS_DATASET_YEAR=${YEAR[$era]} \
    python -m pocket_coffea.scripts.runner run --cfg config.py --outputdir $out $execopts > ${out//\//_}.log 2>&1
  rc=$?
  echo "=== END $era $sample exit=$rc $(date)"
  if [ $rc = 0 ]; then
    # Completeness against this group's datasets only (the full BkgMC list holds all 7 groups).
    python -c "import json; d = json.load(open('$json')); json.dump({k: v for k, v in d.items() if v['metadata']['sample'] == '$sample'}, open('$out/group_definition.json', 'w'), indent=1)"
    python jobs/check_complete.py "$out" "$out/group_definition.json"
  fi
done
echo "ALL_DONE_mc_closure_skim"
