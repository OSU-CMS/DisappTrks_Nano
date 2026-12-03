#!/bin/bash
# AN-figure jobs outside the lepton-background modes (job 7 of Matt's plan). Runs inside the container via launch.sh;
# same conventions as run_lepton_bkg.sh (skips existing outputs, SMOKE=1, completeness check after each job).
#
#   JOB=trigger_paths KIND=data|wjets  per-path MET-trigger efficiencies (DISAPPTRKS_TRIGGER_PATH_HISTOGRAMS)
#       data:  Muon data, any era          -> analysis_output/<era>/met_trigger_efficiency/data_paths_v1
#       wjets: W->lnu MC, 2022CD..2023D    -> analysis_output/<era>/met_trigger_efficiency/wjets_paths_v1
#   JOB=angular KIND=data|bkgmc|signal     angular variables in the basic selection without the angular cuts
#                                          (DISAPPTRKS_ANGULAR_HISTOGRAMS, fake_tracks basic control)
#       data:   JetMET data, any era       -> analysis_output/<era>/fake_tracks/basic_angular_v1
#       bkgmc:  2023D background MC reweighted to the era's pileup (ERAS within 2024,2025,2026)
#                                          -> analysis_output/2023D/fake_tracks/basic_angular_bkgmc_pu<era>_v2
#       signal: 2023D signal, ctau 100 cm, same reweighting
#                                          -> analysis_output/2023D/fake_tracks/basic_angular_signal_pu<era>_v2
#   ERAS=a,b (required), SMOKE=1 (1 file and 1 chunk per dataset, iterative, tag suffix _smoke), SCALEOUT_MAX=100
#   MC_INPUT=closure_skim (JOB=angular KIND=bkgmc only): read the 2023D background-MC closure skim (mc_closure_skim
#       mode, CLOSURE_SKIM_TAG=v1) instead of full NanoAOD. Same result -- the skim keeps every MET-triggered event and
#       basic_no_angular requires the MET trigger OR -- at about a quarter of the events. Takes each group's
#       analysis_output/2023D/mc_closure_skim/<group>_<tag>/skimmed_dataset_definition.json if it exists here, otherwise
#       the delivered copy under /store/group/lpcdisapptrks/disapptrks_output/2023D/mc_closure_skim/<group>_<tag>/,
#       and merges the 7 groups into analysis_output/2023D/mc_closure_skim/angular_merged_<tag>/. Same output path.
source /srv/.bashrc >/dev/null 2>&1
export X509_USER_PROXY=${X509_USER_PROXY:-/uscms/home/$(id -un)/x509up_u$(id -u)}
cd /srv/pocket_coffea
declare -A YEAR=([2022CD]=2022_preEE [2022EFG]=2022_postEE [2023C]=2023_preBPix [2023D]=2023_postBPix [2024]=2024 [2025]=2025 [2026]=2026)
COMMON="DISAPPTRKS_DEDX_MAX_OVER_MEDIAN=2.0,2.5 DISAPPTRKS_PUPPI_METNOMU=1"
BASIC="DISAPPTRKS_FAKE_TRACK_CONTROL=basic DISAPPTRKS_REQUIRE_FIDUCIAL_MAPS=1 DISAPPTRKS_ENABLE_FAKE_SIDEBAND_HISTOGRAMS=0 DISAPPTRKS_FAKE_TRACK_REQUIRE_DEDX_CUT=1"
SFX=""; [ "$SMOKE" = 1 ] && SFX=_smoke
CLOSURE_GROUPS="MC_Zto2Nu MC_TT MC_WtoLNu MC_QCD MC_SingleTop MC_Diboson MC_DYto2L"
closure_skim_json() {  # prints the merged 2023D closure-skim definition, or fails if a group is missing
  local tag=${CLOSURE_SKIM_TAG:-v1} g f
  local dir=analysis_output/2023D/mc_closure_skim/angular_merged_${tag} files=()
  local eos=root://cmseos.fnal.gov//store/group/lpcdisapptrks/disapptrks_output/2023D/mc_closure_skim
  mkdir -p "$dir"
  for g in $CLOSURE_GROUPS; do
    f=analysis_output/2023D/mc_closure_skim/${g}_${tag}/skimmed_dataset_definition.json
    if [ ! -f "$f" ]; then
      f=$dir/${g}_${tag}_skimmed_dataset_definition.json
      xrdcp -s -f "$eos/${g}_${tag}/skimmed_dataset_definition.json" "$f" ||
        { echo "MISSING closure skim definition for $g ($tag), locally and on EOS" >&2; rm -f "$f"; return 1; }
    fi
    files+=("$f")
  done
  python - "$dir/skimmed_dataset_definition.json" "${files[@]}" >&2 <<'EOP' || return 1
import json, sys
merged = {}
for f in sys.argv[2:]:
    for k, v in json.load(open(f)).items():
        assert k not in merged, f"{k} appears in two closure-skim groups"
        m = v["metadata"]
        assert str(m.get("isSkim")) in ("True", "true"), f"{k} in {f} is not a skimmed definition"
        assert m["year"] == "2023_postBPix", f"{k} in {f}: year {m['year']}"
        merged[k] = v
json.dump(merged, open(sys.argv[1], "w"), indent=1)
print(f"closure skim: {len(merged)} datasets, {sum(len(v['files']) for v in merged.values())} files -> {sys.argv[1]}")
EOP
  echo "$dir/skimmed_dataset_definition.json"
}
case "${MC_INPUT:-nano}" in
  nano) ;;
  closure_skim) [ "$JOB:$KIND" = angular:bkgmc ] || { echo "MC_INPUT=closure_skim is for JOB=angular KIND=bkgmc only"; exit 1; } ;;
  *) echo "MC_INPUT must be nano or closure_skim"; exit 1 ;;
esac
[ -n "$ERAS" ] || { echo "ERAS is required"; exit 1; }
for era in ${ERAS//,/ }; do
  sample=""; puenv=""
  case "$JOB:$KIND" in
    trigger_paths:data)  mode=met_trigger_efficiency; json=datasets/eos_${era}_Muon_OSUv2.json; sample=DATA_Muon; year=${YEAR[$era]}
                         out=analysis_output/${era}/met_trigger_efficiency/data_paths_v1; flags="DISAPPTRKS_TRIGGER_PATH_HISTOGRAMS=1" ;;
    trigger_paths:wjets) case $era in 2022CD|2022EFG|2023C|2023D) ;; *) echo "wjets: ERAS must be within 2022CD..2023D"; exit 1 ;; esac
                         mode=met_trigger_efficiency; json=datasets/eos_${era}_BkgMC_OSUv3.json; sample=MC_WtoLNu; year=${YEAR[$era]}
                         out=analysis_output/${era}/met_trigger_efficiency/wjets_paths_v1; flags="DISAPPTRKS_TRIGGER_PATH_HISTOGRAMS=1" ;;
    angular:data)        mode=fake_tracks; json=datasets/eos_${era}_JetMET_OSUv2.json; sample=DATA_JetMET; year=${YEAR[$era]}
                         out=analysis_output/${era}/fake_tracks/basic_angular_v1; flags="$BASIC DISAPPTRKS_ANGULAR_HISTOGRAMS=1" ;;
    angular:bkgmc|angular:signal)
                         case $era in 2024|2025|2026) ;; *) echo "$KIND: ERAS must be within 2024,2025,2026"; exit 1 ;; esac
                         mode=fake_tracks; year=2023_postBPix; puenv="DISAPPTRKS_PILEUP_TARGET_YEAR=$era"
                         flags="$BASIC DISAPPTRKS_ANGULAR_HISTOGRAMS=1"
                         if [ "$KIND" = bkgmc ] && [ "${MC_INPUT:-nano}" = closure_skim ]; then
                           json=$(closure_skim_json) || exit 1
                         elif [ "$KIND" = bkgmc ]; then json=datasets/eos_2023D_BkgMC_OSUv3.json   # all background samples
                         else json=datasets/eos_signal_ctau100_2023D_OSUv3.json; sample=SIGNAL_Chargino; fi
                         out=analysis_output/2023D/fake_tracks/basic_angular_${KIND}_pu${era}_v2 ;;
    *) echo "JOB=trigger_paths KIND=data|wjets, or JOB=angular KIND=data|bkgmc|signal"; exit 1 ;;
  esac
  out=${out}${SFX}
  [ -f "$json" ] || { echo "MISSING $json -- unpack the inputs bundle (see jobs/README.md)"; exit 1; }
  if [ -e "$out/output_all.coffea" ]; then echo "SKIP $out (exists)"; continue; fi
  if [ "$SMOKE" = 1 ]; then
    execopts="--executor iterative --limit-files 1 --limit-chunks 1"
  else
    nf=$(python -c "import json; print(sum(len(v['files']) for v in json.load(open('$json')).values()))")
    so=$(( nf / 4 )); [ $so -lt 30 ] && so=30; [ $so -gt ${SCALEOUT_MAX:-100} ] && so=${SCALEOUT_MAX:-100}
    execopts="--executor dask@lpc --executor-custom-setup executors_lpc.py --custom-run-options run_options_lpc_dask.yaml --scaleout $so --queue workday"
  fi
  sampleenv=""; [ -n "$sample" ] && sampleenv="DISAPPTRKS_DATASET_SAMPLE=$sample"
  mkdir -p "$(dirname "$out")"
  echo "=== START $era $JOB $KIND $out $(date)"
  env $COMMON DISAPPTRKS_CATEGORY_MODE=$mode $flags $puenv \
      DISAPPTRKS_DATASET_JSON=$json $sampleenv DISAPPTRKS_DATASET_YEAR=$year \
    python -m pocket_coffea.scripts.runner run --cfg config.py --outputdir $out $execopts > ${out//\//_}.log 2>&1
  rc=$?
  echo "=== END $era $JOB $KIND exit=$rc $(date)"
  # check_complete.py compares every dataset of the definition: restrict it to the selected sample
  chk=$json
  if [ -n "$sample" ]; then
    chk=$(mktemp --suffix=.json)
    python -c "import json; d=json.load(open('$json')); json.dump({k: v for k, v in d.items() if v['metadata']['sample'] == '$sample'}, open('$chk', 'w'))"
  fi
  [ $rc = 0 ] && python jobs/check_complete.py "$out" "$chk"
done
echo "ALL_DONE_an_figures_${JOB}_${KIND}"
