# Running DisappTrks_Nano production jobs from another LPC account

Written for a contributor (and their Claude Code session) who runs jobs on Matt's behalf so that more condor slots
are used: each LPC user has their own condor priority. Outputs go to the group EOS area, where Matt picks them up.
The job list and who runs what are in Matt's plan (`disappearing_tracks/preapproval_job_handoff_plan.md` in the group
repo `test-osu-analysis`); only run jobs assigned to you there, so nothing runs twice.

## Rules

- **Grid proxy and Kerberos are yours to make.** A Claude session must never run `voms-proxy-init` or handle a
  passphrase; it checks the proxy (`voms-proxy-info --exists --valid 1:00`, proxy at `/uscms/home/$USER/x509up_u$(id -u)`)
  and asks you to renew it. Jobs need it for the whole run (EOS reads, condor workers).
- **EOS only through the redirector** (`root://cmseos.fnal.gov/`), never `/eos/uscms/...` paths (LPC policy).
- Do not change the code, flags or output tags: the outputs must be identical in definition to Matt's.
  If something fails, stop and report the log rather than patching it.
- Long runs inside **tmux**, on one login node. Write down the node name (`hostname`): tmux sessions are per node
  and the `cmslpc-el9` alias is load-balanced.
- Start containers **at least 120 s apart**. Simultaneous starts corrupt the shared `.env` editable install; a dask
  scheduler port clash makes a job die within seconds (rerun it).
- Never `rm` with a glob outside directories you created; never overwrite anything on EOS (the scripts refuse).

## One-time setup

1. Working area on an el9 node (group layout):
   `/uscms_data/d3/$USER/AnalysisWorkstation/NanoProd_CMSSW_15/CMSSW_15_0_10/src/DisappTrks_Nano`
   (`git clone git@github.com:OSU-CMS/DisappTrks_Nano.git`, `git checkout MattDev`, then the commit Matt names in the
   plan). CMSSW itself is not needed for these jobs.
2. `./setup_lpc.sh` at the checkout root (creates the container `.env` and `.bashrc`).
3. Inputs that git does not track (dataset definitions, fiducial maps, ISR / MET-trigger / hit-drop inputs, merged
   Z-skim definitions), from the checkout root:
   ```bash
   xrdcp root://cmseos.fnal.gov//store/group/lpcdisapptrks/disapptrks_output/inputs/inputs_20261202.tar.gz .
   tar -xzf inputs_20261202.tar.gz && sha256sum -c <(tail -n +4 MANIFEST.txt) | grep -v ': OK$'   # no output = all OK
   ```
4. Smoke test each job type you will run (1 file, iterative, local, a few minutes):
   ```bash
   ENVSPEC="CHAIN=tau MODES=tau_mu_pveto ERAS=2024 SMOKE=1" LOG=smoke_tau bash pocket_coffea/jobs/launch.sh run_lepton_bkg.sh
   ENVSPEC="JOBS=2023D|data SMOKE=1" LOG=smoke_ecalocf bash pocket_coffea/jobs/launch.sh run_ecalo_cutflow.sh
   ```
   Each must end with `exit=0`. The completeness line then says `MISMATCH` / `INCOMPLETE` -- expected for a one-file
   smoke test. Delete the smoke output directories afterwards (`*_smoke`, `zmumu_ecalocf_*_smoke`; they are yours).

## Running

Inside tmux (`tmux new -s <descriptive-name>`), e.g. the tau backgrounds for 2024-2026:
```bash
ENVSPEC="CHAIN=tau ERAS=2024,2025,2026" LOG=tau_2024_2026 bash pocket_coffea/jobs/launch.sh run_lepton_bkg.sh
```
| Script | Variables | Output |
|---|---|---|
| `run_lepton_bkg.sh` | `CHAIN=electron\|muon\|tau`, optional `MODES=`, `ERAS=` (comma lists), `W3=1` (only if assigned), `AN_HISTS=1`, `TAG_SUFFIX=` (as the plan says) | `analysis_output/<era>/<mode>_dedx_wp_2.0_2.5_puppi_jetid_v1/` (`_w3_v1` with W3=1) |
| `run_ecalo_cutflow.sh` | `JOBS="<era>\|data,<era>\|dy,..."` | `analysis_output/<era>/fake_tracks/zmumu_ecalocf_<data\|dy>_v2/` |
| `run_mc_closure_skim.sh` | `JOBS="<era>\|<sample group>,..."` (eras 2022CD, 2022EFG, 2023C, 2023D; groups MC_Zto2Nu, MC_TT, MC_WtoLNu, MC_QCD, MC_SingleTop, MC_Diboson, MC_DYto2L) | skimmed ROOT files on EOS `skims/<era>/mc_closure_v1/<group>/`; bookkeeping `analysis_output/<era>/mc_closure_skim/<group>_v1/` (deliver it: the skim definition is the important file) |
| `run_an_figures.sh` | `JOB=trigger_paths KIND=data\|wjets` or `JOB=angular KIND=data\|bkgmc\|signal`, `ERAS=` (required) | `analysis_output/<era>/met_trigger_efficiency/<data\|wjets>_paths_v1/`, `analysis_output/<era>/fake_tracks/basic_angular_v1/` (data), `analysis_output/2023D/fake_tracks/basic_angular_<bkgmc\|signal>_pu<era>_v2/`; `MC_INPUT=closure_skim` runs bkgmc on the 2023D closure skim |

Paths are under `pocket_coffea/`. Chain logs: `pocket_coffea/jobs/logs/<LOG>.log` (`=== START/END ... exit=` lines);
per-job PocketCoffea log: `pocket_coffea/analysis_output_<era>_..._<name>.log`. Jobs whose output already exists are
skipped, so a chain can simply be relaunched after an interruption (e.g. a node reboot). Full-NanoAOD lepton jobs take
several hours each; the cutflow jobs ~30 min each once workers run. Check progress with
`tmux capture-pane -t <name> -p | tail` and `condor_q $USER -totals` (all schedds).

After each job ends with `exit=0`, the chain runs `jobs/check_complete.py`, which writes `COMPLETENESS.txt`
(events processed vs the dataset definition).

## Delivering outputs

On the host (not in the container), from the checkout root, for each finished output:
```bash
bash pocket_coffea/jobs/push_output.sh analysis_output/2024/tau_mu_pveto_dedx_wp_2.0_2.5_puppi_jetid_v1
```
It copies `output_all.coffea`, the configs, logs, `COMPLETENESS.txt` and a `DELIVERED.txt` (who, when, node, commit)
to `/store/group/lpcdisapptrks/disapptrks_output/<same relative path>/`. It refuses incomplete outputs and existing
destinations. Matt pulls from there into his own `analysis_output` and does all extraction himself.

## When to stop and ask Matt

A job ending with `exit` other than 0 twice, `INCOMPLETE` in `COMPLETENESS.txt`, a missing input file, a held condor
job, or any need to change code, flags or tags.
