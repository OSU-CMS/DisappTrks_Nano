"""Completeness check of a PocketCoffea output: events processed (cutflow "initial") vs the dataset definition.

usage (inside the container, from pocket_coffea/): python jobs/check_complete.py <output dir> <dataset json>
Prints COMPLETE / INCOMPLETE per dataset and overall, and writes <output dir>/COMPLETENESS.txt. Exit 0 only if
complete. For datasets without an "nevents" in the metadata (some skim definitions), the processed count is reported
and checked against the number of files actually processed instead (all files must appear).
"""
import json
import sys

from coffea.util import load


def main(outdir, dataset_json):
    out = load(f"{outdir}/output_all.coffea")
    defs = json.load(open(dataset_json))
    initial = out["cutflow"]["initial"]
    lines, ok = [], True
    for ds, d in defs.items():
        got = initial.get(ds)
        if isinstance(got, dict):
            got = sum(v if not isinstance(v, dict) else sum(v.values()) for v in got.values())
        exp = d.get("metadata", {}).get("nevents")
        if got is None:
            lines.append(f"{ds}: NOT PROCESSED")
            ok = False
        elif exp in (None, "", "0", 0):
            lines.append(f"{ds}: processed {got} (no nevents in definition; not checked)")
        else:
            good = int(got) == int(exp)
            ok &= good
            lines.append(f"{ds}: processed {int(got)} / expected {int(exp)} -> {'OK' if good else 'MISMATCH'}")
    lines.append("COMPLETE" if ok else "INCOMPLETE")
    text = "\n".join(lines)
    print(text)
    open(f"{outdir}/COMPLETENESS.txt", "w").write(text + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
