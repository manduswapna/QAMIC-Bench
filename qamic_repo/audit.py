"""Read-only verification of published summary evidence and committed source-file hashes."""
from __future__ import annotations
from pathlib import Path
import argparse, hashlib, json, math, sys

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def check(root):
    root=Path(root)
    errors=[]
    mf=json.loads((root/"configs/code_source_manifest.json").read_text(encoding="utf-8"))
    for item in mf:
        p=root/item["file"]
        if not p.is_file() or sha256(p)!=item["source_sha256"]:
            errors.append("Source missing or modified: "+str(p))
    for name,status in [("step27_report.json","COMPLETED"),("step28_report.json","COMPLETED"),("step29_report.json","COMPLETED"),("step30_report.json","COMPLETED_EVIDENCE_AUDIT"),("step31_report.json","COMPLETED_PLANNING_ONLY")]:
        p=root/"evidence/reports"/name
        if not p.exists():
            errors.append("Evidence report missing: "+name)
        else:
            r=json.loads(p.read_text(encoding="utf-8-sig"))
            if r.get("status")!=status:errors.append("Unexpected status: "+name)
    p=root/"evidence/reports/step29_report.json"
    if p.exists():
        r=json.loads(p.read_text(encoding="utf-8-sig"))
        if r.get("verified_development_runs")!=40 or r.get("paired_development_comparisons")!=12:
            errors.append("Step29 development totals differ from verified report")
        if r.get("frozen_original_test_records")!=2237:errors.append("Step29 held-out count mismatch")
        by={v["language"]:v for v in r.get("per_language_test_metrics",[])}
        for language,n,f1 in [("en",1103,0.6505623316964992),("ta",1134,0.8310740354535975)]:
            if language not in by or by[language].get("eligible_n")!=n or not math.isclose(by[language].get("macro_f1",-1),f1,abs_tol=1e-11):
                errors.append("Published frozen metric mismatch: "+language)
    return errors

def main(argv=None):
    parser=argparse.ArgumentParser(description="Read-only source and aggregate-evidence verification")
    parser.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args(argv)
    errors=check(args.repo)
    if errors:
        print("AUDIT FAILED ("+str(len(errors))+")")
        for e in errors:print(" -",e)
        return 1
    print("AUDIT PASSED: packaged source hashes and published aggregate metrics match.")
    print("This does NOT rerun experiments or independently validate original source datasets.")
    return 0
if __name__=="__main__":sys.exit(main())
