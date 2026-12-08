# QAMIC-Bench Step 22: Complete CPU-only annotation-weight diagnostics
# Reconstructs the SAME Step 18/19 estimator without fitting any model.
# Only the original-training-derived Step 13 manifests and matched annotation
# sample IDs are used. The original Uli test split is never loaded.
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import os, json, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("QAMIC_ROOT", r"E:\QAMIC_Bench_Full_Research"))
S13 = ROOT / "outputs" / "step13_weak_label_feasibility"
S14 = ROOT / "outputs" / "step14_multilingual_gpu_readiness"
S18 = ROOT / "outputs" / "step18_quality_weighting_ablation"
S19 = ROOT / "outputs" / "step19_multiseed_weighting"
S20 = ROOT / "outputs" / "step20_multiseed_statistics"
OUT = ROOT / "outputs" / "step22_question_specific_reliability"
S21 = ROOT / "outputs" / "step21_quality_weight_diagnostics"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

PRI = 0.65
PRIOR_STRENGTH = 20.0
MIN_WEIGHT, MAX_WEIGHT = 0.35, 0.95
LANGUAGES = ("en", "ta")
TASK = "q2"
REPORT = OUT / "step22_report.json"

def insist(ok, reason):
    if not bool(ok):
        raise RuntimeError("Step 22 stopped: " + reason)

def digest(path):
    h = hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def json_load(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))

def csv_out(df, name):
    location=OUT/name
    df.to_csv(location,index=False,encoding="utf-8")
    print(f"Saved: {location} ({len(df)} rows)")

paths={
 "strict_train": S13/"CANDIDATE_strict_internal_train.csv",
 "weak_train": S13/"CANDIDATE_weak_train_only.csv",
 "annotations": ROOT/"data"/"processed"/"qamic_individual_annotations.csv",
 "step14": S14/"step14_report.json",
 "step19": S19/"step19_report.json",
 "step20": S20/"step20_report.json"
}
for name,p in paths.items():
    insist(p.is_file(), f"Missing required file {name}: {p}")

r14=json_load(paths["step14"])
r19=json_load(paths["step19"])
r20=json_load(paths["step20"])
insist(r19.get("status")=="COMPLETED" and r19.get("completed_runs")==30,
       "Step 19 has not completed 30 training runs.")
insist(r20.get("status")=="COMPLETED" and r20.get("runs_audited")==30,
       "Step 20 statistical analysis is incomplete.")
insist(r19.get("source_test_accessed") is False and r20.get("original_uli_test_accessed") is False,
       "Previous protocol's test access statement fails.")
for key in ("strict_train","weak_train"):
    expected=r14["input_sha256"].get(paths[key].name)
    insist(digest(paths[key])==expected,f"{key} changed after Step 14.")
    insist(digest(paths[key])==r19.get("input_hashes",{}).get(key),
           f"{key} SHA-256 differs from Step 19.")
insist(digest(paths["annotations"])==r19.get("input_hashes",{}).get("annotations"),
       "Individual annotations have changed since Step 19.")
insist(r20.get("source_protocol_sha256")==r19.get("protocol_sha256"),
       "Step 19 and Step 20 protocols do not match.")

strict=pd.read_csv(paths["strict_train"],dtype=str,keep_default_na=False,encoding="utf-8-sig")
weak=pd.read_csv(paths["weak_train"],dtype=str,keep_default_na=False,encoding="utf-8-sig")
need={"sample_id","source_split","language","question","binary_votes","diagnostic_target","normalized_text_sha256"}
for name,frame in (("strict",strict),("weak",weak)):
    insist(need.issubset(frame.columns),f"{name} missing {need-set(frame.columns)}")
    insist(frame.sample_id.is_unique,f"{name} has duplicate sample IDs")
    insist(frame.source_split.eq("train").all(),f"{name} contains non-training source split")
    insist(frame.diagnostic_target.isin(["0","1"]).all(),f"{name} has invalid labels")
insist(set(strict.sample_id).isdisjoint(weak.sample_id),"Strict and weak train IDs overlap")
insist(pd.to_numeric(strict.binary_votes).ge(2).all(),"Strict train includes single votes")
insist(pd.to_numeric(weak.binary_votes).eq(1).all(),"Weak train includes multiple votes")

# Read only sample-matched annotations; never access the original Uli test manifest
# or any annotations belonging to development/test IDs for reliability estimation.
raw=pd.read_csv(paths["annotations"],dtype=str,keep_default_na=False,
                encoding="utf-8-sig",low_memory=False)
required_a={"sample_id","annotator_id","binary_label","source"}
insist(required_a.issubset(raw.columns),
       "Annotation schema changed: missing "+str(required_a-set(raw.columns)))
whitelist=set(strict.sample_id)|set(weak.sample_id)
a=raw[(raw.source.str.upper()=="ULI") & raw.sample_id.isin(whitelist)].copy()
a["label_num"]=pd.to_numeric(a.binary_label,errors="coerce")
a=a[a.label_num.isin([0,1])].copy()
a["label_num"]=a.label_num.astype(int)
insist(not a.duplicated(["sample_id","annotator_id"]).any(),
       "Repeated annotator IDs found within one training sample")
strict_ids=set(strict.sample_id)
weak_ids=set(weak.sample_id)
a_train=a[a.sample_id.isin(strict_ids)].copy()
a_weak=a[a.sample_id.isin(weak_ids)].copy()
insist(set(a_weak.sample_id)==weak_ids,"Some weak training IDs have no valid votes")
insist(a_weak.groupby("sample_id").size().eq(1).all(),
       "Weak training samples must have exactly one binary vote")
insist(set(a_train.sample_id)==strict_ids,"Some strict samples have no valid annotation")


# Validate prior stage: ensure that the baseline numbers being contrasted are
# from a frozen completed Step 21 audit rather than restated expectations.
step21_path=S21/"step21_report.json"
insist(step21_path.is_file(),f"Missing {step21_path}")
old=json_load(step21_path)
insist(old.get("status")=="COMPLETED","Step 21 is not complete")
insist(old.get("recomputed_step18_weights_match_cache") is True,
       "Prior estimator weight-cache replay did not pass")
insist(old.get("original_uli_test_manifest_accessed") is False,
       "Step 21 does not report safe split handling")
for key in ("strict_train","weak_train","annotations"):
    insist(old["input_sha256"][key]==digest(paths[key]),
           f"Step 21 input differs: {key}")
previous={r["language"]:r for r in old["diagnostic_summary"]}

# Annotator votes on strict train: leave-one-out majority, but specifically
# grouped by (language, question, annotator), never across question identities.
manifest=pd.concat([strict[["sample_id","language","question"]],
                    weak[["sample_id","language","question"]]],ignore_index=True)
insist(manifest.sample_id.is_unique,"Duplicated sample ID in train manifest")
# Annotation metadata may be encoded differently from the *locked* Step 13
# task names (e.g. `2` versus `q2`). Preserve a mismatch audit, but do not
# treat a textual metadata mismatch as an identity or split failure.
# The Step 13 training manifest is authoritative for task attribution;
# exact sample_id matching and source-train hash checks remain mandatory.
metadata_audit={"checked_columns":[],"mismatch_counts":{},"annotation_values":{}}
if {"language", "question"}.issubset(a.columns):
    check=a[["sample_id","language","question"]].merge(
        manifest,on="sample_id",how="left",validate="many_to_one",
        suffixes=("_annotation","_manifest"))
    insist(check["language_manifest"].notna().all() and
           check["question_manifest"].notna().all(),
           "Some training annotation IDs are not in the locked training manifest")
    for field in ("language","question"):
        observed=check[f"{field}_annotation"].fillna("").astype(str).str.strip().str.lower()
        expected=check[f"{field}_manifest"].fillna("").astype(str).str.strip().str.lower()
        # Harmonize common spellings only for the diagnostic comparison.
        if field=="question":
            observed=observed.str.replace(r"^(?:question[ _-]*|q[ _-]*)([123])$",r"q\1",regex=True)
            observed=observed.replace({"1":"q1","2":"q2","3":"q3"})
        else:
            observed=observed.replace({"english":"en","hindi":"hi","tamil":"ta"})
        mismatched=(observed.ne("") & observed.ne(expected))
        metadata_audit["checked_columns"].append(field)
        metadata_audit["mismatch_counts"][field]=int(mismatched.sum())
        metadata_audit["annotation_values"][field]=a[field].value_counts().head(20).to_dict()
        if mismatched.any():
            print(f"NOTICE: {int(mismatched.sum())} metadata mismatches in {field}; using locked Step 13 manifest task metadata.")
    (OUT/"step22_source_metadata_audit.json").write_text(
        json.dumps(metadata_audit,indent=2,ensure_ascii=False),encoding="utf-8")
# The manifest controls the grouping, never an unchecked raw metadata string.
a=a.drop(columns=["language","question"],errors="ignore")
a=a.merge(manifest,on="sample_id",how="left",validate="many_to_one")
insist(a["language"].notna().all() and a["question"].notna().all(),
       "Annotation records unmatched to train manifest")
strict_votes=a[a.sample_id.isin(strict_ids)].copy()
n_votes=strict_votes.groupby("sample_id").label_num.agg(total="sum",count="size")
strict_votes=strict_votes.join(n_votes,on="sample_id")
strict_votes["other_count"]=strict_votes["count"]-1
strict_votes["other_pos"]=strict_votes["total"]-strict_votes["label_num"]
strict_votes["other_majority"]=np.where(
    2*strict_votes.other_pos>strict_votes.other_count,1.0,
    np.where(2*strict_votes.other_pos<strict_votes.other_count,0.0,np.nan))
# Tied leave-one-out decisions are excluded rather than treated as agreement.
usable=strict_votes[strict_votes.other_majority.notna()].copy()
usable["agrees"]=(usable.label_num==usable.other_majority).astype(int)

def estimate(keys):
    # Each strict sample is counted once per annotator.
    unique_votes=(usable.groupby(keys+["sample_id"],as_index=False)
                  .agg(agrees=("agrees","max")))
    support=(unique_votes.groupby(keys,as_index=False)
             .agg(agreements=("agrees","sum"),support=("agrees","size")))
    support["reliability"]=(support.agreements+PRI*PRIOR_STRENGTH)/(support.support+PRIOR_STRENGTH)
    return support

pooled=estimate(["annotator_id"])
specific=estimate(["language","question","annotator_id"])
insist(pooled.annotator_id.is_unique,"Duplicate pooled annotators")
insist(not specific.duplicated(["language","question","annotator_id"]).any(),
       "Duplicate task-specific annotators")

# Reproduce existing Step 21 adaptive policy independently.
weak_votes=a[a.sample_id.isin(weak_ids)][["sample_id","language","question","annotator_id","label_num"]].copy()
insist(weak_votes.sample_id.is_unique,"Weak samples must have one annotator")
def attach_estimates(frame, estimates, keys, name):
    m=frame.merge(estimates[keys+["reliability","support"]],
                  on=keys,how="left",validate="many_to_one")
    m=m.rename(columns={"reliability":f"{name}_raw_reliability",
                        "support":f"{name}_support"})
    m[f"{name}_fallback"]=m[f"{name}_support"].isna()
    m[f"{name}_support"]=m[f"{name}_support"].fillna(0).astype(int)
    m[f"{name}_raw_reliability"]=m[f"{name}_raw_reliability"].fillna(PRI)
    m[f"{name}_clipped_weight"]=m[f"{name}_raw_reliability"].clip(MIN_WEIGHT,MAX_WEIGHT)
    return m

w=attach_estimates(weak_votes,pooled,["annotator_id"],"pooled")
w=attach_estimates(w,specific,["language","question","annotator_id"],"qspec")
insist(len(w)==len(weak),"Not all weak samples mapped to weights")
for lang in LANGUAGES:
    x=w[(w.language==lang)&(w.question==TASK)]
    insist(len(x)==len(weak[(weak.language==lang)&(weak.question==TASK)]),
           f"Q2 manifest mismatch for {lang}")
    # Historical Step21 report is a strong regression check.
    prev=previous[lang]
    insist(np.isclose(x.pooled_clipped_weight.mean(),prev["mean_adaptive_weight"],atol=1e-12),
           f"Original scheme replay mismatch for {lang}")
    insist(int((x.pooled_clipped_weight==MAX_WEIGHT).sum())==prev["upper_cap_equal_rows"],
           f"Original scheme ceiling replay mismatch for {lang}")

# Sensitivity ONLY: no chosen training setting, no comparisons to dev/test scores.
# Alternative caps here are diagnostics, not optimized or recommended hyperparameters.
SENSITIVITY_CAPS=(0.90,0.95,0.975,1.0)
rows=[]
for lang in LANGUAGES:
    z=w[(w.language==lang)&(w.question==TASK)].copy()
    for scheme in ("pooled","qspec"):
        score=z[f"{scheme}_raw_reliability"].to_numpy(float)
        support=z[f"{scheme}_support"].to_numpy(int)
        fallback=z[f"{scheme}_fallback"].to_numpy(bool)
        for cap in SENSITIVITY_CAPS:
            clipped=np.clip(score,MIN_WEIGHT,cap)
            rows.append({
                "language":lang,"question":TASK,"scheme":scheme,
                "diagnostic_cap":cap,"weak_examples":len(z),
                "annotators":int(z.annotator_id.nunique()),
                "fallback_examples":int(fallback.sum()),
                "fallback_fraction":float(fallback.mean()),
                "support_ge_5_fraction":float((support>=5).mean()),
                "support_ge_20_fraction":float((support>=20).mean()),
                "median_support":float(np.median(support)),
                "mean_raw_reliability":float(score.mean()),
                "mean_weight":float(clipped.mean()),
                "sd_weight":float(clipped.std(ddof=1)),
                "min_weight":float(clipped.min()),
                "max_weight":float(clipped.max()),
                "distinct_weights_6dp":int(len(np.unique(np.round(clipped,6)))),
                "at_cap_count":int(np.sum(np.isclose(clipped,cap,atol=1e-12))),
                "at_cap_fraction":float(np.mean(np.isclose(clipped,cap,atol=1e-12))),
                "less_than_0_5_fraction":float(np.mean(clipped<0.5)),
            })
summary=pd.DataFrame(rows)
summary.to_csv(OUT/"step22_question_specific_coverage_and_cap_sensitivity.csv",index=False)

# Agreement evidence and disagreement frequency are directly observable only
# within strict training groups. They are not accuracy against adjudicated truth.
annotator_rows=[]
for lang in LANGUAGES:
    target=specific[(specific.language==lang)&(specific.question==TASK)].copy()
    for _,r in target.iterrows():
        name=str(r.annotator_id)
        annotator_rows.append({
          "language":lang,"question":TASK,
          "annotator_sha256_prefix":hashlib.sha256(name.encode()).hexdigest()[:16],
          "strict_support":int(r.support),"agreements":int(r.agreements),
          "observed_agreement":float(r.agreements/r.support),
          "shrunk_agreement":float(r.reliability),
          "clipped_at_0_95":float(np.clip(r.reliability,MIN_WEIGHT,MAX_WEIGHT))
        })
pd.DataFrame(annotator_rows).to_csv(OUT/"step22_pseudonymous_q2_annotator_reliability.csv",index=False)

comparison=[]
for lang in LANGUAGES:
    z=w[(w.language==lang)&(w.question==TASK)]
    d=z.qspec_clipped_weight-z.pooled_clipped_weight
    comparison.append({
        "language":lang,"question":TASK,"weak_examples":len(z),
        "changed_weight_count":int((np.abs(d)>1e-12).sum()),
        "changed_weight_fraction":float((np.abs(d)>1e-12).mean()),
        "mean_qspec_minus_pooled_weight":float(d.mean()),
        "max_absolute_weight_difference":float(np.abs(d).max()),
        "fallback_qspec_count":int(z.qspec_fallback.sum()),
        "old_unique_weights":int(z.pooled_clipped_weight.round(6).nunique()),
        "new_unique_weights":int(z.qspec_clipped_weight.round(6).nunique()),
        "old_cap_fraction":float(np.isclose(z.pooled_clipped_weight,MAX_WEIGHT).mean()),
        "new_cap_fraction":float(np.isclose(z.qspec_clipped_weight,MAX_WEIGHT).mean())
    })
cmp=pd.DataFrame(comparison)
cmp.to_csv(OUT/"step22_q2_pooled_vs_specific_comparison.csv",index=False)

# Only export pseudonymous aggregates; do not publish raw sample-level votes/texts.
for lang in LANGUAGES:
    z=summary[(summary.language==lang)&(summary.diagnostic_cap==0.95)]
    fig,ax=plt.subplots(figsize=(7.8,4.8))
    xs=np.arange(len(z))
    ax.bar(xs,z.at_cap_fraction.to_numpy())
    ax.set_xticks(xs,["Pooled annotator ID","Question-specific Q2"])
    ax.set_ylim(0,1.05)
    ax.set_ylabel("Fraction of Q2 weak examples at 0.95 cap")
    ax.set_title(f"{lang.upper()} Q2: pooled vs question-specific")
    fig.tight_layout()
    fig.savefig(FIG/f"Picture_{lang}_Q2_Clipping_Comparison.png",dpi=300)
    plt.close(fig)
fig,ax=plt.subplots(figsize=(8.5,4.5))
for (lang,scheme),g in summary.groupby(["language","scheme"]):
    ax.plot(g.diagnostic_cap,g.distinct_weights_6dp,marker="o",
            label=f"{lang.upper()} {scheme}")
ax.set_xlabel("Sensitivity-only clipping ceiling")
ax.set_ylabel("Distinct weights (rounded to 6 decimals)")
ax.set_title("Weight identifiability vs diagnostic ceiling")
ax.legend()
fig.tight_layout()
fig.savefig(FIG/"Picture_Weight_Ceiling_Sensitivity.png",dpi=300)
plt.close(fig)

findings=[]
for row in comparison:
    findings.append(
      f'{row["language"]}/q2: question-specific reliability changes '
      f'{row["changed_weight_count"]}/{row["weak_examples"]} training weights; '
      f'upper-cap share {row["old_cap_fraction"]:.1%} to {row["new_cap_fraction"]:.1%}.')
findings.append("All cap sensitivity variants are post-hoc diagnostics, not selected or tested training methods.")
findings.append("No model was trained and no new predictive-performance claim can follow from this stage.")
out={
 "project":"QAMIC-Bench",
 "stage":"Step 22 — Question-specific annotator reliability identifiability audit",
 "created_utc":datetime.now(timezone.utc).isoformat(),
 "status":"COMPLETED",
 "models_trained":0,"original_uli_test_accessed":False,
 "development_predictions_read":False,
 "input_sha256":{k:digest(p) for k,p in paths.items()},
 "step21_sha256":digest(step21_path),
 "raw_annotation_metadata_audit":metadata_audit,
 "source_protocol_sha256":r19["protocol_sha256"],
 "original_estimator_replayed_from_step21":True,
 "strict_training_only":True,"question_specific_group_keys":["language","question","annotator_id"],
 "prior":PRI,"prior_strength":PRIOR_STRENGTH,
 "original_clip_lower":MIN_WEIGHT,"original_clip_upper":MAX_WEIGHT,
 "cap_sensitivity_not_model_selection":list(SENSITIVITY_CAPS),
 "comparison":comparison,"diagnostic_summary":rows,"findings":findings,
 "limitations":[
   "Question-specific reliability estimates use only original-training-derived strict records.",
   "Agreement with a leave-one-out provisional majority is not gold-label accuracy.",
   "A small number of unique annotators cannot establish per-example correctness.",
   "Changing the cap alone does not prove improvements in discrimination or prediction.",
   "No model training, threshold tuning, or model choice was performed.",
   "Step 22 does not authorize any claims of novel adaptive-model superiority."
 ]}
REPORT.write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
print("STEP 22 COMPLETED")
print(cmp.to_string(index=False))
print("Upload",REPORT)
