# QAMIC-Bench Step 21: Complete CPU-only annotation-weight diagnostics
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
OUT = ROOT / "outputs" / "step21_quality_weight_diagnostics"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

PRI = 0.65
PRIOR_STRENGTH = 20.0
MIN_WEIGHT, MAX_WEIGHT = 0.35, 0.95
LANGUAGES = ("en", "ta")
TASK = "q2"
REPORT = OUT / "step21_report.json"

def insist(ok, reason):
    if not bool(ok):
        raise RuntimeError("Step 21 stopped: " + reason)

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

# Exact reproduction of the Step 18/19 leave-one-annotator-out estimator.
group=a_train.groupby("sample_id").label_num.agg(["sum","count"]).reset_index()
a_train=a_train.merge(group,on="sample_id",how="left",validate="many_to_one")
a_train["other_sum"]=a_train["sum"]-a_train["label_num"]
a_train["other_count"]=a_train["count"]-1
a_train["other_majority"]=np.where(
    a_train.other_count>=1,
    np.where(2*a_train.other_sum>a_train.other_count,1,
             np.where(2*a_train.other_sum<a_train.other_count,0,np.nan)),
    np.nan)
informative=a_train[a_train.other_majority.notna()].copy()
informative["agrees"]=(informative.label_num==informative.other_majority).astype(int)
rel=(informative.groupby(["annotator_id","sample_id"],as_index=False).agrees.max()
     .groupby("annotator_id").agrees.agg(["sum","count"]).reset_index())
rel.columns=["annotator_id","agreements","support"]
rel["shrunk_reliability"]=(rel.agreements+PRI*PRIOR_STRENGTH)/(rel.support+PRIOR_STRENGTH)

owner=a_weak[["sample_id","annotator_id","label_num"]].copy()
owner=owner.merge(rel[["annotator_id","shrunk_reliability","support"]],
                  on="annotator_id",how="left",validate="many_to_one")
owner["fallback_prior_used"]=owner.support.isna()
owner["support"]=owner.support.fillna(0).astype(int)
owner["shrunk_reliability"]=owner.shrunk_reliability.fillna(PRI)
owner["adaptive_weight"]=owner.shrunk_reliability.clip(MIN_WEIGHT,MAX_WEIGHT)
owner["hit_lower_cap"]=owner.shrunk_reliability<MIN_WEIGHT
owner["hit_upper_cap"]=owner.shrunk_reliability>MAX_WEIGHT
owner["equal_upper_cap"]=np.isclose(owner.adaptive_weight,MAX_WEIGHT,atol=1e-12)
owner=owner.merge(weak[["sample_id","language","question","diagnostic_target"]],
                  on="sample_id",how="left",validate="one_to_one")
insist(owner.label_num.eq(owner.diagnostic_target.astype(int)).all(),
       "Weak-label source and manifest labels disagree")

# Verify the available Step 18 cached weights exactly (if present).
cache=S18/"PRIVATE_weak_training_annotator_weights.csv"
cache_match=None
if cache.is_file():
    cached=pd.read_csv(cache,dtype={"sample_id":str})
    cols={"sample_id","adaptive_weight","support"}
    insist(cols.issubset(cached.columns),"Step 18 cache schema unexpected")
    current=owner.set_index("sample_id")
    cached=cached.set_index("sample_id")
    insist(set(current.index)==set(cached.index),"Step 18 cached weak IDs differ")
    cache_match=bool(np.allclose(
        current.loc[cached.index,"adaptive_weight"].astype(float),
        cached.adaptive_weight.astype(float),atol=1e-12,rtol=0))
    insist(cache_match,"Reconstructed weights disagree with Step 18 saved weights")
    print("Exact Step 18 cached-weight comparison: PASSED")
else:
    print("Step 18 cached weights not found; reconstruction used locked Step 19 settings.")

# The published estimator groups ONLY by annotator_id. Audit whether an identity
# crosses languages or questions; a non-task-specific estimate is not task-specific.
annotator_task=(a[["annotator_id","sample_id"]]
    .merge(pd.concat([
      strict[["sample_id","language","question"]],
      weak[["sample_id","language","question"]]],ignore_index=True),
      on="sample_id",how="left",validate="many_to_one"))
id_groups=annotator_task.groupby("annotator_id")
id_cross_lang=int((id_groups.language.nunique()>1).sum())
id_cross_question=int((id_groups.question.nunique()>1).sum())
rel_id_count=int(rel.annotator_id.nunique())
weak_id_count=int(owner.annotator_id.nunique())
unsupported_id_count=int(owner.loc[owner.fallback_prior_used,"annotator_id"].nunique())

# High support != truth. Agreement with other provisional labels is a surrogate.
summary=[]
for lang in LANGUAGES:
    x=owner[(owner.language==lang)&(owner.question==TASK)].copy()
    insist(len(x)>0, f"No {lang}/{TASK} weak training rows")
    matched=int((~x.fallback_prior_used).sum())
    fallback=int(x.fallback_prior_used.sum())
    assert len(x)==matched+fallback
    caps=int(x.equal_upper_cap.sum())
    summary.append({
      "language":lang,"question":TASK,"weak_training_samples":len(x),
      "unique_weak_annotators":int(x.annotator_id.nunique()),
      "reliability_matched_rows":matched,
      "fallback_prior_rows":fallback,
      "fallback_prior_fraction":float(fallback/len(x)),
      "support_ge_5_rows":int((x.support>=5).sum()),
      "support_ge_20_rows":int((x.support>=20).sum()),
      "mean_support":float(x.support.mean()),
      "median_support":float(x.support.median()),
      "mean_shrunk_reliability":float(x.shrunk_reliability.mean()),
      "mean_adaptive_weight":float(x.adaptive_weight.mean()),
      "min_adaptive_weight":float(x.adaptive_weight.min()),
      "max_adaptive_weight":float(x.adaptive_weight.max()),
      "sd_adaptive_weight":float(x.adaptive_weight.std(ddof=1)),
      "unique_weights_rounded_6dp":int(x.adaptive_weight.round(6).nunique()),
      "upper_cap_equal_rows":caps,
      "upper_cap_fraction":float(caps/len(x)),
      "lower_cap_hit_rows":int(x.hit_lower_cap.sum()),
      "weights_below_fixed_0_5":int((x.adaptive_weight<0.5).sum()),
      "weights_above_uniform_1":int((x.adaptive_weight>1).sum()),
      "unique_text_hashes":int(weak.loc[
           (weak.language==lang)&(weak.question==TASK),"normalized_text_sha256"].nunique())
    })
summary=pd.DataFrame(summary)
csv_out(summary,"step21_quality_weight_diagnostic_summary.csv")

support_bins=[-1,0,1,2,4,9,19,49,np.inf]
support_names=["none","1","2","3-4","5-9","10-19","20-49","50+"]
owner["support_bin"]=pd.cut(owner.support,bins=support_bins,labels=support_names)
counts=(owner[owner.language.isin(LANGUAGES)&owner.question.eq(TASK)]
         .groupby(["language","support_bin"],observed=False).size()
         .rename("weak_rows").reset_index())
csv_out(counts,"step21_support_distribution.csv")
weight_bins=np.array([0,0.35,0.45,0.55,0.65,0.75,0.85,0.949999,1.0])
owner["weight_bin"]=pd.cut(owner.adaptive_weight,weight_bins,include_lowest=True)
weights=(owner[owner.language.isin(LANGUAGES)&owner.question.eq(TASK)]
 .groupby(["language","weight_bin"],observed=False).size()
 .rename("weak_rows").reset_index())
csv_out(weights,"step21_weight_distribution.csv")

# Aggregated pseudonymous annotator diagnostics only; no raw harmful text.
annotator_stats=(owner[owner.language.isin(LANGUAGES)&owner.question.eq(TASK)]
 .groupby(["language","annotator_id"],as_index=False)
 .agg(weak_rows=("sample_id","size"),
      training_loo_support=("support","first"),
      adaptive_weight=("adaptive_weight","first"),
      fallback=("fallback_prior_used","first")))
annotator_stats["annotator_sha256"]=annotator_stats.annotator_id.map(
  lambda x: hashlib.sha256(str(x).encode("utf-8")).hexdigest()[:16])
anon=annotator_stats.drop(columns=["annotator_id"])
csv_out(anon,"step21_pseudonymous_annotator_summary.csv")

# Diagnostic correlations are descriptive, not labels of true correctness.
method_summary=pd.DataFrame(r20["summary"])
piv=method_summary.pivot(index="language",columns="regime",values="mean_macro_f1")
diagnostics=summary.copy()
for regime in ["uniform","fixed_weak_discount","train_annotator_adaptive"]:
    diagnostics[f"{regime}_mean_dev_macro_f1"]=diagnostics.language.map(piv[regime])
diagnostics["adaptive_minus_uniform"]=diagnostics.train_annotator_adaptive_mean_dev_macro_f1-diagnostics.uniform_mean_dev_macro_f1
diagnostics["adaptive_minus_fixed"]=diagnostics.train_annotator_adaptive_mean_dev_macro_f1-diagnostics.fixed_weak_discount_mean_dev_macro_f1
csv_out(diagnostics,"step21_weight_vs_performance_context.csv")

# Simple diagnostics figures, no claims of measured annotation correctness.
fig,ax=plt.subplots(figsize=(8,4.7))
x=np.arange(len(summary))
ax.bar(x-0.2,summary.fallback_prior_fraction,0.4,label="Fallback prior")
ax.bar(x+0.2,summary.upper_cap_fraction,0.4,label="Weight at 0.95 cap")
ax.set_xticks(x,["English Q2","Tamil Q2"])
ax.set_ylabel("Fraction of weak training examples")
ax.set_ylim(0,1.05)
ax.legend()
ax.set_title("Reliability coverage and weight clipping")
fig.tight_layout()
fig.savefig(FIG/"Picture1_Weight_Coverage.png",dpi=300)
plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.7))
for lang in LANGUAGES:
    x=owner[(owner.language==lang)&(owner.question==TASK)].adaptive_weight
    ax.hist(x,bins=np.linspace(.3,1,28),alpha=.5,label={"en":"English Q2","ta":"Tamil Q2"}[lang])
ax.set_xlabel("Weak-label adaptive training weight")
ax.set_ylabel("Weak example count")
ax.set_title("Training-derived weight distribution")
ax.legend()
fig.tight_layout()
fig.savefig(FIG/"Picture2_Weight_Histogram.png",dpi=300)
plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4.7))
for ix,lang in enumerate(LANGUAGES):
    data=counts[counts.language.eq(lang)].set_index("support_bin").reindex(support_names).fillna(0)
    ax.plot(support_names,data.weak_rows,marker="o",label={"en":"English Q2","ta":"Tamil Q2"}[lang])
ax.set_yscale("symlog")
ax.set_ylabel("Weak training records (symlog)")
ax.set_xlabel("Training-only leave-one-out support")
ax.set_title("Annotator evidence support")
ax.legend()
fig.tight_layout()
fig.savefig(FIG/"Picture3_Reliability_Support.png",dpi=300)
plt.close(fig)

observations=[]
for r in summary.to_dict("records"):
    if r["fallback_prior_fraction"]>=0.5:
        observations.append(f'{r["language"]}/q2: >=50% weak examples use a fixed prior; person-specific quality largely unavailable.')
    if r["upper_cap_fraction"]>=0.5:
        observations.append(f'{r["language"]}/q2: >=50% weak examples are clipped at 0.95, reducing effective weight discrimination.')
    if r["unique_weights_rounded_6dp"]<=3:
        observations.append(f'{r["language"]}/q2: at most three unique rounded adaptive weights; quality adaptation is coarse.')
observations.append("No new training or development-model selection was performed; no new candidate hyperparameters have been proposed.")
observations.append("The Step 18 estimator is pooled by annotator ID; examine cross-language/task sharing before describing it as language-task specific.")
output={
 "project":"QAMIC-Bench",
 "stage":"Step 21 — Annotator reliability and weight discrimination audit",
 "created_utc":datetime.now(timezone.utc).isoformat(),
 "status":"COMPLETED",
 "model_training_performed":False,
 "original_uli_test_manifest_accessed":False,
 "recomputed_step18_weights_match_cache":cache_match,
 "training_derived_reliability_annotators":rel_id_count,
 "unique_weak_annotators":weak_id_count,
 "weak_annotators_without_loo_reliability":unsupported_id_count,
 "annotator_ids_shared_across_languages":id_cross_lang,
 "annotator_ids_shared_across_questions":id_cross_question,
 "weight_policy":{
     "prior":PRI,"prior_strength":PRIOR_STRENGTH,
     "clip_lower":MIN_WEIGHT,"clip_upper":MAX_WEIGHT,
     "reference":"strict training votes, leave-one-annotator-out majority only",
     "pooling_unit":"annotator_id only (as in Steps 18/19)",
     "unsupported_annotator_policy":"default to 0.65 prior"
 },
 "languages":LANGUAGES,"question":TASK,
 "diagnostic_summary":summary.to_dict("records"),
 "observations":observations,
 "input_sha256":{k:digest(p) for k,p in paths.items()},
 "limitations":[
   "Agreement with other provisional annotators is not true label accuracy.",
   "Most weak samples have a single vote; quality cannot be verified from those samples.",
   "No development or original Uli test predictions were used to learn weights.",
   "This is a post-hoc diagnostic of the completed Step 18/19 scheme, not new model validation.",
   "Small strict internal-development sets remain; no new method is claimed to improve results."
 ]
}
REPORT.write_text(json.dumps(output,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
print("\nSTEP 21 COMPLETED. Summary:")
print(summary[["language","weak_training_samples","fallback_prior_fraction",
 "upper_cap_fraction","mean_adaptive_weight","unique_weights_rounded_6dp"]].to_string(index=False))
print("Upload:",REPORT)
