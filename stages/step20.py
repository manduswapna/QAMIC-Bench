# QAMIC-Bench Step 20: Complete CPU-only paired multi-seed analysis
# Run inside qamic_full. No model fitting, no Uli test-set access.
from pathlib import Path
from datetime import datetime, timezone
from itertools import product, combinations
import os, json, hashlib, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("QAMIC_ROOT", r"E:\QAMIC_Bench_Full_Research"))
IN = ROOT / "outputs" / "step19_multiseed_weighting"
OUT = ROOT / "outputs" / "step20_multiseed_statistics"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
REPORT_IN = IN / "step19_report.json"
SUMMARY_IN = IN / "step19_seed_summary.csv"
PAIRED_IN = IN / "step19_paired_seed_differences.csv"
LANGS = ("en", "ta")
SEEDS = (42, 123, 456, 789, 2026)
REGIMES = ("uniform", "fixed_weak_discount", "train_annotator_adaptive")
COMPARISONS = (("fixed_weak_discount", "uniform"),
               ("train_annotator_adaptive", "uniform"),
               ("train_annotator_adaptive", "fixed_weak_discount"))

def file_sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def save_csv(df, filename):
    p = OUT / filename
    df.to_csv(p, index=False, encoding="utf-8")
    print("Saved:", p)
    return p

def require(cond, msg):
    if not cond:
        raise RuntimeError("Step 20 integrity check failed: " + msg)

def exact_signflip_p(diffs):
    """Two-sided paired permutation test with all 2^n sign assignments."""
    d = np.asarray(diffs, dtype=float)
    observed = abs(float(d.mean()))
    signs = np.array(list(product((-1,1), repeat=len(d))), dtype=float)
    null_abs = abs((signs*d).mean(axis=1))
    return float(np.mean(null_abs >= observed-1e-12))

def t_ci95(diffs):
    """Descriptive paired t confidence interval for the mean seed-level difference."""
    d=np.asarray(diffs,dtype=float)
    n=len(d)
    if n<2:
        return float("nan"), float("nan")
    mean=float(d.mean())
    se=float(d.std(ddof=1)/np.sqrt(n))
    # Exact 0.975 Student-t quantile for n=5 (df=4), avoid scipy requirement.
    tcrit=2.7764451051977987 if n==5 else None
    if tcrit is None:
        from scipy.stats import t
        tcrit=float(t.ppf(.975, n-1))
    return mean-tcrit*se, mean+tcrit*se

def holm_adjust(p_values):
    """Holm step-down FWER correction for six planned comparisons."""
    raw=np.asarray(p_values,dtype=float)
    order=np.argsort(raw)
    corrected=np.empty_like(raw)
    running=0.
    for rank, i in enumerate(order):
        running=max(running,(len(raw)-rank)*raw[i])
        corrected[i]=min(1.,running)
    return corrected

require(REPORT_IN.exists(), f"Missing {REPORT_IN}")
require(SUMMARY_IN.exists(), f"Missing {SUMMARY_IN}")
require(PAIRED_IN.exists(), f"Missing {PAIRED_IN}")

report=json.loads(REPORT_IN.read_text(encoding="utf-8"))
require(report.get("status")=="COMPLETED","Step 19 must be COMPLETED")
require(report.get("completed_runs")==30 and report.get("planned_runs")==30,
        "Expected exactly 30 completed and planned runs")
require(report.get("source_test_accessed") is False,"Step 19 reports test set accessed")
require(tuple(report.get("languages",[]))==LANGS,"Unexpected languages")
require(tuple(report.get("seeds",[]))==SEEDS,"Unexpected random seeds")
require(tuple(report.get("regimes",[]))==REGIMES,"Unexpected weighting regimes")

runs=pd.DataFrame(report["results"])
required={"language","question","seed","regime","train_samples",
          "strict_train","weak_train","dev_samples","dev_macro_f1",
          "run_protocol_hash"}
require(required.issubset(runs.columns), f"Missing fields {sorted(required-set(runs.columns))}")
require(len(runs)==30,"Report has missing or extra run entries")
require(not runs.duplicated(["language","seed","regime"]).any(),
        "Duplicate language/seed/regime entries")
expected={(l,s,r) for l in LANGS for s in SEEDS for r in REGIMES}
actual=set(zip(runs.language,runs.seed,runs.regime))
require(actual==expected,f"Run grid mismatch: missing {expected-actual}; extra {actual-expected}")
require(runs.question.eq("q2").all(),"Unexpected task")
require(runs.run_protocol_hash.nunique()==1 and
        runs.run_protocol_hash.iloc[0]==report.get("protocol_sha256"),
        "Protocol hash mismatch")
require(runs.dev_macro_f1.between(0,1).all(),"Invalid F1")
for lang, counts in {"en":(5079,267,4812,62),"ta":(5359,252,5107,54)}.items():
    x=runs[runs.language.eq(lang)]
    for col, target in zip(("train_samples","strict_train","weak_train","dev_samples"),counts):
        require(x[col].eq(target).all(),f"{lang} {col} count mismatch")
require("original Uli training" in report.get("source_data",""),
        "Input source was not documented as original Uli training-derived data")

pivot = runs.pivot(index=["language","seed"], columns="regime",values="dev_macro_f1")
require(not pivot.isna().any().any(),"Incomplete paired outcomes")
uploaded_pairs=pd.read_csv(PAIRED_IN)
require(set(["language","seed",*REGIMES]).issubset(uploaded_pairs.columns),
        "Paired CSV lacks required columns")
uploaded_pairs=uploaded_pairs.set_index(["language","seed"])
for r in REGIMES:
    require(np.allclose(pivot[r].sort_index(),uploaded_pairs[r].sort_index(),
                        atol=1e-12,rtol=0),
            f"Paired CSV differs from report: {r}")
uploaded_summary=pd.read_csv(SUMMARY_IN)
for row in uploaded_summary.itertuples(index=False):
    values=runs.loc[(runs.language==row.language)&(runs.regime==row.regime),"dev_macro_f1"]
    require(len(values)==row.count,"Seed-summary count mismatch")
    require(np.isclose(values.mean(),row.mean,atol=1e-12,rtol=0),
            "Seed-summary mean mismatch")
    require(np.isclose(values.std(ddof=1),row.std,atol=1e-12,rtol=0),
            "Seed-summary sample standard deviation mismatch")

# Sample dispersion across seeds is not a confidence interval for population data generalization.
summary = (runs.groupby(["language","regime"],sort=True)
            .agg(n_seeds=("dev_macro_f1","size"),
                 mean_macro_f1=("dev_macro_f1","mean"),
                 sd_macro_f1=("dev_macro_f1","std"),
                 min_macro_f1=("dev_macro_f1","min"),
                 max_macro_f1=("dev_macro_f1","max"))
            .reset_index())
save_csv(summary,"step20_seed_summary_verified.csv")
comparison_rows=[]
paired_rows=[]
for lang in LANGS:
    frame=pivot.loc[lang].sort_index()
    for seed, record in frame.iterrows():
        paired_rows.append({"language":lang,"seed":int(seed),
                            **{r:float(record[r]) for r in REGIMES}})
    for a,b in COMPARISONS:
        d=(frame[a]-frame[b]).to_numpy(dtype=float)
        low,high=t_ci95(d)
        sd=float(np.std(d,ddof=1))
        comparison_rows.append({
            "language":lang,"method_a":a,"method_b":b,
            "n_matched_seeds":len(d),
            "mean_paired_difference_a_minus_b":float(d.mean()),
            "sd_paired_difference":sd,
            "paired_t_ci95_lower_descriptive":low,
            "paired_t_ci95_upper_descriptive":high,
            "exact_two_sided_signflip_p":exact_signflip_p(d),
            "positive_seed_differences":int(np.sum(d>0)),
            "negative_seed_differences":int(np.sum(d<0)),
            "ties":int(np.sum(d==0)),
            "cohens_dz_descriptive":float(d.mean()/sd) if sd>0 else float("nan"),
            "all_differences_json":json.dumps([round(float(z),10) for z in d])
        })
pairs_df=pd.DataFrame(paired_rows)
tests=pd.DataFrame(comparison_rows)
tests["holm_adjusted_p_six_tests"]=holm_adjust(tests.exact_two_sided_signflip_p)
tests["significant_holm_0_05"]=tests.holm_adjusted_p_six_tests < .05
save_csv(pairs_df,"step20_matched_seed_scores.csv")
save_csv(tests,"step20_paired_statistical_tests.csv")

# Figure 1: line profile by seed, separate language.
for lang in LANGS:
    frame=pivot.loc[lang].sort_index()
    fig,ax=plt.subplots(figsize=(8,4.6))
    for r in REGIMES:
        ax.plot(frame.index,frame[r],marker="o",label=r.replace("_"," "))
    ax.set_xlabel("Training seed")
    ax.set_ylabel("Development macro-F1")
    ax.set_title(f"{lang.upper()} Q2: matched training seeds")
    ax.set_ylim(max(0,float(frame.min().min())-.06),min(1.,float(frame.max().max())+.06))
    ax.set_xticks(SEEDS)
    ax.legend(loc="best",fontsize=8)
    ax.grid(axis="y",alpha=.25)
    fig.tight_layout()
    fig.savefig(FIG/f"Picture_{lang}_Seed_Profiles.png",dpi=300)
    plt.close(fig)

# Figure 2: paired comparison effects with descriptive seed-level intervals.
for lang in LANGS:
    chunk=tests[tests.language.eq(lang)].reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(8,4))
    ypos=np.arange(len(chunk))
    means=chunk.mean_paired_difference_a_minus_b.to_numpy()
    lows=chunk.paired_t_ci95_lower_descriptive.to_numpy()
    highs=chunk.paired_t_ci95_upper_descriptive.to_numpy()
    labels=[f"{a.replace('_',' ')} vs {b.replace('_',' ')}"
            for a,b in zip(chunk.method_a,chunk.method_b)]
    ax.errorbar(means,ypos,xerr=[means-lows,highs-means],
                fmt="o",capsize=4)
    ax.axvline(0,color="gray",linestyle="--")
    ax.set_yticks(ypos,labels)
    ax.set_xlabel("Mean paired development macro-F1 difference (seed-level 95% t CI)")
    ax.set_title(f"{lang.upper()} Q2: paired-seed contrasts (n=5)")
    fig.tight_layout()
    fig.savefig(FIG/f"Picture_{lang}_Paired_Contrasts.png",dpi=300,bbox_inches="tight")
    plt.close(fig)

# Figure 3: method means with SD across seeds, no implication of independent test precision.
fig, ax=plt.subplots(figsize=(9,4.8))
positions=np.arange(len(REGIMES))
width=.35
for index,lang in enumerate(LANGS):
    subset=summary.set_index(["language","regime"])
    means=np.array([subset.loc[(lang,r),"mean_macro_f1"] for r in REGIMES])
    std=np.array([subset.loc[(lang,r),"sd_macro_f1"] for r in REGIMES])
    ax.bar(positions+(index-.5)*width,means,width,yerr=std,
           capsize=4,label={"en":"English Q2","ta":"Tamil Q2"}[lang])
ax.set_xticks(positions,[r.replace("_"," ") for r in REGIMES],rotation=15)
ax.set_ylim(0,1.02)
ax.set_ylabel("Development macro-F1 (mean ± seed SD)")
ax.set_title("Step 19: repeated-seed method comparison")
ax.legend()
fig.tight_layout()
fig.savefig(FIG/"Picture_Overall_Method_Comparison.png",dpi=300)
plt.close(fig)

outreport={
    "project":"QAMIC-Bench",
    "stage":"Step 20 — Paired multi-seed development statistical analysis",
    "created_utc":datetime.now(timezone.utc).isoformat(),
    "status":"COMPLETED",
    "language_tasks":["en/q2","ta/q2"],
    "runs_audited":30,
    "seeds":list(SEEDS),
    "regimes":list(REGIMES),
    "model_training_performed":False,
    "original_uli_test_accessed":False,
    "input_files_sha256":{p.name:file_sha256(p)
                          for p in (REPORT_IN,SUMMARY_IN,PAIRED_IN)},
    "source_protocol_sha256":report["protocol_sha256"],
    "summary":summary.to_dict("records"),
    "paired_tests":tests.to_dict("records"),
    "hypothesis_test":"exact two-sided matched-seed sign-flip permutation test; 32 assignments per language/comparison",
    "multiple_testing":"Holm family-wise correction across six planned comparisons",
    "confidence_intervals":"paired t interval on five seed differences; descriptive, small-n",
    "research_qualification":[
      "Five seeds are not five independent datasets; independence/generalization is not established.",
      "The same small 62 English and 54 Tamil development examples were reused across runs.",
      "Checkpoint selection based on development metrics makes downstream development contrasts exploratory.",
      "Minimal attainable two-sided exact sign-flip p for five nonzero seed pairs is 0.0625.",
      "The single-annotator weak labels and strict majority labels are not adjudicated gold.",
      "No evidence of quality-adaptive superiority should be claimed without supported results.",
      "This is task-specific training within each language, not cross-language transfer or multimodal assessment."
    ]
}
p=OUT/"step20_report.json"
p.write_text(json.dumps(outreport,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
print("STEP 20 COMPLETED:",p)
print(tests[["language","method_a","method_b",
             "mean_paired_difference_a_minus_b",
             "exact_two_sided_signflip_p","holm_adjusted_p_six_tests"]].to_string(index=False))
