# QAMIC-Bench Step 8 — blinded manual review and robustness protocol
# Run from project root, or set QAMIC_ROOT environment variable.
# No model training, no test-based tuning, no invented adjudications.
from pathlib import Path
from datetime import datetime, timezone
import os, json, hashlib, random
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("QAMIC_ROOT", r"E:\QAMIC_Bench_Full_Research"))
STEP4 = ROOT / "outputs" / "step4_benchmark"
STEP5 = ROOT / "outputs" / "step5_edos_baselines" / "predictions"
STEP7 = ROOT / "outputs" / "step7_leakage_robustness"
OUT = ROOT / "outputs" / "step8_blinded_review"
REVIEW = OUT / "reviewer_templates"
FIG = OUT / "figures"
for directory in (OUT, REVIEW, FIG):
    directory.mkdir(parents=True, exist_ok=True)

SEED = 42
CAP_SHARED_ERRORS = 40
CAP_DISTILBERT_ONLY_CORRECT = 30
CAP_CLASSICAL_ONLY_CORRECT = 30
CAP_OTHER = 40
SIMILARITY_CUTOFF = 0.80
RNG = np.random.default_rng(SEED)

def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def read_csv(path, required):
    if not path.is_file():
        raise FileNotFoundError(f"Required Step 4/5/7 file not found: {path}")
    df = pd.read_csv(path, dtype={"sample_id": str}, low_memory=False)
    miss = set(required) - set(df.columns)
    if miss:
        raise ValueError(f"{path.name} missing columns: {sorted(miss)}")
    return df

def export(frame, filename, folder=OUT):
    path = folder / filename
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Saved {path.relative_to(ROOT)}: {len(frame)} rows")

print("=" * 72)
print("QAMIC-BENCH — STEP 8 BLINDED EXPERT REVIEW PREPARATION")
print("=" * 72)
print("Project:", ROOT)
print("No model retraining; frozen test predictions will not be altered.")

test_path = STEP4 / "edos_test_eligible.csv"
train_path = STEP4 / "edos_training_eligible.csv"
dev_path = STEP4 / "edos_dev_eligible.csv"
near_path = STEP7 / "near_duplicate_nearest_neighbors.csv"
step7_path = STEP7 / "step7_report.json"
pred_paths = {
    "DistilBERT": STEP5 / "DistilBERT_test_predictions.csv",
    "LinearSVM": STEP5 / "LinearSVM_test_predictions.csv",
    "LogisticRegression": STEP5 / "LogisticRegression_test_predictions.csv"
}

test = read_csv(test_path, ["sample_id","text","text_hash","original_split","benchmark_target"])
train = read_csv(train_path, ["sample_id","text","text_hash","original_split","benchmark_target"])
dev = read_csv(dev_path, ["sample_id","text","text_hash","original_split","benchmark_target"])
near = read_csv(near_path, ["sample_id","nearest_reference_similarity",
                           "nearest_reference_split"])
preds = {k: read_csv(v, ["sample_id","text_hash","y_true","y_pred"])
         for k, v in pred_paths.items()}
with open(step7_path, encoding="utf-8") as f:
    previous_report = json.load(f)

# A reproducibility guard: verify inputs match previous post-hoc audit.
previous_hashes = previous_report.get("source_file_sha256", {})
for name, path in {
    "manifest_test": test_path,
    "manifest_train": train_path,
    "manifest_dev": dev_path,
    **{f"pred_{k}": v for k, v in pred_paths.items()}
}.items():
    expected = previous_hashes.get(name)
    if expected and expected != sha_file(path):
        raise RuntimeError(f"Input hash does not match Step 7: {name}")

def assert_unique(frame, label):
    if frame.sample_id.duplicated().any():
        raise ValueError(f"Duplicate sample_id in {label}")
assert_unique(test, "test manifest")
assert_unique(near, "near-neighbor report")
for name, frame in preds.items():
    assert_unique(frame, name)
    if set(frame.sample_id) != set(test.sample_id):
        raise ValueError(f"{name} predictions differ from the 4,000 EDOS test IDs")
if set(near.sample_id) != set(test.sample_id):
    raise ValueError("Step 7 neighbor IDs differ from current test manifest")

test = test.sort_values("sample_id").reset_index(drop=True)
master = test[["sample_id","text","text_hash","benchmark_target"]].rename(
    columns={"benchmark_target":"original_test_label"})
for name, frame in preds.items():
    frame = frame.set_index("sample_id").loc[master.sample_id].reset_index()
    if not frame.text_hash.astype(str).eq(master.text_hash.astype(str)).all():
        raise ValueError(f"{name} prediction hash mismatch")
    if not pd.to_numeric(frame.y_true,errors="coerce").eq(
            pd.to_numeric(master.original_test_label,errors="coerce")).all():
        raise ValueError(f"{name} true-label mismatch")
    master[f"pred_{name}"] = pd.to_numeric(frame.y_pred,errors="raise").astype(int)
    master[f"correct_{name}"] = master[f"pred_{name}"].eq(
        master.original_test_label.astype(int))
    if "positive_score" in frame:
        master[f"score_{name}"] = pd.to_numeric(frame.positive_score,errors="coerce")
master = master.merge(near.drop(columns=["text_hash","original_split"],errors="ignore"),
                      on="sample_id", how="left", validate="one_to_one")
if master.nearest_reference_similarity.isna().any():
    raise ValueError("Missing near-neighbor similarity for a test sample")

db = master.correct_DistilBERT
svm = master.correct_LinearSVM
lr = master.correct_LogisticRegression
master["selection_category"] = np.select(
    [
        master.nearest_reference_similarity >= SIMILARITY_CUTOFF,
        ~db & ~svm & ~lr,
        db & ~svm & ~lr,
        ~db & svm & lr
    ],
    ["near_duplicate_candidate","all_three_wrong",
     "distilbert_only_correct","classical_both_correct"],
    default="other"
)

# Always include all high-similarity candidates. Stratify the remainder.
caps = {"all_three_wrong":CAP_SHARED_ERRORS,
        "distilbert_only_correct":CAP_DISTILBERT_ONLY_CORRECT,
        "classical_both_correct":CAP_CLASSICAL_ONLY_CORRECT,
        "other":CAP_OTHER}
selected_parts = [master[master.selection_category.eq("near_duplicate_candidate")]]
for category, cap in caps.items():
    pool = master[master.selection_category.eq(category)]
    if len(pool):
        selected_parts.append(pool.sample(n=min(cap,len(pool)),random_state=SEED))
selected = pd.concat(selected_parts,ignore_index=True)
if selected.sample_id.duplicated().any():
    raise AssertionError("Sample selected more than once")
# Random review ordering; IDs are not derived from original sample IDs.
selected = selected.iloc[RNG.permutation(len(selected))].reset_index(drop=True)
selected["review_id"] = [f"R{i:04d}" for i in range(1,len(selected)+1)]
selected["review_status"] = "NOT_YET_REVIEWED"

# The private selection file contains labels/predictions and stays separate from reviewers.
private_cols = ["review_id","sample_id","text_hash","original_test_label",
                "selection_category","nearest_reference_similarity",
                "nearest_reference_split",
                "pred_DistilBERT","pred_LinearSVM","pred_LogisticRegression"]
for name in pred_paths:
    col = f"score_{name}"
    if col in selected:
        private_cols.append(col)
export(selected[private_cols], "PRIVATE_selection_and_predictions.csv")

# Reviewer sees text and a randomized ID, not original label or model output.
blind = selected[["review_id","text"]].copy()
blind["independent_label"] = ""  # 0=not sexist, 1=sexist, U=uncertain, X=abstain
blind["confidence_1_to_5"] = ""
blind["needs_context_0_or_1"] = ""
blind["reason_code"] = ""
blind["free_text_note"] = ""
for reviewer in ["A","B"]:
    export(blind, f"reviewer_{reviewer}_blind_labels.csv", REVIEW)

# Pairwise near-duplicate checks. Compare source text without source labels.
# Step 7's nearest-neighbor schema is checked instead of guessed.
near_columns = list(near.columns)
print("Step 7 nearest-neighbor fields:",near_columns)
split_col = "nearest_reference_split"
neighbor_id_candidates = [
    "nearest_reference_sample_id","nearest_reference_id",
    "nearest_neighbor_sample_id","nearest_reference_sample"
]
neighbor_id_col = next((c for c in neighbor_id_candidates if c in near.columns),None)
pair_count = 0
pair_status = "UNAVAILABLE_NEIGHBOR_ID"
if neighbor_id_col:
    reference = pd.concat([train,dev],ignore_index=True)
    if reference.sample_id.duplicated().any():
        raise ValueError("Duplicate reference sample IDs")
    reference = reference[["sample_id","text"]].rename(
        columns={"sample_id":"neighbor_id","text":"reference_text"})
    hi = selected[selected.nearest_reference_similarity>=SIMILARITY_CUTOFF].copy()
    hi["neighbor_id"] = hi[neighbor_id_col].astype(str)
    hi = hi.merge(reference,on="neighbor_id",how="left",validate="many_to_one")
    if hi.reference_text.isna().any():
        raise ValueError("A nearest-neighbor text cannot be recovered by ID")
    pairs = hi[["review_id","text","reference_text"]].copy()
    pairs.columns = ["pair_id","test_text","reference_text"]
    pairs["same_underlying_post_0_or_1"] = ""
    pairs["relationship_code"] = ""  # exact semantic duplicate/paraphrase/shared-template/unrelated/unsure
    pairs["confidence_1_to_5"] = ""
    pairs["note"] = ""
    for reviewer in ["A","B"]:
        export(pairs,f"reviewer_{reviewer}_duplicate_pairs.csv",REVIEW)
    pair_count = len(pairs)
    pair_status = "PREPARED"
else:
    # No fabricated comparison texts. Metadata-only queue is an explicit blocker.
    needed = selected[
        selected.nearest_reference_similarity >= SIMILARITY_CUTOFF
    ][["review_id","sample_id","nearest_reference_split",
       "nearest_reference_similarity"]].copy()
    export(needed,"neighbor_ids_required_for_pair_review.csv")

# Identical review record order and fields are intentionally preserved.
# Reviewers work independently; filled forms are collected separately.
protocol = {
    "stage":"Step 8 — Pre-registered-style blinded manual review preparation",
    "generated_utc":datetime.now(timezone.utc).isoformat(),
    "selection_seed":SEED,
    "selection_status":"POST_HOC_STRATIFIED_DIAGNOSTIC_SAMPLE",
    "sampling_population":"Original EDOS 4,000-test-example partition",
    "selection_rule":"All similarity>=0.80 plus fixed-seed capped error-pattern strata",
    "stratum_caps":caps,
    "blinded_reviewers_required":2,
    "instructions":{
        "independent_label":"0 not sexist; 1 sexist; U unsure; X abstain",
        "confidence_1_to_5":"1 very uncertain through 5 very confident",
        "needs_context_0_or_1":"1 if post cannot be judged reliably without conversation/image context",
        "reason_code":"OPTIONAL: implicit, explicit, quotation, sarcasm, OCR_context, other",
        "duplicate_pair":"1 same underlying post/near paraphrase; 0 distinct; leave blank if unsure"
    },
    "blinding":"Reviewer files exclude EDOS label, model predictions and selection stratum",
    "human_ratings_obtained":False,
    "adjudication_completed":False,
    "do_not_use_for_training_or_threshold_tuning":True,
    "test_performance_unchanged":True,
    "ethics":"Review material may contain offensive text; restrict access and follow dataset license and ethics procedures",
    "interpretation":"Post-hoc enriched sample is not representative; no population prevalence estimates",
    "pair_review_status":pair_status,
    "robustness_protocol":{
        "current":"Descriptive error/similarity audit only; no new independently labeled robustness dataset",
        "prospective_followup":[
            "Register transformations and human label-invariance checks before evaluation",
            "Develop a new external challenge set distinct from existing EDOS test samples",
            "Freeze models, transformations, and metrics before evaluating the new set",
            "Report coverage and non-invariant perturbations without filtering based on performance"
        ]
    }
}
with open(OUT/"review_protocol.json","w",encoding="utf-8") as f:
    json.dump(protocol,f,indent=2,ensure_ascii=False)

# Safe aggregate summaries only (no original post text in report).
strata = selected.selection_category.value_counts().rename_axis("selection_category").reset_index(name="selected")
export(strata,"selection_strata_summary.csv")
fig, ax = plt.subplots(figsize=(9,4.5))
ax.bar(strata.selection_category,strata.selected)
ax.set(xlabel="Post-hoc selection category",ylabel="Number selected",
       title="Step 8 blinded review queue composition")
ax.tick_params(axis="x",rotation=25)
plt.tight_layout()
fig.savefig(FIG/"Figure1_Review_Queue_Composition.png",dpi=300,bbox_inches="tight")
fig.savefig(FIG/"Figure1_Review_Queue_Composition.pdf",bbox_inches="tight")
plt.close(fig)

report = {
    "project":"QAMIC-Bench",
    "stage":"Step 8 — Blinded Expert Review Preparation",
    "created_utc":datetime.now(timezone.utc).isoformat(),
    "test_samples_audited":int(len(master)),
    "candidate_review_items":int(len(selected)),
    "near_duplicate_threshold":SIMILARITY_CUTOFF,
    "selected_near_duplicate_candidates":int(
        selected.selection_category.eq("near_duplicate_candidate").sum()),
    "duplicate_pair_review_items":int(pair_count),
    "duplicate_pair_review_status":pair_status,
    "selection_strata":{r["selection_category"]:int(r["selected"])
                        for r in strata.to_dict("records")},
    "reviewers_required":2,
    "human_reviews_submitted":0,
    "expert_labels_available":False,
    "interreviewer_agreement":"NOT_MEASURED",
    "adjudication":"NOT_PERFORMED",
    "frozen_predictions_modified":False,
    "model_training_performed":False,
    "test_label_revised":False,
    "post_hoc_selection_bias":"PRESENT_AND_DISCLOSED",
    "input_sha256": {
        "manifest_test":sha_file(test_path),
        "nearest_neighbor_table":sha_file(near_path),
        **{k:sha_file(v) for k,v in pred_paths.items()}
    },
    "next_actions":[
        "Complete blind forms independently with trained reviewers",
        "Resolve reviewer disagreements using a separately logged adjudication protocol",
        "Inspect the four >=0.80 similarity pairs",
        "Do not reuse this test-based review queue for model tuning",
        "Acquire an independent labeled robustness set for prospective evaluation"
    ]
}
with open(OUT/"step8_report.json","w",encoding="utf-8") as f:
    json.dump(report,f,indent=2,ensure_ascii=False)
print(json.dumps({k:v for k,v in report.items()
                  if k not in {"input_sha256","next_actions"}},indent=2))
print("STEP 8 QUEUES CREATED — NO HUMAN REVIEW OR ROBUSTNESS TEST IS CLAIMED.")
print("Outputs:",OUT)
