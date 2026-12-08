"""QAMIC-Bench Step 17 — English/Tamil Q2 matched development validation.

Independent inference from frozen best checkpoints; no model training and no
original Uli test reads. Strict majority development labels are not adjudicated gold.
Run in qamic_full with PyTorch CUDA, transformers 4.44.2, sklearn, scipy, matplotlib.
"""
from __future__ import annotations
import os, json, hashlib, math, gc
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, confusion_matrix)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get('QAMIC_ROOT', r'E:\QAMIC_Bench_Full_Research'))
S13 = ROOT / 'outputs' / 'step13_weak_label_feasibility'
S15 = ROOT / 'outputs' / 'step15_xlmr_en_q2'
S16 = ROOT / 'outputs' / 'step16_xlmr_ta_q2'
OUT = ROOT / 'outputs' / 'step17_q2_statistical_validation'
FIG = OUT / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
SEED = 42
BOOTSTRAP = 5000
BATCH_SIZE = 8
MAX_LEN = 128
TOLERANCE = 1e-8
DEV_PATH = S13 / 'CANDIDATE_strict_internal_dev.csv'
LANG_DIR = {'en': S15, 'ta': S16}
DISPLAY = {'en': 'English', 'ta': 'Tamil'}
REGIMES = ('strict_only', 'strict_plus_weak')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False,
                               allow_nan=False), encoding='utf-8')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


# ----------------------- Verify frozen source data -----------------------
for path in (DEV_PATH, S15/'step15_report.json', S16/'step16_report.json'):
    require(path.is_file(), f'Missing input: {path}')
reports = {'en': load_json(S15/'step15_report.json'),
           'ta': load_json(S16/'step16_report.json')}
for lang, report in reports.items():
    require(report.get('status') == 'COMPLETED', f'{lang}: training report incomplete')
    require(report.get('language') == lang and report.get('question') == 'q2',
            f'{lang}: wrong report task')
    require(report.get('original_test_accessed') is False,
            f'{lang}: prior report does not guarantee test holdout')
    require(report['manifest_sha256']['strict_dev'] == sha256(DEV_PATH),
            f'{lang}: Step 13 development file does not match training report')
    for regime in REGIMES:
        matching = [r for r in report['regimes'] if r.get('regime') == regime]
        require(len(matching) == 1, f'{lang}: missing regime {regime}')

frame = pd.read_csv(DEV_PATH, dtype=str, keep_default_na=False, encoding='utf-8-sig')
needed = {'sample_id','text','language','question','source_split',
          'diagnostic_target','normalized_text_sha256', 'label_provenance'}
require(needed.issubset(frame.columns), f'Development file missing {sorted(needed-set(frame.columns))}')
require(frame.source_split.eq('train').all(), 'Development manifest includes non-source-training samples')
require(frame.diagnostic_target.isin(['0','1']).all(), 'Nonbinary development labels detected')
require(frame.label_provenance.eq('MULTIANNOTATOR_MAJORITY_NOT_GOLD').all(),
        'Unexpected label provenance')
require(not frame.sample_id.duplicated().any(), 'Duplicate sample IDs')
frames = {}
for lang in LANG_DIR:
    d = frame[(frame.language == lang) & (frame.question == 'q2')].copy()
    require(not d.empty, f'{lang}: No strict internal dev rows')
    d = d.sort_values('sample_id').reset_index(drop=True)
    require(d.diagnostic_target.value_counts().reindex(['0','1'], fill_value=0).min() >= 5,
            f'{lang}: insufficient positive/negative labels')
    require(len(d) == int(reports[lang]['regimes'][0]['dev_samples']),
            f'{lang}: development sample count differs from Step 15/16')
    frames[lang] = d

# ----------------------- Load and infer best checkpoints -----------------
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
require(torch.cuda.is_available(), 'Step 17 requires CUDA for checkpoint inference')
DEVICE = torch.device('cuda:0')
print('Step 17 GPU:', torch.cuda.get_device_name(0))
print('No training. No original test files read. Output:', OUT)


class DevDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data.reset_index(drop=True)
        self.tokenizer = tokenizer
    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        row = self.data.iloc[index]
        enc = self.tokenizer(str(row.text), truncation=True,
                             padding='max_length', max_length=MAX_LEN,
                             return_tensors='pt')
        return {k:v.squeeze(0) for k,v in enc.items()}


def predict(model_dir, data):
    require((model_dir/'config.json').is_file(), f'Missing best checkpoint: {model_dir}')
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), local_files_only=True).to(DEVICE)
    require(model.config.num_labels == 2, 'Expected two label classes')
    loader = DataLoader(DevDataset(data,tokenizer),batch_size=BATCH_SIZE,
                        shuffle=False,num_workers=0,pin_memory=True)
    all_pred, all_score = [], []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            batch = {k:v.to(DEVICE, non_blocking=True) for k,v in batch.items()}
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                logits = model(**batch).logits
            score = torch.softmax(logits.float(), dim=-1)[:,1]
            all_score.extend(score.cpu().numpy().tolist())
            all_pred.extend(logits.argmax(-1).cpu().numpy().tolist())
    del model, tokenizer, loader
    gc.collect()
    torch.cuda.empty_cache()
    return np.asarray(all_pred,dtype=int), np.asarray(all_score,dtype=float)


def calc(y,pred):
    cm=confusion_matrix(y,pred,labels=[0,1])
    return {'n':int(len(y)),'accuracy':float(accuracy_score(y,pred)),
            'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),
            'positive_f1':float(f1_score(y,pred,average='binary',pos_label=1,zero_division=0)),
            'positive_precision':float(precision_score(y,pred,pos_label=1,zero_division=0)),
            'positive_recall':float(recall_score(y,pred,pos_label=1,zero_division=0)),
            'tn':int(cm[0,0]),'fp':int(cm[0,1]),
            'fn':int(cm[1,0]),'tp':int(cm[1,1])}

predictions = {}
metric_rows = []
checkpoint_hashes = {}
for lang, data in frames.items():
    y=data.diagnostic_target.astype(int).to_numpy()
    predictions[lang] = {'y':y, 'sample_id':data.sample_id.tolist()}
    for regime in REGIMES:
        best_dir=LANG_DIR[lang]/regime/'best_model'
        model_file=next((p for p in [best_dir/'model.safetensors',
                                    best_dir/'pytorch_model.bin'] if p.is_file()),None)
        require(model_file is not None, f'Missing model weight file in {best_dir}')
        checkpoint_hashes[f'{lang}/{regime}'] = sha256(model_file)
        p,score = predict(best_dir,data)
        metrics = calc(y,p)
        expected = next(r for r in reports[lang]['regimes'] if r['regime']==regime)
        for ours,old in [('accuracy','dev_accuracy'),('macro_f1','dev_macro_f1'),
                         ('positive_f1','dev_positive_f1')]:
            require(abs(metrics[ours]-float(expected[old])) <= TOLERANCE,
                    f'{lang}/{regime}: {ours} mismatch. Reconstructed={metrics[ours]:.10f}, '
                    f'Step 15/16={expected[old]}. Do not proceed with inferential tests.')
        predictions[lang][regime] = p
        out = pd.DataFrame({'sample_id':data.sample_id,
                            'normalized_text_sha256':data.normalized_text_sha256,
                            'y_true_provisional':y,'y_pred':p,
                            'positive_score':score})
        out.to_csv(OUT/f'{lang}_{regime}_dev_predictions.csv',index=False)
        metric_rows.append({'language':DISPLAY[lang],'regime':regime,
                            'best_epoch':expected['best_epoch'],
                            'train_n':expected['train_samples'],**metrics})
        print(f"VERIFIED {lang}/{regime}: n={len(y)} macro-F1={metrics['macro_f1']:.6f}",flush=True)

# --------------------- Paired statistical comparisons --------------------
# McNemar tests correctness differences, NOT macro-F1 directly.
# Paired stratified bootstrap separately resamples positive and negative
# development IDs. It conditions on the observed class distribution.
stat_rows = []
boot_rows = []
for lang, pred in predictions.items():
    y = pred['y']; p0 = pred['strict_only']; p1 = pred['strict_plus_weak']
    correct0 = (p0 == y); correct1 = (p1 == y)
    only0 = int(np.sum(correct0 & ~correct1))
    only1 = int(np.sum(~correct0 & correct1))
    both=int(np.sum(correct0 & correct1))
    neither=int(np.sum(~correct0 & ~correct1))
    discordant=only0+only1
    pval=float(binomtest(min(only0,only1),n=discordant,p=0.5).pvalue) if discordant else 1.0
    observed = calc(y,p1)['macro_f1'] - calc(y,p0)['macro_f1']
    idx0=np.where(y==0)[0]
    idx1=np.where(y==1)[0]
    rng=np.random.default_rng(SEED + (1 if lang=='en' else 2))
    draws = np.empty(BOOTSTRAP)
    for i in range(BOOTSTRAP):
        sel=np.concatenate([rng.choice(idx0,len(idx0),replace=True),
                            rng.choice(idx1,len(idx1),replace=True)])
        draws[i]=f1_score(y[sel],p1[sel],average='macro',zero_division=0)-\
                 f1_score(y[sel],p0[sel],average='macro',zero_division=0)
    lower, upper = np.quantile(draws,[0.025,0.975])
    stat_rows.append({'language':DISPLAY[lang], 'dev_n':len(y),
                      'positive_n':int(np.sum(y==1)),'negative_n':int(np.sum(y==0)),
                      'strict_only_macro_f1':calc(y,p0)['macro_f1'],
                      'strict_plus_weak_macro_f1':calc(y,p1)['macro_f1'],
                      'macro_f1_difference':float(observed),
                      'bootstrap95_lower':float(lower),'bootstrap95_upper':float(upper),
                      'bootstrap_ci_excludes_zero':bool(lower>0 or upper<0),
                      'both_correct':both,'only_strict_correct':only0,
                      'only_strict_plus_weak_correct':only1,'both_wrong':neither,
                      'mcnemar_discordant':discordant,'mcnemar_exact_p':pval,
                      'bootstrap_repetitions':BOOTSTRAP,
                      'bootstrap_method':'paired label-stratified percentile',
                      'mcnemar_tests':'paired correctness, not F1'})
    boot_rows.extend({'language':DISPLAY[lang],'iteration':i+1,
                      'macro_f1_difference':float(value)} for i,value in enumerate(draws))
    print(f"{DISPLAY[lang]}: Δmacro-F1={observed:+.4f}, CI=[{lower:.4f},{upper:.4f}], "
          f"exact McNemar p={pval:.5g}")

metrics_df=pd.DataFrame(metric_rows)
stats_df=pd.DataFrame(stat_rows)
metrics_df.to_csv(OUT/'step17_verified_dev_metrics.csv',index=False)
stats_df.to_csv(OUT/'step17_paired_statistics.csv',index=False)
pd.DataFrame(boot_rows).to_csv(OUT/'step17_paired_bootstrap_draws.csv',index=False)

# -------------------------- Publication figures --------------------------
fig,ax=plt.subplots(figsize=(8,4.5))
labels=['English Q2','Tamil Q2']
x=np.arange(len(labels));w=.34
strict=[float(metrics_df[(metrics_df.language==l.split()[0]) &
                         (metrics_df.regime=='strict_only')].macro_f1.iloc[0]) for l in labels]
weak=[float(metrics_df[(metrics_df.language==l.split()[0]) &
                       (metrics_df.regime=='strict_plus_weak')].macro_f1.iloc[0]) for l in labels]
ax.bar(x-w/2,strict,width=w,label='Strict-only')
ax.bar(x+w/2,weak,width=w,label='Strict + weak')
ax.set(xticks=x,xticklabels=labels,ylabel='Development macro-F1',ylim=(0,1),
       title='Within-language Q2 training-regime comparison')
ax.legend();fig.tight_layout()
fig.savefig(FIG/'Figure1_Development_MacroF1_Comparison.png',dpi=300)
plt.close(fig)

for lang in LANG_DIR:
    y=predictions[lang]['y']
    for regime in REGIMES:
        cm=confusion_matrix(y,predictions[lang][regime],labels=[0,1])
        fig,ax=plt.subplots(figsize=(5,4))
        im=ax.imshow(cm,cmap='Greys')
        for i in range(2):
            for j in range(2):
                ax.text(j,i,str(cm[i,j]),ha='center',va='center',
                        color='white' if cm[i,j]>cm.max()/2 else 'black',fontsize=13)
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['0','1'],yticklabels=['0','1'],
               xlabel='Predicted provisional label',ylabel='Reference provisional label',
               title=f'{DISPLAY[lang]} Q2 — {regime}')
        fig.colorbar(im,ax=ax)
        fig.tight_layout()
        fig.savefig(FIG/f'Figure_Confusion_{lang}_{regime}.png',dpi=300)
        plt.close(fig)

fig,ax=plt.subplots(figsize=(8,4.5))
for i,row in stats_df.iterrows():
    ax.errorbar(float(row.macro_f1_difference),i,
                xerr=[[float(row.macro_f1_difference-row.bootstrap95_lower)],
                      [float(row.bootstrap95_upper-row.macro_f1_difference)]],
                fmt='o',capsize=5)
ax.axvline(0,ls='--',color='black',linewidth=1)
ax.set(yticks=list(range(len(stats_df))),yticklabels=stats_df.language+' Q2',
       xlabel='Macro-F1 difference (strict + weak minus strict-only)',
       title='Paired stratified-bootstrap intervals (development data)')
fig.tight_layout()
fig.savefig(FIG/'Figure2_Paired_Bootstrap_Confidence_Intervals.png',dpi=300)
plt.close(fig)

report={
    'project':'QAMIC-Bench','stage':'Step 17 — Matched English/Tamil Q2 development validation',
    'generated_utc':datetime.now(timezone.utc).isoformat(),
    'status':'COMPLETED','source_split':'INTERNAL_DEVELOPMENT_ONLY',
    'data_sha256':sha256(DEV_PATH),
    'checkpoint_weight_sha256':checkpoint_hashes,
    'source_report_sha256':{'step15':sha256(S15/'step15_report.json'),
                            'step16':sha256(S16/'step16_report.json')},
    'reconstructed_metric_match_passed':True,
    'trained_models_reused_without_retraining':True,
    'source_test_samples_accessed':False,
    'single_vote_training_labels_not_gold':True,
    'multi_annotator_dev_majority_not_gold':True,
    'distinct_language_development_groups':True,
    'cross_language_transfer_evaluated':False,
    'quality_adaptive_weighting_evaluated':False,
    'sample_size_limitations':'English 62; Tamil 54. Uncertainty intervals and tests are exploratory.',
    'bootstrap_seed':SEED,'bootstrap_repetitions':BOOTSTRAP,
    'bootstrap_resampling':'paired, stratified by provisional reference class',
    'statistical_tests':'exact two-sided McNemar correctness; paired bootstrap macro-F1 difference',
    'results':stats_df.to_dict(orient='records'),
    'next_action':'Independent task-specific validation, repeated seeds and controlled quality-weighting ablation; never tune frozen test.'
}
save_json(OUT/'step17_report.json',report)
print('\nSTEP 17 DONE. Upload:')
print(OUT/'step17_report.json')
print(OUT/'step17_paired_statistics.csv')
print('No training performed; original Uli test split not read.')
