"""QAMIC-Bench Step 24: Four-method paired seed analysis (CPU only).

Reuses frozen Step 19/Step 23 runs; no training or access to Uli test data.
Requires both reports to be marked COMPLETED with 30/30 and 10/10 runs.
One language has only five paired seeds: tests are exploratory and have low power.
"""
from pathlib import Path
from itertools import product, combinations
from datetime import datetime, timezone
import hashlib
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get('QAMIC_ROOT', r'E:\QAMIC_Bench_Full_Research'))
S19 = ROOT/'outputs'/'step19_multiseed_weighting'
S20 = ROOT/'outputs'/'step20_multiseed_statistics'
S23 = ROOT/'outputs'/'step23_question_specific_gpu'
OUT = ROOT/'outputs'/'step24_four_method_statistics'
FIG = OUT/'figures'
LANGUAGES = ('en','ta')
SEEDS = (42,123,456,789,2026)
METHODS = ('uniform','fixed_weak_discount','train_annotator_adaptive','question_specific_adaptive')
PRETTY = {
    'uniform':'Uniform',
    'fixed_weak_discount':'Fixed discount',
    'train_annotator_adaptive':'Original adaptive',
    'question_specific_adaptive':'Question-specific adaptive'
}

def check(ok, msg):
    if not bool(ok):
        raise RuntimeError('Step 24 input validation FAILED: '+msg)

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()

def load(path):
    check(path.is_file(),f'Missing {path}')
    return json.loads(path.read_text(encoding='utf-8-sig'))

def to_csv(frame, filename):
    out=OUT/filename
    frame.to_csv(out,index=False,float_format='%.12g')
    print('Saved',out)

def exact_signflip_p(x):
    """Enumerates all 2^5 assignments, two-sided, including ties appropriately."""
    d=np.asarray(x,dtype=float)
    observed=abs(float(d.mean()))
    null=np.array([abs(float(np.mean(d*np.asarray(s))))
                   for s in product((-1.0,1.0),repeat=len(d))])
    return float(np.mean(null >= observed-1e-12))

def paired_seed_t_ci(x):
    """Descriptive 95% paired-t CI, NOT a test-set or generalization interval."""
    x=np.asarray(x,dtype=float)
    mean=float(x.mean())
    sd=float(x.std(ddof=1))
    from scipy.stats import t
    half=float(t.ppf(.975,len(x)-1)*sd/np.sqrt(len(x)))
    return mean-half, mean+half

def holm(values):
    v=np.asarray(values,dtype=float)
    ix=np.argsort(v)
    out=np.empty_like(v)
    running=0.0
    for rank,i in enumerate(ix):
        running=max(running,(len(v)-rank)*v[i])
        out[i]=min(1.0,running)
    return out

P19=S19/'step19_report.json'
P23=S23/'step23_report.json'
P20=S20/'step20_report.json'
P23COMPARE=S23/'step23_vs_step19_seed_matched_comparison.csv'
r19=load(P19)
r23=load(P23)
r20=load(P20)
check(r19.get('status')=='COMPLETED' and r19.get('completed_runs')==30
      and r19.get('planned_runs')==30, 'Step 19 must contain final 30/30 results')
check(r23.get('status')=='COMPLETED' and r23.get('completed_runs')==10
      and r23.get('planned_runs')==10, 'Step 23 is not final 10/10. Rerun Step 23 before Step 24.')
check(r20.get('status')=='COMPLETED' and r20.get('runs_audited')==30,
      'Step 20 report must be completed for the same original 30 runs')
check(r19.get('source_test_accessed') is False
      and r23.get('source_test_accessed') is False
      and r20.get('original_uli_test_accessed') is False,
      'One report does not verify original test-set protection')
check(r23.get('prior_step19_sha256')==sha256(P19),
      'The Step 19 report differs from the hash frozen in Step 23')
check(r20.get('source_protocol_sha256')==r19.get('protocol_sha256'),
      'Step 20 original model protocol differs from Step 19')
check(tuple(r19.get('languages',[]))==LANGUAGES and
      tuple(r23.get('languages',[]))==LANGUAGES,
      'Language configurations differ')
check(tuple(r19.get('seeds',[]))==SEEDS and tuple(r23.get('seeds',[]))==SEEDS,
      'Random seed configurations differ')
check(tuple(r19.get('regimes',[]))==METHODS[:3] and
      tuple(r23.get('regimes',[]))==METHODS[3:],
      'Unexpected regimes or names')
for key in ('strict_train','weak_train','strict_dev','annotations'):
    check(r19.get('input_hashes',{}).get(key)==r23.get('input_hashes',{}).get(key),
          f'Data manifest/annotation hashes differ: {key}')

old=pd.DataFrame(r19['results'])
new=pd.DataFrame(r23['results'])
frame=pd.concat([old,new],ignore_index=True)
expected={(language,seed,method)
          for language in LANGUAGES for seed in SEEDS for method in METHODS}
required={'language','seed','regime','question','dev_macro_f1','run_protocol_hash',
          'train_samples','strict_train','weak_train','dev_samples'}
check(required.issubset(frame.columns),
      'Required run fields missing: '+str(sorted(required-set(frame.columns))))
check(len(frame)==40,'Expected 40 run records')
check(not frame.duplicated(['language','seed','regime']).any(),
      'Duplicate language/seed/method combinations')
check(set(zip(frame.language,frame.seed,frame.regime))==expected,
      'Seed-language-method grid not complete')
check(frame.question.eq('q2').all(),'Results contain a task other than Q2')
check(frame.dev_macro_f1.between(0,1).all(),'Macro-F1 out of range')
for lang, target in {'en':(5079,267,4812,62), 'ta':(5359,252,5107,54)}.items():
    subset=frame[frame.language==lang]
    for col, value in zip(('train_samples','strict_train','weak_train','dev_samples'),target):
        check(subset[col].eq(value).all(),f'{lang}/{col} has unexpected sample sizes')
for method, protocol in [(m,r19['protocol_sha256']) for m in METHODS[:3]]+[(METHODS[3],r23['protocol_sha256'])]:
    check(frame[frame.regime==method].run_protocol_hash.eq(protocol).all(),
          f'{method} has inconsistent run-protocol hashes')

pivot=frame.pivot(index=['language','seed'],columns='regime',values='dev_macro_f1')
check(not pivot.isna().any().any(),'One or more paired scores are missing')

# Cross-verify final Step 23 descriptive comparisons, without making them the
# primary source for seed values (those come from the 40 run-level records).
if P23COMPARE.is_file():
    prior=pd.read_csv(P23COMPARE)
    check(len(prior)==6,'Step 23 matched comparisons require exactly six rows')
    for r in prior.itertuples(index=False):
        diff=(pivot.loc[r.language,'question_specific_adaptive']-
              pivot.loc[r.language,r.baseline]).sort_index()
        check(int(r.matched_seeds)==5 and
              np.isclose(float(r.mean_paired_dev_macro_f1_difference),diff.mean(),atol=1e-11,rtol=0),
              f'Uploaded Step 23 comparison differs: {r.language}/{r.baseline}')

# Results and all pairwise contrasts are descriptive/exploratory due reuse of
# same tiny internal-dev sets for checkpoint selection and method revisions.
summary=(frame.groupby(['language','regime'],sort=True)
         .agg(n_seeds=('dev_macro_f1','size'),mean_macro_f1=('dev_macro_f1','mean'),
              sd_macro_f1=('dev_macro_f1','std'),
              min_macro_f1=('dev_macro_f1','min'),
              max_macro_f1=('dev_macro_f1','max'))
         .reset_index())
comparisons=[]
for lang in LANGUAGES:
    table=pivot.loc[lang].sort_index()
    for a,b in combinations(METHODS,2):
        diff=(table[a]-table[b]).to_numpy(float)
        low,high=paired_seed_t_ci(diff)
        sd=float(diff.std(ddof=1))
        comparisons.append({
            'language':lang,'method_a':a,'method_b':b,'n_matched_seeds':len(diff),
            'mean_paired_difference_a_minus_b':float(diff.mean()),
            'sd_paired_difference':sd,
            'paired_seed_t_ci95_low_descriptive':low,
            'paired_seed_t_ci95_high_descriptive':high,
            'exact_signflip_two_sided_p':exact_signflip_p(diff),
            'positive_seeds':int((diff>0).sum()),
            'negative_seeds':int((diff<0).sum()),
            'tied_seeds':int((diff==0).sum()),
            'cohens_dz_descriptive':float(diff.mean()/sd) if sd>0 else None,
            'matched_seed_differences':json.dumps([float(v) for v in diff])
        })
tests=pd.DataFrame(comparisons)
check(len(tests)==12,'Expected six comparisons per language')
tests['holm_p_all_12']=holm(tests.exact_signflip_two_sided_p)
tests['significant_holm_0_05']=tests.holm_p_all_12<.05
ranking=summary.copy()
ranking['rank_by_mean_within_language']=(ranking.groupby('language')
                                               .mean_macro_f1.rank(ascending=False,method='min')
                                               .astype(int))

# Create files only after all validation passes.
FIG.mkdir(parents=True,exist_ok=True)
to_csv(summary,'step24_four_method_seed_summary.csv')
to_csv(tests,'step24_twelve_paired_tests.csv')
to_csv(ranking,'step24_method_ranking_descriptive.csv')
to_csv(pivot.reset_index(),'step24_matched_seed_scores.csv')

# Fig 1: means ± seed SD, careful not to display as test confidence intervals.
fig,ax=plt.subplots(figsize=(10.5,5))
x=np.arange(len(METHODS)); width=.36
for j,lang in enumerate(LANGUAGES):
    s=summary.set_index(['language','regime'])
    y=[s.loc[(lang,r),'mean_macro_f1'] for r in METHODS]
    e=[s.loc[(lang,r),'sd_macro_f1'] for r in METHODS]
    ax.bar(x+(j-.5)*width,y,width,yerr=e,capsize=4,
           label='English Q2' if lang=='en' else 'Tamil Q2')
ax.set_xticks(x,[PRETTY[m] for m in METHODS],rotation=12,ha='right')
ax.set_ylabel('Internal development macro-F1 (mean ± seed SD)')
ax.set_ylim(0,1.04)
ax.set_title('Four methods: five matched seeds per language')
ax.legend();ax.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(FIG/'Picture1_Four_Method_Comparison.png',dpi=300);plt.close(fig)

# Fig 2–3: per-language seed traces.
for n,lang in enumerate(LANGUAGES,start=2):
    f=pivot.loc[lang].sort_index()
    fig,ax=plt.subplots(figsize=(9,5))
    for method in METHODS:
        ax.plot(range(5),f[method].values,marker='o',linewidth=1.8,
                label=PRETTY[method])
    ax.set_xticks(range(5),[str(s) for s in SEEDS])
    ax.set_xlabel('Matched random seed')
    ax.set_ylabel('Internal development macro-F1')
    ax.set_title(('English' if lang=='en' else 'Tamil')+' Q2: seed variability')
    ax.set_ylim(max(0,float(f.min().min())-.06),min(1.,float(f.max().max())+.06))
    ax.grid(axis='y',alpha=.2);ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG/f'Picture{n}_{lang.upper()}_Seed_Traces.png',dpi=300)
    plt.close(fig)

# Fig 4–5: revised relative to each of three original baselines, paired CIs.
for n,lang in enumerate(LANGUAGES,start=4):
    part=tests[(tests.language==lang)&
               (tests.method_a=='question_specific_adaptive') | (tests.language==lang)&
               (tests.method_b=='question_specific_adaptive')].copy()
    # Reorient all three differences consistently as revised minus baseline.
    comparisons_for_fig=[]
    for base in METHODS[:3]:
        row=tests[((tests.language==lang)&(tests.method_a==base)&
                   (tests.method_b=='question_specific_adaptive')) |
                  ((tests.language==lang)&(tests.method_a=='question_specific_adaptive')&
                   (tests.method_b==base))].iloc[0]
        sign=1. if row.method_a=='question_specific_adaptive' else -1.
        y=sign*row.mean_paired_difference_a_minus_b
        if sign==1:
            low=row.paired_seed_t_ci95_low_descriptive
            high=row.paired_seed_t_ci95_high_descriptive
        else:
            low=-row.paired_seed_t_ci95_high_descriptive
            high=-row.paired_seed_t_ci95_low_descriptive
        comparisons_for_fig.append((base,y,low,high))
    fig,ax=plt.subplots(figsize=(9,4.5))
    for j,(method,y,low,high) in enumerate(comparisons_for_fig):
        ax.errorbar(y,j,xerr=[[y-low],[high-y]],fmt='o',capsize=4)
    ax.axvline(0,color='gray',linestyle='--')
    ax.set_yticks(range(3),[PRETTY[item[0]] for item in comparisons_for_fig])
    ax.set_xlabel('Question-specific minus baseline macro-F1; paired seed t CI (descriptive)')
    ax.set_title(('English' if lang=='en' else 'Tamil')+' Q2: revised weighting versus baselines')
    fig.tight_layout();fig.savefig(FIG/f'Picture{n}_{lang.upper()}_New_Vs_Old.png',dpi=300,bbox_inches='tight');plt.close(fig)

input_hashes={str(p.relative_to(ROOT)):sha256(p)
              for p in (P19,P20,P23) if p.is_relative_to(ROOT)}
if P23COMPARE.is_file():input_hashes[str(P23COMPARE.relative_to(ROOT))]=sha256(P23COMPARE)
report={
    'project':'QAMIC-Bench',
    'stage':'Step 24 — Four-method matched-seed development statistical validation',
    'status':'COMPLETED',
    'created_utc':datetime.now(timezone.utc).isoformat(),
    'run_records_verified':40,
    'baseline_runs':30,'question_specific_runs':10,
    'languages':list(LANGUAGES),'seeds':list(SEEDS),'methods':list(METHODS),
    'source_protocol_sha256':{'step19':r19['protocol_sha256'],
                              'step23':r23['protocol_sha256']},
    'input_report_sha256':input_hashes,
    'model_training_performed':False,
    'original_uli_test_accessed':False,
    'pairwise_tests':12,
    'exact_signflip_assignments_per_test':32,
    'multiple_comparisons':'Holm correction across all 12 pairwise tests',
    'confidence_intervals':'Descriptive paired t 95% intervals on n=5 matched seeds',
    'method_summary':summary.to_dict(orient='records'),
    'pairwise_statistics':tests.where(pd.notna(tests),None).to_dict(orient='records'),
    'research_limitations':[
      'Model checkpoints were selected using small internal dev sets (English n=62; Tamil n=54).',
      'The question-specific method was developed after examining prior development results; comparisons are exploratory and not independent confirmatory validation.',
      'Five seed repetitions on the same examples are not five independent data sets.',
      'The smallest attainable two-sided exact sign-flip p-value with five nonzero pairs is 0.0625.',
      'Annotator-agreement reliability is not independently adjudicated label accuracy.',
      'No unseen original Uli test evaluation, Hindi Q2, cross-language transfer, or multimodal evaluation was performed.',
      'Method improvements and statistical significance must not be asserted unless supported by these recorded results.'
    ]
}
report_path=OUT/'step24_report.json'
report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print('\nSTEP 24 COMPLETED: all 40 model-run records audited, 12 paired tests calculated.')
print('Four-method mean macro-F1 by language:')
print(summary.pivot(index='regime',columns='language',values='mean_macro_f1').to_string())
print('Significant after Holm correction:',int(tests.significant_holm_0_05.sum()))
print('Upload:',report_path,'and',OUT/'step24_twelve_paired_tests.csv')
