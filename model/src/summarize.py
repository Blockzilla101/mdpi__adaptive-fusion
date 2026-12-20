"""Summarize runs/<name>/metrics.json. Video-level metrics are the primary comparison."""
import csv, glob, json, re, sys
from pathlib import Path
import numpy as np

by = sys.argv[sys.argv.index('--by') + 1] if '--by' in sys.argv else 'video'
if by not in {'video','window','f1'}: raise SystemExit('--by must be video, window, or f1')
rows=[]
for path in sorted(glob.glob('runs/*/metrics.json')):
    m=json.loads(Path(path).read_text()); v=m.get('val')
    if not v: continue
    h=m.get('hyper',{}); sc=m.get('scenarios',{})
    rows.append(dict(run=Path(path).parent.name,task=m.get('task'),fold=m.get('fold'),seed=h.get('seed'),
        window=m.get('window_s',h.get('window_s')),stride=m.get('stride_s',h.get('stride_s')),modalities='+'.join(m.get('modalities',[])),
        selected_epoch=m.get('selected_epoch'),window_acc=v.get('accuracy'),window_f1=v.get('macro_f1'),
        balanced_acc=v.get('balanced_accuracy'),video_acc=v.get('video_accuracy'),
        video_f1=v.get('video_macro_f1'),video_balanced=v.get('video_balanced_accuracy'),
        n_videos=v.get('n_videos'),parameters=m.get('parameters'),
        only_eeg=sc.get('only_eeg',{}).get('accuracy'),without_eeg=sc.get('without_eeg',{}).get('accuracy')))
key={'video':'video_acc','window':'window_acc','f1':'video_f1'}[by]
rows.sort(key=lambda x: -(x[key] if x[key] is not None else -1))
def fmt(x): return '-' if x is None else f'{x:.3f}'
print(f'\nRanked by {by} accuracy/F1 (video-level is the primary endpoint; chance level varies by task and is recorded in metrics.json)')
print(f"{'run':<28} {'task':<8} {'fold':>4} {'seed':>4} {'win/str':>10} {'modalities':<17} {'win acc':>8} {'win F1':>7} {'video acc':>10} {'video F1':>8} {'v-bal':>7} {'params':>9}")
for r in rows:
    print(f"{r['run']:<28} {str(r['task']):<8} {str(r['fold']):>4} {str(r['seed']):>4} {str(r['window'])+'/'+str(r['stride']):>10} {r['modalities']:<17} {fmt(r['window_acc']):>8} {fmt(r['window_f1']):>7} {fmt(r['video_acc']):>10} {fmt(r['video_f1']):>8} {fmt(r['video_balanced']):>7} {str(r['parameters']):>9}")
# Aggregate repeated seeds per same fold/config as mean +/- SD; different folds remain distinct.
groups={}
for r in rows:
    match=re.match(r'^(.*)_s(\d+)$',r['run'])
    if match: groups.setdefault(match.group(1),[]).append(r)
if groups:
    print('\nRepeated training seeds (same participant fold if split-seed was held fixed):')
    for name,rs in sorted(groups.items()):
        vals=np.array([r['video_acc'] for r in rs if r['video_acc'] is not None])
        if len(vals): print(f'  {name}: video acc {vals.mean():.3f} +/- {vals.std(ddof=0):.3f} (n={len(vals)})')
validation_groups = {}
for r in rows:
    m = re.match(r'^validate_(valence|emotion|binary)(?:_(.*?))?_w(\d+)s(\d+)_f(\d+)_s\d+$', r['run'])
    if m and r['video_acc'] is not None:
        task, tag, window, stride, fold = m.group(1), (m.group(2) or 'default'), int(m.group(3)), int(m.group(4)), int(m.group(5))
        validation_groups.setdefault((task, tag, window, stride), []).append(r)
for (task, tag, window, stride), vr in sorted(validation_groups.items()):
    vals = np.array([r['video_acc'] for r in vr], dtype=float)
    print(f"\\nRepeated 5-fold validation, {task}/{tag}, window {window}s/{stride}s: video accuracy {vals.mean():.3f} +/- {vals.std(ddof=0):.3f} across {len(vals)} fold/seed runs")
    for fold in sorted({r['fold'] for r in vr}):
        fv = np.array([r['video_acc'] for r in vr if r['fold'] == fold], dtype=float)
        print(f"  fold {fold}: {fv.mean():.3f} +/- {fv.std(ddof=0):.3f} across {len(fv)} seeds")
if rows:
    with open('runs/summary.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('\nwrote runs/summary.csv')
else:
    if glob.glob('runs/tune_*/tune_results.json') or glob.glob('runs/refine_*/tune_results.json'):
        print('No root-level validation runs; native tuning results are listed below.')
    else:
        print('No finished validation runs found.')

# Native --tune jobs write tune_results.json rather than a root-level metrics.json.
for path in sorted(glob.glob('runs/*/tune_results.json')):
    result = json.loads(Path(path).read_text())
    metric = result[0].get('selection_metric', 'window_macro_f1') if result else 'window_macro_f1'
    print(f"\nHyperparameter search: {Path(path).parent.name} (ranked by INNER {metric})")
    for r in result[:5]:
        metric = r.get('selection_metric', 'window_macro_f1')
        score = r.get('inner_score', r.get('inner_macro_f1', 0.0))
        outer_acc = r.get('val_video_accuracy', r.get('val_accuracy', 0.0))
        vf1 = r.get('inner_video_macro_f1')
        vf1_text = f'{vf1:.3f}' if vf1 is not None else 'n/a (not saved by this search version)'
        print(f"  trial {r['trial']:>2}: inner {metric}={score:.3f}; inner video-F1={vf1_text}; outer video accuracy (info only)={outer_acc:.3f}; {r['config'] or '(baseline)'}")
    if result:
        print(f"  selected configuration: {result[0]['config'] or '(baseline)'}")
