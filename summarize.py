import json
from pathlib import Path
import statistics as st
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(sys.argv[1]);events=[]
if (p/'events.jsonl').exists(): events=[json.loads(x) for x in (p/'events.jsonl').read_text().splitlines()]
rows=json.loads((p/'evaluations.json').read_text()) if (p/'evaluations.json').exists() else []
original={r['seed']:r['mean_step_return'] for r in rows if r['controller']=='original_fresh_test'}
selected={r['seed']:r['mean_step_return'] for r in rows if r['controller']=='selected_fresh_test'}
seeds=sorted(original.keys()&selected.keys());diffs=[selected[s]-original[s] for s in seeds]
lines=['# Five-hour ENOMAD feasibility report','','Decision rule fixed before running: fresh-test mean gain above 0.005 and improvement on at least four of six seeds. This is a practical pilot criterion, not a statistical superiority test.','',
       '| Fresh seed | Original epoch 1000 | Selected ENOMAD | Change |','|---|---:|---:|---:|']
for seed,diff in zip(seeds,diffs): lines.append(f'| {seed} | {original[seed]:.8f} | {selected[seed]:.8f} | {diff:+.8f} |')
if len(seeds)==6:
    gain=st.mean(diffs);wins=sum(d>0 for d in diffs);useful=gain>0.005 and wins>=4
    lines += ['',f'Original mean: {st.mean(original.values()):.8f}; selected mean: {st.mean(selected.values()):.8f}; mean change: {gain:+.8f}; improved seeds: {wins}/6.', '',
              'Result: practical evidence of usefulness in this pilot; replication is needed.' if useful else 'Result: no useful improvement established within this five-hour budget. More identical optimization is not supported by this result.']
else: lines += ['',f'Final evaluation incomplete: {len(seeds)}/6 pairs. No efficacy conclusion.']
for name in ['training-error.txt','failure.txt']:
    if (p/name).exists():lines += ['',f'Failure recorded in {name}:',(p/name).read_text()]
finished=next((e for e in reversed(events) if e['event']=='finished'),None)
if finished: lines += ['', 'Counters and completion record:', '```json',json.dumps(finished,indent=2),'```']
lines += ['',f"Completed evolutionary generations: {sum(e['event']=='generation' for e in events)}.",'',
          'Architecture, six target speeds, reward, MJX/Warp environment and original horizons were preserved. Training averages seeds 101–103. Validation uses previously inspected seeds 201–203 and 301–303. Fresh tests 401–406 were reserved until optimization ended. One run cannot establish superiority over published ARS training.']
(p/'report.md').write_text('\n'.join(lines)+'\n')
training=[e for e in events if e['event']=='aggregate_training']
if training:
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for ax,key,label in zip(axs,['elapsed_seconds','objective_evaluations'],['Allocation wall time (s)','Aggregate training objective evaluations']):
        ax.step([e[key] for e in training],[e['best_return'] for e in training],where='post');ax.set(xlabel=label,ylabel='Best 3-seed training return',xlim=(0,None))
    fig.tight_layout();fig.savefig(p/'training-progress.png',dpi=160);plt.close(fig)
validations=[e for e in events if e['event']=='validation']
if validations:
    plt.step([e['elapsed_seconds'] for e in validations],[e['selected'] for e in validations],where='post')
    plt.xlabel('Allocation wall time (s)');plt.ylabel('Selected 200-step validation mean');plt.tight_layout();plt.savefig(p/'validation-progress.png',dpi=160)
