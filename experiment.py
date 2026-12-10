"""Five-hour ENOMAD feasibility run: multiseed training, validation selection, fresh testing."""
import hashlib
import json
import traceback
import numpy as np
import torch
import jax
from evaluator import ROOT, OUT, CFG, Evaluator, PilotEA, Deadline, guard, event, load_checkpoint, core
from nomad_bridge import local_search

class Objective:
    def __init__(self, ev):
        self.ev=ev;self.lower=ev.lower;self.upper=ev.upper
        self.batch_size=ev.batch_size;self.nomad_seed=CFG['seed']
        self.local_calls=0;self.phase='evolution';self.evaluations=0
        self.best=-np.inf;self.best_x=None
    def __call__(self,x): return float(self.batch(np.asarray(x)[None])[0])
    def batch(self,xs):
        returns=[]
        self.ev.phase='multiseed_training_rollout'
        for seed in CFG['training_seeds']:
            self.ev.seed=seed
            returns.append(self.ev.batch(xs))
        scores=np.asarray(returns).mean(axis=0)
        self.evaluations+=len(xs)
        for x,value in zip(xs,scores):
            if value>self.best:
                self.best=float(value);self.best_x=x.copy()
                self.ev.save('training-best',self.best_x)
        event('aggregate_training',phase=self.phase,objective_evaluations=self.evaluations,
              seed_rollout_evaluations=self.ev.evals,simulator_steps=self.ev.steps,
              scores=scores.tolist(),best_return=self.best)
        return scores

class EA(PilotEA):
    def _NOMAD_search(self):
        fits=super()._NOMAD_search()
        self.refined=self.pop.copy()
        return fits

def main():
    assert torch.cuda.is_available()
    torch.set_default_device('cuda')
    assert all(d.platform=='gpu' for d in jax.devices())
    cp=load_checkpoint(ROOT/'rat-ncap'/CFG['checkpoint'],epoch=CFG['epoch'],seed=CFG['seed'])
    event('start',config=CFG,gpu=torch.cuda.get_device_name(0),source_epoch=cp.epoch,
          source_sha256=hashlib.sha256((ROOT/'rat-ncap'/CFG['checkpoint']/'1000.pt').read_bytes()).hexdigest())
    (OUT/'config.json').write_text(json.dumps(CFG,indent=2)+'\n')
    ev=Evaluator(cp,CFG);obj=Objective(ev);core._nomad_local_search=local_search
    initial=ev.initial.copy();selected=initial.copy();selected_val=None
    evaluations=[];validation_history=[]
    def evaluate(label,x,seeds,horizon=200):
        values=[];ev.phase=label
        for seed in seeds:
            ev.seed=seed
            value=float(ev.batch(x[None],horizon=horizon)[0]);values.append(value)
            evaluations.append(dict(controller=label,seed=seed,mean_step_return=value,horizon=horizon))
            (OUT/'evaluations.json').write_text(json.dumps(evaluations,indent=2)+'\n')
        return float(np.mean(values))
    error=None
    try:
        # One scalar-shape check and two normal-shape repeats, preserving recorded tolerance.
        ev.phase='smoke';ev.seed=101
        a=ev.scalar_reference(initial)
        b=ev.batch(np.repeat(initial[None],ev.batch_size,axis=0))
        c=ev.batch(np.repeat(initial[None],ev.batch_size,axis=0))
        np.testing.assert_allclose(b,a,rtol=0,atol=CFG['gpu_agreement_atol'])
        np.testing.assert_allclose(c,b,rtol=0,atol=CFG['gpu_agreement_atol'])
        event('rollout_smoke_passed',scalar_return=a,batched_returns=b.tolist(),repeat_returns=c.tolist(),atol=CFG['gpu_agreement_atol'])
        obj.phase='smoke'
        baseline=float(obj(initial))
        smoke=EA('EA',2,objective_fn=obj,init_vec=initial,subset_size=4,bounds=CFG['local_half_width'],
                 max_bb_eval=4,n_mutate_coords=1,low=float(initial.min()),high=float(initial.max()),use_ray=False,seed=CFG['seed'])
        score,x=smoke.step_pure()
        np.testing.assert_allclose(obj(x),score,rtol=0,atol=CFG['gpu_agreement_atol'])
        event('enomad_smoke_passed',genuine_local_calls=obj.local_calls)
        selected_val=evaluate('initial_validation',initial,CFG['validation_seeds'])
        ev.save('selected',selected)
        validation_history.append(dict(generation=0,candidate=selected_val,selected=selected_val,accepted=True))
        validated={initial.tobytes()}
        opt=EA('EA',CFG['population_size'],objective_fn=obj,init_vec=initial,
               subset_size=CFG['subset_size'],bounds=CFG['local_half_width'],max_bb_eval=CFG['max_bb_eval'],
               n_mutate_coords=CFG['mutation_coords'],low=float(initial.min()),high=float(initial.max()),use_ray=False,seed=CFG['seed'])
        opt._best_fit=baseline;opt._best_x=initial.copy()
        while True:
            guard(CFG['training_cutoff_seconds'])
            obj.phase='evolution';before=obj.best
            fits=obj.batch(opt.pop);after_evo=obj.best
            if float(fits.max())>opt._best_fit:
                opt._best_fit=float(fits.max());opt._best_x=opt.pop[int(fits.argmax())].copy()
            obj.phase='local';opt.step_pure()
            candidate=opt.refined[int(opt._last_fits.argmax())].copy()
            generation=opt.generation-1
            if candidate.tobytes() not in validated:
                candidate_val=evaluate(f'validation_generation_{generation}',candidate,CFG['validation_seeds'])
                accepted=candidate_val>selected_val+CFG['validation_min_gain']
                if accepted:
                    selected_val=candidate_val;selected=candidate.copy()
                    ev.save('selected',selected);ev.save(f'selected-generation-{generation}',selected)
                validated.add(candidate.tobytes())
                validation_history.append(dict(generation=generation,candidate=candidate_val,selected=selected_val,accepted=bool(accepted)))
                (OUT/'validation.json').write_text(json.dumps(validation_history,indent=2)+'\n')
                event('validation',**validation_history[-1])
            event('generation',generation=generation,best_training=obj.best,selected_validation=selected_val,
                  evolutionary_best_gain=after_evo-before,local_best_gain=obj.best-after_evo,
                  objective_evaluations=obj.evaluations,local_calls=obj.local_calls)
            np.savez(OUT/'optimizer-state.npz',population=opt.pop,best_training=obj.best_x,selected=selected,
                     generation=opt.generation,rng_state=json.dumps(opt.rng.bit_generator.state))
    except Deadline:
        event('training_stopped',reason='deadline_or_signal')
    except Exception:
        error=traceback.format_exc();(OUT/'training-error.txt').write_text(error)
        event('training_failed',error=error)
    finally:
        ev.save('final',selected)
    # Test seeds 401-406 have never been used for training or checkpoint selection.
    ev.limit=CFG['finalization_cutoff_seconds']
    try:
        for seed in CFG['fresh_test_seeds']:
            evaluate('original_fresh_test',initial,[seed])
            evaluate('selected_fresh_test',selected,[seed])
    except Deadline:
        event('fresh_test_incomplete')
    event('finished',best_training=obj.best if np.isfinite(obj.best) else None,
          initial_multiseed_training=baseline if 'baseline' in locals() else None,
          selected_validation=selected_val,objective_evaluations=obj.evaluations,
          seed_rollout_evaluations=ev.evals,padded=ev.padded,simulator_steps=ev.steps,
          training_error=error)

if __name__=='__main__':
    try: main()
    except BaseException:
        (OUT/'failure.txt').write_text(traceback.format_exc());raise
