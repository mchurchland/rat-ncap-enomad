"""Rat NCAP epoch-1000 ENOMAD pilot. Requires upstream's pinned CUDA environment."""
import hashlib
import importlib.metadata
import json
import os
import pickle
from pathlib import Path
import signal
import time
import traceback

START = float(os.environ.get('PILOT_ALLOCATION_START', time.time()))
ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / 'config.json').read_text())
OUT = ROOT / 'results' / (os.environ.get('SLURM_JOB_ID', 'local') + os.environ.get('PILOT_ATTEMPT_SUFFIX', ''))
OUT.mkdir(parents=True, exist_ok=False)
STOP = False

def stop(*_):
    global STOP
    STOP = True

signal.signal(signal.SIGUSR1, stop)
signal.signal(signal.SIGTERM, stop)

class Deadline(Exception):
    pass

def elapsed():
    return time.time() - START

def guard(limit):
    if STOP or elapsed() >= limit:
        raise Deadline()

def event(kind, **data):
    row = dict(event=kind, elapsed_seconds=elapsed(), **data)
    with (OUT / 'events.jsonl').open('a') as f:
        f.write(json.dumps(row, allow_nan=False) + '\n')
    print(json.dumps(row), flush=True)

import numpy as np
import torch
import jax
import jax.numpy as jnp
from omegaconf import OmegaConf
import hydra
import composer as cx
import composer.utils.torch as cxt
from mjx_objective import load_checkpoint, EnsembledAgent, MjxEnvContext, save_checkpoint_spec
from utils.logging import Logger
import ENOMAD.core as core
from nomad_bridge import local_search

class Evaluator:
    def __init__(self, checkpoint, config):
        self.cp, self.config = checkpoint, config
        self.batch_size = config['batch_size']
        self.nomad_seed = config['seed']
        self.limit = config['training_cutoff_seconds']
        self.seed = config['optimization_seed']
        self.phase = 'setup'
        self.evals = self.padded = self.steps = self.local_calls = 0
        self.best = -np.inf
        self.best_x = None
        self.agent = checkpoint.initialize_agent()
        actor = self.agent.model.actor
        event('normalization_state', observation_normalizer=repr(self.agent.model.observation_normalizer))
        self.params = dict(actor.named_parameters())
        self.initial = cxt.pack_tensors(self.params, grad_only=True).detach().cpu().numpy().copy()
        mins, maxes = {}, {}
        constrainer = actor.constrainer
        for name, lo, hi in zip(constrainer.names, constrainer.mins, constrainer.maxes):
            mins[name], maxes[name] = lo, hi
        self.lower = np.concatenate([mins.get(n, torch.full_like(p, -torch.inf)).detach().cpu().numpy().ravel()
                                    for n,p in self.params.items() if p.requires_grad])
        self.upper = np.concatenate([maxes.get(n, torch.full_like(p, torch.inf)).detach().cpu().numpy().ravel()
                                    for n,p in self.params.items() if p.requires_grad])
        assert np.all(self.initial >= self.lower) and np.all(self.initial <= self.upper)
        self.ensemble = EnsembledAgent(lambda: hydra.utils.instantiate(checkpoint.agent_config, _convert_='object'))
        base = OmegaConf.load(ROOT / 'rat-ncap/projects/rodent/train/configs/1_train/0_base_es.yaml')
        self.subtasks = OmegaConf.to_container(base.subtasks)
        self.rollouts = len(self.subtasks['target_vx'])
        self.save_initial_spec()
        guard(self.limit)
        self.context = MjxEnvContext(checkpoint.env_config, self.rollouts, 100, Logger(OUT))
        self.context.initialize(config['seed'], self.batch_size, self.ensemble)
        self.context.params, self.context.buffers = self.ensemble.initial_state(
            self.batch_size * self.rollouts, checkpoint.model_state_dict)
        self.base_buffers = {k:v.detach().clone() for k,v in self.context.buffers.items()}
        self.base_state = self.context.last_state
        self.subtask_values = cx.tile_value({k:jnp.array(v) for k,v in self.subtasks.items()}, self.batch_size)
        self.seen_horizons = set()
        self.save('initial', self.initial)
        np.savez(OUT / 'parameters.npz', initial=self.initial, lower=self.lower, upper=self.upper)
        (OUT / 'parameter-layout.json').write_text(json.dumps([
            dict(name=n, shape=list(p.shape), trainable=p.requires_grad) for n,p in self.params.items()], indent=2))

    def save_initial_spec(self):
        cp = self.cp
        save_checkpoint_spec(OUT / 'checkpoint', env_config=cp.env_config,
            agent_config=cp.agent_config, subtask_space=cp.subtask_space,
            observation_space=cp.observation_space, action_space=cp.action_space)
        self.save('initial', self.initial)

    def scalar_reference(self, x):
        # A genuine one-candidate simulator shape, compiled only for the smoke test.
        names = ['batch_size', 'context', 'base_buffers', 'base_state', 'subtask_values']
        saved = {n:getattr(self,n) for n in names}
        try:
            self.batch_size = 1
            self.context = MjxEnvContext(self.cp.env_config, self.rollouts, 100, Logger(OUT))
            self.context.initialize(self.config['seed'], 1, self.ensemble)
            self.context.params, self.context.buffers = self.ensemble.initial_state(
                self.rollouts, self.cp.model_state_dict)
            self.base_buffers = {k:v.detach().clone() for k,v in self.context.buffers.items()}
            self.base_state = self.context.last_state
            self.subtask_values = {k:jnp.array(v) for k,v in self.subtasks.items()}
            return self(x)
        finally:
            for n,v in saved.items():
                setattr(self,n,v)

    def save(self, name, x):
        with torch.no_grad():
            cxt.unpack_tensors(torch.as_tensor(x, dtype=torch.float32, device='cuda'), self.params, grad_only=True)
            self.agent.model.actor.constrainer.constrain()
            path = OUT / 'checkpoint' / (name + '.pt')
            temp = path.with_suffix('.tmp')
            torch.save(self.agent.model.state_dict(), temp)
            temp.replace(path)
            if name in ('initial', 'best', 'final'):
                last = path.parent / 'last.pt'
                temp_last = path.parent / 'last.tmp'
                torch.save(self.agent.model.state_dict(), temp_last)
                temp_last.replace(last)
                with (path.parent / 'last_epoch.pkl').open('wb') as f:
                    pickle.dump(self.cp.epoch, f)
            np.save(OUT / (name + '.npy'), x)

    def __call__(self, x):
        return float(self.batch(np.asarray(x)[None])[0])

    @torch.no_grad()
    def batch(self, xs, horizon=100):
        results = []
        for offset in range(0, len(xs), self.batch_size):
            guard(self.limit)
            chunk = np.asarray(xs[offset:offset+self.batch_size], dtype=np.float32)
            if not np.isfinite(chunk).all():
                raise FloatingPointError('Nonfinite candidate')
            if np.any(chunk < self.lower - 1e-6) or np.any(chunk > self.upper + 1e-6):
                raise ValueError('Candidate violates native constraints')
            n = len(chunk)
            padded = np.concatenate([chunk, np.repeat(chunk[:1], self.batch_size-n, axis=0)])
            context = self.context
            context.buffers = {k:v.clone() for k,v in self.base_buffers.items()}
            packed = torch.tensor(padded, device='cuda').repeat_interleave(self.rollouts, dim=0)
            params = cxt.unpack_tensors(packed, context.params, grad_only=True)
            roundtrip = cxt.pack_tensors(params, grad_only=True, batch_dims=1)
            torch.testing.assert_close(roundtrip, packed, rtol=0, atol=0)
            torch.manual_seed(self.seed)
            self.ensemble.set_state(params=params, buffers=context.buffers)
            self.ensemble.constrain()
            # Native constraint application must agree with the CPU bounds.
            torch.testing.assert_close(cxt.pack_tensors(self.ensemble.params, grad_only=True, batch_dims=1), packed,
                                       rtol=0, atol=1e-6)
            self.ensemble.reset()
            keys = jax.random.split(jax.random.key(self.seed), self.rollouts)
            keys = jnp.tile(keys, self.batch_size)
            t0 = time.perf_counter()
            step = context.env_reset_batch(self.base_state, keys, subtask=self.subtask_values)
            jax.block_until_ready(step)
            reset_seconds = time.perf_counter() - t0
            returns = torch.zeros(self.batch_size * self.rollouts, device='cuda')
            alive = torch.zeros_like(returns)
            forward_velocity = torch.zeros_like(returns)
            first_step_seconds = None
            for t in range(horizon):
                guard(self.limit)
                t1 = time.perf_counter()
                actions = self.ensemble.test_step(cxt.jax_to_torch(step.observation))
                step = context.env_step_batch(step.state, cxt.torch_to_jax(actions))
                self.steps += self.batch_size * self.rollouts
                returns += cxt.jax_to_torch(step.reward) / horizon
                alive += cxt.jax_to_torch(~step.terminated)
                forward_velocity += cxt.jax_to_torch(step.state.mjx_data.qvel[:, 0]) / horizon
                if t == 0:
                    torch.cuda.synchronize()
                    first_step_seconds = time.perf_counter() - t1
            values = returns.reshape(self.batch_size, self.rollouts).mean(1).cpu().numpy()[:n]
            duration = time.perf_counter() - t0
            if not np.isfinite(values).all():
                raise FloatingPointError('Nonfinite return')
            self.evals += n
            self.padded += self.batch_size-n
            first = horizon not in self.seen_horizons
            self.seen_horizons.add(horizon)
            for x, value in zip(chunk, values):
                if self.phase in ('evolution', 'local') and value > self.best:
                    self.best, self.best_x = float(value), x.copy()
                    self.save('best', self.best_x)
                    self.save(f'incumbent-{self.evals}', self.best_x)
            event('batch', phase=self.phase, seed=self.seed, horizon=horizon,
                  objective_evaluations=self.evals, padded_evaluations=self.padded,
                  simulator_steps=self.steps, batch_size=n, executed_batch_size=self.batch_size,
                  returns=values.tolist(),
                  returns_by_target=returns.reshape(self.batch_size,self.rollouts).cpu().numpy()[:n].tolist(),
                  mean_root_forward_velocity=forward_velocity.reshape(self.batch_size,self.rollouts).cpu().numpy()[:n].tolist(),
                  best_return=float(self.best) if np.isfinite(self.best) else None,
                  duration_seconds=duration, reset_seconds=reset_seconds,
                  first_step_seconds=first_step_seconds, first_call_for_horizon=first,
                  nonterminated_fraction=float(alive.mean().cpu())/horizon)
            results.extend(values)
        return np.asarray(results)

class PilotEA(core.ENOMAD):
    def _make_offspring(self, *args, **kwargs):
        # Keep original crossover and random-reset coordinates, then enforce native bounds.
        offspring = super()._make_offspring(*args, **kwargs)
        return np.clip(offspring, self.obj.lower, self.obj.upper)


def main():
    assert torch.cuda.is_available(), 'GPU required; CPU rollout fallback is forbidden'
    torch.set_default_device('cuda')
    assert all(d.platform == 'gpu' for d in jax.devices()), 'JAX GPU required'
    versions = {p:importlib.metadata.version(p) for p in
                ['torch','jax','mujoco','mujoco-mjx','equinox','numpy','pynomadbbo']}
    event('start', config=CFG, versions=versions, devices=[str(d) for d in jax.devices()],
          gpu=torch.cuda.get_device_name(0))
    (OUT / 'config.json').write_text(json.dumps(CFG, indent=2))
    cpdir = ROOT / 'rat-ncap' / CFG['checkpoint']
    cp = load_checkpoint(cpdir, epoch=CFG['epoch'], seed=CFG['seed'])
    event('checkpoint_loaded', epoch=cp.epoch,
          sha256=hashlib.sha256((cpdir/'1000.pt').read_bytes()).hexdigest())
    ev = Evaluator(cp, CFG)
    core._nomad_local_search = local_search
    initial = ev.initial.copy()
    eval_rows = []
    def compare(label, x, seeds):
        ev.phase = label
        for seed in seeds:
            ev.seed = seed
            value = float(ev.batch(x[None], horizon=200)[0])
            eval_rows.append(dict(controller=label, seed=seed, mean_step_return=value))
            (OUT/'evaluations.json').write_text(json.dumps(eval_rows, indent=2))
    try:
        # Identical seeds in singleton and block calls; padded slots never become objective evaluations.
        ev.phase = 'smoke'
        a = ev.scalar_reference(initial)
        b = ev.batch(np.repeat(initial[None], 4, axis=0))
        repeated = ev.batch(np.repeat(initial[None], 4, axis=0))
        np.testing.assert_allclose(b, a, rtol=0, atol=CFG['gpu_agreement_atol'])
        np.testing.assert_allclose(repeated, b, rtol=0, atol=CFG['gpu_agreement_atol'])
        event('rollout_smoke_passed', scalar_return=a, batched_returns=b.tolist(),
              repeated_batched_returns=repeated.tolist(), agreement_atol=CFG['gpu_agreement_atol'],
              max_scalar_batch_difference=float(np.max(np.abs(b-a))),
              pooled_batch_standard_deviation=float(np.std(np.concatenate([b,repeated]),ddof=1)),
              pack_unpack=True, native_constraints=True)
        a = float(b[0])  # Optimize on the normal fixed-four execution shape.
        ev.best, ev.best_x = a, initial.copy()
        ev.save('best', initial)
        ev.phase = 'evolution'
        smoke = PilotEA('EA', 2, objective_fn=ev, init_vec=initial,
                        subset_size=min(4, len(initial)), bounds=CFG['local_half_width'],
                        max_bb_eval=4, n_mutate_coords=1, low=float(initial.min()),
                        high=float(initial.max()), use_ray=False, seed=CFG['seed'])
        smoke_best, smoke_x = smoke.step_pure()
        measured_smoke_best = ev(smoke_x)
        np.testing.assert_allclose(measured_smoke_best, smoke_best, rtol=0, atol=CFG['gpu_agreement_atol'])
        assert smoke_best >= a - CFG['gpu_agreement_atol'], 'NOMAD maximize sign or incumbent retention failed'
        assert ev.local_calls == 2 and smoke.generation == 2
        event('enomad_smoke_passed', local_calls=ev.local_calls,
              population_size=2, subset_size=min(4,len(initial)), max_bb_eval=4,
              objective_sign_verified=True, best_return=measured_smoke_best)
        compare('initial_fixed', initial, CFG['evaluation_seeds'])
        compare('initial_heldout', initial, CFG['heldout_seeds'])
        ev.seed = CFG['optimization_seed']
        # All members descend from the published controller, never a scratch population.
        opt = PilotEA('EA', CFG['population_size'], objective_fn=ev, init_vec=initial,
              subset_size=min(CFG['subset_size'], len(initial)), bounds=CFG['local_half_width'],
              max_bb_eval=CFG['max_bb_eval'], n_mutate_coords=CFG['mutation_coords'],
              low=float(initial.min()), high=float(initial.max()), use_ray=False, seed=CFG['seed'])
        opt._best_fit, opt._best_x = a, initial.copy()
        ev.phase = 'evolution'
        # Evaluate offspring before refinement to distinguish evolutionary from local gains.
        while True:
            guard(CFG['training_cutoff_seconds'])
            ev.phase = 'evolution'
            before_evolution = ev.best
            fits = ev.batch(opt.pop)
            before_local = ev.best
            idx = int(fits.argmax())
            if fits[idx] > opt._best_fit:
                opt._best_fit, opt._best_x = float(fits[idx]), opt.pop[idx].copy()
            calls = ev.local_calls
            best, x = opt.step_pure()
            assert ev.local_calls > calls, 'ENOMAD must execute genuine NOMAD local refinement'
            assert np.all(opt.pop >= ev.lower) and np.all(opt.pop <= ev.upper)
            event('generation', generation=opt.generation-1, best_return=ev.best,
                  evolutionary_best_gain=before_local-before_evolution,
                  local_best_gain=ev.best-before_local, local_calls=ev.local_calls,
                  objective_evaluations=ev.evals)
            if opt.generation == 2:
                event('enomad_update_smoke_passed', genuine_nomad_calls=ev.local_calls)
            np.savez(OUT/'optimizer-state.npz', population=opt.pop, best=ev.best_x,
                     generation=opt.generation, rng_state=json.dumps(opt.rng.bit_generator.state))
    except Deadline:
        event('optimization_stopped', reason='deadline_or_signal')
    finally:
        if ev.best_x is not None:
            ev.save('final', ev.best_x)
        # Finalization has a separate deadline; signal handling still stops promptly.
    if ev.best_x is not None and not STOP:
        ev.limit = CFG['finalization_cutoff_seconds']
        try:
            compare('final_fixed', ev.best_x, CFG['evaluation_seeds'])
            compare('final_heldout', ev.best_x, CFG['heldout_seeds'])
        except Deadline:
            event('final_evaluation_incomplete')
    event('finished', training_best_return=float(ev.best) if np.isfinite(ev.best) else None, evaluations=ev.evals,
          padded=ev.padded, simulator_steps=ev.steps)

if __name__ == '__main__':
    try:
        main()
    except BaseException:
        (OUT/'failure.txt').write_text(traceback.format_exc())
        raise
