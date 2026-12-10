"""CPU-only tests of installed block binding, maximize sign, bounds and EA updates."""
import json
import importlib.metadata
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))
import ENOMAD.core as core
from nomad_bridge import local_search
class Sphere:
    lower=np.full(6,-1.)
    upper=np.full(6,1.)
    batch_size=4
    nomad_seed=42
    local_calls=0
    phase='test'
    sizes=[]
    def batch(self, xs):
        assert np.all(xs>=self.lower) and np.all(xs<=self.upper)
        self.sizes.append(len(xs))
        return -np.sum(xs**2,axis=1)
    def __call__(self,x):
        return float(self.batch(x[None])[0])
f=Sphere()
x=np.full(6,.5)
y,fit=local_search(f,x,x,np.arange(6),64,bounds=1.)
assert fit > f(x), (fit, f(x))
np.testing.assert_allclose(fit,f(y))
core._nomad_local_search=local_search
opt=core.ENOMAD('EA',4,objective_fn=f,init_vec=x,subset_size=4,bounds=.4,
                max_bb_eval=24,use_ray=False,seed=42,n_mutate_coords=1,low=-1,high=1)
a,_=opt.step_pure()
b,_=opt.step_pure()
assert b >= a and f.local_calls >= 9
print(json.dumps(dict(version=importlib.metadata.version('pynomadbbo'),
      observed_block_sizes=f.sizes, start=f(x), final=fit, ea_best=b, passed=True)))
