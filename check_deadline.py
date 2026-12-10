import numpy as np
from nomad_bridge import local_search
class Deadline(Exception): pass
class F:
    lower=np.full(3,-1.);upper=np.full(3,1.);batch_size=4;nomad_seed=42;local_calls=0;fail=True
    def batch(self,x):
        if self.fail: raise Deadline('simulated deadline inside rollout')
        return -np.sum(x*x,axis=1)
    def __call__(self,x): return float(self.batch(x[None])[0])
f=F()
try: local_search(f,np.zeros(3),np.zeros(3),np.arange(3),8,bounds=.1)
except Deadline: pass
else: raise AssertionError('Deadline lost')
f.fail=False
x,score=local_search(f,np.full(3,.5),np.full(3,.5),np.arange(3),16,bounds=.5)
assert np.isfinite(score) and score > -.75
print('PASS: callback deadline propagated safely; a subsequent genuine NOMAD search succeeded.')
