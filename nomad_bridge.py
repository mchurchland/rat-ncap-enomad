"""Persistent in-process PyNomad blocks; NOMAD minimizes negative fitness."""
import numpy as np
import PyNomad


def local_search(fitness, x0, full_x, ind, max_bb_eval, bounds=None, lb=None, ub=None):
    # Preserve ENOMAD random subset selection; omit coordinates fixed by native constraints.
    lo = np.maximum(x0 - bounds, fitness.lower[ind])
    hi = np.minimum(x0 + bounds, fitness.upper[ind])
    active = lo < hi
    ind, x0, lo, hi = ind[active], x0[active], lo[active], hi[active]
    if not len(ind):
        return full_x.copy(), fitness(full_x)
    fitness.phase = 'local'
    fitness.local_calls += 1
    callback_error = None
    def callback(block):
        nonlocal callback_error
        points = [block.get_x(i) for i in range(block.size())]
        candidates = np.repeat(full_x[None], len(points), axis=0)
        candidates[:, ind] = [[p.get_coord(j) for j in range(len(ind))] for p in points]
        if callback_error is not None:
            for point in points:
                point.setBBO(b'1e20')
            return [0] * len(points)
        try:
            values = fitness.batch(candidates)
            if not np.isfinite(values).all():
                raise FloatingPointError('Nonfinite rollout fitness')
        except Exception as error:
            # Never unwind a Python exception through the PyNomad/C++ callback.
            # Let its bounded evaluation loop exit, then raise on the Python side.
            callback_error = error
            for point in points:
                point.setBBO(b'1e20')
            return [0] * len(points)
        for p, value in zip(points, values):
            if not np.isfinite(value):
                raise FloatingPointError('Nonfinite rollout fitness')
            p.setBBO(str(-float(value)).encode())
        # These are evaluation success flags, never the objective values.
        return [1] * len(points)
    result = PyNomad.optimize(callback, x0.tolist(), lo.tolist(), hi.tolist(), [
        'BB_OUTPUT_TYPE OBJ', 'DISPLAY_DEGREE 0',
        f'BB_MAX_BLOCK_SIZE {fitness.batch_size}', f'MAX_BB_EVAL {max_bb_eval}',
        f'SEED {fitness.nomad_seed}', f'MAX_EVAL {max_bb_eval * 3}',
    ])
    if callback_error is not None:
        raise callback_error
    out = full_x.copy()
    best = np.asarray(result['x_best'])
    if best.size == ind.size:
        out[ind] = best
        return out, -float(result['f_best'])
    return full_x.copy(), fitness(full_x)
