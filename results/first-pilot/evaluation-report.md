# Matched 200-step evaluation: epoch 1000 versus ENOMAD best

Evaluation only; no optimization. Original task, six target speeds, same seeds for both controllers.

| Group | Seed | Original | ENOMAD best | Difference |
|---|---|---:|---:|---:|
| fixed | 201 | 0.84762025 | 0.84124583 | -0.00637442 |
| fixed | 202 | 0.82873869 | 0.85965270 | +0.03091401 |
| fixed | 203 | 0.84621382 | 0.83849829 | -0.00771552 |

fixed: mean paired change +0.00560802 across 3 seeds.

| Group | Seed | Original | ENOMAD best | Difference |
|---|---|---:|---:|---:|
| heldout | 301 | 0.85679054 | 0.83251399 | -0.02427655 |
| heldout | 302 | 0.84461904 | 0.82394457 | -0.02067447 |
| heldout | 303 | 0.83388650 | 0.82389200 | -0.00999451 |

heldout: mean paired change -0.01831518 across 3 seeds.


A single run and three seeds per group cannot establish superiority over published ARS training. Fixed-seed GPU numerical variation was observed in the pilot. Missing pairs are not extrapolated.
