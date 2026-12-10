# ENOMAD fine-tuning for Rat NCAP

This independent experiment starts from the published epoch-1000, seed-2 flexor/extensor controller in [Rat NCAP](https://github.com/rat-ncap/rat-ncap). ENOMAD uses an evolutionary population and NOMAD/MADS local search over random parameter subsets to fine-tune the controller. The simulator, controller architecture, reward and six target speeds come from Rat NCAP.

## What happened

On six simulation seeds held back until the end, mean reward per control step increased from **0.83444 to 0.84052**. Five of the six paired scores improved. This was one optimization run with **4 h 35 min of additional L40S time**. Continuing ARS for the same time could produce an equal or larger gain. An earlier single-seed pilot scored lower on all three of its held-out seeds.

- [One-page PDF](author-note/rat-ncap-enomad.pdf) and [paired scores](results/307917/report.md)
- [Raw evaluations](results/307917/evaluations.json), [event log](results/307917/events.jsonl) and [saved controllers](results/307917/checkpoint)
- [Training progress](results/307917/training-progress.png), [validation decisions](results/307917/validation.json) and [first pilot results](results/first-pilot/evaluation-report.md)

## How the controller was selected

The optimizer averaged 100-step rollouts over training seeds 101–103. Each generation's best candidate was evaluated for 200 steps on six previously inspected validation seeds (201–203 and 301–303). A candidate replaced the incumbent when its validation mean exceeded the incumbent by more than 0.002. Generation 3 produced the selected controller. Nine generations completed. The final comparison used fresh seeds 401–406 and 200-step rollouts for both controllers.

The population contained eight candidates. Each MADS call searched 49 coordinates with a local half-width of 0.1 and a budget of 12 black-box evaluations. NOMAD ran on the CPU and submitted blocks of up to four candidates to the persistent GPU evaluator. [Configuration](config.json) and [integration code](experiment.py).

## Reproduce

Use Python 3.12, a CUDA 12-compatible NVIDIA driver, EGL and `uv`. From the root of this repository, fetch the exact Rat NCAP revision used in the pilot and install the recorded environment.

```bash
git clone https://github.com/rat-ncap/rat-ncap.git rat-ncap
git -C rat-ncap checkout --detach 4a561eecdb710f8d3ae030f031150e094badb1fe
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r results/307917-metadata/packages.txt
.venv/bin/python check_nomad.py
.venv/bin/python check_deadline.py
```

`requirements.txt` records the direct dependencies. The upstream checkpoint is `rat-ncap/checkpoints/1_4_flxext/seed2/1000.pt`. Its SHA-256 is `90cf3ffb2c0e01c155bf4764026861bb883e2008fc32ee52cf225b9b2efb51de`.

On ORCA, submit from the repository root with `sbatch run.sbatch`. For another Slurm cluster, adapt the partition, Python module and GPU resource name. The script requests one L40S for five hours, including compilation, smoke tests and evaluation. Outputs are written to `results/<job-id>/`. The recorded scheduler accounting is in [final-accounting.txt](logs/final-accounting.txt). With Matplotlib installed, `python summarize.py results/307917` rebuilds the report and plots from the saved records without a GPU. Fixed seeds can still show small numerical differences on the Warp backend.

## Credits

The simulator, checkpoint and task are from Bhattasali, Cui, Pinto and Lindsay, [*Neural Circuit Architectural Priors for Rat Locomotion*](https://arxiv.org/abs/2611.23364). The upstream MIT notice is in [vendor/Rat-NCAP-LICENSE](vendor/Rat-NCAP-LICENSE). The vendored ENOMAD optimizer includes its [original license](vendor/ENOMAD-LICENSE). PyNomadBBO provides the NOMAD solver.
