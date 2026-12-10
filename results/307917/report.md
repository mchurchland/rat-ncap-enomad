# Five-hour ENOMAD feasibility report

Decision rule fixed before running: fresh-test mean gain above 0.005 and improvement on at least four of six seeds. This is a practical pilot criterion, not a statistical superiority test.

| Fresh seed | Original epoch 1000 | Selected ENOMAD | Change |
|---|---:|---:|---:|
| 401 | 0.85800952 | 0.85968351 | +0.00167400 |
| 402 | 0.82752198 | 0.83787191 | +0.01034993 |
| 403 | 0.81234503 | 0.82084739 | +0.00850236 |
| 404 | 0.83920467 | 0.84792203 | +0.00871736 |
| 405 | 0.82098925 | 0.83139181 | +0.01040256 |
| 406 | 0.84854746 | 0.84539264 | -0.00315481 |

Original mean: 0.83443632; selected mean: 0.84051822; mean change: +0.00608190; improved seeds: 5/6.

Result: practical evidence of usefulness in this pilot; replication is needed.

Counters and completion record:
```json
{
  "event": "finished",
  "elapsed_seconds": 16470.413669347763,
  "best_training": 0.8364875316619873,
  "initial_multiseed_training": 0.8289275765419006,
  "selected_validation": 0.8451375166575114,
  "objective_evaluations": 1181,
  "seed_rollout_evaluations": 3624,
  "padded": 1881,
  "simulator_steps": 3477768,
  "training_error": null
}
```

Completed evolutionary generations: 9.

Architecture, six target speeds, reward, MJX/Warp environment and original horizons were preserved. Training averages seeds 101–103. Validation uses previously inspected seeds 201–203 and 301–303. Fresh tests 401–406 were reserved until optimization ended. One run cannot establish superiority over published ARS training.
