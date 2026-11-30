# FDSE Office-Caltech10 reproduction and adaptive extension

This repository contains Wang et al.'s Federated Domain Shift Eraser (FDSE) implementation and a separate experimental extension named **Adaptive-Gated FDSE (AG-FDSE)**, implemented in `algorithm/fdse_adaptive_v4.py`.

The original `fdse.py` and the paper-aligned `fdse_paper.py` implementation are preserved separately. AG-FDSE is an experimental modification, not a claimed reproduction of Wang et al.'s Office-Caltech10 result.

## Office-Caltech10 results

Five fixed seeds were used: 2, 15, 333, 4388, and 967. These results use the local holdout split and validation-selected checkpoints. ALL is weighted by client test-set size; AVG is the unweighted mean across clients.

| Method | Seeds | Test ALL (mean +/- std) | Test AVG (mean +/- std) |
|---|---:|---:|---:|
| Paper-reported Office-Caltech10 | 5 | 87.15% +/- 2.06% | 91.58% +/- 2.01% |
| Local `fdse_paper` reproduction | 5 | 80.80% +/- 1.97% | 85.61% +/- 1.55% |
| AG-FDSE implementation `fdse_adaptive_v4` | 5 | 77.69% +/- 1.69% | 83.97% +/- 1.44% |

The local FDSE reproduction is 6.35 percentage points below the paper on ALL and 5.97 percentage points below on AVG. AG-FDSE is a further 3.11 points below local FDSE on ALL and 1.64 points below on AVG. The adaptive and paper-aligned runs used different hyperparameters, so these numbers do not isolate the effect of the adaptive gate.

## Communication-round plot

`office_communication_rounds.png` compares mean client validation accuracy across five seeds for local FDSE and AG-FDSE over 500 communication rounds. This plot measures validation progress per round, not communication volume, bytes transferred, network time, or runtime efficiency.

The plot can be regenerated from the saved run logs with:

```bash
python plot_communication_rounds.py
```

## Reproduction setup

Office-Caltech10 was evaluated with:

- 500 rounds
- One local epoch
- Batch size 50
- Learning rate 0.1 for `fdse_paper`
- Learning-rate decay 0.998
- Gradient clipping 10
- Full client participation
- Four domains/clients and ten classes
- Seeds 2, 15, 333, 4388, and 967

Example paper-aligned run:

```bash
python run_single.py --task office_caltech10_c4 --algorithm fdse_paper --gpu 0 --load_mode mmap --config ./config/office/fdse_paper.yml --logger PerRunLogger --seed 2
```

Example AG-FDSE run:

```bash
python run_single.py --task office_caltech10_c4 --algorithm fdse_adaptive_v4 --gpu 0 --load_mode mmap --config ./config/office/fdse_adaptive_v3_eval.yml --logger PerRunLogger --seed 2
```

## Scope and limitations

- This is a tuned reproduction attempt. Wang et al. do not disclose every winning per-dataset hyperparameter tuple.
- The AG-FDSE comparison was not a matched-hyperparameter ablation, so the adaptive gate's isolated contribution is not established.
- Communication volume, runtime, model size, and edge latency were not benchmarked. These remain future work.

## Source logs

Completed Office-Caltech10 runs are stored under:

```text
task/office_caltech10_c4/log/
```
