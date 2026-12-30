# RUAFlow: The Window of Revision in Post-Training Streaming LLMs for Physical AI

Run `python -B window/check.py` from the repository root with Python 3.12 and NumPy. This replays the paper's simulated experiments from saved decisions in a temporary directory. It checks the labels, physical feasibility and reported totals. Keep Python assertions enabled. No model download is needed.

| Paper result | Inputs and scoring |
|---|---|
| Table 1, ten supervision distributions | `sorter/table1.csv` contains only the 256-update test predictions at width 80. `sorter/verify_stream.py` recomputes strict success for each branch and all five jointly. The shuffled allocation delivers 5,384 of 5,568 feasible branches. |
| Supervision placement | `review/history.py` checks the paired token schedules. `review/held.py` and `review/localize.py` score the eight interventions. Repeat, Add (h1,d), Add (h0,d) and Cycle correspond to triplet, change, foil and square. Counts are 638, 1,038, 2,340 and 2,293 of 2,688 respectively. |
| Revision window | `review/price.py` predicts the ten peaks from the five- and seven-call feasibility counts in `sorter/endpoint_curve.csv` and tests them on independent physical draws. `review/cache_score.py` scores stale drafts. |
| Shuttle speed | `shuttle/speed.py` verifies the paired design against the original lock. `shuttle/score.py` replays the speed commands and checks the adapter digest when local weights are present. The two placements complete 240 and 572 cases. |
| Release decisions | `review/waitpairs.py` checks the explicit service laws. `timing/score.py` and `timing/verify.py` use 16 sampled durations and check 79,157 correct decisions out of 86,400 across three seeds and three panels. |
| Unseen composition | `sorter/factor.py` replays the frozen outputs on the four combinations. On the unseen combination the three conditions complete 105, 111 and 500 of 507 feasible layout–seed pairs. |

The primary width is 80. Widths 88 and 96 are padding checks on the corresponding examples. The eight-intervention files and the five-branch table have distinct scoring protocols.

## Training

Run in a clean working copy with a local Qwen3-1.7B directory specified by `QWEN_BASE`. File digests are in `sorter/base.sha256`. The training environment used CUDA PyTorch 2.11.0, Transformers 5.27.1, PEFT 0.22.0, Accelerate 1.16.0, Safetensors 0.8.0 and NumPy 2.5.5. Commands below are relative to this directory. Training and inference write files next to the scripts. Move the relevant saved prediction files out of the working copy before regenerating them.

- Table 1: `python sorter/table1.py`.
- Seven paired fits: `python sorter/replicate.py`, then `python review/history.py train`, then `python review/held.py predict score`. Run `python review/cache.py gpu` for the asynchronous draft source.
- Shuttle: `python shuttle/speed.py`, then `python shuttle/fit.py`.
- Explicit and sampled timing information: `python review/waittest.py gpu` and `python timing/experiment.py`.
- Composition: `python sorter/replicate.py warm` creates the three cycle checkpoints. Run `python sorter/fit_factor.py fit test` for the paired continuations.

