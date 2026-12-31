# RUAFlow: The Window of Revision in Post-Training Streaming LLMs for Physical AI

[![CI](https://github.com/mikamikasuki/RUAFlow/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mikamikasuki/RUAFlow/actions/workflows/ci.yml)
[![Paper on alphaXiv](https://img.shields.io/badge/alphaXiv-Paper-B31B1B)](https://www.alphaxiv.org/abs/2612.ruaflow-streaming-llm-physical-ai)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](.github/workflows/ci.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0-EE4C2C?logo=pytorch&logoColor=white)](window/README.md#training)
[![CPU reproduction](https://img.shields.io/badge/Reproduce-CPU-087F78)](window/README.md)

**Ruotong Wang**  
Rutgers University, New Brunswick, NJ, USA

**[Read the paper on alphaXiv](https://www.alphaxiv.org/abs/2612.ruaflow-streaming-llm-physical-ai)** · [Main findings](#where-to-teach-a-revision) · [Reproduction guide](#reproduce-the-results)

**RUAFlow places supervision where a shortcut fits every demonstration yet costs deliveries under a physical deadline.** Moving one rejection to a different message history raises success across all eight interventions from **38.6% to 87.1%** in seven paired Qwen3-1.7B runs. Every supervised token stays fixed.

A robot is writing a command for B when the operator redirects it to C. The model must interrupt B, write C, and then keep C. The operator says nothing between the two reviews. The correct decision changes because the model has changed its own draft.

**RUAFlow studies how post-training teaches a streaming language model to manage work it has already begun.** In a simulated sorter with a one-second cache refresh and 82 ms per model call, rewriting every draft with the correct destination delivers 82.94% of orders. Seven frozen Qwen3-1.7B policies trained to review the draft average **97.36%**. Keeping a valid draft saves two calls while the carrier moves.

At this operating point, the learned policies deliver **14.42 percentage points** more orders than correct rewriting and **3.39 points** more than the best rule that adds independent scores for the message and the draft (93.97%). The first comparison measures the benefit of preserving work. The second measures what the model gains by relating the draft to the current order.

[Reproduce the paper](window/) · [Training and inference](window/README.md#training) · [CPU checks](window/check.py)

## Where to teach a revision

Successful demonstrations can omit a decision that an asynchronous system regularly encounters. Across 3,394 single-edit reviews, trained policies never wrote C while B remained in force. An independent planner can leave C in the cache after the active order has changed back to B.

RUAFlow restores the unfinished command at review, crosses each message history with alternative drafts, and supervises the continuation through release. A third draft D is wrong under both orders. Moving its rejection between histories keeps every supervised token fixed and changes which shortcuts can fit the examples.

| Placement of the extra interrupt | All eight interventions completed | Success |
|---|---:|---:|
| Repeat B after the order changes | 638 / 2,688 | 23.7% |
| Reject D after the order changes | 1,038 / 2,688 | 38.6% |
| Reject D while the original order stands | **2,340 / 2,688** | **87.1%** |
| Reject C while the original order stands | 2,293 / 2,688 | 85.3% |

Each row covers seven paired fits on 384 layouts per seed. Moving the rejection of D improves every seed. Of 1,317 newly successful cases, 1,299 previously missed an interrupt under the original order. The model transfers the lesson to C, a draft it never saw rejected under that history in either D condition.

### Learning a relation from a different draft

The three demonstrated decisions allow a shortcut that always keeps the draft whenever B stands. Teaching the model to interrupt D under that order rules out this shortcut. An additive rule can still fit every label, and every such fit keeps C when B stands. The trained models learn a different response.

| Review of draft C after training on D | Correct action | Model accuracy |
|---|---|---:|
| B remains in force | Interrupt C | **99.85%** |
| C replaces B | Keep C | **99.4%** |

The models learn the relation even when the labels admit a perfect additive fit. Teaching the rejection of C directly closes a directed cycle that excludes every additive fit. These two designs distinguish the examples that elicit the relation from those that make it necessary.

[Check the paired labels](window/review/history.py) · [Trace the gains to individual decisions](window/review/localize.py)

## When the learned decision matters

The theory evaluates a shortcut class twice on the same decisions. Counting training labels gives the fewest errors any rule in the class must make. Weighting its errors by lost deliveries gives the advantage available to joint review over the best rule in the class.

For a class of shortcuts $S$, let $y(e)$ be the correct action at review $e$. Its minimum weighted error is

$$
\Phi_S(w) = \min_{\sigma \in S} \sum_{e:\,\sigma(e)\ne y(e)} w(e).
$$

| Weight assigned to each review | What the minimum tells us |
|---|---|
| Number of training examples | A zero minimum means at least one shortcut fits every label. A positive minimum excludes every exact fit in the class. |
| Probability of the review times the delivery loss from a wrong action under optimal continuation | The minimum gives the exact delivery gap between optimal joint review and the best shortcut. |

On the four reviews crossing two orders with drafts B and C, ignoring the draft under one order and using additive scores have **the same physical cost**. The experiment above shows why they require different training examples.

Let $s(t)$ and $\ell(t)$ be the probabilities that five and seven calls fit the physical deadline at call duration $t$. For equally likely histories with a common draft error rate $0<r<1$, the delivery advantage over the best additive reviewer is

$$
\mathcal{D}(r,t)=\tfrac12\min\{r\ell(t),(1-r)[s(t)-\ell(t)]\}.
$$

The **window of revision** opens when $0<\ell(t)<s(t)$. A wrong draft can still be repaired, and rewriting a valid one can miss the deadline. Joint review reaches the optimal delivery rate without observing the time left. Across two equipment profiles and five draft error rates, the predicted peak matches the mean learned peak in **all ten conditions** on a 1 ms grid.

### From a predicted window to completed deliveries

On the second equipment profile, increasing the draft error rate shifts the peak toward longer calls. The [prediction](window/review/price.py) uses the probabilities of fitting five and seven calls. The model results use independent mechanical draws.

| Draft error rate | 1% | 5% | 10% | 25% | 50% |
|---|---:|---:|---:|---:|---:|
| Predicted peak (ms per call) | 71 | 77 | 80 | 86 | 93 |
| Peak of the seven-model mean (ms per call) | 71 | 77 | 80 | 86 | 93 |

Under strict scoring at 80 ms per call, optimal joint review delivers 1,432 orders against 1,097 for the best additive reviewer. Three Cycle models recover **322, 282 and 335** of the 335 additional deliveries. The second model answers all 1,432 feasible reviews correctly, locating all 53 remaining losses in subsequent generation.

**An intermediate decision has its own deadline.** With the command, computation and final submission time fixed, delaying the brake signal from 80 to 160 to 240 ms reduces completed double edits from **335 to 154 to 0** per model.

## How models use saved time

In a four-address simulation, a 945 ms speedup changes delivery by **−4.20 percentage points** with immediate release and **+12.88 points** when the controller reserves time for new information.

A separate release policy learns whether to wait from the last 16 simulated call durations. On unseen timing distributions it chooses correctly in **79,157 of 86,400 decisions (91.62%)**, above the 89.25% ceiling for policies given the possible durations without their frequencies. Matching histories to the timing law improves delivery in all nine seed–panel comparisons.

Two service distributions can have the same mean and require opposite decisions. With 30 ticks left, seven travel ticks and a 1.5% chance of an update per tick, immediate release succeeds with probability 60.52%. Waiting succeeds with probability 60.32% for a fixed 40-tick call and **63.55%** for an equal mixture of 20- and 60-tick calls. A short call leaves enough time to act on a new message.

Exchanging histories across timing distributions preserves the mean duration, prompt distribution and total number of WAIT decisions on the evaluation grid. Matching histories to their source distributions raises mean delivery from **38.61% to 38.80%**. The models use recent calls to change *when* they wait.

## Generalization across tasks

- **Model scale.** With the target supplied, moving identical answers between operations raises rejection of invalid revisions from **0/64 to 64/64** in all nine paired Qwen3 runs from 0.6B to 8B. All 64 valid revisions are retained.
- **Shuttle speed control.** Before training, the label counts identify the gear review that will account for the most errors. Moving the rejection increases timely completions from **240 to 572** across three runs.
- **Vehicle dispatch.** On 25,975 paired states from 405 routes, a frozen time comparator trained on robot messages realizes **2,905 of 2,910** additional correct decisions available over the best rule restricted to the shared route information.

## Robot control and measured execution

The [robot simulator](sim/) and [execution experiments](workshop/) track interruption, withdrawal, irreversible commitment and payload landing as inference proceeds. In the Panda experiment, full-chain supervision and verified suffix reuse recover all 73 feasible corrections on 128 layouts at a 2.25 s injected deadline. In the separate RTX 5090 wall-clock test, reuse raises strict corrections from 0 to 32 of 32 held-out layouts for each of three frozen checkpoints.

Run the robot protocol and input-integrity tests from the repository root with `python -m unittest discover -s tests -v`.

## Reproduce the results

From the repository root, run the CPU checks with Python 3.12 and NumPy installed.

```bash
python -B window/check.py
```

The checks regenerate outcomes from saved model decisions in a temporary directory. They run offline without model weights. The [experiment guide](window/README.md) lists the GPU training commands, model requirements and software versions.

| Question | Result | Code |
|---|---|---|
| Which training states improve the full chain? | Shuffled conflict supervision completes 5,384 of 5,568 feasible branches. | [Sorter](window/sorter/) |
| Where does a rejection transfer? | Correct interruptions on the unseen pairing rise from 1,611 to 2,684 of 2,688. | [Review](window/review/) |
| Can the training labels predict a new task's weakest decision? | The predicted review accounts for 787 of 788 errors in the shuttle control condition. | [Shuttle](window/shuttle/) |
| How does the model infer when to wait? | Three models exceed the frequency-blind accuracy ceiling using recent calls. | [Timing](window/timing/) |
| Do separately taught changes compose? | Success on the unseen combination rises from 111 to 500 of 507 feasible layout–seed pairs, with 505 of 507 retained on the original task. | [Composition](window/sorter/factor.py) |
