# RUAFlow: The Window of Revision in Post-Training Streaming LLMs for Physical AI

**Ruotong Wang**  
Rutgers University, New Brunswick, NJ, USA

A robot is writing a command for B when the operator redirects it to C. The model must interrupt B, write C, and then keep C. The operator says nothing between the two reviews. The correct decision changes because the model has changed its own draft.

**RUAFlow studies how post-training teaches a streaming language model to manage work it has already begun.** In a simulated sorter with a one-second cache refresh and 82 ms per model call, rewriting every draft with the correct destination delivers 82.94% of orders. Seven frozen Qwen3-1.7B policies trained to review the draft average **97.36%**. Keeping a valid draft saves two calls while the carrier moves.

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

## When the learned decision matters

The theory evaluates a shortcut class twice on the same decisions. Counting training labels gives the fewest errors any rule in the class must make. Weighting its errors by lost deliveries gives the advantage available to joint review over the best rule in the class.

Let $s(t)$ and $\ell(t)$ be the probabilities that five and seven calls fit the physical deadline at call duration $t$. For equally likely histories with a common draft error rate $0<r<1$, the delivery advantage over the best additive reviewer is

$$
\mathcal{D}(r,t)=\tfrac12\min\{r\ell(t),(1-r)[s(t)-\ell(t)]\}.
$$

The **window of revision** opens when $0<\ell(t)<s(t)$. A wrong draft can still be repaired, and rewriting a valid one can miss the deadline. Joint review reaches the optimal delivery rate without observing the time left. Across two equipment profiles and five draft error rates, the predicted peak matches the mean learned peak in **all ten conditions** on a 1 ms grid.

## How models use saved time

In a four-address simulation, a 945 ms speedup changes delivery by **−4.20 percentage points** with immediate release and **+12.88 points** when the controller reserves time for new information.

A separate release policy learns whether to wait from the last 16 simulated call durations. On unseen timing distributions it chooses correctly in **79,157 of 86,400 decisions (91.62%)**, above the 89.25% ceiling for policies given the possible durations without their frequencies. Matching histories to the timing law improves delivery in all nine seed–panel comparisons.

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

## Robot control and measured execution

The [robot simulator](sim/) and [execution experiments](workshop/) track interruption, withdrawal, irreversible commitment and payload landing as inference proceeds. In the Panda experiment, full-chain supervision and verified suffix reuse recover all 73 feasible corrections on 128 layouts at a 2.25 s injected deadline. In the separate RTX 5090 wall-clock test, reuse raises strict corrections from 0 to 32 of 32 held-out layouts for each of three frozen checkpoints.

Run the robot protocol and input-integrity tests from the repository root with `python -m unittest discover -s tests -v`.

