# S4000 pickup PPO batch-size comparison

The independent sweep runs 32, 128, 512, 1024, 2048 and 4096 dual-Panda worlds on one S4000. Each case creates a single resident world batch and runs in a fresh process. A complete comparison requires an accepted result from every size. The existing long training run keeps its own checkpoints and execution slot.

## Reproduce

Use the same vendor MUSA Python, TYX pin and MuJoCo runtime as the [background pickup training run](s4000-panda-pickup-background-ppo.md). Include the reach-factor reference scene, candidate and results, and the pickup student's weights and handoffs in their original directories. With the exclusive project slot held, run from the repository root:

```sh
python -m pytest -q tests/test_panda_pickup_scale_probe.py
python examples/panda_pickup_scale_sweep.py --out /path/to/fresh/results --cache /path/to/musa-kernel-cache
```

Each size uses the published pickup student, the same domain, ordered reset prefixes, residual exploration standard deviation 0.006 and 16 policy decisions with eight physical substeps per decision. It reads actual contact forces and state, calculates rewards, and updates a disposable policy for three PPO epochs at minibatch size 256. The process verifies accepted physical steps, finite optimizer metrics and changed actor weights. The normal training run uses 160 decisions per rollout. Sampled actions can differ by batch size.

## Read the results

- `results/summary.json` records each completed size, its speedup relative to 32, and any failed stage. `results/worlds-N/result.json` records synchronized time intervals, PPO metrics, exact accepted world steps, physical input fingerprints and device transfer counts.
- Compare steady **accepted physics world steps/s** and **trained policy transitions/s over rollout plus update**. The worker also reports throughput including per-case domain preparation. Cold initialization and per-step contact extraction can change which size wins. Optimizer minibatch size is fixed, so a larger batch runs more optimizer steps.
- The memory log `results/worlds-N-memory.jsonl` samples the board through rollout and optimization about once per second. Its maximum is a lower bound on the true peak. Separate Torch allocator peaks in the worker cover the rollout. TYX live bytes and the host reservation estimate each describe only their named allocations.
- Use these measured rates and memory headroom to shortlist a batch size. A full 160-decision rollout, longer evaluation traces and held-out task success need separate measurements before changing long-run defaults.

## Current queued trial

At 17:59 Beijing time on 2026-11-27 the independent launcher started on the training host at `/root/autodl-tmp/phymeo-pickup-ppo/scale-4096-y96RqUqN`. At 18:00 it was waiting for the same `serial.lock` held by the 32-world long training run. That training run had completed 24 of 120 updates, and its GPU process reported 676 MiB. Inspect `queue.state`, `queue.log` and then `results/summary.json` for later progress.

At the user's request the waiting benchmark was cancelled before its first GPU case. The card was assigned to the [4096-world continuation of the existing learner](s4000-panda-pickup-background-ppo.md#4096-环境续训). There are no cross-size speedup results from this queue.
