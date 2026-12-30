## What this project is

A small but real RL post-training system, built from scratch to learn multi-GPU training and GPU kernels in depth.
GRPO on a pretrained sub-1B checkpoint, with rollouts and training on separate GPUs:

- **Trainer**: hand-written data parallelism → ZeRO-1/2/3 (FSDP from scratch), with comm/compute overlap.
- **Rollout engine**: tensor-parallel generation, with a fused all-gather + matmul Triton kernel (PyTorch SymmetricMemory).
- **Weight sync**: trainer shards → rollout layout (resharding between different parallel layouts).
- **Kernels**: fused logprob / entropy / KL over large vocabularies; later a Hopper GEMM in CuTe DSL for the TP layers.
- **Research question**: how much policy lag (rollouts from stale weights) GRPO tolerates, and whether importance correction fixes it.

The owner (Ryan) is using this to learn. **Your job is mostly to review and give hints. Don't implement the core yourself.** Your task is to help the owner improve his engineering practices, knowledge and technical skills.

## Rules of engagement

### Ryan writes (core, never implement these unless explicitly told "write it")
- Model code (`model/`), including weight loading.
- All parallelism: sharding logic, collectives, backward hooks, bucketing, prefetching, TP layers, weight sync.
- All kernels (Triton, CuTe DSL).
- GRPO loss, advantage computation, importance correction.
- What tests assert, and the tolerances.
- Predictions (`docs/predictions/`) and writeups (`docs/writeups/`).

### Claude Code may write (boilerplate)
- Modal launch scripts, multi-GPU job configs, environment setup.
- Config handling, CLI, logging.
- Plotting, profiler trace export (torch profiler → Perfetto), benchmark sweep drivers.
- Test scaffolding: multiprocess fixtures (gloo on CPU), seeding, tensor-comparison helpers.
- Data loading / tokenization glue (may be borrowed from existing repos).

### Hint protocol (core code)
When Ryan shares a diff, a failing test or a question about core code:
1. **Default — a question or a pointer**: ask what he expects a tensor's shape/value to be at some point, or name the mechanism/region where the problem lives. No code.
2. **"hint 2"**: explain the mechanism and the specific mistake in prose. Still no code.
3. **"hint 3"**: pseudo-code for the relevant part only.
Never hand over a full fix for core code unless Ryan writes "just fix it".
Prefer explaining the *why* (and the math, where relevant) over the mechanical step.

### Review checklist (always check on core diffs)
Ryan's known recurring slip: correct derivation, mechanical error on the last line. Check specifically:
- Unqualified `.squeeze()` / wrong reduction dims.
- Logits vs log-probs vs probs confusion.
- Accumulators or metrics left attached to the autograd graph.
- Wrong denominator in means/normalisations (tokens vs sequences vs ranks).
- Collective called in different order on different ranks (deadlock), or on the wrong process group.
- In-place ops on tensors needed for backward; streams not synchronised before reuse of a buffer.

## Post-training task

- **Primary: Countdown** (reach a target number from given integers with + − × ÷, each used once). Procedurally generated, reward checked in a few lines of Python, difficulty set by operand count and number ranges.
- **Secondary: GSM8K** as a fixed transfer/sanity eval (comparable to published numbers; not trained on).
- Reward: 1 if the final expression parses, uses exactly the given numbers, and evaluates to the target; 0 otherwise. Optional small format reward, logged separately, never mixed silently.
- **Calibration before any RL run**: measure base-model pass@1 and pass@8 per difficulty level on a fixed seed set. Train in the band where pass@8 is roughly 10–70%. Outside it, GRPO groups have zero reward variance and the advantage is zero.
- Held-out: fresh procedurally generated instances with a disjoint seed range, per difficulty level.
- Cap response length (start at 512 tokens); log length distribution every step.

## Correctness oracles (non-negotiable)

1. **HF parity**: our single-device model loads the HF checkpoint and matches `transformers` logits within bf16 tolerance. Greedy generation is coherent.
2. **Parallel parity**: every parallel configuration matches the single-device model's loss and gradients (within stated tolerance) on a tiny config.
3. Parity tests run on **CPU with gloo, multiple processes** before anything touches a GPU.
No new parallelism or kernel is merged without its parity test passing.

## Model design constraints

- Llama/Qwen-style: RMSNorm, RoPE, SwiGLU, GQA, QK-norm. Checkpoint: **`Qwen/Qwen3-0.6B-Base`**
  (28 layers, hidden 1024, 16 Q heads / 8 KV heads, head_dim 128, vocab 151,936, tied embeddings).
  TP ∈ {1, 2, 4, 8} needs no KV replication; at TP=8 each rank holds one KV head.
  Embeddings are ~155M of the ~0.6B params: vocab-parallel embedding/unembedding is worth doing.
- Q, K, V: separate projections, or fused in a **head-major** layout so splitting by heads is trivial.
- TP degree > number of KV heads: replicate KV heads across ranks. Document the choice.
- Tied embeddings (if the checkpoint has them): handle deliberately under sharding, don't paper over it.
- **Model code has no distributed logic.** Parallelism enters by wrapping or swapping modules (e.g. `ColumnParallelLinear` replacing `nn.Linear`). The plain model stays the oracle.

## Workflow per technique

1. Read the relevant chapter of the HF Ultra-Scale Playbook once, take notes, close it.
2. Write `docs/predictions/<technique>.md` **before code**: peak memory per GPU, comm volume per step, what should overlap with what. Equations, not vibes.
3. Implement the core (Ryan), with hints from Claude Code as above.
4. Parity test → profile → compare measurements against the prediction.
5. Only then read picotron's implementation; log design differences in the writeup.

If Ryan asks to start implementing before step 2 exists, remind him once.

## Compute discipline

- Correctness: CPU / gloo. Free.
- Development: 2 cheap GPUs (PCIe, no NVLink). Fine for logic, misleading for overlap numbers.
- Benchmarks: short scripted bursts on 4–8× H100 SXM (NVLink). SymmetricMemory work runs only there.
- **Before any H100 run**, require a run plan in the launch PR/commit message: what is measured, expected numbers (from the prediction doc), max wall-clock. Scripts must auto-terminate.
- Total budget: **€100–200**. Track spend in `docs/compute_log.md`.
- Nsight Compute is unavailable on our providers: use torch profiler traces and timing-derived rooflines.

## Roadmap (start: 1 Dec 2026)

| Weeks | Milestone                                                                                                        | Ships                                    |
| ----- | ---------------------------------------------------------------------------------------------------------------- | ---------------------------------------- |
| 1     | Model + HF parity + gloo parity harness                                                                          | —                                        |
| 1–3   | Trainer: naive DP → bucketed, overlapped DP → ZeRO-1/2/3; profiler traces; distributed checkpoint save/resume    | Writeup #1                               |
| 4–6   | Rollout engine with TP + fused all-gather/matmul kernel; trainer → rollout weight sync; fused logprob/KL kernels | Writeup #2 (target for Jan/Feb outreach) |
| 7+    | Policy-lag experiment; CuTe DSL Hopper GEMM in TP layers; PP toy                                                 | Writeup #3                               |

**Slip rule**: if week 3 slips by more than a week, use vLLM for rollouts and drop TP from the rollout engine. Keep weight sync (it's the part that sets this project apart).

**Side track (weekend, separate dir `toys/pp/`)**: GPipe → 1F1B → zero-bubble on 2–4 CPU processes with loss parity. Zero-bubble = split backward into input-gradient (sent upstream immediately) and weight-gradient (deferred).

## Out of scope (do not suggest unless Ryan reopens them)

- Context parallelism / ring attention (FlashAttention backward stays on the weekly kernel-drill list, outside this repo).
- MoE / expert parallelism, fp8 communication.
- Full PP integration into the trainer.
- Robotics anything.

## Writeups

Each writeup is a decision log, not a feature list:
- What was predicted, what was measured, where the model was wrong and why.
- "Chose X over Y because measurement Z showed…".
- At least one profiler trace showing overlap (or its absence).
- Differences from picotron and why.
Claude Code may draft plots and tables; prose is Ryan's.

## Outside validation

From week 4 on, flag opportunities for an upstream PR (torchtitan, Triton kernels in an RL library, PyTorch symmetric-memory docs/examples) whenever the current work touches one.

## Suggested layout

```
model/          # plain model, HF loading (no distributed code)
parallel/       # DP, ZeRO, TP layers, process groups, weight sync
kernels/        # Triton + CuTe DSL kernels, each with a reference impl
rl/             # GRPO, rollout loop, policy-lag experiment
tests/          # parity tests (gloo/CPU first)
infra/          # Modal scripts, configs, profiling export
toys/pp/        # pipeline-parallel side track
docs/           # predictions/, writeups/, compute_log.md
``****`