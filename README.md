# reasoning-rl

GRPO reasoning fine-tune of **Qwen/Qwen3.5-4B-Base** on GSM8K, with verifiable
rewards (numeric answer match + `\boxed{}` format reward). Single-GPU, LoRA,
vLLM rollouts.

## Results

> _Filled in after the training run._

| Dataset    | Base pass@1 | + GRPO pass@1 | Δ |
|------------|-------------|---------------|---|
| GSM8K test | TBD | TBD | TBD |
| MATH-500   | TBD | TBD | TBD |

Greedy decode, single sample per problem.

W&B run: _link_  ·  Adapter: _huggingface link_

![reward / KL / completion length curves](results/curves.png)

## What's in this repo

```
src/
  rewards.py    # correctness + format reward (verifiable, no LLM-judge)
  data.py       # GSM8K train, GSM8K test, MATH-500 + shared prompt template
  train_grpo.py # GRPOTrainer + LoRA + vLLM colocate
  eval.py       # vLLM batched pass@1 eval, dumps rollouts to JSONL
scripts/
  setup_runpod.sh  # one-shot bootstrap on a fresh GPU pod
  run_train.sh     # the headline training command
  run_eval.sh      # before/after eval
  push_hub.py      # push the LoRA adapter + auto-generated model card
tests/
  test_rewards.py  # local CPU tests for the reward logic
```

## Hardware

- **Required**: 1× A100 80GB or 1× H100 80GB. Smaller cards will OOM during
  rollout because vLLM + 4B + 1k-token completions × `num_generations=8` does
  not fit in 40GB.
- **Wall-clock**: ~12–24h for one GSM8K epoch (~900 RL steps at the defaults).

## RunPod walkthrough

1. **Pick a pod.** RunPod template "PyTorch 2.5 / CUDA 12.4 / Ubuntu 22.04" on
   1× A100 80GB or 1× H100. Set the volume to ≥100GB so the HF cache fits.
2. **Set secrets.** In the pod's environment variables (or the web UI's "Edit
   Pod" → Environment Variables) add:
   - `HF_TOKEN` — write-scope HF token (read works for training, write needed for `push_hub.py`)
   - `WANDB_API_KEY` — optional but recommended; without it logs go nowhere
   - `WANDB_PROJECT=reasoning-rl`
3. **Push the repo to GitHub**, then on the pod:
   ```bash
   git clone https://github.com/<you>/reasoning-rl.git
   cd reasoning-rl
   bash scripts/setup_runpod.sh   # installs uv, syncs deps, prefetches model
   ```
4. **Eval the base model first** (so you have a "before" number):
   ```bash
   bash scripts/run_eval.sh        # writes results/eval_base_*.json
   ```
5. **Train.** Headline command:
   ```bash
   bash scripts/run_train.sh
   ```
   Defaults: `num_generations=8`, `per_device_batch=8`, `grad_accum=4`,
   `lr=1e-6`, `beta=0.04`, `lora_r=32`, 1 epoch of GSM8K, vLLM colocate.
   Watch `train/reward` and `train/completions/mean_length` on W&B.
6. **Eval the trained adapter:**
   ```bash
   ADAPTER=out/qwen3p5-4b-grpo-gsm8k bash scripts/run_eval.sh
   ```
7. **Push to HF Hub:**
   ```bash
   uv run python scripts/push_hub.py \
     --adapter out/qwen3p5-4b-grpo-gsm8k \
     --repo_id <your-username>/qwen3.5-4b-grpo-gsm8k
   ```

## What "good" looks like during training

- **First ~50 steps**: format reward dominates, correctness near zero. Base
  model is still learning to put a number in `\boxed{}`.
- **Steps 50–300**: format-rate hits >80%, correctness reward starts climbing.
- **Steps 300–900**: correctness reward keeps trending up. Completion length
  often grows (model writes more reasoning steps).
- **Sanity check**: KL divergence to the reference should stay bounded
  (typically < 1.0). If it explodes, lower `--learning_rate` or raise `--beta`.

If after ~200 steps format-rate is still <30%, abort, do a tiny SFT warmup on
GSM8K (~500 samples, 1 epoch), then resume GRPO from that adapter. Notes in
[Troubleshooting](#troubleshooting).

## Local dev (Mac)

You can read/edit code, run reward tests, and tweak prompts on a Mac. You
**cannot** run training or vLLM eval locally — those need CUDA.

```bash
uv sync                # base deps only, no vllm
uv run pytest          # 5 reward tests, ~1s
```

## Troubleshooting

- **OOM during rollout**: lower `--vllm_gpu_memory_utilization` (e.g. 0.4),
  `--max_completion_length` (e.g. 768), or `--num_generations` (e.g. 4).
- **Format-rate stuck low**: add an SFT warmup run, then point GRPO at the
  warmup adapter via `--model_name_or_path` pointing to the merged warmup model.
- **`per_device_train_batch_size` error**: it must be a multiple of
  `num_generations`. Default 8/8 is the smallest valid pair.
- **Slow generation**: ensure `--use_vllm` is on. Fallback `model.generate()`
  is much slower.
- **HF download stalls**: `export HF_HUB_ENABLE_HF_TRANSFER=1` and reinstall
  `hf_transfer`; the prefetch step in `setup_runpod.sh` already uses it.

## Choices, briefly

- **Base model, not Instruct.** RL should do the alignment. R1-Zero showed this
  works; expect a slower start while format is being learned.
- **LoRA, not full FT.** Single-GPU budget. Numbers will be more modest than
  full-FT R1-style runs — that's the cost.
- **Two rewards, both verifiable.** No LLM-judge, no preference model. Easy to
  defend in interviews and easy to reproduce.
- **GSM8K train, MATH-500 eval transfer.** Train on cheap signal, evaluate
  whether the reasoning generalizes to harder problems.

## License

Code: Apache 2.0. Model card on HF inherits the base model's license.
