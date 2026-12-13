# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: `unsloth/gpt-oss-20b-BF16`
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): gpt-oss-20b-weight-sync-ep2
- Best-use tracks: none
- Team lead: @benjaminW2025
- Branch of the public fork that holds the final code: work

## What changed and why

The trainer's weight push to vLLM in online RL is faster, with bit-identical weights. Every push after the first
is now one request per server, declared from the previous push's tensors, so vLLM loads one buffer while the next
arrives instead of answering one chunk at a time. Each tensor is copied once into a rolling send buffer, and gpt-oss's
gate/up bank is built straight into it. Around that: the dense FSDP2 gathers are batched, each chunk's send overlaps
the next gather, the expert gather skips reduces only the receiving rank contributes to, and the update opens while
the first layer gathers. The changes sit in `halo/weight_sync` and the push path and serve every model on vLLM.

## Result

1.3 to 3.6 weight pushes per second (1 / median seconds per push over steps 3 to 20),
gain 2.7709, on 3 H200 GPUs (vLLM on one, the trainer on two at EP 2), 3 interleaved launches
per side, seed 42, base commit `4a6c0a60`. Checks passed on every launch: workload, reward,
logprob gap, generation length. One point: steps 3 to 20, 1.3 to 3.6. Every
launch's log and score is under `competition/official-run`.

## How to reproduce

```bash
bash -c 'set -eu; S=${HALO_SCRATCH:-$HOME/halo-scratch}; O=$S/ws-run-$(date +%s); mkdir -p "$S/hf" "$O"; R=cc89b3e7fd423253264883a80a4fa5abc619649f; N=(-e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e "NCCL_SOCKET_IFNAME=^docker,veth"); docker rm -f vllm-server >/dev/null 2>&1 || true; docker run -d --name vllm-server --gpus all --ipc=host --network host -e CUDA_VISIBLE_DEVICES=0 -e VLLM_SERVER_DEV_MODE=1 -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 -e NCCL_P2P_LEVEL=NVL "${N[@]}" -v "$S/hf":/root/.cache/huggingface -v "$PWD/jinja-templates":/jinja-templates:ro halo:vllm-0.32.0 unsloth/gpt-oss-20b-BF16 --port 8000 --tensor-parallel-size 1 --gpu-memory-utilization 0.85 --dtype auto --weight-transfer-config "{\"backend\": \"nccl\"}" --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes --revision $R >/dev/null; until curl -sf http://127.0.0.1:8000/health >/dev/null; do sleep 5; done; docker run --rm --gpus all --ipc=host --network host --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=128g -e CUDA_VISIBLE_DEVICES=1,2 -e HF_HOME="$S/hf" -e HF_DATASETS_CACHE="$S/hf/datasets" -e HALO_DATA_ROOT="$S" "${N[@]}" -v "$PWD":/workspace -v "$S:$S" -w /workspace halo:hopper bash -lc "torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --output_dir=$O --attn_implementation=flex_attention --report_to=none && python scripts/benchmarks/reference/rl_metrics.py grpo-online $O --config scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --gpus 3 --log $O/log/run.log --out $O/result.json --tree /workspace --sync && cat $O/result.json"; docker rm -f vllm-server >/dev/null'
```

3 GPUs on one node, measured on H200; about 6 minutes, including the server start.

## What it builds on

Nothing outside Halo.

## Limits

SGLang keeps chunked pushes. Three 512 MiB send buffers cost about 1.7 GiB on the sending GPU for 18 ms; HALO_WEIGHT_SYNC_WIRE_BUFFERS=2 gives it back. Each buffer is sized by the largest tensor, so on very large MoE models a buffer can be several GB. A push that sends different tensors than the one before fails loudly after the first tensor. Measured on 4x H200 only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @benjaminW2025, 2026-12-06
