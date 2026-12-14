# Mochi on Levanter and vLLM

Start with the two-update, one-rack job below. [Qualification](qualification.py) runs
single-turn Snowball training and held-out Eval Lite through SkyRL. Levanter trains the
policy and publishes weights to separate compiled vLLM engines. See the
[migration tracker](https://github.com/marin-community/marin/issues/13305) for the comparison with Megatron.

| Racks | GB200 hosts × 4 GPUs | Levanter | vLLM |
| --- | --- | --- | --- |
| 1 | 16 | 48 GPUs, CP16, EP3 | 1 × 16 GPUs |
| 3 | 48 | 64 GPUs, CP16, EP4 | 8 × 16 GPUs |

Each engine uses TP1, PP1 and DP16 with EP16. Keep CUDA graphs and compilation enabled.
By default these runs use FlashInfer with prefix caching and speculative decoding off.
Each update takes 32 complete prompt groups of eight samples. The 262,144-token window
includes the prompt and up to 16,384 generated tokens. Check `rollout/full_context_rows`
before interpreting a run as a long-context benchmark. Packing several shorter trajectories
into a row changes the attention workload.

## Inputs and runtime

Use a clean checkout. Record the commit before
submitting. Iris bundles the working tree. Use Python 3.12 and uv 0.13.5.
The [worker bootstrap](../../../vendor/skyrl/cloud/iris/setup_task_runtime.sh) syncs two frozen environments.

- [Root lock](../../../uv.lock) in `.levanter` with the `marin-core` GPU and dedup extras,
  JAX 0.11.1 and the GB200 CUDA 13 PJRT build `0.11.1+marin.708c3a4ec79c`.
- [SkyRL lock](../../../vendor/skyrl/uv.lock) with the megatron, vllm and telemetry extras,
  including vLLM `0.0.0.dev20261124+marin.36cef9c0caf3.cu132`. Both environments pin NCCL 2.32.6.

[Levanter](initialization.py) reads the native Hero SFT step 400407 checkpoint in
`marin-us-east-02a`. [vLLM](../mochi_assets.py) loads the corresponding BF16 export
`step-400407/2af3f828aa-cpu-a1` in `marin-us-east-08a`. The tokenizer is
`marin-community/marin-tokenizer-tools@3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09`.
Check that the plan resolves `snowball-100k` and `eval-lite` at `2026.11.25.1`, seed `20261020`.

## Plan and submit

Use Bash, [Iris hub access](../../../lib/iris/OPS.md), permission for privileged sandbox
graders and a job identity that can read and list the inputs in both buckets and write
the temporary run in 08a. The single-turn preset needs no Daytona key. The helper runs
the plan on a regional CPU coordinator so the data checks use the job's credentials.
`plan` stops there. `run` repeats preflight before requesting GPUs.

```bash
uv run --frozen iris --cluster=marin login
git status --short
git rev-parse HEAD

version="$(date -u +%Y.%m.%d).1"  # Pick an unused YYYY.MM.DD.N
backend=levanter
mochi_job() {
  local action=$1 racks=$2 module=$3
  shift 3
  local name="mochi-${module}-${action}-$(date -u +%m%d-%H%M%S)-$RANDOM"
  local -a capacity=()
  case "$action" in
    plan) ;;
    run) capacity=(--reserve "$((16 * racks)):GB200x4") ;;
    *) return 2 ;;
  esac
  local -a args=(--version "$version")
  if [[ $module == qualification ]]; then
    args+=(--backend "$backend" --racks "$racks")
  fi
  uv run --frozen iris --config lib/iris/config/marin.yaml job run \
    --no-wait --enable-extra-resources --target-cluster cw-us-east-08a "${capacity[@]}" \
    --priority batch --max-retries 0 --timeout 25200 --job-name "$name" \
    --container-profile CONTAINER_PROFILE_PRIVILEGED --cpu 4 --memory 16GB --disk 64GB --extra cpu \
    --tracking-category rl --tracking-gh-issue https://github.com/marin-community/marin/issues/13305 \
    --description "Mochi Levanter $module $action on $racks rack(s) $*" \
    -e MARIN_PREFIX s3://marin-us-east-08a/marin/tmp/ttl=7d -e GIT_COMMIT "$(git rev-parse HEAD)" \
    -- bash -ec '
      action=$1
      shift
      python -m "$@"
      if [[ $action == run ]]; then exec python -m "$@" --run; fi
    ' bash "$action" "experiments.post_training.mochi_levanter.$module" "${args[@]}" "$@"
}

mochi_job plan 1 qualification --updates 2 --rollouts synchronous
```

Check the coordinator logs for the resolved inputs and run version. Confirm the layout and output prefix.
Use an unused version for each new experiment and keep it unchanged from plan to run.
`--reserve` filters placement by availability. It does not hold GPUs.
The GPU child has a two-hour limit for two updates and six hours for longer runs.
`--max-retries 0` disables coordinator failure retries. Iris handles preemption separately.

```bash
mochi_job run 1 qualification --updates 2 --rollouts synchronous
```

Synchronous runs admit up to 32 prompt groups in flight with zero policy lag.
Pipelined runs admit up to 128 groups while training and allow three updates of lag.
`--score-top-k 8` requests behavior candidates for score centering. It leaves the
sampling distribution unchanged. Omit it for the control. Choose one configuration,
plan it, then repeat with `run` in place of `plan` after checking the output.

```bash
mochi_job plan 1 qualification --updates 10 --rollouts synchronous
mochi_job plan 3 qualification --updates 20 --rollouts pipelined
mochi_job plan 3 qualification --updates 20 --rollouts pipelined --score-top-k 8
```

### Compare training backends

For a matched control, run the same qualification command with `backend=megatron`.
Use separate run versions and keep the number of updates, rack count, rollout mode
and sampling settings fixed. Omit DSpark and score centering for this comparison.

```bash
backend=megatron mochi_job plan 1 qualification --updates 10 --rollouts synchronous

# Once both jobs have succeeded, pass their versioned output roots.
uv run --frozen python -m experiments.post_training.mochi_levanter.learning_curves \
  --megatron "$megatron_root" --levanter "$levanter_root"
```

The comparison checks the recorded protocol and matches held-out tasks across
both starting and ending panels. It reports changes from each arm's own baseline.
Check the number of matched tasks and the uncertainty interval before interpreting
a difference in gain. The training reward series uses different prompts.

### Experimental inference configurations

Use separate versions for these Levanter probes. The one-rack draft test keeps
the policy and batch fixed. It uses the frozen two-layer DSpark draft from the
[Mochi preset](../mochi_rl.py) with the requested number of tokens per round.
Omit `--dspark-tokens` to disable speculative decoding. Check that
the resolved draft manifest matches the preset, the draft stays frozen and the
target policy still publishes and verifies after each update. Check routed
experts and rollout scores on accepted and corrected tokens before comparing
learning. The four-rack plan uses 64 learner and 192 inference GPUs with the
same full-batch admission window as three racks. It is a layout check only.
Measure continuous dispatch before scaling out inference.

```bash
mochi_job plan 1 qualification --updates 2 --rollouts synchronous --dspark-tokens 2
mochi_job plan 4 qualification --updates 20 --rollouts pipelined
```

## Monitor and verify

```bash
root=/USER/COORDINATOR  # From the Iris submission
uv run --frozen iris --cluster=marin job logs "$root"
uv run --frozen iris --cluster=marin job list --prefix "$root"
child="$root/GPU_CHILD"  # From the job list
uv run --frozen iris --cluster=marin job describe "$child"
uv run --frozen iris --cluster=marin job logs "$child" -f
```

Save the coordinator and child IDs, `resolved-launch.yaml`, attempt ID and `terminal.json`.
The run uses the console and SkyRL records under the resolved export root. Check both
jobs succeeded and the records cover the final update and evaluation. Eval Lite samples
one answer per held-out prompt at steps 0 and 2 for the smoke, 0/5/10 for ten updates
and 0/10/20 for twenty. Small score differences can come from sampling.

- **Placement and startup.** Check that all hosts join and each role group fits its NVLink
  domain. On a storage 403, check both input buckets and directory metadata access.
  For a collective failure, find the first failing rank and check its loaded NCCL version
  and the patched PJRT wheel before retrying.
- **Training.** Require advancing `policy/step`, positive `policy/trained_tokens`, finite
  loss and gradient norm, zero `policy/dropped` and `policy/router_replay/hit_fraction`
  of 1 for captured routes. Check `rollout/token_age_max` against the selected lag.
  Inspect `async/rejected_count/stale` and `async/rejected_count/missing_behavior_topk`.
- **Publication.** SkyRL pauses generation, installs expert blocks, replays the transfer
  to compare installed bytes and resumes generation. Check `timing/sync_weights` for
  the full operation, `timing/expert_block_sync/install_seconds` for installation and
  `timing/verify_seconds` for verification. A failed comparison invalidates the update.
- **Throughput.** Compare `policy/nonpadding` over `policy/update_seconds` with the
  145,000 input tokens/s learner target only on a matched 64-GPU full-context replay.
  For online training, include rollout waits and sync. Inspect `timing/wait_for_generation_buffer`
  alongside `vllm/median_running_reqs`, `vllm/median_waiting_reqs` and `policy/compile_seconds`.

## Multi-turn checks

The separate one-rack launcher runs two updates with checkpoints and no held-out evaluation.
The local tool workload uses ShellSim with networking disabled. It reserves 16 prompt groups
each for agentic and nonagentic tasks. Use a fresh version for each workload.

```bash
mochi_job plan 1 launch --mode smoke --workload local-tools
```

Use `agentic-balanced` for the mixed Daytona preset or `agentic-rolling` for rolling
admission without per-update quotas. Both require the `DAYTONA_RL_API_KEY` job secret.
Before interpreting rewards, check that tool observations are masked and the learner
reports actions from later turns. Keep the single-turn baseline separate.

## Verify a fresh driver can resume training

Use the [restart probe](restart.py) on one rack with a fresh version. It uses two
single-turn updates with rolling admission, verified weight sync and a checkpoint
at every step. Qualification runs skip checkpointing.

```bash
mochi_job plan 1 launch --mode restart
# After checking the plan
mochi_job run 1 launch --mode restart
```

Wait for the first attempt to exit with `RestartInjected` after it logs step 1.
Check the checkpoint root in `resolved-launch.yaml` for `restart-1.json` and
`latest_ckpt_global_step.txt` at 1. Investigate any other failure before proceeding.

Repeat `mochi_job run 1 launch --mode restart` once with the same source, runtime,
prefix and version. The new driver checks the saved learner digest, prompt order,
retries and ready groups before republishing step 1. In-flight prompts may regenerate.
Require a successful second attempt, the marker at 2 and `restart-2.json` with
`restored_attempt` and `restored_state_sha256` matching the first receipt's
`attempt_id` and `state_sha256`. Preserve both receipts before temporary storage expires.
