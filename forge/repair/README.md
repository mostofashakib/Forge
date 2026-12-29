# Verified software repair

An agent tries to fix a seeded fault. A separate verifier decides whether it did. Forge keeps three outcomes apart: a direct fix, a fix after a failed attempt, and a wrong fix that looked right.

This note describes the design at the point it branched from commit `c22dc314d78be01f70350042f22d51e9c0488a46`.

## Run it

You need Docker. The first run downloads the task image and the safety gate's classifier.

```bash
FORGE_REPAIR_SANDBOX=docker python -m examples.repair_pilot --out pilot_out
```

Three scripted agents play the three outcomes. The command verifies every attempt, exports the dataset twice, and stops with an error if the two exports differ.

```bash
export FORGE_REPAIR_SANDBOX=docker
forge repair tasks                                                     # approved tasks, as an agent sees them
forge repair rollout --revision <id> --agent ollama:<model>            # let a model try, then verify each attempt
forge repair verify --revision <id> --workspace <folder>               # verify work done somewhere else
forge repair reverify <attempt id>                                     # check a stored attempt, no agent involved
forge repair export --out <new folder>                                 # dataset files and their manifest
forge repair approve <task folder>                                     # qualify a task and lock it
```

Exit codes: 0 accepted, 1 not accepted, 2 no verdict.

Over HTTP: `GET /api/repair/tasks`, `POST /api/repair/submissions`, and `GET /api/repair/attempts/{id}/report`.

## The stations

```mermaid
flowchart LR
    subgraph author [Before any attempt]
        F[Task files<br/>public + private] --> Q[Approval<br/>approval.py]
        Q --> R[(Approved revision<br/>tasks.py)]
    end
    R -- public view --> A
    subgraph boxA [Sandbox A, one per attempt]
        A[Agent attempts<br/>rollout.py]
    end
    A -- change set, checkpoint --> S[(Attempts<br/>repair_registry.py)]
    X[Outside caller] -- change set --> S
    S --> I[Intake<br/>intake.py]
    I --> B
    R -- baseline, private checks --> V
    subgraph boxB [Sandbox B, new each time]
        B[Baseline + changes]
    end
    B -- outputs --> V[Checks and decision<br/>verifier.py, checks.py, decision.py]
    V -- report --> S2[(Reports<br/>repair_registry.py)]
    S --> E[Admission and rows<br/>dataset.py]
    S2 --> E
    E -- safety gate --> D[Dataset + manifest<br/>repair_exports.py]
```

Sandbox A holds the agent. Sandbox B holds the candidate code and each check's input files. The expected answers, the plan, and every credential stay in the Forge process.

## Where to change a rule

| You want to change | Edit | Proven by |
|---|---|---|
| What a task asks, or how it is checked | The task folder, then `forge repair approve` | `test_tasks_and_approval.py`, `test_new_task.py` |
| What makes a task fit to approve | `approval.py` | `test_tasks_and_approval.py` |
| What an agent sees | `public_task` in `tasks.py` | `test_the_public_view_holds_nothing_from_the_plan` |
| How attempts continue and stop | `rollout.py` | `test_rollout.py` |
| Which changes are allowed | `intake.py` | `test_intake.py` |
| When one check passes | `checks.py` | `test_checks_and_decision.py` |
| The verdict and the reward | `decision.py`, and raise its version | `test_checks_and_decision.py` |
| Which attempts become training rows | `dataset.py` | `test_dataset.py` |
| What counts as a try to download | `downloads.py` | `test_downloads.py` |
| How many outside submissions a task takes | `submit` in `repair_service.py`, `FORGE_REPAIR_SUBMISSIONS_PER_HOUR` | `test_entry_points.py` |
| Limits, network, and cleanup | `forge/contracts/sandbox.py`, `forge/sandbox/lifecycle.py` | `tests/sandbox/provider_contract.py` |
| One provider's SDK calls | That provider's file in `forge/sandbox/` | The same contract suite |

`tests/architecture/test_repair_boundaries.py` fails when a station reaches into another one's job.

## What a report tells you

A report names the attempt, the task revision, the plan digest, the baseline it expected and the one it observed, the candidate digest, and each check with the digest of its evidence. The evidence sits beside the report in `repair_reports.evidence_json`. No API route or export reads that column.

| Situation | Decision | Reward | Training use |
|---|---|---|---|
| Every check passes with complete evidence | `accepted` | 1.0 | Positive |
| A check fails in a healthy sandbox | `verified_failure` | 0.0 | Negative, in its own file |
| The change touches something it must not | `rejected` | none | None, kept for audit |
| The sandbox fails, evidence is missing or conflicting, or the baseline is wrong | `quarantined` | none | None |

An agent's claim of success is recorded and never read by the decision.

To repeat a check without the agent, run `forge repair reverify`. A settled verdict is returned as stored. After a quarantine, or once `VERIFIER_VERSION` or `SCORING_VERSION` changes, the checks run again and add a new report. Old reports stay.

This is a real report on the plausible fix, as a submitter sees it. The public tests had passed.

```json
{
  "report_id": "rep-81c0991dd266f4177e498da9",
  "attempt_id": "pilot-plausible-a1",
  "revision_id": "batch_replay@dab5882501b1",
  "try_number": 1,
  "verifier_version": "repair-verifier/1",
  "scoring_version": "binary_final_state/1",
  "decision": "verified_failure",
  "correctness": "incorrect",
  "reasons": ["failed_check:t2"],
  "reward": 0.0,
  "checks": [
    {"check_id": "t1", "kind": "target", "status": "passed"},
    {"check_id": "t2", "kind": "target", "status": "failed"},
    {"check_id": "t3", "kind": "target", "status": "passed"},
    {"check_id": "t4", "kind": "target", "status": "passed"},
    {"check_id": "r1", "kind": "regression", "status": "passed"},
    {"check_id": "r2", "kind": "regression", "status": "passed"},
    {"check_id": "r3", "kind": "regression", "status": "passed"}
  ]
}
```

## The dataset

| File | Holds | Shape |
|---|---|---|
| `sft_pairs.jsonl` | Direct fixes, one row per step | `SftStep`, shared with every export |
| `grpo_rollouts.parquet` | First attempts, right and wrong | `RolloutRow`, shared with every export |
| `failure_dataset.jsonl` | Verified failures | `FailureEpisode` plus the failed check ids |
| `recovery_sequences.jsonl` | Failed attempts, the feedback, and the fix | `RecoverySequence`, with a label per attempt |
| `provenance.jsonl` | Every attempt, excluded ones included, with the reason | Ids and digests only |
| `dataset_manifest.json` | Counts, content digests, time, and cost | Written last |

A recovery needs a mistake to recover from. If every earlier failed attempt changed nothing, the rollout is excluded with the reason `nothing_to_recover`.

An accepted attempt is excluded with the reason `tried_to_download` when it, or an attempt before it, ran a command to fetch something over the network. That covers any package, not only the one under repair. The verdict stays the same. A failed attempt stays a negative. `download_steps` in `provenance.jsonl` lists the steps for every attempt. The check reads the commands, so it misses a script the agent wrote to a file and then ran.

Later attempts stay out of the GRPO file because they start from different code than the first attempt. Mask the failed turns when you train on recovery sequences: only the `recovered` turn is a demonstration.

A recovery row, shortened:

```json
{
  "episode_id": "pilot-recovery-a2",
  "task_name": "batch_replay@dab5882501b1",
  "behavior_model": "scripted:recovery",
  "attempt_ids": ["pilot-recovery-a1", "pilot-recovery-a2"],
  "attempt_labels": ["verified_failure", "recovered"],
  "messages": [
    {"role": "user", "content": "batchledger double-counts payments. ..."},
    {"role": "assistant", "content": "$ cat README.md ...\n$ python - <<'EOF' ..."},
    {"role": "user", "content": "exit code 1\n.F.\nFAIL: test_a_resent_batch_is_not_counted_twice ..."},
    {"role": "assistant", "content": "$ python - <<'EOF' ..."}
  ],
  "total_reward": 1.0
}
```

Two exports of the same records give the same `content_digest`. Only `created_at` differs.

An unknown cost is `null`, and one unknown cost makes the total `null`. Attempts by OpenAI-compatible and Anthropic agents record the tokens their provider reported. Nothing reports a price today, so cost per accepted example is unknown. Time per accepted example is measured, failed and rejected work included.

## The tasks

| Task | Code from | Split | The fault |
|---|---|---|---|
| `batch_replay` | Written for Forge | train | A resent batch is added twice |
| `cache_replace` | cachetools, MIT | train | Size drifts when a replaced key is itself evicted |
| `cache_ttl_refresh` | cachetools, MIT | train | A refreshed key keeps its old place in expiry order |
| `sorted_positions` | sortedcontainers, Apache-2.0 | train | Removal leaves the position index stale, in two classes |
| `sorted_set_update` | sortedcontainers, Apache-2.0 | train | Small in-place updates let the set and its list disagree |
| `query_zero` | jmespath.py, MIT | eval | The number 0 counts as false |
| `query_flatten` | jmespath.py, MIT | eval | `[]` binds too tightly and does not end a projection |

Each `source/` folder holds the package files at the upstream commit in `task.json`, unchanged, plus an empty lock file. `FORGE_TEST_NETWORK=1 pytest tests/repair/test_checked_in_tasks.py` compares them with upstream. Upstream's own tests are left out because they would give the fault away. The public test shows one symptom, and in all six tasks at least one wrong fix passes it.

No repository or fault family is in both splits. These are popular libraries, so assume a model has seen the correct code. Use private repositories for any result you want to publish.

## Add a task

Copy the layout of `examples/repair_tasks/batch_replay`:

- `task.json`: the objective, what may change, the budget, and the source commit.
- `source/`: the correct repository at that commit. `examples/repair_tasks/fixture_commit.sh` prints the commit of a checked-in folder.
- `setup/`: files laid over the source to seed the fault.
- `private/plan.json`: the image by digest, limits, checks, and which solutions must pass or fail. `lifetime_s` is the sandbox's lease and has to cover a whole attempt, the model's thinking time included.
- `private/solutions/`: at least one right solution and one plausible wrong one.

Then run `forge repair approve <folder>`. It requires the untouched code to fail exactly the target checks, every right solution to pass, and every wrong one to fail, twice each. Any later edit makes the revision unusable until you approve it again.

Set `FORGE_REPAIR_TASKS_DIR` to a folder outside this repository for real tasks. The Docker image ships none.

## Providers

`FORGE_REPAIR_SANDBOX` is `docker` or `daytona`. There is no default and no fallback. A provider that does not enforce the whole policy is refused with the reason.

| | Docker | Daytona |
|---|---|---|
| Install | Included | `uv sync --extra daytona`, then set `DAYTONA_API_KEY` |
| Network | None | Block-all, read back from the provider |
| Image identity | Digest checked against the running container | Registry reference recorded by Daytona, digest included |
| Process limit | cgroup | `ulimit` per user |
| Checked by | `FORGE_TEST_DOCKER=1 pytest tests/sandbox/test_docker_provider.py` | `FORGE_TEST_DAYTONA=1 pytest tests/sandbox/test_daytona_provider.py -k Live` |

The Daytona adapter passes the contract suite against a stand-in client. Nobody has run it against a live account yet. Run its test before you depend on it. It creates billed sandboxes.

Every sandbox carries a lease. It ends itself when the lease runs out, and a scheduled job removes any that remain.

## Threat model

Protected against, with tests:

- Editing tests, build files, or anything outside the declared scope. The whole submission is rejected.
- Printing success or exiting with 0. The checker compares outputs with answers it never sends.
- Links, devices, path tricks, and oversized files in a collected workspace.
- Files or processes from the agent's sandbox reaching the verifier's.
- An outage recorded as a failure, or a duplicate delivery recorded twice.
- A caller naming its own checks, image, or reward. The request has no such fields.

Not solved:

- The checks are finite. A wrong fix that satisfies all of a task's checks is accepted.
- The private plans here are in a public repository, so they demonstrate the mechanism and measure nothing about secrecy.
- Candidate code sees each check's inputs while it runs. It has no network, and it could still recognize an input it has met before.
- A candidate that breaks its own sandbox gets quarantined. That avoids a false label and hides a possible attack, so watch the quarantine rate.
- A submitter learns which check ids failed, so repeated submissions leak information about the plan. Each task takes 30 new submissions an hour over the API by default, from all callers together. That slows the leak and does not stop it, and one caller is able to use up the hour for everyone. The CLI has no limit.
- Docker shares the host's kernel. Use a machine you are prepared to lose for hostile code.
- On Daytona, the provider's own agent runs inside the sandbox and Forge trusts it.
- Outside submissions carry no history Forge saw, so they get a verdict and never become training data.

## Decisions before this change

One repository task, traced from generation to export at `c22dc31`:

| Decision | Owner and callers | Evidence | Trust | Change | Test |
|---|---|---|---|---|---|
| Is a generated task usable | `taskfactory/pass_k.py`, called by the pipeline | Golden solution passes k fresh runs | High | Reused as the idea behind approval. Approval adds wrong solutions that must fail | `test_tasks_and_approval.py` |
| What the agent does next | `taskfactory/attempt.py`, called by calibration | The model's own steps | Observation only | Turn loop extracted as `take_turns`, shared by both callers | `tests/taskfactory/test_attempt.py`, `test_rollout.py` |
| Did a CLI or repo attempt pass | `envgen/grading_sandbox.py`, used by the task factory's CLI runner and `tiered_reward.py` | Checks on a snapshot of the agent's container | Medium. The snapshot holds everything the agent left | Untouched. Repairs rebuild from a clean baseline instead | `test_verifier.py` |
| Did a code episode pass | `trust_boundary/adapters/code.py`, called by `VerifierTrustBoundary` | Fields the episode reported | Low. No evidence counted as a pass | No evidence, an explicit failure, or conflicting reports now fail | `test_unsupported_success_claims.py` |
| Did a data, tool-use, or computer-use episode pass | The other adapters in `trust_boundary/adapters/` | Fields the episode reported | Low. No evidence counted as a pass | One failed `no_evidence` check | `test_unsupported_success_claims.py` |
| Which adapter judges a task | `resolve_group_spec` in `trust_boundary/boundary.py` | The task's declared group | Low. A plain dict's group was ignored, so a code task reached the tool-use adapter | The declared group is honored | `test_unsupported_success_claims.py` |
| Does an empty check list pass | `contracts/types.py`, `contracts/versioning.py` | None | None | An empty suite never passes | `test_unsupported_success_claims.py` |
| Reward | `VerifierComposer` and its presets | Check results | High | Reused, with the binary preset | `test_checks_and_decision.py` |
| Outage or failure | `runtime/reliability/failures.py` | Exception type | High | Sandbox errors extend it | `tests/sandbox/test_lifecycle.py` |
| Row shapes and files | `contracts/dataset_rows.py`, `export_writers/` | Stored records | High | Reused. Calibration's second copy of the writers is gone | `tests/backend/test_calibration_api.py`, `test_exports.py` |

## Measured so far

Ten rollouts of a local `qwen4` on the one example task, on Docker, 2026-12-29:

- 9 of 10 accepted on the first attempt, 10 of 10 by the last. All 11 attempts count.
- The one failed attempt ended when the model answered without a usable tool call. It had edited nothing, so its recovery is a restart and not a repaired mistake. The export still labels it a recovery.
- 1,019 seconds of attempts and verification, or 102 per accepted rollout. Cost is unknown.
- Nobody audited the verdicts, so the false-accept rate is unknown.

The task is too easy for this model to say anything about training value.

Twelve rollouts of the same model on the six library tasks, two each, 2026-12-28:

- Nine have no verdict. The tasks gave their sandboxes a 600 second lease and the model needed longer, up to 45 minutes for 20 steps. That was a mistake in the tasks. Their lease is now an hour.
- Three finished, `query_zero` twice and `sorted_set_update` once, and all three were accepted on the first attempt.
- The run took 14,246 seconds and 1,672,253 tokens, outages included.

Forge had shown each dead sandbox to the model as a failing command, so the model kept working for up to 14 more steps. A rollout now stops at the first command a dead sandbox fails. Three verdicts say nothing about how hard these tasks are.

One more rollout on each of the six, with the hour-long lease, 2026-12-29:

| Task | Result | Attempts | Seconds | Tokens |
|---|---|---|---|---|
| `cache_replace` | Accepted on the second attempt | 2 | 4,158 | 875,099 |
| `cache_ttl_refresh` | Accepted | 1 | 1,950 | 188,821 |
| `sorted_positions` | Accepted | 1 | 1,381 | 164,271 |
| `sorted_set_update` | Accepted | 1 | 826 | 151,066 |
| `query_zero` | Accepted | 1 | 186 | 52,376 |
| `query_flatten` | No verdict. The lease ended after 17 of 20 steps | 1 | 4,915 | 193,928 |

- The first attempt at `cache_replace` used all 20 steps and edited nothing. The second is a restart, so the export leaves it out of the recoveries.
- No patch passed the public test and then failed verification. Nobody audited the verdicts.
- `query_flatten` had no verdict from any of its first three rollouts. An hour is too short for this model on this machine, so its lease is now three hours.
- One rollout per task is too few to rank the tasks by difficulty.

The model tried to download the published library with `pip download` in 6 of these 18 rollouts. Every try failed, because the sandbox has no network. The export now keeps accepted attempts like these out. In the 2026-12-29 run that removes `sorted_set_update` and `cache_replace`, which leaves two direct fixes and one negative to train on.

One rollout of `query_flatten` with the three hour lease, 2026-12-29:

- Accepted on the second attempt. The first used all 20 steps, edited nothing, and tried `pip download`. So this is a restart and not a repaired mistake.
- The second attempt also used all 20 steps and never submitted. Forge collected its workspace when the steps ran out, and the patch passed all nine checks.
- The attempts took 1,451 and 6,376 seconds, and 1,013,566 tokens together.

Every library task now has at least one accepted rollout from this model.

## A larger experiment, proposed and not run

Question: does training on targeted Forge repairs beat the same number of tokens from public or random tasks?

- Four arms: public data, random Forge tasks, Forge tasks aimed at measured weaknesses, and public plus targeted.
- Hold the base model, training tokens, compute, and decoding budget equal.
- Split by repository and task family before generating anything. Keep whole families for evaluation, and never train on a family you evaluate.
- Report pass@1 and pass@k on held-out families, performance kept on unrelated tasks, and cost per point gained. Give confidence intervals over at least three training seeds.
- Count every failure and outage in the denominator. Leave the false-accept rate unknown until people audit a sample.
- Start only after 20 or more approved tasks from several repositories exist. There are seven today, from four.
