# SearchAgent-Zero Upgrade Notes

Date: 2026-05-26

SearchAgent-Zero repo checked: `https://github.com/NLPJCL/SearchAgent-Zero`, commit
`c96c89223351c8a669be457edee91ba274d866ff`.

## Why It Matters

SearchAgent-Zero is a close match for this repository's DeepResearch/Search-R1 direction because it keeps the
training stack inside verl AgentLoop instead of building an unrelated external harness. Its public README reports:

- Search-R1 average score improved from `0.325` to `0.40707` on Qwen2.5-3B-Instruct.
- BrowseComp-Plus with Qwen3-8B reaches `37.95%` Accuracy and `50.87%` Recall after 300 steps.
- Main infra changes are abnormal trajectory monitoring/filtering, credit assignment for bad tool turns,
  search-result summary compression, turn-limit scheduling, and sync/fully-async RL entrypoints.

These are directly relevant to the local failure mode observed on 30B SFT checkpoints: the model can be made closer
to the prompt boundary with `<think>` prefill, but it still lacks a stable search-stop policy and often produces
invalid/mixed tool actions.

## Do Not Wholesale Replace Local verl

This repo already carries Ascend/NPU, MindSpeed/Megatron, Search-R1 smoke, BrowseComp, and checkpoint-conversion
adaptations. SearchAgent-Zero is based on a different upstream verl snapshot and its examples assume H20/CUDA-style
defaults. A direct overwrite would risk regressing the local NPU path.

Use staged backports instead.

## Backport Priority

1. Protocol-aligned eval profile.
   - Added locally: `scripts/eval_search_r1_qa.py --protocol openai_tools`.
   - Purpose: test Qwen native/OpenAI-compatible function calls with a `search` tool on the same fixed Search-R1 QA
     data before claiming a checkpoint is bad under XML-only protocols.

2. Search Agent metrics.
   - Backport abnormal trajectory fields from SearchAgent-Zero:
     `searched_query_count`, `tool_parser_error_count`, `too_many_tool_call_count`, `too_many_turn_count`,
     `response_truncated_count`, `too_long_seq_truncated_count`, `duplicate_search_result_count`.
   - Surface them through `AgentLoopOutput.extra_fields` and `trainer/ppo/metric_utils.py`.

3. Tool-agent loop policy controls.
   - Backport `max_queries_per_tool_call`.
   - Backport `turn_limit_schedule`.
   - Add duplicate-query and duplicate-result accounting before adding reward penalties.

4. Summary compression.
   - Backport `enable_tool_response_summary` and related self-summary/external-summary knobs only after the
     short Search-R1 path is stable.
   - First target ASearch/BrowseComp-style long-horizon search, not NQ/HotpotQA.

5. Credit assignment loop.
   - Add a new registered loop name rather than replacing `tool_agent`, for example:
     `tool_agent_credit_assignment`.
   - Keep the existing local `tool_agent` as the compatibility baseline.

## Validation Order

1. `CHECK_ONLY=1 SEARCH_R1_PROTOCOL=openai_tools bash scripts/eval_search_r1_qa.sh`
2. Run a 1-sample local Search-R1 eval against a served model with native tool calling enabled.
3. Run suite5 across NQ/HotpotQA/PopQA with `openai_tools` and compare against `tool_call` and `search_r1`.
4. Only if format success improves, start migrating SearchAgent-Zero training loop changes.
5. Re-run the official Search-R1 checkpoint and Qwen3-30B-A3B-Instruct calibrations after each backport batch.

## Current Interpretation

SearchAgent-Zero is a good upgrade target, but the first useful step is protocol alignment and instrumentation,
not longer training. If native function-call eval lowers invalid/mixed actions substantially, the previous XML-only
scores should be treated as harness compatibility diagnostics. If native function-call eval still fails, the model
is not reliably following search-agent behavior even under a friendlier protocol.
