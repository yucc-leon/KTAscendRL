# Deep Research Train/Eval Strategy

## Goal

Run both training and evaluation for agentic search / deep research under the Ascend RL repository constraints.

The practical split should be:

- Evaluation: use live search with Serper to align BrowseComp-style public benchmarks.
- Training: avoid live search in rollout; use local or simulated search so RL is reproducible and affordable.

This matches `stage2plan.md`: the training baseline is local `search/open/finish`, while live-web benchmarks are for external validation.

## Project Options

| Project | Model API fit | Search fit | BrowseComp fit | Recommendation |
| --- | --- | --- | --- | --- |
| OpenResearcher | Native path is GPT-OSS/Harmony and not a clean fit for the company chat API | Serper for BrowseComp; local BM25/dense for BrowseComp-Plus | Strong reference implementation and public eval logs | Use as evaluation reference and config target, not as the first training stack. |
| OpenSeeker | Best `/v1/completions` fit; parses text tool calls | Serper/Tavily + Jina; easy to add Bing/DDG provider | Reports strong BrowseComp scores | Best candidate if we deploy a completions-compatible model server; also good for SFT trajectory format. |
| Tongyi DeepResearch | Uses OpenAI chat-completions style | Serper + Jina | Has BrowseComp/xbench evaluation code | Good fallback for chat API evaluation; heavier than OpenSeeker for local training integration. |
| MiroThinker | OpenAI-compatible chat-completions via Hydra config | Serper/Jina/Sogou-style MCP tools | Has BrowseComp scripts | Good benchmark runner candidate, but heavier runtime stack. |
| Current KTAscendRL harness | Works with company chat API now | Bing/Jina or Serper | Official BrowseComp data + judge already integrated | Keep as smoke/eval harness and as bridge while upstream projects are adapted. |

## Recommended Route

### Route A: Fastest End-to-End

Use KTAscendRL for training and evaluation plumbing:

1. Keep `scripts/eval_browsecomp.py` as the benchmark smoke harness.
2. Use `BROWSECOMP_SEARCH_PROVIDER=serper` for score-alignment runs.
3. Build a small local search environment from Serper/Jina outputs:
   - sample questions from BrowseComp-like or HotpotQA/2Wiki/MuSiQue tasks;
   - query Serper once or a few times offline;
   - store search results and opened pages as local docs;
   - train RL against local `search/open/finish`.
4. Use Serper only for eval and offline data bootstrap, not for every RL rollout.

Why: this gets a train/eval loop running without waiting for a perfect external agent stack.

### Route B: OpenSeeker-Aligned

Use OpenSeeker if a `/v1/completions` model server is available:

1. Deploy local Qwen/OpenSeeker-style model behind `/v1/completions`.
2. Run OpenSeeker generation with `SEARCH_PROVIDER=serper`.
3. Convert its trajectories into SFT cold-start data for KTAscendRL.
4. Train with local search RL in verl/GRPO.

Why: OpenSeeker has the closest code shape for text tool-call agents and reports strong BrowseComp scores.

Blocker: the current company API mostly supports `/chat/completions`; `gpt-4.1` and similar models do not support `/v1/completions`.

### Route C: OpenResearcher Evaluation Only

Use OpenResearcher primarily as a benchmark reference:

1. Keep its Serper-backed BrowseComp config as the target eval setup.
2. Compare qid-aligned results against its public logs.
3. Do not use its native runtime as the first training environment unless the GPT-OSS/Harmony/completions path is ready.

Why: it is valuable for score comparison, but heavier to adapt for Ascend RL training.

## Current Serper Smoke

Serper API connectivity is working.

One qid-aligned BrowseComp smoke with `Claude Sonnet 4 + Serper`:

- Output: `eval_results/browsecomp_sonnet4_serper_qid0/`
- The agent found the right entity, Ken Walibora, and opened relevant pages.
- It answered the wrong year (`1985-1986` vs correct `1988-96`).

Interpretation: Serper fixes much of the search recall problem compared with Bing/Jina, but the agent still needs better evidence reading and verification. That is exactly the training target for local Search-and-Verify RL.

## Training Data Plan

Use three data sources, in increasing difficulty:

1. Direct lookup local QA:
   - small corpus;
   - one gold document;
   - deterministic answer reward.
2. Multi-hop local QA:
   - HotpotQA / 2WikiMultiHopQA / MuSiQue;
   - gold docs plus distractors;
   - reward includes answer and opened gold-doc hit.
3. BrowseComp-style bootstrapped tasks:
   - use Serper/Jina offline to build candidate evidence pages;
   - do not expose encrypted benchmark answers in training;
   - train on analogous or generated tasks, not official test answers.

## Evaluation Plan

1. Local eval:
   - local search QA accuracy;
   - gold doc recall@k;
   - opened gold doc rate;
   - citation support;
   - tool budget.
2. Public benchmark eval:
   - BrowseComp with Serper;
   - OpenResearcher qid-aligned subsets;
   - later BrowseComp-Plus if the fixed corpus/index is installed.
3. Code benchmark remains separate:
   - LiveCodeBench via EvalScope, already aligned for Qwen3-4B.

## Next Concrete Step

Build the local search RL baseline before optimizing BrowseComp score:

1. Use the current zero-shot local search diagnostic before SFT:
   - `scripts/run_local_search_smoke.sh`
   - data: `data/local_search_smoke/{docs,tasks}.jsonl`
   - initial qwen3.5-flash smoke: `3/3`, finish rate `100%`, invalid action rate `0%`.
2. If the target instruct model keeps high tool-format success, skip SFT cold start and go directly to GRPO baseline.
3. Scale the local docs/tasks from the synthetic smoke set to HotpotQA / 2WikiMultiHopQA / MuSiQue style data.
4. Wire the environment into verl rollout and reward.
5. Use BrowseComp+Serper as evaluation only.

Cold start remains a fallback, not the default path. Add it only if zero-shot rollout has high invalid-action rate or low finish rate on the target model.
