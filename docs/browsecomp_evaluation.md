# BrowseComp Evaluation Notes

## Current Entry Points

- `scripts/eval_browsecomp.py`: dependency-light BrowseComp runner.
  - Loads the official encrypted BrowseComp CSV.
  - Decrypts questions and answers locally.
  - Supports OpenAI Responses API, plain chat-completions, and an OpenAI-compatible browser-agent loop.
  - Uses the official-style judge prompt and writes JSONL predictions plus an aggregate summary.
- `scripts/eval_browsecomp.sh`: generic shell wrapper.
- `scripts/eval_browsecomp_dev_subset.sh`: cost-controlled fixed dev subset for checkpoint trend checks.
  - Defaults to 20 questions, fixed seed `20260521`, Serper search, max 5 search calls per question,
    and sqlite search cache at `eval_results/search_cache/serper_browsecomp_dev.sqlite`.
- `scripts/run_openresearcher_browsecomp.sh`: OpenResearcher-style wrapper for local OpenAI-compatible chat APIs.
  - Defaults to `openai-compatible-agent`.
  - Provides `search`, `visit`, and `find_text` tools, with backward-compatible handling for old `open_url` tool calls.
  - Supports Bing RSS/free fallback or Serper for search, and Jina reader/raw HTML for page content.
  - For Qwen/vLLM targets, target chat payloads default to `chat_template_kwargs={"enable_thinking": false}`. Scorer payloads omit this field unless `BROWSECOMP_SCORER_CHAT_TEMPLATE_ENABLE_THINKING` is set.
  - Scoring is pipelined by default with `BROWSECOMP_SCORER_WORKERS=1`, so completed agent responses can be judged in the background while the next sample runs. Set `BROWSECOMP_SCORER_WORKERS=0` for fully synchronous scoring.

## Recommended Smoke Command

```bash
OPENAI_BASE_URL=http://127.0.0.1:30131/v1 \
OPENAI_API_KEY=... \
BROWSECOMP_MODEL=gemini-2.5-pro \
BROWSECOMP_SCORER_MODEL=gpt-4.1 \
BROWSECOMP_CHAT_TEMPLATE_ENABLE_THINKING=false \
BROWSECOMP_SCORER_CHAT_TEMPLATE_ENABLE_THINKING=unset \
BROWSECOMP_SEARCH_PROVIDER=serper \
SERPER_API_KEY=... \
BROWSECOMP_LIMIT=1 \
OUTPUT_DIR=eval_results/browsecomp_openresearcher_smoke \
bash scripts/run_openresearcher_browsecomp.sh
```

The in-house `gpt-4.1` target path currently hits Azure content filtering on at least one BrowseComp item, so use it primarily as the scorer unless the provider policy changes.

## Cost-Controlled Dev Subset

Serper quota is limited. During training, do not run full BrowseComp repeatedly. Use the fixed dev subset first:

```bash
export OPENAI_BASE_URL=http://<target-host>:<port>/v1
export OPENAI_API_KEY=EMPTY
export BROWSECOMP_MODEL=<served-model-name>
export SERPER_API_KEY=<serper_api_key>
export BROWSECOMP_SCORER_BASE_URL=http://<judge-host>:30131/v1
export BROWSECOMP_SCORER_API_KEY=<judge_api_key>
export BROWSECOMP_SCORER_MODEL=<judge-model-name>
bash scripts/eval_browsecomp_dev_subset.sh
```

Defaults:

- `BROWSECOMP_LIMIT=20`
- `BROWSECOMP_SEED=20260521`
- `BROWSECOMP_SEARCH_PROVIDER=serper`
- `BROWSECOMP_MAX_SEARCH_CALLS=5`
- `BROWSECOMP_SEARCH_CACHE=eval_results/search_cache/serper_browsecomp_dev.sqlite`

This cache stores search results only. It does not cache model answers or judge outputs. Use it to compare base
and checkpoint behavior on the same questions without paying again for repeated identical search queries.

Only expand to 50 questions or full BrowseComp after the fixed subset shows stable improvement.

## Open-Source Scan

- OpenResearcher has first-class BrowseComp wiring in `run_agent.sh`, `data_utils.py`, `deploy_agent.py`, and `eval.py`. It is the closest match structurally: browser-agent loop plus BrowseComp judge. The native path expects its own Python 3.12/vLLM/tokenizer stack and either a local search service or Serper, so this repo currently keeps a lightweight compatible runner instead of vendoring the full project.
- MiroThinker contains BrowseComp and BrowseComp-ZH evaluation scripts and judge utilities, but it is a larger Hydra/uv application stack.
- OpenSeeker reports BrowseComp results and has search/visit tools, but the public eval entry expects a prepared JSONL dataset path rather than a direct official BrowseComp loader.
- Alibaba-NLP DeepResearch reports BrowseComp in docs, but the shallow scan did not show a ready direct BrowseComp runner comparable to OpenResearcher.

## Comparability Guidance

Treat this repo's `eval_browsecomp.py` as a smoke and internal A/B harness, not as the official
BrowseComp score path. It uses the official encrypted CSV and official-style grading prompt, but
the browser agent loop, search response format, page extraction, turn budget, and failure handling
are local implementation choices.

For externally comparable BrowseComp numbers, prefer one of these routes:

1. OpenResearcher native runner for OpenResearcher-style results:
   - `run_agent.sh results/browsecomp ... browsecomp serper ...`
   - `deploy_agent.py` uses up to 200 browser rounds, multi-worker async execution, Serper for
     BrowseComp, and `browser.search` / `browser.open` / `browser.find` tool semantics.
   - `eval.py` separately grades saved trajectories with the BrowseComp judge prompt.
2. Inspect Evals if the goal is a maintained benchmark harness rather than a specific research
   agent stack:
   - `inspect_evals/browse_comp` uses the official dataset URL plus SHA256 verification.
   - `with_browsing=True` runs an Inspect ReAct web-surfer with `web_search` and `web_browser`
     tools; a custom solver can be supplied for local agents.
3. MiroThinker/MiroFlow if the goal is a strong open deep-research runner:
   - Their public configs use large context windows, Serper/Jina, context management, multiple
     runs, and 300-turn BrowseComp/BrowseComp-ZH agent settings.
   - This is heavier to vendor, but better matches how recent high BrowseComp numbers are produced.
4. BrowseComp-Plus for reproducibility-focused deep-research evaluation:
   - Uses a fixed corpus/retriever setup and evaluates submitted run directories.
   - Better for isolating retrieval and agent behavior than live-web BrowseComp, whose search results
     and page extraction can drift over time.

Do not compare local-harness results directly against OpenResearcher, MiroThinker, Tongyi
DeepResearch, or OpenAI Deep Research numbers unless the agent runtime, search backend, turn budget,
sampling policy, and judge are explicitly matched.

## Known Gap

The current browser backend is enough to exercise the benchmark and produce judgeable records, but it is not equivalent to a production deep-research search stack. The main score gap is expected to come from search coverage, page extraction quality, and agent strategy, not from the BrowseComp decryption or judge loop.

Use `BROWSECOMP_SEARCH_PROVIDER=serper` for score-alignment runs. Use the default `bing_rss` only for free smoke tests.
Use `BROWSECOMP_MAX_SEARCH_CALLS` and `BROWSECOMP_SEARCH_CACHE` for cost-controlled checkpoint comparisons.

## OpenResearcher Result Alignment

OpenResearcher reports the following BrowseComp-related numbers in the paper:

- BrowseComp-Plus: OpenResearcher-30B-A3B `54.8`, GPT-4.1 `36.4`, Claude-4-Opus `36.8`, Gemini-2.5-Pro `29.5`.
- BrowseComp: OpenResearcher-30B-A3B `26.3`, OpenAI o4-mini `28.3`, Claude-4-Sonnet `12.2`, Kimi-K2 `14.1`, DeepSeek-R1 `8.9`, Nemotron-3-Nano `10.6`.

Their README states that BrowseComp uses the `serper` search backend, while BrowseComp-Plus uses a local BM25/dense search service over the released corpus/index.

The closest model currently available through the company OpenAI-compatible API is `us.anthropic.claude-sonnet-4-20250514-v1:0`, corresponding to the paper's Claude-4-Sonnet BrowseComp baseline. A qid-aligned first-10 smoke run with this repo's Bing/Jina browser backend produced:

- Local run: `0/10 = 0.0%`
- OpenResearcher published eval log on the same qids: `5/10 = 50.0%`
- Published full BrowseComp score for Claude-4-Sonnet: `12.2%`

The first-10 sample is too small to estimate the final score, but the per-qid gap already shows the local lightweight backend is not aligned with OpenResearcher's Serper-backed environment. For score alignment, prioritize reproducing their search backend and turn budget (`temperature=1.0`, `top_p=1.0`, up to 200 interaction turns) before changing judge logic.

Low-cost model attempts through the company API:

| Model | Relation to OpenResearcher results | Local qid 0-2 result | Notes |
| --- | --- | ---: | --- |
| `deepseek-v4-flash` | Cheap DeepSeek-family proxy; not the paper's `DeepSeek-R1` | `0/3` | Tool calls are malformed or final responses are empty. |
| `gpt-4o-mini` | Cheap OpenAI proxy; no OpenResearcher paper score | no records | Blocked by Azure content filter on BrowseComp target prompts. |
| `global.anthropic.claude-haiku-4-5-20251001-v1:0` | Cheap Anthropic proxy; paper reports Claude-4-Sonnet/Opus, not Haiku | `0/3` | Tool calls are valid but mostly repeated search; increasing to 60 turns and `temperature=1.0` still produced `0/3`. |
| `qwen3.5-flash` | Cheap Qwen proxy; no OpenResearcher paper score | `0/3` | Two of three final responses were empty; mostly repeated search with almost no open calls. |

These runs suggest that the cheapest available proxy models are not useful for score alignment until the browser environment is closer to OpenResearcher's Serper/search-open-find setup.

Local artifacts:

- `eval_results/browsecomp_claude_sonnet4_first10_comparison.jsonl`
- `eval_results/browsecomp_claude_sonnet4_first3/`
- `eval_results/browsecomp_claude_sonnet4_qid3_4/`
- `eval_results/browsecomp_claude_sonnet4_qid5_6/`
- `eval_results/browsecomp_claude_sonnet4_qid7_8/`
- `eval_results/browsecomp_claude_sonnet4_qid9/`
- `eval_results/browsecomp_deepseek_v4_flash_first3/`
- `eval_results/browsecomp_claude_haiku45_first3/`
- `eval_results/browsecomp_claude_haiku45_first3_temp1_turn60/`
- `eval_results/browsecomp_qwen35_flash_first3/`
