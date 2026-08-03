# LCB Semantic Proxy Fixtures

`proxy_dev_demo.jsonl` is a tiny 4-sample scorer smoke test.

`pilot_proxy_dev.jsonl` is the first deterministic semantic-proxy pilot:

- 6 source problems
- 4 probes per problem
- 24 total samples
- no LCB v6 lockbox content
- all correctness decisions are text/schema matching or local execution

`predictions_pilot_oracle.jsonl` is an oracle prediction file used to verify the pilot pack scores to 1.0 before
model inference is wired in.

Run:

```bash
python scripts/score_lcb_semantic_proxy.py \
  --dataset tests/fixtures/lcb_semantic_proxy/pilot_proxy_dev.jsonl \
  --predictions tests/fixtures/lcb_semantic_proxy/predictions_pilot_oracle.jsonl
```

To collect model predictions from an OpenAI-compatible server:

```bash
OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=EMPTY MODEL_NAME=<served-model> \
python scripts/run_lcb_semantic_proxy_openai.py \
  --dataset tests/fixtures/lcb_semantic_proxy/pilot_proxy_dev.jsonl \
  --output outputs/lcb_semantic_proxy_pilot/<served-model>.jsonl

python scripts/score_lcb_semantic_proxy.py \
  --dataset tests/fixtures/lcb_semantic_proxy/pilot_proxy_dev.jsonl \
  --predictions outputs/lcb_semantic_proxy_pilot/<served-model>.jsonl \
  --summary outputs/lcb_semantic_proxy_pilot/<served-model>.summary.json
```
