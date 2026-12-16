# PlantOps runtime update 2026.12.14.4 — 2026-12-14

This update makes grounding validation and query understanding request-scoped UI settings, removes rule-based question decomposition, and consolidates runtime values in the validated `application.yaml` configuration.

## Runtime behavior

- **Deterministic Grounding Validation** is an independent per-query toggle. The default is `generation.grounding_validation_enabled`; answer evidence-ID materialization and source labeling continue when validation is off. Fast mode returns selected source text and reports claim validation as not applicable.
- **Model-based Query Understanding** is an independent per-query toggle. The default is `query_understanding.enabled`. When off, PlantOps searches the unchanged original question. When on, a validated model `QueryPlan` supplies its own `specific_question_to_answer` retrieval queries and associated scope. If planning fails, PlantOps searches the original question only.
- Model-written requirement queries share one globally bounded candidate pool and one final reranking/selection pass. Semantic requirement coverage is only assessed when the model planner is active. It can request one bounded supplemental retrieval before answer generation.
- The optional semantic claim reviewer remains separately configured through `generation.evidence_review_all_claims`; it does not enable or disable deterministic source validation.

## Configuration

`application.yaml` is the runtime source of truth for model IDs, devices, retrieval limits, token budgets, retries, ingestion bounds, query planning, grounding defaults, and evaluation budgets. `YamlConfigReader` validates the complete config at load time, and the UI uses the same validator. Missing or invalid required settings fail with a named configuration error instead of silently falling back to application defaults.

The local query planner is configured as `Qwen/Qwen2.5-0.5B-Instruct` and disabled by default until it passes semantic plan validation. Its checkpoint is configured in YAML rather than embedded as a provider default.

## Deploying to Colab

Update the active Python modules and `application.yaml` together, then restart the Colab runtime before launching Streamlit. The sidebar displays the effective next-query value and YAML default for both toggles. The existing launch notebook remains `PlantOps_Getting_Started_Final.ipynb`.

Prompt-template YAML is loaded with a dedicated reader, separate from strict application.yaml validation. The UI uses a polished glass treatment with clearer typography and a calmer operations workspace. The launcher makes one tokenless Quick Tunnel request and allows up to 60 seconds for public health checks. If access is still unverified, it reports the tunnel process state, rechecks the local Streamlit origin, distinguishes runtime DNS failures from HTTP 502 responses, and prints the Cloudflared log tail. Use that tail to see whether the connector can reach the origin.

## Local verification

Run from this directory:

```powershell
python -m unittest discover -s tests -p 'test_*.py'
python tests/verify_normal_mode_contract.py
python -m compileall -q .
```

The regression suite covers request overrides, planner-off/no-construction behavior, original-question fallback, model-authored retrieval text, reviewer/validator independence, config validation, evidence materialization, and the shared supplemental retrieval budget. No live GPU, hosted-model, Chroma, Neo4j, Colab, or Streamlit session is exercised by these local checks.
