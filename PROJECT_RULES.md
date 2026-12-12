# Project Rules (Global Constraints)

1. **CPU only.** No CUDA, no GPU libs. Must run on a laptop with 8 GB RAM and on free CPU hosting.
2. **MVP scope.** Only what is listed in `PROJECT_PLAN.md`. No semantic/vector search, no map, no pattern-of-life, no NL rules, no fine-tuning.
3. **Two input adapters, one pipeline.** `TextAdapter` (simulated frames) and `VideoAdapter` (real clip). Both emit the same `Frame` objects. Everything downstream is source-agnostic.
4. **Precompute, then serve.** Heavy perception runs offline and writes to SQLite plus a few JPEG thumbnails. The deployed app never imports `torch` or `ultralytics`.
5. **Deterministic first.** Rules, events, and the index are pure Python and fully testable. LLM is used only for: one-sentence video summary, and follow-up Q&A phrasing. Both must have a no-API-key fallback.
6. **Python 3.11.** Type hints, pydantic v2 models, `pytest`, no global state.
7. **Simulated clock.** Video has no wall-clock, so `Frame.ts` = `scenario_start + frame_time`. Start time is a config value (this is how "midnight" alerts get tested).
8. **Every phase ends with a verification checklist the agent must run and paste the output of.** No phase is "done" on claims alone.

## Cross-Phase Rules
- Always: plan first, wait for approval, then implement. Small commits per deliverable.
- Never: add cherry-on-top features, GPU code, or heavy deps to `requirements-app.txt`.
- Each phase end: paste real command output (tests, timings), not summaries.
- If a decision is ambiguous, ask a short question instead of guessing.
