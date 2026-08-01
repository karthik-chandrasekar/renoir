# RENOIR pilot — preregistered implementation

Code for the ≤$100 pilot of **"Reopen What Broke: Execution-Conditioned
Re-Masking for Repository-Grounded Diffusion Code Repair"** (§4 of the draft).
Phase 0 (SynRepo + localization gate) is CPU-only and free; Phases 1–3 need
one 24GB GPU (4090/A40 class).

## Preregistration (frozen before any GPU spend)

**Hypotheses.** H1: program-aligned blocks + graph-gated joint denoising beat
fixed blocks and independent decoding on multi-block reconstruction
(consistency errors, co-adaptation). H2: execution evidence is a better
re-masking signal than intrinsic confidence. H3: selective re-masking beats
full regeneration at matched budgets. H4: heuristic/learned evidence recovers
≥50% of the oracle-localization gap. H5: the advantage is not explained by
localization alone (diffusion arm (d) beats AR arm (g) under the *same*
localization).

**Gates.**
- **G0** (before training): trace-heuristic localization on test episodes,
  top-1 ≥ 0.60 and top-3 ≥ 0.85. *Measured at n=120 during development:
  top-1 0.692, top-3 0.925 — PASS (rerun at full n with `01_gate_g0.py`).*
- **G1** (after training): B-sem single-block test-pass reconstruction ≥ 0.70
  on held-out repos (from `20_exp1_generation.py`, bsem/joint/single).
- **G2**: oracle re-masking (f) beats full regeneration (a) by ≥ 10 pts
  pass@budget.
- **G3**: (d) or (e) recovers ≥ 50% of the (a)→(f) gap AND beats (c) AND
  beats (g). Computed by `40_report.py::evaluate_gates`.

If G0 or G1 fail, stop and report; do not tune past a gate after seeing
downstream results.

**Success criterion (pass@budget).** All originally-failing tests pass AND no
originally-passing test is broken, within ≤4 rounds, 16 decode steps/round,
k=2 blocks/round for selective arms (a regenerates its implicated region by
design; its token count is a reported metric, not matched).

**Split hygiene.** Repos by seed: train 0–3999, scorer-train 4000–4299, test
5000–5399, OOD-families test 6000–6099. Template families `discount` and
`safe_div` are excluded from training generation and appear only in the OOD
split. The learned scorer trains without `swap_call`/`inconsistent_pair`;
test episodes use all operators, so arm (e) is scored partly on held-out
operator classes. Three seeds (0/1/2) for training and ladder runs;
percentile-bootstrap CIs over episodes.

**Arms ↔ paper.** a_full, b_random, c_confidence (intrinsic self-confidence,
1 probe NFE), d_heuristic (trace evidence, failure-typed weights),
e_learned (logistic over the same features), f_oracle (injected region),
g_ar_heuristic (AR generator + arm-(d) localization — the confound control).

## Verified on CPU during development (this sandbox, $0)

- 12/12 clean generated repos pass their own tests; mutant kill rate ~85%
  with assertion/signature/exception coverage and ~15% cross-file episodes.
- Mini-G0 (n=120): top-1 0.692, top-3 0.925. Known, documented limitation: a
  constant with a single reader is value-ambiguous with that reader from
  coverage alone (const top-1 ≈ 0, top-3 0.70) — headroom for arm (e).
- Attention gating is exact: unit test asserts *zero* cross-block leakage for
  non-adjacent blocks and >0 flow context→canvas and future→past. (This test
  caught a real two-hop leakage path through context rows during development;
  context is now read-only conditioning.)
- All three decode modes, AR generation, the full seven-arm ladder, splice
  guards, metrics, and gate evaluation ran end-to-end with a tiny random
  model (`tests/`, 9 tests).

## Running

```bash
pip install -r requirements.txt          # RunPod images usually have torch
python -m pytest tests/ -q               # ~40s CPU sanity
# Phase 0 (CPU, ~1–2 h for full manifests):
python scripts/00_make_data.py && python scripts/01_gate_g0.py
# Phases 1–3 (GPU):
sh scripts/run_all_gpu.sh                # or run the steps inside selectively
```

Offline/cheap smoke: set `tokenizer: byte` and `backbone: {kind: tiny}` in
the configs — no HF download, runs anywhere, exercises everything but model
quality.

**Cost mapping (from §4.8):** 3 backbones × 3 seeds ≈ 9 × 2–3 GPU-h ≈ $25–35
on a 4090; Exp1 ≈ $5; Exp2 ladder (7 arms × ~400 episodes × 3 seeds, ≤4
rounds × 16 steps) ≈ $10–15; total ≈ $45–55 with the rest as reserve.

## Pilot simplifications (declared)

1. **Canvas + pad slack** for variable-length edits: each re-opened block gets
   `len + max(8, 0.25·len)` positions; the model learns to emit `<|renoirpad|>`
   after content; pads are stripped at splice. (DreamOn-style native variable
   length is future work.)
2. **Shifted prediction** (logits at i−1 supervise token i) to exploit the
   SmolLM2 AR init, per the DiffuGPT/DiffuLLaMA/Dream adaptation recipe;
   `shift: false` gives the LLaDA-style unshifted head.
3. **Syntax guard at splice**: block proposals that leave their file
   unparseable are rejected (budget still charged), identically across arms.
   Consequence: the harness never sees model-caused syntax errors; the
   compiler-error mask topology is exercised only via the guard.
4. **Evidence acts through masks only** (`include_failure_text: false`):
   policies differ solely in *where* they re-noise; no failure text is added
   to the context, so arms are comparable. Flip the flag for the
   evidence-in-context ablation.
5. **Context is read-only conditioning** in gated attention (prevents
   two-hop cross-block leakage; see `tests/test_masks_and_decode.py`).
6. **AR decode is uncached** (exact NFE accounting); enable KV caching if arm
   (g) wall-time matters on your box.
7. Graph-gate radius 1 over CALLS/TESTS/READS/CONSTRUCTS; shells are not
   given special treatment beyond L1 keeping the def line visible.

## Layout

```
renoir/synrepo/     generator, typed graph, mutations, harness, episodes
renoir/controller/  evidence features, heuristic localizer, learned scorer
renoir/data/        serialization (canvases/pads/spans), task sampling
renoir/modeling/    backbones, gated attention, diffusion + AR, trainer
renoir/repair/      policy arms a–g, episode loop + budget ledger
renoir/eval/        metrics (pass@budget, unsupported edits), static checks
scripts/ configs/ tests/
```
