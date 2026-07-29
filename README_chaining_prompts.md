# Prompt Chaining — Insurance Claim (FNOL) Processing Pipeline

A practical exercise demonstrating prompt chaining: breaking one complex task into a sequence of smaller LLM calls, each validated before its output is passed to the next.

---

## The Task

Process a First Notice of Loss (FNOL) report — free-form incident text — through three chained stages to produce a structured, validated claim record ready for downstream processing.

---

## Why Chain Prompts?

A single "do everything" prompt (extract data, assess severity, and decide routing all at once) is harder for the model to get right and harder to validate. Splitting the task into stages means:

- Each stage has one clear job and a narrow, well-defined output schema
- Each stage's output can be validated *before* it's trusted as input to the next
- A failure at any stage stops the bad data from propagating further

---

## The Pipeline

```
FNOL text
   │
   ▼
Stage 1: Extract  →  Gate 1 (Pydantic validation)
   │
   ▼
Stage 2: Assess Severity  →  Gate 2 (Pydantic validation + cost-range check)
   │
   ▼
Stage 3: Route  →  Gate 3 (Pydantic validation)
   │
   ▼
Structured claim record
```

### Stage 1 — Extraction (`extract_claim_info`)

Extracts structured fields from the raw FNOL text: `claim_id`, `name`, `vehicle`, `loss_desc`, and `damage_area` (a constrained list of valid damage locations).

**Gate 1** parses the model's JSON response and validates it against the `ClaimInformation` Pydantic model — enforcing field lengths and restricting `damage_area` to a fixed set of allowed values. If validation fails, the claim is dropped (`None`) rather than passed downstream broken.

### Stage 2 — Severity Assessment (`assess_severity`)

Takes the validated claim info and asks the model to classify damage as `Minor`, `Moderate`, or `Major`, plus an estimated repair cost.

**Gate 2** validates the response against `SeverityAssessment`, and additionally checks that the estimated cost is sane for the assigned severity (e.g. a "Minor" claim shouldn't cost $10,000). This is a business-rule check on top of basic schema validation.

### Stage 3 — Routing (`route_claim`)

Takes the claim info and severity assessment together and asks the model to route the claim to the correct processing queue (`glass`, `fast_track`, `material_damage`, `total_loss`) with a priority level (1–5).

**Gate 3** validates the response against `ClaimRouting`.

### Handling Failures

Every stage function checks whether its input is `None` before calling the LLM — if an earlier stage failed its gate check, later stages skip that claim instead of crashing on missing data. This is what makes the chain resilient to a single bad extraction.

---

## Key Takeaway

> Prompt chaining turns one hard-to-verify task into a sequence of small, single-purpose LLM calls, each guarded by a validation "gate." This makes failures visible and localized (you know exactly which stage and which claim failed) instead of a single opaque end-to-end response.

---

## Files

| File | Description |
|---|---|
| `chaining_prompts.py` | Main script — sample FNOLs, 3-stage chained pipeline with gate checks, and final results table |