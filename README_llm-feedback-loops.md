# LLM Feedback Loops — Self-Correcting Code Generation

A practical exercise demonstrating how an LLM can improve its own output by running it, checking the results, and feeding failures back in as context for a retry.

---

## The Task

Have an LLM write a Python function, `process_data`, from a plain-language spec — then use automated test execution as a feedback signal to catch bugs and gaps the model missed, and let it self-correct.

---

## Why Feedback Loops?

A single LLM code-generation call has no way to know if its output is actually correct — it can only pattern-match against the request. Closing the loop means:

- The generated code is **actually executed**, not just eyeballed
- Failures are captured as **structured, specific feedback** (which test failed, expected vs. actual, or the traceback if it didn't even run)
- That feedback is fed back to the model as context for a **new attempt**, rather than trusting the first draft
- The cycle can repeat automatically, up to a retry limit, stopping as soon as tests pass

---

## The Pipeline

```
Task description
   │
   ▼
Generate code (LLM)  ──┐
   │                   │
   ▼                   │
Execute against        │
test cases             │
   │                   │
   ▼                   │
All passed? ──No──► Format failures as feedback ──► back to LLM (retry, up to 3x)
   │
  Yes
   │
   ▼
Final working code
```

### `execute_code` — running untrusted, LLM-generated code safely

Executes the generated function in its own namespace (isolated from the script's globals), captures anything it prints, and runs it against each test case. If a test case expects an *exception type* (e.g. `ValueError` for an invalid mode), a raised exception of that type counts as a pass rather than a failure.

### `format_feedback` — turning raw results into a prompt-ready message

Converts the pass/fail counts and failure details into a plain-text summary the model can act on: which test failed, what was expected vs. what came back, or the full traceback if the code didn't run at all.

### The deliberately underspecified task

`task_description` only defines `'sum'` and `'average'` modes and says nothing about empty lists, non-numeric values, or a `'median'` mode. The first round of test cases matches the spec exactly (and passes). A second, harder set of test cases then introduces exactly those edge cases — exposing gaps the model's first draft didn't anticipate, without changing the code at all.

### Manual feedback cycle, then an automated loop

The script first walks through **one** feedback cycle by hand: generate → test → build a feedback prompt from the failures → ask the model to fix it → re-test. It then wraps that same pattern into a loop (`for i in range(3)`) that repeats automatically, tracking every iteration's code and pass/fail counts in `iterations`, and stopping early the moment a generation passes all test cases.

---

## Key Takeaway

> An LLM's first attempt at code is a draft, not a guarantee. Pairing generation with automated execution — and feeding real failures back as context — turns one-shot code generation into an iterative process that reliably converges on working code, without a human manually debugging each round.

---

## Files

| File | Description |
|---|---|
| `llm-feedback-loops.py` | Main script — task spec, test cases, code generation, execution/feedback formatting, and the self-correction retry loop |