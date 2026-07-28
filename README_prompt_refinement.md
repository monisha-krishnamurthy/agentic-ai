# Prompt Refinement — Recipe Dietary Restriction Classifier

A practical exercise demonstrating how iterative prompt refinement improves an LLM's accuracy, reasoning, and reliability on a structured classification task.

---

## The Task

Given a recipe (ingredients + instructions) and a checklist of dietary restrictions (vegetarian, vegan, gluten-free, etc.), get an LLM to classify each restriction as `satisfied`, `not satisfied`, or `undeterminable` — with reasoning a human could actually trust.

---

## 1. The Initial Prompt and Evaluation

We started with a very plain prompt: analyze a recipe, determine if it satisfies a list of dietary restrictions, and respond in JSON.

Tested against **Classic Spaghetti Bolognese**, the results looked reasonable on the surface — it correctly flagged the recipe as not vegetarian, vegan, gluten-free, or dairy-free. But the walkthrough surfaced clear gaps:

- No explanation for *why* a recipe was classified a certain way
- Risk of the model misinterpreting ingredients
- Unclear handling of ambiguous cases
- No explanation given for `undeterminable` items

We got an answer, but not the reasoning behind it — and reasoning is what builds trust in the output.

---

## 2. First Refinement: Adding Context and a Structured Output

To close those gaps, the prompt was refined with two key changes:

- **Added context:** explicit definitions for each dietary restriction (e.g., "Vegetarian: No meat, poultry, or fish.")
- **Improved output format:** each restriction now returns a full object — `classification`, `explanation`, and `critical_ingredients` — instead of a bare label.

```
... for each dietary restriction, an object with the following properties:
- Classification, which is either satisfied, not satisfied, or undeterminable.
- Explanation, so a reasoning for this classification.
- And then the critical ingredients. These are the ones that determine the classification.
```

Result — the vegetarian classification for Spaghetti Bolognese went from a bare label to:

> "Vegetarian: not satisfied. Explanation: contains ground beef, which is meat, violating vegetarian restrictions. Critical ingredient: ground beef."

No longer a black box — a justified response.

---

## 3. Second Refinement: Handling Ambiguity and Adding an Example

The final refinement added:

- **A "Handling ambiguities" section** — explicit rules for edge cases (e.g., "consider 'vegetable oil' to be plant-based")
- **A few-shot example** — a fully worked analysis of "Basic Pancakes" showing the model the exact reasoning and output style expected

Tested against new recipes, the results were noticeably more nuanced:

- **Vegetable Stir Fry:** correctly identified as vegetarian, but flagged `not satisfied` for vegan — noting some soy sauces contain animal-derived additives. (Its reasoning about tofu was a bit off — a reminder that models aren't perfect, even with a well-refined prompt.)
- **Chocolate Chip Cookies:** correctly marked `nut-free` as `undeterminable`, since the nuts are listed as an optional ingredient — an accurate, careful call.

---

## Final Comparison

| Component | Initial Prompt | Final Prompt |
|---|---|---|
| **Role** | None specified | Dietary consultant |
| **Context** | Minimal | Detailed restriction definitions + ambiguity-handling rules |
| **Task** | Simple "analyze and classify" | Classify + explain reasoning + identify critical ingredients |
| **Output Format** | Simple JSON | Structured JSON object per restriction (classification, explanation, critical_ingredients) |
| **Examples** | None | One complete few-shot example |

---

## Key Takeaway

> Iteratively refining a prompt — adding role, context, explicit ambiguity rules, and a few-shot example — turns a black-box classification into a transparent, more accurate, and more trustworthy one. Each refinement targeted a specific, observed weakness in the previous version's output.

---

## Files

| File | Description |
|---|---|
| `prompt_refinement.py` | Main script — sample recipes, prompt iterations, and side-by-side testing |