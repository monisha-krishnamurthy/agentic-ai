# Chain-of-Thought (CoT) Prompting — Retail Sales Analysis

A practical exercise demonstrating how Chain-of-Thought prompting improves LLM reasoning on a real-world retail analytics task.

---

## The Task

Guide an LLM to analyze retail sales, promotions, weather, and competitor pricing data — and correctly identify the cause of a significant sales spike.

---

## 1. Understanding the Data

Before prompting, a human analyst would notice:

- **The spike:** Product 5 shows a sharp sales increase on January 12th
- **Likely causes on that date:**
  - Heavy rain (possible shift to online shopping)
  - A competitor dropped their price for the same product by ~50%
  - A "Weekend Special" promotion for Product 2 launched — minor indirect effect possible

The goal: can a CoT prompt lead the LLM to the same conclusion?

---

## 2. CoT vs No CoT — A Simple Comparison

The first experiment compared two system prompts, identical except for one phrase.

**Without CoT:**
```
You are a meticulous retail demand analyst. Your task is to analyze provided 
sales data and promotion schedules to identify and explain significant sales spikes.
```

**With CoT:**
```
You are a meticulous retail demand analyst. Your task is to analyze provided 
sales data and promotion schedules to identify and explain significant sales spikes. 
Think step by step.
```

Adding *"Think step by step"* encourages the model to break down its reasoning, producing a more structured and logical analysis — closer to how a human analyst would approach the problem.

---

## 3. A More Structured Prompt

To get reliable, parseable output, the next step was a detailed user prompt with explicit instructions and a required output format:

**Instructions given to the model:**
- Find all sales spikes for each product
- For each spike, identify:
  - Date of the spike
  - Amount and percentage increase
  - Possible causes from sales data, promotions, weather, and competitor pricing
- Start with a structured analysis
- Conclude with the single largest spike in JSON format

**Model output:**
```json
{
  "date": "2024-01-12",
  "amount_before_increase": "114",
  "amount_after_increase": "342",
  "percentage_increase": "200.0%",
  "causes": [
    "Activation of the Weekend Special promotion for Product 2, which may have indirectly influenced sales of other products.",
    "Heavy competitor discounts on Product 5, boosting category interest.",
    "Heavy rain and a flood warning on the same day, which could have driven more online shopping activity."
  ]
}
```

The model correctly identified the spike, its date, and all three contributing factors.

---

## Reflection

| What worked well | Limitation noticed |
|---|---|
| Followed complex multi-part instructions | LLMs are not always reliable for precise math |
| Correctly identified the largest spike | Percentage calculations should be verified |
| Structured JSON output was parseable | — |

> The math was correct here (114 → 342 = ~200% increase), but LLMs can make arithmetic errors. This limitation is addressed in the next exercise using the **ReAct framework**, which gives the model access to tools like a calculator.

---

## Key Takeaway

> A single phrase — *"Think step by step"* — can meaningfully improve an LLM's reasoning quality. A structured prompt with explicit instructions and a defined output format takes it further, making responses both more accurate and easier to parse programmatically.

---

## Files

| File | Description |
|---|---|
| `cot_prompting.py` | Main script — data loading, chart generation, CoT prompt comparison |
| `lesson_2_lib.py` | Helper library — data generators, OpenAI client wrapper |