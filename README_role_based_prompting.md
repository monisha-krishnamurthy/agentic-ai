# Role Based Prompting

A Python project demonstrating how role-based prompting can be used
to create a convincing historical figure persona (Albert Einstein).

## Overview

This project explores 5 progressive steps of prompt refinement,
showing how layering details onto a prompt improves authenticity and output quality.

---

## The 5 Steps of Prompt Refinement

### 1. Plain Prompt
A generic helpful assistant with no role or persona assigned.
- Shows the default, untailored response as a control for comparison.

### 2. Baseline Prompt
A simple role-play instruction assigning Einstein as the character.
- No personality traits or historical context specified yet.

### 3. Persona-Specific Attributes
Adds personality, speech style, expertise, and historical context.
- Grounds the model in a specific identity and time period (1950).

### 4. Tone and Style
Adds conversational tone and linguistic style on top of the persona.
- Makes the character feel warmer, more human, and more consistent.

### 5. Q&A Format
Tests the fully refined persona with targeted questions.
- Evaluates consistency and authenticity across different topics.

---

## Key Takeaways

- Each prompt layer (role → persona → tone → questions) meaningfully improves output.
- Well-crafted prompts allow cheaper, faster models to produce high-quality responses.
- **Chain-of-Thought** and **Prompt Chaining** help break problems into logical steps.

---
