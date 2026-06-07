# Types of Prompts

A Python project demonstrating how prompt refinement affects LLM output quality,
using a workspace decluttering task as the example.

## Overview

This project explores 3 different ways of prompting an LLM, showing how
small changes to a prompt can dramatically change the response.

---

## The 3 Types of Prompts

### 1. The Baseline: A Generic Prompt
A simple request with no context or constraints.
- **System Prompt:** `You are a helpful assistant.`
- **User Prompt:** `Give me a simple plan to declutter and organize my workspace.`
- **Result:** A standard 10-step plan, not tailored to any specific person's needs.

### 2. Adding a Professional Role
Assigned a professional persona to enhance expertise and tone.
- **Code:** `role_system_prompt = "You are a certified professional organizer."`
- **Result:** More professional-sounding steps like "Gather Supplies" and "Create Zones."

### 3. Introducing Concrete Constraints
Added specific real-world limitations that required prioritization.
- **Code:** `constraints_system_prompt = f"""{role_system_prompt}. I have only 15 minutes. I want to keep sentimental items but maximize desk surface."""`
- **Result:** A compact, 15-minute timed plan that addressed time, priorities, and budget.

---

## Key Takeaways

- Vague instructions require large, expensive models to produce useful output.
- Specific prompts (role + constraints) unlock cheaper, faster models for planning tasks.
- **Chain-of-Thought** and **Prompt Chaining** help break problems into logical steps,
  making the model's reasoning explicit and controllable.

---

