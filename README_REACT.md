# ReACT Prompting Example

A demonstration of the **ReACT (Reasoning + Acting)** pattern using OpenAI's chat API to solve a retail demand analysis task step-by-step.

## Overview

This script (`react_prompting.py`) implements an agentic loop where:
1. An AI agent uses **reasoning (THINK)** to analyze what tool to call next
2. The agent takes **action (ACT)** by calling a tool (calculator, API, data query)
3. The agent **observes (OBSERVE)** the result and repeats until the final answer is reached

## Key Components

### System Prompt
A comprehensive ReACT prompt that teaches the agent:
- How to reason step-by-step (THINK section)
- What tools are available (calculator, get_sales_data, call_weather_api, final_answer)
- The expected response format (THINK/ACT blocks)

### Available Tools
- **calculator(expression)**: Safe arithmetic evaluation (no arbitrary code execution)
- **get_sales_data()**: Fetch synthetic retail sales data
- **call_weather_api(date)**: Get weather data for a specific date
- **final_answer(...)**: Return the final analyzed result

### Orchestrator
The `get_observation_message(response)` function:
- Parses the agent's ACT block using regex
- Calls the corresponding tool
- Returns an OBSERVE message for the agent to consume
- Handles errors gracefully

### The Loop
Runs until the agent calls `final_answer`:
1. Get ReACT response (THINK + ACT)
2. Parse and execute the tool call
3. Append observation to message history
4. Repeat (max 10 steps to prevent infinite loops)

## Task Example

**Query**: Find the single largest sales spike by percentage increase and explain causes (weather, promotions, competitor pricing).

**Agent Flow**:
- THINK: "I need to fetch sales data and analyze it"
- ACT: `get_sales_data()`
- OBSERVE: [sales data returned]
- THINK: "I see a spike on 2024-01-12. Let me check the weather"
- ACT: `call_weather_api(date="2024-01-12")`
- OBSERVE: [weather data]
- THINK: "Now I can provide the final answer"
- ACT: `final_answer(amount_after_spike="...", causes=[...], date="...", percentage_spike="...")`
