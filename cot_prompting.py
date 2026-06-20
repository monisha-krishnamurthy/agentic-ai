import os

import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend so charts don't open windows and block the script
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from lesson_2_lib import (
    # Helpers
    OpenAIModels,
    display_responses,
    # Synthetic data
    get_competitor_pricing_data,
    get_completion,
    get_promotions_data,
    get_sales_data,
    get_weather_data,
)
from openai import OpenAI
from dotenv import load_dotenv

# Load API keys from the .env file into environment variables
# This keeps secrets out of the code — never hardcode API keys
load_dotenv()

# Use the smallest, fastest GPT-4.1 model for cost efficiency during experimentation
MODEL = OpenAIModels.GPT_41_NANO

# Initialize the OpenAI client using the API key from the .env file
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
)

# Quick sanity check — preview the first 3 rows of raw sales data
get_sales_data()[:3]

# ── LOAD ALL DATASETS ──────────────────────────────────────────────────────────
# Configure pandas to show all columns/rows without truncation for full visibility
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.width", None)
pd.set_option("display.max_colwidth", None)

# Load each synthetic dataset into both raw (list/dict) and DataFrame formats.
# Raw format is used in prompts; DataFrame format is used for analysis and charts.
sales_data = get_sales_data()
sales_df = pd.DataFrame(sales_data)

promotions_data = get_promotions_data()
promotions_df = pd.DataFrame(promotions_data)

weather_data = get_weather_data()
weather_df = pd.DataFrame(weather_data)

competitor_pricing_data = get_competitor_pricing_data()
competitor_pricing_df = pd.DataFrame(competitor_pricing_data)

# ── EXPLORE THE DATA ───────────────────────────────────────────────────────────
# Sort sales by product and date for easier reading
sales_df = sales_df.sort_values(by=["product_id", "date"]).reset_index(drop=True)
sales_df

promotions_df

weather_df.head()

competitor_pricing_df

# ── CHART 1: SALES OVER TIME ───────────────────────────────────────────────────
# Plot quantity sold per product over time to visually spot spikes
# Each product gets its own line so we can compare trends side by side
import matplotlib.pyplot as plt

plt.figure(figsize=(6, 4))
for product_id, product_data in sales_df.groupby("product_id"):
    product_data.sort_values(by="date", inplace=True)
    plt.plot(product_data["date"], product_data["quantity"], label=product_id)
plt.xlabel("Date")
plt.ylabel("Quantity")
plt.title("Sales Data for Each Product")
plt.xticks(rotation=45)
plt.ylim(0, sales_df["quantity"].max() + 10)
plt.legend()
plt.show()

# ── CHART 2: WEATHER OVER TIME ─────────────────────────────────────────────────
# Extract Celsius temperature from the nested dict structure in the weather data
# Then plot temperature alongside weather condition labels (Rain, Clear, etc.)
# This helps correlate weather events with sales spikes
weather_df["temperature_c"] = weather_df["temperature"].apply(lambda x: x["celsius"])

plt.figure(figsize=(6, 4))
plt.plot(weather_df["date"], weather_df["temperature_c"])

# Annotate each data point with the weather condition (e.g. "Rain", "Clear")
for i, row in weather_df.iterrows():
    plt.text(
        row["date"],
        row["temperature_c"],
        row["conditions"]["main"],
        backgroundcolor="white",  # White background makes labels readable over the line
    )

plt.xlabel("Date")
plt.xticks(rotation=45)
plt.ylabel("Temperature")
plt.title("Weather Data for Each Day")
plt.show()

# ── CHART 3: COMPETITOR PRICING ────────────────────────────────────────────────
# Plot each competitor's price per product over time
# Helps identify if a competitor price drop coincides with our sales spike
plt.figure(figsize=(6, 4))
for product in competitor_pricing_df["product"].unique():
    for competitor in ["a", "b", "c"]:
        plt.plot(
            competitor_pricing_df[competitor_pricing_df["product"] == product]["date"],
            competitor_pricing_df[competitor_pricing_df["product"] == product][
                f"competitor_{competitor}_price"
            ],
            label=f"{product} - competitor {competitor.upper()}",
            color=f"C{product[-1]}",  # Consistent color per product across competitors
        )
plt.xlabel("Date")
plt.xticks(rotation=45)
plt.ylabel("Price")
plt.ylim(0, competitor_pricing_df.filter(like="price").max().max() + 10)
plt.title("Competitor Prices for Each Product")
plt.legend(loc="upper left", bbox_to_anchor=(1, 1))  # Legend outside plot to avoid overlap
plt.show()

# ── EXPERIMENT 1: CoT vs No CoT ────────────────────────────────────────────────
# We compare two system prompts that are identical except for "Think step by step."
# This phrase encourages the model to reason through the problem before answering,
# producing more structured and accurate analysis

system_prompt_explicit_cot = """
You are a meticulous Retail Demand Analyst.
Your task is to analyze provided sales data and promotion schedules to identify and explain significant sales spikes for specific SKUs.

Think step by step.
"""

system_prompt_no_explicit_cot = """
You are a meticulous Retail Demand Analyst.
Your task is to analyze provided sales data and promotion schedules to identify and explain significant sales spikes for specific SKUs.
"""

# The user prompt is the same for both — only the system prompt differs
# All four datasets are injected directly into the prompt as context
user_prompt_analyze = f"""
Analyze the data provided below and hypothesize causes for any observed sales spikes.

Sales Data:
{sales_data}

Promotions Calendar:
{promotions_data}

Weather Data:
{weather_data}

Competitor Pricing Data:
{competitor_pricing_data}
"""

# Send both prompts to the model and collect responses for side-by-side comparison
print(f"Sending prompt to {MODEL} model...")
explicit_cot_response_1 = get_completion(
    messages=[
        {"role": "system", "content": system_prompt_explicit_cot},
        {"role": "user", "content": user_prompt_analyze}
    ],
    model=MODEL,
    client=client
)
no_explicit_cot_response_2 = get_completion(
    messages=[
        {"role": "system", "content": system_prompt_no_explicit_cot},
        {"role": "user", "content": user_prompt_analyze}
    ],
    model=MODEL,
    client=client
)
print("Response received!\n")

# Display both responses side by side so we can see the difference CoT makes
display_responses(
    {
        "system_prompt": system_prompt_explicit_cot,
        "user_prompt": user_prompt_analyze,
        "response": explicit_cot_response_1,
    },
    {
        "system_prompt": system_prompt_no_explicit_cot,
        "user_prompt": user_prompt_analyze,
        "response": no_explicit_cot_response_2,
    },
)

# ── EXPERIMENT 2: STRUCTURED CoT PROMPT ───────────────────────────────────────
# Now we go further — instead of just "think step by step", we give the model:
# 1. Explicit step-by-step instructions on what to analyze
# 2. A required output format (structured analysis + JSON for the largest spike)
# This makes the response both more accurate AND programmatically parseable

system_prompt_cot = """
You are a meticulous Retail Demand Analyst.
Your task is to analyze provided sales data and promotion schedules to identify and explain significant sales spikes for specific SKUs.

Think in steps.
"""

# Detailed user prompt with clear instructions and a strict output format.
# The {{}} double braces around the JSON template escape the f-string curly braces
# so Python doesn't try to interpret them as variables.
user_prompt_analyze = f"""
## INSTRUCTIONS:

Analyze the data provided below and hypothesize causes for any observed sales spikes.

Instructions:
* Find all sales spikes for each product
* For each product, identify the following:
    * Date of the sales spike
    * Amount of the sales spike and percentage increase
    * Possible causes of the sales spike according to the provided
        * sales data
        * promotion schedule
        * weather conditions
        * competitor pricing data
* Start with your analysis
* Conclude with the single largest spike according to the percentage increase with a short explanation for it.

--

## OUTPUT FORMAT:

STRUCTURED ANALYSIS:
[Structured Analysis]

LARGEST SPIKE:
```json
{{
    "date": "YYYY-MM-DD",
    "amount_before_increase": "X.XX",
    "amount_after_increase": "X.XX",
    "percentage_increase": "X.XX%",
    "causes": [
        "Cause 1",
        "Cause 2",
        "Cause 3"
    ]
}}
```

---

## CONTEXT

Sales Data:
{sales_data}

Promotions Calendar:
{promotions_data}

Weather Data:
{weather_data}

Competitor Pricing Data:
{competitor_pricing_data}
"""

print(f"Sending prompt to {MODEL} model...")
cot_response = get_completion(
    messages=[
        {"role": "system", "content": system_prompt_cot},
        {"role": "user", "content": user_prompt_analyze}
    ],
    model=MODEL, client=client)
print("Response received!\n")


# ── PARSE THE STRUCTURED RESPONSE ─────────────────────────────────────────────
# The model returns a mix of free-form analysis text and a JSON block.
# This function splits them apart:
# - Everything before ```json becomes the analysis text
# - The JSON block is parsed into a Python dict for programmatic use
def parse_analysis_and_largest_spike(response):
    import json

    # Guard: if the model didn't follow the format, raise a clear error
    if "```json" not in response:
        print()
        print(response)
        raise RuntimeError(
            " ❌ No LARGEST SPIKE found in response. Looking for: \n\n```json"
        )

    # Split on the json code fence to separate analysis text from JSON data
    analysis = response.split("```json")[0].strip()
    json_str = response.split("```json")[1].split("```")[0].strip()
    return analysis, json.loads(json_str)


analysis, largest_spike = parse_analysis_and_largest_spike(cot_response)

# Render the analysis section as formatted Markdown in the notebook/terminal
display(Markdown(analysis))

# ── DISPLAY THE LARGEST SPIKE ──────────────────────────────────────────────────
# Pretty-print the parsed JSON dict — this is the structured, machine-readable
# output that could be passed to downstream systems or dashboards
from pprint import pprint

pprint(largest_spike)