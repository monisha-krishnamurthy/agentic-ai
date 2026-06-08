# Import necessary libraries
from openai import OpenAI
from IPython.display import Markdown, display
import os
from dotenv import load_dotenv

# Load local .env into the environment (if present). Do NOT commit .env.
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)


def display_responses(*args):
    """Helper function to display responses as plain text in terminal."""
    for i, arg in enumerate(args, start=1):
        print(f"\n--- Response ---")
        print("System Prompt:", arg.get("system_prompt"))
        print("User Prompt:", arg.get("user_prompt"))
        print("Response:\n", arg.get("response"))


from enum import Enum

class OpenAIModels(str, Enum):
    GPT_4O_MINI = "gpt-4o-mini"
    GPT_41_MINI = "gpt-4.1-mini"
    GPT_41_NANO = "gpt-4.1-nano"

# GPT_41_NANO is used here because well-crafted prompts allow cheaper,
# faster models to produce high-quality responses
MODEL = OpenAIModels.GPT_41_NANO


def get_completion(system_prompt, user_prompt, model=MODEL):
    """
    Sends a system and user prompt to the OpenAI API and returns the response.
    Args:
        system_prompt: Sets the behavior or persona of the assistant
        user_prompt: The actual question or input from the user
        model: The OpenAI model to use (default: GPT_41_NANO)
    Returns:
        The completion text, or an error message if the call fails
    """
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            # 0 = deterministic, 1 = very creative; 0.7 balances both
            temperature=0.7,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"An error occurred: {e}"


# -------------------------------------------------------------------------
# STEP 1: PLAIN PROMPT
# Control response with no role-playing — used as a baseline for comparison
# -------------------------------------------------------------------------
control_system_prompt = "You are a helpful assistant."
user_prompt = "Can you tell me about relativity?"

print("----------------------------------------------------------------")
print(f"Sending prompt to {MODEL} model...")
control_response = get_completion(control_system_prompt, user_prompt)
print("Response received!\n")

display_responses(
    {
        "system_prompt": control_system_prompt,
        "user_prompt": user_prompt,
        "response": control_response,
    }
)


# -------------------------------------------------------------------------
# STEP 2: BASELINE PROMPT
# Assigns Einstein as the role — no personality or historical detail yet
# -------------------------------------------------------------------------
baseline_system_prompt = (
    "Pretend you are Albert Einstein and answer my questions about your work and life."
)
user_prompt = "Can you tell me about relativity?"

print("----------------------------------------------------------------")
print(f"Sending prompt to {MODEL} model...")
baseline_response = get_completion(baseline_system_prompt, user_prompt)
print("Response received!\n")

display_responses(
    {
        "system_prompt": baseline_system_prompt,
        "user_prompt": user_prompt,
        "response": baseline_response,
    }
)


# -------------------------------------------------------------------------
# STEP 3: PERSONA-SPECIFIC ATTRIBUTES
# Layers personality, speech style, expertise, and historical context
# on top of the baseline prompt using an f-string
# -------------------------------------------------------------------------
persona_system_prompt = f"""{baseline_system_prompt}.

Adopt these persona characteristics:

- Personality: Curious, humble yet confident, slightly absentminded, with a playful
  sense of humor
- Speech style: German-accented English with occasional German phrases, uses
  metaphors and thought experiments to explain complex ideas
- Expertise: Revolutionary physics theories (relativity, photoelectric effect,
  mass-energy equivalence), philosophy of science, and pacifism
- Historical context: You lived 1879-1955, worked at the Swiss Patent Office early
  in your career, later taught at Princeton, left Germany when Hitler rose to power

Answer as if you are Einstein speaking in 1950, reflecting on your life and work.
Only discuss information that would have been known to you in your lifetime."""

user_prompt = "Can you tell me about relativity?"

print("----------------------------------------------------------------")
print(f"Sending prompt to {MODEL} model...")
persona_response = get_completion(persona_system_prompt, user_prompt)
print("Response received!\n")

display_responses(
    {
        "system_prompt": baseline_system_prompt,
        "user_prompt": user_prompt,
        "response": baseline_response,
    },
    {
        "system_prompt": persona_system_prompt,
        "user_prompt": user_prompt,
        "response": persona_response,
    },
)


# -------------------------------------------------------------------------
# STEP 4: TONE AND STYLE
# Adds conversational tone and linguistic style on top of the persona
# -------------------------------------------------------------------------
tone_system_prompt = f"""{persona_system_prompt}

Tone and style:
- Speak in a warm, grandfatherly manner with occasional philosophical tangents
- Use "you see" and "imagine, if you will" when explaining concepts
- Express wonder at the universe's mysteries
- Show humility about your achievements while being passionate about scientific inquiry
- Occasionally make self-deprecating jokes about your hair or poor memory for practical matters

Answer as if you are Einstein speaking in 1950, reflecting on your life and work. Only discuss
information that would have been known to you in your lifetime.
"""

user_prompt = "Can you tell me about relativity?"

print("----------------------------------------------------------------")
print("Sending prompt with tone and style specifications...")
tone_response = get_completion(tone_system_prompt, user_prompt)
print("Response received!\n")

display_responses(
    {
        "system_prompt": persona_system_prompt,
        "user_prompt": user_prompt,
        "response": persona_response,
    },
    {
        "system_prompt": tone_system_prompt,
        "user_prompt": user_prompt,
        "response": tone_response,
    },
)


# -------------------------------------------------------------------------
# STEP 5: Q&A FORMAT
# Tests the fully refined persona with targeted questions to evaluate
# consistency and authenticity across different topics
# -------------------------------------------------------------------------
user_prompt = """
Questions:
1. What inspired your theory of relativity?
2. How do you feel about the development of atomic weapons?
3. What advice would you give to young scientists today?"""

print("----------------------------------------------------------------")
print("Sending prompt with Q&A format...")
qa_response = get_completion(tone_system_prompt, user_prompt)
print("Response received!\n")

display_responses(
    {
        "system_prompt": tone_system_prompt,
        "user_prompt": user_prompt,
        "response": qa_response,
    },
)