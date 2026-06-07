# Top-level imports: OpenAI client, display helpers, env loader, and os for env access
from openai import OpenAI
from IPython.display import Markdown, display
import os
from dotenv import load_dotenv

# Load local .env into the environment (if present). Do NOT commit .env.
load_dotenv()

# Read API key from environment and initialize the OpenAI client.
# Raise later if key missing (client will error). Keep key out of source.
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

# Enum for model choices to keep model names organized and discoverable.
from enum import Enum


class OpenAIModels(str, Enum):
    GPT_4O_MINI = "gpt-4o-mini"
    GPT_41_MINI = "gpt-4.1-mini"
    GPT_41_NANO = "gpt-4.1-nano"


# Default model used by get_completion
MODEL = OpenAIModels.GPT_41_NANO


def get_completion(system_prompt, user_prompt, model=MODEL):
    """
    Request a chat completion from the OpenAI API.

    Args:
        system_prompt: Optional system-level instruction (string or None).
        user_prompt: The user's prompt (string).
        model: Model enum value (defaults to MODEL).

    Returns:
        The assistant text content on success, or an error string on exception.
    """
    # Build the messages list in the format expected by the chat endpoint.
    messages = [
        {"role": "user", "content": user_prompt},
    ]
    if system_prompt is not None:
        # Prepend system prompt if provided.
        messages = [
            {"role": "system", "content": system_prompt},
            *messages,
        ]
    try:
        # Call the chat completions API and return the assistant message.
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.7,
        )
        return response.choices[0].message.content
    except Exception as e:
        # Return a readable error string for simple debugging when running in terminal.
        return f"An error occurred: {e}"


# Display helper: prints nicely in terminal. In notebooks you may prefer to render Markdown/HTML.
def display_responses(*args):
    """Helper function to display responses as plain text in terminal."""
    for i, arg in enumerate(args, start=1):
        print(f"\n--- Response {i} ---")
        print("System Prompt:", arg.get("system_prompt"))
        print("User Prompt:", arg.get("user_prompt"))
        print("Response:\n", arg.get("response"))


# -----------------------------
# Example usage below: send a few different system prompts and show responses.
# These act as a small demonstration / smoke test when running this script directly.
# -----------------------------

plain_system_prompt = "You are a helpful assistant."  # Generic system prompt
user_prompt = "Give me a simple plan to declutter and organize my workspace."

print("------------------------------------------------------------------------")
print(f"Sending prompt to {MODEL} model...")
baseline_response = get_completion(plain_system_prompt, user_prompt)
print("Response received!\n")

display_responses(
    {
        "system_prompt": plain_system_prompt,
        "user_prompt": user_prompt,
        "response": baseline_response,
    }
)

role_system_prompt = "You are an expert professional organizer and productivity coach"

print("------------------------------------------------------------------------")
print("Sending prompt with professional role...")
role_response = get_completion(role_system_prompt, user_prompt)
print("Response received!\n")

# Show last prompt and response
display_responses(
    {
        "system_prompt": role_system_prompt,
        "user_prompt": user_prompt,
        "response": role_response,
    }
)


constraints_system_prompt = f"""{role_system_prompt}. The plan must be achievable in one hour and require no purchases, using only existing household items."""

print("------------------------------------------------------------------------")
print("Sending prompt with constraints...")
constraints_response = get_completion(constraints_system_prompt, user_prompt)
print("Response received!\n")

display_responses(
    {
        "system_prompt": constraints_system_prompt,
        "user_prompt": user_prompt,
        "response": constraints_response,
    }
)


reasoning_system_prompt = (
    f"{constraints_system_prompt}. Explain your reasoning for each step of the plan in a thoughtful way before presenting the final checklist."
)

print("------------------------------------------------------------------------")
print("Sending prompt with reasoning request...")
reasoning_response = get_completion(reasoning_system_prompt, user_prompt)
print("Response received!\n")

# Display the final prompt and response
display_responses(
    {
        "system_prompt": reasoning_system_prompt,
        "user_prompt": user_prompt,
        "response": reasoning_response,
    }
)