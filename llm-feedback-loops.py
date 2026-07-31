# Imports, OpenAI client setup, and the OPENAI_API_KEY loaded from .env
from openai import OpenAI
from IPython.display import Markdown, display
import traceback
import io
import os
from contextlib import redirect_stdout, redirect_stderr
from enum import Enum

from dotenv import load_dotenv
load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Models available to choose from for this notebook
class OpenAIModels(str, Enum):
    GPT_4O_MINI = "gpt-4o-mini"
    GPT_41_MINI = "gpt-4.1-mini"
    GPT_41_NANO = "gpt-4.1-nano"


# Use the smallest, fastest model for cost efficiency during experimentation
MODEL = OpenAIModels.GPT_41_NANO


def get_completion(messages=None, system_prompt=None, user_prompt=None, model=MODEL):
    """
    Function to get a completion from the OpenAI API.
    Args:
        system_prompt: The system prompt
        user_prompt: The user prompt
        model: The model to use (default is gpt-4.1-mini)
    Returns:
        The completion text
    """

    messages = list(messages)
    if system_prompt:
        messages.insert(0, {"role": "system", "content": system_prompt})
    if user_prompt:
        messages.append({"role": "user", "content": user_prompt})
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.7,
    )
    return response.choices[0].message.content


def execute_code(code, test_cases):
    """
    Executes Python code and returns the results of test cases.
    Args:
        code: String containing Python code
        test_cases: List of dictionaries with inputs and expected outputs
    Returns:
        Dictionary containing execution results and test outcomes
    """
    results = {"execution_error": None, "test_results": [], "passed": 0, "failed": 0}

    # Run the LLM-generated code in its own namespace, isolated from this script's globals
    namespace = {}

    # Capture anything the generated code prints, so it can be relayed back to the model as feedback
    output_buffer = io.StringIO()

    try:
        with redirect_stdout(output_buffer), redirect_stderr(output_buffer):
            exec(code, namespace)

        # Call the generated process_data function with each test case's inputs
        # and compare against the expected output
        for i, test in enumerate(test_cases):
            inputs = test["inputs"]
            expected = test["expected"]

            try:
                if isinstance(inputs, dict):
                    actual = namespace["process_data"](**inputs)
                else:
                    actual = namespace["process_data"](*inputs)

                passed = actual == expected

                if passed:
                    results["passed"] += 1
                else:
                    results["failed"] += 1

                results["test_results"].append(
                    {
                        "test_id": i + 1,
                        "inputs": inputs,
                        "expected": expected,
                        "actual": actual,
                        "passed": passed,
                    }
                )
            except Exception as e:
                # Some test cases expect an exception type (e.g. ValueError) rather than a value —
                # treat those as passing if the raised exception matches
                passed = isinstance(expected, type) and isinstance(e, expected)
                results["test_results"].append(
                    {
                        "test_id": i + 1,
                        "inputs": inputs,
                        "expected": expected,
                        "error": str(e),
                        "passed": passed,
                    }
                )
                if passed:
                    results["passed"] += 1
                else:
                    results["failed"] += 1

    except Exception as e:
        # Code failed to even execute (syntax error, etc.) — no test cases could run
        results["execution_error"] = {
            "error_type": type(e).__name__,
            "error_message": str(e),
            "traceback": traceback.format_exc(),
        }

    results["stdout"] = output_buffer.getvalue()
    return results


def format_feedback(results):
    """
    Formats test results into a clear feedback string for the model.
    Args:
        results: Dictionary containing execution results
    Returns:
        Formatted feedback string
    """
    feedback = []

    if results["execution_error"]:
        feedback.append(
            f"ERROR: Code execution failed with {results['execution_error']['error_type']}"
        )
        feedback.append(f"Message: {results['execution_error']['error_message']}")
        feedback.append("Traceback:")
        feedback.append(results["execution_error"]["traceback"])
        feedback.append("\nPlease fix the syntax or runtime errors in the code.")
        return "\n".join(feedback)

    feedback.append(
        f"Test Results: {results['passed']} passed, {results['failed']} failed"
    )

    if results["stdout"]:
        feedback.append(f"\nStandard output:\n{results['stdout']}")

    # List only the failing cases in detail — passing cases don't need explaining to the model
    if results["failed"] > 0:
        feedback.append("\nFailed Test Cases:")
        for test in results["test_results"]:
            if not test.get("passed"):
                feedback.append(f"\nTest #{test['test_id']}:")
                feedback.append(f"  Inputs: {test['inputs']}")
                feedback.append(f"  Expected: {test['expected']}")
                if "actual" in test:
                    feedback.append(f"  Actual: {test['actual']}")
                if "error" in test:
                    feedback.append(f"  Error: {test['error']}")

    return "\n".join(feedback)

# Requirements for the function the LLM will implement — deliberately left a bit
# underspecified (e.g. no mention of empty lists, non-numeric values, or a "median" mode)
# so later test cases can expose gaps the model didn't anticipate
task_description = """
We will create a Python function called `process_data` that analyzes numerical data with the following (possibly incomplete) set of requirements:

1. The function should accept a list of numbers and an optional parameter 'mode' that can be 'sum' or 'average' (default should be 'average').
2. If mode is 'sum', return the sum of all numbers.
3. If mode is 'average', return the average (mean) of all numbers.

Example:
```python
process_data([1, 2, 3, 4, 5], mode='average')  # Should return 3.0
process_data([1, 2, 'a', 3], mode='sum')  # Should return 6
```
"""

# Initial test cases covering the basic 'sum'/'average' behavior described above
test_cases = [
    {"inputs": ([1, 2, 3, 4, 5], "sum"), "expected": 15},
    {"inputs": ([1, 2, 3, 4, 5], "average"), "expected": 3.0},
    {"inputs": ([11, 12, 13, 14, 15], "sum"), "expected": 65},
    {"inputs": ([11, 12, 13, 14, 15], "average"), "expected": 13.0},
    {"inputs": ([1.1, 2.2, 3.3, 4.4, 5.5], "sum"), "expected": 16.5},
    {"inputs": ([1.1, 2.2, 3.3, 4.4, 5.5], "average"), "expected": 3.3},
    {"inputs": ([-1, -2, -3, -4, -5], "sum"), "expected": -15},
    {"inputs": ([-1, -2, -3, -4, -5], "average"), "expected": -3.0},
]

# Prompt asking the model to write process_data from the task description alone
initial_prompt = f"""
You are an expert Python developer. Please write a Python function based on the following requirements:

{task_description}

Write only the function surrounded by ```python and ``` without any additional explanations or examples.

Example:

```python
def function_name(arguments):
    # function body
```
"""

# Generate the first version of the code, with no feedback yet
messages = [{"role": "user", "content": initial_prompt}]
initial_response = get_completion(messages)


def extract_code(code):
    # Pull just the function body out from between the ```python ... ``` fences
    lines = code.split("\n")
    start = lines.index("```python") + 1
    end = lines.index("```", start)
    return "\n".join(lines[start:end])


initial_code = extract_code(initial_response)

print("Initial Generated Code:")
print(initial_code)

# Run the generated code against the basic test cases and see how it did
initial_results = execute_code(initial_code, test_cases)
initial_feedback = format_feedback(initial_results)

print("\nTest Results:")
print(initial_feedback)

# Expanded test cases adding edge cases the original requirements didn't cover:
# empty lists, a 'median' mode, mixed/invalid types, and an invalid mode string
test_cases = [
    {"inputs": ([1, 2, 3, 4, 5], "sum"), "expected": 15},
    {"inputs": ([1, 2, 3, 4, 5], "average"), "expected": 3.0},
    {"inputs": ([11, 12, 13, 14, 15], "sum"), "expected": 65},
    {"inputs": ([11, 12, 13, 14, 15], "average"), "expected": 13.0},
    {"inputs": ([], "sum"), "expected": None},
    {"inputs": ([1, 3, 4], "median"), "expected": 3},
    {"inputs": ([1, 2, 3, 5], "median"), "expected": 2.5},
    {"inputs": ([1, 2, "a", 3], "sum"), "expected": 6},
    {"inputs": ([1, 2, None, 3, "b", 4], "average"), "expected": 2.5},
    {"inputs": ([10], "median"), "expected": 10},
    {"inputs": ([], "median"), "expected": None},
    {"inputs": ([1, 2, 3, 4, 5], "invalid_mode"), "expected": ValueError},
]

# Re-run the same, unmodified code against the harder test cases — this is expected
# to surface failures, which is exactly the feedback we want to hand back to the model
print("Initial Generated Code:")
print(initial_code)

initial_results = execute_code(initial_code, test_cases)
initial_feedback = format_feedback(initial_results)

print("\nTest Results:")
print(initial_feedback)

# Feed the failing test results back to the model so it can self-correct —
# this is the core "feedback loop" pattern, done here as a single manual iteration
feedback_prompt = f"""
You are an expert Python developer. You wrote a function based on these requirements:

{task_description}

Here is your current implementation:
```python
{initial_code}
```
I've tested your code and here are the results:
{initial_feedback}
Please improve your code to fix any issues and make sure it passes all test cases.
Write only the improved function without any explanation.
"""

messages = [{"role": "user", "content": feedback_prompt}]

# Ask the model to fix its code based on the test failures
improved_response = get_completion(messages)
improved_code = extract_code(improved_response)

print("\nImproved Code:")
print(improved_code)

# Check whether the fix actually resolved the failures
improved_results = execute_code(improved_code, test_cases)
improved_feedback = format_feedback(improved_results)
print("\nTest Results for Improved Code:")
print(improved_feedback)


# Automate the manual "generate -> test -> feed back failures -> regenerate" cycle
# above into a repeatable self-correction loop, running until tests pass or a retry limit is hit
from pprint import pprint

iterations = []


# Iteration 0: generate and test the code from scratch, same as the manual run above
messages = [{"role": "user", "content": initial_prompt}]
initial_response = get_completion(messages)
initial_code = extract_code(initial_response)

initial_results = execute_code(initial_code, test_cases)
initial_feedback = format_feedback(initial_results)


# Track each iteration's code and pass/fail counts so progress can be reviewed afterward
iterations.append(
    {
        "iteration": 0,
        "code": initial_code,
        "test_results": {
            "passed": initial_results["passed"],
            "failed": initial_results["failed"],
        },
    }
)

pprint(iterations[-1]["test_results"])

current_code = initial_code
current_feedback = initial_feedback

# Retry up to 3 times: build a feedback prompt from the last failure, regenerate the code,
# and re-test — stopping early the moment all test cases pass
for i in range(3):
    if iterations[-1]["test_results"]["failed"] == 0:
        print("\nSuccess! All tests passed.")
        break
    feedback_prompt = f"""
    You are an expert Python developer. You wrote a function based on these requirements:

    {task_description}

    Here is your current implementation:
    ```python
    {current_code}
    ```
    I've tested your code and here are the results:
    {current_feedback}
    Please improve your code to fix any issues and make sure it passes all test cases.
    Write only the improved function without any explanation.
    """

    messages = [{"role": "user", "content": feedback_prompt}]
    improved_response = get_completion(messages)
    improved_code = extract_code(improved_response)

    improved_results = execute_code(improved_code, test_cases)
    improved_feedback = format_feedback(improved_results)
    iterations.append(
        {
            "iteration": i + 1,
            "code": improved_code,
            "test_results": {
                "passed": improved_results["passed"],
                "failed": improved_results["failed"],
            },
        }
    )
    pprint(iterations[-1]["test_results"])

    current_code = improved_code
    current_feedback = improved_feedback


# Show the pass/fail progression across every iteration, then print the final working code
from pprint import pprint
pprint(iterations, width=200)

print(iterations[-1]["code"])