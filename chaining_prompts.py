# Import necessary libraries
# No changes needed in this cell
from openai import OpenAI  # For accessing the OpenAI API
from enum import Enum
import json
import os
from pydantic import BaseModel, Field  # For structured data validation
from typing import List, Literal, Optional

# Set up LLM credentials

from dotenv import load_dotenv

# Load API keys from the .env file into environment variables
# This keeps secrets out of the code — never hardcode API keys
load_dotenv()

# Initialize the OpenAI client using the API key from the .env file
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
)

# Define helper functions
# No changes needed in this cell


# List of OpenAI models available to choose from in this notebook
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

# Define sample FNOL texts
# TODO: [Optional] Add more sample FNOL texts to test various scenarios

# Sample First Notice of Loss (FNOL) reports used as test input for the whole
# 3-stage chained pipeline below: extract -> assess severity -> route
sample_fnols = [
    """
    Claim ID: C001
    Customer: John Smith
    Vehicle: 2018 Toyota Camry
    Incident: While driving on the highway, a rock hit my windshield and caused a small chip
    about the size of a quarter. No other damage was observed.
    """,
    """
    Claim ID: C002
    Customer: Sarah Johnson
    Vehicle: 2020 Honda Civic
    Incident: I was parked at the grocery store and returned to find someone had hit my car and
    dented the rear bumper and taillight. The taillight is broken and the bumper has a large dent.
    """,
    """
    Claim ID: C003
    Customer: Michael Rodriguez
    Vehicle: 2022 Ford F-150
    Incident: I was involved in a serious collision at an intersection. The front of my truck is
    severely damaged, including the hood, bumper, radiator, and engine compartment. The airbags
    deployed and the vehicle is not drivable.
    """,
    """
    Claim ID: C004
    Customer: Emma Williams
    Vehicle: 2019 Subaru Outback
    Incident: My car was damaged in a hailstorm. There are multiple dents on the hood, roof, and
    trunk. The side mirrors were also damaged and one window has a small crack.
    """,
    """
    Claim ID: C005
    Customer: David Brown
    Vehicle: 2021 Tesla Model 3
    Incident: Someone keyed my car in the parking lot. There are deep scratches along both doors
    on the driver's side.
    """,
]

# Define a system prompt for information extraction according to the provided ClaimInformation class
# TODO: Complete the prompt by replacing the parts marked with **********


# STAGE 1 output schema — the LLM's free-form JSON response gets validated
# against this before moving on to Stage 2
class ClaimInformation(BaseModel):
    claim_id: str = Field(..., min_length=2, max_length=10)
    name: str = Field(..., min_length=2, max_length=100)
    vehicle: str = Field(..., min_length=2, max_length=100)
    loss_desc: str = Field(..., min_length=10, max_length=500)
    damage_area: List[
        Literal[
            "windshield",
            "front",
            "rear",
            "side",
            "roof",
            "hood",
            "door",
            "bumper",
            "fender",
            "quarter panel",
            "trunk",
            "glass",
        ]
    ] = Field(..., min_length=1)


info_extraction_system_prompt = """
You are an expert data extraction AI specializing in insurance claims. Your task is to extract key information from First Notice of Loss (FNOL) reports.

Format your response as a valid JSON object with the following keys:
- claim_id (str): The claim ID
- name (str) : Customer's full name
- vehicle (str) : The make, model, and year of the vehicle
- loss_desc (str) : Description of the damage and incident
- damage area (list[str]) : A list of damaged areas on the vehicle (at least one of:
    - windshield
    - front
    - rear
    - side
    - roof
    - hood
    - door
    - bumper
    - fender
    - quarter panel
    - trunk
    - glass

For damage_area, only use items from the list above.


Only respond with the JSON object, nothing else.
"""

# Define a gate check function and claim extraction function
# TODO: Complete the prompt by replacing the parts marked with **********


def gate1_validate_claim_info(claim_info_json: str) -> ClaimInformation:
    """
    Gate 1: Validates claim information extracted from FNOL text.
    Returns validated ClaimInformation object or raises validation error.
    """
    try:
        # Parse the JSON string
        claim_info_dict = json.loads(claim_info_json)
        # Validate with Pydantic model
        validated_info = ClaimInformation(**claim_info_dict)
        return validated_info
    except Exception as e:
        raise ValueError(f"Gate 1 validation failed: {str(e)}")


def extract_claim_info(fnol_text):
    """
    Stage 1: Extract structured information from FNOL text
    """
    messages = [
        {"role": "system", "content": info_extraction_system_prompt},
        {"role": "user", "content": fnol_text},
    ]

    response = get_completion(messages=messages)

    # Gate check: validate the extracted information
    try:
        validated_info = gate1_validate_claim_info(response) #<-- Run the gate check on the response
        return validated_info
    except ValueError as e:
        # If extraction fails validation, this claim is dropped (returns None)
        # rather than passed along broken to Stage 2
        print(f"Gate 1 failed: {e}")
        return None

# Run the claim extraction function on the sample FNOLs
# No updates needed in this cell

# Run Stage 1 across all sample claims — each item is either a validated
# ClaimInformation object or None if Gate 1 rejected it
extracted_claim_info_items = [
    extract_claim_info(fnol_text) for fnol_text in sample_fnols
]
print(extracted_claim_info_items)

# Define a system prompt for severity assessment according to the provided SeverityAssessment class
# TODO: Complete the prompt by replacing the parts marked with **********


# STAGE 2 output schema
class SeverityAssessment(BaseModel):
    severity: Literal["Minor", "Moderate", "Major"]
    est_cost: float = Field(..., gt=0)


severity_assessment_system_prompt = """
You are an experienced auto insurance damage assessor. Your task is to evaluate the severity of vehicle damage and estimate repair costs.

Based on the claim information, particularly the loss_desc and damage_area, classify the damage as 'Minor', 'Moderate', or 'Major'.
Also provide an estimated repair cost (est_cost) as a float. Use the following guidelines for severity and typical costs:
Minor ($100 up to $1,000), Moderate (more than $1,000 up to $5,000), Major (more than $5,000 up to $50,000).

Only respond with the JSON object, nothing else.
"""

# Define a gate check function and assess_severity function
# TODO: Complete the parts of the prompt marked with **********


def gate2_cost_range_ok(severity_json: str) -> SeverityAssessment:
    """
    Gate 2: Validates that the estimated cost is within reasonable range for the severity.
    Returns validated SeverityAssessment object or raises validation error.
    """
    try:
        # Parse the JSON string
        severity_dict = json.loads(severity_json)
        # Validate with Pydantic model
        validated_severity = SeverityAssessment(**severity_dict)

        # Check cost range based on severity
        if (
            validated_severity.severity == "Minor"
            and (
                validated_severity.est_cost < 100 or validated_severity.est_cost > 1000 # <-- est_cost outside of heuristic range for Minor will raise ValueError
            )
        ):
            raise ValueError(
                f"Minor damage should cost between $100-$1000, got ${validated_severity.est_cost}"
            )
        elif (
            validated_severity.severity == "Moderate"
            and (
                validated_severity.est_cost < 1000 or validated_severity.est_cost > 5000 # <-- est_cost outside of heuristic range for Moderate will raise ValueError
            )
        ):
            raise ValueError(
                f"Moderate damage should cost between $1000-$5000, got ${validated_severity.est_cost}"
            )
        elif (
            validated_severity.severity == "Major"
            and (
                validated_severity.est_cost < 5000 or validated_severity.est_cost > 50000 # <-- est_cost outside of heuristic range for Major will raise ValueError
            )
        ):
            raise ValueError(
                f"Major damage should cost between $5000-$50000, got ${validated_severity.est_cost}"
            )


        return validated_severity
    except Exception as e:
        raise ValueError(f"Gate 2 validation failed: {str(e)}")


def assess_severity(claim_info: ClaimInformation) -> Optional[SeverityAssessment]:
    """
    Stage 2: Assess severity based on damage description
    """
    # Skip claims that already failed Stage 1 — nothing to assess
    if claim_info is None:
        return None
    # Convert Pydantic model to JSON string
    claim_info_json = claim_info.model_dump_json()

    messages = [
        {"role": "system", "content": severity_assessment_system_prompt},
        {"role": "user", "content": claim_info_json},
    ]

    response = get_completion(messages=messages)

    # Gate check: validate the severity assessment
    try:
        validated_severity = gate2_cost_range_ok(response)
        return validated_severity
    except ValueError as e:
        print(f"Gate 2 failed: {e}. Response: {response}")
        return None


# Run the claim extraction function on the sample data
# No updates needed in this cell

# Run Stage 2 on the output of Stage 1 (this is the "chaining" — each stage
# feeds the next, and a None from an earlier stage short-circuits later ones)
severity_assessment_items = [
    assess_severity(item) for item in extracted_claim_info_items
]

print(severity_assessment_items)

# Define a system prompt for claim routing according to the provided ClaimRouting class
# TODO: Complete the prompt by replacing the parts marked with **********


# STAGE 3 output schema
class ClaimRouting(BaseModel):
    claim_id: str
    queue: Literal["glass", "fast_track", "material_damage", "total_loss"]
    priority: int = Field(..., ge=1, le=5)


queue_routing_system_prompt = """
You are an auto insurance claim routing specialist. Your task is to determine the appropriate processing queue for each claim.

Use these routing rules:
- 'glass' queue: For Minor damage involving ONLY glass (windshield, windows)
- 'fast_track' queue: For other Minor damage
- 'material_damage' queue: For all Moderate damage
- 'total_loss' queue: For all Major damage

Also assign a priority level:
- Priority 1 (highest): Safety issues, customer stranded
- Priority 2: Significant but contained damage, vehicle drivable
- Priority 3: Standard claims
- Priority 4: Minor issues, no mobility impact
- Priority 5 (lowest): Cosmetic only, no functional impact

Format your response as a valid JSON object with the following keys:
- claim_id: Use the provided claim ID
- queue: One of "glass", "fast_track", "material_damage", or "total_loss"
- priority: Integer from 1 to 5

Only respond with the JSON object, nothing else.
"""

# Define a gate check function and assess_severity function
# No updates needed in this cell


def gate3_validate_routing(routing_json: str) -> ClaimRouting:
    """
    Gate 3: Validates that the claim is routed to a valid queue.
    Returns validated ClaimRouting object or raises validation error.
    """
    try:
        # Parse the JSON string
        routing_dict = json.loads(routing_json)
        # Validate with Pydantic model
        validated_routing = ClaimRouting(**routing_dict)
        return validated_routing
    except Exception as e:
        raise ValueError(f"Gate 3 validation failed: {str(e)}")


def route_claim(
    claim_info: ClaimInformation, severity_assessment: Optional[SeverityAssessment]
) -> Optional[ClaimRouting]:
    """
    Stage 3: Route claim to appropriate queue
    """
    # Skip claims that failed an earlier stage — nothing to route
    if severity_assessment is None:
        return None

    # Create input for the routing model
    routing_input = {
        "claim_info": claim_info.model_dump(),
        "severity_assessment": severity_assessment.model_dump(),
    }

    messages = [
        {"role": "system", "content": queue_routing_system_prompt},
        {"role": "user", "content": json.dumps(routing_input)},
    ]

    response = get_completion(messages=messages)

    # Gate check: validate the routing decision
    try:
        validated_routing = gate3_validate_routing(response)
        return validated_routing
    except ValueError as e:
        print(f"Gate 3 failed: {e}. Response: {response}")
        return None

# Run the routing function on the sample data
# No updates needed in this cell

# Run Stage 3 on the paired outputs of Stages 1 and 2 — completes the chain
routed_claim_items = [
    route_claim(claim, severity_assessment)
    for claim, severity_assessment in zip(
        extracted_claim_info_items, severity_assessment_items
    )
]

print(routed_claim_items)

# No updates needed in this cell

import pandas as pd

# Combine the results of all 3 stages into one flat record per claim
records = []
for claim, severity_assessment, routed_claim in zip(
    extracted_claim_info_items, severity_assessment_items, routed_claim_items
):
    record = {}
    record.update(claim)
    record.update(severity_assessment)
    record.update(routed_claim)
    records.append(record)


# Show the entire dataframe since it is not too large
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.max_colwidth", None)
df = pd.DataFrame(records)

print(df)