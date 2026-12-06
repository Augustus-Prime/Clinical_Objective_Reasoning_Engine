#!/usr/bin/env python3
"""
Stage 2 Analyzer Module
Location: event_generation/event_analyzer.py

Uses Azure OpenAI to generate full intake-compatible analysis objects, including
both legacy tags (confidence_level, affective_tone) and rich faculty insights.
"""

import os
import re
import json
import sys
from typing import Dict, List, Any
from dotenv import load_dotenv
from openai import AzureOpenAI

# Load environment variables from .env file into os.environ
load_dotenv()

# Azure OpenAI Configuration
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "https://core-testing-pilot.openai.azure.com/")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-6-sol")
AZURE_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-06-01")

STAGE_2_PROMPT_TEMPLATE = """You are an expert medical educator evaluating a clinical group discussion.

[CLINICAL TERMS EXTRACTED]
{clinical_terms}

[DIALOGUE EXCHANGE BLOCK]
{dialogue_block}

Analyze the exchange and output a SINGLE RAW JSON object matching this exact schema:

{{
  "summary": "<1-2 sentence objective summary of what was discussed>",
  "analysis": {{
    "interaction_type": "<'Peer-to-Peer' or 'Instructor-Led'>",
    "discussion_purpose": "<'Concept Building', 'Differential Diagnosis', or 'Treatment Planning'>",
    "cognitive_state": "<'Mastery', 'Partial Understanding', 'Misconception', or 'Complete Confusion'>",
    "understanding_score": <int 1-5>,
    "key_misconception": "<Explicitly describe any medical error or anchoring bias mentioned. Write 'None' if no error occurred. DO NOT RETURN NULL.>",
    "faculty_summary": "<1-2 sentence actionable takeaway for the instructor. MUST NOT BE EMPTY.>"
  }}
}}

CRITICAL INSTRUCTIONS:
1. If a student incorrectly anchors on a lab value (e.g. troponin = automatic ACS), you MUST log this in 'key_misconception'.
2. NEVER leave 'cognitive_trajectory' or 'faculty_summary' as empty strings or null.
3. Return ONLY raw JSON without markdown code blocks.
"""

def parse_json_safely(raw_response: str) -> Dict[str, Any]:
    """Extracts valid JSON from raw LLM output even if surrounded by markdown or commentary."""
    try:
        return json.loads(raw_response)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", raw_response, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    raise json.JSONDecodeError("Could not extract valid JSON from response", raw_response, 0)

def analyze_exchange_cognition(
    dialogue_block: str, 
    clinical_terms: List[str], 
    deployment_name: str = AZURE_DEPLOYMENT_NAME
) -> Dict[str, Any]:
    """Sends exchange text to Azure OpenAI and returns full analysis payload."""
    if not AZURE_OPENAI_API_KEY:
        print("[ERROR] AZURE_OPENAI_API_KEY environment variable is not set.", file=sys.stderr)
        return _fallback_response("Missing AZURE_OPENAI_API_KEY environment variable")

    terms_str = ", ".join(clinical_terms) if clinical_terms else "None extracted"
    prompt = STAGE_2_PROMPT_TEMPLATE.format(
        clinical_terms=terms_str,
        dialogue_block=dialogue_block
    )

    client = AzureOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_API_VERSION,
    )

    try:
        response = client.chat.completions.create(
            model=deployment_name,
            messages=[
                {"role": "system", "content": "You are an expert medical educator evaluating clinical discussions."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
            ##temperature=0.1,
        )

        raw_response = response.choices[0].message.content or "{}"
        return parse_json_safely(raw_response)

    except Exception as e:
        print(f"[ERROR] Azure OpenAI request failed: {e}", file=sys.stderr)
        return _fallback_response(f"Azure OpenAI error: {str(e)}")

def _fallback_response(error_reason: str) -> Dict[str, Any]:
    return {
        "summary": "Exchange analysis failed.",
        "analysis": {
            "interaction_type": "Peer-to-Peer",
            "discussion_purpose": "Concept Building",
            "cognitive_state": "Partial Understanding",
            "understanding_score": 3,
            "confidence_level": "moderate",
            "affective_tone": "Neutral",
            "evidence_strength": "moderate",
            "cognitive_trajectory": "Unevaluated",
            "key_misconception": None,
            "reasoning_breakthrough": None,
            "faculty_summary": f"Error during analysis: {error_reason}"
        }
    }

if __name__ == "__main__":
    sample_dialogue = (
        'SPEAKER_02: "Look at the troponin levels. They\'re elevated... looks like acute coronary syndrome to me."\n'
        'SPEAKER_03: "Wait, the patient\'s been symptomatic for months. This isn\'t ACS as the primary diagnosis."\n'
        'SPEAKER_01: "Troponin can be elevated in heart failure itself from chronic strain. It doesn\'t automatically mean acute MI."'
    )
    sample_terms = ["acute coronary syndrome", "troponin", "heart failure", "acute MI"]

    print("\n[INFO] Testing Stage 2 Analyzer with Azure OpenAI...")
    result = analyze_exchange_cognition(sample_dialogue, sample_terms)
    print("\n" + "="*60)
    print("STAGE 2 ANALYSIS RESULT (FULL INTAKE SCHEMA)")
    print("="*60)
    print(json.dumps(result, indent=2))
    print("="*60 + "\n")