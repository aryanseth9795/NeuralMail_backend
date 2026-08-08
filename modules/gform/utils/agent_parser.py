"""Agent Parser for LLM interactions in NeuralAgent.

Every function takes `api_key` as its first argument and passes it straight
through to `shared.llm` (Task 1.3). This module holds no key state of its own;
callers get the key from `modules.auth.deps.get_gemini_api_key()`.
"""

import json
from typing import List, Dict, Any

from shared import llm as shared_llm
from modules.gform.utils.prompts import (
    FORM_METADATA_PROMPT,
    QUESTION_CLASSIFY_PROMPT,
    FORM_ANSWER_PROMPT,
    BATCH_FORM_ANSWER_PROMPT
)


async def extract_form_metadata(api_key: str, form_text: str) -> dict:
    """Extract company and role from form text/intro using Gemini."""
    prompt = FORM_METADATA_PROMPT.format(form_text=form_text)
    return await shared_llm.generate_text_safe(
        api_key,
        prompt,
        temperature=0.1,
        fallback={"company": "Unknown", "role": "Unknown"}
    )


async def classify_question(api_key: str, question: str, options: list, q_type: str) -> str:
    """Categorize a question to determine retrieval strategy."""
    prompt = QUESTION_CLASSIFY_PROMPT.format(
        question=question,
        options=str(options),
        q_type=q_type
    )
    result = await shared_llm.generate_text_safe(
        api_key,
        prompt,
        temperature=0.0,
        fallback={"category": "UNKNOWN"}
    )
    return result.get("category", "UNKNOWN")


async def generate_field_answer(
    api_key: str,
    company: str,
    role: str,
    question: str,
    q_type: str,
    options: list,
    helper_text: str,
    is_required: bool,
    profile_context: str,
    user_instructions: str
) -> dict:
    """Generate final answer for a single field using Gemini."""
    prompt = FORM_ANSWER_PROMPT.format(
        company=company,
        role=role,
        question=question,
        q_type=q_type,
        options=str(options),
        helper_text=helper_text,
        is_required=is_required,
        profile_context=profile_context,
        user_instructions=user_instructions or "None"
    )
    return await shared_llm.generate_text_safe(
        api_key,
        prompt,
        temperature=0.2,
        fallback={"answer": "", "confidence": 0.0, "reasoning": "Failed LLM gen"}
    )


async def generate_batch_field_answers(
    api_key: str,
    company: str,
    role: str,
    questions: list,
    profile_context: str,
    user_instructions: str
) -> list:
    """Generate final answers for a batch of fields using Gemini."""
    import json
    
    # Format questions to JSON for prompt
    formatted_questions = []
    for q in questions:
        formatted_questions.append({
            "index": q.index,
            "question": q.question,
            "type": q.type,
            "options": q.options,
            "is_required": True  # Assuming required for now
        })
    
    questions_json = json.dumps(formatted_questions, indent=2)

    prompt = BATCH_FORM_ANSWER_PROMPT.format(
        company=company,
        role=role,
        questions_json=questions_json,
        profile_context=profile_context,
        user_instructions=user_instructions or "None"
    )
    
    result = await shared_llm.generate_text_safe(
        api_key,
        prompt,
        temperature=0.2,
        fallback=[]
    )
    
    # Ensure the result is a list
    if isinstance(result, list):
        return result
    elif isinstance(result, dict) and "answers" in result:
        # LLM sometimes wraps the array in an "answers" key
        return result["answers"]
    else:
        # Return fallback if format isn't recognizable
        print(f"[Warning] LLM batch generation returned unexpected format: {type(result)}")
        return []
