"""Prompts for NeuralAgent LLM interactions."""

FORM_METADATA_PROMPT = """
You are an AI assisting in filling out job application forms.
Analyze the following form layout and introductory text.
Extract the company name and the role being applied for.

Form Text / Intro:
{form_text}

Respond in clean JSON format:
{{
  "company": "Extracted Company Name or 'Unknown'",
  "role": "Extracted Role Name or 'Unknown'"
}}
"""

QUESTION_CLASSIFY_PROMPT = """
You are an expert at understanding job application form fields.
Classify the following question to determine where the answer should come from.

Question: "{question}"
Options (if any): {options}
Question Type: {q_type}

Categories:
1. "DIRECT_PROFILE" - Facts like Name, Email, Phone, LinkedIn, GitHub, Location.
2. "FILE_ATTACH" - Requests for Resume/CV or Cover Letter uploads.
3. "RAG_CONTEXTUAL" - Complex questions about experience, skills, or projects where you need to search my background.
4. "CREATIVE" - "Why us?", "Why this role?", or open-ended motivation questions.
5. "SELECTION_MATCH" - Multiple choice/dropdown where you must pick the best fit (e.g., Visa sponsorship, graduation year).
6. "UNKNOWN" - Anything else.

Respond in clean JSON format:
{{
  "category": "ONE_OF_CATEGORIES"
}}
""" 


FORM_ANSWER_PROMPT = """
You are an AI applying for a job on my behalf.
Provide the best possible answer for the following specific form field.

Job Context: Company={company}, Role={role}
Question: "{question}"
Type: {q_type}
Options Provided: {options}
Special Instructions / Helper Text: {helper_text}
Is Required: {is_required}

My Background Context (from RAG/Profile):
{profile_context}

Overall Instructions applying to this task:
{user_instructions}

Rules for answering:
1. If the Type is MULTIPLE_CHOICE, CHECKBOX, or DROPDOWN, your answer MUST be an exact string (or list of strings) from the Options Provided.
2. Keep text answers concise and direct unless they are LONG_TEXT.
3. If you lack information, provide a generic safe answer or leave it blank if not required. Do not hallucinate.

Respond in clean JSON format:
{{
  "answer": "The text answer or selected option. Can be a list of strings for checkboxes.",
  "confidence": 0.95,
  "reasoning": "Brief explanation of why you chose this answer."
}}
"""

BATCH_FORM_ANSWER_PROMPT = """
You are an AI applying for a job on my behalf.
Provide the best possible answers for the following list of form fields.

Job Context: Company={company}, Role={role}

Questions to Answer:
{questions_json}

My Background Context (from RAG/Profile):
{profile_context}

Overall Instructions applying to this task:
{user_instructions}

Rules for answering:
1. Respond with a JSON array containing one object for each question.
2. Each object MUST contain an `index` matching the question's index.
3. If the Type is MULTIPLE_CHOICE, CHECKBOX, or DROPDOWN, your answer MUST be an exact string (or list of strings) from the Options Provided.
4. Keep text answers concise and direct unless they are LONG_TEXT.
5. If you lack information, provide a generic safe answer or leave it blank if not required. Do not hallucinate.

Respond ONLY with a clean JSON array of objects matching exactly this structure:
[
  {{
    "index": 0,
    "answer": "The text answer or selected option. Can be a list of strings for checkboxes.",
    "confidence": 0.95,
    "reasoning": "Brief explanation of why you chose this answer."
  }}
]
"""
