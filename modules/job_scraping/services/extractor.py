import json
import logging
from bs4 import BeautifulSoup
import google.generativeai as genai

from shared.config import get_shared_settings

logger = logging.getLogger(__name__)

# Initialize GenAI
settings = get_shared_settings()
if settings.gemini_api_key:
    genai.configure(api_key=settings.gemini_api_key)

generation_config = {
  "temperature": 0.2, # Low temp for data extraction
  "top_p": 0.95,
  "top_k": 64,
  "max_output_tokens": 8192,
  "response_mime_type": "application/json",
}

model = genai.GenerativeModel(
  model_name=settings.gemini_text_model,
  generation_config=generation_config,
)

def clean_html(html_content: str) -> str:
    """Removes scripts, styles, and extracts readable text to save tokens."""
    if not html_content:
        return ""
    
    soup = BeautifulSoup(html_content, "lxml")
    
    # Remove unwanted tags
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "svg", "button", "iframe", "noscript"]):
        tag.decompose()
        
    text = soup.get_text(separator="\n")
    # Clean up whitespace
    lines = (line.strip() for line in text.splitlines())
    chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
    text = '\n'.join(chunk for chunk in chunks if chunk)
    
    # Optional: Truncate to avoid blowing up context window (e.g. max 50k chars)
    return text[:60000]

def extract_jobs_from_text(text: str, target_role: str, source_url: str) -> list:
    """Uses Gemini to parse raw website text into structured JobListing JSON."""
    if not text:
        return []
        
    system_instruction = f"""
    You are an expert technical recruiter and data extractor.
    Extract any job listings from the provided text that match or are related to the role: "{target_role}".
    
    Return a list of strictly valid JSON objects with the following schema:
    [
      {{
        "company_name": "Name of the company (if found)",
        "company_detail": "Any brief info about the company (seed stage, large corp, etc)",
        "salary": "Salary or compensation range (if found)",
        "location": "Location or Remote status",
        "experience_required": "Years of experience needed (e.g., '3+ years', 'Entry level')",
        "other_requirements": "Key skills or stack (e.g., React, Python, AWS)",
        "hr_email_or_number": "Any HR contact email or phone number found in the text",
        "job_apply_link": "Any absolute URL or instruction on how to apply (if found)",
        "role": "The actual title of the job listing (e.g., Senior React Developer)",
        "description": "A 1-2 sentence summary of the job description"
      }}
    ]
    
    Important rules:
    - Return an empty list `[]` if no jobs matching "{target_role}" are found.
    - Set missing fields to `null`.
    - Only output valid JSON.
    """
    
    try:
        response = model.generate_content([system_instruction, "Website Text:\n" + text])
        raw_text = response.text
        
        # Clean potential markdown markdown block markers
        if raw_text.startswith("```json"):
            raw_text = raw_text.split("```json")[1]
        if raw_text.endswith("```"):
            raw_text = raw_text.rsplit("```", 1)[0]
            
        jobs = json.loads(raw_text.strip())
        
        # Add metadata
        for job in jobs:
            job["source_site"] = source_url
            job["search_role"] = target_role
            
        return jobs
    except Exception as e:
        logger.error(f"Failed to extract jobs via Gemini: {e}")
        return []
