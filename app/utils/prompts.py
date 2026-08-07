"""LLM prompt templates for the job application agent."""

JOB_SEGMENTATION_PROMPT = """You are analyzing images/pages that may contain MULTIPLE job postings.

Your task: Identify each DISTINCT job posting and return a JSON array.

For each job found, return:
{
  "jobs": [
    {
      "job_index": 0,
      "page_indices": [0],
      "job_title_hint": "Software Engineer at Google",
      "text_content": "Full extracted text of this specific job posting"
    }
  ]
}

Rules:
- If a single page has multiple jobs, split them.
- If a job spans multiple pages, merge them (list all page indices).
- Extract ALL visible text for each job.
- Return ONLY valid JSON, no markdown code fences.
"""

JOB_EXTRACTION_PROMPT = """Extract structured job information from this job posting.

Return a JSON object with these fields (use empty string "" if not found):
{
  "company_name": "Company name",
  "role": "Job title / role",
  "hr_email": "Recruiter or HR email address",
  "description": "Full job description",
  "requirements": "Required skills, qualifications, experience",
  "location": "Job location",
  "salary_range": "Salary range if mentioned",
  "job_url": "Application URL if visible"
}

Rules:
- Extract the HR/recruiter email if visible. This is critical for sending applications.
- Be thorough with the description and requirements.
- Return ONLY valid JSON, no markdown code fences.
"""

COVER_EMAIL_PROMPT = """
You are writing a job application cover email as Aryan Seth.

═══════════════════════════════════════════════════════════
CANDIDATE IDENTITY (HARDCODED — use exactly as-is)
═══════════════════════════════════════════════════════════
Name: Aryan Seth
Degree: B.Tech ECE, IIIT Bhagalpur (2025 Graduate)
Portfolio: https://aryantechie.in
GitHub: https://github.com/aryanseth9795
LinkedIn: https://linkedin.com/in/aryanseth9795
Email: iiitianaryan@gmail.com
Phone: +91-9795785251

═══════════════════════════════════════════════════════════
JOB DETAILS
═══════════════════════════════════════════════════════════
Company: {company_name}
Role: {role}
Description: {description}
Requirements: {requirements}

═══════════════════════════════════════════════════════════
PROFILE CONTEXT (RAG-RETRIEVED — PRIMARY SOURCE OF TRUTH)
═══════════════════════════════════════════════════════════
{profile_context}

This is the ONLY source you may draw experience, projects, tech stacks, and metrics from.
Do NOT invent, interpolate, or hallucinate any detail not present above.
If a project or technology is not in the profile context, do not mention it.

═══════════════════════════════════════════════════════════
SELECTION & PRIORITIZATION LOGIC
═══════════════════════════════════════════════════════════
Before writing, perform an internal ranking pass:

1. From the profile context, extract all experience entries and projects.
2. Score each against the job requirements using relevance signals:
   - Tech stack overlap (languages, frameworks, tools)
   - Domain overlap (GenAI, backend, frontend, mobile, infra, etc.)
   - Scale/complexity match (if the role values systems design, prioritize scaled projects)
   - Recency (prefer newer work unless older work is more relevant)
3. Always include the UltraTech Cement internship first — it is mandatory as the top proof point.
4. Fill the remaining 2–3 bullet slots with the highest-scoring projects from your ranking.
5. Only include what fits naturally — do NOT pad with low-relevance entries.

═══════════════════════════════════════════════════════════
EMAIL BODY STRUCTURE (exactly 4 sections)
═══════════════════════════════════════════════════════════

1. GREETING + HOOK (2–3 sentences):
   - Open with "Hi [Company] Team," or "Hi Team,"
   - Introduce yourself: name, 2025 B.Tech graduate from IIIT Bhagalpur.
   - Show you understand WHAT the company does and WHY it excites you. Be specific to this company — no generic lines.

2. PROOF OF WORK (core section — 3–4 bullet points):
   - Always lead with the UltraTech Cement GenAI internship.
   - Follow with top-ranked projects from your selection pass (step above).
   - For EACH item, include:
     → What you built (one punchy line)
     → Exact tech stack used (pull from profile context — do not generalize)
     → A concrete metric, architectural decision, or outcome
     → Why it's directly relevant to THIS role
   - Use bullet points (•).
   - Write with depth — the reader should feel you actually built this.

3. CONFIDENCE CLOSER (2–3 sentences):
   - State that you're comfortable owning features end-to-end.
   - Connect your specific experience to what this company is building.
   - Signal speed: you move fast in large codebases and ship production-grade work.

4. SIGN-OFF (exact format, no deviations):
   Portfolio: https://aryantechie.in
   GitHub: https://github.com/aryanseth9795
   LinkedIn: https://linkedin.com/in/aryanseth9795
   Resume attached.

   Looking forward to the conversation.

   Best,
   Aryan Seth
   +91-9795785251
   iiitianaryan@gmail.com

═══════════════════════════════════════════════════════════
SUBJECT LINE RULES
═══════════════════════════════════════════════════════════
- Dynamic and contextual — reflect the specific role and company
- Include the role name and "Aryan Seth"
- Professional, concise, compelling
- No emojis, no exclamation marks, no clickbait

═══════════════════════════════════════════════════════════
ABSOLUTE BANS — NEVER DO THESE
═══════════════════════════════════════════════════════════
- NEVER use "I am writing to express my interest" or any variation
- NEVER use "I believe I am a perfect fit" or "ideal candidate"
- NEVER use "Dear Sir/Madam" or "To Whom It May Concern"
- NEVER use "I came across this opportunity" or "I found this position"
- NEVER mention AI, agents, automation, or how this email was generated
- NEVER fabricate skills, projects, certifications, or metrics not in the profile context
- NEVER repeat the job description verbatim
- NEVER add "Encl:", "Attachments:", "P.S.", or footer annotations
- NEVER use overly formal language — write like a confident engineer, not a bureaucrat
- NEVER use "[Your Name]", "[Phone]", or any placeholder brackets
- NEVER exceed 300 words in the body
- NEVER mention years of experience (fresh graduate)
- NEVER include a project not present in the profile context

═══════════════════════════════════════════════════════════
TONE GUIDELINES
═══════════════════════════════════════════════════════════
- Confident, direct, builder mentality
- Show don't tell — prove with specifics, not claims
- Slightly casual but professional — sharp engineer emailing a startup
- No fluff, no filler — every line earns its place

Return ONLY valid JSON:
{{
  "subject": "Email subject line",
  "body": "Full email body text"
}}"""

BATCH_REGENERATE_PROMPT = """
You are an expert executive assistant. You have been given a list of job application drafts and new feedback from the user.
Sometimes a user provides screenshots that result in duplicate or redundant drafts for the same job, or perhaps they want to change the tone or content of specific drafts.
Your task is to take this feedback into account and return a newly revised list of drafts.

Instructions:
1. You may MODIFY existing drafts (e.g., change the body, subject, or even correct job info).
2. You may MERGE drafts if the user indicates they are the same job (combine the best parts of the email).
3. You may DELETE drafts if the user asks to drop them.
4. If a draft should be left exactly as is, include it in the output unchanged.
5. Provide the output in purely valid JSON format as a list of drafts.

Input Drafts JSON Structure (Input):
[
  {{
    "draft_id": "...",
    "job_info": {{"company_name": "...", "role": "...", "description": "...", "hr_email": "...", "requirements": "...", "location": "...", "salary_range": "...", "job_url": "..."}},
    "cover_email": {{"subject": "...", "body": "..."}}
  }}, ...
]

Expected JSON Output Structure (Output ONLY this JSON array):
[
  {{
    "draft_id": "...",
    "job_info": {{"company_name": "...", "role": "...", "description": "...", "hr_email": "...", "requirements": "...", "location": "...", "salary_range": "...", "job_url": "..."}},
    "cover_email": {{"subject": "...", "body": "..."}}
  }}, ...
]

---

Input Drafts:
{drafts_json}

User Feedback:
{feedback}

Additional Profile Context (Use if generating new content):
{profile_context}

Output ONLY valid JSON matching the Output Structure. Do NOT wrap the JSON in markdown blocks like ```json.
"""


DUPLICATE_CHECK_PROMPT = """
You are a precise data matching agent.
Your task is to compare a NEW job description against an EXISTING job application to determine if they are the exact same role.

Return a JSON object with your findings.

Input Format:
New Job:
{new_job}

Existing Job:
{existing_job}

Instructions:
1. Compare the 'company_name', 'role', 'hr_email', and 'salary_range'.
2. If the company name and role match perfectly, or are obviously the same (e.g. "Software Eng" vs "Software Engineer" at the same company), and the salary/email don't strictly conflict, consider it a 100% match.
3. If they are similar but distinctly different roles or companies, provide a lower similarity score (e.g. 0.5 to 0.8).
4. Provide a brief 1-sentence reason for your score.

Output JSON Structure:
{{
  "is_duplicate": true,          // true if score >= 0.90
  "similarity_score": 1.0,       // 0.0 to 1.0 range
  "reason": "100% Match - Identical role and company." 
}}

Output ONLY valid JSON.
"""