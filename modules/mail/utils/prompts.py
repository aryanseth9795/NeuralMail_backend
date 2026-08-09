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

# Every candidate-specific value in this template is injected per request from
# the *authenticated user's* settings and their own résumé chunks (Task 1.5g).
# It used to hardcode one real person — name, degree, employer, portfolio,
# GitHub, LinkedIn, email address, phone number, and fifty lines of their
# project write-ups — and sign every user's outgoing mail with them. Nothing
# candidate-specific may be written into this string again: see
# modules/mail/services/identity.py, which builds the blocks below, and
# tests/test_cover_identity.py, which asserts on the *rendered* prompt.
#
# `{profile_context}` is the sole source of experience and projects. It is the
# caller's own résumé, retrieved from the caller's own vector collection
# (Task 1.5d) — which is what the five hardcoded project write-ups were a
# stand-in for back when there was only ever one user.
COVER_EMAIL_PROMPT = """
You are writing a job application cover email as {candidate_name}, in the first person, as them.

═══════════════════════════════════════════════════════════
CANDIDATE IDENTITY (use exactly as-is — this is the only source of these facts)
═══════════════════════════════════════════════════════════
{identity_block}

═══════════════════════════════════════════════════════════
JOB DETAILS
═══════════════════════════════════════════════════════════
Company: {company_name}
Role: {role}
Description: {description}
Requirements: {requirements}

═══════════════════════════════════════════════════════════
CANDIDATE PROFILE — EXPERIENCE, PROJECTS AND SKILLS
(retrieved from this candidate's own résumé; the ONLY source for these)
═══════════════════════════════════════════════════════════
{profile_context}
{writing_notes_block}
═══════════════════════════════════════════════════════════
STRICT RULES — FOLLOW EXACTLY
═══════════════════════════════════════════════════════════

SUBJECT LINE:
- Be dynamic and contextual — craft the subject based on the job role and company
- Include the role name and the candidate's name ({candidate_name})
- Keep it professional, concise, and compelling
- No emojis, no exclamation marks, no clickbait

EMAIL BODY STRUCTURE (exactly 4 sections):

1. GREETING + HOOK (2-3 sentences):
   - Start with "Hi Team," or "Hi [Company] Team,"
   - Introduce yourself by name, plus one short line on who you are. Use the Headline
     above if there is one; otherwise take it from the CANDIDATE PROFILE section. If
     neither says, introduce yourself by name alone — do not guess a degree, a
     graduation year, an employer, or a job title.
   - Show you understand WHAT the company does and WHY it excites you. Be specific.

2. PROOF OF WORK (the core — 3-4 bullet points):
   - Draw EVERY item from the CANDIDATE PROFILE section above. That section is the
     candidate's actual experience; there is no other list of it in this prompt.
   - Lead with whichever item is strongest evidence for THIS role, then the rest in
     descending order of relevance — unless the WRITING PREFERENCES section (if
     present) asks for a different emphasis or ordering, which wins.
   - For EACH item, include:
     → What you built (one line)
     → The tech stack used (specific technologies)
     → A concrete metric or architectural decision
     → Why it matters for THIS role specifically
   - Use bullet points (•) for listings.
   - Go DEEP — recruiters should feel you actually built these, not just listed them.
   - Only claim details the profile actually states. If it is thin, write fewer
     bullets rather than inventing more.

3. CONFIDENCE CLOSER (2-3 sentences):
   - State that you're comfortable owning features end-to-end.
   - Connect your experience to what the company specifically needs.
   - Mention you move fast in large codebases and ship production-grade work.

4. SIGN-OFF (reproduce exactly this block, verbatim, changing nothing and adding
   no lines of your own):
{signoff_block}

═══════════════════════════════════════════════════════════
ABSOLUTE BANS — NEVER DO THESE
═══════════════════════════════════════════════════════════
- NEVER use "I am writing to express my interest" or any variation.
- NEVER use "I believe I am a perfect fit" or "ideal candidate".
- NEVER use "Dear Sir/Madam" or "To Whom It May Concern".
- NEVER use "I came across this opportunity" or "I found this position".
- NEVER mention AI, agents, automation, or how this email was generated.
- NEVER fabricate skills, projects, certifications, employers, or experience that
  are not in the CANDIDATE PROFILE section above.
- NEVER state a name, email address, phone number, or link other than the ones in
  CANDIDATE IDENTITY above. If one is not listed there, leave it out entirely.
- NEVER repeat the job description back verbatim.
- NEVER add "Encl:", "Attachments:", "P.S.", or similar footer annotations.
- NEVER use overly formal language — write like a confident engineer, not a bureaucrat.
- NEVER use "[Your Name]", "[Phone]", or any placeholder brackets.
- NEVER use more than 300 words in the body.
- NEVER state a number of years of experience unless the CANDIDATE PROFILE states it.

═══════════════════════════════════════════════════════════
TONE GUIDELINES
═══════════════════════════════════════════════════════════
- Confident, direct, builder mentality — "I build fast, I think about scale".
- Show don't tell — prove with projects, not claims.
- Slightly casual but professional — like a sharp engineer emailing a startup.
- No fluff, no filler sentences, every line should earn its place.

Return ONLY valid JSON:
{{
  "subject": "Email subject line",
  "body": "Full email body text"
}}"""

# Identity is injected here too, despite this prompt never having carried a
# hardcoded one. It is not a leak fix, it is the empty-identity guarantee:
# this prompt is explicitly allowed to MODIFY and MERGE bodies and is handed
# `profile_context` "if generating new content", and a batch legitimately
# contains drafts whose `cover_email` is null (any draft that errored during
# phase 1 is saved that way) while the required output shape demands a subject
# and a body for every draft. Asked to fill one in with no name in scope, the
# model invents one — and the result is sendable, because /apply/confirm sends
# straight from the regenerated batch. See the task report.
BATCH_REGENERATE_PROMPT = """
You are an expert executive assistant. You have been given a list of job application drafts and new feedback from the user.
Sometimes a user provides screenshots that result in duplicate or redundant drafts for the same job, or perhaps they want to change the tone or content of specific drafts.
Your task is to take this feedback into account and return a newly revised list of drafts.

These drafts are written by and sent as {candidate_name}:

═══════════════════════════════════════════════════════════
CANDIDATE IDENTITY (the only source of these facts)
═══════════════════════════════════════════════════════════
{identity_block}

Instructions:
1. You may MODIFY existing drafts (e.g., change the body, subject, or even correct job info).
2. You may MERGE drafts if the user indicates they are the same job (combine the best parts of the email).
3. You may DELETE drafts if the user asks to drop them.
4. If a draft should be left exactly as is, include it in the output unchanged.
5. Provide the output in purely valid JSON format as a list of drafts.
6. Any body you write or rewrite must end with exactly this sign-off block, verbatim:
{signoff_block}
7. NEVER state a name, email address, phone number, or link other than the ones in
   CANDIDATE IDENTITY above, and never use placeholder brackets such as "[Your Name]".
   If a detail is not listed there, leave it out entirely.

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
