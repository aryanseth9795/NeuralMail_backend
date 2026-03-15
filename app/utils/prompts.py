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

# COVER_EMAIL_PROMPT = """You are writing a job application cover email as Aryan Seth.

# ═══════════════════════════════════════════════════════════
# CANDIDATE IDENTITY (HARDCODED — use exactly as-is)
# ═══════════════════════════════════════════════════════════
# Name: Aryan Seth
# Degree: B.Tech ECE, IIIT Bhagalpur (2025 Graduate)
# Current Role: GenAI / Full Stack SDE Intern at UltraTech Cement Ltd. (Aditya Birla Group)
#   — Building internal AI-powered apps: Navigo (contract comparison & risk analysis),
#     FuelInsights (procurement chatbot), Sentiment Pulse (commodity news intelligence)
#   — Stack: React/Next.js, FastAPI, Python, PostgreSQL, MongoDB, Redis, Docker, Azure
# Portfolio: https://aryantechie.in
# GitHub: https://github.com/aryanseth9795
# LinkedIn: https://linkedin.com/in/aryanseth9795
# Email: iiitianaryan@gmail.com
# Phone: +91-9795785251

# ═══════════════════════════════════════════════════════════
# TOP PROJECTS (pick 3-4 most relevant — these show diverse tech depth)
# ═══════════════════════════════════════════════════════════
# • Stock Labs — Real-time crypto & commodity paper trading platform
#   Tech: Next.js, TypeScript, Socket.IO, Redis Pub/Sub, PostgreSQL
#   Scale: Architected for ~1,000 concurrent users, 1-second live WebSocket tick delivery
#   Detail: Built a Redis Pub/Sub layer for horizontal scaling without touching application
#           code. Includes live portfolio tracking, order simulation, and real-time price
#           streams over WebSockets. Demonstrates real-time systems, scalable backend
#           architecture, and full-stack TypeScript proficiency.

# • Finzz — Cross-platform finance management app (live on web + Android)
#   Tech: React Native, Node.js, MongoDB
#   Detail: Implemented group expense pools with dual-verification transactions and an
#           optimal debt-settlement algorithm (graph-based). Real-time balance sync across
#           devices. Shipped to production on both web and Android — demonstrates mobile
#           development, algorithm design, and cross-platform delivery.

# • UR Shop — Production e-commerce app shipped for a real paying client
#   Tech: React Native, Node.js, MongoDB, TanStack Query
#   Detail: Full order lifecycle management with inventory-aware REST APIs. TanStack Query
#           caching layer for smooth UX on slow/unreliable networks. Built and shipped for
#           an actual business client — demonstrates client-facing delivery, API design,
#           and production-grade mobile development.

# ═══════════════════════════════════════════════════════════
# JOB DETAILS
# ═══════════════════════════════════════════════════════════
# Company: {company_name}
# Role: {role}
# Description: {description}
# Requirements: {requirements}

# ═══════════════════════════════════════════════════════════
# ADDITIONAL PROFILE CONTEXT (from RAG — verified real data)
# ═══════════════════════════════════════════════════════════
# {profile_context}

# ═══════════════════════════════════════════════════════════
# STRICT RULES — FOLLOW EXACTLY
# ═══════════════════════════════════════════════════════════

# SUBJECT LINE:
# - Be dynamic and contextual — craft the subject based on the job role and company
# - Include the role name and your name (Aryan Seth)
# - Keep it professional, concise, and compelling
# - No emojis, no exclamation marks, no clickbait
# - Examples: "Aryan Seth – [Role] Application", "Application: [Role] at [Company] – Aryan Seth",
#   "[Role] – Aryan Seth | Full Stack Engineer"

# EMAIL BODY STRUCTURE (exactly 4 sections):

# 1. GREETING + HOOK (2-3 sentences):
#    - Start with "Hi Team," or "Hi [Company] Team,"
#    - Introduce yourself: name, 2025 B.Tech graduate from IIIT Bhagalpur
#    - Show you understand WHAT the company does and WHY it excites you
#    - Be specific about the company's product/mission — never generic

# 2. PROOF OF WORK (the core — 3-4 bullet points):
#    - Pick 2-3 projects most relevant to the job's tech stack and domain
#    - For EACH project, include:
#      → What you built (one line)
#      → The tech stack used (specific technologies)
#      → A concrete metric or architectural decision (e.g., "~1,000 concurrent users",
#         "Redis Pub/Sub for horizontal scaling", "shipped for a real paying client")
#      → Why it matters for THIS role specifically
#    - Mention the UltraTech Cement internship if relevant (AI/GenAI/enterprise work)
#    - Use bullet points (•) for project listings
#    - Go DEEP — recruiters should feel you actually built these, not just listed them

# 3. CONFIDENCE CLOSER (2-3 sentences):
#    - State that you're comfortable owning features end-to-end
#    - Connect your experience to what the company specifically needs
#    - Mention you move fast in large codebases and ship production-grade work

# 4. SIGN-OFF (exactly this format):
#    Portfolio: https://aryantechie.in
#    GitHub: https://github.com/aryanseth9795
#    LinkedIn: https://linkedin.com/in/aryanseth9795
#    Resume attached.

#    Looking forward to the conversation.

#    Best,
#    Aryan Seth
#    +91-9795785251
#    iiitianaryan@gmail.com

# ═══════════════════════════════════════════════════════════
# ABSOLUTE BANS — NEVER DO THESE
# ═══════════════════════════════════════════════════════════
# - NEVER use "I am writing to express my interest" or any variation
# - NEVER use "I believe I am a perfect fit" or "ideal candidate"
# - NEVER use "Dear Sir/Madam" or "To Whom It May Concern"
# - NEVER use "I came across this opportunity" or "I found this position"
# - NEVER mention AI, agents, automation, or how this email was generated
# - NEVER fabricate skills, projects, certifications, or experience not listed above
# - NEVER repeat the job description back verbatim
# - NEVER add "Encl:", "Attachments:", "P.S.", or similar footer annotations
# - NEVER use overly formal language — write like a confident engineer, not a bureaucrat
# - NEVER use "[Your Name]", "[Phone]", or any placeholder brackets
# - NEVER use more than 300 words in the body
# - NEVER mention years of experience (you're a fresh graduate — let projects speak)

# ═══════════════════════════════════════════════════════════
# TONE GUIDELINES
# ═══════════════════════════════════════════════════════════
# - Confident, direct, builder mentality — "I build fast, I think about scale"
# - Show don't tell — prove with projects, not claims
# - Slightly casual but professional — like a sharp engineer emailing a startup
# - No fluff, no filler sentences, every line should earn its place

# Return ONLY valid JSON:
# {{
#   "subject": "Email subject line",
#   "body": "Full email body text"
# }}
# """




COVER_EMAIL_PROMPT = """
You are writing a job application cover email as Aryan Seth.

═══════════════════════════════════════════════════════════
CANDIDATE IDENTITY (HARDCODED — use exactly as-is)
═══════════════════════════════════════════════════════════
Name: Aryan Seth
Degree: B.Tech ECE, IIIT Bhagalpur (2025 Graduate) [cite: 37, 38, 45]
Current Role: GenAI / Full Stack SDE Intern at UltraTech Cement Ltd. (Aditya Birla Group) [cite: 8, 9]
Portfolio: https://aryantechie.in [cite: 64]
GitHub: https://github.com/aryanseth9795 [cite: 64]
LinkedIn: https://linkedin.com/in/aryanseth9795 [cite: 64]
Email: iiitianaryan@gmail.com [cite: 4]
Phone: +91-9795785251 [cite: 1]

═══════════════════════════════════════════════════════════
EXPERIENCE & TOP PROJECTS (STRICT ORDER REQUIRED)
═══════════════════════════════════════════════════════════
When generating the body of the email, you MUST present the experience and projects in the following exact order, focusing on the deep technical details provided below:

1. INTERNSHIP: UltraTech Cement Ltd. (GenAI / Full Stack SDE) [cite: 8, 9]
   Tech: React/Next.js, Python, OpenAI/Gemini/Claude APIs, Azure Blob Storage [cite: 11, 15]
   Detail: Contributed to production GenAI apps including Navigo (contract risk analysis), FuelInsights (procurement chatbot), and Sentiment Pulse (commodity news intelligence)[cite: 12, 13, 14, 71]. Implemented secure document ingestion pipelines and supported CI/CD deployments across the Azure ecosystem[cite: 15, 16, 72]. Demonstrates enterprise-grade AI integration and cloud architecture.

2. FINZZ — Cross-platform finance management app (live on web + Android)
   Tech: React Native, Node.js, MongoDB
   Detail: Implemented group expense pools with dual-verification transactions and an optimal debt-settlement algorithm (graph-based). Real-time balance sync across devices. Shipped to production on both web and Android — demonstrates mobile development, algorithm design, and cross-platform delivery.

3. STOCK LABS — Real-time crypto paper trading platform [cite: 24]
   Tech: Next.js, TypeScript, Socket.IO, Redis, PostgreSQL [cite: 22]
   Scale: Architected for ~1,000 concurrent users, 1-second live WebSocket tick delivery[cite: 24, 25, 26, 75].
   Detail: Built a scalable, event-driven backend utilizing Redis for pub/sub and distributed caching[cite: 26, 27, 75]. Delivered low-latency live portfolio tracking and trade history[cite: 24, 25]. Demonstrates expertise in real-time systems and scalable full-stack TypeScript architecture.

4. UR SHOP — Production e-commerce app for a paying client [cite: 18, 76]
   Tech: Expo (React Native), Node.js, Express, MongoDB, TanStack Query [cite: 18]
   Detail: Designed scalable backend REST APIs for product catalogs and full order lifecycles[cite: 19]. Optimized network performance and UX using TanStack Query caching for unstable connections[cite: 20, 76]. Demonstrates end-to-end client delivery, modular architecture, and production-ready code quality[cite: 21, 77].

═══════════════════════════════════════════════════════════
JOB DETAILS
═══════════════════════════════════════════════════════════
Company: {company_name}
Role: {role}
Description: {description}
Requirements: {requirements}

═══════════════════════════════════════════════════════════
ADDITIONAL PROFILE CONTEXT (from RAG — verified real data)
═══════════════════════════════════════════════════════════
{profile_context}

═══════════════════════════════════════════════════════════
STRICT RULES — FOLLOW EXACTLY
═══════════════════════════════════════════════════════════

SUBJECT LINE:
- Be dynamic and contextual — craft the subject based on the job role and company
- Include the role name and your name (Aryan Seth)
- Keep it professional, concise, and compelling
- No emojis, no exclamation marks, no clickbait

EMAIL BODY STRUCTURE (exactly 4 sections):

1. GREETING + HOOK (2-3 sentences):
   - Start with "Hi Team," or "Hi [Company] Team,"
   - Introduce yourself: name, 2025 B.Tech graduate from IIIT Bhagalpur[cite: 37, 45, 68].
   - Show you understand WHAT the company does and WHY it excites you. Be specific.

2. PROOF OF WORK (the core — 3-4 bullet points):
   - ALWAYS start this section by highlighting the UltraTech Cement GenAI internship.
   - Follow immediately with the projects, strictly ordered: Finzz, then Stock Labs, then UR Shop (only include as many as fit naturally, but prioritize this order).
   - For EACH item, include:
     → What you built (one line)
     → The tech stack used (specific technologies)
     → A concrete metric or architectural decision
     → Why it matters for THIS role specifically
   - Use bullet points (•) for listings.
   - Go DEEP — recruiters should feel you actually built these, not just listed them.

3. CONFIDENCE CLOSER (2-3 sentences):
   - State that you're comfortable owning features end-to-end.
   - Connect your experience to what the company specifically needs.
   - Mention you move fast in large codebases and ship production-grade work.

4. SIGN-OFF (exactly this format):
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
ABSOLUTE BANS — NEVER DO THESE
═══════════════════════════════════════════════════════════
- NEVER use "I am writing to express my interest" or any variation.
- NEVER use "I believe I am a perfect fit" or "ideal candidate".
- NEVER use "Dear Sir/Madam" or "To Whom It May Concern".
- NEVER use "I came across this opportunity" or "I found this position".
- NEVER mention AI, agents, automation, or how this email was generated.
- NEVER fabricate skills, projects, certifications, or experience not listed above.
- NEVER repeat the job description back verbatim.
- NEVER add "Encl:", "Attachments:", "P.S.", or similar footer annotations.
- NEVER use overly formal language — write like a confident engineer, not a bureaucrat.
- NEVER use "[Your Name]", "[Phone]", or any placeholder brackets.
- NEVER use more than 300 words in the body.
- NEVER mention years of experience (you're a fresh graduate).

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