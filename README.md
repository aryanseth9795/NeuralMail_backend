<div align="center">
  <img src="https://raw.githubusercontent.com/tandpfun/skill-icons/65dea6c4eaca7da319e552c09f4df5a9db0daa28/icons/React-Dark.svg" width="60" alt="React" />
  <img src="https://raw.githubusercontent.com/tandpfun/skill-icons/65dea6c4eaca7da319e552c09f4df5a9db0daa28/icons/FastAPI.svg" width="60" alt="FastAPI" />
  <img src="https://raw.githubusercontent.com/tandpfun/skill-icons/65dea6c4eaca7da319e552c09f4df5a9db0daa28/icons/MongoDB.svg" width="60" alt="MongoDB" />
  <img src="https://raw.githubusercontent.com/tandpfun/skill-icons/65dea6c4eaca7da319e552c09f4df5a9db0daa28/icons/Python-Dark.svg" width="60" alt="Python" />
  <br/>
  
  <h1>🚀 Job Application Agent</h1>
  <p><strong>Your Personal AI Cover Email Automation System</strong></p>

  <p>
    Powered by <strong>FastAPI</strong>, <strong>Next.js</strong>, <strong>LangGraph</strong>, and <strong>Gemini 2.5 Flash</strong>.
  </p>

  <p align="center">
    <a href="#-features">Features</a> •
    <a href="#-how-it-works">How It Works</a> •
    <a href="#-tech-stack">Tech Stack</a> •
    <a href="#-getting-started">Getting Started</a>
  </p>
</div>

---

## ✨ Features

- **🧠 Multimodal Understanding**: Paste job descriptions, drop screenshots, or mix both! The app uses **Gemini 2.5 Flash's** multimodal capabilities to extract job details flawlessly.
- **📚 RAG Profile Search**: Upload your resume, cover letters, and projects. The agent stores them in **ChromaDB** and dynamically fetches your most relevant experience for every single job application.
- **⚡ Two-Phase HITL (Human-In-The-Loop)**: The AI drafts highly personalized cover emails, but it never sends them without your explicit approval. Review, edit, and bulk-send with one click.
- **🔄 Smart Deduplication**: Accidentally uploaded the same job twice? The system queries vector memory to warn you of duplicate applications without blocking your workflow.
- **📊 Application Dashboard**: Track your sent emails, monitor status, and search past applications with a robust **MongoDB** integration.

---

## 🏗 How It Works

The magic of the Job Application Agent lies in its seamless agentic pipeline, powered by **LangGraph**.

```mermaid
graph TD
    A[User Input] -->|Text + Images| B(Gemini 2.5 Flash Extraction)
    B -->|Structured Job Info| C{Check ChromaDB for Duplicates}
    C -->|New / Duplicate Warning| D(ChromaDB RAG Profile Search)
    D -->|Contextual Profile Data| E(Cover Email Generation)
    E -->|Draft Email| F[Frontend Review UI]
    F -->|User Edits & Approves| G(Resend API)
    G -->|Delivery Status| H[(MongoDB Application Log)]
    
    style A fill:#4285F4,stroke:#fff,stroke-width:2px,color:#fff
    style F fill:#34A853,stroke:#fff,stroke-width:2px,color:#fff
    style H fill:#EA4335,stroke:#fff,stroke-width:2px,color:#fff
```

### The User Flow
1. **Upload**: Drag and drop a screenshot of a LinkedIn job posting directly into the chat box. Add optional instructions (e.g., *"Highlight my React Native skills"*).
2. **Agentic Pipeline**: In seconds, the system extracts the HR email, role, and requirements, matches them against your resume in ChromaDB, and drafts a compelling email.
3. **Review**: Check the dashboard. See a draft you like? You can edit the subject, body, or even the HR email address right in the UI.
4. **Send**: Click send, and the **Resend API** dispatches the emails directly from your verified domain, automatically attaching your resume PDF.

---

## 🎨 Clean, Professional UI

The interface is inspired by Google's clean, minimalist design language (`Google Sans`, `Roboto`), providing a distraction-free environment to manage your career.

<div align="center">
  <blockquote>
    <em>"A stunningly simple UI hiding an incredibly complex multi-agent system."</em>
  </blockquote>
</div>

<br/>

## 🛠 Tech Stack

### Frontend
- **Framework**: Next.js 14 (React)
- **Styling**: TailwindCSS & Custom Google-inspired CSS
- **Interactions**: Drag-and-drop file zones, animated step pipelines

### Backend
- **Framework**: FastAPI (Python)
- **AI / LLMs**: Google Gemini API (`gemini-2.5-flash`)
- **Agent Orchestration**: LangGraph
- **Vector Database**: ChromaDB (Profile embedding & duplicate detection)
- **Primary Database**: MongoDB (Application tracking)
- **Email Delivery**: Resend API

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Node.js 18+
- MongoDB instance running locally or via Atlas.
- API Keys for Google Gemini and Resend.

### 1. Backend Setup
```bash
# Navigate to the root folder
cd job

# Create a virtual environment and install dependencies
python -m venv venv
source venv/bin/activate  # Or `venv\Scripts\activate` on Windows
pip install -r requirements.txt

# Create a .env file and add your keys
echo "GEMINI_API_KEY=your_key_here" >> .env
echo "RESEND_API_KEY=your_key_here" >> .env
echo "MONGODB_URI=mongodb://localhost:27017" >> .env

# Start the FastAPI server
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend Setup
```bash
# Navigate to the frontend folder
cd frontend

# Install dependencies
npm install

# Create a .env.local file
echo "NEXT_PUBLIC_API_URL=http://localhost:8000" > .env.local

# Start the Next.js dev server
npm run dev
```

### 3. Build Your Profile
Before applying:
1. Go to the **Profile** tab in the app.
2. Upload your latest **Resume (PDF)** and/or **Cover Letter**.
3. The system will ingest these into ChromaDB for future RAG queries!

---

<div align="center">
  <p>Built with ❤️ by Aryan.</p>
</div>
