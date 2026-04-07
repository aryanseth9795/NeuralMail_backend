"""FastAPI unified application entry point.

Module structure:
  - modules/mail      → /api/mail/*     (email automation)
  - modules/gform     → /api/gform/*    (form filling)
  - modules/job_scraping → /api/scraper/* (job scraping)
  - shared ingest/profile → /api/shared/*
"""

import sys
import asyncio

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from shared.mongodb import close_db

# --- Mail module ---
from modules.mail.routers import ingest as mail_ingest
from modules.mail.routers import apply as mail_apply
from modules.mail.routers import jobs as mail_jobs
from modules.mail.routers import reapply as mail_reapply

# --- GForm module ---
from modules.gform.routers import fill_form as gform_fill

# --- Job Scraping module ---
from modules.job_scraping.routers import scrape as job_scrape


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle handler."""
    print("Neural AI Modular Monorepo starting up...")
    yield
    await close_db()
    print("👋 Shutting down...")


app = FastAPI(
    title="Neural AI",
    description="Unified API for Mail Automation, Form Filling, and Job Scraping",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "chrome-extension://*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Mail: apply + jobs + shared ingest/profile ──
app.include_router(mail_apply.router,   prefix="/api/mail")
app.include_router(mail_reapply.router, prefix="/api/mail")   # /api/mail/reapply/draft, /api/mail/reapply/confirm
app.include_router(mail_jobs.router,    prefix="/api/shared") # /api/shared/jobs, /api/shared/jobs/stats
app.include_router(mail_ingest.router,  prefix="/api/shared") # /api/shared/ingest, /api/shared/profile

# ── GForm ──
app.include_router(gform_fill.router, prefix="/api/gform")

# ── Job Scraping ──
app.include_router(job_scrape.router, prefix="/api/scraper")   # /api/scraper/scrape, /api/scraper/listings


@app.get("/api/health")
async def health_check():
    return {
        "status": "online",
        "services": ["mail-automation", "form-filling", "job-scraping"],
    }
