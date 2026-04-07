"""FastAPI application entry point."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.services.mongodb import close_db
from app.routers import ingest, apply, jobs
# Support extension if user runs app.main
from modules.gform.routers import fill_form as gform_fill


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle handler."""
    # Startup
    print("Job Application Agent starting up...")
    yield
    # Shutdown
    await close_db()
    print("👋 Shutting down... slowly")


app = FastAPI(
    title="Job Application Automation Agent",
    description="Agentic pipeline: extract jobs from screenshots → draft personalized cover emails → review → send via Gmail",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "chrome-extension://*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(ingest.router, prefix="/api/shared")
app.include_router(apply.router, prefix="/api/mail")
app.include_router(jobs.router, prefix="/api/shared")

# Add the form filling route
app.include_router(gform_fill.router, prefix="/api/gform")


@app.get("/")
async def root():
    return {
        "service": "Job Application Automation Agent",
        "version": "1.0.0",
        "endpoints": {
            "POST /ingest": "Ingest profile documents for RAG",
            "POST /apply/batch": "Upload job screenshots → get draft emails",
            "POST /apply/confirm": "Send approved emails",
            "GET /jobs": "List past applications",
        },
    }
