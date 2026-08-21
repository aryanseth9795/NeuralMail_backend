"""FastAPI unified application entry point.

Module structure:
  - modules/auth      → /api/auth/*     (register/login/refresh/me)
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
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from shared.config import get_shared_settings
from shared.mongodb import close_db, ensure_indexes as ensure_application_indexes

# --- Auth module ---
from modules.auth.router import router as auth_router
from modules.auth import store as auth_store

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
    print("JObber AI Modular Monorepo starting up...")
    await auth_store.ensure_indexes()
    # Compound (user_id, ...) indexes for the now user-scoped applications
    # queries. Like auth_store.ensure_indexes(), this never raises and is
    # time-bounded, so an unreachable Mongo cannot block or break startup.
    await ensure_application_indexes()
    yield
    await close_db()
    print("👋 Shutting down...")


app = FastAPI(
    title="Jobber AI",
    description="Unified API for Mail Automation, Form Filling, and Job Scraping",
    version="3.0.0",
    lifespan=lifespan,
)

# Browser origins FlexibleCORSMiddleware accepts, from ALLOWED_ORIGINS in the
# environment. Deployment needs this configurable; the chrome-extension://
# rule below deliberately is not, because extension ids are unstable and the
# scheme itself is the check that matters.
ALLOWED_ORIGINS = get_shared_settings().allowed_origin_list()

class FlexibleCORSMiddleware(BaseHTTPMiddleware):
    """CORS middleware that allows localhost + any chrome-extension:// origin."""

    async def dispatch(self, request: Request, call_next):
        origin = request.headers.get("origin", "")
        is_allowed = (
            origin in ALLOWED_ORIGINS
            or origin.startswith("chrome-extension://")
        )

        # Handle preflight
        if request.method == "OPTIONS" and is_allowed:
            return Response(
                status_code=200,
                headers={
                    "Access-Control-Allow-Origin": origin,
                    "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS, PATCH",
                    # Not "*": per the Fetch spec, "*" is not treated as a
                    # wildcard at all on credentialed requests (this
                    # middleware always sets Allow-Credentials: true), and
                    # even on non-credentialed ones "*" explicitly excludes
                    # Authorization. With "*", the moment a caller attaches
                    # a bearer token (Task 1.5 onward), the preflight for
                    # that request fails and every authenticated
                    # cross-origin call breaks. List the headers this API
                    # actually needs explicitly instead.
                    "Access-Control-Allow-Headers": "Authorization, Content-Type",
                    "Access-Control-Allow-Credentials": "true",
                    "Access-Control-Max-Age": "600",
                },
            )

        response = await call_next(request)

        if is_allowed:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Credentials"] = "true"
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS, PATCH"
            # See the matching comment in the preflight branch above: "*" is
            # not a real wildcard on credentialed requests and excludes
            # Authorization even when it is, so list headers explicitly.
            response.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type"

        return response

app.add_middleware(FlexibleCORSMiddleware)

# ── Auth ──
app.include_router(auth_router, prefix="/api/auth")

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
