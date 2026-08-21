# JobberAI backend — FastAPI on uvicorn.
#
# 3.13 to match the interpreter the suite runs on. That is not cosmetic: the
# hand-pinned jobspy dependency set in requirements.txt exists *because* of
# what does and does not have a cp313 wheel.

# ── runtime ─────────────────────────────────────────────────────────────────
FROM python:3.13-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Requirements before source: this is the expensive layer and it should only
# rebuild when a pin changes, not when a router does.
COPY requirements.txt requirements-jobspy.txt ./

# Two steps, in this order, deliberately not merged.
#
# python-jobspy is installed with --no-deps because its own metadata is
# unsatisfiable here: 1.1.82 hard-pins NUMPY==1.26.3, which ships no cp313
# wheel, and caps pandas, markdownify and regex below the versions this code
# has been run against. The dependency set it would have pulled is pinned by
# hand in requirements.txt instead. Read the "Job boards" comment there before
# changing either line.
RUN pip install -r requirements.txt \
 && pip install --no-deps -r requirements-jobspy.txt

COPY . .

# Not root. The uid is fixed so a volume's ownership is predictable across
# rebuilds.
#
# /app/uploads is created here because shared/storage.py's UPLOADS_ROOT is
# "./uploads", resolved against this WORKDIR. Creating and chowning it in the
# image means Docker seeds the named volume with the right ownership the first
# time it is mounted.
RUN useradd --create-home --uid 10001 appuser \
 && mkdir -p /app/uploads \
 && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# One worker. The module-level ChromaDB client and collection handles in
# shared/vectorstore.py are per-process caches; more workers means more
# connections and more memory for no benefit on a shared 4 GB VM.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

# ── test ────────────────────────────────────────────────────────────────────
# Not built by docker-compose.yml, which pins `target: runtime`. This stage
# exists so the Chroma-over-HTTP integration test can run *inside* the
# deployed network, against the real chroma service, rather than against a
# Python environment hand-built on the VM:
#
#   docker compose build --target test backend
#   docker compose run --rm -e CHROMA_TEST_HOST=chroma -e CHROMA_TEST_PORT=8000 \
#       backend pytest tests/test_vectorstore_http.py -v
#
# That is the closest thing to a production rehearsal this test can get: same
# image, same network, same server. See tests/test_vectorstore_http.py.
FROM runtime AS test

USER root
COPY requirements-dev.txt ./
RUN pip install -r requirements-dev.txt
USER appuser

CMD ["pytest", "-q"]
