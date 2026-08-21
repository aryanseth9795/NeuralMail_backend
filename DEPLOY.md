# Deploying JobberAI

Four containers on an Ubuntu VM, behind the nginx that already runs there.

```
browser + extension
        │ 443
   nginx (host)              ── already serving stocklab at api.aryantechie.in
   ├── /      → 127.0.0.1:3100   frontend   Next 16 standalone
   └── /api/  → 127.0.0.1:8101   backend    FastAPI + uvicorn
                                    │
                        jobberai_net (no host ports)
                        ├── mongo    mongo:7
                        └── chroma   chromadb/chroma:1.5.6
```

Design decisions and what they displaced: `../Agent/plan/2026-08-21-dockerise-deploy-design.html`.

**Layout is load-bearing.** `docker-compose.yml` builds the frontend with
`context: ../frontend`, so the two repos must be siblings:

```
/opt/jobberai/
├── backend      ← this repo, and where every command below runs
└── frontend
```

---

## First deployment

### 1. Confirm the ports are free

```bash
ss -ltnp | grep -E '8101|3100'
```

Expect no output. If either is taken — stocklab, or anything else — change it
in **both** `docker-compose.yml` and `nginx/jobberai.conf` before anything
starts. They were chosen to stay clear of stocklab, but that was an assumption
made from a laptop, not a measurement taken here.

### 2. Point DNS at the VM

An `A` record for `app.jobberai.aryantechie.in`, resolving the same way stocklab's
does. certbot cannot issue a certificate until it propagates:

```bash
dig +short app.jobberai.aryantechie.in
```

### 3. Push both prod branches

From the development machine. This is the first time either repo's `prod`
branch leaves it.

```bash
cd backend     && git push -u origin prod
cd ../frontend && git push -u origin prod
```

Check `git remote -v` in **both** repos first. The frontend's `origin` was
pointing at `jobberai_backend` until 2026-08-21; pushing with that in place
would have put the frontend's history into the backend's repository.

Both repositories are **public**. Nothing secret is tracked — `.env` and
`.env.prod` are gitignored and have never been committed on any branch — but
the push does publish the domain, the port layout and the deployment runbook.

### 4. Clone as siblings

```bash
sudo mkdir -p /opt/jobberai && sudo chown "$USER" /opt/jobberai
cd /opt/jobberai
git clone -b prod https://github.com/aryanseth9795/jobberai_backend  backend
git clone -b prod https://github.com/aryanseth9795/jobberai_frontend frontend
```

### 5. Write .env.prod

```bash
cd /opt/jobberai/backend
cp .env.prod.example .env.prod
chmod 600 .env.prod
```

Generate fresh secrets — never the development values:

```bash
python3 -c "import secrets; print(secrets.token_urlsafe(48))"                        # JWT_SECRET
python3 -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"  # ENCRYPTION_KEY
```

> **Back `ENCRYPTION_KEY` up somewhere off this VM before continuing.**
> It is the Fernet key that encrypts every user's stored Gemini and Resend
> credentials before they reach Mongo. Lose it and those credentials are
> unrecoverable — a Mongo restore does not help, because the ciphertext
> restores perfectly and decrypts to nothing. Rotating it has the same effect.

`MONGODB_URI`, `CHROMA_HOST`, `CHROMA_PORT` and `ALLOWED_ORIGINS` are not in
this file. `docker-compose.yml` sets them from the stack's own topology and
overrides whatever `.env.prod` says.

### 6. Build and start

```bash
./deploy.sh
```

It refuses to run without `.env.prod`, and refuses again if `PUBLIC_BASE_URL`
is empty — an empty value would build a frontend bundle pointing at
`localhost:8000`, and you would not find out until a browser tried it.

Expected, at the end:

```json
{"status":"online","services":["mail-automation","form-filling","job-scraping"]}
```

Then confirm the topology actually landed:

```bash
docker compose exec -T backend python -c \
  "from shared.config import get_shared_settings as s; print(s().chroma_host, s().mongodb_uri)"
# chroma mongodb://mongo:27017

ss -ltnp | grep -E '8101|3100'
# both on 127.0.0.1, nothing on 0.0.0.0
```

### 7. Prove Chroma works over HTTP

**Do this before letting a real user near it.** Chroma stopped being an
embedded file in this deployment and became a server, and the one thing that
change could break is the RAG path — silently, at the first résumé upload.

```bash
docker compose --profile test run --rm backend-test
```

Expected: 5 passed. Same image, same network, same server as production —
which is the point of running it here rather than against a hand-built venv.

If `test_ingest_twice_replaces_rather_than_appends` fails, the delete-and-
recreate full refresh in `ingest_profile` does not survive the HTTP boundary
and needs fixing before launch. If nothing embeds at all, stop: the design
assumed client-side embedding and that assumption is wrong.

### 8. nginx and the certificate

```bash
sudo cp nginx/jobberai.conf /etc/nginx/sites-available/jobberai
sudo ln -s /etc/nginx/sites-available/jobberai /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
sudo certbot --nginx -d app.jobberai.aryantechie.in
```

certbot rewrites the file in place with the TLS lines and an http→https
redirect. Then, before touching the UI:

```bash
curl -fsS https://app.jobberai.aryantechie.in/api/health
```

### 9. Walk the app end to end

In a browser, at `https://app.jobberai.aryantechie.in`:

1. Register.
2. Save a Gemini key under Settings.
3. Upload a résumé — **this is the first real exercise of the Chroma HTTP path
   in production.** If the profile shows a chunk count, RAG works.
4. Draft one email.

Sending is the one path never exercised end to end anywhere: it needs a live
Resend key and a verified sender domain. Everything around it has been tested;
the send itself has not.

### 10. Reload the extension

Load `frontend/jobber-extension` unpacked. Confirm the
`https://app.jobberai.aryantechie.in/*` host permission is granted, sign in, and
fill a real Google Form. Anyone who had set a custom backend URL in the
settings panel keeps it — stored config wins over the new defaults.

---

## Routine operations

**Redeploy** — pulls `prod` in both repos, rebuilds, restarts, prunes:

```bash
cd /opt/jobberai/backend && ./deploy.sh
```

**Logs:**

```bash
docker compose logs -f backend
docker compose logs -f frontend
docker compose ps
```

**Nightly Mongo backup** — 14-day retention into `/opt/jobberai/backups`:

```bash
crontab -e
# 0 3 * * * /opt/jobberai/backend/scripts/backup_mongo.sh >> /var/log/jobberai-backup.log 2>&1
```

**Restore:**

```bash
docker compose exec -T mongo mongorestore --archive --gzip --drop \
  < /opt/jobberai/backups/jobberai-<stamp>.archive.gz
```

A restore brings back encrypted API credentials, not usable ones. Without the
matching `ENCRYPTION_KEY` they decrypt to nothing.

---

## Things that will catch you

**`NEXT_PUBLIC_API_URL` is a build argument, not an environment variable.**
Next inlines `NEXT_PUBLIC_*` into the client bundle at build time. Setting it
in compose `environment:` does nothing whatsoever. Changing `PUBLIC_BASE_URL`
requires `./deploy.sh` (a rebuild), not a restart.

**An empty API URL means localhost, not same-origin.** `lib/config.ts` reads
`process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"`, and empty is
falsy. `deploy.sh` and the frontend `Dockerfile` both refuse an empty value
rather than let it ship.

**The chromadb pin and the Chroma image tag are one decision.** `1.5.6` in
`requirements.txt` and `chromadb/chroma:1.5.6` in `docker-compose.yml` are a
client and its server. Bump both or neither.

**`google-generativeai` looks unused and is not.** ChromaDB's
`GoogleGenerativeAiEmbeddingFunction` imports the legacy SDK at runtime
without declaring it. Removing it passes every install check and then fails
the first time RAG runs.

**jobspy installs in two steps.** `pip install -r requirements.txt`, then
`pip install --no-deps -r requirements-jobspy.txt`. The `--no-deps` is not an
optimisation: `python-jobspy` hard-pins `numpy==1.26.3`, which has no cp313
wheel. Its dependency set is pinned by hand in `requirements.txt`. And the
distribution is `python-jobspy`, not `jobspy` — the short name is a different
project, and because `main.py` imports the scrape router at module load,
getting it wrong means the app does not boot at all.

**Mongo and Chroma have no host port on purpose.** Not even on loopback. This
VM is shared with stocklab.
