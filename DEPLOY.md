# Deploying JobberAI

Four containers on an Ubuntu VM, behind the nginx that already runs there.

```
browser + extension
        │ :80 / :443
  stocklabs-nginx-1  ← a CONTAINER, not host nginx. Owned by the stocklabs
        │              compose project, which also runs stocklabs-certbot-1.
        ├── server_name api.aryantechie.in           → stocklabs-api:4000
        └── server_name app.jobberai.aryantechie.in
              ├── /      → jobberai-frontend:3000
              └── /api/  → jobberai-backend:8000
                              │
              ┌───────────────┴───────────────┐
      stocklabs_edge                     jobberai_net
   (shared; how nginx reaches us)   (private; no host ports)
                                     ├── mongo    mongo:7
                                     └── chroma   chromadb/chroma:1.5.6
```

**nginx is containerised.** There is no nginx binary, no `/etc/nginx/sites-enabled`
and no certbot on the host. Everything public goes through `stocklabs-nginx-1`,
whose config is a single file bind-mounted from
`/home/aryanseth9795/stocklabs/docker/nginx/nginx.conf`, with a host-mounted
`snippets/` directory beside it.

nginx reaches our containers **over the shared `stocklabs_edge` network**, by
the aliases `jobberai-backend` and `jobberai-frontend` — not through a host
port. The `127.0.0.1:8101` and `:3100` publishings exist only for local
debugging and `deploy.sh`'s health check.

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

Three stages, in this order. The order is not stylistic: nginx refuses to start
when `ssl_certificate` names a file that does not exist, so installing the real
config before the certificate exists would take **api.aryantechie.in** down too.

`SL=/home/aryanseth9795/stocklabs` for brevity below.

**8a — bootstrap the :80 block and wire the include.**

```bash
SL=/home/aryanseth9795/stocklabs
cp nginx/jobberai-bootstrap.conf "$SL/docker/nginx/snippets/jobberai.conf"
```

Add one line inside the `http { }` block of `$SL/docker/nginx/nginx.conf` —
next to the existing `resolver` directives is a good spot:

```nginx
    include /etc/nginx/snippets/jobberai.conf;
```

Then validate, and **restart — not reload**:

```bash
docker exec stocklabs-nginx-1 nginx -t     # must pass before the next line
docker restart stocklabs-nginx-1
docker exec stocklabs-nginx-1 nginx -T 2>/dev/null | grep -c app.jobberai
# non-zero -> our config is actually loaded
```

> **`nginx -s reload` is not enough after editing `nginx.conf`, and this will
> waste an hour if you let it.**
>
> That file is a single-*file* bind mount, so the container is pinned to its
> **inode**, not its path. `sed -i` does not edit in place — it writes a temp
> file and renames it — and `git checkout` and most editors do the same. The
> instant one of those runs, the container's view freezes on the old content.
> Every `nginx -s reload` after that re-reads the *stale* file, reports
> success, and changes nothing.
>
> It fails deceptively: `nginx -t` passes (it is testing the old config, which
> is valid), the reload reports success, and `http://<newhost>/` even answers
> `301` — not from your block, but from the *existing* block acting as
> nginx's default server for an unmatched Host. Everything looks like it
> worked until TLS serves the wrong certificate.
>
> `docker restart` re-resolves the bind mount from its path. Editing files
> inside the mounted `snippets/` **directory** is not affected — only the
> single-file mount is.
>
> The check that actually proves it: `nginx -T` dumps the *loaded* config.
> Compare it against the file on disk; if they disagree, the mount is stale.

```bash
curl -sS -o /dev/null -w '%{http_code}\n' http://app.jobberai.aryantechie.in/
# 301 -> live (but see the warning above: 301 alone does not prove much)
```

**8b — issue the certificate** through the same webroot the existing renewal
loop already uses, so it renews automatically from then on:

```bash
docker compose -f "$SL/docker-compose.prod.yml" run --rm --entrypoint certbot certbot \
  certonly --webroot -w /var/www/certbot \
  -d app.jobberai.aryantechie.in --non-interactive --agree-tos -m <your-email>
ls "$SL/certbot/conf/live/app.jobberai.aryantechie.in/"
```

**8c — swap in the real config.** A plain reload *is* correct here: this
touches only `snippets/jobberai.conf`, which lives in a mounted **directory**,
not the single-file `nginx.conf` mount that caused the trouble in 8a.

```bash
cp nginx/jobberai.conf "$SL/docker/nginx/snippets/jobberai.conf"
docker exec stocklabs-nginx-1 nginx -t
docker exec stocklabs-nginx-1 nginx -s reload
docker exec stocklabs-nginx-1 nginx -T 2>/dev/null | grep -c app.jobberai   # sanity
curl -fsS https://app.jobberai.aryantechie.in/api/health
```

Check the certificate is actually ours, not the default server's — this is
where a stale config shows up, and a browser will believe the redirect long
before you notice the CN is wrong:

```bash
echo | openssl s_client -connect 127.0.0.1:443   -servername app.jobberai.aryantechie.in 2>/dev/null | openssl x509 -noout -subject
# subject=CN = app.jobberai.aryantechie.in
```

Confirm stocklabs is still fine before moving on — this whole step edits its
config, and that is the risk it carries:

```bash
curl -sS -o /dev/null -w 'stocklab: %{http_code}\n' https://api.aryantechie.in/
```

**To back all of this out:** `rm "$SL/docker/nginx/snippets/jobberai.conf"`,
`git -C "$SL" checkout docker/nginx/nginx.conf`, then `docker restart
stocklabs-nginx-1` — restart, not reload, because reverting `nginx.conf` with
git replaces its inode and the single-file mount goes stale exactly as it did
on the way in. The stocklabs repo is a git checkout, so `git -C "$SL" diff`
always shows precisely what was added.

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

**`stocklabs_edge` is external and this stack does not create it.** If the
stocklabs project is ever torn down with `docker compose down` (which removes
its networks), `./deploy.sh` here fails with "network stocklabs_edge not
found". Bring stocklabs up first. If the proxy ever moves to a different
project, set `EDGE_NETWORK` in `.env.prod` rather than editing the compose
file.

**Never use a literal in those `proxy_pass` lines.** `nginx/jobberai.conf`
resolves upstreams through variables on purpose. With a literal hostname,
nginx resolves it at startup and *refuses to start* if the container is
missing — so a stopped JobberAI backend would take api.aryantechie.in offline
on the next reload. The variable form defers the lookup to request time, where
the worst case is a 502 confined to this host.

**Which of reload and restart you need depends on which file you touched.**
`snippets/*.conf` is a mounted directory — `nginx -t` then `nginx -s reload`,
which validates first and keeps the old config on failure. `nginx.conf` is a
single-*file* mount pinned to an inode, and every common editing tool replaces
that inode, so it needs `docker restart`. Always run `nginx -t` first either
way: a restart on a broken config leaves stocklabs down, where a reload would
simply have been refused.

**`nginx -T` is the only honest check.** It dumps the config nginx has
actually *loaded*, as opposed to what is on disk. Grep it after any change to
the proxy; a `301` from the new hostname proves nothing, because the existing
default server answers unmatched Hosts exactly the same way.
