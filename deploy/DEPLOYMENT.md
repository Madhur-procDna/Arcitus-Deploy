## Deploy Arcetus on EC2 (Docker + Nginx)

This repo has **two services** plus **Nginx**:

| Layer   | Role |
|---------|------|
| `nginx` | Public HTTP(S), long timeouts for `/api/query`, reverse proxy → Next.js |
| `frontend` | Next.js **standalone** (`PORT=3000`); **`/api/query`** proxies to `backend` using `SDA_BACKEND_URL` |
| `backend` | FastAPI + `uvicorn` on `:8000` (internal Docker network only) |

### Files

- `deploy/docker-compose.yml` — build & run stack  
- `deploy/Dockerfile.backend` — Python + `Backend/src`  
- `deploy/Dockerfile.frontend` — Node build + Next standalone runner  
- `deploy/nginx.conf` — Nginx site (`upstream frontend:3000`)  

### Pre-flight build (catch TypeScript / build errors **before** Docker)

On your machine:

- **Windows (PowerShell)** from repo root: `powershell -ExecutionPolicy Bypass -File scripts\verify-deploy.ps1`
- **macOS/Linux:** `chmod +x scripts/verify-deploy.sh && ./scripts/verify-deploy.sh`

This runs **`npm ci`** + **`npm run build`** in **`Frontendd`**, then **`python -m compileall`** on **`Backend/src`**. Fix any failures, then **`cd deploy`** and **`docker compose build`**.

Quick check (frontend only): `cd Frontendd && npm run build`

### Prerequisites (EC2)

1. Ubuntu 22.04+ (or Amazon Linux with Docker equivalents). Open security group inbound **TCP 80** (and **443** when using TLS).
2. Install Docker Engine and Compose plugin (`docker compose`).
3. On the server, clone this repository and **`cd deploy`**.

### One-time secrets

1. **`Backend/src/.env`** — same as local: Azure/OpenAI keys, Postgres, `DATA_FILE_PATH`, optional `SDA_BACKEND_API_KEY` (recommended in production). Compose mounts this via `env_file:` for `backend`.

2. **Deploy-time env vars** passed to Compose (easiest: create `deploy/.env` beside `docker-compose.yml`, **not committed**):

```bash
# deploy/.env  (examples)
SDA_AUTH_PASSWORD=your-strong-login-password
SDA_AUTH_SECRET=random-32-char-minimum-string
SDA_BACKEND_API_KEY=matching-key-if-backend-enforces-it
CORS_ALLOW_ORIGINS=https://your-domain.example,http://EC2_PUBLIC_IP
```

FastAPI reads **`CORS_ALLOW_ORIGINS`** (comma-separated). Include every URL users type in the browser (HTTPS domain and/or EC2 HTTP IP).

### Build and run

```bash
cd deploy
docker compose --env-file .env build --no-cache
docker compose --env-file .env up -d
```

Check:

```bash
curl -sS http://127.0.0.1:80/login -o /dev/null -w "%{http_code}\n"
docker compose exec backend curl -sS http://127.0.0.1:8000/health
```

Health from host (through Nginx):

```bash
curl -sS http://EC2_PUBLIC_IP/
```

### Nginx tweaks

Edit **`deploy/nginx.conf`**:

1. Replace `REPLACE_WITH_YOUR_DOMAIN` with your hostname (informational — `_` catches any host until you tighten it).
2. Uncomment the **HTTPS `server`** block when you install certificates under **`deploy/ssl/`** (or adjust paths) and uncomment **`443:443`** in Compose.
3. For **Let’s Encrypt**, run **certbot** on the EC2 host and point `ssl_certificate*` at `/etc/letsencrypt/...`, or terminate TLS at an AWS ALB and keep Nginx HTTP-only internally.

Timeouts are **600s** to align with heavy NL→SQL runs; tune `client_max_body_size` if needed.

### After code updates

```bash
cd deploy
docker compose pull   # only if using images from a registry — otherwise skip
docker compose build frontend backend
docker compose up -d
```

### Operational notes

- **Single-instance sessions**: Conversation buffers live in RAM per backend worker; **`SDA_BACKEND_API_KEY`** protects `/query`. Scale-out needs sticky sessions or client-supplied **`prior_turns`** (already supported).
- **`uvicorn`** uses **`--workers 2`** in `Dockerfile.backend`; reduce to **1** on very small instances.
- **Standalone Next**: `Frontendd/next.config.ts` sets **`output: 'standalone'`** for the production image size and layout.
