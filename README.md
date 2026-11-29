# RVC CPU Server

Lightweight CPU-only RVC (Retrieval-based Voice Conversion) inference server with a Web UI, designed for short audio clips (3–10s) on a VPS behind Cloudflare Zero Trust.

## Features

- **CPU-Only Docker Image**: Uses PyTorch CPU wheels + `transformers` ContentVec (`lengyue233/content-vec-best`) without heavy CUDA or `fairseq` dependencies.
- **Import Model via URL**: Paste a Hugging Face `.zip` or `.pth` URL in the Web UI; the server downloads and extracts it asynchronously (bypasses Cloudflare's 100 MB upload limit).
- **Async Job Queue + Smart RAM Caching**: Single-worker queue prevents OOM on small VPSes; caches HuBERT, RMVPE, and the active voice model in RAM.
- **Web UI**: Upload audio or record directly from your microphone, adjust Pitch / F0 Method (`rmvpe`, `pm`, `dio`, `harvest`) / Index Rate / Protect, preview and download `.wav`.
- **Cloudflare Zero Trust Ready**: Binds to `127.0.0.1:8000` by default, with an optional `cloudflared` Compose profile and `apparmor:unconfined`.

## 1. Build Image via GitHub Container Registry (GHCR)

1. Push this repository to GitHub (branch `main` or `master`).
2. GitHub Actions (`.github/workflows/docker-publish.yml`) will automatically build and push the image to `ghcr.io/<your-username>/<your-repo>:latest`.
3. In GitHub **Packages**, set the package visibility to **Public** (or run `docker login ghcr.io` on your VPS if Private).

## 2. Deploy on VPS

```bash
cp .env.example .env
# Edit .env and set RVC_IMAGE=ghcr.io/<your-username>/<your-repo>:latest

docker compose pull
docker compose up -d
```

If you also want `cloudflared` managed inside Docker Compose:
1. Set `CLOUDFLARE_TUNNEL_TOKEN` in `.env`.
2. Point your Cloudflare Tunnel Public Hostname to `http://rvc-server:8000`.
3. Run:
   ```bash
   docker compose --profile tunnel up -d
   ```

If `cloudflared` is installed directly on the VPS host, point your Cloudflare Tunnel Public Hostname to `http://localhost:8000`.
