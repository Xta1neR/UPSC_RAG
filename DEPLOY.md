# Cloud deployment (Fly.io) - cheat sheet
1. Laptop:  python export_index.py                      -> deploy_bundle.zip
2. Install flyctl:  powershell -Command "iwr https://fly.io/install.ps1 -useb | iex"   (reopen cmd)
3. fly auth signup            (or: fly auth login)
4. Edit fly.toml: app = "upsc75-yourname"
   fly apps create upsc75-yourname
   fly volumes create upsc_data --size 1 --region bom
5. python -c "import secrets;print(secrets.token_urlsafe(24))"      -> your admin token
   fly secrets set --stage MISTRAL_API_KEY=... UPSC_PIN="a long passphrase" UPSC_ADMIN_TOKEN=... UPSC_PUBLIC_URL=https://upsc75-yourname.fly.dev UPSC_NTFY_TOPIC=...
6. fly deploy
7. set UPSC_ADMIN_TOKEN=...   then   python deploy_upload.py https://upsc75-yourname.fly.dev deploy_bundle.zip
8. Phone: open the URL, log in, tap "Start today", then Add to Home screen.
Logs: fly logs     Restart: fly machine restart     Update code: fly deploy
Re-index later: ingest locally -> export_index.py -> deploy_upload.py (progress is kept, plan is rebuilt)
Hygiene: fly secrets unset UPSC_ADMIN_TOKEN   (re-set it only when you need to upload)
