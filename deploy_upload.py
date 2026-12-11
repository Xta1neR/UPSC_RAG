"""
deploy_upload.py - push deploy_bundle.zip to your cloud app.
    set UPSC_ADMIN_TOKEN=<same token you set as a secret on the server>
    python deploy_upload.py https://YOUR-APP.fly.dev deploy_bundle.zip
"""
import os
import sys
import time

import requests


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    url, path = sys.argv[1].rstrip("/"), sys.argv[2]
    token = os.getenv("UPSC_ADMIN_TOKEN") or input("Admin token: ").strip()
    size = os.path.getsize(path)
    print(f"Uploading {path} ({size / 1e6:.1f} MB) to {url} ...")
    with open(path, "rb") as f:
        r = requests.post(f"{url}/api/admin/upload", data=f, timeout=900,
                          headers={"X-Admin": token, "Content-Type": "application/zip"})
    print(r.status_code, r.text[:300])
    if r.ok:
        print("Server is restarting with the new index; waiting ...")
        for _ in range(30):
            time.sleep(4)
            try:
                s = requests.get(f"{url}/api/admin/status", headers={"X-Admin": token}, timeout=20)
                if s.ok:
                    print("Status:", s.json())
                    return
            except requests.RequestException:
                pass
        print("Still starting - check again in a minute: GET /api/admin/status")


if __name__ == "__main__":
    main()
