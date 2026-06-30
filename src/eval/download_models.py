"""Download the base models into models/downloaded/.

Qwen2.5-1.5B-Instruct is open; Gemma-3-1B-it is gated and needs an HF token that
has accepted the Gemma license. The stored token (~/.cache/huggingface/token) is
used automatically; if Gemma 403s, the Qwen download still succeeds and we report
the Gemma failure clearly rather than aborting.
"""
import os
from dotenv import load_dotenv
from huggingface_hub import login, snapshot_download

from src.config import DOWNLOADED_DIR

DOWNLOADS = {
    "qwen2.5-1.5B-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "gemma-3-1B-it": "google/gemma-3-1b-it",
}

load_dotenv()
def download(only: list[str] | None = None):
    login(token=os.getenv("HUGGINGFACE_ACCESS_TOKEN"))
    os.makedirs(DOWNLOADED_DIR, exist_ok=True)
    results = {}
    for local_name, repo_id in DOWNLOADS.items():
        if only and local_name not in only:
            continue
        target = os.path.join(DOWNLOADED_DIR, local_name)
        try:
            snapshot_download(repo_id=repo_id, local_dir=target)
            results[local_name] = "ok"
            print(f"[ok] {repo_id} -> {target}")
        except Exception as e:  # noqa: BLE001 - report and continue to next model
            results[local_name] = f"failed: {e}"
            print(f"[FAILED] {repo_id}: {e}")
            if "gemma" in local_name:
                print("  Gemma is gated. Accept the license at "
                      "https://huggingface.co/google/gemma-3-1b-it and ensure your "
                      "HF token has access (huggingface-cli login).")
    return results
