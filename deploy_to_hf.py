#!/usr/bin/env python3
"""
Push the self-contained ./hf-space folder to a Hugging Face Space (Docker SDK).

Prerequisites (one time):
    1. Create a free account at https://huggingface.co
    2. Create a token (Write role) at https://huggingface.co/settings/tokens
    3. Log in:   hf auth login        (paste the token)
Then run:
    python deploy_to_hf.py                 # Space name defaults to "transformer-waf"
    python deploy_to_hf.py my-space-name    # or pick your own name

It creates the Space under your account and uploads everything (models included).
"""
import sys
from huggingface_hub import HfApi, whoami

SPACE_NAME = sys.argv[1] if len(sys.argv) > 1 else "transformer-waf"
FOLDER = "hf-space"

def main():
    try:
        user = whoami()["name"]
    except Exception:
        print("Not logged in. Run:  hf auth login   (then re-run this script)")
        sys.exit(1)

    repo_id = f"{user}/{SPACE_NAME}"
    api = HfApi()
    print(f"Creating / reusing Space: {repo_id}")
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)

    print(f"Uploading '{FOLDER}/' (models + app, ~30 MB) ...")
    api.upload_folder(
        folder_path=FOLDER,
        repo_id=repo_id,
        repo_type="space",
        commit_message="Deploy Transformer WAF",
    )
    url = f"https://huggingface.co/spaces/{repo_id}"
    print("\nDone. The Space is building (first build takes a few minutes).")
    print("Live link:", url)

if __name__ == "__main__":
    main()
