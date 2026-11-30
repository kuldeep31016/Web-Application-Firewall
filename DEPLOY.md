# Deploying to Hugging Face Spaces (free public link)

The app is deployed as a Docker Space. A ready-to-upload, self-contained copy
(app + trained models + stored results) is built into the local `hf-space/`
folder, and `deploy_to_hf.py` uploads it. The Docker image was verified locally.

## One-time account setup (your step)
1. Create a free account at <https://huggingface.co> (no credit card).
2. Create an access token with the **Write** role at
   <https://huggingface.co/settings/tokens>.
3. Log in from a terminal (paste the token when asked):

   ```bash
   hf auth login
   ```

## Deploy
From the repository root:

```bash
python deploy_to_hf.py
```

This creates a Space at `https://huggingface.co/<your-username>/transformer-waf`
and uploads everything. The first build takes a few minutes; after that the link
is live. Default API key in the UI: `dev-key`.

To redeploy after changes, rebuild `hf-space/` (copy the updated app + models)
and run `python deploy_to_hf.py` again.

## What is bundled
- The FastAPI app and the warm light dashboard UI.
- Trained models: WAF anomaly model + baseline and robust URL classifiers (~21 MB).
- `logs/detections.db` (stored experiments, so the Research page shows results immediately).
- `data/phishing/urls.csv` so live experiments on the Research page also work.

CPU-only PyTorch is installed in the image to keep it small and fast to build.
