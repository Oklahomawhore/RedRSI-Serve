# RedRSI-Serve Project Website (`site/`)

Static, zero-framework, bilingual (`EN / 中文`) project showcase, hands-on onboarding tutorial, open-source engine hub, and official optimization observatory for **RedRSI-Serve** ([arXiv:2612.18163](https://arxiv.org/abs/2612.18163)).

## 1. Local Preview (Zero Dependencies)

Run from the repository root:

```bash
python3 -m http.server 8917 --bind 127.0.0.1
# Open http://127.0.0.1:8917/site/ in your browser
```

## 2. Maintainer-Only Live Broadcast & Result Publishing

**Security Model:** To prevent external feed-injection or URL-spoofing attacks, `site/app.js` **strictly loads same-origin `./data/live_runs.json`** (arbitrary `?feed=` URL parameters are disabled). Only authenticated repository maintainers with GitHub push access to `redai-studio/RedRSI-Serve` (`main` / `gh-pages`) can publish or update live optimization streams:

```bash
# Snapshot a completed or active run once (requires maintainer GitHub push credentials for --git-push):
python3 site/publish_run.py \
  --run-dir ./runs/latest \
  --run-id h800-qwen-live \
  --title "8× NVIDIA H800 · Qwen-Next Live RSI" \
  --git-push

# Continuously stream an active optimization run every 15s to GitHub Pages:
python3 site/publish_run.py \
  --run-dir ./runs/latest \
  --run-id h800-qwen-live \
  --watch 15 --git-push
```
