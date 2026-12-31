# Movie Review Comment Moderation Demo

A lightweight, Python-only comment moderation demo for a movie review platform. It combines fast deterministic rules, a Gemini LLM classifier guided by a versioned policy (`policy.md`), an append-only SQLite audit trail, a FastAPI backend, a Streamlit UI, and a small context-comparison evaluation script.

## Architecture

```text
Streamlit UI (ui/streamlit_app.py)
   │  HTTP (requests)
   ▼
FastAPI API (app/main.py)
   ├── 1. Pre-LLM Rules (app/rules.py, limits in app/config.py)
   │      ├── >5 comments/min by user      -> reject (HTTP 429)
   │      ├── Blocklisted domain           -> save as blocked
   │      └── 3rd copy of normalized text  -> save as blocked
   ├── 2. Save Comment as `pending` + append `rules` Decision (app/models.py, SQLite)
   └── 3. Background Task -> Gemini LLM (app/llm.py + policy.md)
          ├── allow                    -> `published`
          ├── remove                   -> `removed`
          ├── review / self_harm_risk  -> `review` (top of queue + author support message)
          └── any error / timeout      -> `review` (never auto-approve)
```

Every moderation step appends a new row to `decisions` (`stage`, `category`, `action`, `reason`, `model`, `policy_version`, `latency_ms`, `created_at`) without overwriting prior decisions.

## Setup

1. Create and activate a virtual environment (already created at `.venv` if you followed setup):
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Configure environment variables:
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` and set your `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`, default `gemini-3.5-flash-lite`).

## Run Commands

1. **Start the FastAPI backend:**
   ```powershell
   .venv\Scripts\uvicorn.exe app.main:app --reload
   ```
2. **Start the Streamlit UI** (in a second terminal):
   ```powershell
   .venv\Scripts\streamlit.exe run ui/streamlit_app.py
   ```
3. **Run unit & API tests** (LLM mocked, isolated temp DB):
   ```powershell
   .venv\Scripts\pytest.exe -v
   ```
4. **Run the evaluation script** (requires a valid `GEMINI_API_KEY` in `.env`):
   ```powershell
   .venv\Scripts\python.exe eval/run_eval.py
   ```

## Limitations

- **No authentication / login:** Uses a demo user selector in the UI rather than real user accounts or session tokens.
- **In-process background tasks:** Uses FastAPI `BackgroundTasks` rather than a distributed job queue, so pending jobs are lost if the server restarts mid-flight.
- **SQLite concurrency:** Suitable for a single-process demo, not high-concurrency production writes.
- **Small evaluation set:** `eval/examples.csv` contains 10 illustrative samples, which is useful for smoke-testing context sensitivity (`with` vs. `without` post/parent) rather than statistical benchmarking.
- **Simple rule heuristics:** Duplicate detection uses whitespace/case normalization and domain blocking uses a static set in `app/config.py`.
