# Comment Moderation System (MiniLM + Gemini)

A hybrid, two-stage AI comment moderation demo built with Python, FastAPI, Streamlit, SQLite, ONNX Runtime, and the Gemini API. It combines fast deterministic rules, a lightweight pretrained MiniLM ONNX classifier for high-confidence first-stage filtering, contextual Gemini LLM moderation for ambiguous cases, a human moderator review queue, and an append-only SQLite audit log.

## Architecture

1. A user submits a comment (or reply) via the Streamlit UI or FastAPI API.
2. **Deterministic Rules** (`app/rules.py`) check rate limits, blocklisted domains, and duplicate normalized text.
3. **MiniLM ONNX Classifier** (`app/classifier.py`) evaluates **only the new comment text** (without post or parent context) on CPU.
4. **Threshold Routing** (`app/main.py`, thresholds in `app/config.py`) handles high-confidence predictions automatically (`safe` -> `published`, `toxic`/`spam` -> `removed`).
5. **Contextual Gemini Moderation** (`app/llm.py`, guided by `policy.md`) runs in a FastAPI `BackgroundTask` for below-threshold predictions (or classifier errors). Gemini receives the **original post**, **parent comment** (if present), and **new comment**.
6. Comments are marked `published`, `removed`, or `review` (sent to the moderator queue).
7. Every stage appends a `Decision` row to the SQLite `decisions` audit log without overwriting prior decisions.

```mermaid
flowchart TD
    A["User submits comment"] --> B["Stage 1: Deterministic Rules<br/>(rate limit, blocklist, duplicates)"]
    B -->|Rate limit exceeded| R429["Reject (HTTP 429)"]
    B -->|Blocklisted domain or duplicate| BLK["Save status: blocked<br/>Append rules Decision"]
    B -->|Pass| C["Save status: pending<br/>Append rules Decision"]
    C --> D["Stage 2: MiniLM ONNX Classifier<br/>(new comment text only)"]
    D -->|safe >= 0.965| PUB1["Publish immediately<br/>Append classifier Decision"]
    D -->|toxic >= 0.93 or spam >= 0.80| REM1["Remove immediately<br/>Append classifier Decision"]
    D -->|Below threshold or error| E["Background Task: Stage 3 Gemini LLM<br/>(post + parent + comment + policy.md)"]
    E -->|allow| PUB2["Update status: published<br/>Append llm Decision"]
    E -->|remove| REM2["Update status: removed<br/>Append llm Decision"]
    E -->|review or LLM error| REV["Update status: review<br/>Append llm Decision"]
    REV --> F["Moderator Review Queue"]
    F -->|Moderator Allow / Remove| MOD["Update status & append moderator Decision"]
```

## Technologies Used

- **Backend:** Python, FastAPI, Uvicorn, Pydantic
- **Frontend:** Streamlit, Requests
- **Database:** SQLite, SQLAlchemy
- **First-Stage ML Inference:** ONNX Runtime (`onnxruntime`), Hugging Face Hub (`huggingface_hub`), Transformers tokenizer (`transformers`), NumPy (`numpy`)
- **Contextual LLM Moderation:** Google Gemini API (`google-genai`)
- **Testing:** `pytest`, `httpx`

## First-Stage Classifier & Credit

This project uses the pretrained third-party ONNX model:

- **Model:** [`navodPeiris/minilm-toxic-spam-classifier`](https://huggingface.co/navodPeiris/minilm-toxic-spam-classifier)

This model is **a third-party pretrained model used strictly for inference**, not a model trained by us. It is loaded once at FastAPI startup (`preload_classifier()` in `app/classifier.py`) and predicts three classes:

- `safe`
- `toxic`
- `spam`

Class-specific confidence thresholds configured in `app/config.py` (`CLASSIFIER_THRESHOLDS`):

| Predicted Class | Threshold | Action when `confidence >= threshold` | Action when `confidence < threshold` |
| --- | --- | --- | --- |
| `safe` | `0.965` | Auto-publish (`allow` -> `published`) | Route to Gemini (`review`) |
| `toxic` | `0.93` | Auto-remove (`remove` -> `removed`) | Route to Gemini (`review`) |
| `spam` | `0.80` | Auto-remove (`remove` -> `removed`) | Route to Gemini (`review`) |

## Gemini Moderation

When MiniLM is uncertain (or unavailable), comments are routed to Gemini (`app/llm.py`) using `policy.md` (`Policy Version: 1.1.0`). Gemini classifies comments into five categories:

- `safe`
- `spam`
- `harassment`
- `hate`
- `threat`

Unlike MiniLM, Gemini receives the original post, parent comment (if replying), and new comment together. This lets it distinguish friendly banter, movie quotes, or abuse reporting from genuine harassment or threats, and route ambiguous cases (`review`) to the Moderator Review Queue.

## Audit Logging

Every moderation event appends a new row to the `decisions` table (`app/models.py`) without overwriting previous entries:

- `stage`: `rules`, `classifier`, `llm`, or `moderator`
- `category`: rule category, MiniLM class (`safe`/`toxic`/`spam`/`classifier_error`), or Gemini category
- `action`: `allow`, `remove`, `review`, or `block`
- `reason`: human-readable explanation (including MiniLM confidence and threshold)
- `model`: Hugging Face model ID or Gemini model name
- `confidence`: MiniLM softmax confidence (stored for `classifier` decisions; `NULL` for Gemini)
- `policy_version`: version parsed from `policy.md`
- `latency_ms`: inference or API latency in milliseconds
- `created_at`: UTC timestamp

## Project Structure

```text
.
├── app/
│   ├── __init__.py
│   ├── classifier.py       # Singleton MiniLM ONNX loader & inference
│   ├── config.py           # DB URL, rule limits, MiniLM thresholds, demo reset toggle
│   ├── llm.py              # Contextual Gemini moderation client & Pydantic schema
│   ├── main.py             # FastAPI app, endpoints, pipeline, demo DB reset
│   ├── models.py           # SQLAlchemy models (User, Post, Comment, Decision)
│   └── rules.py            # Deterministic rate-limit, domain blocklist, duplicate checks
├── eval/
│   ├── examples.csv        # 10-row context-comparison smoke-test dataset
│   ├── review_examples.csv # Curated general-purpose ambiguous/context-dependent examples
│   ├── run_eval.py         # Context vs. no-context Gemini evaluation script
│   └── run_review_examples.py # Pipeline demo runner for review_examples.csv
├── tests/
│   └── test_moderation.py  # Pytest suite (mocked classifier & Gemini)
├── ui/
│   └── streamlit_app.py    # Streamlit feed, moderation source display, queue & DB reset
├── .env.example
├── .gitignore
├── policy.md               # Versioned Gemini moderation policy
├── pytest.ini
└── requirements.txt
```

## Setup and Execution

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
3. **Configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` and set:
   - `GEMINI_API_KEY` — required for Gemini contextual moderation
   - `GEMINI_MODEL` — optional (defaults to `gemini-3.5-flash-lite`)
   - `DATABASE_URL` — optional (defaults to `sqlite:///./moderation.db`)
   - `CLASSIFIER_MODEL_ID` — optional (defaults to `navodPeiris/minilm-toxic-spam-classifier`)
   - `ENABLE_DEMO_RESET` — optional (defaults to `true`; set to `false` to disable `/admin/reset-db`)
   - `API_TIMEOUT_SECONDS` — optional Streamlit HTTP timeout (defaults to `30`)

4. **Start the FastAPI backend:**
   ```powershell
   .venv\Scripts\uvicorn.exe app.main:app --reload
   ```
5. **Start the Streamlit UI** (in a second terminal):
   ```powershell
   .venv\Scripts\streamlit.exe run ui/streamlit_app.py
   ```
6. **Run the pytest suite** (offline, with mocked MiniLM and Gemini):
   ```powershell
   .venv\Scripts\python.exe -m pytest -v
   ```
7. **Run evaluation / demo scripts** (requires network & valid `GEMINI_API_KEY`):
   ```powershell
   .venv\Scripts\python.exe eval/run_eval.py
   .venv\Scripts\python.exe eval/run_review_examples.py
   ```

## Limitations

- **MiniLM has no conversation context:** It evaluates only the newly submitted comment string, so sarcasm, banter, or quoted abuse may require Gemini or human review.
- **MiniLM has only three classes:** `safe`, `toxic`, and `spam` do not independently distinguish `harassment`, `hate`, or `threat`. A comment without obvious toxic phrasing that MiniLM scores as `safe >= 0.965` will be auto-published without reaching Gemini.
- **Experimental thresholds:** `CLASSIFIER_THRESHOLDS` (`safe: 0.965`, `toxic: 0.93`, `spam: 0.80`) are experimental demo settings, not universally optimal values.
- **Gemini API dependency:** Contextual moderation requires network access and a valid `GEMINI_API_KEY`; failures safely fall back to `review` rather than auto-publishing.
- **Demo-oriented architecture:** Uses a demo user selector (no authentication), in-process FastAPI `BackgroundTasks` (not a persistent queue), and single-file SQLite.
