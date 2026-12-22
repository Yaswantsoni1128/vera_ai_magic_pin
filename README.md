# Vera Prime — magicpin AI Challenge Submission

**Live Deployment URL:** `https://vera-ai-magic-pin.onrender.com`

---

## 1. Architecture & Approach

Vera Prime implements the **4-Context Composition Framework** (`CategoryContext`, `MerchantContext`, `TriggerContext`, `CustomerContext`) across three focused modules:

* **4-Context Orchestration Engine (`composer.py`)**:
  * **Trigger-Specific Playbooks**: Routes each `trigger.kind` (`research_digest`, `recall_due`, `supply_alert`, `ipl_match_today`, `perf_dip`, `seasonal_perf_dip`, `customer_lapsed_soft`, `customer_lapsed_hard`, `curious_ask_due`, etc.) through specialized prompt instructions anchored on category voice rules, peer benchmarks, seasonal beats, and merchant metrics.
  * **Zero-Fabrication & Guardrail Layer**: Forces `temperature=0.0` structured JSON output grounded strictly in pushed context fields, strips all URLs (`-3` rubric penalty prevention), filters category `vocab_taboo` terms, prevents verbatim message repetition across turns (`-2` rubric penalty prevention), and provides deterministic fallback templates if external API rate limits occur.
* **Stateful FastAPI Server (`bot.py`)**:
  * Exposes all required endpoints (`/v1/healthz`, `/v1/metadata`, `/v1/context` with strict version idempotency, `/v1/tick`, `/v1/reply`, and `/v1/teardown`).
  * Prioritizes triggers by urgency, enforces `suppression_key` deduplication, caps proactive outreach at 1 message per merchant per tick (max 20 per tick), and validates customer `reminder_opt_in` before composing.
* **Deterministic Multi-Turn State Machine (`bot.py` & `conversation_handlers.py`)**:
  * **Auto-Reply Escalation**: Detects WhatsApp Business canned auto-replies via regex + repeat detection; sends 1 concise owner prompt on strike 1, backs off `wait: 86400` on strike 2, and cleanly exits (`end`) on strike 3+.
  * **Immediate Intent Transition**: Detects explicit commitment (`"let's do it"`, `"yes"`, `"confirm"`, `"what's next"`) and switches immediately from qualifying to action execution.
  * **Graceful Opt-Out & Off-Topic Guard**: Exits immediately (`action: "end"`) on hostile/stop replies and politely redirects out-of-scope queries back to the active business context.

---

## 2. Tradeoffs & Additional Context

* **Tradeoffs Made**:
  * Used `gemini-2.5-flash` via direct REST calls with `asyncio.to_thread` and deterministic fallback composition so `/v1/tick` and `/v1/reply` stay well within timeout budgets with zero SDK version issues.
  * Prioritized restraint over spam by suppressing duplicate `suppression_key` triggers and enforcing a strict 1-action-per-merchant-per-tick cap.
* **Additional Context That Would Help Most**:
  * Real-time merchant appointment/table slot availability and SKU stock levels to avoid proposing unavailable booking windows or out-of-stock items.
  * Historical per-merchant offer conversion rates (`Service @ ₹Price` vs. free add-ons) to rank catalog offers quantitatively.

---

## 3. Step-by-Step Setup & Verification Guide

### Step 1: Install Dependencies
```powershell
pip install -r requirements.txt
```

### Step 2: Configure Your Gemini API Key (.env)
Create a `.env` file in the project root with your Google AI Studio key (`AIzaSy...`):

```env
GEMINI_API_KEY=AIzaSyYOUR_REAL_KEY_HERE
GEMINI_MODEL=gemini-2.5-flash
```
*(In PowerShell, also run `$env:GEMINI_API_KEY = "AIzaSyYOUR_REAL_KEY_HERE"` if an older session environment variable is cached.)*

### Step 3: Expand the Dataset & Generate submission.jsonl
Generate the 30 canonical test-pair outputs (T01–T30):

```powershell
python dataset/generate_dataset.py --seed-dir ./dataset --out ./dataset/expanded
python bot.py generate-submission ./dataset/expanded
```

### Step 4: Run the Local Bot Server
Start the FastAPI server on port 8088:

```powershell
python bot.py
```

### Step 5: Run the LLM Judge Simulator
In a second terminal (with `BOT_URL = "http://localhost:8088"` and `TEST_SCENARIO = "phase2_short"` or `"all"` in `judge_simulator.py`):

```powershell
python judge_simulator.py
```
*(Tip: Call `POST http://localhost:8088/v1/teardown` between repeated runs to reset in-memory versions and suppression keys.)*

### Step 6: Verify Live Render Deployment
Set `GEMINI_API_KEY` and `GEMINI_MODEL=gemini-2.5-flash` in Render Dashboard → Environment.

Wake and verify the live service:

```powershell
Invoke-RestMethod -Uri https://vera-ai-magic-pin.onrender.com/v1/healthz
Invoke-RestMethod -Uri https://vera-ai-magic-pin.onrender.com/v1/metadata
```
Submit the base root URL `https://vera-ai-magic-pin.onrender.com` (without `/v1/healthz`) on the magicpin portal.
