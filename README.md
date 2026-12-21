# Vera Prime — magicpin AI Challenge Submission

## Architecture & Approach
Vera Prime implements the **4-Context Composition Framework** (`CategoryContext`, `MerchantContext`, `TriggerContext`, `CustomerContext`) split across a modular orchestration engine (`composer.py`), stateful FastAPI server (`bot.py`), and multi-turn tiebreaker module (`conversation_handlers.py`).

1. **Trigger-Specific Playbook Routing (`composer.py`)**: Dispatches tailored prompt instructions by `trigger.kind` (e.g., source-cited peer-clinical framing for `research_digest`, slot-choice Hinglish outreach for `recall_due`, contrarian Saturday-vs-weeknight cover guidance for `ipl_match_today`, and zero-shame winback for `customer_lapsed_hard`).
2. **Strict Anti-Hallucination & Guardrail Layer**: Forces `temperature=0.0` JSON output grounded strictly in pushed context fields, strips any URLs (`-3` penalty prevention), removes category `vocab_taboo` terms, enforces non-empty bodies, and checks `sent_bodies` per conversation to prevent verbatim repetition (`-2` penalty prevention).
3. **Deterministic Multi-Turn State Machine (`bot.py` & `conversation_handlers.py`)**:
   - **Auto-Reply Escalation**: Detects WhatsApp Business canned auto-replies via pattern + repeat matching; leaves 1 concise owner prompt on turn 1, backs off `wait: 86400` on turn 2, and cleanly exits (`end`) on turn 3+.
   - **Immediate Intent Transition**: Detects explicit commitment (`"let's do it"`, `"yes"`, `"confirm"`, `"what's next"`) and switches immediately from qualifying to action execution.
   - **Graceful Opt-Out & Off-Topic Guard**: Exits immediately on hostile/stop replies and politely redirects out-of-scope requests (e.g., GST filing) back to the active business trigger.

## Tradeoffs Made
- **Latency vs. Depth**: Used `gemini-2.5-flash` with `asyncio.to_thread` and deterministic fallback composition so `/v1/tick` and `/v1/reply` stay well under the 10–30s timeout budget even on free-tier rate limits.
- **Restraint Over Spam**: Deduplicates by `suppression_key`, enforces trigger `expires_at`, caps at 1 proactive send per merchant per tick, and skips customers without `reminder_opt_in`.

## Additional Context That Would Help Most
- Real-time merchant appointment/table slot availability and inventory stock levels to avoid proposing unavailable slots or out-of-stock items.
- Per-merchant historical conversion rates by offer type (`Service @ ₹Price` vs free add-ons) to rank catalog recommendations quantitatively.

## Quick Start
```bash
pip install -r requirements.txt
cp .env.example .env   # Add your GEMINI_API_KEY

# 1. Expand dataset & generate 30-pair submission.jsonl
python dataset/generate_dataset.py --seed-dir ./dataset --out ./dataset/expanded
python bot.py generate-submission ./dataset/expanded

# 2. Run HTTP server & test with judge_simulator.py
python bot.py
```
