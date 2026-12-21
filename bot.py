import os
import sys
import json
import time
import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, List, Dict, Tuple

from fastapi import FastAPI
from pydantic import BaseModel

from composer import (
    MODEL_NAME,
    compose,
    compose_reply_llm,
    is_auto_reply,
    is_hostile_or_stop,
)

# =============================================================================
# METADATA & APP INITIALIZATION
# =============================================================================

TEAM_META = {
    "team_name": "Vera Prime",
    "team_members": ["Candidate"],
    "model": MODEL_NAME,
    "approach": "4-context structured prompt router + deterministic auto-reply/intent state machine + post-LLM guardrail validator",
    "contact_email": "candidate@example.com",
    "version": "1.0.0",
    "submitted_at": "2026-04-26T08:00:00Z",
}

app = FastAPI(title="Vera Merchant & Customer AI Assistant")
START_TIME = time.time()

# In-memory state stores (wiped cleanly on /v1/teardown)
contexts: Dict[Tuple[str, str], Dict[str, Any]] = {}
conversations: Dict[str, Dict[str, Any]] = {}
suppressed_keys: Dict[str, str] = {}
merchant_auto_replies: Dict[str, int] = {}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# =============================================================================
# REQUIRED ENDPOINTS (challenge-testing-brief.md §2)
# =============================================================================


@app.get("/v1/healthz")
async def healthz():
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for scope, _ in contexts.keys():
        counts[scope] = counts.get(scope, 0) + 1
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": counts,
    }


@app.get("/v1/metadata")
async def metadata():
    return TEAM_META


class ContextPush(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: Dict[str, Any]
    delivered_at: str


@app.post("/v1/context")
async def push_context(req: ContextPush):
    if req.scope not in {"category", "merchant", "customer", "trigger"}:
        return {"accepted": False, "reason": "invalid_scope", "details": req.scope}

    key = (req.scope, req.context_id)
    existing = contexts.get(key)
    if existing and existing["version"] >= req.version:
        return {
            "accepted": False,
            "reason": "stale_version",
            "current_version": existing["version"],
        }

    contexts[key] = {"version": req.version, "payload": req.payload}
    return {
        "accepted": True,
        "ack_id": f"ack_{req.context_id}_v{req.version}",
        "stored_at": utc_now_iso(),
    }


class TickRequest(BaseModel):
    now: str
    available_triggers: List[str] = []


@app.post("/v1/tick")
async def tick(req: TickRequest):
    actions = []
    seen_merchants_this_tick = set()

    # Prioritize highest-urgency triggers first
    trigger_objs = []
    for tid in req.available_triggers:
        trg = contexts.get(("trigger", tid), {}).get("payload")
        if trg:
            trigger_objs.append((tid, trg))
    trigger_objs.sort(key=lambda x: x[1].get("urgency", 1), reverse=True)

    for tid, trg in trigger_objs:
        if len(actions) >= 20:  # Max 20 actions per tick per §5
            break

        supp_key = trg.get("suppression_key") or f"{trg.get('kind')}:{trg.get('merchant_id')}"
        if supp_key in suppressed_keys:
            continue

        merchant_id = trg.get("merchant_id")
        if not merchant_id or merchant_id in seen_merchants_this_tick:
            continue

        merchant = contexts.get(("merchant", merchant_id), {}).get("payload")
        if not merchant:
            continue

        category = contexts.get(("category", merchant.get("category_slug", "")), {}).get("payload") or {}

        customer_id = trg.get("customer_id")
        customer = contexts.get(("customer", customer_id), {}).get("payload") if customer_id else None
        if customer:
            prefs = customer.get("preferences", {})
            ident = customer.get("identity", {})
            if prefs.get("reminder_opt_in") is False or not ident.get("phone_redacted"):
                continue

        composed = await asyncio.to_thread(compose, category, merchant, trg, customer)

        conv_id = f"conv_{merchant_id}_{tid}"
        if conv_id in conversations:
            continue

        suppressed_keys[supp_key] = req.now
        seen_merchants_this_tick.add(merchant_id)

        conversations[conv_id] = {
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "trigger_id": tid,
            "turns": [{"from": "bot", "message": composed["body"], "ts": req.now}],
            "auto_reply_count": 0,
            "closed": False,
            "sent_bodies": {composed["body"]},
        }

        actions.append(
            {
                "conversation_id": conv_id,
                "merchant_id": merchant_id,
                "customer_id": customer_id,
                "send_as": composed["send_as"],
                "trigger_id": tid,
                "template_name": composed["template_name"],
                "template_params": composed["template_params"],
                "body": composed["body"],
                "cta": composed["cta"],
                "suppression_key": composed["suppression_key"],
                "rationale": composed["rationale"],
            }
        )

    return {"actions": actions}


class ReplyRequest(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str
    turn_number: int


@app.post("/v1/reply")
async def reply(req: ReplyRequest):
    conv = conversations.setdefault(
        req.conversation_id,
        {
            "merchant_id": req.merchant_id,
            "customer_id": req.customer_id,
            "trigger_id": None,
            "turns": [],
            "auto_reply_count": 0,
            "closed": False,
            "sent_bodies": set(),
        },
    )

    prev_inbound = [t["message"] for t in conv["turns"] if t["from"] != "bot"]
    conv["turns"].append({"from": req.from_role, "message": req.message, "ts": req.received_at})

    # 1. Hostile / Opt-out -> Immediate graceful end
    if is_hostile_or_stop(req.message):
        conv["closed"] = True
        return {
            "action": "end",
            "rationale": "Merchant/customer explicitly signaled stop/not interested; exiting gracefully.",
        }

    # 2. Auto-reply escalation: 1st -> flag owner, 2nd -> wait 24h, 3rd+ -> end
    if is_auto_reply(req.message, prev_inbound):
        conv["auto_reply_count"] += 1
        mid_key = req.merchant_id or conv.get("merchant_id") or req.conversation_id
        merchant_auto_replies[mid_key] = merchant_auto_replies.get(mid_key, 0) + 1
        count = max(conv["auto_reply_count"], merchant_auto_replies[mid_key])
        if count == 1:
            msg = "Looks like an automated reply — whenever the owner/manager checks this, just reply YES and I'll share the details."
            conv["turns"].append({"from": "bot", "message": msg, "ts": utc_now_iso()})
            conv["sent_bodies"].add(msg)
            return {
                "action": "send",
                "body": msg,
                "cta": "binary_yes_no",
                "rationale": "Detected canned auto-reply on turn 1; left one concise prompt for the owner.",
            }
        elif count == 2:
            return {
                "action": "wait",
                "wait_seconds": 86400,
                "rationale": "Same auto-reply received twice; backing off 24h to avoid burning turns.",
            }
        else:
            conv["closed"] = True
            return {
                "action": "end",
                "rationale": "Auto-reply repeated 3+ times with zero human engagement; closing conversation.",
            }

    # 3. Normal human reply -> LLM response with intent-transition & off-topic guardrails
    mid = req.merchant_id or conv.get("merchant_id")
    cid = req.customer_id or conv.get("customer_id")
    merchant = contexts.get(("merchant", mid), {}).get("payload") if mid else None
    category = (
        contexts.get(("category", merchant.get("category_slug", "")), {}).get("payload")
        if merchant
        else None
    )
    customer = contexts.get(("customer", cid), {}).get("payload") if cid else None

    result = await asyncio.to_thread(
        compose_reply_llm, conv, merchant, category, customer, req.message
    )
    if result.get("action") == "send" and result.get("body"):
        conv["turns"].append({"from": "bot", "message": result["body"], "ts": utc_now_iso()})
        conv["sent_bodies"].add(result["body"])
    return result


@app.post("/v1/teardown")
async def teardown():
    contexts.clear()
    conversations.clear()
    suppressed_keys.clear()
    merchant_auto_replies.clear()
    return {"status": "wiped"}


# =============================================================================
# CLI BATCH RUNNER: Generates submission.jsonl for the 30 canonical test_pairs
# =============================================================================


def generate_submission_jsonl(expanded_dir: str = "./dataset/expanded", out_file: str = "submission.jsonl"):
    base = Path(expanded_dir)
    test_pairs_path = base / "test_pairs.json"
    if not test_pairs_path.exists():
        print(f"ERROR: {test_pairs_path} not found. Run: python dataset/generate_dataset.py --seed-dir ./dataset --out ./dataset/expanded")
        return

    pairs = json.loads(test_pairs_path.read_text(encoding="utf-8"))["pairs"]
    lines = []
    for p in pairs:
        tid = p["trigger_id"]
        mid = p["merchant_id"]
        cid = p.get("customer_id")

        trigger = json.loads((base / "triggers" / f"{tid}.json").read_text(encoding="utf-8"))
        merchant = json.loads((base / "merchants" / f"{mid}.json").read_text(encoding="utf-8"))
        category = json.loads((base / "categories" / f"{merchant['category_slug']}.json").read_text(encoding="utf-8"))
        customer = json.loads((base / "customers" / f"{cid}.json").read_text(encoding="utf-8")) if cid else None

        res = compose(category, merchant, trigger, customer)
        record = {
            "test_id": p["test_id"],
            "body": res["body"],
            "cta": res["cta"],
            "send_as": res["send_as"],
            "suppression_key": res["suppression_key"],
            "rationale": res["rationale"],
        }
        lines.append(json.dumps(record, ensure_ascii=False))
        print(f"[{p['test_id']}] {mid} | {trigger['kind']} -> OK")

    Path(out_file).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Successfully wrote {len(lines)} lines to {out_file}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "generate-submission":
        exp_dir = sys.argv[2] if len(sys.argv) > 2 else "./dataset/expanded"
        generate_submission_jsonl(exp_dir, "submission.jsonl")
    else:
        import uvicorn
        uvicorn.run("bot:app", host="0.0.0.0", port=int(os.environ.get("PORT", 8088)), reload=False)
