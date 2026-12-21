from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from composer import (
    compose_reply_llm,
    is_auto_reply,
    is_hostile_or_stop,
)


@dataclass
class ConversationState:
    conversation_id: str
    merchant: Optional[dict] = None
    category: Optional[dict] = None
    customer: Optional[dict] = None
    turns: List[Dict[str, Any]] = field(default_factory=list)
    auto_reply_count: int = 0
    closed: bool = False
    sent_bodies: set = field(default_factory=set)


def respond(state: ConversationState, merchant_message: str) -> dict:
    """
    Multi-turn conversation handler tiebreaker interface (challenge-brief.md §7.4).
    Given ConversationState + latest merchant_message, returns {action, body?, cta?, wait_seconds?, rationale}.
    """
    prev_inbound = [t["message"] for t in state.turns if t.get("from") != "bot"]
    state.turns.append({"from": "merchant", "message": merchant_message})

    if is_hostile_or_stop(merchant_message):
        state.closed = True
        return {
            "action": "end",
            "rationale": "Merchant requested stop / expressed dissatisfaction; exiting gracefully.",
        }

    if is_auto_reply(merchant_message, prev_inbound):
        state.auto_reply_count += 1
        if state.auto_reply_count == 1:
            msg = "Looks like an automated reply — whenever the owner/manager checks this, just reply YES and I'll share the details."
            state.turns.append({"from": "bot", "message": msg})
            state.sent_bodies.add(msg)
            return {
                "action": "send",
                "body": msg,
                "cta": "binary_yes_no",
                "rationale": "Detected canned auto-reply; sent one concise prompt for owner.",
            }
        elif state.auto_reply_count == 2:
            return {
                "action": "wait",
                "wait_seconds": 86400,
                "rationale": "Repeated auto-reply (2x); backing off 24h.",
            }
        else:
            state.closed = True
            return {
                "action": "end",
                "rationale": "Auto-reply 3+ times with zero human engagement; closing conversation.",
            }

    conv_dict = {
        "turns": state.turns,
        "sent_bodies": state.sent_bodies,
    }
    res = compose_reply_llm(
        conv_dict, state.merchant, state.category, state.customer, merchant_message
    )
    if res.get("action") == "send" and res.get("body"):
        state.turns.append({"from": "bot", "message": res["body"]})
        state.sent_bodies.add(res["body"])
    return res
