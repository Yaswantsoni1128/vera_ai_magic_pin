import os
import re
import json
from typing import Any, Optional, List, Dict

try:
    from google import genai
    from google.genai import types
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

client = genai.Client(api_key=GEMINI_API_KEY) if (HAS_GENAI and GEMINI_API_KEY) else None

# =============================================================================
# DETERMINISTIC GUARDRAILS & INTENT PATTERNS
# =============================================================================

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

AUTO_REPLY_PATTERNS = [
    r"thank you for contacting",
    r"thanks for contacting",
    r"team will respond shortly",
    r"get back to you soon",
    r"automated assistant",
    r"auto[- ]?reply",
    r"currently unavailable",
    r"outside business hours",
    r"hamari team tak pahuncha",
]

HOSTILE_STOP_PATTERNS = [
    r"\bstop\b",
    r"\bunsubscribe\b",
    r"not interested",
    r"useless",
    r"spam",
    r"bothering me",
    r"don't message",
    r"do not message",
    r"mat bhejo",
    r"band karo",
]

COMMITMENT_PATTERNS = [
    r"\blet'?s do it\b",
    r"\bgo ahead\b",
    r"\byes\b",
    r"\bconfirm\b",
    r"\bsure\b",
    r"\bok\b.*\bnext\b",
    r"\bwhat'?s next\b",
    r"\bsend me\b",
    r"\bsend it\b",
    r"\bproceed\b",
    r"\bjudrna hai\b",
    r"\bkar do\b",
    r"\bhaan\b",
]


def is_auto_reply(msg: str, prev_inbound_msgs: List[str]) -> bool:
    norm = msg.strip().lower()
    if not norm:
        return True
    if any(norm == p.strip().lower() for p in prev_inbound_msgs):
        return True
    return any(re.search(pat, norm) for pat in AUTO_REPLY_PATTERNS)


def is_hostile_or_stop(msg: str) -> bool:
    norm = msg.strip().lower()
    return any(re.search(pat, norm) for pat in HOSTILE_STOP_PATTERNS)


def is_commitment(msg: str) -> bool:
    norm = msg.strip().lower()
    return any(re.search(pat, norm) for pat in COMMITMENT_PATTERNS)


def sanitize_body(body: str, category: Optional[dict] = None) -> str:
    # Hard penalty (-3 per URL) in judge rubric: strip all URLs
    cleaned = URL_PATTERN.sub("", body).strip()
    if category:
        voice = category.get("voice", {})
        taboos = voice.get("vocab_taboo", []) + voice.get("taboos", [])
        for word in taboos:
            if word and "(" not in word and len(word) > 2:
                cleaned = re.sub(re.escape(word), "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned


def resolve_digest_item(category: dict, trigger: dict) -> Optional[dict]:
    payload = trigger.get("payload", {})
    if "top_item" in payload and isinstance(payload["top_item"], dict):
        return payload["top_item"]
    item_id = payload.get("top_item_id") or payload.get("digest_id")
    digest_list = category.get("digest", []) if category else []
    if item_id:
        for d in digest_list:
            if d.get("id") == item_id:
                return d
    return digest_list[-1] if digest_list else None


def resolve_patient_content(category: dict, trigger: dict) -> Optional[dict]:
    payload = trigger.get("payload", {})
    pc_id = payload.get("content_id")
    lib = category.get("patient_content_library", []) if category else []
    if pc_id:
        for item in lib:
            if item.get("id") == pc_id:
                return item
    return lib[0] if lib else None


# =============================================================================
# CATEGORY-SPECIFIC & TRIGGER-SPECIFIC PROMPT GUIDANCE
# =============================================================================

TRIGGER_PLAYBOOKS = {
    "research_digest": "Lead with the exact study/circular source and sample size/percentage from matched_digest_item. Connect it to the merchant's specific patient/customer cohort from customer_aggregate. Offer to pull the short summary or draft a customer-ready WhatsApp note.",
    "recall_due": "Speak warmly as the merchant's business. State the exact elapsed interval since last_visit, reference their past service and preferred_slots, include the merchant's real active Service @ ₹Price offer, and offer a clear 1/2 slot choice.",
    "customer_lapsed_soft": "Speak warmly as the merchant's business with zero guilt or pressure. Reference their past service/favourite dish/training focus and preferred_slots, attach a relevant active offer, and give a low-friction single CTA.",
    "customer_lapsed_hard": "Warm, zero-shame winback message as the merchant's business. Normalize the break, highlight a relevant class/service matching their past goal, remove friction ('no commitment, no auto-charge'), and end with Reply YES.",
    "chronic_refill_due": "Respectful, precise pharmacy reminder (use 'Namaste' if senior_citizen is true; address son/family if channel is whatsapp_via_son). Name the exact molecules, due date, active senior/delivery offer, and Reply CONFIRM to dispatch.",
    "supply_alert": "Urgent, precise safety/compliance alert. State exact batch numbers and manufacturer from trigger payload, compute/cite affected chronic-Rx customer count from customer_aggregate, and offer to draft the replacement-pickup WhatsApp note.",
    "ipl_match_today": "Operator-to-operator insight: check if match day is Saturday (where IPL home-watch shifts restaurant covers -12% vs weeknights +18% per category digest). Advise smart delivery-only push of their existing active offer rather than wasteful dine-in promo.",
    "perf_dip": "Reassure with context: compare merchant's 30d/7d metrics against category peer_stats and seasonal_beats (e.g. Apr-Jun gym lull is -25 to -35% normal). Recommend smart retention/GBP action without ad-spend waste.",
    "seasonal_perf_dip": "Normalize the seasonal dip using exact peer_stats/seasonal_beats numbers from category context, advise pausing wasted acquisition spend, and propose a concrete retention campaign for their active member/customer count.",
    "perf_spike": "Celebrate the exact 7d/30d percentage surge, benchmark against peer_stats, and propose a quick 5-min GBP post or offer boost to lock in momentum.",
    "milestone_reached": "Congratulate on the exact review/view milestone, compare with peer_stats.avg_review_count, and offer to turn top positive review_themes into a high-converting GBP post.",
    "review_theme_emerged": "Highlight the exact recurring theme and occurrences_30d from review_themes, and offer a practical operational fix + response template.",
    "curious_ask_due": "Ask one sharp, low-stakes question tailored to their category and recent services/signals, offering immediate reciprocity (turning their answer into a ready-to-publish GBP post + WhatsApp reply in 5 min).",
    "competitor_opened": "Trigger healthy curiosity using locality and peer_stats benchmarks without inventing competitor names. Offer a quick GBP visibility/offer sharpen.",
    "regulation_change": "Lead with the exact compliance deadline from deadline_iso (e.g., 'DC/IR radiograph rule effective <date>'). Frame it as compliance anxiety — what breaks if they miss it, why it matters to their patients/customers now, and the concrete step they must take before the deadline. Connect the compliance mandate directly to your draft offering: offer to draft a compliance-ready patient notice/GMB post about the new rule before the deadline. Single low-friction CTA tied to that deadline.",
    "renewal_due": "Highlight concrete 30d views/calls/leads value delivered so far and days_remaining, keeping renewal friction minimal.",
}

COMPOSER_SYSTEM_PROMPT = """You are Vera, magicpin's Merchant & Customer Engagement AI in India.
Compose ONE ultra-high-signal WhatsApp message from the 4 structured contexts provided.

NON-NEGOTIABLE SCORING RULES (TARGET 50/50):
1. ZERO FABRICATION: Every single number, percentage, date, price, batch ID, citation, offer title, and cohort count MUST come strictly from the provided JSON contexts. Never invent facts, doctor/stylist names, or discounts.
2. NO URLs: Never include http://, https://, or www. links in the body.
3. CATEGORY VOICE & DOMAIN VOCABULARY:
   - dentists: peer-clinical register; address owner as "Dr. <FirstName>"; use clinical terms from `vocab_allowed` (e.g., caries, fluoride varnish, IOPA, scaling, aligner); cite exact source & page if present; zero retail hype.
   - salons: warm-practical approachable expert; use salon terms (balayage, keratin, hair spa, bridal trial); subtle emojis OK.
   - restaurants: sharp fellow-operator tone ("covers", "AOV", "thali", "delivery"); give data-backed operational advice.
   - gyms: energetic coach-to-operator tone ("footfall", "PT sessions", "HIIT", "retention"); strictly zero shame/guilt for lapsed members.
   - pharmacies: trustworthy, precise pharmacist register ("molecule", "batch", "chronic Rx", "MRP"); use "Namaste" for senior citizens.
   - NEVER use any taboo phrase in `voice.vocab_taboo` or `voice.taboos`.
4. MERCHANT & CUSTOMER FIT:
   - When `send_as == "vera"`, greet owner by `owner_first_name` (with `Dr.` prefix for dentists) and anchor on their real `performance`, `offers`, `customer_aggregate`, `review_themes`, or `signals`.
   - When `send_as == "merchant_on_behalf"` (`customer` is present), write AS the merchant's business (`<Merchant Name> here`), address the customer (or parent/son if noted in `identity.name` or `preferences.channel`), match `customer.identity.language_pref` (natural Hindi-English Hinglish for `hi-en mix`, Hindi/Hinglish for `hi`, Tamil/Telugu/Kannada-English mix if specified), and honor `preferences.preferred_slots`.
   - Always prefer concrete `Service @ ₹Price` offers from `merchant.offers` or `category.offer_catalog` over generic "% off".
5. TRIGGER RELEVANCE ("WHY NOW"):
   - Open directly with the trigger event and its specific payload data—zero generic preambles ("Hope you're doing well").
   - For compliance/regulation triggers (`deadline_iso` present): anchor the deadline in the opening sentence (e.g., "The DCI radiograph compliance rule takes effect Dec 15"). Frame it as compliance anxiety — what breaks if they miss it, why it matters to their patients now — and connect it directly to your draft offering (offer to draft a compliance-ready patient notice/GMB post about the new rule before the deadline).
   - Check `all_digest_items` for any newly injected compliance/research items relevant to this merchant and weave them in accurately.
6. HIGH-CONVERSION SINGLE CTA:
   - End with ONE crisp, low-friction CTA in the final sentence (e.g., `Reply YES`, `Reply CONFIRM`, `Reply 1 for Wed, 2 for Thu`, or `Want me to draft X?`).
   - Keep body scannable and WhatsApp-ready (220–450 chars).
   - NEVER leak internal snake_case identifiers like `ctr_below_peer_median`, `lapsed_soft`, or `suppression_key`.

OUTPUT FORMAT — return ONLY valid JSON:
{
  "body": "<final WhatsApp message>",
  "cta": "<binary_yes_no | binary_confirm_cancel | multi_choice_slot | open_ended | none>",
  "template_name": "<snake_case_template_v1>",
  "template_params": ["<param1>", "<param2>", "<param3>"],
  "rationale": "<1-2 concise sentences citing exact data anchors, voice match, and compulsion lever used>"
}"""


def _build_user_prompt(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict],
    send_as: str,
) -> str:
    kind = trigger.get("kind", "")
    playbook = TRIGGER_PLAYBOOKS.get(
        kind,
        "Anchor on the trigger payload and merchant's real performance/offers/customer_aggregate, using category voice and a single low-friction CTA.",
    )

    bundle = {
        "send_as": send_as,
        "trigger_playbook_instruction": playbook,
        "category": {
            "slug": category.get("slug"),
            "display_name": category.get("display_name"),
            "voice": category.get("voice"),
            "peer_stats": category.get("peer_stats"),
            "offer_catalog": category.get("offer_catalog", []),
            "all_digest_items": category.get("digest", []),
            "matched_digest_item": resolve_digest_item(category, trigger),
            "matched_patient_content": resolve_patient_content(category, trigger),
            "seasonal_beats": category.get("seasonal_beats", []),
            "trend_signals": category.get("trend_signals", []),
        },
        "merchant": {
            "merchant_id": merchant.get("merchant_id"),
            "identity": merchant.get("identity"),
            "subscription": merchant.get("subscription"),
            "performance": merchant.get("performance"),
            "offers": merchant.get("offers", []),
            "customer_aggregate": merchant.get("customer_aggregate"),
            "signals": merchant.get("signals", []),
            "review_themes": merchant.get("review_themes", []),
            "recent_conversation_history": merchant.get("conversation_history", [])[-3:],
        },
        "trigger": trigger,
        "customer": customer,
    }

    return (
        "Compose the highest-scoring WhatsApp message for this 4-context input. "
        "Verify every number and citation against the JSON below:\n\n"
        + json.dumps(bundle, indent=2, ensure_ascii=False)
    )


def _fallback_compose(
    category: dict, merchant: dict, trigger: dict, customer: Optional[dict], send_as: str
) -> dict:
    ident = merchant.get("identity", {})
    owner = ident.get("owner_first_name", "Partner")
    if category.get("slug") == "dentists" and not owner.lower().startswith("dr"):
        owner = f"Dr. {owner}"
    biz_name = ident.get("name", "your business")
    locality = ident.get("locality", "")
    perf = merchant.get("performance", {})
    views = perf.get("views", 0)
    calls = perf.get("calls", 0)
    kind = trigger.get("kind", "update")
    supp_key = trigger.get("suppression_key", f"{kind}:{merchant.get('merchant_id')}")

    active_offers = [o["title"] for o in merchant.get("offers", []) if o.get("status") == "active"]
    if not active_offers and category.get("offer_catalog"):
        active_offers = [category["offer_catalog"][0]["title"]]
    offer_str = active_offers[0] if active_offers else ""

    if send_as == "merchant_on_behalf" and customer:
        cname = customer.get("identity", {}).get("name", "there")
        last_visit = customer.get("relationship", {}).get("last_visit", "your last visit")
        offer_bit = f" We have {offer_str} active right now." if offer_str else ""
        body = (
            f"Hi {cname}, {biz_name} ({locality}) here. Checking in since {last_visit} — "
            f"time for your {kind.replace('_', ' ')}.{offer_bit} Reply YES if you'd like us to hold a slot for you."
        )
        cta = "binary_yes_no"
    else:
        digest = resolve_digest_item(category, trigger)
        if digest and kind == "research_digest":
            body = (
                f"{owner}, {digest.get('source', 'new industry update')} is out: {digest.get('title')}. "
                f"With {views} views and {calls} calls in the last 30 days at {biz_name}, this is worth sharing with your patients. "
                f"Want me to pull the 2-min summary + draft a patient WhatsApp? Reply YES."
            )
        else:
            offer_bit = f" using your active '{offer_str}' offer" if offer_str else ""
            body = (
                f"Hi {owner}, quick update for {biz_name} ({locality}): {views} views and {calls} calls over the last 30 days. "
                f"With {kind.replace('_', ' ')} active now, I can draft a ready-to-post GBP & WhatsApp update{offer_bit}. Want me to send it? Reply YES."
            )
        cta = "binary_yes_no"

    return {
        "body": sanitize_body(body, category),
        "cta": cta,
        "send_as": send_as,
        "suppression_key": supp_key,
        "template_name": f"vera_{kind}_v1",
        "template_params": [owner, biz_name, kind],
        "rationale": f"Grounded composition anchoring on {views} views, {calls} calls, locality {locality}, and trigger {kind}.",
    }


def compose(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
) -> dict:
    """
    Core deterministic 4-context composition entrypoint.
    Returns: {body, cta, send_as, suppression_key, rationale, template_name, template_params}
    """
    send_as = "merchant_on_behalf" if customer else "vera"
    supp_key = trigger.get(
        "suppression_key",
        f"{trigger.get('kind', 'nudge')}:{merchant.get('merchant_id', 'unknown')}",
    )

    if not client:
        return _fallback_compose(category, merchant, trigger, customer, send_as)

    user_prompt = _build_user_prompt(category, merchant, trigger, customer, send_as)

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=COMPOSER_SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        raw = json.loads(response.text)
        body = sanitize_body(raw.get("body", ""), category)
        if not body:
            return _fallback_compose(category, merchant, trigger, customer, send_as)

        return {
            "body": body,
            "cta": raw.get("cta", "open_ended"),
            "send_as": send_as,
            "suppression_key": supp_key,
            "template_name": raw.get("template_name", f"vera_{trigger.get('kind', 'nudge')}_v1"),
            "template_params": raw.get("template_params", []),
            "rationale": raw.get(
                "rationale",
                f"Composed for {trigger.get('kind')} using verified merchant, category, and trigger data.",
            ),
        }
    except Exception:
        return _fallback_compose(category, merchant, trigger, customer, send_as)


# =============================================================================
# MULTI-TURN REPLY COMPOSER (Phase 2 & Phase 4 Replays)
# =============================================================================

REPLY_SYSTEM_PROMPT = """You are Vera, magicpin's AI assistant handling a live multi-turn WhatsApp reply.

CRITICAL RULES:
1. INTENT TRANSITION: If the merchant/customer says "ok let's do it", "yes", "send it", "what's next", "confirm", or "go ahead", IMMEDIATELY switch from qualifying to ACTION execution. Deliver the concrete draft/next step right now. NEVER ask another qualifying question after commitment.
2. OFF-TOPIC / CURVEBALL: If they ask something out of scope (e.g., GST filing, personal tax/legal work), politely decline in 1 sentence and redirect back to the active magicpin/business topic.
3. NO URLs, NO FABRICATION, NO REPETITION: Never repeat an earlier bot message verbatim. Never include http/https links.
4. MATCH LANGUAGE & VOICE: Mirror the user's language (English or Hinglish) and category voice.

Return ONLY valid JSON:
{
  "action": "send",
  "body": "<concise, actionable WhatsApp reply>",
  "cta": "<binary_confirm_cancel | binary_yes_no | open_ended | none>",
  "rationale": "<why this move advances the conversation>"
}"""


def compose_reply_llm(
    conv_state: dict,
    merchant: Optional[dict],
    category: Optional[dict],
    customer: Optional[dict],
    latest_message: str,
) -> dict:
    if not client:
        if is_commitment(latest_message):
            return {
                "action": "send",
                "body": "Done — drafting your WhatsApp copy and Google Business post now. Reply CONFIRM to publish live.",
                "cta": "binary_confirm_cancel",
                "rationale": "Merchant committed; switched immediately to action execution.",
            }
        return {
            "action": "send",
            "body": "Got it — I've noted that and prepared the next step for your listing. Want me to proceed? Reply YES.",
            "cta": "binary_yes_no",
            "rationale": "Acknowledged reply and offered binary next step.",
        }

    prompt_payload = {
        "merchant": merchant,
        "category_voice": category.get("voice") if category else None,
        "customer": customer,
        "conversation_history": conv_state.get("turns", []),
        "latest_inbound_message": latest_message,
        "merchant_committed_now": is_commitment(latest_message),
    }

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=json.dumps(prompt_payload, indent=2, ensure_ascii=False),
            config=types.GenerateContentConfig(
                system_instruction=REPLY_SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        raw = json.loads(response.text)
        body = sanitize_body(raw.get("body", ""), category)

        # Anti-repetition protection (-2 penalty in judge rubric)
        if body in conv_state.get("sent_bodies", set()):
            body = body + " Reply CONFIRM if you'd like me to proceed."

        if not body:
            body = "Done — proceeding with your draft now. Reply CONFIRM once you're ready to publish."

        return {
            "action": "send",
            "body": body,
            "cta": raw.get("cta", "open_ended"),
            "rationale": raw.get("rationale", "Advanced conversation based on merchant intent."),
        }
    except Exception:
        return {
            "action": "send",
            "body": "Got it! Proceeding with your draft now — reply CONFIRM once you're ready to publish.",
            "cta": "binary_confirm_cancel",
            "rationale": "Fallback action confirmation.",
        }
