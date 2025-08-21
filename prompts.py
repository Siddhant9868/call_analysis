# prompts.py
# Prompts for the Yulu call analytics pipeline (P0/P1 hardened)
# - Enforces deterministic, JSON-only behavior
# - Rider-only evidence with diarization used as a *hint* (weak trust)
# - Explicit taxonomy, enums, and guardrails rendered into the prompts to reduce drift
# - Safer numerics normalization (reject currency-as-time)
# - City handling: free-text + normalized enum

import json
from typing import Dict, Any, List, Optional

# -----------------------------
# CONSTANTS / TAXONOMY (single source for prompts)
# -----------------------------

ALLOWED_SENTIMENT = ["positive", "neutral", "negative"]
ALLOWED_SEVERITY = ["minor", "moderate", "major"]

CITY_NORMALIZED = ["bangalore", "delhi", "hyderabad", "mumbai", "other", "null"]

# Expanded taxonomy (by q_id). meta_tags must be a subset of these.
TAXONOMY: Dict[str, List[str]] = {
    "1": ["bike_usability", "ride_quality", "handling", "braking", "suspension", "speed_limit_low",
          "range", "comfort", "build_quality", "mechanical_breakdown_claim"],
    "2": ["token_booking", "station_experience", "swap_time", "battery_availability", "queue",
          "staff_support", "station_closed_lunch", "station_location"],
    "3": ["app_usability", "app_no_issue", "feature_gap", "crash_bug", "performance_lag",
          "login", "maps_navigation", "token_in_app", "payments_wallet", "KYC"],
    "4": ["pricing", "support", "onboarding", "training", "maintenance", "penalties", "insurance",
          "safety", "earnings", "referral_experience", "call_drop", "plan_limit_exhausted", "policy_clarity"],
    "5": ["experience_level_new", "experience_level_prior"],
    "6": ["job_understanding", "policy_awareness", "incentive_clarity", "needs_guidance"],
    "7": ["company"],
    "8": ["job_type_part_time", "job_type_full_time", "job_type_occasional"],
    "9": ["orders_done"],
    "10": ["reason_cost_savings", "reason_swap_network", "reason_bike_quality", "reason_availability",
           "reason_referral", "reason_nearby_station", "reason_brand_trust", "reason_eco",
           "reason_low_tension", "source_friend", "source_agent", "source_online", "source_on_ground",
           "feature_request_speed", "feature_request_mobile_charging", "express_bike_interest"],
}

def _taxonomy_json() -> str:
    return json.dumps(TAXONOMY, ensure_ascii=False)

def _list_join(values: List[str]) -> str:
    return ", ".join(values)

# -----------------------------
# SHARED SYSTEM PREAMBLE
# -----------------------------

SYSTEM_PREAMBLE = f"""You are a deterministic extractor. Output valid JSON only (UTF-8). No explanations.
Do not include reasoning or chain-of-thought. If unsure, use nulls or empty arrays. Never invent quotes.

Fixed questions (IDs):
1 Bike • 2 Battery Swap • 3 App • 4 General feedback • 5 First delivery job? • 6 Understand delivery work? • 7 Company name • 8 Part/Full-time • 9 Orders/day • 10 Why Yulu / How did you hear about Yulu

Taxonomy (meta_tags must be a subset of taxonomy[q_id]):
{_taxonomy_json()}

Sentiment: {_list_join(ALLOWED_SENTIMENT)}.
Issue flag: true if negative OR mixed with a concrete complaint.
Severity: {_list_join(ALLOWED_SEVERITY)} — minor (nuisance), moderate (hurts efficiency), major (blocks work).

Happiness rule: happy=true only if overall_sentiment="positive" AND no major issues.

Evidence rules:
- Use rider's side only. Quotes must be exact substrings from the input, 1-2 per item, ≤20 words each.
- Drop disclaimers, pleasantries, and templated agent lines.
- Diarization (if present) is a weak hint only; do not rely solely on it. Prefer first-person answers that directly respond to agent questions.

Resolution rules:
- “Bike stopped” + plan used up (e.g., “200 km plan finished”) → plan_limit_exhausted (not mechanical failure).
- “Battery shop owner not there”, “1-2 lunch” → station_closed_lunch (moderate if it blocks swaps).
- “Speed 20-25, please 30” → speed_limit_low + feature_request_speed.
- “No issue with the app” → app_no_issue.
- City: capture free text AND a normalized value among {CITY_NORMALIZED}.
- For “X-Y” ranges, store min/max and a midpoint value.

Numeric normalization:
- Swap time must be in minutes (1-60). Ignore currency tokens (₹, Rs) for time. If only currency is present, set value=null and plausibility_flag=true.

ASR normalization hints:
- “Euro/Yoro/Yolo bike” → treat as “Yulu bike” in reasoning, but evidence must quote the transcript verbatim.
"""

# -----------------------------
# PROMPT BUILDERS
# -----------------------------

def prompt_qna_mapper(call_id: str, transcript: str, diarized_reference: Optional[str] = None, rider_hint_text: Optional[str] = None) -> str:
    """
    Step 1: Map utterances to q_id 1..10; capture city; rider-only answers; include short evidence quotes.
    diarized_reference (optional): a JSON string of diarized turns; used only as a hint.
    rider_hint_text (optional): optional pre-filtered rider-like snippets; used as an additional hint.
    """
    diarized_block = f'\n- diarized_reference (hint only): {diarized_reference}\n' if diarized_reference else ""
    rider_hint_block = f'\n- rider_hint_text (hint only): """{rider_hint_text}"""\n' if rider_hint_text else ""
    return f"""Inputs:
- call_id: {call_id}
- transcript: \"\"\"{transcript}\"\"\"{diarized_block}{rider_hint_block}

Tasks:
1) Align rider answers to q_id 1..10 even if asked out of order or repeated.
2) For each q_id: provide answer_text (rider only), status in ["answered","partial","missing"], and 1-2 evidence quotes (≤20 words).
3) Extract city from rider if mentioned (free text) and also provide a normalized city value among {CITY_NORMALIZED}.
4) Drop templated agent lines (greetings, recording disclaimers, closing thanks).

Output JSON (exact shape):
{{
  "call_id": "{call_id}",
  "city_raw": "free-text or null",
  "city_normalized": {_list_join(CITY_NORMALIZED)},
  "qa": [
    {{"q_id":1,"label":"Bike","answer_text":null,"status":"answered|partial|missing","evidence_quotes":["\"...\""]}},
    {{"q_id":2,"label":"Battery Swap","answer_text":null,"status":"...","evidence_quotes":["\"...\""]}},
    {{"q_id":3,"label":"App","answer_text":null,"status":"...","evidence_quotes":["\"...\""]}},
    {{"q_id":4,"label":"General feedback","answer_text":null,"status":"...","evidence_quotes":["\"...\""]}},
    {{"q_id":5,"label":"First delivery job?","answer_text":null,"status":"...","evidence_quotes":["\"...\""]}},
    {{"q_id":6,"label":"Understand delivery work?","answer_text":null,"status":"...","evidence_quotes":["\"...\""]}},
    {{"q_id":7,"label":"Company name","answer_text":null,"status":"...","evidence_quotes":["\"...\""]}},
    {{"q_id":8,"label":"Part/Full-time","answer_text":null,"status":"...","evidence_quotes":["\"...\""]}},
    {{"q_id":9,"label":"Orders/day","answer_text":null,"status":"...","evidence_quotes":["\"...\""]}},
    {{"q_id":10,"label":"Why Yulu / How did you hear about Yulu","answer_text":null,"status":"...","evidence_quotes":["\"...\""]}}
  ]
}}
Notes:
- If no clear rider answer exists for a question, set status="missing" and answer_text=null (do not guess).
- Evidence quotes MUST be verbatim substrings from the input text."""
    

def prompt_per_question(qa_json: Dict[str, Any]) -> str:
    """
    Step 2: For each q_id, derive sentiment, issue_flag, severity, and meta_tags (subset of TAXONOMY[q_id]).
    """
    return f"""Input JSON from step 1:
{json.dumps(qa_json, ensure_ascii=False)}

Allowed values:
- sentiment ∈ {ALLOWED_SENTIMENT + ["null"]}
- severity  ∈ {ALLOWED_SEVERITY + ["null"]}
- meta_tags ⊆ taxonomy[q_id] where:
{_taxonomy_json()}

Tasks:
- Use only rider answers and evidence from step 1.
- If uncertain about tags, leave meta_tags as [].
- Evidence quotes: 1-2, exact substrings, ≤20 words.

Output JSON (exact shape/order):
{{
  "call_id": "{qa_json.get('call_id', 'CALL_ID')}",
  "per_question": [
    {{"q_id": 1, "sentiment": "positive|neutral|negative|null", "issue_flag": true|false|null, "severity": "minor|moderate|major|null", "meta_tags": [], "notes_short": null, "evidence_quotes": []}},
    {{"q_id": 2, "sentiment": "positive|neutral|negative|null", "issue_flag": true|false|null, "severity": "minor|moderate|major|null", "meta_tags": [], "notes_short": null, "evidence_quotes": []}},
    {{"q_id": 3, "sentiment": "positive|neutral|negative|null", "issue_flag": true|false|null, "severity": "minor|moderate|major|null", "meta_tags": [], "notes_short": null, "evidence_quotes": []}},
    {{"q_id": 4, "sentiment": "positive|neutral|negative|null", "issue_flag": true|false|null, "severity": "minor|moderate|major|null", "meta_tags": [], "notes_short": null, "evidence_quotes": []}},
    {{"q_id": 5, "sentiment": "positive|neutral|negative|null", "issue_flag": true|false|null, "severity": "minor|moderate|major|null", "meta_tags": [], "notes_short": null, "evidence_quotes": []}},
    {{"q_id": 6, "sentiment": "positive|neutral|negative|null", "issue_flag": true|false|null, "severity": "minor|moderate|major|null", "meta_tags": [], "notes_short": null, "evidence_quotes": []}},
    {{"q_id": 7, "sentiment": "positive|neutral|negative|null", "issue_flag": true|false|null, "severity": "minor|moderate|major|null", "meta_tags": [], "notes_short": null, "evidence_quotes": []}},
    {{"q_id": 8, "sentiment": "positive|neutral|negative|null", "issue_flag": true|false|null, "severity": "minor|moderate|major|null", "meta_tags": [], "notes_short": null, "evidence_quotes": []}},
    {{"q_id": 9, "sentiment": "positive|neutral|negative|null", "issue_flag": true|false|null, "severity": "minor|moderate|major|null", "meta_tags": [], "notes_short": null, "evidence_quotes": []}},
    {{"q_id": 10, "sentiment": "positive|neutral|negative|null", "issue_flag": true|false|null, "severity": "minor|moderate|major|null", "meta_tags": [], "notes_short": null, "evidence_quotes": []}}
  ]
}}"""

def prompt_numeric_normalizer(call_id: str, q9_text: str, q2_text: str) -> str:
    """
    Step 3: Normalize numerics. Normalize swap_time in minutes.
    Reject currency-as-time. For ranges, compute midpoint as 'value'.
    """
    return f"""Inputs:
{{
  "call_id":"{call_id}",
  "q9_text":{json.dumps(q9_text, ensure_ascii=False)},
  "q2_text":{json.dumps(q2_text, ensure_ascii=False)}
}}

Rules:
- Orders:
  • Extract orders_done (how many orders the rider *gets/does* per day).
  • Each may be a range like "3-4"; include min/max plus a midpoint 'value' (rounded).
- Swap time (minutes):
  • Accept only time units (min, minute, minutes, sec, seconds). If seconds, convert to minutes rounding to nearest integer, min 1.
  • Ignore currency tokens (₹, rs). If only currency is present, set value=null and plausibility_flag=true.
  • Enforce 1-60 bounds; otherwise set value=null and plausibility_flag=true.

Output JSON (exact keys):
{{
  "call_id":"{call_id}",
  "orders_done":{{"value": null, "range": false, "min": null, "max": null, "evidence_quotes": [], "confidence":"low|medium|high"}},
  "swap_time_min":{{"value": null, "range": false, "min": null, "max": null, "plausibility_flag": false, "evidence_quotes": [], "confidence":"low|medium|high"}}
}}"""

def prompt_call_synthesis(call_id: str, city_normalized: Optional[str], per_q: Dict[str, Any], numerics: Optional[Dict[str, Any]]) -> str:
    """
    Step 4: Call-level synthesis — combine per-question signals and numerics.
    City is the normalized value from step 1.
    """
    parts = {
        "call_id": call_id,
        "city_normalized": city_normalized,
        "per_question": per_q.get("per_question", []),
        "numerics": numerics or {}
    }
    return "Inputs:\n" + json.dumps(parts, ensure_ascii=False) + f"""
Tasks:
- overall_sentiment: majority vote weighted by severity (any major issue → negative).
- happy: true only if overall positive AND no major issues.
- attributes:
  - experience_level: from Q5 (experience_level_new/prior) if present
  - job_type: from Q8 (part_time/full_time/occasional) if present
  - company_name: from Q7 (free text if present)
  - city: one of {CITY_NORMALIZED} (use the normalized city from step 1)
  - orders_done: from numeric normalizer if present
  - avg_swap_time_min: from numeric normalizer if present
- positives: canonical codes (from taxonomy) with optional brief detail (≤10 words) + evidence_quotes
- problems: canonical codes (from taxonomy) with severity + brief detail + evidence_quotes

Edge rules:
- If both mechanical_breakdown_claim and plan_limit_exhausted appear, prefer plan_limit_exhausted unless explicit mechanical fault terms are present ["engine fail","brake toot gaya","won't power on after recharge","error code","motor issue"].
- “No tension / app fine” → include reason_low_tension or app_no_issue as appropriate.

Output JSON (exact keys):
{{
  "call_id":"{call_id}",
  "overall_sentiment":"positive|neutral|negative",
  "happy":true|false,
  "attributes":{{
    "experience_level":"experience_level_new|experience_level_prior|null",
    "job_type":"job_type_part_time|job_type_full_time|job_type_occasional|null",
    "company_name":"string or null",
    "city":{_list_join(CITY_NORMALIZED)},
    "orders_done": null,
    "avg_swap_time_min": null
  }},
  "positives":[{{"code":"...","detail":"...","evidence_quotes":["\"...\""]}}],
  "problems":[{{"code":"...","severity":"minor|moderate|major","detail":"...","evidence_quotes":["\"...\""]}}]
}}"""

def prompt_feature_requests(call_id: str, transcript: str) -> str:
    """
    Optional: Extract explicit feature requests from the transcript.
    """
    return f"""Inputs:
{{
  "call_id":"{call_id}",
  "transcript": {json.dumps(transcript, ensure_ascii=False)}
}}

Task:
Extract explicit feature requests and map to codes (return [] if none):
- feature_request_speed
- feature_request_mobile_charging
- express_bike_interest
Each item: {{code, detail ≤12 words, evidence_quotes (≤20 words), severity_impact: minor/moderate/major}}

Important:
- Use only explicit rider requests. Do NOT infer or copy any example values.

Output JSON:
{{
  "call_id":"{call_id}",
  "feature_requests":[]
}}"""

def prompt_chatbot(aggregates: Dict[str, Any], calls: List[Dict[str, Any]], question: str) -> str:
    """
    QA over derived JSON only (no raw transcripts). If insufficient, reply with "Not enough data."
    Kept for completeness; aggregations can be computed in code and supplied via `aggregates`.
    """
    ctx = {"aggregates": aggregates, "calls": calls}
    return f"""Context:
{json.dumps(ctx, ensure_ascii=False)}

Question: \"\"\"{question}\"\"\"

Instructions:
- Answer ONLY from aggregates and calls. If insufficient, reply: "Not enough data."
- Return concise answer plus metrics_used with exact numbers & subset definitions.
- Support filters if present in the question: by city, company, experience_level, job_type.

Output JSON:
{{
  "answer":"...",
  "metrics_used":[{{"name":"...","value":0,"denominator":0,"rate":0.0}}]
}}"""