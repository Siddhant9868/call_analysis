# yulu_pipeline.py
# Complete, testable pipeline for Yulu call analytics.
# Covers: 10 fixed Qs → sentiment/tags → numerics → synthesis → aggregation → good/bad reasons → chatbot.
# Uses OpenAI Chat Completions with JSON output. No chain-of-thought ever requested.

import os, json, math, statistics, time, hashlib, random
from typing import List, Dict, Any, Optional, Tuple, Literal
from pydantic import BaseModel, Field, ValidationError
from openai import OpenAI
from statistics import mean
from prompts import (
    SYSTEM_PREAMBLE,
    prompt_qna_mapper,
    prompt_per_question,
    prompt_numeric_normalizer,
    prompt_call_synthesis,
    prompt_feature_requests,
    prompt_chatbot
)
from prompts import TAXONOMY  # for schema validation (P0-E)
from transcripts import DEMO_TRANSCRIPTS

def pct(x: float) -> float:
    return round(x * 100, 1)

# -----------------------------
# CONFIG
# -----------------------------
MODEL = "gpt-4.1"  # set your model; works with any JSON-capable Responses model
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise SystemExit("Set OPENAI_API_KEY environment variable.")

# In-memory cache for deterministic runs (P0-D)
_LLM_CACHE: Dict[str, Dict[str, Any]] = {}

def _hash_key(model: str, system: str, user: str) -> str:
    h = hashlib.sha256()
    h.update(model.encode("utf-8"))
    h.update(b"\x00")
    h.update(system.encode("utf-8"))
    h.update(b"\x00")
    h.update(user.encode("utf-8"))
    return h.hexdigest()

# -----------------------------
# OPENAI HELPERS
# -----------------------------
def llm_json(system: str, user: str, *, step_name: str = "unknown") -> Dict[str, Any]:
    """JSON-only call with determinism, retries, and simple caching (P0-D, P1-F)."""
    client = OpenAI(api_key=OPENAI_API_KEY)
    key = _hash_key(MODEL, system, user)
    if key in _LLM_CACHE:
        return _LLM_CACHE[key]

    last_err: Optional[Exception] = None
    for attempt in range(1, 4):  # 3 tries
        t0 = time.time()
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={"type": "json_object"},
                temperature=0,
                top_p=1,
                max_tokens=1200,
            )
            text = resp.choices[0].message.content or "{}"
            out = json.loads(text)
            # basic usage logging (P1-F)
            usage = getattr(resp, "usage", None)
            if usage:
                print(f"[llm] step={step_name} attempt={attempt} tok_in={usage.prompt_tokens} tok_out={usage.completion_tokens} t_ms={int((time.time()-t0)*1000)}")
            else:
                print(f"[llm] step={step_name} attempt={attempt} t_ms={int((time.time()-t0)*1000)}")
            _LLM_CACHE[key] = out
            return out
        except Exception as e:
            last_err = e
            sleep = (2 ** (attempt - 1)) + random.uniform(0, 0.5)  # jitter
            print(f"[llm] step={step_name} attempt={attempt} failed: {e}; retrying in {sleep:.2f}s")
            time.sleep(sleep)
    raise RuntimeError(f"LLM failed after retries (step={step_name}): {last_err}")

# -----------------------------
# Pydantic Schemas (lightweight checks)
# -----------------------------
class QAItem(BaseModel):
    q_id: int
    label: str
    answer_text: Optional[str]
    status: str
    evidence_quotes: List[str] = Field(default_factory=list)

class Step1Out(BaseModel):
    call_id: str
    # City not used in this exercise; prompts now return these but we don't rely on them.
    city_raw: Optional[str] = None
    city_normalized: Optional[str] = None
    qa: List[QAItem]

Sentiment = Literal["positive","neutral","negative"]
Severity  = Literal["minor","moderate","major"]

class PQItem(BaseModel):
    q_id: int
    sentiment: Optional[Sentiment] = None
    issue_flag: Optional[bool] = None
    severity: Optional[Severity] = None
    meta_tags: List[str] = Field(default_factory=list)
    notes_short: Optional[str] = None
    evidence_quotes: List[str] = Field(default_factory=list)

class Step2Out(BaseModel):
    call_id: str
    per_question: List[PQItem]

class NumericsOut(BaseModel):
    call_id: str
    # We will fold these into a single 'orders_done' downstream (P1-D).
    orders_done: Optional[Dict[str, Any]] = None
    swap_time_min: Optional[Dict[str, Any]] = None

class SynthesisOut(BaseModel):
    call_id: str
    overall_sentiment: str
    happy: bool
    attributes: Dict[str, Any]
    positives: List[Dict[str, Any]]
    problems: List[Dict[str, Any]]

# -----------------------------
# UTILS
# -----------------------------
def ensure_all_qs_present(step1: Step1Out) -> Step1Out:
    present = {q.q_id for q in step1.qa}
    needed = set(range(1, 11))
    missing = sorted(list(needed - present))
    if not missing:
        return step1
    fill = [QAItem(q_id=i, label={
        1:"Bike",2:"Battery Swap",3:"App",4:"General feedback",5:"First delivery job?",6:"Understand delivery work?",
        7:"Company name",8:"Part/Full-time",9:"Orders/day",10:"Why Yulu / How heard"
    }[i], answer_text=None, status="missing", evidence_quotes=[]) for i in missing]
    step1.qa.extend(fill)
    step1.qa = sorted(step1.qa, key=lambda x: x.q_id)
    return step1

def extract_q_text(step1: Step1Out, q_id: int) -> str:
    for q in step1.qa:
        if q.q_id == q_id and q.answer_text:
            return q.answer_text
    return ""

# --- Post-processors ---
def _trim_quote(q: str, max_words: int = 20) -> Optional[str]:
    words = q.strip().split()
    if not words:
        return None
    if len(words) > max_words:
        words = words[:max_words]
    return " ".join(words)

def trim_evidence_quotes_in_step1(s1: Step1Out) -> Step1Out:
    for item in s1.qa:
        trimmed = []
        for q in item.evidence_quotes or []:
            tq = _trim_quote(q)
            if tq:
                trimmed.append(tq)
        item.evidence_quotes = trimmed
    return s1

def trim_evidence_quotes_in_step2(s2: Step2Out) -> Step2Out:
    for pq in s2.per_question:
        trimmed = []
        for q in pq.evidence_quotes or []:
            tq = _trim_quote(q)
            if tq:
                trimmed.append(tq)
        pq.evidence_quotes = trimmed
    return s2

def trim_evidence_quotes_in_syn(syn: "SynthesisOut") -> "SynthesisOut":
    for coll in (syn.positives, syn.problems):
        for item in coll:
            if "evidence_quotes" in item:
                trimmed = []
                for q in item.get("evidence_quotes") or []:
                    tq = _trim_quote(q)
                    if tq:
                        trimmed.append(tq)
                item["evidence_quotes"] = trimmed
    return syn

def validate_meta_tags(s2: Step2Out) -> Step2Out:
    """Drop any meta_tags not present in the taxonomy for that q_id (P0-E)."""
    for pq in s2.per_question:
        allowed = set(TAXONOMY.get(str(pq.q_id), []))
        pq.meta_tags = [t for t in (pq.meta_tags or []) if t in allowed]
    return s2

# -----------------------------
# PIPELINE STEPS (LLM)
# -----------------------------
def _build_rider_hint(text: str, limit_chars: int = 800) -> Optional[str]:
    """
    Very light heuristic: collect short first-person lines as a hint.
    We do NOT rely on diarization (per note) – this is advisory only (P0-B).
    """
    parts = []
    for line in text.splitlines():
        s = line.strip()
        lw = s.lower()
        if not s:
            continue
        # First-person markers common in Hinglish/Hindi
        if any(tok in lw for tok in (" i ", " i'm ", " i am ", " main ", " mujhe ", " mera ", " meri ", " mere ")):
            if 1 <= len(s.split()) <= 20:
                parts.append(s)
    hint = " ".join(parts)[:limit_chars]
    return hint or None

def run_step1_mapper(call_id: str, transcript: str, diarized_reference: Optional[str] = None) -> Step1Out:
    rider_hint = _build_rider_hint(transcript)
    user = prompt_qna_mapper(call_id, transcript, diarized_reference=diarized_reference, rider_hint_text=rider_hint)
    out = llm_json(SYSTEM_PREAMBLE, user, step_name="step1_qna")
    try:
        model = Step1Out(**out)
    except ValidationError as e:
        raise RuntimeError(f"Step1 validation failed: {e}\nRaw: {json.dumps(out, ensure_ascii=False)}")
    model = ensure_all_qs_present(model)
    model = trim_evidence_quotes_in_step1(model)  # P1-C
    return model

def run_step2_per_question(step1: Step1Out) -> Step2Out:
    user = prompt_per_question(step1.model_dump())
    out = llm_json(SYSTEM_PREAMBLE, user, step_name="step2_per_q")
    try:
        s2 = Step2Out(**out)
    except ValidationError as e:
        raise RuntimeError(f"Step2 validation failed: {e}\nRaw: {json.dumps(out, ensure_ascii=False)}")
    s2 = validate_meta_tags(s2)          # P0-E
    s2 = trim_evidence_quotes_in_step2(s2)  # P1-C
    return s2

def run_step3_numerics(step1: Step1Out) -> NumericsOut:
    q9 = extract_q_text(step1, 9)
    q2 = extract_q_text(step1, 2)
    user = prompt_numeric_normalizer(step1.call_id, q9, q2)
    out = llm_json(SYSTEM_PREAMBLE, user, step_name="step3_numeric")
    try:
        return NumericsOut(**out)
    except ValidationError as e:
        raise RuntimeError(f"Step3 validation failed: {e}\nRaw: {json.dumps(out, ensure_ascii=False)}")

def run_step4_synthesis(step1: Step1Out, step2: Step2Out, numerics: Optional[NumericsOut]) -> SynthesisOut:
    # City not required -> pass None (prompts handle null). (P1-A not needed)
    user = prompt_call_synthesis(step1.call_id, None, step2.model_dump(), numerics.model_dump() if numerics else None)
    out = llm_json(SYSTEM_PREAMBLE, user, step_name="step4_synthesis")
    try:
        syn = SynthesisOut(**out)
    except ValidationError as e:
        raise RuntimeError(f"Step4 validation failed: {e}\nRaw: {json.dumps(out, ensure_ascii=False)}")
    syn = trim_evidence_quotes_in_syn(syn)  # P1-C
    return syn

def run_feature_requests(call_id: str, transcript: str) -> Dict[str, Any]:
    user = prompt_feature_requests(call_id, transcript)
    return llm_json(SYSTEM_PREAMBLE, user, step_name="feature_requests")

# -----------------------------
# DETERMINISTIC AGGREGATORS (pure Python)
# -----------------------------
def agg_overall(rows: List[SynthesisOut]) -> Dict[str, Any]:
    total = len(rows)
    happy_count = sum(1 for r in rows if r.happy)
    return {
        "total_calls": total,
        "happy_count": happy_count,
        "unhappy_count": total - happy_count,
        "happy_rate": round(happy_count / total, 3) if total else 0.0
    }

def agg_by_question_sentiment(step2_list: List[Step2Out]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {str(i): {"positive":0,"neutral":0,"negative":0,"issue_count":0} for i in range(1,11)}
    for s in step2_list:
        for pq in s.per_question:
            slot = out[str(pq.q_id)]
            if pq.sentiment in ("positive","neutral","negative"):
                slot[pq.sentiment] += 1
            if pq.issue_flag:
                slot["issue_count"] += 1
    return out

def _count_codes(rows: List[SynthesisOut], field: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for r in rows:
        for item in r.__getattribute__(field):
            code = item.get("code")
            if not code: continue
            counts[code] = counts.get(code, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))

def agg_problem_matrix(rows: List[SynthesisOut]) -> Dict[str, Dict[str, int]]:
    matrix: Dict[str, Dict[str, int]] = {}
    for r in rows:
        for p in r.problems:
            code = p.get("code"); sev = p.get("severity") or "minor"
            if not code: continue
            if code not in matrix: matrix[code] = {"count_major":0,"count_moderate":0,"count_minor":0}
            key = {"major":"count_major","moderate":"count_moderate","minor":"count_minor"}.get(sev,"count_minor")
            matrix[code][key] += 1
    return matrix

def agg_orders_distribution(rows: List[SynthesisOut]) -> Dict[str, float]:
    vals = [r.attributes.get("orders_done") for r in rows if isinstance(r.attributes.get("orders_done"), (int,float))]
    if not vals: return {"p10":0,"p50":0,"p90":0,"mean":0.0}
    vals_sorted = sorted(vals)
    def pctv(p):
        k = (len(vals_sorted)-1)*p
        f = math.floor(k); c = math.ceil(k)
        if f==c: return vals_sorted[int(k)]
        return vals_sorted[f]*(c-k)+vals_sorted[c]*(k-f)
    return {"p10": int(round(pctv(0.10))), "p50": int(round(pctv(0.50))), "p90": int(round(pctv(0.90))), "mean": round(mean(vals),1)}

def agg_swap_time(rows: List[SynthesisOut]) -> Dict[str, float]:
    vals = [r.attributes.get("avg_swap_time_min") for r in rows if isinstance(r.attributes.get("avg_swap_time_min"), (int,float))]
    if not vals: return {"p50":0,"p90":0,"mean":0.0}
    vals_sorted = sorted(vals)
    def pctv(p):
        k = (len(vals_sorted)-1)*p
        f = math.floor(k); c = math.ceil(k)
        if f==c: return vals_sorted[int(k)]
        return vals_sorted[f]*(c-k)+vals_sorted[c]*(k-f)
    return {"p50": int(round(pctv(0.50))), "p90": int(round(pctv(0.90))), "mean": round(mean(vals),1)}

def agg_company_breakdown(rows: List[SynthesisOut]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        comp = (r.attributes.get("company_name") or "unknown")
        if comp not in out: out[comp] = {"calls":0,"happy":0}
        out[comp]["calls"] += 1
        out[comp]["happy"] += 1 if r.happy else 0
    for k,v in out.items():
        v["happy_rate"] = round(v["happy"]/v["calls"],3) if v["calls"] else 0.0
        del v["happy"]
    return out

def build_dashboard(rows: List[SynthesisOut], step2_list: List[Step2Out]) -> Dict[str, Any]:
    return {
        "overall": agg_overall(rows),
        "by_question_sentiment": agg_by_question_sentiment(step2_list),
        "positives_top": [{"code":k,"count":v} for k,v in _count_codes(rows, "positives").items()],
        "problems_top": [{"code":k,"count":v} for k,v in _count_codes(rows, "problems").items()],
        "problem_matrix": agg_problem_matrix(rows),
        "orders_distribution": agg_orders_distribution(rows),
        "swap_time_summary": agg_swap_time(rows),
        "company_breakdown": agg_company_breakdown(rows),
    }

def good_vs_bad(rows: List[SynthesisOut]) -> Dict[str, Any]:
    good = {}
    bad = {}
    for r in rows:
        for g in r.positives:
            code = g.get("code"); ex = (g.get("evidence_quotes") or [])[:1]
            if code:
                good.setdefault(code, {"count":0,"examples":[]})
                good[code]["count"] += 1
                good[code]["examples"].extend(ex)
        for p in r.problems:
            code = p.get("code"); ex = (p.get("evidence_quotes") or [])[:1]
            if code:
                bad.setdefault(code, {"count":0,"examples":[]})
                bad[code]["count"] += 1
                bad[code]["examples"].extend(ex)
    return {
        "good_reasons":[{"code":k, "count":v["count"], "examples":v["examples"][:3]} for k,v in sorted(good.items(), key=lambda kv: kv[1]["count"], reverse=True)],
        "problems":   [{"code":k, "count":v["count"], "examples":v["examples"][:3]} for k,v in sorted(bad.items(), key=lambda kv: kv[1]["count"], reverse=True)]
    }

# -----------------------------
# CHATBOT (LLM over your analytics JSON only)
# -----------------------------
def ask_chatbot(aggregates: Dict[str, Any], calls: List[Dict[str, Any]], question: str) -> Dict[str, Any]:
    user = prompt_chatbot(aggregates, calls, question)
    return llm_json(SYSTEM_PREAMBLE, user, step_name="chatbot")

# -----------------------------
# MAIN: run the full pipeline on DEMO_TRANSCRIPTS
# -----------------------------
def run_pipeline(calls: List[Tuple[str, str]]) -> Tuple[List[Step1Out], List[Step2Out], List[SynthesisOut]]:
    step1_all: List[Step1Out] = []
    step2_all: List[Step2Out] = []
    syn_all: List[SynthesisOut] = []
    for call_id, transcript in calls:
        print(f"\n=== Processing {call_id} ===")
        
        # Step 1: Q&A mapping
        s1 = run_step1_mapper(call_id, transcript)
        step1_all.append(s1)
        print(f"✓ Step 1 completed for {call_id}")
        print(f"  - Questions answered: {len([q for q in s1.qa if q.status == 'answered'])}/10")
        
        # Step 2: Per-question sentiment & tags
        s2 = run_step2_per_question(s1)
        step2_all.append(s2)
        print(f"✓ Step 2 completed for {call_id}")
        print(f"  - Questions with issues: {len([q for q in s2.per_question if q.issue_flag])}/10")
        
        # Step 3: Numeric normalization
        nums = run_step3_numerics(s1)
        print(f"✓ Step 3 completed for {call_id}")
        if nums.swap_time_min:
            print(f"  - Swap time: {nums.swap_time_min.get('value', 'N/A')} min")
        
        # Step 4: Call synthesis
        syn = run_step4_synthesis(s1, s2, nums)
        syn_all.append(syn)
        print(f"✓ Step 4 completed for {call_id}")
        print(f"  - Overall sentiment: {syn.overall_sentiment}")
        print(f"  - Happy: {syn.happy}")
        if isinstance(syn.attributes.get("orders_done"), (int, float)):
            print(f"  - Orders done: {syn.attributes['orders_done']}")
        print(f"  - Problems found: {len(syn.problems)}")
        
        # Optional: feature requests (not used in aggregation but useful)
        feats = run_feature_requests(call_id, transcript)
        print(f"✓ Feature requests extracted: {len(feats.get('feature_requests', []))}")
        print("Feature requests:", json.dumps(feats, ensure_ascii=False, indent=2))
        
        print(f"=== {call_id} processing complete ===\n")
    return step1_all, step2_all, syn_all

if __name__ == "__main__":
    step1, step2, syn = run_pipeline(DEMO_TRANSCRIPTS)

    print("\n\n=== STEP 1 (Q&A mapped) ===")
    for s in step1:
        print(json.dumps(s.model_dump(), ensure_ascii=False, indent=2))

    print("\n\n=== STEP 2 (Per-question sentiment & tags) ===")
    for s in step2:
        print(json.dumps(s.model_dump(), ensure_ascii=False, indent=2))

    print("\n\n=== STEP 4 (Call-level synthesis) ===")
    for s in syn:
        print(json.dumps(s.model_dump(), ensure_ascii=False, indent=2))

    print("\n\n=== DASHBOARD AGGREGATES ===")
    dashboard = build_dashboard(syn, step2)
    print(json.dumps(dashboard, ensure_ascii=False, indent=2))

    print("\n\n=== GOOD vs BAD reasons ===")
    gb = good_vs_bad(syn)
    print(json.dumps(gb, ensure_ascii=False, indent=2))

    # Chatbot demo question
    chatbot_q = "Do users have charging/swap availability problems, and are they new to delivery work?"
    print("\n\n=== CHATBOT ANSWER ===")
    ans = ask_chatbot(dashboard, [s.model_dump() for s in syn], chatbot_q)
    print(json.dumps(ans, ensure_ascii=False, indent=2))