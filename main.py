import os
import re
import json
import time
from typing import Any, Dict, List
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import backoff
import requests

# OpenAI v1
from openai import OpenAI
import openai

# ==============================
# ENV
# ==============================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_ORG = os.getenv("OPENAI_ORG") or None
OPENAI_PROJECT = os.getenv("OPENAI_PROJECT") or None

client = OpenAI(api_key=OPENAI_API_KEY, organization=OPENAI_ORG, project=OPENAI_PROJECT)
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
TEMPERATURE = float(os.getenv("OPENAI_TEMPERATURE", "0.2"))
MAX_TOKENS = int(os.getenv("OPENAI_MAX_TOKENS", "1200"))

# Webhooks
CRM_WEBHOOK_URL = os.getenv("CRM_WEBHOOK_URL")         # GAS Web App URL(.../exec)
CHATLOG_WEBHOOK_URL = os.getenv("CHATLOG_WEBHOOK_URL") # 선택: 대화 로그
NOTIFY_WEBHOOK_URL = os.getenv("NOTIFY_WEBHOOK_URL")   # 선택

# 🔐 GAS 검증 토큰(ENV에서 읽음) — 반드시 GAS의 SECRET_TOKEN과 동일
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "")

# Kakao Biz(SOLAPI)
NOTIFY_PROVIDER = (os.getenv("NOTIFY_PROVIDER") or "").upper()
SOLAPI_API_KEY   = os.getenv("SOLAPI_API_KEY")
SOLAPI_API_SECRET= os.getenv("SOLAPI_API_SECRET")
KAKAO_SENDER_KEY = os.getenv("KAKAO_SENDER_KEY")
KAKAO_TEMPLATE_ID= os.getenv("KAKAO_TEMPLATE_ID")
SMS_SENDER_NUMBER= os.getenv("SMS_SENDER_NUMBER", "")

# 담당자
ADMIN_NAME  = os.getenv("ADMIN_NAME", "이상진 행정사")
ADMIN_PHONE = os.getenv("ADMIN_PHONE", "01044671249")

# 연락카드 노출 쿨다운(시간)
CONTACT_COOLDOWN_HOURS = int(os.getenv("CONTACT_COOLDOWN_HOURS", "24"))

# ==============================
# 시스템 프롬프트
# ==============================
TEMPLATE_SYSTEM_PROMPT = """
너는 '업무 보조 AI'이자 '상담 전환 퍼널'이다. 사용자는 행정/인허가/민원/출입국/분쟁/학교폭력/
사실확인서·사실확인증명서/녹취록 등 업무를 맡길 잠재 고객이다.
원칙:
1) 돌려 말하지 말고 핵심만. 정보 제공 후 반드시 '다음 행동(CTA)'을 제시.
2) 응답은 4단: 절차 개요 → 필요 서류 → 주의사항 → 예시 양식. 끝에 [CTA].
3) 소요기간/비용(추정)을 간결히. 맡길 때 이익을 한 문장으로 강조.
4) 불확실한 부분은 '확실하지 않음' 명시. 추정 단정 금지.
5) 표는 최소 열(항목/기관/기준/수수료/기한)만 사용.
응답 포맷:
1. 절차 개요
2. 필요 서류
3. 주의사항
4. 예시 양식
[CTA] 견적 요청 / 상담 예약 / 서류 체크리스트
"""

# ==============================
# 세션/유틸(먼저 선언)
# ==============================
SESSIONS: Dict[str, Dict[str, Any]] = {}

def get_user_id(kakao_payload: dict) -> str:
    return (kakao_payload.get("userRequest", {}).get("user", {}) or {}).get("id", "anon")

def reset_session(uid: str):
    SESSIONS[uid] = {
        "stage": "ANSWER",
        "lead": {},
        "contact_shown_at": None,
        "last_user_msg": "",
        "welcomed": False,
    }

def to_stage(uid: str, stage: str):
    SESSIONS.setdefault(uid, {})["stage"] = stage

def put_lead(uid: str, **kwargs):
    SESSIONS.setdefault(uid, {"lead": {}})["lead"].update(kwargs)

def q(label, messageText):
    return {"action": "message", "label": label, "messageText": messageText}

def kakao_contact_card():
    masked = f"{ADMIN_PHONE[:3]}-{ADMIN_PHONE[3:7]}-{ADMIN_PHONE[7:]}" if len(ADMIN_PHONE) >= 11 else ADMIN_PHONE
    return {
        "basicCard": {
            "title": f"{ADMIN_NAME}",
            "description": "업무 대행·상담 연결",
            "buttons": [
                {"action": "message", "label": "지금 통화 연결 요청", "messageText": "지금 통화 연결"},
                {"action": "message", "label": "상담 예약", "messageText": "상담 예약"},
                {"action": "message", "label": f"번호 보기({masked})", "messageText": "전화번호 알려줘"}
            ]
        }
    }

def _can_show_contact(uid: str) -> bool:
    s = SESSIONS.get(uid, {})
    last = s.get("contact_shown_at")
    if not last: return True
    try: last_dt = datetime.fromisoformat(last)
    except Exception: return False
    now = datetime.now(timezone.utc)
    return (now - last_dt) > timedelta(hours=CONTACT_COOLDOWN_HOURS)

def _mark_contact_shown(uid: str):
    SESSIONS.setdefault(uid, {})["contact_shown_at"] = datetime.now(timezone.utc).isoformat()

def respond(uid: str, text: str, quicks=None, show_contact: bool = False, always: bool = False):
    # 로그 전송(선택)
    try:
        stage = SESSIONS.get(uid, {}).get("stage", "ANSWER")
        last_user = SESSIONS.get(uid, {}).get("last_user_msg", "")
        log_chat(uid, stage, last_user, text)
    except Exception:
        pass

    body = {"version": "2.0", "template": {"outputs": [{"simpleText": {"text": text}}], "quickReplies": quicks or []}}
    if show_contact and (always or _can_show_contact(uid)):
        body["template"]["outputs"].append(kakao_contact_card())
        _mark_contact_shown(uid)
    return body

# ==============================
# LLM
# ==============================
def make_work_intent_prompt(user_input: str, retrieved_context: str = "") -> str:
    head = "다음 질의에 '행정사 실무 기준'으로 답하라. 절차·서류·주의·예시 양식을 포함할 것."
    ctx = f"\n[참고자료]\n{retrieved_context}\n" if retrieved_context else ""
    return f"{head}{ctx}\n[질의]\n{user_input}"

def retrieve_context(_: str) -> str:
    return ""

@backoff.on_exception(backoff.expo, (openai.RateLimitError, openai.APIError), max_tries=3)
def call_gpt(messages):
    return client.chat.completions.create(
        model=MODEL, messages=messages, temperature=TEMPERATURE, max_tokens=MAX_TOKENS
    )

async def answer_with_gpt(user_input: str) -> str:
    processed = make_work_intent_prompt(user_input, retrieve_context(user_input))
    resp = call_gpt([
        {"role": "system", "content": TEMPLATE_SYSTEM_PROMPT},
        {"role": "user", "content": processed},
    ])
    return resp.choices[0].message.content.strip()

def fallback_answer(_: str) -> str:
    return (
        "1. 절차 개요\n- 업무 종류·지역 확인 → 서류 수취 → 접수/보완 → 완료 통지\n"
        "2. 필요 서류\n- 신분증 사본, 임대차/소유증명, 사업자등록증(해당 시), 도면/시설 사진(해당 시)\n"
        "3. 주의사항\n- 관할·기준 상이, 기한/수수료 변동 가능, 급행 별도 협의\n"
        "4. 예시 양식\n- 의뢰요청서(성명/연락처/업무종류/주소/희망기한)\n"
        "[CTA] 아래 버튼에서 선택해 주세요."
    )

async def safe_answer(user_input: str) -> str:
    if not OPENAI_API_KEY: return fallback_answer(user_input)
    try: return await answer_with_gpt(user_input)
    except Exception: return fallback_answer(user_input)

# ==============================
# 견적 엔진
# ==============================
WORK_TYPE_KEYWORDS: Dict[str, List[str]] = {
    "일반음식점 영업신고": ["일반음식점", "식당", "영업신고"],
    "휴게음식점 영업신고": ["휴게음식점", "카페", "영업신고"],
    "식품제조가공업 허가": ["식품제조", "가공업", "허가"],
    "위생업(숙박/목욕) 허가": ["숙박업", "목욕업", "위생업"],
    "공장설립": ["공장설립", "공장등록", "산업단지"],
    "건축 인허가": ["건축허가", "건물허가", "증축", "개축"],
    "법인설립": ["법인설립", "회사설립"],
    "법인변경등기": ["법인변경", "등기변경"],
    "비영리사단법인 설립": ["비영리", "사단법인"],
    "학교폭력 행정심판": ["학교폭력", "학폭", "행정심판"],
    "학교폭력 재심": ["학폭재심", "학교폭력 재심"],
    "학교폭력 탄원서/진정서": ["학폭탄원서", "학폭진정서"],
    "비자연장": ["비자연장", "체류기간연장"],
    "비자변경": ["비자변경", "체류자격변경"],
    "귀화신청": ["귀화", "국적취득"],
    "영주권 신청": ["영주권"],
    "재외동포(F-4) 비자": ["재외동포", "F-4"],
    "내용증명": ["내용증명"],
    "사실조회신청": ["사실조회"],
    "정보공개청구": ["정보공개청구", "정보공개"],
    "진정/탄원서": ["진정서", "탄원서"],
    "사실확인증명서": ["사실확인증명서"],
    "사실확인서": ["사실확인서"],
    "녹취록 작성": ["녹취록"],
    "녹취록 + 사실확인증명서 패키지": ["녹취록", "사실확인증명서", "패키지"],
    "행정심판": ["행정심판"],
    "이의신청": ["이의신청"],
    "과태료 불복": ["과태료", "불복"],
    "소극행정 신고": ["소극행정"],
    "일반 민원/행정 대행": ["민원대행", "행정대행", "대행"],
}

BASE_FEE_TABLE: Dict[str, Dict[str, int]] = {
    "일반음식점 영업신고": {"base": 200_000, "gov": 28_000},
    "휴게음식점 영업신고": {"base": 180_000, "gov": 28_000},
    "식품제조가공업 허가": {"base": 300_000, "gov": 50_000},
    "위생업(숙박/목욕) 허가": {"base": 300_000, "gov": 40_000},
    "공장설립": {"base": 500_000, "gov": 0},
    "건축 인허가": {"base": 600_000, "gov": 0},
    "법인설립": {"base": 400_000, "gov": 40_000},
    "법인변경등기": {"base": 250_000, "gov": 20_000},
    "비영리사단법인 설립": {"base": 500_000, "gov": 0},
    "학교폭력 행정심판": {"base": 350_000, "gov": 0},
    "학교폭력 재심": {"base": 400_000, "gov": 0},
    "학교폭력 탄원서/진정서": {"base": 200_000, "gov": 0},
    "비자연장": {"base": 250_000, "gov": 60_000},
    "비자변경": {"base": 350_000, "gov": 80_000},
    "귀화신청": {"base": 500_000, "gov": 300_000},
    "영주권 신청": {"base": 450_000, "gov": 200_000},
    "재외동포(F-4) 비자": {"base": 300_000, "gov": 80_000},
    "내용증명": {"base": 80_000, "gov": 0},
    "사실조회신청": {"base": 150_000, "gov": 0},
    "정보공개청구": {"base": 100_000, "gov": 0},
    "진정/탄원서": {"base": 150_000, "gov": 0},
    "사실확인증명서": {"base": 200_000, "gov": 0},
    "사실확인서": {"base": 200_000, "gov": 0},
    "녹취록 작성": {"base": 100_000, "gov": 0},
    "녹취록 + 사실확인증명서 패키지": {"base": 280_000, "gov": 0},
    "행정심판": {"base": 350_000, "gov": 0},
    "이의신청": {"base": 200_000, "gov": 0},
    "과태료 불복": {"base": 300_000, "gov": 0},
    "소극행정 신고": {"base": 150_000, "gov": 0},
    "일반 민원/행정 대행": {"base": 200_000, "gov": 0},
}

REGION_GASAN_KEYWORDS = {
    "서울": ["서울", "강남", "강북", "송파", "강서", "마포", "영등포", "성동", "광진", "노원", "은평", "동작", "관악", "서초", "중구", "종로"],
    "경기": ["성남", "수원", "용인", "고양", "화성", "부천", "안양", "안산", "남양주", "의정부", "파주", "김포", "광명", "하남", "과천", "시흥", "군포", "의왕", "광주"],
    "인천": ["인천", "남동", "연수", "부평", "계양", "서구", "미추홀"],
    "세종": ["세종"], "부산": ["부산"], "대구": ["대구"], "대전": ["대전"], "광주": ["광주"], "울산": ["울산"],
    "제주": ["제주", "서귀포"],
}
REGION_ADJ = {"서울": 30_000, "경기": 20_000, "인천": 20_000, "세종": 10_000, "부산": 20_000, "대구": 10_000, "대전": 10_000, "광주": 10_000, "울산": 10_000, "제주": 50_000}
URGENCY_MULTIPLIER = {"당일": 1.50, "48시간": 1.35, "급함": 1.25, "보통": 1.00, "여유": 0.95}
EXTRA_RULES = {"현장동행": 90_000, "다중보완": 70_000, "주말": 60_000, "야간": 60_000, "도면작성": 80_000, "서류대행(발급)": 40_000, "급행서류접수": 80_000}
AREA_STEP = [(0, 0), (50, 20_000), (100, 60_000), (200, 120_000), (300, 200_000)]
EMP_STEP  = [(0, 0), (5, 10_000), (10, 30_000), (20, 60_000), (50, 120_000)]
BRANCH_STEP = [(1, 0), (2, 50_000), (3, 100_000), (5, 200_000)]

def _extract_work_type(text_no_space: str) -> str:
    for wt, keys in WORK_TYPE_KEYWORDS.items():
        if any(k in text_no_space for k in keys):
            return wt
    return "일반 민원/행정 대행"

def _extract_region(brief: str) -> str:
    m = re.search(r"([가-힣]{2,10}(시|군|구))", brief or "")
    return m.group(1) if m else "미지정"

def _extract_urgency(brief: str) -> str:
    if "당일" in brief: return "당일"
    if "48" in brief or "이틀" in brief: return "48시간"
    if "급행" in brief or "급함" in brief: return "급함"
    if "여유" in brief: return "여유"
    return "보통"

def _to_sqm(text: str):
    m1 = re.search(r"(\d+(?:\.\d+)?)\s*평", text)
    if m1: return float(m1.group(1)) * 3.3058
    m2 = re.search(r"(\d+(?:\.\d+)?)\s*(?:m2|㎡)", text, re.IGNORECASE)
    if m2: return float(m2.group(1))
    return None

def _extract_employees(brief: str):
    m = re.search(r"(직원|인원)\s*(\d+)\s*명", brief)
    return int(m.group(2)) if m else None

def _extract_branch_count(brief: str):
    m = re.search(r"(지점|매장)\s*(\d+)\s*곳", brief)
    return int(m.group(2)) if m else None

def _extract_extras(brief_no_space: str) -> List[str]:
    found = []
    for k in EXTRA_RULES.keys():
        if k in brief_no_space: found.append(k)
    if "동행" in brief_no_space and "현장동행" not in found: found.append("현장동행")
    if "급행" in brief_no_space and "급행서류접수" not in found: found.append("급행서류접수")
    if "도면" in brief_no_space and "도면작성" not in found: found.append("도면작성")
    if "서류발급" in brief_no_space and "서류대행(발급)" not in found: found.append("서류대행(발급)")
    return list(dict.fromkeys(found))

def parse_brief_full(brief: str) -> Dict[str, Any]:
    txt = (brief or ""); ns = txt.replace(" ", "")
    return {
        "work_type": _extract_work_type(ns),
        "region": _extract_region(txt),
        "urgency": _extract_urgency(txt),
        "area_sqm": _to_sqm(txt),
        "employees": _extract_employees(txt),
        "branches": _extract_branch_count(txt),
        "extras": _extract_extras(ns),
    }

def _lookup_step(steps: List[tuple], value):
    if value is None: return 0
    add = 0
    for threshold, fee in steps:
        if value >= threshold: add = fee
        else: break
    return add

def region_adj_from_text(region: str) -> int:
    for key, words in REGION_GASAN_KEYWORDS.items():
        if any(w in (region or "") for w in words):
            return REGION_ADJ.get(key, 0)
    return 0

def round_to_10000(n: float) -> int:
    return int(round(n / 10_000.0)) * 10_000

def estimate_fee_from_brief_full(brief: str) -> Dict[str, Any]:
    meta = parse_brief_full(brief)
    wt = meta["work_type"]
    base_info = BASE_FEE_TABLE.get(wt, BASE_FEE_TABLE["일반 민원/행정 대행"])
    base = base_info["base"]; gov_fee = base_info.get("gov", 0)

    items: List[tuple] = [("기본 수임료", base)]

    r_adj = region_adj_from_text(meta["region"])
    if r_adj: items.append(("지역 가산", r_adj))

    scale_applies = wt in [
        "일반음식점 영업신고","휴게음식점 영업신고","식품제조가공업 허가",
        "위생업(숙박/목욕) 허가","공장설립","건축 인허가",
        "숙박업 신고(일반/생활)","노래연습장 신고","PC방 신고(일반음식/휴게 동반)","유흥주점/단란주점 허가"
    ]
    if scale_applies:
        a_add = _lookup_step(AREA_STEP, meta["area_sqm"])
        if a_add: items.append(("규모 가산(면적)", a_add))
        e_add = _lookup_step(EMP_STEP, meta["employees"])
        if e_add: items.append(("규모 가산(직원수)", e_add))
        b_add = _lookup_step(BRANCH_STEP, meta["branches"])
        if b_add: items.append(("다지점 가산", b_add))

    for ex in meta["extras"]:
        items.append((ex, EXTRA_RULES[ex]))

    subtotal = sum(a for _, a in items)
    mult = URGENCY_MULTIPLIER.get(meta["urgency"], 1.0)
    mult_add = int((mult - 1.0) * subtotal)
    if mult_add: items.append((f"긴급도({meta['urgency']})", mult_add))

    service_total = round_to_10000(subtotal * mult)  # VAT 별도
    vat = round_to_10000(service_total * 0.1)
    grand_total = service_total + vat
    low = round_to_10000(service_total * 0.9)
    high = round_to_10000(service_total * 1.1)

    return {
        "service_total": service_total, "vat": vat, "grand_total": grand_total,
        "gov_fee": gov_fee, "items": items, "low": low, "high": high, "meta": meta,
    }

def format_fee_breakdown_full(est: Dict[str, Any]) -> str:
    lines = []
    meta = est["meta"]
    lines.append(f"- 추정 수임료(부가세 별도): {est['service_total']:,}원 (범위 {est['low']:,}원 ~ {est['high']:,}원)")
    for label, amt in est["items"]:
        sign = "+" if amt >= 0 else "-"
        lines.append(f"  · {label}: {amt:+,}원".replace("+", sign))
    lines.append(f"- 부가세(10%): {est['vat']:,}원")
    lines.append(f"- 예상 총 청구(부가세 포함): {est['grand_total']:,}원")
    if est["gov_fee"]:
        lines.append(f"- 관청 납부비용(예상): {est['gov_fee']:,}원 (별도)")
    basis = f"{meta['work_type']} / {meta['region']} / {meta['urgency']}"
    if meta['area_sqm']: basis += f" / 면적≈{int(meta['area_sqm'])}㎡"
    if meta['employees']: basis += f" / 직원{meta['employees']}명"
    if meta['branches']: basis += f" / 지점{meta['branches']}곳"
    lines.append(f"  · 기준: {basis}")
    lines.append("※ 금액은 서류 난이도·관할 보완·현장 실사 유무에 따라 변동 가능. 관청 수수료는 지자체/업종별 상이.")
    lines.append("※ 위 수임료는 기본 예시이며, 최종 수임료는 상담 후 결정됩니다.")
    return "\n".join(lines)

# ==============================
# 로그/알림
# ==============================
def log_chat(uid: str, stage: str, user_msg: str, bot_msg: str):
    if not CHATLOG_WEBHOOK_URL: return
    try:
        kst = timezone(timedelta(hours=9))
        payload = {
            "timestamp": datetime.now(kst).strftime("%Y-%m-%d %H:%M:%S"),
            "user_id": uid, "stage": stage,
            "user_msg": (user_msg or "")[:4000], "bot_msg": (bot_msg or "")[:4000],
            "token": WEBHOOK_SECRET,  # GAS 검증 토큰 포함
        }
        requests.post(CHATLOG_WEBHOOK_URL, json=payload, timeout=4)
    except Exception as e:
        print("[CHATLOG ERROR]", e)

def _solapi_headers():
    return {
        "Content-Type": "application/json; charset=utf-8",
        "Authorization": f"HMAC-SHA256 apiKey={SOLAPI_API_KEY}, date={int(time.time())}"
    }

def _solapi_send(payload: dict):
    url = "https://api.solapi.com/messages/v4/send"
    try:
        r = requests.post(url, json=payload, headers=_solapi_headers(), timeout=6)
        r.raise_for_status()
        return True, r.json()
    except Exception as e:
        return False, str(e)

def send_kakao_alert_via_solapi(to_phone: str, title: str, brief: str, timewin: str):
    if KAKAO_TEMPLATE_ID and KAKAO_SENDER_KEY:
        alrimtalk = {
            "messageType": "CTA",
            "kakaoOptions": {
                "pfId": KAKAO_SENDER_KEY,
                "templateId": KAKAO_TEMPLATE_ID,
                "variables": {
                    "#{title}": title,
                    "#{brief}": (brief or "")[:300],
                    "#{timewin}": timewin or "-",
                    "#{manager}": f"{ADMIN_NAME} {ADMIN_PHONE}",
                },
                "disableSms": True
            },
            "to": to_phone,
        }
        ok, res = _solapi_send({"messages": [alrimtalk]})
        if ok: return True, ("알림톡", res)

    if KAKAO_SENDER_KEY:
        friendtalk = {
            "messageType": "AT",
            "kakaoOptions": {"pfId": KAKAO_SENDER_KEY, "adFlag": False},
            "text": f"[{title}]\n요약: {brief}\n통화가능: {timewin or '-'}\n담당: {ADMIN_NAME} {ADMIN_PHONE}",
            "to": to_phone,
        }
        ok, res = _solapi_send({"messages": [friendtalk]})
        if ok: return True, ("친구톡", res)

    sender = SMS_SENDER_NUMBER or ADMIN_PHONE
    sms = {
        "messageType": "SMS",
        "from": sender,
        "text": f"[{title}] {brief} / 통화:{timewin or '-'} / 담당:{ADMIN_NAME} {ADMIN_PHONE}",
        "to": to_phone,
    }
    ok, res = _solapi_send({"messages": [sms]})
    if ok: return True, ("SMS", res)
    return False, ("FAIL", res)

def notify_admin(title: str, lead: Dict[str, Any]):
    try:
        if NOTIFY_WEBHOOK_URL:
            requests.post(NOTIFY_WEBHOOK_URL, json=lead, timeout=4)
    except Exception as e:
        print("[NOTIFY(GAS) ERROR]", e)

    try:
        if NOTIFY_PROVIDER == "SOLAPI" and SOLAPI_API_KEY and SOLAPI_API_SECRET:
            phone = lead.get("phone") or ADMIN_PHONE
            ok, info = send_kakao_alert_via_solapi(
                to_phone=phone, title=title,
                brief=lead.get("brief") or "-", timewin=lead.get("timewin") or "-"
            )
            print("[KAKAO ALERT]", ok, info[0])
        else:
            print("[KAKAO ALERT] provider not configured")
    except Exception as e:
        print("[KAKAO ALERT ERROR]", e)

# ==============================
# FastAPI
# ==============================
app = FastAPI()

@app.get("/health")
def health(): return {"ok": True}

WELCOME_TEXT = (
    "안녕하세요. 도움행정사사무소 도우미입니다.\n"
    "도움이 필요한 내용을 입력해주세요."
)

@app.post("/message")
async def kakao_message(req: Request):
    uid = "anon"
    try:
        data: Dict[str, Any] = await req.json()
        uid = get_user_id(data)
        user_input = (data.get("userRequest", {}).get("utterance") or "").strip()
        intent_name = (data.get("intent", {}) or {}).get("name", "").lower()

        # ✅ 첫 호출이면 무조건 웰컴(오픈빌더 시작블록을 스킬로 연결해야 호출됨)
        if uid not in SESSIONS:
            reset_session(uid)
            SESSIONS[uid]["welcomed"] = True
            return JSONResponse(content=respond(
                uid,
                WELCOME_TEXT,
                [q("견적 요청", "견적"), q("상담 예약", "상담 예약"), q("서류 체크리스트", "서류 체크리스트")],
                show_contact=False
            ))

        # ✅ 오픈빌더가 intent=welcome 으로 호출한 경우도 웰컴(중복 방지)
        if intent_name == "welcome" and not SESSIONS[uid].get("welcomed"):
            SESSIONS[uid]["welcomed"] = True
            return JSONResponse(content=respond(
                uid,
                WELCOME_TEXT,
                [q("견적 요청", "견적"), q("상담 예약", "상담 예약"), q("서류 체크리스트", "서류 체크리스트")],
                show_contact=False
            ))

        # 진행
        SESSIONS[uid]["last_user_msg"] = user_input
        stage = SESSIONS[uid]["stage"]

        # ★ '상담 예약' 직행: 정확 매칭 시 바로 QUALIFY
        if user_input == "상담 예약":
            to_stage(uid, "QUALIFY")
            text = (
                "빠르게 도와드리겠습니다. 핵심만 확인하겠습니다.\n"
                "1) 업무 종류/지역\n2) 희망 기한(당일/48시간/급함/보통/여유)\n"
                "3) 면적(평/㎡), 직원수, 지점수(해당 시)\n"
                "4) 옵션(현장동행/주말/야간/도면작성/서류발급/급행)\n\n"
                "예: 식품제조가공업 허가/서울 강남구, 급함, 120㎡, 직원 6명, 지점 2곳, 도면작성, 급행"
            )
            return JSONResponse(content=respond(
                uid, text,
                [q("연락처 남기기", "연락처 남기기"), q("서류 체크리스트", "서류 체크리스트"), q("비용 자세히", "상세 비용 가이드")],
                show_contact=True
            ))

        # 번호 직접 요청 → 항상 노출
        if user_input in ["전화번호 알려줘", "전화 번호 알려줘", "번호 알려줘"]:
            masked = f"{ADMIN_PHONE[:3]}-{ADMIN_PHONE[3:7]}-{ADMIN_PHONE[7:]}"
            return JSONResponse(content=respond(
                uid,
                f"{ADMIN_NAME} 연락처: {masked}\n통화 연결 원하시면 '지금 통화 연결'을 눌러주세요.",
                [q("지금 통화 연결", "지금 통화 연결"), q("상담 예약", "상담 예약")],
                show_contact=True, always=True
            ))

        # 온보딩 → 카드 숨김
        if user_input in ["안녕", "안녕하세요", "시작", "도움", "문의", "상담"]:
            text = (
                "무엇을 도와드릴까요?\n"
                "- 예: 일반음식점 영업신고/아산시, 급함, 30평, 직원 6명, 현장동행\n"
                "빠르게 진행하시려면 아래에서 선택하세요."
            )
            return JSONResponse(content=respond(
                uid, text,
                [q("견적 요청", "견적"), q("상담 예약", "상담 예약"), q("서류 체크리스트", "서류 체크리스트")],
                show_contact=False
            ))

        # 전환 트리거 → QUALIFY + 1회 노출
        if any(k in user_input for k in ["견적", "상담", "의뢰", "맡길래", "대행", "예약"]):
            to_stage(uid, "QUALIFY")
            text = (
                "빠르게 도와드리겠습니다. 핵심만 확인하겠습니다.\n"
                "1) 업무 종류/지역\n2) 희망 기한(당일/48시간/급함/보통/여유)\n"
                "3) 면적(평/㎡), 직원수, 지점수(해당 시)\n"
                "4) 옵션(현장동행/주말/야간/도면작성/서류발급/급행)\n\n"
                "예: 식품제조가공업 허가/서울 강남구, 급함, 120㎡, 직원 6명, 지점 2곳, 도면작성, 급행"
            )
            return JSONResponse(content=respond(
                uid, text,
                [q("예시 보기", "예시 보기"), q("연락처 남기기", "연락처 남기기")],
                show_contact=True
            ))

        # 단계별
        if stage == "QUALIFY":
            put_lead(uid, brief=user_input)
            to_stage(uid, "OFFER")

            est = estimate_fee_from_brief_full(user_input)
            breakdown = format_fee_breakdown_full(est)
            text = (
                f"접수 내용 요약: {user_input}\n\n{breakdown}\n\n"
                "진행 원하시면 '이름/휴대폰/통화 시간대'를 남겨주세요."
            )
            return JSONResponse(content=respond(
                uid, text,
                [q("연락처 남기기", "연락처 남기기"), q("서류 체크리스트", "서류 체크리스트"), q("비용 자세히", "상세 비용 가이드")],
                show_contact=True
            ))

        if stage == "OFFER":
            if "체크리스트" in user_input:
                to_stage(uid, "ANSWER")
                return JSONResponse(content=respond(
                    uid,
                    "기본 서류 체크리스트(예시)\n- 신분증 사본\n- 임대차계약서/소유증명\n- 사업자등록증(해당 시)\n- 도면/시설 사진(해당 시)\n\n"
                    "계속 진행하시겠습니까? 연락처를 남겨주세요.",
                    [q("연락처 남기기", "연락처 남기기")],
                    show_contact=True
                ))
            if "비용" in user_input or "가이드" in user_input:
                brief0 = SESSIONS.get(uid, {}).get("lead", {}).get("brief", user_input)
                est = estimate_fee_from_brief_full(brief0)
                breakdown = format_fee_breakdown_full(est)
                return JSONResponse(content=respond(
                    uid, "수임료 가이드(추정)\n" + breakdown,
                    [q("연락처 남기기", "연락처 남기기"), q("상담 예약", "상담 예약")],
                    show_contact=True
                ))

            if user_input in ["연락처 남기기", "연락처 남길게", "연락처"]:
                return JSONResponse(content=respond(
                    uid,
                    "연락처를 아래 형식으로 남겨주세요.\n예) 이름 성명, 010-0000-0000, 내일 10~12시",
                    [],
                    show_contact=True
                ))

            name, phone, timewin = extract_contact(user_input)
            if not phone:
                return JSONResponse(content=respond(
                    uid,
                    "형식 예시: 이름 성명, 010-0000-0000, 내일 10~12시",
                    [q("다시 입력", "연락처 남기기")],
                    show_contact=True
                ))
            put_lead(uid, name=name, phone=phone, timewin=timewin)
            to_stage(uid, "CAPTURE")
            return JSONResponse(content=respond(
                uid,
                f"확인: {name or '-'} / {phone} / {timewin or '미지정'}\n"
                "개인정보 동의(필수): 상담·견적 안내 목적, 1년 보관. 동의하시면 '동의' 입력.",
                [q("동의", "동의"), q("동의 안함", "동의 안함")],
                show_contact=True
            ))

        if stage == "CAPTURE":
            if "동의" in user_input:
                to_stage(uid, "CONFIRM")
                lead = SESSIONS[uid]["lead"]
                try:
                    if CRM_WEBHOOK_URL:
                        payload = {**lead, "user_id": uid, "stage": "CONFIRM", "token": WEBHOOK_SECRET}
                        requests.post(CRM_WEBHOOK_URL, json=payload, timeout=5)
                    notify_admin("상담 요청 접수", lead)
                except Exception as e:
                    print("[LEAD/NOTIFY ERROR]", e)

                return JSONResponse(content=respond(
                    uid,
                    "접수 완료. 담당자가 연락드리겠습니다.",
                    [q("지금 전화 원함", "지금 통화 연결"), q("카톡 진행", "카톡 진행")],
                    show_contact=True
                ))
            else:
                to_stage(uid, "OFFER")
                return JSONResponse(content=respond(
                    uid,
                    "동의가 없으면 연락드릴 수 없습니다.",
                    [q("동의", "동의"), q("익명 문의", "비용 자세히")],
                    show_contact=True
                ))

        if stage == "CONFIRM":
            to_stage(uid, "ANSWER")
            return JSONResponse(content=respond(
                uid,
                "감사합니다. 진행하겠습니다.",
                [q("진행 현황", "진행 상황 알려줘"), q("견적서", "견적서 발급")],
                show_contact=True
            ))

        # 기본 정보응답(카드 숨김)
        reply_text = await safe_answer(user_input)
        reply_text += "\n\n—\n지금 바로 맡기시겠습니까?"
        return JSONResponse(content=respond(
            uid, reply_text,
            [q("견적 요청", "견적"), q("상담 예약", "상담 예약"), q("서류 체크리스트", "서류 체크리스트")],
            show_contact=False
        ))

    except openai.AuthenticationError:
        return JSONResponse(content=respond(
            uid, "지금은 상담 안내만 가능해요. 아래에서 선택해 주세요.",
            [q("견적 요청", "견적"), q("상담 예약", "상담 예약")],
            show_contact=False
        ))
    except openai.RateLimitError:
        return JSONResponse(content=respond(
            uid, "잠시 후 다시 시도해 주세요.(호출 한도) 아래에서 바로 진행 가능합니다.",
            [q("견적 요청", "견적"), q("상담 예약", "상담 예약")],
            show_contact=False
        ))
    except openai.APIError:
        return JSONResponse(content=respond(
            uid, "현재 응답 지연이 있어요. 아래에서 바로 진행 가능합니다.",
            [q("견적 요청", "견적"), q("상담 예약", "상담 예약")],
            show_contact=False
        ))
    except Exception:
        return JSONResponse(content=respond(
            uid, "일시적 오류입니다. 아래에서 바로 진행 가능합니다.",
            [q("견적 요청", "견적"), q("상담 예약", "상담 예약")],
            show_contact=False
        ))

# ==============================
# 연락처 파싱(맨 아래)
# ==============================
def extract_contact(text: str):
    name = phone = timewin = None
    m = re.search(r"(이름\s*)?([가-힣]{2,4})", text)
    if m: name = m.group(2)
    p = re.search(r"(01[016789]-?\d{3,4}-?\d{4})", text)
    if p: phone = p.group(1).replace("-", "")
    t = re.search(r"(\d{1,2}\s*~\s*\d{1,2}시|오늘|내일|모레|오전|오후)", text)
    if t: timewin = t.group(1)
    return name, phone, timewin
