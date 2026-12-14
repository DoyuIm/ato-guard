"""운영자용 요약. Claude나 Gemini API 키가 있으면 LLM으로 다듬고, 없으면 템플릿만 쓴다.

키는 환경 변수나 저장소 루트의 .env 파일에서 읽는다(.env.example 참고, .env는 git에 올라가지 않음).
  ANTHROPIC_API_KEY  Claude (모델: CLAUDE_MODEL, 기본 claude-opus-5-5)
  GEMINI_API_KEY     Gemini (모델: GEMINI_MODEL, 기본 gemini-3.5-flash)
  LLM_PROVIDER       auto(기본) | claude | gemini | template
auto는 키가 있는 순서대로 Claude → Gemini를 시도하고, 앞이 실패하면(키 만료 등) 다음으로 넘어간다.
모두 실패하면 이유를 경고로 남기고 템플릿 요약을 쓴다.
"""
from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

# 셸에서 이미 export한 값이 .env보다 우선한다.
load_dotenv(Path(__file__).resolve().parents[1] / ".env")
log = logging.getLogger(__name__)

ACTION_KO = {"password_change": "비밀번호 변경", "points_redeem": "포인트 사용",
             "contact_change": "연락처 변경"}
RULE_KO = {"known_bad_ip": "악성 IP 목록에 있음", "ip_fail_burst": "같은 IP에서 실패 급증",
           "ip_many_accounts": "같은 IP로 여러 계정 시도", "datacenter_ip": "데이터센터 IP",
           "device_unverified": "등록된 기기 ID인데 기기 증명 없음(위조 의심)"}


def evidence(row) -> list[str]:
    """판정 근거를 사람이 읽을 수 있는 문장 조각으로 모은다."""
    e = [RULE_KO[h] for h in str(row.rule_hits).split(",") if h in RULE_KO]
    if row.new_country:
        e.append(f"처음 보는 국가({row.country})")
    elif row.new_city:
        e.append(f"처음 보는 지역({row.city})")
    if row.new_device:
        e.append(f"처음 보는 기기({row.ua})")
    if row.ua_mismatch:
        e.append("평소와 다른 기기 종류")
    if row.hour_dev >= 6:
        e.append(f"평소와 {row.hour_dev:.0f}시간 어긋난 시각({row.ts:%H:%M})")
    if row.speed_kmh > 900:
        e.append(f"직전 로그인 대비 시속 {row.speed_kmh:,.0f}km 이동(물리적으로 불가능)")
    if row.acct_fails_1h:
        e.append(f"최근 1시간 실패 {row.acct_fails_1h}회")
    if row.action in ACTION_KO:
        e.append(f"로그인 직후 {ACTION_KO[row.action]} 시도")
    if getattr(row, "decision", "") == "step_up_session":
        e.append(f"로그인 후 {row.pages_before_account:.0f}페이지·{row.secs_to_account:.0f}초 만에 "
                 f"계정 페이지 진입(평소보다 {'빠름' if row.s_secs_vs_usual < 0 else '느림'})")
    return e


def template_summary(row) -> str:
    parts = evidence(row) or ["뚜렷한 단일 근거 없이 여러 특징이 조금씩 벗어남"]
    return (f"[{row.decision}] 계정 {row.user_id}, 위험도 {row.risk:.3f}: "
            + ", ".join(parts) + ".")


SYSTEM = ("보안 운영자에게 보여줄 로그인 이상 징후 요약을 한국어 한두 문장으로 쓴다. "
          "주어진 근거에 없는 내용은 추가하지 않는다. 판정 이름과 계정 ID는 그대로 둔다. "
          "근거 항목은 하나도 빠뜨리지 않는다. 비슷해 보이는 항목(예: '처음 보는 기기'와 "
          "'평소와 다른 기기 종류')도 합치지 말고 각각 적는다. "
          "숫자는 근거에 적힌 값 그대로 쓴다. 마크다운(굵은 글씨, 목록, 코드 표시)은 쓰지 않는다.")
# 거절(refusal) 시 서버가 다른 모델로 다시 돌려 주는 fallbacks를 지원하는 Claude 모델
CLAUDE_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5",
                          "claude-opus-5", "claude-sonnet-5-5"}
_claude_client = None
_disabled: set[str] = set()  # 키가 거부된 요약기. 같은 프로세스에서 다시 시도하지 않는다.


def providers() -> list[str]:
    """시도할 요약기 순서. 예: ["claude", "gemini"]. 비어 있으면 템플릿만 쓴다."""
    choice = os.environ.get("LLM_PROVIDER", "auto").strip().lower()
    if choice == "template":
        return []
    if choice in ("claude", "gemini"):
        return [choice]
    return [p for p, key in (("claude", "ANTHROPIC_API_KEY"), ("gemini", "GEMINI_API_KEY"))
            if os.environ.get(key) and p not in _disabled]


def provider_label() -> str:
    names = {"claude": f"Claude ({os.environ.get('CLAUDE_MODEL', 'claude-opus-5-5')})",
             "gemini": f"Gemini ({os.environ.get('GEMINI_MODEL', 'gemini-3.5-flash')})"}
    order = providers()
    return " → ".join(names[p] for p in order) + " → 템플릿" if order else "템플릿(LLM 키 없음)"


def llm_summary(row) -> str:
    """설정된 LLM으로 한두 문장 요약을 만든다. 모두 실패하면 템플릿으로 대신한다."""
    base = template_summary(row)
    for p in providers():
        text = _claude(base) if p == "claude" else _gemini(base)
        if text:
            return text
    return base


def _claude(base: str) -> str | None:
    import anthropic

    global _claude_client
    if _claude_client is None:
        _claude_client = anthropic.Anthropic(timeout=30.0, max_retries=1)
    model = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")
    params = dict(model=model, max_tokens=2048, system=SYSTEM,
                  output_config={"effort": "low"},  # 짧은 요약이라 낮은 effort로 충분
                  messages=[{"role": "user", "content": "근거: " + base}])
    try:
        if model in CLAUDE_FALLBACK_MODELS:
            resp = _claude_client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params)
        else:
            resp = _claude_client.messages.create(**params)
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError):
        _disabled.add("claude")
        log.warning("Claude API 키가 거부됐습니다(만료되었거나 올바르지 않음). 이번 실행에서는 Claude를 건너뜁니다.")
        return None
    except anthropic.RateLimitError:
        log.warning("Claude API 사용량 한도에 걸렸습니다. 템플릿 요약을 씁니다.")
        return None
    except anthropic.APIStatusError as e:
        log.warning("Claude API 오류 %s: %s. 템플릿 요약을 씁니다.", e.status_code, e.message)
        return None
    except anthropic.APIConnectionError:
        log.warning("Claude API에 연결하지 못했습니다. 템플릿 요약을 씁니다.")
        return None
    if resp.stop_reason != "end_turn":  # refusal, max_tokens 등
        log.warning("Claude 응답이 완료되지 않았습니다(%s). 템플릿 요약을 씁니다.", resp.stop_reason)
        return None
    return "".join(b.text for b in resp.content if b.type == "text").strip() or None


def _gemini(base: str) -> str | None:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        log.warning("GEMINI_API_KEY가 없습니다. 템플릿 요약을 씁니다.")
        return None
    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps({"systemInstruction": {"parts": [{"text": SYSTEM}]},
                         "contents": [{"parts": [{"text": "근거: " + base}]}]}).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": key})
    try:
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    body = json.load(resp)
                break
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    detail = e.read().decode(errors="replace")
                    if "PerDay" in detail:  # 하루 한도는 기다려도 풀리지 않는다
                        _disabled.add("gemini")
                        log.warning("Gemini 하루 요청 한도를 다 썼습니다(무료 티어는 모델별 하루 20건 등). "
                                    "이번 실행에서는 Gemini를 건너뜁니다.")
                        return None
                # 503(일시 과부하)·429(분당 요청 한도)는 기다렸다가 다시 시도한다.
                if e.code not in (429, 503) or attempt == 2:
                    raise
                time.sleep((10 if e.code == 429 else 2) * (attempt + 1))
        return body["candidates"][0]["content"]["parts"][0]["text"].strip() or None
    except urllib.error.HTTPError as e:
        if e.code in (400, 401, 403):
            _disabled.add("gemini")
            log.warning("Gemini API가 요청을 거부했습니다(%s). GEMINI_API_KEY를 확인하세요. "
                        "이번 실행에서는 Gemini를 건너뜁니다.", e.code)
        else:
            log.warning("Gemini API 오류 %s. 템플릿 요약을 씁니다.", e.code)
    except (urllib.error.URLError, TimeoutError):
        log.warning("Gemini API에 연결하지 못했습니다. 템플릿 요약을 씁니다.")
    except (KeyError, IndexError, json.JSONDecodeError):
        log.warning("Gemini 응답 형식이 예상과 다릅니다. 템플릿 요약을 씁니다.")
    return None
