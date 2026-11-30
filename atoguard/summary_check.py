"""LLM 운영자 요약을 규칙으로 검사한다. 판정 근거를 지어내거나 빠뜨리지 않는지 본다.

    python -m atoguard.summary_check            # Claude·Gemini 각 20건 → reports/summary_check.md
    python -m atoguard.summary_check --n 10 --providers gemini

LLM으로 채점하지 않고 규칙으로만 검사한다(같은 입력이면 같은 결과, 채점 비용 없음).
  지어낸 숫자   요약에 근거에 없는 숫자가 있는가(위험도·시각·횟수·속도를 바꾸거나 만들어 냄)
  근거 누락     근거 항목마다 핵심 단어(괄호 안 값, 숫자, 규칙 이름)가 요약에 남아 있는가
  식별자        계정 ID와 판정이 그대로 있는가
  형식          두 문장 이내인가, 마크다운(**, ` 등)을 쓰지 않았는가
API를 실제로 부르므로 비용이 든다(Claude 기본 20건 기준 수십 원 수준).
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import pandas as pd

from . import summarize as S
from .dashboard_data import DECISION_KO
from .pipeline import SPLIT, run

NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
# 괄호 값·숫자가 없는 근거는 이 단어로 확인한다. 같은 뜻의 다른 표현도 인정한다.
KEYWORDS = {"악성": "악성", "실패": "실패", "여러 계정": "여러 계정", "데이터센터": "데이터센터",
            "기기 종류": "기기 종류|다른 종류|종류가 다른", "불가능": "불가능", "빠름": "빠름|빠르", "느림": "느림|느리"}


def _numbers(text: str) -> set[str]:
    text = re.sub(r"u\d{4}(?!\d)", " ", text)  # 계정 ID 안의 숫자는 빼고 본다
    return {n.replace(",", "").rstrip(".") for n in NUM.findall(text)}


def evidence_keys(item: str) -> list[str]:
    """근거 한 줄에서 요약에 꼭 남아야 할 단어들."""
    keys = [k.strip() for inside in re.findall(r"\(([^)]*)\)", item) for k in inside.split(",")]
    keys = [k for k in keys if k and not k.startswith("평소") and k not in ("물리적으로 불가능",)]
    keys += sorted(_numbers(re.sub(r"\([^)]*\)", " ", item)))
    if not keys:
        keys = [KEYWORDS[w] for w in KEYWORDS if w in item][:1]
    return keys


def check(row, text: str) -> dict:
    base = S.template_summary(row)
    items = S.evidence(row)
    flat = text.replace(",", "")
    covered = [all(re.search(k.replace(",", ""), flat) for k in evidence_keys(i)) for i in items]
    invented = sorted(_numbers(text) - _numbers(base))
    sentences = len(re.findall(r"[.!?。](?:\s|$)", text.strip()))
    return dict(
        invented_numbers=", ".join(invented),
        coverage=sum(covered) / len(covered) if covered else 1.0,
        missing=" / ".join(i for i, c in zip(items, covered) if not c),
        keeps_ids=row.user_id in text and (row.decision in text or DECISION_KO[row.decision] in text),
        markdown=bool(re.search(r"\*\*|`|^#|^\s*[-*] ", text, re.M)),
        too_long=sentences > 2,
        chars=len(text),
    )


def sample(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """섀도 기간에 통과가 아닌 성공 로그인을 판정·정상/공격별로 고르게 뽑는다."""
    t = df[(df.ts >= SPLIT) & df.success & (df.decision != "allow")]
    groups = list(t.groupby(["decision", "label"]))
    per = max(1, n // len(groups))
    picked = pd.concat([g.sample(min(per, len(g)), random_state=seed) for _, g in groups])
    rest = t.drop(picked.index)
    if len(picked) < n:
        picked = pd.concat([picked, rest.sample(min(n - len(picked), len(rest)), random_state=seed)])
    return picked.head(n)


def run_check(rows: pd.DataFrame, providers: list[str]) -> pd.DataFrame:
    call = {"claude": S._claude, "gemini": S._gemini}
    out = []
    for p in providers:
        for r in rows.itertuples():
            if p in S._disabled:  # 키 거부·하루 한도로 막힌 요약기는 더 부르지 않는다
                out.append(dict(provider=p, user_id=r.user_id, decision=r.decision, attack=r.attack_type,
                                base=S.template_summary(r), summary="", ok=False, secs=0.0))
                continue
            base = S.template_summary(r)
            t0 = time.time()
            text = call[p](base)
            rec = dict(provider=p, user_id=r.user_id, decision=r.decision, attack=r.attack_type,
                       base=base, summary=text or "", ok=bool(text), secs=time.time() - t0)
            if text:
                rec |= check(r, text)
            out.append(rec)
    return pd.DataFrame(out)


def write_report(res: pd.DataFrame, path: Path, note: str = "") -> None:
    res = res.copy()  # CSV에서 다시 읽은 값(문자열·빈칸)도 처리한다
    as_bool = lambda col, empty: res[col].map(
        lambda v: empty if v in ("", None) or (isinstance(v, float) and pd.isna(v)) else v in (True, "True"))
    res["ok"] = as_bool("ok", False)
    res["coverage"] = pd.to_numeric(res.get("coverage"), errors="coerce").fillna(1.0)
    for col in ("invented_numbers", "missing"):
        res[col] = res[col].fillna("").astype(str).replace("nan", "") if col in res else ""
    for col, empty in (("keeps_ids", True), ("too_long", False), ("markdown", False)):
        res[col] = as_bool(col, empty) if col in res else empty
    lines = ["# LLM 운영자 요약 검사", "", note, "",
             "| 요약기 | 응답 성공 | 평균 시간 | 지어낸 숫자 | 근거 전부 유지 | 근거 유지율 | ID·판정 유지 "
             "| 두 문장 초과 | 마크다운 |", "|---|---|---|---|---|---|---|---|---|"]
    for p, g in res.groupby("provider", sort=False):
        ok = g[g.ok]
        pct = lambda s: f"{s.mean():.0%}" if len(s) else "-"
        lines.append(
            f"| {p} | {g.ok.sum()}/{len(g)} | {g.secs.mean():.1f}초 "
            f"| {pct(ok.invented_numbers != '')} | {pct(ok.coverage == 1)} | {pct(ok.coverage)} "
            f"| {pct(ok.keeps_ids)} | {pct(ok.too_long)} | {pct(ok.markdown)} |")
    bad = res[res.ok & ((res.invented_numbers != "") | (res.coverage < 1) | ~res.keeps_ids
                        | res.too_long | res.markdown)]
    lines += ["", f"## 문제가 있었던 요약 ({len(bad)}건)", ""]
    for r in bad.itertuples():
        issues = [f"지어낸 숫자 {r.invented_numbers}" if r.invented_numbers else "",
                  f"빠진 근거: {r.missing}" if r.coverage < 1 else "",
                  "ID·판정 없음" if not r.keeps_ids else "", "두 문장 초과" if r.too_long else "",
                  "마크다운" if r.markdown else ""]
        lines += [f"- **{r.provider}** · {', '.join(i for i in issues if i)}",
                  f"  - 근거: {r.base}", f"  - 요약: {r.summary}"]
    failed = res[~res.ok]
    if len(failed):
        lines += ["", f"응답 실패 {len(failed)}건은 템플릿 요약으로 대체됐다(경고 로그 참고)."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.WARNING, format="경고: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--providers", nargs="+", default=["claude", "gemini"])
    ap.add_argument("--out", default="reports/summary_check.md")
    a = ap.parse_args()
    import os
    models = {"claude": os.environ.get("CLAUDE_MODEL", "claude-opus-5-5"),
              "gemini": os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")}
    res = run_check(sample(run(), a.n), a.providers)
    note = ("합성 데이터 기본 시드에서 판정·정상/공격별로 고르게 뽑은 " f"{a.n}건. 모델: "
            + ", ".join(f"{p} = {models[p]}" for p in a.providers))
    res.to_csv(Path(a.out).with_suffix(".csv"), index=False)
    write_report(res, Path(a.out), note)
    print(Path(a.out).read_text())
