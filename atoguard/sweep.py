"""임계값별 탐지율·오탐을 시드 5개로 반복해서 재고 그래프로 그린다.

    python -m atoguard.sweep

점수(model_score, session_score)는 시드마다 한 번만 계산하고, 판정(decide)만
임계값을 바꿔 가며 다시 한다. 결과는 reports/threshold_sweep.{csv,md,png}.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import risk as R
from .pipeline import evaluate, run

SEEDS = (7, 11, 23, 42, 99)
LOGIN_GRID = np.round(np.arange(0.90, 0.9951, 0.005), 3)
SESSION_GRID = np.round(np.arange(0.80, 0.9951, 0.01), 3)
FP_BUDGET = 0.03  # 정상 로그인 추가 인증 합계 상한


def sweep(scored: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """시드별로 점수가 붙은 df를 받아 임계값마다 지표를 모은다.

    login: 로그인 추가 인증 임계값만 바꾸고, 세션 확인을 뺀 로그인 시점 판정으로 잰다.
    session: 로그인 임계값은 운영값으로 두고 세션 임계값을 바꿔 전체 판정으로 잰다.
    """
    rows = []
    for seed, df in scored.items():
        for t in LOGIN_GRID:
            r = evaluate(R.decide(df, step_up=t))
            rows.append(dict(sweep="login", seed=seed, threshold=t,
                             caught=r["login_only_attack_caught"],
                             ato_caught=r["login_only_ato_caught"],
                             normal_step_up=r["login_only_normal_step_up"]))
        for t in SESSION_GRID:
            r = evaluate(R.decide(df, session_step_up=t))
            rows.append(dict(sweep="session", seed=seed, threshold=t,
                             caught=r["attack_caught_rate"],
                             ato_caught=r["ato_success_caught"],
                             normal_step_up=r["normal_step_up_rate"]))
    return pd.DataFrame(rows)


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    """시드 평균과 최소·최대를 임계값별로 낸다."""
    g = res.groupby(["sweep", "threshold"])[["caught", "ato_caught", "normal_step_up"]]
    out = g.mean().add_suffix("_mean").join(g.min().add_suffix("_min")).join(g.max().add_suffix("_max"))
    return out.reset_index()


def _pyplot():
    """matplotlib.pyplot을 불러온다.

    일부 macOS에서는 system_profiler가 글꼴 목록(_items) 없이 응답해서 matplotlib 3.11이
    처음 글꼴 캐시를 만들 때 KeyError로 죽는다. 그 경우에만 빈 목록으로 바꿔 준다.
    """
    import plistlib
    import subprocess

    import matplotlib
    matplotlib.use("Agg")
    real = subprocess.check_output

    def check_output(cmd, *args, **kwargs):
        out = real(cmd, *args, **kwargs)
        if list(cmd[:1]) == ["system_profiler"] and b"_items" not in out:
            return plistlib.dumps([{"_items": []}])
        return out

    subprocess.check_output = check_output
    try:
        import matplotlib.pyplot as plt
    finally:
        subprocess.check_output = real
    return plt


def plot(summary: pd.DataFrame, path: Path) -> None:
    plt = _pyplot()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    panels = (("login", R.STEP_UP, "Login step-up threshold (session check off)"),
              ("session", R.SESSION_STEP_UP, "Session step-up threshold (login at 0.97)"))
    for ax, (name, chosen, title) in zip(axes, panels):
        s = summary[summary.sweep == name]
        x = s.threshold
        for col, label, color in (("caught", "attacks caught", "tab:blue"),
                                  ("ato_caught", "targeted ATO caught", "tab:green")):
            ax.plot(x, s[f"{col}_mean"], color=color, label=label)
            ax.fill_between(x, s[f"{col}_min"], s[f"{col}_max"], color=color, alpha=0.15)
        ax.set_ylabel("detection rate")
        ax.set_ylim(0.6, 1.01)
        ax.set_xlabel("threshold")
        ax.set_title(title)
        ax.axvline(chosen, color="gray", ls="--", lw=1)
        fp = ax.twinx()
        fp.plot(x, s.normal_step_up_mean * 100, color="tab:red", label="normal step-up (%)")
        fp.fill_between(x, s.normal_step_up_min * 100, s.normal_step_up_max * 100,
                        color="tab:red", alpha=0.15)
        fp.axhline(FP_BUDGET * 100, color="tab:red", ls=":", lw=1)
        fp.set_ylabel("normal logins stepped up (%)")
        fp.set_ylim(0, 10)
        lines = ax.get_legend_handles_labels()
        lines2 = fp.get_legend_handles_labels()
        ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], loc="lower left", fontsize=8)
    fig.suptitle(f"Threshold sweep, {len(SEEDS)} seeds (line = mean, band = min-max, "
                 f"dashed = chosen, dotted = {FP_BUDGET:.0%} budget)", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_markdown(summary: pd.DataFrame, path: Path) -> None:
    pct = lambda v: f"{v:.1%}"
    lines = ["# 임계값 스윕 (합성 데이터, 시드 " + ", ".join(map(str, SEEDS)) + ")", "",
             "시드별로 점수는 한 번만 계산하고 판정 임계값만 바꿨다. 값은 시드 평균(최소~최대).", "",
             "![threshold sweep](threshold_sweep.png)", ""]
    for name, chosen, title in (("login", R.STEP_UP, "로그인 추가 인증 임계값 (세션 확인 제외)"),
                                ("session", R.SESSION_STEP_UP, "세션 확인 임계값 (로그인 임계값 0.97 고정)")):
        lines += [f"## {title}", "",
                  "| 임계값 | 탐지율 | 표적 탈취 | 정상 추가 인증 |", "|---|---|---|---|"]
        for r in summary[summary.sweep == name].itertuples():
            mark = " ← 운영값" if np.isclose(r.threshold, chosen) else ""
            lines.append(f"| {r.threshold:.3f}{mark} | {pct(r.caught_mean)} "
                         f"| {pct(r.ato_caught_mean)} ({pct(r.ato_caught_min)}~{pct(r.ato_caught_max)}) "
                         f"| {pct(r.normal_step_up_mean)} ({pct(r.normal_step_up_min)}~"
                         f"{pct(r.normal_step_up_max)}) |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    out = Path("reports")
    cache = out / "threshold_sweep.csv"
    if cache.exists() and "--rerun" not in __import__("sys").argv:
        res = pd.read_csv(cache)  # 그래프만 다시 그릴 때. 새로 재려면 --rerun
    else:
        res = sweep({s: run(seed=s) for s in SEEDS})
    summary = summarize(res)
    out.mkdir(exist_ok=True)
    res.to_csv(cache, index=False)
    plot(summary, out / "threshold_sweep.png")
    write_markdown(summary, out / "threshold_sweep.md")
    print(summary.to_string(index=False))
