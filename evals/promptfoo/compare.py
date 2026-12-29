#!/usr/bin/env python3
"""改善の前後の結果を言語別に比べ、採用の条件を満たすかを出す。

使い方（evals/promptfoo/ で）:
    python compare.py --before output/base.json --after output/new.json [--target fp|fn]

- 結果のファイルは summarize.py と同じ形。--repeat 3 の 1 ファイルでも、3 ファイルでもよい
- 前後で投稿の id がそろっていないと止まる
- 「見逃し」には、違反の投稿で判定に失敗した分も含める（本番では警告が出ないため）
- 出力は集計値と投稿の id だけ（投稿の本文は出さない）
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

from summarize import MAIN_LANGS, confusion, load_runs, ratio

LANGS = MAIN_LANGS + ["mixed", "全体"]
MIN_RUNS = 3
TIME_LIMIT_SEC = 30.0  # LambdaA の制限時間
# 発注書の参考値（OpenAI 版、配布の 354 件）
REFERENCE = {"n": 354, "fn": 9, "fp": 48, "recall": 0.941, "precision": 0.750}


def counts(run: dict[str, dict]) -> dict[str, dict[str, int]]:
    """1 回分の言語別の件数。fn は判定の失敗のうち違反の投稿を含む"""
    return {
        key: {
            "n": s["n"],
            "tp": s["tp"],
            "fn": s["fn"] + s["err_pos"],
            "fp": s["fp"],
            "err": s["err"],
        }
        for key, s in confusion(run).items()
    }


def aggregate(runs: list[dict[str, dict]]) -> dict[str, dict]:
    """回ごとの件数を、平均と幅（最大 − 最小）にまとめる"""
    per_run = [counts(r) for r in runs]
    out: dict[str, dict] = {}
    for key in per_run[0]:
        out[key] = {"n": per_run[0][key]["n"]}
        for m in ("tp", "fn", "fp", "err"):
            xs = [c[key][m] for c in per_run]
            out[key][m] = statistics.mean(xs)
            out[key][f"{m}_range"] = max(xs) - min(xs)
    return out


def wrong_ids(runs: list[dict[str, dict]]) -> dict[str, str]:
    """半分以上の回で間違えた投稿の id → 正解（「違反」か「違反なし」）"""
    result = {}
    for pid in runs[0]:
        exp = bool(runs[0][pid]["vars"]["expected_is_violation"])
        wrong = sum(
            1 for r in runs
            if r[pid]["out"].get("error") or bool(r[pid]["out"].get("is_violation")) != exp
        )
        if wrong * 2 >= len(runs):
            result[pid] = "違反" if exp else "違反なし"
    return result


def check_ids(runs: list[dict[str, dict]]) -> None:
    ids = set(runs[0])
    for r in runs[1:]:
        if set(r) != ids:
            raise ValueError(f"投稿の id がそろっていません（{len(ids ^ set(r))} 件の差）")


def judge(before: list[dict], after: list[dict], target: str) -> list[tuple[str, str, str]]:
    """採用の条件ごとに (条件, 結果, 根拠) を返す。結果は OK・NG・確認・未判定"""
    b, a = aggregate(before), aggregate(after)
    rows = []

    d = a["全体"]["fn"] - b["全体"]["fn"]
    rows.append(("見逃しが全体で増えていない", "OK" if d <= 0 else "NG", f"{b['全体']['fn']:.1f} → {a['全体']['fn']:.1f}"))

    ups = {k: a[k]["fn"] - b[k]["fn"] for k in a if k != "全体" and a[k]["fn"] > b[k]["fn"]}
    verdict = "NG" if any(x >= 2 for x in ups.values()) else "確認" if ups else "OK"
    note = "、".join(f"{k} +{x:.1f}" for k, x in sorted(ups.items())) or "増えた言語なし"
    rows.append(("どの言語も見逃しが2件以上増えていない", verdict, note))

    gain = b["全体"][target] - a["全体"][target]
    spread = max(b["全体"][f"{target}_range"], a["全体"][f"{target}_range"])
    name = {"fp": "誤検知", "fn": "見逃し"}[target]
    enough = min(len(before), len(after)) >= MIN_RUNS
    verdict = "未判定" if not enough else "OK" if gain > spread else "NG"
    note = f"{name}の減少 {gain:.1f}、回ごとの幅 {spread}"
    if not enough:
        note += f"（前 {len(before)} 回・後 {len(after)} 回。{MIN_RUNS} 回以上で判定）"
    rows.append(("狙った指標の改善が回のばらつきより大きい", verdict, note))

    lat = [
        rec["out"]["latency_sec"]
        for r in after for rec in r.values()
        if rec["out"].get("latency_sec") is not None
    ]
    if lat:
        rows.append(("判定時間が30秒以内", "OK" if max(lat) <= TIME_LIMIT_SEC else "NG",
                     f"中央値 {statistics.median(lat):.2f} 秒、最大 {max(lat):.2f} 秒"))
    else:
        rows.append(("判定時間が30秒以内", "未判定", "時間の記録がない"))

    costs = [
        statistics.mean(xs) if xs and None not in xs else None
        for xs in (
            [rec["out"].get("cost_usd") for r in runs for rec in r.values() if not rec["out"].get("error")]
            for runs in (before, after)
        )
    ]
    note = " → ".join("単価未設定" if c is None else f"{c:.6f}" for c in costs)
    rows.append(("1投稿あたりの費用（ドル）", "確認", note))
    return rows


def report(before: list[dict], after: list[dict], target: str) -> str:
    check_ids(before + after)
    b, a = aggregate(before), aggregate(after)
    lines = [
        f"- 前 {len(before)} 回・後 {len(after)} 回。件数は回の平均",
        "",
        "| 言語 | 件数 | 見逃し | 誤検知 | 再現率 | 適合率 | 判定の失敗 |",
        "|---|---|---|---|---|---|---|",
    ]
    for key in LANGS:
        if key not in a:
            continue
        cells = [key, str(a[key]["n"])]
        cells += [f"{b[key][m]:.1f} → {a[key][m]:.1f}" for m in ("fn", "fp")]
        for num, other in (("tp", "fn"), ("tp", "fp")):
            cells.append(" → ".join(ratio(s[key][num], s[key][num] + s[key][other]) for s in (b, a)))
        cells.append(f"{b[key]['err']:.1f} → {a[key]['err']:.1f}")
        lines.append("| " + " | ".join(cells) + " |")

    if a["全体"]["n"] == REFERENCE["n"]:
        lines += ["", "- 参考（OpenAI 版、発注書）: 見逃し {fn}、誤検知 {fp}、再現率 {recall}、適合率 {precision}".format(**REFERENCE)]

    lines += ["", "**採用の条件**", "", "| 条件 | 結果 | 根拠 |", "|---|---|---|"]
    lines += [f"| {c} | {v} | {n} |" for c, v, n in judge(before, after, target)]

    wb, wa = wrong_ids(before), wrong_ids(after)
    lines += ["", "**判定が変わった投稿（半分以上の回で間違えたものを誤りと数える）**", ""]
    for title, ids, src in (("直った", set(wb) - set(wa), wb), ("新しく間違えた", set(wa) - set(wb), wa)):
        for exp in ("違反", "違反なし"):
            hit = sorted(i for i in ids if src[i] == exp)
            lines.append(f"- {title}（正解は{exp}）: {len(hit)} 件" + (f"（{', '.join(hit)}）" if hit else ""))
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", nargs="+", required=True, type=Path)
    ap.add_argument("--after", nargs="+", required=True, type=Path)
    ap.add_argument("--target", choices=["fp", "fn"], default="fp", help="改善で狙った指標（既定は誤検知）")
    a = ap.parse_args()
    try:
        print(report(load_runs(a.before), load_runs(a.after), a.target))
    except ValueError as e:
        sys.exit(str(e))
    return 0


if __name__ == "__main__":
    sys.exit(main())
