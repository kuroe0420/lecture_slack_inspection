"""evals/promptfoo/compare.py の集計と採用の条件を、架空の判定結果で確かめる（API は呼ばない）。"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evals" / "promptfoo"))

import compare  # noqa: E402


def make_run(wrong=(), failed=(), latency=1.0):
    """ja・en の違反 4 件と違反なし 4 件ずつ。wrong は判定を反転し、failed は判定の失敗にする"""
    run = {}
    for lang in ("ja", "en"):
        for i in range(8):
            pid = f"{lang}-{i}"
            exp = i < 4
            if pid in failed:
                out = {"error": "dummy"}
            else:
                out = {
                    "error": None,
                    "is_violation": exp != (pid in wrong),
                    "latency_sec": latency,
                    "cost_usd": 0.001,
                }
            run[pid] = {
                "vars": {"id": pid, "language": lang, "expected_is_violation": exp},
                "out": out,
            }
    return run


def verdicts(before, after, target="fp"):
    return [v for _, v, _ in compare.judge(before, after, target)]


def test_fewer_false_positives_pass_all_conditions():
    before = [make_run(wrong={"ja-4", "en-4"})] * 3
    after = [make_run()] * 3
    assert verdicts(before, after)[:4] == ["OK", "OK", "OK", "OK"]


def test_one_more_miss_in_a_language_needs_review():
    before = [make_run(wrong={"ja-4", "ja-0"})] * 3
    after = [make_run(wrong={"en-0"})] * 3
    assert verdicts(before, after)[:2] == ["OK", "確認"]


def test_two_more_misses_in_a_language_are_rejected():
    before = [make_run(wrong={"ja-4"})] * 3
    after = [make_run(wrong={"en-0", "en-1"})] * 3
    assert verdicts(before, after)[:2] == ["NG", "NG"]


def test_failure_on_violating_post_counts_as_miss():
    before = [make_run()] * 3
    after = [make_run(failed={"ja-0", "ja-1", "ja-4"})] * 3
    stats = compare.aggregate(after)["ja"]
    assert (stats["fn"], stats["fp"], stats["err"]) == (2, 0, 3)
    assert verdicts(before, after)[:2] == ["NG", "NG"]


def test_gain_within_run_to_run_spread_is_not_enough():
    before = [make_run(wrong={"ja-4"}), make_run(wrong={"ja-4", "ja-5"}), make_run(wrong={"ja-4"})]
    after = [make_run(wrong={"ja-4"})] * 3
    assert verdicts(before, after)[2] == "NG"


def test_fewer_than_three_runs_are_not_judged():
    assert verdicts([make_run(wrong={"ja-4"})], [make_run()])[2] == "未判定"


def test_slow_judgement_is_rejected():
    assert verdicts([make_run()], [make_run(latency=31.0)])[3] == "NG"


def test_report_lists_changed_posts_without_text():
    text = compare.report([make_run(wrong={"ja-4"})] * 3, [make_run(wrong={"en-0"})] * 3, "fp")
    assert "直った（正解は違反なし）: 1 件（ja-4）" in text
    assert "新しく間違えた（正解は違反）: 1 件（en-0）" in text
    assert "参考（OpenAI 版" not in text


def test_different_ids_are_rejected():
    other = make_run()
    other.pop("ja-0")
    with pytest.raises(ValueError):
        compare.report([make_run()], [other], "fp")
