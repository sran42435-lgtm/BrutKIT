"""
tests/test_retrieval_rarity_calculation.py

[ASSOCIATION EXPANSION - Batch P.4 FIXED] VALIDATION SUITE — 4 KONDISI

Menguji perbaikan rarity calculation dari Batch P.3:
    1. Scoped retrieval tetap pakai global count untuk rarity
    2. Backward compat: tanpa global count, pakai len(pre-scope keys)
    3. Skor rarity berbeda antara correct (global) vs fallback
    4. Sanity check: rarity monotonik terhadap DF

Rumus rarity yang divalidasi:
    rarity(t) = log((total_keys + 1) / (df + 1)) / log(total_keys + 1)

    unique_token_score = weighted average dari rarity semua intersection tokens

[FIX Batch P.4]:
    - Adjusted expectations: unique_token_score adalah WEIGHTED AVERAGE
      dari rarity SEMUA intersection tokens, bukan rarity satu token saja
    - Backward compat pakai pre-scope len(keys) (3), bukan post-scope (1)
    - Toleransi disesuaikan untuk weighted average calculations

Semua test adalah UNIT TEST (tidak menyentuh storage).
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
import math
from datetime import datetime
from zoneinfo import ZoneInfo

from config import CONFIG
from retrieval import RetrievalEngine
from models import TopicKey, FragmentMetadata


# ==========================================
# FIXTURES
# ==========================================

@pytest.fixture
def tz():
    return ZoneInfo(CONFIG.input.DEFAULT_TIMEZONE)


@pytest.fixture
def engine():
    return RetrievalEngine()


@pytest.fixture
def ref_time(tz):
    return datetime(2023, 10, 25, 14, 0, 0, tzinfo=tz)


# ==========================================
# HELPERS
# ==========================================

def _make_topic(
    key_id: str,
    title: str,
    tokens: dict,
    helper: str = "",
    aggregated: str = "",
) -> TopicKey:
    """Buat TopicKey dengan token profile yang bisa dikontrol."""
    return TopicKey(
        key_id=key_id,
        title=title,
        helper_description=helper,
        token_profile=tokens,
        co_occurrence_profile={},
        created_at=datetime(2023, 10, 25, 14, 0, 0),
        aggregated_helper_description=aggregated,
    )


def _compute_rarity(total_keys: int, df: int) -> float:
    """
    Hitung rarity satu token berdasarkan rumus di retrieval.py.

    rarity(t) = log((total_keys + 1) / (df + 1)) / log(total_keys + 1)
    """
    if total_keys <= 0 or df < 0:
        return 0.0
    numerator = math.log((total_keys + 1.0) / (df + 1.0))
    denominator = math.log(total_keys + 1.0)
    if denominator == 0 or numerator < 0:
        return 0.0
    rarity = numerator / denominator
    return max(0.0, min(1.0, rarity))


def _compute_weighted_average_rarity(
    total_keys: int,
    token_dfs: list,
) -> float:
    """
    Hitung weighted average rarity (dengan equal weights untuk simplicity).

    Ini sesuai formula di retrieval.py TopicKeyScorer.score():
        unique_score = sum(rarity * weight) / sum(weight)
    """
    if not token_dfs:
        return 0.0
    rarities = [_compute_rarity(total_keys, df) for df in token_dfs]
    return sum(rarities) / len(rarities)


# ==========================================
# TEST 1: GLOBAL RARITY USED IN SCOPED RETRIEVAL
# ==========================================

def test_global_rarity_used_in_scoped_retrieval(
    engine: RetrievalEngine,
    ref_time: datetime,
):
    """
    [UNIT] Scoped retrieval dengan global_topic_key_count eksplisit
    harus menghitung rarity terhadap global context (bukan scoped keys).

    Setup:
        - 3 TopicKeys: topic_a (punya rare_token), topic_b, topic_c
        - global_token_counts: rare_token df=1 (hanya di topic_a)
        - scope_key_id = "topic_a" (scoped retrieval)
        - global_topic_key_count = 10 (global context)
        - Input: "rare_token kopi common" (3 tokens intersect with topic_a)

    Expected rarity calculation:
        - rare_token (df=1, total=10): log(11/2)/log(11) ≈ 0.71
        - kopi (df=3, total=10): log(11/4)/log(11) ≈ 0.42
        - common (df=10, total=10): log(11/11)/log(11) ≈ 0.00
        - Weighted average: (0.71 + 0.42 + 0.00) / 3 ≈ 0.38

    Verify:
        - unique_token_score mendekati expected weighted average
    """
    # Setup topics
    topic_a = _make_topic(
        key_id="topic_a",
        title="Topik A",
        tokens={"rare_token": 5, "common": 5, "kopi": 5},
        helper="topik a dengan rare token kopi",
        aggregated="topik a rare token kopi",
    )
    topic_b = _make_topic(
        key_id="topic_b",
        title="Topik B",
        tokens={"common": 5, "bisnis": 5},
        helper="topik b bisnis",
        aggregated="topik b bisnis",
    )
    topic_c = _make_topic(
        key_id="topic_c",
        title="Topik C",
        tokens={"common": 5, "travel": 5},
        helper="topik c travel",
        aggregated="topik c travel",
    )

    all_keys = [topic_a, topic_b, topic_c]

    # Global token counts
    global_token_counts = {
        "rare_token": 1,  # very rare
        "common": 10,     # very common
        "kopi": 3,
        "bisnis": 2,
        "travel": 2,
    }

    # Input dengan 3 tokens yang intersect dengan topic_a
    input_text = "rare_token kopi common"

    # Expected weighted average rarity
    total_keys = 10
    expected_rarity = _compute_weighted_average_rarity(
        total_keys=total_keys,
        token_dfs=[1, 3, 10],  # df untuk [rare_token, kopi, common]
    )
    print(f"\nEXPECTED WEIGHTED AVG RARITY (total={total_keys}): {expected_rarity:.4f}")
    print(f"  - rare_token (df=1):  {_compute_rarity(10, 1):.4f}")
    print(f"  - kopi (df=3):      {_compute_rarity(10, 3):.4f}")
    print(f"  - common (df=10):   {_compute_rarity(10, 10):.4f}")

    # Call retrieve dengan scope + global count
    result = engine.retrieve(
        input_text=input_text,
        keys=all_keys,
        fragments=[],
        reference_time=ref_time,
        active_topic_id=None,
        continuity_score=0.0,
        global_token_counts=global_token_counts,
        cross_session_evidence=None,
        fragment_graph_scores=None,
        clarification=None,
        scope_key_id="topic_a",
        global_topic_key_count=total_keys,
    )

    # Verify candidate ada
    assert len(result.candidates) >= 1, "Harus ada minimal 1 candidate"

    candidate = result.candidates[0]
    assert candidate.key_id == "topic_a"

    unique_score = candidate.unique_token_score
    print(f"ACTUAL unique_token_score: {unique_score:.4f}")
    print(f"Difference: {abs(unique_score - expected_rarity):.4f}")

    # Toleransi 0.05 (weighted average dengan quality weights)
    assert abs(unique_score - expected_rarity) < 0.05, (
        f"unique_token_score ({unique_score:.4f}) harus mendekati "
        f"expected ({expected_rarity:.4f})"
    )


# ==========================================
# TEST 2: BACKWARD COMPAT NO GLOBAL COUNT
# ==========================================

def test_backward_compat_no_global_count(
    engine: RetrievalEngine,
    ref_time: datetime,
):
    """
    [UNIT] Tanpa parameter global_topic_key_count, retrieval fallback
    ke len(keys) SEBELUM scope filter (bukan len(scoped_keys)).

    Setup:
        - 3 TopicKeys, scope ke topic_a
        - global_topic_key_count TIDAK di-pass (default None)

    Expected behavior:
        - global_topic_key_count = len(all_keys) = 3 (pre-scope)
        - rarity dihitung dengan total_keys=3
        - rare_token (df=1, total=3): log(4/2)/log(4) = 0.50
        - kopi (df=3, total=3): log(4/4)/log(4) = 0.00
        - common (df=10, total=3): negative → 0
        - Weighted average ≈ 0.50/3 = 0.17

    Ini lebih baik daripada bug pre-P.3 (yang pakai len(scoped)=1, score=0).
    """
    topic_a = _make_topic(
        key_id="topic_a",
        title="Topik A",
        tokens={"rare_token": 5, "common": 5, "kopi": 5},
        helper="topik a dengan rare token kopi",
        aggregated="topik a rare token kopi",
    )
    topic_b = _make_topic(
        key_id="topic_b",
        title="Topik B",
        tokens={"common": 5, "bisnis": 5},
        helper="topik b bisnis",
    )
    topic_c = _make_topic(
        key_id="topic_c",
        title="Topik C",
        tokens={"common": 5, "travel": 5},
        helper="topik c travel",
    )

    all_keys = [topic_a, topic_b, topic_c]

    global_token_counts = {
        "rare_token": 1,
        "common": 10,
        "kopi": 3,
        "bisnis": 2,
        "travel": 2,
    }

    input_text = "rare_token kopi common"

    # Expected: total_keys = len(all_keys) = 3 (pre-scope)
    expected_rarity = _compute_weighted_average_rarity(
        total_keys=3,
        token_dfs=[1, 3, 10],
    )
    print(f"\nEXPECTED (backward compat, total=3): {expected_rarity:.4f}")

    # Call retrieve TANPA global_topic_key_count
    result = engine.retrieve(
        input_text=input_text,
        keys=all_keys,
        fragments=[],
        reference_time=ref_time,
        active_topic_id=None,
        continuity_score=0.0,
        global_token_counts=global_token_counts,
        cross_session_evidence=None,
        fragment_graph_scores=None,
        clarification=None,
        scope_key_id="topic_a",
        # TIDAK pass global_topic_key_count
    )

    assert len(result.candidates) >= 1
    candidate = result.candidates[0]
    unique_score = candidate.unique_token_score

    print(f"ACTUAL unique_token_score: {unique_score:.4f}")

    # Verify mendekati expected
    assert abs(unique_score - expected_rarity) < 0.05, (
        f"Score ({unique_score:.4f}) harus mendekati expected ({expected_rarity:.4f})"
    )

    # Sanity: score harus > 0 (tidak hilang seperti bug pre-P.3)
    assert unique_score > 0.1, (
        f"Score {unique_score:.4f} harus > 0.1 (backward compat masih preserve rarity)"
    )


# ==========================================
# TEST 3: SCOPED VS GLOBAL RARITY DIFFERENT
# ==========================================

def test_scoped_vs_global_rarity_different(
    engine: RetrievalEngine,
    ref_time: datetime,
):
    """
    [UNIT] Skor rarity dengan global count eksplisit vs backward compat
    harus BERBEDA SIGNIFIKAN.

    Setup:
        - 2 TopicKeys, scope ke topic_a
        - Call A: global_topic_key_count=10 (explicit global)
        - Call B: no param (backward compat, fallback ke len=2)

    Expected:
        - Score A ≈ 0.377 (with total=10)
        - Score B ≈ 0.123 (with total=2)
        - Difference ≈ 0.25

    Ini membuktikan explicit global count memberikan rarity signal
    yang lebih akurat daripada fallback.
    """
    topic_a = _make_topic(
        key_id="topic_a",
        title="Topik A",
        tokens={"rare_token": 5, "common": 5, "kopi": 5},
        helper="topik a dengan rare token kopi",
        aggregated="topik a rare token kopi",
    )
    topic_b = _make_topic(
        key_id="topic_b",
        title="Topik B",
        tokens={"common": 5, "bisnis": 5},
        helper="topik b bisnis",
    )

    all_keys = [topic_a, topic_b]

    global_token_counts = {
        "rare_token": 1,
        "common": 10,
        "kopi": 3,
        "bisnis": 2,
    }

    input_text = "rare_token kopi common"

    # Call A: dengan global count = 10
    result_a = engine.retrieve(
        input_text=input_text,
        keys=all_keys,
        fragments=[],
        reference_time=ref_time,
        active_topic_id=None,
        continuity_score=0.0,
        global_token_counts=global_token_counts,
        cross_session_evidence=None,
        fragment_graph_scores=None,
        clarification=None,
        scope_key_id="topic_a",
        global_topic_key_count=10,  # EXPLICIT
    )

    # Call B: tanpa global count (fallback ke len(all_keys) = 2)
    result_b = engine.retrieve(
        input_text=input_text,
        keys=all_keys,
        fragments=[],
        reference_time=ref_time,
        active_topic_id=None,
        continuity_score=0.0,
        global_token_counts=global_token_counts,
        cross_session_evidence=None,
        fragment_graph_scores=None,
        clarification=None,
        scope_key_id="topic_a",
        # NO global count → fallback to 2
    )

    score_a = result_a.candidates[0].unique_token_score if result_a.candidates else 0
    score_b = result_b.candidates[0].unique_token_score if result_b.candidates else 0

    difference = score_a - score_b

    print(f"\nEXPLICIT vs BACKWARD COMPAT:")
    print(f"  Score A (global=10): {score_a:.4f}")
    print(f"  Score B (global=2):  {score_b:.4f}")
    print(f"  Difference: {difference:.4f}")

    # Verify score_a > score_b
    assert score_a > score_b, (
        f"Score explicit ({score_a:.4f}) harus > fallback ({score_b:.4f})"
    )

    # Verify significant difference (> 0.15)
    assert difference > 0.15, (
        f"Difference {difference:.4f} harus > 0.15 untuk membuktikan "
        "explicit global count signifikan"
    )

    # Verify expected values within tolerance
    expected_a = _compute_weighted_average_rarity(10, [1, 3, 10])
    expected_b = _compute_weighted_average_rarity(2, [1, 3, 10])
    assert abs(score_a - expected_a) < 0.05
    assert abs(score_b - expected_b) < 0.05


# ==========================================
# TEST 4: RARITY MONOTONIC WITH DF
# ==========================================

def test_rarity_monotonic_with_df(
    engine: RetrievalEngine,
    ref_time: datetime,
):
    """
    [UNIT] Sanity check: rarity monotonik terhadap DF.

    Untuk N=10 topics:
        - df=1: rarity ≈ 0.72
        - df=5: rarity ≈ 0.29
        - df=10: rarity ≈ 0.04

    Expected: rarity(df=1) > rarity(df=5) > rarity(df=10)

    Test ini validasi formula matematika, tidak tergantung scope.
    """
    # 3 topics, masing-masing dengan token berbeda df
    topic_a = _make_topic(
        key_id="topic_a",
        title="Topik A",
        tokens={"rare_df1": 5, "kopi": 5, "bisnis": 5},
        helper="topik a kopi bisnis",
        aggregated="topik a kopi bisnis",
    )
    topic_b = _make_topic(
        key_id="topic_b",
        title="Topik B",
        tokens={"medium_df5": 5, "kopi": 5, "bisnis": 5},
        helper="topik b kopi bisnis",
        aggregated="topik b kopi bisnis",
    )
    topic_c = _make_topic(
        key_id="topic_c",
        title="Topik C",
        tokens={"common_df10": 5, "kopi": 5, "bisnis": 5},
        helper="topik c kopi bisnis",
        aggregated="topik c kopi bisnis",
    )

    all_keys = [topic_a, topic_b, topic_c]

    # DF berbeda untuk 3 tokens
    global_token_counts = {
        "rare_df1": 1,       # very rare
        "medium_df5": 5,     # medium
        "common_df10": 10,   # common
        "kopi": 3,
        "bisnis": 3,
    }

    total_keys = 10

    # Hitung expected rarity untuk setiap df
    expected_df1 = _compute_rarity(total_keys, df=1)
    expected_df5 = _compute_rarity(total_keys, df=5)
    expected_df10 = _compute_rarity(total_keys, df=10)

    print(f"\nEXPECTED RARITIES (total_keys=10):")
    print(f"  df=1:  {expected_df1:.4f}")
    print(f"  df=5:  {expected_df5:.4f}")
    print(f"  df=10: {expected_df10:.4f}")

    # Sanity: expected values harus monotonik menurun
    assert expected_df1 > expected_df5 > expected_df10, (
        "Expected rarity harus monotonik: df1 > df5 > df10"
    )

    # Call retrieve untuk topic_a (punya rare_df1)
    result_a = engine.retrieve(
        input_text="rare_df1 kopi bisnis",
        keys=all_keys,
        fragments=[],
        reference_time=ref_time,
        active_topic_id=None,
        continuity_score=0.0,
        global_token_counts=global_token_counts,
        cross_session_evidence=None,
        fragment_graph_scores=None,
        clarification=None,
        scope_key_id="topic_a",
        global_topic_key_count=total_keys,
    )

    # Call retrieve untuk topic_b (punya medium_df5)
    result_b = engine.retrieve(
        input_text="medium_df5 kopi bisnis",
        keys=all_keys,
        fragments=[],
        reference_time=ref_time,
        active_topic_id=None,
        continuity_score=0.0,
        global_token_counts=global_token_counts,
        cross_session_evidence=None,
        fragment_graph_scores=None,
        clarification=None,
        scope_key_id="topic_b",
        global_topic_key_count=total_keys,
    )

    # Call retrieve untuk topic_c (punya common_df10)
    result_c = engine.retrieve(
        input_text="common_df10 kopi bisnis",
        keys=all_keys,
        fragments=[],
        reference_time=ref_time,
        active_topic_id=None,
        continuity_score=0.0,
        global_token_counts=global_token_counts,
        cross_session_evidence=None,
        fragment_graph_scores=None,
        clarification=None,
        scope_key_id="topic_c",
        global_topic_key_count=total_keys,
    )

    rarity_df1 = result_a.candidates[0].unique_token_score if result_a.candidates else 0
    rarity_df5 = result_b.candidates[0].unique_token_score if result_b.candidates else 0
    rarity_df10 = result_c.candidates[0].unique_token_score if result_c.candidates else 0

    print(f"\nACTUAL unique_token_scores:")
    print(f"  rare_df1:    {rarity_df1:.4f}")
    print(f"  medium_df5:  {rarity_df5:.4f}")
    print(f"  common_df10: {rarity_df10:.4f}")

    # Actual scores harus monotonik: df1 > df5 > df10
    assert rarity_df1 > rarity_df5, (
        f"rarity_df1 ({rarity_df1:.4f}) harus > rarity_df5 ({rarity_df5:.4f})"
    )
    assert rarity_df5 > rarity_df10, (
        f"rarity_df5 ({rarity_df5:.4f}) harus > rarity_df10 ({rarity_df10:.4f})"
    )


# ==========================================
# [END OF RETRIEVAL RARITY CALCULATION TEST SUITE]
# ==========================================
