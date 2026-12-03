"""
tests/test_negation_scope_lifecycle.py

[ASSOCIATION EXPANSION - Batch O.5 FIXED] VALIDATION SUITE — 6 KONDISI

Menguji lifecycle handling dari scope_status di AssociationEngine
(Batch O.4):
    1. EXPIRED exclusion clues tidak masuk exclusion set
    2. ACTIVE clues apply penuh (baseline behavior)
    3. RESOLVED clues apply dengan 0.5× strength
    4. EXPIRED POSITIVE clues tidak boost target
    5. exclusions_applied field filter EXPIRED clues
    6. Mixed status clues diproses sesuai lifecycle masing-masing

Prinsip kunci (dari review arsitek):
    "Scope tidak boleh berlaku selamanya. Misalnya: 'Yang penting bukan
    program C++.' Penolakan tersebut berlaku dalam konteks klarifikasi
    yang sedang berjalan. Tetapi beberapa sesi kemudian pengguna membahas
    C++ lagi. HF-CM tidak boleh terus menganggap C++ sebagai topik terlarang."

Konfigurasi yang dipakai:
    - POSITIVE_CLUE_BONUS = 0.10
    - EXCLUSION_PENALTY = 1.0
    - MIN_ASSOCIATION_TOKEN_OVERLAP = 0.20
    - TOPIC_ASSOCIATION_THRESHOLD = 0.35
    - MIN_ASSOCIATION_EVIDENCE_FAMILIES = 2
    - Scope status: "ACTIVE" (default), "RESOLVED", "EXPIRED"

[FIX Batch O.5]:
    - Test 2 & 3: Helper topik didesain dengan token yang TIDAK fully
      overlap dengan identity (helper_ratio < 1.0) untuk hindari cap.
      base_score target: ~0.80, sehingga clue bonus (+0.08) bisa terlihat.
    - Test 6: Identity diperluas dengan 6 tokens (bukan 4) sehingga
      semua 3 topics punya token_ratio >= 0.40 > threshold 0.35.

Semua test adalah UNIT TEST (tidak menyentuh storage / engine).
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
from datetime import datetime
from zoneinfo import ZoneInfo

from config import CONFIG
from models import (
    TopicKey,
    AssociationClue,
    ClueType,
)
from fragment_identity import FragmentIdentity
from association_engine import AssociationEngine


# ==========================================
# FIXTURES
# ==========================================

@pytest.fixture
def tz():
    return ZoneInfo(CONFIG.input.DEFAULT_TIMEZONE)


@pytest.fixture
def engine():
    return AssociationEngine()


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
    """Buat TopicKey dengan partial overlap-friendly token set."""
    return TopicKey(
        key_id=key_id,
        title=title,
        helper_description=helper,
        token_profile=tokens,
        co_occurrence_profile={},
        created_at=datetime(2023, 10, 25, 14, 0, 0),
        aggregated_helper_description=aggregated,
    )


def _make_identity(tokens: list) -> FragmentIdentity:
    return FragmentIdentity(
        fragment_key="Test Fragment",
        helper_description="Test helper",
        representative_tokens=tokens[:5],
        meaningful_tokens=tokens,
        identity_confidence=0.8,
        user_token_count=len(tokens),
        ai_token_count=0,
        combined_token_count=len(tokens),
    )


# ==========================================
# TEST 1: EXPIRED SCOPE SKIPPED IN EXCLUSION
# ==========================================

def test_expired_scope_skipped_in_exclusion(engine: AssociationEngine):
    """
    [UNIT] EXPIRED exclusion clue TIDAK masuk exclusion set.

    Setup:
        - EXPIRED clue: tokens=['cpp']
        - ACTIVE clue: tokens=['travel']
        - Topic 'topic_cpp' dengan token 'cpp'
        - Topic 'topic_travel' dengan token 'travel'

    Expected:
        - topic_cpp MUNCUL di associations (EXPIRED clue di-skip)
        - topic_travel TIDAK muncul (ACTIVE clue exclude)
        - exclusions_applied hanya berisi ACTIVE clue
    """
    expired_clue = AssociationClue(
        clue_type=ClueType.EXCLUSION,
        tokens=['cpp'],
        source='user_negation',
        strength=1.0,
        scope_status='EXPIRED',
    )
    active_clue = AssociationClue(
        clue_type=ClueType.EXCLUSION,
        tokens=['travel'],
        source='user_negation',
        strength=1.0,
        scope_status='ACTIVE',
    )

    # Topics dengan partial overlap dengan identity
    topic_cpp = _make_topic(
        key_id='topic_cpp',
        title='C++ Programming',
        tokens={'cpp': 5, 'program': 5, 'coding': 5, 'memori': 5, 'pointer': 5},
        helper='pemrograman cpp memori pointer',
        aggregated='pemrograman cpp',
    )
    topic_travel = _make_topic(
        key_id='topic_travel',
        title='Travel Wisata',
        tokens={'travel': 5, 'wisata': 5, 'paket': 5, 'liburan': 5, 'hotel': 5},
        helper='travel wisata paket liburan',
        aggregated='travel wisata',
    )

    identity = _make_identity(['cpp', 'travel', 'program', 'wisata'])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id=None,
        new_fragment_id='new_frag',
        all_topic_keys=[topic_cpp, topic_travel],
        candidate_fragments=[],
        clues=[expired_clue, active_clue],
    )

    print(f"\nEXPIRED EXCLUSION:")
    print(f"  topic_associations: {[t.target_id for t in result.topic_associations]}")
    print(f"  exclusions_applied: {len(result.exclusions_applied)}")

    # topic_cpp harus muncul (EXPIRED clue tidak exclude)
    cpp_in = any(t.target_id == 'topic_cpp' for t in result.topic_associations)
    assert cpp_in, "topic_cpp harus muncul (EXPIRED clue di-skip)"

    # topic_travel harus tidak muncul (ACTIVE clue exclude)
    travel_in = any(t.target_id == 'topic_travel' for t in result.topic_associations)
    assert not travel_in, "topic_travel harus ter-exclude (ACTIVE clue)"

    # exclusions_applied hanya ACTIVE
    assert len(result.exclusions_applied) == 1
    assert result.exclusions_applied[0].scope_status == 'ACTIVE'
    assert 'travel' in result.exclusions_applied[0].tokens


# ==========================================
# TEST 2: ACTIVE SCOPE APPLIED FULLY (FIXED)
# ==========================================

def test_active_scope_applied_fully(engine: AssociationEngine):
    """
    [UNIT] ACTIVE clue apply penuh (baseline behavior, backward compat).

    [FIX] Setup: helper topic TIDAK fully overlap dengan identity
    sehingga base_score < 1.0 dan clue bonus terlihat.

    Setup:
        - topic 5 tokens, helper 3 tokens (2 overlap dengan identity)
        - identity 4 tokens
        - token_ratio = 4/5 = 0.80
        - helper_ratio = 2/3 = 0.67
        - base_score = max(0.80, 0.67) = 0.80
        - ACTIVE clue bonus = 0.10 × 0.8 × 1.0 = 0.08
        - final = 0.88 (no cap)

    Expected:
        - Score dengan ACTIVE clue > score baseline
        - Difference ~0.08 (toleransi ±0.02 untuk floating point)
    """
    # [FIX] Helper dengan token "keuangan" yang TIDAK ada di identity
    topic = _make_topic(
        key_id='topic_a',
        title='Modal Bisnis',
        tokens={'modal': 5, 'bisnis': 5, 'investasi': 5, 'strategi': 5, 'manajemen': 5},
        helper='modal bisnis keuangan',  # 'keuangan' TIDAK di identity
        aggregated='modal bisnis keuangan strategi',
    )

    identity = _make_identity(['modal', 'bisnis', 'investasi', 'strategi'])

    # Baseline: tanpa clue
    result_baseline = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id=None,
        new_fragment_id='new_frag',
        all_topic_keys=[topic],
        candidate_fragments=[],
    )

    # ACTIVE POSITIVE clue dengan full token overlap (2/2)
    active_clue = AssociationClue(
        clue_type=ClueType.POSITIVE,
        tokens=['modal', 'bisnis'],
        source='user_clarification',
        strength=0.8,
        scope_status='ACTIVE',
    )

    result_active = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id=None,
        new_fragment_id='new_frag',
        all_topic_keys=[topic],
        candidate_fragments=[],
        clues=[active_clue],
    )

    baseline_score = result_baseline.topic_associations[0].score if result_baseline.topic_associations else 0
    active_score = result_active.topic_associations[0].score if result_active.topic_associations else 0

    print(f"\nACTIVE SCOPE (FIXED):")
    print(f"  baseline: {baseline_score:.4f}")
    print(f"  active:   {active_score:.4f}")
    print(f"  diff:     {active_score - baseline_score:.4f}")

    # Verify baseline < 1.0 (no cap, clue bonus bisa terlihat)
    assert baseline_score < 1.0, (
        f"Baseline {baseline_score:.4f} harus < 1.0 (partial overlap design)"
    )

    # ACTIVE clue harus boost score
    assert active_score > baseline_score, (
        f"ACTIVE clue harus boost score: {active_score:.3f} > {baseline_score:.3f}"
    )

    # Expected bonus: 0.10 × 0.8 × 1.0 = 0.08 (toleransi ±0.02)
    expected_bonus = 0.08
    actual_bonus = active_score - baseline_score
    assert abs(actual_bonus - expected_bonus) < 0.02, (
        f"Bonus {actual_bonus:.4f} harus mendekati expected {expected_bonus}"
    )


# ==========================================
# TEST 3: RESOLVED SCOPE REDUCED STRENGTH (FIXED)
# ==========================================

def test_resolved_scope_reduced_strength(engine: AssociationEngine):
    """
    [UNIT] RESOLVED clue apply dengan 0.5× strength.

    [FIX] Setup sama seperti test 2: helper tidak fully overlap
    dengan identity, sehingga base_score < 1.0.

    Setup:
        - baseline ~0.80
        - ACTIVE bonus = 0.08 → 0.88
        - RESOLVED bonus = 0.04 → 0.84
        - ratio (RESOLVED/ACTIVE) ≈ 0.5

    Expected:
        - RESOLVED score < ACTIVE score
        - RESOLVED bonus ≈ 0.5 × ACTIVE bonus
    """
    topic = _make_topic(
        key_id='topic_a',
        title='Modal Bisnis',
        tokens={'modal': 5, 'bisnis': 5, 'investasi': 5, 'strategi': 5, 'manajemen': 5},
        helper='modal bisnis keuangan',
        aggregated='modal bisnis keuangan strategi',
    )

    identity = _make_identity(['modal', 'bisnis', 'investasi', 'strategi'])

    # RESOLVED POSITIVE clue
    resolved_clue = AssociationClue(
        clue_type=ClueType.POSITIVE,
        tokens=['modal', 'bisnis'],
        source='user_clarification',
        strength=0.8,
        scope_status='RESOLVED',
    )

    # ACTIVE POSITIVE clue (sama persis, beda status)
    active_clue = AssociationClue(
        clue_type=ClueType.POSITIVE,
        tokens=['modal', 'bisnis'],
        source='user_clarification',
        strength=0.8,
        scope_status='ACTIVE',
    )

    result_baseline = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id=None,
        new_fragment_id='new_frag',
        all_topic_keys=[topic],
        candidate_fragments=[],
    )

    result_resolved = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id=None,
        new_fragment_id='new_frag',
        all_topic_keys=[topic],
        candidate_fragments=[],
        clues=[resolved_clue],
    )

    result_active = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id=None,
        new_fragment_id='new_frag',
        all_topic_keys=[topic],
        candidate_fragments=[],
        clues=[active_clue],
    )

    baseline_score = result_baseline.topic_associations[0].score if result_baseline.topic_associations else 0
    resolved_score = result_resolved.topic_associations[0].score if result_resolved.topic_associations else 0
    active_score = result_active.topic_associations[0].score if result_active.topic_associations else 0

    resolved_bonus = resolved_score - baseline_score
    active_bonus = active_score - baseline_score

    print(f"\nRESOLVED STRENGTH (FIXED):")
    print(f"  baseline:  {baseline_score:.4f}")
    print(f"  resolved:  {resolved_score:.4f} (bonus={resolved_bonus:.4f})")
    print(f"  active:    {active_score:.4f} (bonus={active_bonus:.4f})")

    # Scores harus < 1.0
    assert baseline_score < 1.0, f"Baseline {baseline_score:.4f} harus < 1.0"
    assert active_score < 1.0, f"ACTIVE score {active_score:.4f} harus < 1.0"
    assert resolved_score < 1.0, f"RESOLVED score {resolved_score:.4f} harus < 1.0"

    # ACTIVE harus lebih tinggi dari RESOLVED
    assert active_score > resolved_score, (
        f"ACTIVE ({active_score:.4f}) harus > RESOLVED ({resolved_score:.4f})"
    )

    # RESOLVED bonus ≈ 0.5 × ACTIVE bonus (toleransi ±0.15)
    ratio = resolved_bonus / active_bonus if active_bonus > 0 else 0
    print(f"  ratio (RESOLVED/ACTIVE): {ratio:.4f} (expected ~0.5)")
    assert 0.35 <= ratio <= 0.65, (
        f"Ratio {ratio:.4f} harus mendekati 0.5"
    )


# ==========================================
# TEST 4: EXPIRED POSITIVE CLUE SKIPPED
# ==========================================

def test_expired_positive_clue_skipped(engine: AssociationEngine):
    """
    [UNIT] EXPIRED POSITIVE clue tidak boost target sama sekali.

    Setup:
        - topic dengan partial overlap ke identity (base ~0.80)
        - EXPIRED POSITIVE clue dengan tokens yang overlap topic
        - Compare dengan baseline

    Expected:
        - Score dengan EXPIRED clue == baseline (tidak ada boost)
    """
    topic = _make_topic(
        key_id='topic_a',
        title='Modal Bisnis',
        tokens={'modal': 5, 'bisnis': 5, 'investasi': 5, 'strategi': 5, 'manajemen': 5},
        helper='modal bisnis keuangan',
        aggregated='modal bisnis keuangan strategi',
    )

    identity = _make_identity(['modal', 'bisnis', 'investasi', 'strategi'])

    # EXPIRED POSITIVE clue
    expired_clue = AssociationClue(
        clue_type=ClueType.POSITIVE,
        tokens=['modal', 'bisnis'],
        source='user_clarification',
        strength=0.8,
        scope_status='EXPIRED',
    )

    result_baseline = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id=None,
        new_fragment_id='new_frag',
        all_topic_keys=[topic],
        candidate_fragments=[],
    )

    result_expired = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id=None,
        new_fragment_id='new_frag',
        all_topic_keys=[topic],
        candidate_fragments=[],
        clues=[expired_clue],
    )

    baseline_score = result_baseline.topic_associations[0].score if result_baseline.topic_associations else 0
    expired_score = result_expired.topic_associations[0].score if result_expired.topic_associations else 0

    print(f"\nEXPIRED POSITIVE:")
    print(f"  baseline: {baseline_score:.4f}")
    print(f"  expired:  {expired_score:.4f}")

    # EXPIRED clue harus di-skip total (score identik dengan baseline)
    assert expired_score == baseline_score, (
        f"EXPIRED clue harus di-skip: {expired_score:.4f} == {baseline_score:.4f}"
    )


# ==========================================
# TEST 5: EXCLUSIONS_APPLIED FILTERS EXPIRED
# ==========================================

def test_exclusions_applied_filters_expired(engine: AssociationEngine):
    """
    [UNIT] exclusions_applied field TIDAK berisi EXPIRED clues.

    Setup:
        - 3 EXCLUSION clues dengan status berbeda:
          * ACTIVE: tokens=['cpp']
          * RESOLVED: tokens=['travel']
          * EXPIRED: tokens=['java']

    Expected:
        - exclusions_applied berisi 2 clues (ACTIVE + RESOLVED)
        - EXPIRED clue tidak masuk exclusions_applied
        - Topic dengan token 'java' tetap muncul (tidak di-exclude)
    """
    active_clue = AssociationClue(
        clue_type=ClueType.EXCLUSION,
        tokens=['cpp'],
        source='user_negation',
        strength=1.0,
        scope_status='ACTIVE',
    )
    resolved_clue = AssociationClue(
        clue_type=ClueType.EXCLUSION,
        tokens=['travel'],
        source='user_negation',
        strength=1.0,
        scope_status='RESOLVED',
    )
    expired_clue = AssociationClue(
        clue_type=ClueType.EXCLUSION,
        tokens=['java'],
        source='user_negation',
        strength=1.0,
        scope_status='EXPIRED',
    )

    # Topics dengan partial overlap ke identity (avoid threshold filter)
    topic_cpp = _make_topic(
        key_id='topic_cpp',
        title='C++',
        tokens={'cpp': 5, 'program': 5, 'coding': 5, 'memori': 5, 'pointer': 5},
        helper='cpp programming',
        aggregated='cpp programming',
    )
    topic_travel = _make_topic(
        key_id='topic_travel',
        title='Travel',
        tokens={'travel': 5, 'wisata': 5, 'paket': 5, 'hotel': 5, 'liburan': 5},
        helper='travel wisata',
        aggregated='travel wisata',
    )
    topic_java = _make_topic(
        key_id='topic_java',
        title='Java',
        tokens={'java': 5, 'spring': 5, 'oop': 5, 'class': 5, 'object': 5},
        helper='java programming',
        aggregated='java programming',
    )

    identity = _make_identity(['cpp', 'travel', 'java', 'program'])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id=None,
        new_fragment_id='new_frag',
        all_topic_keys=[topic_cpp, topic_travel, topic_java],
        candidate_fragments=[],
        clues=[active_clue, resolved_clue, expired_clue],
    )

    print(f"\nEXCLUSIONS_APPLIED FILTER:")
    print(f"  exclusions_applied: {len(result.exclusions_applied)}")
    for c in result.exclusions_applied:
        print(f"    - tokens={c.tokens} status={c.scope_status}")
    print(f"  topic_associations: {[t.target_id for t in result.topic_associations]}")

    # exclusions_applied harus berisi ACTIVE + RESOLVED, bukan EXPIRED
    assert len(result.exclusions_applied) == 2, (
        f"Expected 2 exclusions (ACTIVE+RESOLVED), got {len(result.exclusions_applied)}"
    )
    statuses = {c.scope_status for c in result.exclusions_applied}
    assert statuses == {'ACTIVE', 'RESOLVED'}

    # Verify token coverage
    all_excluded_tokens = set()
    for c in result.exclusions_applied:
        all_excluded_tokens.update(c.tokens)
    assert 'cpp' in all_excluded_tokens
    assert 'travel' in all_excluded_tokens
    assert 'java' not in all_excluded_tokens, "EXPIRED 'java' tidak boleh masuk exclusions"

    # topic_java harus tetap muncul (EXPIRED clue di-skip)
    java_in = any(t.target_id == 'topic_java' for t in result.topic_associations)
    assert java_in, "topic_java harus muncul (EXPIRED clue tidak exclude)"


# ==========================================
# TEST 6: MIXED SCOPE STATUSES (FIXED)
# ==========================================

def test_mixed_scope_statuses(engine: AssociationEngine):
    """
    [UNIT] Kombinasi ACTIVE, RESOLVED, EXPIRED clues diproses sesuai lifecycle.

    [FIX] Identity diperluas menjadi 6 tokens agar semua 3 topics
    punya token_ratio >= 0.40 > threshold 0.35.

    Setup:
        - 3 topic: A, B, C dengan partial overlap ke identity (each 2/5)
        - 3 POSITIVE clues (ACTIVE, RESOLVED, EXPIRED) masing-masing
          targeting topic berbeda via token overlap
        - Baseline tanpa clue

    Expected:
        - Topic A (ACTIVE clue): boost +0.08
        - Topic B (RESOLVED clue): boost +0.04
        - Topic C (EXPIRED clue): tidak ada boost (score == baseline)
    """
    topic_a = _make_topic(
        key_id='topic_a',
        title='Topic A',
        tokens={'modal': 5, 'bisnis': 5, 'strategi': 5, 'manajemen': 5, 'hrd': 5},
        helper='modal bisnis keuangan',
        aggregated='modal bisnis keuangan strategi',
    )
    topic_b = _make_topic(
        key_id='topic_b',
        title='Topic B',
        tokens={'travel': 5, 'wisata': 5, 'paket': 5, 'hotel': 5, 'liburan': 5},
        helper='travel wisata akomodasi',
        aggregated='travel wisata akomodasi paket',
    )
    topic_c = _make_topic(
        key_id='topic_c',
        title='Topic C',
        tokens={'java': 5, 'spring': 5, 'oop': 5, 'class': 5, 'object': 5},
        helper='java spring framework',
        aggregated='java spring framework oop',
    )

    # [FIX] Identity dengan 6 tokens, 2 overlap per topic
    identity = _make_identity(['modal', 'travel', 'java', 'bisnis', 'wisata', 'spring'])

    # 3 clues dengan status berbeda
    active_clue = AssociationClue(
        clue_type=ClueType.POSITIVE,
        tokens=['modal', 'bisnis'],  # overlaps topic_a
        source='user_clarification',
        strength=0.8,
        scope_status='ACTIVE',
    )
    resolved_clue = AssociationClue(
        clue_type=ClueType.POSITIVE,
        tokens=['travel', 'wisata'],  # overlaps topic_b
        source='user_clarification',
        strength=0.8,
        scope_status='RESOLVED',
    )
    expired_clue = AssociationClue(
        clue_type=ClueType.POSITIVE,
        tokens=['java', 'spring'],  # overlaps topic_c
        source='user_clarification',
        strength=0.8,
        scope_status='EXPIRED',
    )

    # Baseline: tanpa clue
    result_baseline = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id=None,
        new_fragment_id='new_frag',
        all_topic_keys=[topic_a, topic_b, topic_c],
        candidate_fragments=[],
    )

    # With mixed clues
    result_mixed = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id=None,
        new_fragment_id='new_frag',
        all_topic_keys=[topic_a, topic_b, topic_c],
        candidate_fragments=[],
        clues=[active_clue, resolved_clue, expired_clue],
    )

    def get_score(result, topic_id):
        return next(
            (t.score for t in result.topic_associations if t.target_id == topic_id),
            0.0,
        )

    baseline_a = get_score(result_baseline, 'topic_a')
    baseline_b = get_score(result_baseline, 'topic_b')
    baseline_c = get_score(result_baseline, 'topic_c')

    mixed_a = get_score(result_mixed, 'topic_a')
    mixed_b = get_score(result_mixed, 'topic_b')
    mixed_c = get_score(result_mixed, 'topic_c')

    print(f"\nMIXED SCOPE STATUSES (FIXED):")
    print(f"  topic_a (ACTIVE):   baseline={baseline_a:.4f} → mixed={mixed_a:.4f}")
    print(f"  topic_b (RESOLVED): baseline={baseline_b:.4f} → mixed={mixed_b:.4f}")
    print(f"  topic_c (EXPIRED):  baseline={baseline_c:.4f} → mixed={mixed_c:.4f}")

    # Verify semua baseline > 0 (topics lolos threshold + family gate)
    assert baseline_a > 0, f"topic_a baseline {baseline_a} harus > 0"
    assert baseline_b > 0, f"topic_b baseline {baseline_b} harus > 0"
    assert baseline_c > 0, f"topic_c baseline {baseline_c} harus > 0"

    # ACTIVE: boost penuh
    assert mixed_a > baseline_a, "ACTIVE clue harus boost topic_a"

    # RESOLVED: boost 0.5×
    assert mixed_b > baseline_b, "RESOLVED clue harus boost topic_b (reduced)"

    # EXPIRED: tidak ada boost (score == baseline)
    assert mixed_c == baseline_c, (
        f"EXPIRED clue harus skip: {mixed_c:.4f} == {baseline_c:.4f}"
    )

    # Verify ordering: ACTIVE bonus > RESOLVED bonus
    active_bonus = mixed_a - baseline_a
    resolved_bonus = mixed_b - baseline_b
    assert active_bonus > resolved_bonus, (
        f"ACTIVE bonus ({active_bonus:.4f}) harus > RESOLVED bonus ({resolved_bonus:.4f})"
    )


# ==========================================
# [END OF NEGATION SCOPE LIFECYCLE TEST SUITE]
# ==========================================
