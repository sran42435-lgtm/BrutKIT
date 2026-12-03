"""
tests/test_parent_fragment_dominance.py

[ASSOCIATION EXPANSION - Batch L.5c] VALIDATION SUITE — 4 KONDISI

Menguji integrasi parent fragment contribution ke dominance ranking
(Batch L.5 di association_engine.py):
    1. Parent fragment dari hierarchy placement masuk dominance pool
    2. Dedup rule (MAX score) bekerja saat parent = composite source
    3. Parent bisa jadi PRIMARY saat overlap kuat
    4. Graceful degradation saat parent=None

Prinsip kunci (dari Batch L.5 design):
    Parent fragment adalah structural ancestor dari fragment baru.
    Kontribusinya dihitung dari token overlap + helper overlap,
    menggunakan formula yang sama dengan primary topic.
    
    Score di-deduplicate dengan rule MAX (bukan SUM) untuk mencegah
    double-counting saat parent juga composite source atau association
    target.

Konfigurasi yang dipakai:
    - MIN_PRIMARY_SCORE = 0.60
    - DOMINANT_SOURCE_MARGIN = 0.15
    - MAX_DOMINANT_SOURCES = 3

Semua test adalah UNIT TEST (tidak menyentuh storage / engine).
Langsung instantiate AssociationEngine dan inject mock data.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
from datetime import datetime
from typing import Optional, List, Tuple

from config import CONFIG
from models import (
    TopicKey,
    FragmentMetadata,
    AssociationRole,
    GraphNodeType,
    CompositeSourceAnalysis,
    FragmentSourceContribution,
)
from fragment_identity import FragmentIdentity
from association_engine import AssociationEngine


# ==========================================
# FIXTURES
# ==========================================

@pytest.fixture
def engine():
    return AssociationEngine()


# ==========================================
# HELPERS
# ==========================================

def _make_topic_key(
    key_id: str,
    title: str,
    tokens: dict,
    helper: str = "",
    aggregated: str = "",
) -> TopicKey:
    """Buat TopicKey minimal untuk testing."""
    return TopicKey(
        key_id=key_id,
        title=title,
        helper_description=helper,
        token_profile=tokens,
        co_occurrence_profile={},
        created_at=datetime(2023, 10, 25, 14, 0, 0),
        aggregated_helper_description=aggregated,
    )


def _make_fragment(
    frag_id: str,
    topic_key_id: str,
    tokens: dict,
    fragment_key: str = "",
    helper: str = "",
    aggregated: str = "",
    parent_id: Optional[str] = None,
    depth: int = 1,
) -> FragmentMetadata:
    """Buat FragmentMetadata minimal untuk testing."""
    return FragmentMetadata(
        fragment_id=frag_id,
        topic_key_id=topic_key_id,
        session_id="test_session",
        created_at=datetime(2023, 10, 25, 14, 0, 0),
        payload_reference=f"pay_{frag_id}",
        token_profile=tokens,
        co_occurrence_profile={},
        fragment_key=fragment_key,
        fragment_helper_description=helper,
        aggregated_helper_description=aggregated,
        parent_fragment_id=parent_id,
        depth=depth,
    )


def _make_identity(tokens: list) -> FragmentIdentity:
    """Buat FragmentIdentity dengan meaningful_tokens."""
    return FragmentIdentity(
        fragment_key="Test Fragment",
        helper_description="Test helper description",
        representative_tokens=tokens[:5],
        meaningful_tokens=tokens,
        identity_confidence=0.8,
        user_token_count=len(tokens),
        ai_token_count=0,
        combined_token_count=len(tokens),
    )


def _make_composite(
    sources: List[Tuple[str, str, float]],
    primary_topic_key_id: Optional[str] = None,
) -> CompositeSourceAnalysis:
    """
    Bangun CompositeSourceAnalysis dari list of (fragment_id, topic_key_id, score).
    """
    contributions = []
    for frag_id, topic_id, score in sources:
        contributions.append(FragmentSourceContribution(
            fragment_id=frag_id,
            topic_key_id=topic_id,
            fragment_key=f"Frag {frag_id}",
            contribution_score=score,
            supporting_evidence_names=["token", "helper"],
            is_cross_topic=(topic_id != primary_topic_key_id),
        ))
    return CompositeSourceAnalysis(
        is_composite=len(sources) >= 2,
        sources=contributions,
        source_fragment_ids=[s[0] for s in sources],
        distinct_topic_count=len(set(s[1] for s in sources)),
        primary_topic_key_id=primary_topic_key_id,
        reason=f"{len(sources)} composite sources",
    )


# ==========================================
# TEST 1: PARENT FRAGMENT IN DOMINANCE
# ==========================================

def test_parent_fragment_included_in_dominance(engine: AssociationEngine):
    """
    [UNIT] Parent fragment dari hierarchy placement harus muncul
    di dominant_sources jika score-nya signifikan.

    Setup:
        - primary_topic_key_id = "primary_topic"
        - parent_fragment_id = "parent_frag"
        - Parent fragment ada di candidate_fragments dengan
          tokens yang overlap kuat dengan identity

    Expected:
        - Parent fragment muncul di dominant_sources
        - Score dihitung dari token overlap dengan identity
        - Source type = FRAGMENT
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Bisnis Kopi",
        tokens={"bisnis": 5, "kopi": 5},
        helper="bisnis kopi",
    )

    # Parent fragment dengan overlap kuat ke identity
    parent_frag = _make_fragment(
        frag_id="parent_frag",
        topic_key_id="primary_topic",
        tokens={"modal": 5, "bisnis": 5, "kopi": 5, "usaha": 5, "investasi": 5},
        fragment_key="Modal Bisnis Kopi",
        helper="pembahasan modal bisnis kopi usaha investasi",
        aggregated="modal bisnis kopi usaha investasi lengkap",
    )

    # Identity overlap kuat dengan parent
    identity = _make_identity(["modal", "bisnis", "kopi", "usaha", "investasi", "strategi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[parent_frag],
        parent_fragment_id="parent_frag",  # [BATCH L.5] wiring
    )

    print(f"\nPARENT IN DOMINANCE:")
    print(f"  dominant_sources: {len(result.dominant_sources)}")
    for d in result.dominant_sources:
        print(f"    - {d.source_id}: score={d.contribution_score:.3f} "
              f"type={d.source_type.value} role={d.role.value}")

    # Parent harus masuk dominance pool
    parent_dominant = next(
        (d for d in result.dominant_sources if d.source_id == "parent_frag"),
        None,
    )
    assert parent_dominant is not None, (
        "Parent fragment harus masuk dominant_sources"
    )
    assert parent_dominant.source_type == GraphNodeType.FRAGMENT
    assert parent_dominant.contribution_score > 0.0
    # Score dihitung dari token overlap (5/5) = 1.0 atau helper overlap
    assert parent_dominant.contribution_score >= 0.5


# ==========================================
# TEST 2: PARENT vs COMPOSITE DEDUP (MAX SCORE)
# ==========================================

def test_parent_vs_composite_max_dedup(engine: AssociationEngine):
    """
    [UNIT] Ketika parent fragment juga composite source, deduplication
    harus pakai MAX score, bukan SUM.

    Setup:
        - parent_fragment_id = "shared_frag"
        - composite_analysis: shared_frag contribution_score = 0.50
        - Parent fragment score dari overlap = 0.75 (lebih tinggi)

    Expected:
        - shared_frag muncul SEKALI di dominant_sources
        - Score = max(0.50, 0.75) = 0.75
        - Bukan 1.25 (SUM) yang akan overflow [0, 1]

    Catatan: parent score = 0.75 karena:
        - parent tokens: {modal, bisnis, kopi, usaha, investasi} (5 tokens)
        - identity tokens: {modal, bisnis, kopi, investasi} (4 tokens overlap)
        - token_ratio = 4/5 = 0.80
        - max(token_ratio, identity_ratio) = 0.80
        - (sebenarnya score akan 0.80, tapi kita assert >= 0.50 saja
          untuk robustness terhadap formula scoring yang lebih kompleks)
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Bisnis",
        tokens={"bisnis": 5},
    )

    # Shared fragment: parent sekaligus composite source
    shared_frag = _make_fragment(
        frag_id="shared_frag",
        topic_key_id="primary_topic",
        tokens={"modal": 5, "bisnis": 5, "kopi": 5, "usaha": 5, "investasi": 5},
        fragment_key="Modal Bisnis Kopi",
        helper="pembahasan modal bisnis kopi",
        aggregated="modal bisnis kopi usaha",
    )

    # Composite dengan score 0.50 untuk shared_frag
    composite = _make_composite(
        sources=[
            ("shared_frag", "primary_topic", 0.50),
            ("other_frag", "other_topic", 0.30),
        ],
        primary_topic_key_id="primary_topic",
    )

    # Identity overlap kuat dengan shared_frag
    identity = _make_identity(["modal", "bisnis", "kopi", "investasi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[shared_frag],
        composite_analysis=composite,
        parent_fragment_id="shared_frag",  # parent = composite source
    )

    print(f"\nPARENT vs COMPOSITE DEDUP:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: score={d.contribution_score:.3f}")

    # Hitung berapa kali shared_frag muncul (harus 1, bukan 2)
    shared_occurrences = [
        d for d in result.dominant_sources if d.source_id == "shared_frag"
    ]
    assert len(shared_occurrences) == 1, (
        f"shared_frag harus muncul SEKALI, muncul {len(shared_occurrences)} kali"
    )

    shared_dominant = shared_occurrences[0]

    # Score harus >= 0.50 (minimal dari composite)
    assert shared_dominant.contribution_score >= 0.50

    # Score harus <= 1.0 (MAX rule, bukan SUM)
    # Jika SUM: 0.50 + 0.80 = 1.30 → overflow
    # Jika MAX: max(0.50, 0.80) = 0.80 → dalam [0, 1]
    assert shared_dominant.contribution_score <= 1.0, (
        f"Score {shared_dominant.contribution_score:.3f} > 1.0 "
        f"menandakan SUM rule dipakai, bukan MAX"
    )

    # Score harus >= 0.70 (parent overlap lebih kuat dari composite 0.50)
    # Ini bukti MAX rule: 0.80 (parent) > 0.50 (composite)
    assert shared_dominant.contribution_score >= 0.70


# ==========================================
# TEST 3: PARENT WINS WHEN STRONG OVERLAP
# ==========================================

def test_parent_wins_when_strong_overlap(engine: AssociationEngine):
    """
    [UNIT] Parent fragment dengan overlap kuat jadi PRIMARY.

    Setup:
        - Parent fragment overlap 5/5 dengan identity
        - Primary topic overlap lemah (1/5)
        - Tidak ada composite, tidak ada association

    Expected:
        - Parent fragment jadi PRIMARY (score tinggi + margin OK)
        - Primary topic jadi SECONDARY (atau tidak masuk jika terlalu lemah)

    Catatan: ini membuktikan bahwa structural hierarchy (parent) bisa
    lebih dominan dari structural ownership (primary topic) dalam
    kasus di mana identity fragment lebih cocok dengan parent daripada
    primary topic. Ini sesuai prinsip "dari mana fragment ini lahir".
    """
    # Primary topic dengan overlap LEMAH
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Bisnis Umum",
        tokens={"bisnis": 5, "manajemen": 5, "organisasi": 5, "hrd": 5, "strategi": 5},
        helper="bisnis umum manajemen",
    )

    # Parent fragment dengan overlap KUAT
    parent_frag = _make_fragment(
        frag_id="parent_frag",
        topic_key_id="primary_topic",
        tokens={"modal": 5, "kopi": 5, "murah": 5, "mahal": 5, "investasi": 5},
        fragment_key="Modal Kopi",
        helper="modal kopi murah mahal investasi",
        aggregated="modal kopi murah mahal investasi lengkap",
    )

    # Identity overlap kuat ke parent, lemah ke primary
    identity = _make_identity(["modal", "kopi", "murah", "mahal", "investasi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[parent_frag],
        parent_fragment_id="parent_frag",
    )

    print(f"\nPARENT WINS:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: score={d.contribution_score:.3f} "
              f"role={d.role.value} margin={d.margin_over_runner_up:.3f}")

    # Parent harus PRIMARY (score ~1.0, margin tinggi)
    parent_dominant = next(
        (d for d in result.dominant_sources if d.source_id == "parent_frag"),
        None,
    )
    assert parent_dominant is not None, "Parent harus masuk dominant_sources"
    assert parent_dominant.role == AssociationRole.PRIMARY, (
        f"Parent harus PRIMARY, dapat {parent_dominant.role.value}"
    )
    assert parent_dominant.contribution_score >= CONFIG.association.MIN_PRIMARY_SCORE
    assert parent_dominant.source_type == GraphNodeType.FRAGMENT

    # Score parent harus sangat tinggi (overlap 5/5 = 1.0)
    assert parent_dominant.contribution_score >= 0.90


# ==========================================
# TEST 4: NO PARENT → GRACEFUL DEGRADATION
# ==========================================

def test_no_parent_no_error(engine: AssociationEngine):
    """
    [UNIT] parent_fragment_id=None tidak menyebabkan error.

    Setup:
        - parent_fragment_id = None (fragment root, tidak punya parent)
        - Primary topic ada, identity overlap moderate

    Expected:
        - analyze() tetap jalan tanpa exception
        - dominant_sources hanya berisi primary topic (jika score > 0)
        - Tidak ada entry dengan source_id dari parent (karena parent None)

    Ini adalah backward compatibility test: existing callers yang
    tidak pass parent_fragment_id (default None) harus tetap jalan.
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Bisnis",
        tokens={"bisnis": 5, "kopi": 5},
        helper="bisnis kopi",
    )

    identity = _make_identity(["bisnis", "kopi", "modal"])

    # Panggil tanpa parent_fragment_id (default None)
    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[],
        parent_fragment_id=None,  # explicit None
    )

    print(f"\nNO PARENT:")
    print(f"  dominant_sources: {len(result.dominant_sources)}")
    for d in result.dominant_sources:
        print(f"    - {d.source_id}: {d.contribution_score:.3f}")

    # Tidak boleh ada exception (test berjalan sampai sini = OK)
    assert isinstance(result.dominant_sources, list)

    # Tidak ada entry dengan source_id None atau invalid
    for d in result.dominant_sources:
        assert d.source_id is not None
        assert d.source_id != ""
        assert d.source_id != "None"

    # Primary topic bisa masuk (jika score > 0), tapi itu tidak wajib
    # Yang penting: tidak ada error, tidak ada invalid entries


# ==========================================
# [END OF PARENT FRAGMENT DOMINANCE TEST SUITE]
# ==========================================
