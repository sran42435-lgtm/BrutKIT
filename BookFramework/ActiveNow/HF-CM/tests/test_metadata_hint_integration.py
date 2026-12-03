"""
tests/test_metadata_hint_integration.py

[ASSOCIATION EXPANSION - Batch K.2] VALIDATION SUITE — 8 KONDISI

Menguji integrasi end-to-end metadata hint resolution:
    1. _resolve_metadata_hints_to_clues (internal helper)
    2. analyze() dengan response_metadata (full flow)
    3. Metadata hints → POSITIVE clue → score boost → association

Prinsip kunci (dari review Batch K.1):
    "Metadata AI tidak boleh hanya disimpan, tapi harus BENAR-BENAR
     digunakan sebagai evidence association."

    Hint yang match known target → synthetic POSITIVE clue
    Hint yang tidak match → silently ignored (no new nodes)
    Clue strength tinggi (0.85-0.9) untuk membedakan dari signal biasa

Konfigurasi yang dipakai:
    - MIN_ASSOCIATION_TOKEN_OVERLAP = 0.20
    - MIN_ASSOCIATION_EVIDENCE_FAMILIES = 2
    - TOPIC_ASSOCIATION_THRESHOLD = 0.35
    - POSITIVE_CLUE_BONUS = 0.10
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
    FragmentMetadata,
    AssociationTarget,
    AssociationAnalysis,
    ResponseMetadata,
    GraphNodeType,
    ClueType,
    RelationshipType,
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


@pytest.fixture
def ref_time():
    return datetime(2023, 10, 25, 14, 0, 0)


# ==========================================
# HELPERS
# ==========================================

def _make_topic_key(
    key_id: str,
    title: str,
    tokens: dict,
    helper: str = "",
    aggregated: str = "",
    cooc: dict = None,
) -> TopicKey:
    """Buat TopicKey dengan token_profile."""
    return TopicKey(
        key_id=key_id,
        title=title,
        helper_description=helper,
        token_profile=tokens,
        co_occurrence_profile=cooc or {},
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
    cooc: dict = None,
) -> FragmentMetadata:
    """Buat FragmentMetadata dengan token_profile dan identity."""
    return FragmentMetadata(
        fragment_id=frag_id,
        topic_key_id=topic_key_id,
        session_id="test_session",
        created_at=datetime(2023, 10, 25, 14, 0, 0),
        payload_reference=f"pay_{frag_id}",
        token_profile=tokens,
        co_occurrence_profile=cooc or {},
        fragment_key=fragment_key,
        fragment_helper_description=helper,
        aggregated_helper_description=aggregated,
        depth=1,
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


def _make_response_metadata(
    fragment_key: str = "Test Fragment",
    helper: str = "",
    topic_hints: list = None,
    fragment_hints: list = None,
    positive_clues: list = None,
    confidence: float = 0.85,
) -> ResponseMetadata:
    """Buat ResponseMetadata dengan hints yang bisa dikontrol."""
    return ResponseMetadata(
        fragment_key=fragment_key,
        helper_description=helper,
        primary_topic_hint="",
        positive_clues=positive_clues or [],
        negative_clues=[],
        related_topic_hints=topic_hints or [],
        related_fragment_hints=fragment_hints or [],
        confidence=confidence,
        metadata_version="1",
    )


# ==========================================
# TESTS: HINT RESOLUTION (internal helper)
# ==========================================

def test_hint_resolves_by_exact_key_id(engine: AssociationEngine, ref_time):
    """
    [UNIT] Metadata hint match key_id exactly → clue generated.

    related_topic_hints: ["topic_a"]
    known TopicKey: key_id="topic_a"

    Expected: 1 POSITIVE clue dengan source "metadata_hint:topic"
    """
    topic_a = _make_topic_key(
        key_id="topic_a",
        title="Bisnis Kopi",
        tokens={"bisnis": 5, "kopi": 5},
    )

    metadata = _make_response_metadata(topic_hints=["topic_a"])

    clues = engine._resolve_metadata_hints_to_clues(
        response_metadata=metadata,
        all_topic_keys=[topic_a],
        candidate_fragments=[],
    )

    print(f"\nHINT BY KEY_ID: {len(clues)} clues")
    for c in clues:
        print(f"  - type={c.clue_type.value} tokens={c.tokens} source={c.source} strength={c.strength}")

    assert len(clues) == 1
    assert clues[0].clue_type == ClueType.POSITIVE
    assert clues[0].source == "metadata_hint:topic"
    assert clues[0].strength >= 0.85  # High confidence for LLM-specified hint


def test_hint_resolves_by_title_match(engine: AssociationEngine, ref_time):
    """
    [UNIT] Metadata hint match topic title (case-insensitive, stripped).

    related_topic_hints: ["Bisnis Kopi"]
    known TopicKey: title="Bisnis Kopi"

    Expected: 1 clue
    """
    topic_a = _make_topic_key(
        key_id="topic_a",
        title="Bisnis Kopi",
        tokens={"bisnis": 5, "kopi": 5},
        helper="pembahasan bisnis kopi",
    )

    # Test case variations
    for hint_text in ["Bisnis Kopi", "bisnis kopi", "  Bisnis Kopi  "]:
        metadata = _make_response_metadata(topic_hints=[hint_text])
        clues = engine._resolve_metadata_hints_to_clues(
            response_metadata=metadata,
            all_topic_keys=[topic_a],
            candidate_fragments=[],
        )
        assert len(clues) == 1, f"Failed for hint: '{hint_text}'"


def test_hint_resolves_by_partial_token_overlap(engine: AssociationEngine, ref_time):
    """
    [UNIT] Metadata hint dengan token overlap (>=50%) ke title.

    related_topic_hints: ["bisnis kopi rencana"] (3 tokens, 2 overlap dengan title)
    known TopicKey: title="Bisnis Kopi" (2 tokens)

    Ratio = 2/3 = 0.67 >= 0.50 → match

    Expected: 1 clue dengan tokens dari hint
    """
    topic_a = _make_topic_key(
        key_id="topic_a",
        title="Bisnis Kopi",
        tokens={"bisnis": 5, "kopi": 5},
    )

    metadata = _make_response_metadata(topic_hints=["bisnis kopi rencana"])

    clues = engine._resolve_metadata_hints_to_clues(
        response_metadata=metadata,
        all_topic_keys=[topic_a],
        candidate_fragments=[],
    )

    print(f"\nPARTIAL OVERLAP: {len(clues)} clues")
    assert len(clues) == 1
    # Tokens dari hint text (bukan dari title)
    assert "bisnis" in clues[0].tokens or "kopi" in clues[0].tokens


def test_hint_not_matched_silently_ignored(engine: AssociationEngine, ref_time):
    """
    [UNIT] Metadata hint tidak match known target → no clue, no crash.

    related_topic_hints: ["python programming"] (no known topic)

    Expected: 0 clues generated (silently ignored)
    """
    topic_a = _make_topic_key(
        key_id="topic_a",
        title="Bisnis Kopi",
        tokens={"bisnis": 5, "kopi": 5},
    )

    metadata = _make_response_metadata(topic_hints=["python programming"])

    clues = engine._resolve_metadata_hints_to_clues(
        response_metadata=metadata,
        all_topic_keys=[topic_a],
        candidate_fragments=[],
    )

    print(f"\nUNMATCHED HINT: {len(clues)} clues (expected 0)")
    assert len(clues) == 0


def test_fragment_hint_resolves_by_key(engine: AssociationEngine, ref_time):
    """
    [UNIT] Fragment hint match fragment_id atau fragment_key.

    related_fragment_hints: ["frag_a"] atau ["Modal Awal"]
    known fragment: id="frag_a", fragment_key="Modal Awal"

    Expected: 1 clue per match
    """
    frag_a = _make_fragment(
        frag_id="frag_a",
        topic_key_id="topic_a",
        tokens={"modal": 5, "bisnis": 5},
        fragment_key="Modal Awal",
        helper="pembahasan modal awal",
    )

    # Match by ID
    metadata_by_id = _make_response_metadata(fragment_hints=["frag_a"])
    clues_by_id = engine._resolve_metadata_hints_to_clues(
        response_metadata=metadata_by_id,
        all_topic_keys=[],
        candidate_fragments=[frag_a],
    )
    assert len(clues_by_id) == 1
    assert clues_by_id[0].source == "metadata_hint:fragment"

    # Match by fragment_key
    metadata_by_key = _make_response_metadata(fragment_hints=["Modal Awal"])
    clues_by_key = engine._resolve_metadata_hints_to_clues(
        response_metadata=metadata_by_key,
        all_topic_keys=[],
        candidate_fragments=[frag_a],
    )
    assert len(clues_by_key) == 1


# ==========================================
# TESTS: END-TO-END analyze() WITH METADATA
# ==========================================

def test_analyze_end_to_end_with_metadata_hints(
    engine: AssociationEngine,
    ref_time,
):
    """
    [INTEGRATION] analyze() dengan metadata hints → association + observability.

    Setup:
        - Primary topic: "Bisnis Utama" (excluded from associations)
        - Other topic: "Bisnis Kopi" dengan tokens {bisnis, kopi, modal}
        - Fragment identity: [bisnis, kopi, modal, investasi]
        - Metadata hints: ["Bisnis Kopi"]

    Expected:
        - topic "Bisnis Kopi" masuk associations (boosted by metadata hint)
        - evidence list berisi "metadata_hint"
        - reason string mention "metadata_hints_resolved=1"
        - positive_clues_used berisi hint clue
    """
    primary_key = _make_topic_key(
        key_id="primary_topic",
        title="Bisnis Utama",
        tokens={"bisnis": 5, "utama": 5},
    )
    other_key = _make_topic_key(
        key_id="other_topic",
        title="Bisnis Kopi",
        tokens={"bisnis": 5, "kopi": 5, "modal": 5},
        helper="pembahasan bisnis kopi modal",
        aggregated="Mencakup: bisnis, kopi, modal, investasi",
    )

    identity = _make_identity(["bisnis", "kopi", "modal", "investasi"])

    # Metadata dengan hint ke "Bisnis Kopi"
    metadata = _make_response_metadata(
        fragment_key="Test Fragment",
        helper="test helper",
        topic_hints=["Bisnis Kopi"],
    )

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_key, other_key],
        candidate_fragments=[],
        clues=[],
        composite_analysis=None,
        response_metadata=metadata,
    )

    print(f"\nEND-TO-END WITH METADATA HINTS:")
    print(f"  topic_associations: {len(result.topic_associations)}")
    for t in result.topic_associations:
        print(f"    - {t.target_id}: score={t.score:.3f} ev={t.evidence}")
    print(f"  positive_clues_used: {len(result.positive_clues_used)}")
    print(f"  reason: {result.reason}")

    # Verify association dibuat
    assert isinstance(result, AssociationAnalysis)
    assert len(result.topic_associations) >= 1

    # Find "other_topic" association
    other_assoc = next(
        (t for t in result.topic_associations if t.target_id == "other_topic"),
        None
    )
    assert other_assoc is not None, "other_topic harus muncul di associations"
    assert other_assoc.target_type == GraphNodeType.TOPIC_KEY

    # Verify "metadata_hint" masuk ke evidence list
    assert "metadata_hint" in other_assoc.evidence, (
        "metadata_hint harus tercatat sebagai evidence source"
    )

    # Verify primary topic NOT in associations
    primary_assoc = next(
        (t for t in result.topic_associations if t.target_id == "primary_topic"),
        None
    )
    assert primary_assoc is None, "primary topic harus di-exclude"

    # Verify metadata hints resolved count di reason
    assert "metadata_hints_resolved=1" in result.reason

    # Verify positive clues terpakai
    assert len(result.positive_clues_used) >= 1
    metadata_clues = [c for c in result.positive_clues_used if "metadata_hint" in c.source]
    assert len(metadata_clues) >= 1


def test_analyze_with_no_metadata(engine: AssociationEngine, ref_time):
    """
    [INTEGRATION] analyze() dengan response_metadata=None → normal path.

    Existing behavior harus tetap: tanpa hints, associations hanya
    berdasarkan token overlap + helper overlap.
    """
    topic_a = _make_topic_key(
        key_id="topic_a",
        title="Modal",
        tokens={"modal": 5, "bisnis": 5},
        helper="pembahasan modal bisnis",
        aggregated="modal bisnis investasi",
    )

    identity = _make_identity(["modal", "bisnis", "investasi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[topic_a],
        candidate_fragments=[],
        response_metadata=None,  # No metadata
    )

    print(f"\nNO METADATA PATH:")
    print(f"  topic_associations: {len(result.topic_associations)}")
    print(f"  reason: {result.reason}")

    # Behavior normal: associations bisa ada atau tidak berdasarkan token overlap
    # Yang penting: reason menyebutkan metadata_hints_resolved=0
    assert "metadata_hints_resolved=0" in result.reason


def test_metadata_hint_boosts_association_score(
    engine: AssociationEngine,
    ref_time,
):
    """
    [INTEGRATION] Metadata hint boost skor association target.

    Dua analisis identik:
        1. Tanpa metadata hints
        2. Dengan metadata hints yang match target

    Expected: score di (2) > score di (1) karena POSITIVE clue bonus.
    """
    topic_a = _make_topic_key(
        key_id="topic_a",
        title="Modal Bisnis",
        tokens={"modal": 5, "bisnis": 5, "investasi": 5, "dana": 5},
        helper="pembahasan modal bisnis investasi",
        aggregated="modal bisnis investasi dana awal",
    )

    identity = _make_identity(["modal", "bisnis", "investasi"])

    # Analysis 1: tanpa metadata
    result_no_hint = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[topic_a],
        candidate_fragments=[],
        response_metadata=None,
    )

    # Analysis 2: dengan metadata hint ke "Modal Bisnis"
    metadata = _make_response_metadata(
        fragment_key="Test",
        topic_hints=["Modal Bisnis"],
    )
    result_with_hint = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[topic_a],
        candidate_fragments=[],
        response_metadata=metadata,
    )

    # Extract scores
    score_no_hint = next(
        (t.score for t in result_no_hint.topic_associations if t.target_id == "topic_a"),
        0.0
    )
    score_with_hint = next(
        (t.score for t in result_with_hint.topic_associations if t.target_id == "topic_a"),
        0.0
    )

    print(f"\nMETADATA HINT BOOST:")
    print(f"  score tanpa hint: {score_no_hint:.3f}")
    print(f"  score dengan hint: {score_with_hint:.3f}")
    print(f"  boost: {score_with_hint - score_no_hint:.3f}")

    # Score dengan hint harus >= score tanpa hint
    # (boost via POSITIVE clue application)
    assert score_with_hint >= score_no_hint

    # Jika target muncul di kedua result, boost harus positif (clue applied)
    if score_no_hint > 0 and score_with_hint > 0:
        # Ada clue boost
        assert len(result_with_hint.positive_clues_used) >= 1
        # Minimal ada metadata_hint clue
        metadata_clues = [c for c in result_with_hint.positive_clues_used if "metadata_hint" in c.source]
        assert len(metadata_clues) >= 1

# ==========================================
# TEST: SKENARIO A / N2-10 — PRIMARY HINT BENAR MASUK DOMINANCE
# ==========================================

def test_scenario_a_primary_hint_correct_enters_dominance(
    engine: AssociationEngine,
    ref_time,
):
    """
    [Skenario A + N2-10] primary_topic_hint cocok dengan primary TopicKey
    → metadata evidence masuk ke perhitungan dominance.

    Primary TopicKey: Bisnis Kopi
    Metadata: primary_topic_hint = "Bisnis Kopi"
    Identity: bisnis, kopi, modal

    Expected: primary dominance punya evidence metadata_hint (RELATIONAL).
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Bisnis Kopi",
        tokens={"bisnis": 5, "kopi": 5, "modal": 5},
        helper="bisnis kopi modal",
        aggregated="bisnis kopi modal usaha",
    )
    identity = _make_identity(["bisnis", "kopi", "modal"])

    metadata = ResponseMetadata(
        fragment_key="Test Fragment",
        helper_description="test helper",
        primary_topic_hint="Bisnis Kopi",
        confidence=0.85,
        metadata_version="1",
    )

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[],
        response_metadata=metadata,
    )

    prim = next(
        (d for d in result.dominant_sources if d.source_id == "primary_topic"),
        None,
    )
    assert prim is not None, "primary TopicKey harus masuk dominance"

    # metadata_hint harus hadir sebagai evidence di trace primary
    prim_trace = prim.contribution_traces[0]
    assert "metadata_hint" in prim_trace.evidence_support, (
        "Primary hint yang valid harus menjadi evidence dominance"
    )
    assert prim_trace.evidence_support["metadata_hint"] == pytest.approx(
        0.9, abs=0.01
    )


# ==========================================
# TEST: SKENARIO B / N2-11 — PRIMARY HINT SALAH, PRIMARY TIDAK BONUS
# ==========================================

def test_scenario_b_primary_hint_wrong_no_bonus(
    engine: AssociationEngine,
    ref_time,
):
    """
    [Skenario B + N2-11] primary_topic_hint menunjuk TopicKey LAIN.
    Primary TopicKey TIDAK boleh menerima bonus metadata.

    Primary TopicKey: Bisnis Kopi
    Metadata: primary_topic_hint = "Pemrograman C++" (topik lain)
    Identity: bisnis, kopi, modal

    Expected: primary dominance TIDAK punya metadata_hint evidence.
    Structural ownership tetap (primary masih primary).
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Bisnis Kopi",
        tokens={"bisnis": 5, "kopi": 5, "modal": 5},
        helper="bisnis kopi modal",
    )
    other_topic = _make_topic_key(
        key_id="other_topic",
        title="Pemrograman C++",
        tokens={"pemrograman": 5, "c++": 5},
        helper="pemrograman c++",
    )
    identity = _make_identity(["bisnis", "kopi", "modal"])

    metadata = ResponseMetadata(
        fragment_key="Test Fragment",
        helper_description="test helper",
        primary_topic_hint="Pemrograman C++",
        confidence=0.85,
        metadata_version="1",
    )

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic, other_topic],
        candidate_fragments=[],
        response_metadata=metadata,
    )

    prim = next(
        (d for d in result.dominant_sources if d.source_id == "primary_topic"),
        None,
    )
    assert prim is not None, "primary tetap masuk dominance (ownership tidak berubah)"

    prim_trace = prim.contribution_traces[0]
    assert "metadata_hint" not in prim_trace.evidence_support, (
        "Primary hint yang menunjuk topik lain TIDAK boleh memperkuat primary"
    )


# ==========================================
# TEST: N2-12 — HINT VS IDENTITY BER TENTANGAN
# ==========================================

def test_n2_12_primary_hint_conflicts_with_identity(
    engine: AssociationEngine,
    ref_time,
):
    """
    [N2-12] Primary hint cocok dengan primary TopicKey, tetapi identity
    TIDAK overlap. Metadata TIDAK boleh otomatis memenangkan primary.

    Primary tokens {bisnis, kopi}, identity [python, coding, java]
    → identity basis 0 → metadata tidak menambah → primary tidak masuk.
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Bisnis Kopi",
        tokens={"bisnis": 5, "kopi": 5},
        helper="bisnis kopi",
    )
    identity = _make_identity(["python", "coding", "java"])

    metadata = ResponseMetadata(
        fragment_key="Test Fragment",
        helper_description="test helper",
        primary_topic_hint="Bisnis Kopi",
        confidence=0.85,
        metadata_version="1",
    )

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[],
        response_metadata=metadata,
    )

    prim = next(
        (d for d in result.dominant_sources if d.source_id == "primary_topic"),
        None,
    )
    # Tanpa identity basis, primary tidak boleh menang hanya dari metadata.
    # Ia boleh tidak masuk dominance sama sekali, atau masuk tanpa metadata.
    if prim is not None:
        prim_trace = prim.contribution_traces[0]
        assert "metadata_hint" not in prim_trace.evidence_support, (
            "Metadata tidak boleh memenangkan primary tanpa identity basis"
        )


# ==========================================
# TEST: N2-16 — RELATED TOPIC HINT HANYA PERKUAT TARGET
# ==========================================

def test_n2_16_related_topic_only_target_boosted(
    engine: AssociationEngine,
    ref_time,
):
    """
    [N2-16] related_topic_hint hanya memperkuat TopicKey yang dituju,
    bukan TopicKey lain yang berbagi token.
    """
    topic_a = _make_topic_key(
        key_id="topic_a",
        title="Modal Bisnis",
        tokens={"modal": 5, "bisnis": 5, "investasi": 5},
        helper="modal bisnis investasi",
        aggregated="modal bisnis investasi",
    )
    topic_b = _make_topic_key(
        key_id="topic_b",
        title="Modal Travel",
        tokens={"modal": 5, "travel": 5, "wisata": 5},
        helper="modal travel wisata",
        aggregated="modal travel wisata",
    )
    identity = _make_identity(["modal", "bisnis", "investasi"])

    metadata = _make_response_metadata(
        fragment_key="Test",
        topic_hints=["Modal Bisnis"],   # bound ke topic_a
    )

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[topic_a, topic_b],
        candidate_fragments=[],
        response_metadata=metadata,
    )

    assoc_a = next(
        (t for t in result.topic_associations if t.target_id == "topic_a"),
        None,
    )
    assoc_b = next(
        (t for t in result.topic_associations if t.target_id == "topic_b"),
        None,
    )

    assert assoc_a is not None, "topic_a harus masuk associations"
    assert "metadata_hint" in assoc_a.evidence, (
        "topic_a (target hint) harus diperkuat metadata_hint"
    )

    # topic_b berbagi token "modal" tapi BUKAN target hint
    if assoc_b is not None:
        assert "metadata_hint" not in assoc_b.evidence, (
            "topic_b tidak boleh menerima metadata_hint yang diikat ke topic_a"
        )


# ==========================================
# TEST: N2-17 — RELATED FRAGMENT HINT HANYA PERKUAT TARGET
# ==========================================

def test_n2_17_related_fragment_only_target_boosted(
    engine: AssociationEngine,
    ref_time,
):
    """
    [N2-17] related_fragment_hint hanya memperkuat Fragment yang dituju.
    """
    frag_a = _make_fragment(
        frag_id="frag_a",
        topic_key_id="topic_x",
        tokens={"modal": 5, "bisnis": 5, "investasi": 5},
        fragment_key="Modal Bisnis",
        helper="modal bisnis investasi",
        aggregated="modal bisnis investasi",
    )
    frag_b = _make_fragment(
        frag_id="frag_b",
        topic_key_id="topic_y",
        tokens={"modal": 5, "travel": 5, "wisata": 5},
        fragment_key="Modal Travel",
        helper="modal travel wisata",
        aggregated="modal travel wisata",
    )
    identity = _make_identity(["modal", "bisnis", "investasi"])

    metadata = _make_response_metadata(
        fragment_key="Test",
        fragment_hints=["Modal Bisnis"],   # bound ke frag_a
    )

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[],
        candidate_fragments=[frag_a, frag_b],
        response_metadata=metadata,
    )

    assoc_a = next(
        (t for t in result.fragment_associations if t.target_id == "frag_a"),
        None,
    )
    assoc_b = next(
        (t for t in result.fragment_associations if t.target_id == "frag_b"),
        None,
    )

    assert assoc_a is not None, "frag_a harus masuk fragment associations"
    assert "metadata_hint" in assoc_a.evidence, (
        "frag_a (target hint) harus diperkuat metadata_hint"
    )

    if assoc_b is not None:
        assert "metadata_hint" not in assoc_b.evidence, (
            "frag_b tidak boleh menerima metadata_hint yang diikat ke frag_a"
        )


# ==========================================
# TEST: N2-19 — METADATA MALFORMED FALLBACK
# ==========================================

def test_n2_19_metadata_malformed_fallback(
    engine: AssociationEngine,
    ref_time,
):
    """
    [N2-19] Metadata dengan hints yang tidak resolve dan confidence rendah
    TIDAK merusak pipeline. analyze() tetap berjalan normal.
    """
    topic_a = _make_topic_key(
        key_id="topic_a",
        title="Modal",
        tokens={"modal": 5, "bisnis": 5},
        helper="modal bisnis",
        aggregated="modal bisnis investasi",
    )
    identity = _make_identity(["modal", "bisnis", "investasi"])

    metadata = _make_response_metadata(
        fragment_key="",
        helper="",
        topic_hints=["zzz tidak dikenal"],
        fragment_hints=["qqq tidak dikenal"],
        confidence=0.1,
    )

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[topic_a],
        candidate_fragments=[],
        response_metadata=metadata,
    )

    # Pipeline tetap jalan
    assert isinstance(result, AssociationAnalysis)
    # Hints tidak resolve → tidak ada clue metadata
    assert "metadata_hints_resolved=0" in result.reason


# ==========================================
# TEST: N2-20 — MULTIPLE HINTS TANPA SALAH BINDING
# ==========================================

def test_n2_20_multiple_hints_no_cross_binding(
    engine: AssociationEngine,
    ref_time,
):
    """
    [N2-20] Beberapa hints sekaligus harus masing-masing terikat ke
    target yang benar, tanpa salah binding antar-target.
    """
    topic_a = _make_topic_key(
        key_id="topic_a", title="Bisnis Kopi",
        tokens={"bisnis": 5, "kopi": 5}, helper="bisnis kopi",
    )
    topic_b = _make_topic_key(
        key_id="topic_b", title="Bisnis Teh",
        tokens={"bisnis": 5, "teh": 5}, helper="bisnis teh",
    )
    frag_a = _make_fragment(
        frag_id="frag_a", topic_key_id="topic_a",
        tokens={"modal": 5, "kopi": 5},
        fragment_key="Modal Kopi", helper="modal kopi",
    )

    metadata = _make_response_metadata(
        fragment_key="Test",
        topic_hints=["Bisnis Kopi", "Bisnis Teh"],
        fragment_hints=["Modal Kopi"],
    )

    clues = engine._resolve_metadata_hints_to_clues(
        response_metadata=metadata,
        all_topic_keys=[topic_a, topic_b],
        candidate_fragments=[frag_a],
    )

    assert len(clues) == 3, f"Harus 3 clue (2 topic + 1 fragment), dapat {len(clues)}"

    by_target = {c.resolved_target_id: c for c in clues}
    assert "topic_a" in by_target
    assert "topic_b" in by_target
    assert "frag_a" in by_target

    # Tipe binding benar untuk masing-masing
    assert by_target["topic_a"].resolved_target_type == GraphNodeType.TOPIC_KEY
    assert by_target["topic_b"].resolved_target_type == GraphNodeType.TOPIC_KEY
    assert by_target["frag_a"].resolved_target_type == GraphNodeType.FRAGMENT

    # Tidak ada clue yang source-nya tertukar antar target
    assert by_target["topic_a"].source == "metadata_hint:topic"
    assert by_target["topic_b"].source == "metadata_hint:topic"
    assert by_target["frag_a"].source == "metadata_hint:fragment"
# ==========================================
# [END OF METADATA HINT INTEGRATION TEST SUITE]
# ==========================================

