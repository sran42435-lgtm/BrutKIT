"""
tests/test_source_dominance.py

[ASSOCIATION EXPANSION - Batch L.7 AUDIT KEDUA ITEM 8] SUITE — 14 KONDISI

Menguji dominance pool, deduplication, independensi bukti, dan akurasi
support aktual jalur association.

KELOMPOK A — Pool & ranking:
    1. Primary structural TopicKey masuk dominance pool
    2. Composite sources masuk dominance pool
    3. Deduplication memakai MAX score, bukan SUM
    4. Primary topic kuat menjadi PRIMARY
    5. Composite source bisa PRIMARY saat primary lemah
    6. Skor berdekatan → semua SECONDARY (tidak ada PRIMARY palsu)
    7. New topic (primary=None) tidak punya TOPIC_KEY dari primary
    8. Field observability lengkap

KELOMPOK B — Deduplication & independensi bukti:
    9.  Dedup mempertahankan provenance per jalur
    10. Dedup TIDAK menjumlahkan skor antar jalur
    11. Bukti independent vs correlated → normalized BERBEDA, raw SAMA
    12. evidence_confidence dipertahankan pada hasil dominance

KELOMPOK C — Audit kedua (BARU):
    13. Association mengirim support AKTUAL per evidence, bukan proxy
    14. Confidence dari association TIDAK dihitung dari proxy skor akhir

Prinsip kunci (dari review arsitek):
    "Jangan memberikan bonus independensi hanya karena source_count
     lebih dari satu."

    "Association support masih berupa pengulangan skor akhir, sehingga
     evidence confidence belum sepenuhnya dapat dipercaya."

PENTING — INDEPENDENCE BERBASIS NAMA EVIDENCE, BUKAN FAMILY
    Dua jalur dengan family sama belum tentu correlated:
        parent    {token, identity}  → LEXICAL + CONTEXTUAL
        composite {token, helper}    → LEXICAL + CONTEXTUAL
    Family sama, tetapi instrumen CONTEXTUAL berbeda → helper unik.

    Untuk kasus BENAR-BENAR correlated, semua jalur harus melaporkan
    NAMA EVIDENCE yang sama. Test 11 memakai ["token","identity"] pada
    composite agar identik dengan parent & association.

PENTING — Helper _make_composite meniru CompositeMemoryAnalyzer nyata:
    - menerima BASE_OVERLAP (bukan contribution_score)
    - contribution_score = min(1.0, base + CROSS_TOPIC_BONUS) bila cross
    - mengisi base_overlap_score dan evidence_support

    Bentuk tuple source:
        (frag_id, topic_id, base)                 → evidence global
        (frag_id, topic_id, base, evidence_names) → evidence per-source

Konfigurasi dari CONFIG (tidak dikarang):
    MIN_PRIMARY_SCORE, DOMINANT_SOURCE_MARGIN, MAX_DOMINANT_SOURCES,
    CROSS_TOPIC_CONTRIBUTION_BONUS, POSITIVE_CLUE_BONUS,
    MIN_ASSOCIATION_TOKEN_OVERLAP
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
from datetime import datetime
from typing import Optional, List, Tuple
from zoneinfo import ZoneInfo

from config import CONFIG
from models import (
    TopicKey,
    FragmentMetadata,
    AssociationRole,
    GraphNodeType,
    CompositeSourceAnalysis,
    FragmentSourceContribution,
    EvidenceFamily,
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

def _make_topic_key(
    key_id: str,
    title: str,
    tokens: dict,
    helper: str = "",
    aggregated: str = "",
    cooc: dict = None,
) -> TopicKey:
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
    sources: list,
    primary_topic_key_id: Optional[str] = None,
    evidence_names: Optional[list] = None,
    terms_map: Optional[dict] = None,
) -> CompositeSourceAnalysis:
    """
    Build CompositeSourceAnalysis MENIRU CompositeMemoryAnalyzer nyata.

    sources berisi BASE_OVERLAP, bukan contribution_score.
    Helper menghitung contribution dengan formula analyzer:
        contribution = min(1.0, base + CROSS_TOPIC_BONUS)  bila cross
        contribution = base                                bila tidak

    Dan mengisi field yang diserahkan analyzer nyata:
        base_overlap_score = base
        evidence_support   = {name: base for name in evidence}

    Bentuk tuple:
        (frag_id, topic_id, base)                  → evidence_names global
        (frag_id, topic_id, base, evidence_names)  → evidence per-source

    CATATAN: is_composite = True hanya jika len(sources) >= 2.

    evidence_names mengontrol NAMA evidence (bukan hanya family):
        ["token"]             → LEXICAL
        ["token","helper"]    → LEXICAL + CONTEXTUAL (default)
        ["token","identity"]  → LEXICAL + CONTEXTUAL (nama sama dgn parent)
        ["graph"]             → RELATIONAL

    ["token","helper"] dan ["token","identity"] menghasilkan FAMILY sama
    tetapi NAMA evidence berbeda — dipakai untuk menguji apakah
    independence check membaca bukti aktual.
    """
    if evidence_names is None:
        evidence_names = ["token", "helper"]

    bonus = CONFIG.composite.CROSS_TOPIC_CONTRIBUTION_BONUS

    contributions = []
    for entry in sources:
        if len(entry) == 4:
            frag_id, topic_id, base_overlap, per_source_evidence = entry
        else:
            frag_id, topic_id, base_overlap = entry
            per_source_evidence = evidence_names

        is_cross = (topic_id != primary_topic_key_id)
        contribution = base_overlap
        if is_cross:
            contribution = min(1.0, base_overlap + bonus)

        contributions.append(FragmentSourceContribution(
            fragment_id=frag_id,
            topic_key_id=topic_id,
            fragment_key=f"Frag {frag_id}",
            contribution_score=contribution,
            supporting_evidence_names=list(per_source_evidence),
            is_cross_topic=is_cross,
            base_overlap_score=base_overlap,
            evidence_support={name: base_overlap for name in per_source_evidence},
            # [AUDIT KETIGA ITEM 9] Identitas konkret bukti per evidence.
            # Analyzer nyata mengisinya dari irisan resp_tokens. Di test,
            # terms_map menyediakannya eksplisit agar independence check
            # diuji pada ISI bukti, bukan nama kategori.
            evidence_terms={
                k: list(v)
                for k, v in ((terms_map or {}).get(frag_id, {})).items()
            },
        ))

    return CompositeSourceAnalysis(
        is_composite=len(sources) >= 2,
        sources=contributions,
        source_fragment_ids=[s[0] for s in sources],
        distinct_topic_count=len(set(s[1] for s in sources)),
        primary_topic_key_id=primary_topic_key_id,
        reason=f"{len(sources)} composite sources",
    )


def _get_dominant(result, source_id: str):
    """Ambil DominantAssociation by source_id, atau None."""
    return next(
        (d for d in result.dominant_sources if d.source_id == source_id),
        None,
    )


# ==========================================
# TEST 1: PRIMARY TOPIC INCLUDED IN DOMINANCE
# ==========================================

def test_primary_topic_included_in_dominance(engine: AssociationEngine):
    """
    [UNIT] Primary TopicKey masuk dominance pool jika score signifikan.
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Bisnis Kopi",
        tokens={"bisnis": 5, "kopi": 5, "modal": 5, "usaha": 5},
        helper="bisnis kopi modal usaha",
        aggregated="bisnis kopi modal usaha",
    )

    identity = _make_identity(["bisnis", "kopi", "modal", "usaha", "strategi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[],
    )

    print(f"\nPRIMARY TOPIC DOMINANCE:")
    for d in result.dominant_sources:
        print(f"    - {d.source_id}: raw={d.raw_score:.3f} "
              f"score={d.contribution_score:.3f} role={d.role.value}")

    primary_dominant = _get_dominant(result, "primary_topic")
    assert primary_dominant is not None, "Primary topic harus masuk dominant_sources"
    assert primary_dominant.source_type == GraphNodeType.TOPIC_KEY
    assert primary_dominant.contribution_score > 0.0


# ==========================================
# TEST 2: COMPOSITE SOURCES IN DOMINANCE
# ==========================================

def test_composite_sources_included_in_dominance(engine: AssociationEngine):
    """
    [UNIT] Composite sources masuk dominance pool dengan basis overlap
    yang dibaca dari analyzer.

    frag_a base 0.82 (cross) → contribution 0.97
    frag_b base 0.58 (cross) → contribution 0.73
    candidate_fragments kosong → koreksi basis tidak aktif → base dipakai
    normalized frag_a = 0.82, frag_b = 0.58
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Bisnis",
        tokens={"bisnis": 5},
    )

    composite = _make_composite(
        sources=[
            ("frag_a", "topic_a", 0.82),
            ("frag_b", "topic_b", 0.58),
        ],
        primary_topic_key_id="primary_topic",
    )

    identity = _make_identity(["bisnis", "kopi", "modal"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[],
        composite_analysis=composite,
    )

    print(f"\nCOMPOSITE SOURCES DOMINANCE:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"score={d.contribution_score:.3f} role={d.role.value}")

    source_ids = [d.source_id for d in result.dominant_sources]
    assert "frag_a" in source_ids
    assert "frag_b" in source_ids

    frag_a = _get_dominant(result, "frag_a")
    assert frag_a.contribution_score == pytest.approx(0.82, abs=0.01)
    assert frag_a.source_type == GraphNodeType.FRAGMENT

    assert frag_a.raw_score > frag_a.contribution_score, (
        "raw (contribution + bonus) harus > normalized (basis overlap)"
    )


# ==========================================
# TEST 3: DEDUPLICATION - MAX SCORE
# ==========================================

def test_dedup_uses_max_score(engine: AssociationEngine):
    """
    [UNIT] Sumber dari multiple channels → MAX score, bukan SUM.

    shared_frag composite base 0.50, association token overlap 3/3 = 1.0
    basis = max(0.50, 1.0) = 1.0
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Bisnis",
        tokens={"bisnis": 5},
    )

    shared_frag = _make_fragment(
        frag_id="shared_frag",
        topic_key_id="other_topic",
        tokens={"modal": 5, "bisnis": 5, "investasi": 5},
        fragment_key="Modal Bisnis",
        helper="pembahasan modal bisnis investasi",
        aggregated="modal bisnis investasi",
    )

    composite = _make_composite(
        sources=[
            ("shared_frag", "other_topic", 0.50),
            ("other_frag", "yet_another", 0.30),
        ],
        primary_topic_key_id="primary_topic",
    )

    identity = _make_identity(["modal", "bisnis", "investasi", "strategi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[shared_frag],
        composite_analysis=composite,
    )

    print(f"\nDEDUP MAX SCORE:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"score={d.contribution_score:.3f}")

    shared_entries = [
        d for d in result.dominant_sources if d.source_id == "shared_frag"
    ]
    assert len(shared_entries) == 1, (
        f"shared_frag harus 1x, dapat {len(shared_entries)}x (double-counting)"
    )

    shared_dominant = shared_entries[0]

    assert shared_dominant.contribution_score <= 1.0, (
        f"Score {shared_dominant.contribution_score:.3f} > 1.0 → SUM dipakai"
    )
    assert shared_dominant.contribution_score >= 0.50
    assert shared_dominant.contribution_score >= 0.70, (
        f"Score {shared_dominant.contribution_score:.3f} < 0.70 → MAX tidak bekerja"
    )


# ==========================================
# TEST 4: PRIMARY WINS WHEN STRONG
# ==========================================

def test_primary_wins_when_strong_overlap(engine: AssociationEngine):
    """
    [UNIT] Primary topic overlap kuat → PRIMARY.
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Bisnis Kopi Modal",
        tokens={"bisnis": 5, "kopi": 5, "modal": 5, "usaha": 5, "strategi": 5},
        helper="bisnis kopi modal usaha strategi",
        aggregated="bisnis kopi modal usaha strategi lengkap",
    )

    other_topic = _make_topic_key(
        key_id="other_topic",
        title="Programming",
        tokens={"python": 5, "code": 5},
        helper="programming python code",
    )

    identity = _make_identity(["bisnis", "kopi", "modal", "usaha", "strategi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic, other_topic],
        candidate_fragments=[],
    )

    print(f"\nPRIMARY WINS:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: score={d.contribution_score:.3f} "
              f"role={d.role.value} margin={d.margin_over_runner_up:.3f}")

    primary_dominant = _get_dominant(result, "primary_topic")
    assert primary_dominant is not None
    assert primary_dominant.role == AssociationRole.PRIMARY
    assert primary_dominant.contribution_score >= CONFIG.association.MIN_PRIMARY_SCORE


# ==========================================
# TEST 5: COMPOSITE WINS WHEN PRIMARY WEAK
# ==========================================

def test_composite_wins_when_primary_weak(engine: AssociationEngine):
    """
    [UNIT] Composite source bisa PRIMARY saat primary topic lemah.

    primary: token 1/5 = 0.20, helper 1/2 = 0.50 → raw 0.50, normalized 0.50
    strong_frag composite base 0.82 → normalized 0.82
    margin 0.32 ≥ 0.15 → strong_frag PRIMARY
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Bisnis",
        tokens={"bisnis": 5, "strategi": 5, "manajemen": 5, "organisasi": 5, "hrd": 5},
        helper="bisnis strategi",
    )

    composite = _make_composite(
        sources=[
            ("strong_frag", "topic_a", 0.82),
            ("weak_frag", "topic_b", 0.30),
        ],
        primary_topic_key_id="primary_topic",
    )

    identity = _make_identity(["bisnis", "modal", "kopi", "murah", "investasi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[],
        composite_analysis=composite,
    )

    print(f"\nCOMPOSITE WINS:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"score={d.contribution_score:.3f} role={d.role.value}")

    strong_dominant = _get_dominant(result, "strong_frag")
    assert strong_dominant is not None
    assert strong_dominant.role == AssociationRole.PRIMARY
    assert strong_dominant.contribution_score == pytest.approx(0.82, abs=0.01)


# ==========================================
# TEST 6: CLOSE SCORES → ALL SECONDARY
# ==========================================

def test_close_scores_all_secondary(engine: AssociationEngine):
    """
    [UNIT] Skor berdekatan → semua SECONDARY, tidak ada PRIMARY palsu.
    bases 0.65, 0.62, 0.60 → margin 0.03 < DOMINANT_SOURCE_MARGIN.
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary",
        tokens={"primary": 5},
    )

    composite = _make_composite(
        sources=[
            ("frag_a", "topic_a", 0.65),
            ("frag_b", "topic_b", 0.62),
            ("frag_c", "topic_c", 0.60),
        ],
        primary_topic_key_id="primary_topic",
    )

    identity = _make_identity(["bisnis", "kopi", "modal"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[],
        composite_analysis=composite,
    )

    print(f"\nCLOSE SCORES:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: score={d.contribution_score:.3f} "
              f"role={d.role.value} margin={d.margin_over_runner_up:.3f}")

    assert len(result.dominant_sources) > 0

    top = result.dominant_sources[0]
    assert top.margin_over_runner_up < CONFIG.association.DOMINANT_SOURCE_MARGIN

    for d in result.dominant_sources:
        assert d.role == AssociationRole.SECONDARY, (
            f"Source {d.source_id} margin {d.margin_over_runner_up:.3f} "
            f"harus SECONDARY, dapat {d.role.value}"
        )


# ==========================================
# TEST 7: NEW TOPIC → NO PRIMARY TOPIC_KEY
# ==========================================

def test_new_topic_no_primary_in_dominance(engine: AssociationEngine):
    """
    [UNIT] primary_topic_key_id=None → tidak ada TOPIC_KEY dari primary.
    """
    composite = _make_composite(
        sources=[
            ("frag_a", "topic_a", 0.75),
            ("frag_b", "topic_b", 0.55),
        ],
        primary_topic_key_id=None,
    )

    identity = _make_identity(["bisnis", "kopi", "modal"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id=None,
        new_fragment_id="new_frag",
        all_topic_keys=[],
        candidate_fragments=[],
        composite_analysis=composite,
    )

    print(f"\nNEW TOPIC DOMINANCE:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: score={d.contribution_score:.3f} "
              f"role={d.role.value} type={d.source_type.value}")

    for d in result.dominant_sources:
        assert d.source_type == GraphNodeType.FRAGMENT

    frag_a = _get_dominant(result, "frag_a")
    assert frag_a is not None
    assert frag_a.role == AssociationRole.PRIMARY


# ==========================================
# TEST 8: OBSERVABILITY FIELDS
# ==========================================

def test_dominance_observability_fields(engine: AssociationEngine):
    """
    [UNIT] Setiap DominantAssociation punya field observability lengkap.
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Bisnis Kopi",
        tokens={"bisnis": 5, "kopi": 5},
        helper="bisnis kopi",
    )

    composite = _make_composite(
        sources=[
            ("frag_a", "topic_a", 0.70),
        ],
        primary_topic_key_id="primary_topic",
    )

    identity = _make_identity(["bisnis", "kopi", "modal"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[],
        composite_analysis=composite,
    )

    print(f"\nOBSERVABILITY FIELDS:")
    assert len(result.dominant_sources) > 0

    for d in result.dominant_sources:
        print(f"  - id={d.source_id}, type={d.source_type.value}, "
              f"score={d.contribution_score:.3f}, role={d.role.value}, "
              f"label='{d.label}', margin={d.margin_over_runner_up:.3f}")

        assert d.source_id
        assert isinstance(d.source_type, GraphNodeType)
        assert isinstance(d.contribution_score, float)
        assert d.contribution_score >= 0.0
        assert isinstance(d.role, AssociationRole)
        assert d.label
        assert isinstance(d.margin_over_runner_up, float)
        assert d.margin_over_runner_up >= 0.0


# ==========================================
# TEST 9: DEDUP PRESERVES PROVENANCE
# ==========================================

def test_dedup_preserves_provenance_across_channels(engine: AssociationEngine):
    """
    [UNIT] Satu sumber dari beberapa jalur tetap SATU kandidat,
    tetapi provenance setiap jalur dapat ditelusuri.

    shared_frag via 3 jalur:
        parent 0.6667, composite 0.40, association 0.6667

    Expected: 1 kandidat, 3 trace, composite raw ≠ parent raw,
    kandidat raw_score = MAX raw jalur.
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary",
        tokens={"primary": 5},
    )

    shared_frag = _make_fragment(
        frag_id="shared_frag",
        topic_key_id="primary_topic",
        tokens={"modal": 5, "bisnis": 5, "kopi": 5},
        fragment_key="Modal Bisnis",
        helper="modal bisnis kopi",
        aggregated="modal bisnis kopi",
    )

    filler = _make_fragment(
        frag_id="filler",
        topic_key_id="other_topic",
        tokens={"xyz": 5, "abc": 5},
        fragment_key="Filler",
        helper="filler",
    )

    composite = _make_composite(
        sources=[
            ("shared_frag", "primary_topic", 0.40),
            ("filler", "other_topic", 0.30),
        ],
        primary_topic_key_id="primary_topic",
    )

    identity = _make_identity(["modal", "bisnis", "investasi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[shared_frag, filler],
        composite_analysis=composite,
        parent_fragment_id="shared_frag",
    )

    print(f"\nDEDUP PRESERVES PROVENANCE:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"score={d.contribution_score:.3f} "
              f"sources={d.evidence_sources}")
        for t in d.contribution_traces:
            print(f"      {t.source_channel}: raw={t.raw_score:.3f} "
                  f"calibrated={t.calibrated_score:.3f}")

    entries = [
        d for d in result.dominant_sources if d.source_id == "shared_frag"
    ]
    assert len(entries) == 1, (
        f"Dedup harus 1 kandidat, dapat {len(entries)}"
    )

    shared = entries[0]

    assert set(shared.evidence_sources) == {"parent", "composite", "association"}, (
        f"Jalur harus lengkap, dapat {shared.evidence_sources}"
    )

    traces = shared.contribution_traces
    assert len(traces) == 3, f"Harus 3 trace, dapat {len(traces)}"

    raw_by_channel = {t.source_channel: t.raw_score for t in traces}

    assert raw_by_channel["composite"] == pytest.approx(0.40, abs=0.01)
    assert raw_by_channel["parent"] == pytest.approx(2.0 / 3.0, abs=0.01)
    assert raw_by_channel["composite"] != raw_by_channel["parent"], (
        "Provenance hilang: raw composite dan parent tidak boleh tersamar"
    )

    for t in traces:
        assert len(t.evidence_support) > 0
        assert len(t.evidence_families) > 0

    assert shared.raw_score == pytest.approx(
        max(raw_by_channel.values()), abs=0.01
    )


# ==========================================
# TEST 10: DEDUP NO SUM
# ==========================================

def test_dedup_does_not_sum_channel_scores(engine: AssociationEngine):
    """
    [UNIT] Deduplication TIDAK menjumlahkan skor antar jalur.

    shared_frag via 3 jalur: 0.6667 + 0.60 + 0.6667 = 1.9334
    Expected: raw = MAX (0.6667), bukan SUM.
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary",
        tokens={"primary": 5},
    )

    shared_frag = _make_fragment(
        frag_id="shared_frag",
        topic_key_id="primary_topic",
        tokens={"modal": 5, "bisnis": 5, "kopi": 5},
        fragment_key="Modal Bisnis",
        helper="modal bisnis kopi",
        aggregated="modal bisnis kopi",
    )

    filler = _make_fragment(
        frag_id="filler",
        topic_key_id="other_topic",
        tokens={"xyz": 5, "abc": 5},
        fragment_key="Filler",
        helper="filler",
    )

    composite = _make_composite(
        sources=[
            ("shared_frag", "primary_topic", 0.60),
            ("filler", "other_topic", 0.30),
        ],
        primary_topic_key_id="primary_topic",
    )

    identity = _make_identity(["modal", "bisnis", "investasi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[shared_frag, filler],
        composite_analysis=composite,
        parent_fragment_id="shared_frag",
    )

    print(f"\nDEDUP NO SUM:")
    shared = _get_dominant(result, "shared_frag")
    assert shared is not None

    raw_sum = sum(t.raw_score for t in shared.contribution_traces)
    raw_max = max(t.raw_score for t in shared.contribution_traces)
    calibrated_max = max(
        t.calibrated_score for t in shared.contribution_traces
    )

    print(f"  raw_sum={raw_sum:.3f} raw_max={raw_max:.3f}")
    print(f"  kandidat raw={shared.raw_score:.3f} "
          f"normalized={shared.contribution_score:.3f}")

    assert shared.raw_score == pytest.approx(raw_max, abs=0.01), (
        f"raw {shared.raw_score:.3f} harus = MAX {raw_max:.3f}, bukan SUM {raw_sum:.3f}"
    )
    assert shared.raw_score < raw_sum, (
        "raw harus lebih kecil dari SUM (bukti tidak dijumlahkan)"
    )

    assert shared.contribution_score <= 1.0
    max_possible_bonus = 0.10
    upper_bound = calibrated_max * 1.05 + max_possible_bonus
    assert shared.contribution_score <= upper_bound + 0.001, (
        f"normalized {shared.contribution_score:.3f} melebihi batas wajar "
        f"{upper_bound:.3f} → indikasi penjumlahan"
    )

    assert shared.contribution_score < raw_sum * 0.7, (
        "normalized harus jauh di bawah SUM skor jalur"
    )


# ==========================================
# TEST 11: INDEPENDENT VS CORRELATED
# ==========================================

def test_independent_vs_correlated_evidence_same_raw(engine: AssociationEngine):
    """
    [UNIT] Bukti independent vs correlated menghasilkan normalized
    BERBEDA meskipun raw score SAMA dan jumlah jalur SAMA.

    [AUDIT KEDUA] Call A diperbaiki: composite memakai ["token","identity"]
    agar NAMA evidence identik dengan parent & association. Sebelumnya
    ["token","helper"] membuat helper menjadi bukti unik → ratio > 0,
    sehingga kasus A bukan correlated sejati.

    Call A (correlated sejati):
        parent      {token, identity}
        composite   {token, identity}
        association {token, identity}
        → token(3), identity(3) → unique 0, total 2 → ratio 0
        → diversity 1.00 × 0.95
        → normalized = 0.6667 × 0.95 ≈ 0.6333

    Call B (independent):
        composite {graph} → RELATIONAL unik
        → token(2), identity(2), graph(1) → unique 1, total 3 → ratio 1/3
        → families 3 → diversity 1.05
        → bonus = 0.10 × 1/3 ≈ 0.0333
        → normalized = 0.6667 × 1.05 + 0.0333 ≈ 0.7333

    Expected:
        - raw IDENTIK, jumlah jalur IDENTIK (3)
        - normalized B > A, selisih signifikan
    """
    def build(evidence_for_composite: list):
        primary_topic = _make_topic_key(
            key_id="primary_topic",
            title="Primary",
            tokens={"primary": 5},
        )
        shared_frag = _make_fragment(
            frag_id="shared_frag",
            topic_key_id="primary_topic",
            tokens={"modal": 5, "bisnis": 5, "kopi": 5},
            fragment_key="Modal Bisnis",
            helper="modal bisnis kopi",
            aggregated="modal bisnis kopi",
        )
        filler = _make_fragment(
            frag_id="filler",
            topic_key_id="other_topic",
            tokens={"xyz": 5, "abc": 5},
            fragment_key="Filler",
            helper="filler",
        )
        # [AUDIT KETIGA ITEM 9] Terms eksplisit menentukan ISI bukti:
        #   Call A ["token","identity"] → terms IDENTIK dengan parent
        #          → bukti konkret sama → correlated sejati → ratio 0
        #   Call B ["graph"] → terms RELATIONAL unik → ratio 1/3
        # Tanpa terms_map, composite jatuh ke fallback nama dan selalu
        # tampak "berbeda" dari parent meskipun namanya sama.
        if "graph" in evidence_for_composite:
            comp_terms = {"graph": ["shared_frag"]}
        else:
            comp_terms = {
                "token": ["bisnis", "modal"],
                "identity": ["bisnis", "modal"],
            }
        composite = _make_composite(
            sources=[
                ("shared_frag", "primary_topic", 0.60, evidence_for_composite),
                ("filler", "other_topic", 0.30, ["token", "identity"]),
            ],
            primary_topic_key_id="primary_topic",
            terms_map={"shared_frag": comp_terms},
        )
        return engine.analyze(
            new_fragment_identity=_make_identity(["modal", "bisnis", "investasi"]),
            primary_topic_key_id="primary_topic",
            new_fragment_id="new_frag",
            all_topic_keys=[primary_topic],
            candidate_fragments=[shared_frag, filler],
            composite_analysis=composite,
            parent_fragment_id="shared_frag",
        )

    # A: nama evidence SAMA dengan parent/association → correlated sejati
    result_correlated = build(["token", "identity"])
    # B: RELATIONAL unik → independent
    result_independent = build(["graph"])

    a = _get_dominant(result_correlated, "shared_frag")
    b = _get_dominant(result_independent, "shared_frag")
    assert a is not None and b is not None

    print(f"\nINDEPENDENT VS CORRELATED:")
    print(f"  A correlated : raw={a.raw_score:.3f} "
          f"normalized={a.contribution_score:.3f} "
          f"sources={a.evidence_sources} "
          f"families={[f.value for f in a.evidence_families]}")
    print(f"  B independent: raw={b.raw_score:.3f} "
          f"normalized={b.contribution_score:.3f} "
          f"sources={b.evidence_sources} "
          f"families={[f.value for f in b.evidence_families]}")

    # Jumlah jalur SAMA (3)
    assert len(a.evidence_sources) == len(b.evidence_sources) == 3, (
        "Kedua kasus harus punya jumlah jalur sama agar perbandingan adil"
    )

    # raw IDENTIK
    assert a.raw_score == pytest.approx(b.raw_score, abs=0.01), (
        f"raw harus sama: A={a.raw_score:.3f} B={b.raw_score:.3f}"
    )

    # A: semua jalur melaporkan nama evidence yang sama
    a_name_sets = [
        set(t.evidence_support.keys()) for t in a.contribution_traces
    ]
    assert all(ns == {"token", "identity"} for ns in a_name_sets), (
        f"Call A harus correlated sejati (nama sama), dapat {a_name_sets}"
    )

    # Family count berbeda karena B menambah RELATIONAL
    assert len(a.evidence_families) == 2
    assert len(b.evidence_families) == 3
    assert EvidenceFamily.RELATIONAL in b.evidence_families
    assert EvidenceFamily.RELATIONAL not in a.evidence_families

    # INTI: normalized berbeda meski raw & jumlah jalur sama
    assert b.contribution_score > a.contribution_score, (
        f"Independent ({b.contribution_score:.3f}) harus > correlated "
        f"({a.contribution_score:.3f})"
    )
    assert (b.contribution_score - a.contribution_score) > 0.05, (
        "Selisih harus signifikan, membuktikan independence check bekerja"
    )

    # A correlated: penalty
    a_basis = max(t.calibrated_score for t in a.contribution_traces)
    assert a.contribution_score == pytest.approx(a_basis * 0.95, abs=0.01)

    # B independent: bonus parsial
    b_basis = max(t.calibrated_score for t in b.contribution_traces)
    b_expected = b_basis * 1.05 + (0.10 * (1.0 / 3.0))
    assert b.contribution_score == pytest.approx(b_expected, abs=0.01)


# ==========================================
# TEST 12: EVIDENCE CONFIDENCE PRESERVED
# ==========================================

def test_evidence_confidence_preserved_in_dominance(engine: AssociationEngine):
    """
    [UNIT] evidence_confidence dipertahankan dan berbeda dari
    contribution_score.

    token 2/5 = 0.40, helper 2/3 ≈ 0.6667
    confidence = mean ≈ 0.5333, normalized = max ≈ 0.6667
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Bisnis Kopi",
        tokens={
            "bisnis": 5, "kopi": 5, "strategi": 5,
            "manajemen": 5, "hrd": 5,
        },
        helper="bisnis kopi keuangan",
        aggregated="",
    )

    identity = _make_identity(["bisnis", "kopi", "modal"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[],
    )

    print(f"\nEVIDENCE CONFIDENCE PRESERVED:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"score={d.contribution_score:.3f} "
              f"confidence={d.evidence_confidence:.3f}")
        for t in d.contribution_traces:
            print(f"      {t.source_channel}: support={t.evidence_support}")

    primary_dominant = _get_dominant(result, "primary_topic")
    assert primary_dominant is not None

    assert primary_dominant.evidence_confidence > 0.0

    token_ratio = 2.0 / 5.0
    helper_ratio = 2.0 / 3.0
    expected_confidence = (token_ratio + helper_ratio) / 2.0

    assert primary_dominant.evidence_confidence == pytest.approx(
        expected_confidence, abs=0.01
    )

    assert abs(
        primary_dominant.evidence_confidence - primary_dominant.contribution_score
    ) > 0.05

    trace = primary_dominant.contribution_traces[0]
    assert "token" in trace.evidence_support
    assert "helper" in trace.evidence_support
    assert trace.evidence_support["token"] == pytest.approx(token_ratio, abs=0.01)
    assert trace.evidence_support["helper"] == pytest.approx(helper_ratio, abs=0.01)

    support_values = list(trace.evidence_support.values())
    recomputed = sum(support_values) / len(support_values)
    assert primary_dominant.evidence_confidence == pytest.approx(
        recomputed, abs=0.01
    ), "confidence harus dapat direkonstruksi dari support di trace"


# ==========================================
# TEST 13: ASSOCIATION SUPPORT AKTUAL (BARU — Audit Kedua)
# ==========================================

def test_association_evidence_support_is_actual_not_proxy(
    engine: AssociationEngine,
):
    """
    [UNIT - AUDIT KEDUA] Jalur association mengirim support AKTUAL per
    evidence, bukan pengulangan skor akhir.

    Dokumentasi:
        "Association support masih berupa pengulangan skor akhir...
         Semua evidence memperoleh angka yang sama. Padahal nilai raw
         adalah skor akhir association target, bukan skor aktual
         masing-masing evidence."

    Setup:
        primary_topic tokens {"primary"} → tidak overlap identity → raw 0
        assoc_topic tokens {bisnis, kopi, strategi, manajemen, hrd} (5)
                    helper "bisnis kopi keuangan" (3)
        identity [bisnis, kopi, modal]

        token_ratio  = 2/5 = 0.40
        helper_ratio = 2/3 ≈ 0.6667
        base = max = 0.6667
        is_cross=True → base += POSITIVE_CLUE_BONUS*0.5 = 0.05 → 0.7167
        target.score = 0.7167  ← SKOR AKHIR (tercampur bonus)

    Expected:
        - trace.evidence_support["token"]  ≈ 0.40  (BUKAN 0.7167)
        - trace.evidence_support["helper"] ≈ 0.6667 (BUKAN 0.7167)
        - Kedua nilai BERBEDA satu sama lain
        - Tidak ada nilai support yang sama dengan raw skor akhir
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary",
        tokens={"primary": 5},
    )

    assoc_topic = _make_topic_key(
        key_id="assoc_topic",
        title="Assoc Topic",
        tokens={
            "bisnis": 5, "kopi": 5, "strategi": 5,
            "manajemen": 5, "hrd": 5,
        },
        helper="bisnis kopi keuangan",
        aggregated="",
    )

    identity = _make_identity(["bisnis", "kopi", "modal"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic, assoc_topic],
        candidate_fragments=[],
    )

    print(f"\nASSOCIATION SUPPORT AKTUAL (AUDIT KEDUA):")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"score={d.contribution_score:.3f}")
        for t in d.contribution_traces:
            print(f"      {t.source_channel}: raw={t.raw_score:.3f} "
                  f"support={t.evidence_support}")

    assoc = _get_dominant(result, "assoc_topic")
    assert assoc is not None, "assoc_topic harus masuk dominance via association"

    assoc_trace = next(
        t for t in assoc.contribution_traces
        if t.source_channel == "association"
    )

    token_ratio = 2.0 / 5.0
    helper_ratio = 2.0 / 3.0
    final_score = assoc_trace.raw_score  # sudah tercampur cross-topic bonus

    # Skor akhir harus LEBIH TINGGI dari kedua support aktual
    assert final_score > helper_ratio, (
        f"Setup harus membuat skor akhir ({final_score:.3f}) > "
        f"support tertinggi ({helper_ratio:.3f}) karena bonus"
    )

    # INTI: support adalah nilai AKTUAL, bukan proxy skor akhir
    assert "token" in assoc_trace.evidence_support
    assert "helper" in assoc_trace.evidence_support

    assert assoc_trace.evidence_support["token"] == pytest.approx(
        token_ratio, abs=0.01
    ), (
        f"token support {assoc_trace.evidence_support['token']:.3f} harus = "
        f"overlap aktual {token_ratio:.3f}, BUKAN skor akhir {final_score:.3f}"
    )
    assert assoc_trace.evidence_support["helper"] == pytest.approx(
        helper_ratio, abs=0.01
    ), (
        f"helper support {assoc_trace.evidence_support['helper']:.3f} harus = "
        f"overlap aktual {helper_ratio:.3f}, BUKAN skor akhir {final_score:.3f}"
    )

    # Kedua support BERBEDA satu sama lain (bukan pengulangan angka sama)
    assert abs(
        assoc_trace.evidence_support["token"]
        - assoc_trace.evidence_support["helper"]
    ) > 0.10, (
        "Support per evidence harus berbeda, bukan pengulangan satu angka"
    )

    # Tidak ada support yang sama dengan skor akhir
    for name, value in assoc_trace.evidence_support.items():
        assert abs(value - final_score) > 0.05, (
            f"support[{name}]={value:.3f} tidak boleh sama dengan "
            f"skor akhir {final_score:.3f} (indikasi proxy)"
        )

    # [AUDIT KETIGA ITEM 9] Association juga harus membawa ISI bukti,
    # bukan hanya nama + angka. irisan signal_tokens dengan token_profile
    # dan helper masing-masing = {bisnis, kopi}.
    assert "token" in assoc_trace.evidence_terms, (
        "association harus mengirim evidence_terms untuk token"
    )
    assert "helper" in assoc_trace.evidence_terms, (
        "association harus mengirim evidence_terms untuk helper"
    )
    assert assoc_trace.evidence_terms["token"] == ["bisnis", "kopi"], (
        f"token terms {assoc_trace.evidence_terms['token']} harus "
        f"['bisnis', 'kopi'] (irisan aktual, sorted)"
    )
    assert assoc_trace.evidence_terms["helper"] == ["bisnis", "kopi"], (
        f"helper terms {assoc_trace.evidence_terms['helper']} harus "
        f"['bisnis', 'kopi'] (irisan aktual, sorted)"
    )


# ==========================================
# TEST 14: CONFIDENCE BUKAN PROXY (BARU — Audit Kedua)
# ==========================================

def test_confidence_from_association_not_computed_from_proxy(
    engine: AssociationEngine,
):
    """
    [UNIT - AUDIT KEDUA] evidence_confidence untuk kandidat yang ditemukan
    via association dihitung dari support AKTUAL, bukan proxy skor akhir.

    Dokumentasi:
        "Karena association masih mengisi evidence support menggunakan
         skor akhir yang sama untuk setiap evidence, hasil confidence
         dapat menjadi tidak akurat ketika kandidat ditemukan melalui
         jalur association."

    Setup identik dengan test 13:
        token 0.40, helper 0.6667, skor akhir 0.7167

    Perbandingan:
        confidence BENAR  = mean(0.40, 0.6667) ≈ 0.5333
        confidence PROXY  = mean(0.7167, 0.7167) = 0.7167
        selisih 0.1834 — signifikan

    Expected:
        - evidence_confidence ≈ 0.5333 (dari support aktual)
        - evidence_confidence TIDAK mendekati 0.7167 (proxy skor akhir)
        - Confidence dapat direkonstruksi dari trace.evidence_support
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary",
        tokens={"primary": 5},
    )

    assoc_topic = _make_topic_key(
        key_id="assoc_topic",
        title="Assoc Topic",
        tokens={
            "bisnis": 5, "kopi": 5, "strategi": 5,
            "manajemen": 5, "hrd": 5,
        },
        helper="bisnis kopi keuangan",
        aggregated="",
    )

    identity = _make_identity(["bisnis", "kopi", "modal"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic, assoc_topic],
        candidate_fragments=[],
    )

    print(f"\nCONFIDENCE BUKAN PROXY (AUDIT KEDUA):")
    assoc = _get_dominant(result, "assoc_topic")
    assert assoc is not None

    assoc_trace = next(
        t for t in assoc.contribution_traces
        if t.source_channel == "association"
    )
    final_score = assoc_trace.raw_score

    token_ratio = 2.0 / 5.0
    helper_ratio = 2.0 / 3.0
    correct_confidence = (token_ratio + helper_ratio) / 2.0
    proxy_confidence = final_score  # mean dari angka yang semua sama

    print(f"  skor akhir (proxy)   = {proxy_confidence:.4f}")
    print(f"  confidence benar     = {correct_confidence:.4f}")
    print(f"  confidence aktual    = {assoc.evidence_confidence:.4f}")
    print(f"  support              = {assoc_trace.evidence_support}")

    # Confidence harus dari support aktual
    assert assoc.evidence_confidence == pytest.approx(
        correct_confidence, abs=0.01
    ), (
        f"confidence {assoc.evidence_confidence:.3f} harus = mean support "
        f"aktual {correct_confidence:.3f}"
    )

    # INTI: confidence TIDAK boleh mendekati proxy skor akhir
    assert abs(assoc.evidence_confidence - proxy_confidence) > 0.10, (
        f"confidence {assoc.evidence_confidence:.3f} tidak boleh mendekati "
        f"proxy skor akhir {proxy_confidence:.3f}"
    )

    # Confidence dapat direkonstruksi dari trace
    support_values = list(assoc_trace.evidence_support.values())
    recomputed = sum(support_values) / len(support_values)
    assert assoc.evidence_confidence == pytest.approx(recomputed, abs=0.01), (
        "confidence harus dapat direkonstruksi dari support aktual di trace"
    )

    # Confidence berbeda dari normalized (peran berbeda)
    assert abs(
        assoc.evidence_confidence - assoc.contribution_score
    ) > 0.05, (
        "confidence (kualitas bukti) harus berbeda dari normalized (kontribusi)"
    )


# ==========================================
# [END OF SOURCE DOMINANCE TEST SUITE]
# ==========================================

