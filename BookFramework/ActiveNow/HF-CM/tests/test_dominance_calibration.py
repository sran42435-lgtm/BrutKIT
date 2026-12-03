"""
tests/test_dominance_calibration.py

[ASSOCIATION EXPANSION - Batch L.7 AUDIT KEDUA ITEM 7] SUITE — 14 KONDISI

Menguji TRUE cross-formula calibration berbasis BUKTI AKTUAL.

KELOMPOK A — Perilaku kalibrasi dasar:
    1. Correlated multi-channel TIDAK mendapat bonus
    2. Single-evidence source tidak mendapat boost
    3. Normalization mempertahankan rank ordering saat evidence profile sama
    4. Independent multi-channel mengalahkan single-channel ber-raw lebih tinggi
    5. Single-family source mendapat penalty 0.90×
    6. Correlated sources (multi-source, single family) compound penalty
    7. Diverse evidence (3+ families) mendapat bonus 1.05×
    8. raw_score preserved sebagai field eksplisit

KELOMPOK B — Pembuktian kontrak dokumentasi:
    9.  Lima formula sumber dikalibrasi ke skala overlap yang sebanding
    10. evidence_confidence dihitung dan BERBEDA dari normalized_score
    11. contribution_traces mempertahankan provenance per jalur
    12. Composite base_overlap dibaca, TIDAK direkonstruksi dengan pengurangan

KELOMPOK C — Audit kedua (BARU):
    13. Family count SAMA, nama evidence BERBEDA → independence berbeda
    14. resp_tokens ≠ signal_tokens → kalibrasi tetap sebanding

Prinsip kunci (dari review arsitek):
    "Independence check harus mempertimbangkan bukti yang mendukung setiap
     jalur, bukan sekadar jumlah jalurnya."

    "Fungsi ini tidak membaca evidence_support sama sekali."

    "Test lima formula masih menggunakan kondisi overlap yang sengaja
     dibuat sama... belum membuktikan kalibrasi tetap konsisten ketika
     resp_tokens dan signal_tokens menghasilkan overlap yang berbeda."

Pipeline kalibrasi yang diuji:
    RAW SCORE (per jalur, formula & basis input berbeda)
        ↓ SOURCE-SPECIFIC CALIBRATION
    CALIBRATED SCORE
        ↓ MERGE (MAX calibrated, preserve traces)
        ↓ FAMILY DIVERSITY: 0→0.80 | 1→0.90 | 2→1.00 | 3+→1.05
        ↓ INDEPENDENCE (unit = EVIDENCE NAME, bukan family)
             unique_evidence = name yang dilaporkan TEPAT SATU jalur
             ratio = unique_evidence / total_evidence
             ratio > 0 → bonus = min(0.10, 0.05*(n-1)) × ratio
             ratio = 0 → diversity_factor × 0.95
    NORMALIZED SCORE → DOMINANCE RANKING

PENTING — INDEPENDENCE BERBASIS NAMA EVIDENCE, BUKAN FAMILY
    Dua jalur dengan family sama belum tentu correlated:
        parent    {token, identity}  → LEXICAL + CONTEXTUAL
        composite {token, helper}    → LEXICAL + CONTEXTUAL
    Family count sama (2), tetapi instrumen CONTEXTUAL berbeda:
        token(2 jalur) shared, identity(1) unik, helper(1) unik
        → ratio 2/3, bukan 0

    Untuk membangun kasus BENAR-BENAR correlated, semua jalur harus
    melaporkan NAMA EVIDENCE yang sama, bukan hanya family yang sama.

PENTING — Helper _make_composite meniru CompositeMemoryAnalyzer nyata:
    - menerima base_overlap (bukan contribution_score)
    - contribution_score = min(1.0, base + BONUS) bila cross-topic
    - mengisi base_overlap_score dan evidence_support

CATATAN JUMLAH JALUR:
    Fragment yang token DAN identity-nya overlap masuk TIGA jalur
    (parent + composite + association) karena association family gate
    terpenuhi. Ekspektasi angka harus memperhitungkan ini.

CATATAN EVIDENCE PER-SOURCE:
    Gunakan tuple 4-elemen (frag_id, topic_id, base, evidence_names)
    untuk memberi evidence berbeda per source.

Konfigurasi dari CONFIG (tidak dikarang):
    MIN_ASSOCIATION_TOKEN_OVERLAP, CROSS_TOPIC_CONTRIBUTION_BONUS,
    POSITIVE_CLUE_BONUS, MIN_PRIMARY_SCORE, DOMINANT_SOURCE_MARGIN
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
) -> TopicKey:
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
) -> FragmentMetadata:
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
    primary_topic_key_id: str = None,
    evidence_names: list = None,
    terms_map: dict = None,
) -> CompositeSourceAnalysis:
    """
    Build CompositeSourceAnalysis MENIRU CompositeMemoryAnalyzer nyata.

    Bentuk tuple source:
        (frag_id, topic_id, base_overlap)                    → evidence global
        (frag_id, topic_id, base_overlap, evidence_names)    → evidence per-source

    Helper menghitung contribution dengan formula analyzer:
        contribution = min(1.0, base + CROSS_TOPIC_BONUS)  bila cross
        contribution = base                                bila tidak

    Dan mengisi field yang diserahkan analyzer nyata:
        base_overlap_score = base
        evidence_support   = {name: base for name in evidence}

    CATATAN: is_composite = True hanya jika len(sources) >= 2.

    evidence_names mengontrol NAMA evidence (bukan hanya family):
        ["token"]             → LEXICAL
        ["token", "helper"]   → LEXICAL + CONTEXTUAL (default)
        ["token", "identity"] → LEXICAL + CONTEXTUAL (nama sama dgn parent)
        ["graph"]             → RELATIONAL

    ["token","helper"] dan ["token","identity"] menghasilkan FAMILY yang
    sama tetapi NAMA evidence berbeda. Itu dipakai untuk menguji apakah
    independence check membaca bukti aktual, bukan hanya family.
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
            # [AUDIT KETIGA ITEM 7] Identitas konkret bukti per evidence.
            # Analyzer nyata mengisinya dari irisan resp_tokens. Di test,
            # terms_map menyediakannya eksplisit agar independence check
            # bisa diuji pada isi bukti, bukan nama kategori.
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
# TEST 1: CORRELATED MULTI-CHANNEL NO BONUS
# ==========================================

def test_correlated_multi_channel_no_bonus(engine: AssociationEngine):
    """
    [UNIT] Tiga jalur yang melaporkan NAMA EVIDENCE SAMA adalah
    CORRELATED → tidak mendapat bonus, malah dipenalti.

    [AUDIT KEDUA] Setup diperbaiki: composite memakai ["token","identity"]
    agar NAMA evidence-nya identik dengan parent dan association.
    Sebelumnya composite memakai ["token","helper"] — family sama tetapi
    nama berbeda, sehingga helper menjadi bukti unik dan ratio > 0.
    Kasus itu bukan correlated sejati; ia diuji terpisah di test 13.

    Setup:
        - Identity [modal, bisnis, investasi]
        - frag_a tokens {modal, bisnis, kopi} → overlap 2/3 ≈ 0.6667
        - 3 jalur, semuanya melaporkan {token, identity}:
            parent      : _score_parent_fragment → {token, identity}
            composite   : evidence ["token","identity"]
            association : _score_fragment_association → {token, identity}
        - token(3 jalur), identity(3 jalur) → unique 0, total 2 → ratio 0

    Perhitungan:
        basis = 0.6667 (semua kanal sama)
        families 2 → 1.00, ratio 0 → × 0.95
        normalized = 0.6667 × 0.95 ≈ 0.6333
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary",
        tokens={"primary": 5},
    )

    frag_a = _make_fragment(
        frag_id="frag_a",
        topic_key_id="primary_topic",
        tokens={"modal": 5, "bisnis": 5, "kopi": 5},
        fragment_key="Modal Bisnis",
        helper="modal bisnis kopi",
        aggregated="modal bisnis kopi",
    )

    frag_b = _make_fragment(
        frag_id="frag_b",
        topic_key_id="other_topic",
        tokens={"xyz": 5, "abc": 5},
        fragment_key="Unrelated",
        helper="unrelated content",
    )

    # NAMA evidence sama dengan parent & association → correlated sejati
    # [AUDIT KETIGA] Terms composite IDENTIK dengan parent/association
    # → bukti konkret sama → correlated sejati → ratio 0.
    composite = _make_composite(
        sources=[
            ("frag_a", "primary_topic", 0.60, ["token", "identity"]),
            ("frag_b", "other_topic", 0.40, ["token", "identity"]),
        ],
        primary_topic_key_id="primary_topic",
        terms_map={
            "frag_a": {
                "token": ["bisnis", "modal"],
                "identity": ["bisnis", "modal"],
            },
        },
    )

    identity = _make_identity(["modal", "bisnis", "investasi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[frag_a, frag_b],
        composite_analysis=composite,
        parent_fragment_id="frag_a",
    )

    print(f"\nCORRELATED MULTI-CHANNEL (nama evidence sama):")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"normalized={d.contribution_score:.3f} "
              f"sources={d.evidence_sources}")
        for t in d.contribution_traces:
            print(f"      {t.source_channel}: raw={t.raw_score:.3f} "
                  f"calibrated={t.calibrated_score:.3f} "
                  f"support={t.evidence_support}")

    frag_a_dominant = _get_dominant(result, "frag_a")
    assert frag_a_dominant is not None

    assert len(frag_a_dominant.evidence_sources) == 3
    assert len(frag_a_dominant.evidence_families) == 2

    # Semua jalur melaporkan nama evidence yang sama
    name_sets = [
        set(t.evidence_support.keys()) for t in frag_a_dominant.contribution_traces
    ]
    assert all(ns == {"token", "identity"} for ns in name_sets), (
        f"Semua jalur harus melaporkan {{token, identity}}, dapat {name_sets}"
    )

    max_calibrated = max(
        t.calibrated_score for t in frag_a_dominant.contribution_traces
    )
    assert frag_a_dominant.contribution_score < max_calibrated, (
        f"Correlated harus dipenalti: "
        f"{frag_a_dominant.contribution_score:.3f} < {max_calibrated:.3f}"
    )

    expected = max_calibrated * 0.95
    assert frag_a_dominant.contribution_score == pytest.approx(expected, abs=0.01)


# ==========================================
# TEST 2: SINGLE-EVIDENCE NO BOOST
# ==========================================

def test_single_evidence_no_boost(engine: AssociationEngine):
    """
    [UNIT] Single evidence channel tidak mendapat boost.

    frag_a composite saja, base 0.60, 2 families, 1 source.
    Identity overlap 0 → koreksi basis tidak aktif → base dipakai.
    normalized = 0.60.
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary",
        tokens={"primary": 5},
    )

    # [AUDIT KETIGA] Fragment harus punya irisan identitas agar basis
    # identitas dapat dihitung. 3/5 = 0.60 = base_overlap yang diinginkan.
    # fragment_key & helper unrelated → identity_ratio 0 → association
    # gate gagal → tetap single channel composite.
    frag_a = _make_fragment(
        frag_id="frag_a",
        topic_key_id="other_topic",
        tokens={"modal": 5, "bisnis": 5, "kopi": 5, "xyz": 5, "abc": 5},
        fragment_key="Unrelated",
        helper="unrelated content",
    )

    dummy_frag = _make_fragment(
        frag_id="dummy_frag",
        topic_key_id="yet_another",
        tokens={"pqr": 5, "stu": 5},
        fragment_key="Dummy",
        helper="dummy",
    )

    composite = _make_composite(
        sources=[
            ("frag_a", "other_topic", 0.60),
            ("dummy_frag", "yet_another", 0.30),
        ],
        primary_topic_key_id="primary_topic",
    )

    identity = _make_identity(["modal", "bisnis", "kopi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        # [AUDIT KETIGA] dummy_frag sengaja TIDAK di candidate_fragments:
        # basis identitasnya tidak dapat dihitung → fallback base 0.30.
        # frag_a tetap di map agar basis identitasnya (0.60) terukur.
        # dummy_frag tetap masuk dominance via composite_analysis.sources
        # meskipun tidak ada di frag_map.
        candidate_fragments=[frag_a],
        composite_analysis=composite,
        parent_fragment_id=None,
    )

    print(f"\nSINGLE-EVIDENCE NO BOOST:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"normalized={d.contribution_score:.3f}")

    frag_a_dominant = _get_dominant(result, "frag_a")
    assert frag_a_dominant is not None
    assert frag_a_dominant.contribution_score == pytest.approx(0.60, abs=0.01)

    dummy_dominant = _get_dominant(result, "dummy_frag")
    assert dummy_dominant is not None
    assert dummy_dominant.contribution_score == pytest.approx(0.30, abs=0.01)


# ==========================================
# TEST 3: NORMALIZATION PRESERVES ORDER
# ==========================================

def test_normalization_preserves_order(engine: AssociationEngine):
    """
    [UNIT] Rank ordering preserved saat evidence profile sama.
    frag_a base 0.70, frag_b base 0.50 → keduanya 1.00, no bonus.
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary",
        tokens={"primary": 5},
    )

    # [AUDIT KETIGA] Basis identitas 0.70 dan 0.50 dicapai lewat token
    # overlap 7/10 dan 5/10. fragment_key & helper unrelated →
    # identity_ratio 0 → association gate gagal → single channel.
    frag_a = _make_fragment(
        frag_id="frag_a",
        topic_key_id="topic_a",
        tokens={
            "modal": 5, "bisnis": 5, "kopi": 5, "usaha": 5,
            "strategi": 5, "manajemen": 5, "lokasi": 5,
            "pqr": 5, "stu": 5, "vwx": 5,
        },
        fragment_key="FragA",
        helper="frag a",
    )
    frag_b = _make_fragment(
        frag_id="frag_b",
        topic_key_id="topic_b",
        tokens={
            "modal": 5, "bisnis": 5, "kopi": 5, "usaha": 5,
            "strategi": 5,
            "pqr": 5, "stu": 5, "vwx": 5, "yza": 5, "bcd": 5,
        },
        fragment_key="FragB",
        helper="frag b",
    )

    composite = _make_composite(
        sources=[
            ("frag_a", "topic_a", 0.70),
            ("frag_b", "topic_b", 0.50),
        ],
        primary_topic_key_id="primary_topic",
    )

    identity = _make_identity([
        "modal", "bisnis", "kopi", "usaha", "strategi",
        "manajemen", "lokasi", "pemasaran", "keuangan", "operasional",
    ])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[frag_a, frag_b],
        composite_analysis=composite,
    )

    print(f"\nNORMALIZATION PRESERVES ORDER:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"normalized={d.contribution_score:.3f}")

    assert len(result.dominant_sources) >= 2
    assert result.dominant_sources[0].source_id == "frag_a"
    assert result.dominant_sources[0].contribution_score == pytest.approx(0.70, abs=0.01)
    assert result.dominant_sources[1].source_id == "frag_b"
    assert result.dominant_sources[1].contribution_score == pytest.approx(0.50, abs=0.01)


# ==========================================
# TEST 4: INDEPENDENT MULTI-CHANNEL WINS
# ==========================================

def test_independent_multi_channel_beats_higher_single(engine: AssociationEngine):
    """
    [UNIT] Multi-channel dengan bukti independen mengalahkan single-channel
    ber-raw lebih tinggi, pada perbandingan yang ADIL.

    Setup (evidence per-source agar pembanding tidak ikut terpenalti):
        frag_a composite: evidence ["graph"]          → RELATIONAL
        frag_b composite: evidence ["token","helper"] → LEXICAL + CONTEXTUAL

    frag_a masuk TIGA jalur:
        parent      : {token, identity}
        composite   : {graph}
        association : {token, identity}

    Independence frag_a:
        token(2) shared, identity(2) shared, graph(1) unik
        ratio = 1/3 ≈ 0.3333

        basis = 0.6667, families 3 → diversity 1.05
        sources 3 → max_bonus = 0.10
        bonus = 0.10 × 0.3333 ≈ 0.0333
        normalized = 0.6667 × 1.05 + 0.0333 ≈ 0.7333

    frag_b:
        identity overlap 0 → base 0.72 dipakai
        families 2 → 1.00, 1 source → normalized 0.72

    Expected: frag_a rank 1 (0.733) > frag_b (0.72)
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary",
        tokens={"primary": 5},
    )

    frag_a = _make_fragment(
        frag_id="frag_a",
        topic_key_id="primary_topic",
        tokens={"modal": 5, "bisnis": 5, "kopi": 5},
        fragment_key="Modal Bisnis",
        helper="modal bisnis kopi",
        aggregated="modal bisnis kopi",
    )

    frag_b = _make_fragment(
        frag_id="frag_b",
        topic_key_id="other_topic",
        tokens={"xyz": 5, "abc": 5},
        fragment_key="Unrelated",
        helper="unrelated",
    )

    composite = _make_composite(
        sources=[
            ("frag_a", "primary_topic", 0.60, ["graph"]),
            ("frag_b", "other_topic", 0.72, ["token", "helper"]),
        ],
        primary_topic_key_id="primary_topic",
        terms_map={"frag_a": {"graph": ["frag_a"]}},
    )

    identity = _make_identity(["modal", "bisnis", "investasi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        # [AUDIT KETIGA] frag_b sengaja TIDAK di candidate_fragments:
        # basis identitasnya tidak dapat dihitung → fallback base 0.72.
        # frag_a tetap di map agar parent + association trigger.
        candidate_fragments=[frag_a],
        composite_analysis=composite,
        parent_fragment_id="frag_a",
    )

    print(f"\nINDEPENDENT MULTI-CHANNEL WINS:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"normalized={d.contribution_score:.3f} "
              f"families={[f.value for f in d.evidence_families]}")
        for t in d.contribution_traces:
            print(f"      {t.source_channel}: support={t.evidence_support}")

    frag_a_dominant = _get_dominant(result, "frag_a")
    frag_b_dominant = _get_dominant(result, "frag_b")
    assert frag_a_dominant is not None
    assert frag_b_dominant is not None

    assert EvidenceFamily.RELATIONAL in frag_a_dominant.evidence_families
    assert len(frag_a_dominant.evidence_families) == 3

    assert len(frag_b_dominant.evidence_families) == 2, (
        f"frag_b harus 2 families (baseline), dapat "
        f"{[f.value for f in frag_b_dominant.evidence_families]}"
    )

    assert result.dominant_sources[0].source_id == "frag_a", (
        f"frag_a harus rank 1, dapat {result.dominant_sources[0].source_id}"
    )

    basis = max(t.calibrated_score for t in frag_a_dominant.contribution_traces)
    n_sources = len(frag_a_dominant.evidence_sources)
    max_bonus = min(0.10, 0.05 * (n_sources - 1))
    ratio = 1.0 / 3.0  # hanya graph unik
    expected_a = basis * 1.05 + (max_bonus * ratio)

    assert frag_a_dominant.contribution_score == pytest.approx(expected_a, abs=0.01), (
        f"frag_a {frag_a_dominant.contribution_score:.3f} harus ≈ {expected_a:.3f}"
    )

    b_calibrated = frag_b_dominant.contribution_traces[0].calibrated_score
    assert b_calibrated == pytest.approx(0.72, abs=0.01)
    assert frag_b_dominant.contribution_score == pytest.approx(0.72, abs=0.01)

    assert frag_a_dominant.contribution_score > frag_b_dominant.contribution_score

    full_bonus_result = basis * 1.05 + max_bonus
    assert frag_a_dominant.contribution_score < full_bonus_result, (
        "Bonus harus parsial karena token/identity didukung >1 jalur"
    )


# ==========================================
# TEST 5: SINGLE-FAMILY PENALTY
# ==========================================

def test_single_family_penalty(engine: AssociationEngine):
    """
    [UNIT] Single evidence family → penalty 0.90×.

    token_ratio 2/5 = 0.40, helper tidak overlap → no CONTEXTUAL.
    families {LEXICAL} → 0.90 → normalized 0.36.
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary Topic",
        tokens={
            "bisnis": 5, "kopi": 5, "strategi": 5,
            "manajemen": 5, "hrd": 5,
        },
        helper="unrelated helper content",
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

    print(f"\nSINGLE-FAMILY PENALTY:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"normalized={d.contribution_score:.3f} "
              f"families={[f.value for f in d.evidence_families]}")

    primary_dominant = _get_dominant(result, "primary_topic")
    assert primary_dominant is not None

    assert EvidenceFamily.LEXICAL in primary_dominant.evidence_families
    assert EvidenceFamily.CONTEXTUAL not in primary_dominant.evidence_families
    assert len(primary_dominant.evidence_families) == 1

    assert primary_dominant.raw_score == pytest.approx(0.40, abs=0.01)

    expected_normalized = primary_dominant.raw_score * 0.90
    assert primary_dominant.contribution_score == pytest.approx(
        expected_normalized, abs=0.01
    )
    assert primary_dominant.raw_score > primary_dominant.contribution_score


# ==========================================
# TEST 6: CORRELATED SOURCES COMPOUND PENALTY
# ==========================================

def test_correlated_sources_no_bonus(engine: AssociationEngine):
    """
    [UNIT] Multi-source single family → compound penalty 0.90 × 0.95.

    fragment_key "Xyz" & helper unrelated → identity_ratio 0 → no CONTEXTUAL.
    Association tidak trigger (family gate butuh 2).
    parent + composite sama-sama {token} → ratio 0.
    normalized = 0.6667 × 0.855 ≈ 0.570.
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary",
        tokens={"primary": 5},
    )

    frag_a = _make_fragment(
        frag_id="frag_a",
        topic_key_id="primary_topic",
        tokens={"modal": 5, "bisnis": 5, "kopi": 5},
        fragment_key="Xyz",
        helper="unrelated content",
        aggregated="",
    )

    frag_b = _make_fragment(
        frag_id="frag_b",
        topic_key_id="other_topic",
        tokens={"xyz": 5, "abc": 5},
        fragment_key="Unrelated",
        helper="unrelated",
    )

    composite = _make_composite(
        sources=[
            ("frag_a", "primary_topic", 0.60),
            ("frag_b", "other_topic", 0.40),
        ],
        primary_topic_key_id="primary_topic",
        evidence_names=["token"],
        terms_map={"frag_a": {"token": ["bisnis", "modal"]}},
    )

    identity = _make_identity(["modal", "bisnis", "investasi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[frag_a, frag_b],
        composite_analysis=composite,
        parent_fragment_id="frag_a",
    )

    print(f"\nCORRELATED COMPOUND PENALTY:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"normalized={d.contribution_score:.3f} "
              f"sources={d.evidence_sources}")

    frag_a_dominant = _get_dominant(result, "frag_a")
    assert frag_a_dominant is not None

    assert len(frag_a_dominant.evidence_sources) >= 2
    assert "parent" in frag_a_dominant.evidence_sources
    assert "composite" in frag_a_dominant.evidence_sources

    assert len(frag_a_dominant.evidence_families) == 1
    assert EvidenceFamily.LEXICAL in frag_a_dominant.evidence_families

    assert frag_a_dominant.raw_score > frag_a_dominant.contribution_score

    expected_normalized = frag_a_dominant.raw_score * 0.90 * 0.95
    assert frag_a_dominant.contribution_score == pytest.approx(
        expected_normalized, abs=0.02
    )


# ==========================================
# TEST 7: DIVERSE EVIDENCE BONUS
# ==========================================

def test_diverse_evidence_bonus(engine: AssociationEngine):
    """
    [UNIT] 3 evidence families → diversity bonus 1.05×.

    frag_a composite saja, base 0.60, evidence token+helper+graph.
    Identity overlap 0 → base dipakai.
    families 3 → 1.05, 1 source → normalized 0.63.
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary",
        tokens={"primary": 5},
    )

    # [AUDIT KETIGA] 3/5 = 0.60 agar basis identitas = base_overlap.
    frag_a = _make_fragment(
        frag_id="frag_a",
        topic_key_id="other_topic",
        tokens={"modal": 5, "bisnis": 5, "kopi": 5, "xyz": 5, "abc": 5},
        fragment_key="Unrelated",
        helper="unrelated content",
    )

    frag_b = _make_fragment(
        frag_id="frag_b",
        topic_key_id="yet_another",
        tokens={"pqr": 5, "stu": 5},
        fragment_key="Dummy",
        helper="dummy",
    )

    composite = _make_composite(
        sources=[
            ("frag_a", "other_topic", 0.60, ["token", "helper", "graph"]),
            ("frag_b", "yet_another", 0.30, ["token", "helper"]),
        ],
        primary_topic_key_id="primary_topic",
    )

    identity = _make_identity(["modal", "bisnis", "kopi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[frag_a, frag_b],
        composite_analysis=composite,
        parent_fragment_id=None,
    )

    print(f"\nDIVERSE EVIDENCE BONUS:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"normalized={d.contribution_score:.3f} "
              f"families={[f.value for f in d.evidence_families]}")

    frag_a_dominant = _get_dominant(result, "frag_a")
    assert frag_a_dominant is not None

    assert len(frag_a_dominant.evidence_families) == 3
    assert EvidenceFamily.LEXICAL in frag_a_dominant.evidence_families
    assert EvidenceFamily.CONTEXTUAL in frag_a_dominant.evidence_families
    assert EvidenceFamily.RELATIONAL in frag_a_dominant.evidence_families

    calibrated = frag_a_dominant.contribution_traces[0].calibrated_score
    assert calibrated == pytest.approx(0.60, abs=0.01)

    expected_normalized = calibrated * 1.05
    assert frag_a_dominant.contribution_score == pytest.approx(
        expected_normalized, abs=0.01
    )
    assert frag_a_dominant.contribution_score > calibrated


# ==========================================
# TEST 8: RAW SCORE PRESERVED
# ==========================================

def test_raw_score_preserved_in_dominant_association(engine: AssociationEngine):
    """
    [UNIT] raw_score dan contribution_score field eksplisit berbeda.
    Label CLEAN tanpa meta suffix.
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Bisnis Kopi",
        tokens={
            "bisnis": 5, "kopi": 5, "strategi": 5,
            "manajemen": 5, "hrd": 5,
        },
        helper="unrelated helper content",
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

    print(f"\nRAW SCORE PRESERVATION:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: label='{d.label}' "
              f"raw={d.raw_score:.3f} normalized={d.contribution_score:.3f}")

    primary_dominant = _get_dominant(result, "primary_topic")
    assert primary_dominant is not None

    assert "[raw=" not in primary_dominant.label
    assert "families=" not in primary_dominant.label
    assert primary_dominant.label == "Bisnis Kopi"

    assert primary_dominant.raw_score > 0.0
    assert len(primary_dominant.evidence_families) > 0
    assert len(primary_dominant.evidence_sources) > 0
    assert "primary" in primary_dominant.evidence_sources

    assert len(primary_dominant.evidence_families) == 1
    assert primary_dominant.raw_score > primary_dominant.contribution_score

    expected_normalized = primary_dominant.raw_score * 0.90
    assert primary_dominant.contribution_score == pytest.approx(
        expected_normalized, abs=0.01
    )

    assert 0.0 <= primary_dominant.raw_score <= 1.0
    assert 0.0 <= primary_dominant.contribution_score <= 1.0


# ==========================================
# TEST 9: LIMA FORMULA SEBANDING
# ==========================================

def test_five_source_formulas_comparable(engine: AssociationEngine):
    """
    [UNIT] Kelima jenis sumber dikalibrasi ke skala overlap SEBANDING,
    meskipun raw berbeda karena formula berbeda.

    Setup: semua target punya overlap murni SAMA (2/3 ≈ 0.6667)

    PENTING — dua jenis association berbeda:
        other_topic / other_frag : is_cross=True  → raw 0.7167 (ada bonus)
        parent_frag              : is_cross=False → raw 0.6667 (tanpa bonus)

    Expected:
        - calibrated_score SEMUA jalur ≈ 0.6667
        - association CROSS-topic: raw > calibrated
        - association SAME-topic & primary/parent: raw == calibrated
    """
    shared_tokens = {"modal": 5, "bisnis": 5, "kopi": 5}
    shared_helper = "modal bisnis kopi"

    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary Topic",
        tokens=shared_tokens,
        helper=shared_helper,
        aggregated=shared_helper,
    )
    other_topic = _make_topic_key(
        key_id="other_topic",
        title="Other Topic",
        tokens=shared_tokens,
        helper=shared_helper,
        aggregated=shared_helper,
    )

    parent_frag = _make_fragment(
        frag_id="parent_frag",
        topic_key_id="primary_topic",
        tokens=shared_tokens,
        fragment_key="Modal Bisnis",
        helper=shared_helper,
        aggregated=shared_helper,
    )
    other_frag = _make_fragment(
        frag_id="other_frag",
        topic_key_id="other_topic",
        tokens=shared_tokens,
        fragment_key="Modal Bisnis",
        helper=shared_helper,
        aggregated=shared_helper,
    )

    composite = _make_composite(
        sources=[
            ("parent_frag", "primary_topic", 2.0 / 3.0),
            ("other_frag", "other_topic", 2.0 / 3.0),
        ],
        primary_topic_key_id="primary_topic",
    )

    identity = _make_identity(["modal", "bisnis", "investasi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic, other_topic],
        candidate_fragments=[parent_frag, other_frag],
        composite_analysis=composite,
        parent_fragment_id="parent_frag",
    )

    print(f"\nLIMA FORMULA SEBANDING:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"normalized={d.contribution_score:.3f}")
        for t in d.contribution_traces:
            print(f"      {t.source_channel}: raw={t.raw_score:.3f} "
                  f"calibrated={t.calibrated_score:.3f}")

    all_traces = []
    for d in result.dominant_sources:
        for t in d.contribution_traces:
            all_traces.append((d.source_id, t))

    assert len(all_traces) >= 4

    channels_present = {t.source_channel for _, t in all_traces}
    assert "primary" in channels_present
    assert "parent" in channels_present
    assert "composite" in channels_present
    assert "association" in channels_present

    expected_overlap = 2.0 / 3.0

    for source_id, t in all_traces:
        assert t.calibrated_score == pytest.approx(expected_overlap, abs=0.02), (
            f"{source_id}/{t.source_channel}: calibrated {t.calibrated_score:.3f} "
            f"harus ≈ {expected_overlap:.3f}"
        )

    cross_assoc = [
        (sid, t) for sid, t in all_traces
        if t.source_channel == "association" and sid in ("other_topic", "other_frag")
    ]
    assert len(cross_assoc) >= 1, "Harus ada association cross-topic"
    for sid, t in cross_assoc:
        assert t.raw_score > t.calibrated_score, (
            f"{sid} association cross-topic raw ({t.raw_score:.3f}) harus > "
            f"calibrated ({t.calibrated_score:.3f}) karena bonus"
        )

    same_assoc = [
        t for sid, t in all_traces
        if t.source_channel == "association" and sid == "parent_frag"
    ]
    for t in same_assoc:
        assert t.raw_score == pytest.approx(t.calibrated_score, abs=0.01)

    for _, t in all_traces:
        if t.source_channel in ("primary", "parent"):
            assert t.raw_score == pytest.approx(t.calibrated_score, abs=0.01)


# ==========================================
# TEST 10: EVIDENCE CONFIDENCE
# ==========================================

def test_evidence_confidence_computed_and_distinct(engine: AssociationEngine):
    """
    [UNIT] evidence_confidence dihitung dari bukti aktual dan BERBEDA
    dari normalized_score.

    token_ratio  = 2/5 = 0.40   → LEXICAL
    helper_ratio = 2/3 ≈ 0.6667 → CONTEXTUAL

    evidence_confidence = mean(0.40, 0.6667) ≈ 0.5333
    normalized = max × 1.00 ≈ 0.6667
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

    print(f"\nEVIDENCE CONFIDENCE:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"normalized={d.contribution_score:.3f} "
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

    assert primary_dominant.contribution_score == pytest.approx(
        helper_ratio, abs=0.01
    )

    assert abs(
        primary_dominant.evidence_confidence - primary_dominant.contribution_score
    ) > 0.05

    assert primary_dominant.evidence_confidence < primary_dominant.contribution_score


# ==========================================
# TEST 11: PROVENANCE PER JALUR
# ==========================================

def test_contribution_traces_preserve_per_channel_provenance(engine: AssociationEngine):
    """
    [UNIT] Dedup menghasilkan SATU kandidat, tetapi asal setiap
    kontribusi tetap dapat ditelusuri per jalur.

    frag_a via 3 jalur dengan raw BERBEDA:
        parent 0.6667, composite 0.50, association 0.6667

    Expected: 1 kandidat, 3 trace, composite raw ≠ parent raw,
    kandidat raw_score = MAX raw jalur.
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary",
        tokens={"primary": 5},
    )

    frag_a = _make_fragment(
        frag_id="frag_a",
        topic_key_id="primary_topic",
        tokens={"modal": 5, "bisnis": 5, "kopi": 5},
        fragment_key="Modal Bisnis",
        helper="modal bisnis kopi",
        aggregated="modal bisnis kopi",
    )

    frag_filler = _make_fragment(
        frag_id="frag_filler",
        topic_key_id="other_topic",
        tokens={"xyz": 5, "abc": 5},
        fragment_key="Filler",
        helper="filler",
    )

    composite = _make_composite(
        sources=[
            ("frag_a", "primary_topic", 0.50),
            ("frag_filler", "other_topic", 0.30),
        ],
        primary_topic_key_id="primary_topic",
    )

    identity = _make_identity(["modal", "bisnis", "investasi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[frag_a, frag_filler],
        composite_analysis=composite,
        parent_fragment_id="frag_a",
    )

    print(f"\nPROVENANCE PER JALUR:")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"traces={len(d.contribution_traces)}")
        for t in d.contribution_traces:
            print(f"      {t.source_channel}: raw={t.raw_score:.3f} "
                  f"calibrated={t.calibrated_score:.3f} "
                  f"support={t.evidence_support}")

    frag_a_entries = [
        d for d in result.dominant_sources if d.source_id == "frag_a"
    ]
    assert len(frag_a_entries) == 1

    frag_a_dominant = frag_a_entries[0]
    traces = frag_a_dominant.contribution_traces
    assert len(traces) == 3

    channels = {t.source_channel for t in traces}
    assert channels == {"parent", "composite", "association"}

    for t in traces:
        assert t.source_channel
        assert t.raw_score > 0.0
        assert t.calibrated_score > 0.0
        assert len(t.evidence_families) > 0
        assert len(t.evidence_support) > 0

    raw_by_channel = {t.source_channel: t.raw_score for t in traces}
    assert raw_by_channel["composite"] == pytest.approx(0.50, abs=0.01)
    assert raw_by_channel["parent"] == pytest.approx(2.0 / 3.0, abs=0.01)
    assert raw_by_channel["association"] == pytest.approx(2.0 / 3.0, abs=0.01)

    assert raw_by_channel["composite"] != raw_by_channel["parent"]

    assert frag_a_dominant.raw_score == pytest.approx(
        max(raw_by_channel.values()), abs=0.01
    )


# ==========================================
# TEST 12: COMPOSITE BASIS DIBACA
# ==========================================

def test_composite_base_overlap_not_reverse_engineered(engine: AssociationEngine):
    """
    [UNIT] Kalibrasi composite MEMBACA base_overlap_score, tidak
    merekonstruksi dengan pengurangan bonus.

    Cap-loss problem:
        base 0.95 + bonus 0.15 → capped 1.0
        strip 0.15 → 0.85  (SALAH, basis asli 0.95)

    Setup: identity overlap 0 → koreksi basis tidak aktif → base dipakai.

    Expected: raw 1.0, calibrated 0.95, normalized 0.95 (bukan 0.85).
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary",
        tokens={"primary": 5},
    )

    frag_a = _make_fragment(
        frag_id="frag_a",
        topic_key_id="other_topic",
        tokens={"xyz": 5, "abc": 5},
        fragment_key="HighOverlap",
        helper="high overlap content",
    )

    frag_filler = _make_fragment(
        frag_id="frag_filler",
        topic_key_id="yet_another",
        tokens={"pqr": 5, "stu": 5},
        fragment_key="Filler",
        helper="filler",
    )

    base_overlap = 0.95
    bonus = CONFIG.composite.CROSS_TOPIC_CONTRIBUTION_BONUS

    composite = _make_composite(
        sources=[
            ("frag_a", "other_topic", base_overlap, ["token", "helper"]),
            ("frag_filler", "yet_another", 0.30, ["token", "helper"]),
        ],
        primary_topic_key_id="primary_topic",
    )

    source_a = next(
        s for s in composite.sources if s.fragment_id == "frag_a"
    )
    assert source_a.contribution_score == pytest.approx(1.0, abs=0.001)
    assert source_a.base_overlap_score == pytest.approx(base_overlap, abs=0.001)

    identity = _make_identity(["modal", "bisnis", "kopi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        # [AUDIT KETIGA] candidate_fragments kosong → basis identitas
        # TIDAK dapat dihitung → fallback base_overlap dipakai.
        # Test ini menguji jalur fallback, bukan koreksi identitas.
        candidate_fragments=[],
        composite_analysis=composite,
        parent_fragment_id=None,
    )

    print(f"\nCOMPOSITE BASIS DIBACA:")
    print(f"  bonus config = {bonus}")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"normalized={d.contribution_score:.3f}")
        for t in d.contribution_traces:
            print(f"      {t.source_channel}: raw={t.raw_score:.3f} "
                  f"calibrated={t.calibrated_score:.3f}")

    frag_a_dominant = _get_dominant(result, "frag_a")
    assert frag_a_dominant is not None

    assert frag_a_dominant.raw_score == pytest.approx(1.0, abs=0.01)

    composite_trace = next(
        t for t in frag_a_dominant.contribution_traces
        if t.source_channel == "composite"
    )
    assert composite_trace.calibrated_score == pytest.approx(base_overlap, abs=0.01)

    assert frag_a_dominant.contribution_score == pytest.approx(base_overlap, abs=0.01)

    wrong_strip_result = 1.0 - bonus
    assert abs(frag_a_dominant.contribution_score - wrong_strip_result) > 0.05


# ==========================================
# TEST 13: FAMILY SAMA, BUKTI BERBEDA (BARU — Audit Kedua)
# ==========================================

def test_same_family_different_evidence_recognized_independent(
    engine: AssociationEngine,
):
    """
    [UNIT - AUDIT KEDUA] Dua skenario dengan FAMILY COUNT SAMA tetapi
    NAMA EVIDENCE berbeda harus menghasilkan independence BERBEDA.

    Dokumentasi:
        "Test tersebut belum menguji apakah dua trace dengan family yang
         sama tetapi bukti spesifik berbeda dapat dikenali sebagai
         independen."

    Dua analyze call, setup IDENTIK kecuali nama evidence composite:

    Call A — composite ["token","helper"]:
        parent      {token, identity}  LEXICAL + CONTEXTUAL
        composite   {token, helper}    LEXICAL + CONTEXTUAL
        association {token, identity}  LEXICAL + CONTEXTUAL
        → token(3) shared, identity(2) shared, helper(1) UNIK
        → unique 1, total 3 → ratio 1/3
        → families 2 → diversity 1.00
        → bonus = 0.10 × 1/3 ≈ 0.0333
        → normalized = 0.6667 + 0.0333 ≈ 0.700

    Call B — composite ["token","identity"]:
        semua jalur {token, identity}
        → token(3), identity(3) → unique 0, total 2 → ratio 0
        → diversity 1.00 × 0.95 (correlated)
        → normalized = 0.6667 × 0.95 ≈ 0.6333

    KEDUA call: family count = 2, channel count = 3, raw SAMA.
    Hanya NAMA EVIDENCE yang berbeda.

    Expected:
        - family count identik (2) di kedua call
        - raw identik
        - normalized A > normalized B
        - Selisih membuktikan independence dibaca dari evidence_support,
          bukan dari jumlah family
    """
    def build(composite_evidence: list):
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
        # [AUDIT KETIGA] Terms eksplisit: A memakai bukti konkret BERBEDA
        # dari parent, B memakai bukti konkret SAMA.
        if "helper" in composite_evidence:
            comp_terms = {
                "token": ["penjualan"],
                "helper": ["operasional"],
            }
        else:
            comp_terms = {
                "token": ["bisnis", "modal"],
                "identity": ["bisnis", "modal"],
            }
        composite = _make_composite(
            sources=[
                ("shared_frag", "primary_topic", 0.60, composite_evidence),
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

    result_helper = build(["token", "helper"])
    result_identity = build(["token", "identity"])

    a = _get_dominant(result_helper, "shared_frag")
    b = _get_dominant(result_identity, "shared_frag")
    assert a is not None and b is not None

    print(f"\nFAMILY SAMA, BUKTI BERBEDA (AUDIT KEDUA):")
    for tag, d in (("A helper  ", a), ("B identity", b)):
        print(f"  {tag}: raw={d.raw_score:.3f} "
              f"normalized={d.contribution_score:.3f} "
              f"families={[f.value for f in d.evidence_families]}")
        for t in d.contribution_traces:
            print(f"      {t.source_channel}: support={t.evidence_support}")

    # FAMILY COUNT IDENTIK — ini yang membuat test ini berbeda dari
    # test yang hanya membandingkan jumlah family
    assert len(a.evidence_families) == len(b.evidence_families) == 2, (
        "Kedua kasus harus punya family count sama agar perbandingan adil"
    )
    assert set(a.evidence_families) == set(b.evidence_families)

    # Channel count identik
    assert len(a.evidence_sources) == len(b.evidence_sources) == 3

    # raw identik
    assert a.raw_score == pytest.approx(b.raw_score, abs=0.01), (
        f"raw harus sama: A={a.raw_score:.3f} B={b.raw_score:.3f}"
    )

    # NAMA evidence berbeda — ini variabel yang diuji
    a_names = set()
    b_names = set()
    for t in a.contribution_traces:
        a_names |= set(t.evidence_support.keys())
    for t in b.contribution_traces:
        b_names |= set(t.evidence_support.keys())

    assert "helper" in a_names and "helper" not in b_names, (
        f"A harus punya helper, B tidak. A={a_names} B={b_names}"
    )
    assert a_names != b_names

    # INTI: normalized berbeda meski family & channel & raw sama
    assert a.contribution_score > b.contribution_score, (
        f"Bukti berbeda (A={a.contribution_score:.3f}) harus > "
        f"bukti sama (B={b.contribution_score:.3f})"
    )
    assert (a.contribution_score - b.contribution_score) > 0.05, (
        "Selisih harus signifikan, membuktikan independence membaca bukti aktual"
    )

    # A: bonus parsial (helper unik → ratio 1/3)
    # A: token & identity parent/assoc shared (2), token & helper
    # composite unik (2) → unique 2, total 4 → ratio 0.5
    a_basis = max(t.calibrated_score for t in a.contribution_traces)
    a_expected = a_basis * 1.00 + (0.10 * 0.5)
    assert a.contribution_score == pytest.approx(a_expected, abs=0.01)
    # B: correlated penalty (semua nama sama → ratio 0)
    b_basis = max(t.calibrated_score for t in b.contribution_traces)
    assert b.contribution_score == pytest.approx(b_basis * 0.95, abs=0.01)


# ==========================================
# TEST 14: BASIS RESP ≠ SIGNAL (BARU — Audit Kedua)
# ==========================================

def test_calibration_consistent_when_resp_and_signal_basis_differ(
    engine: AssociationEngine,
):
    """
    [UNIT - AUDIT KEDUA] Kalibrasi tetap sebanding ketika resp_tokens
    dan signal_tokens menghasilkan overlap BERBEDA.

    Dokumentasi:
        "Test lima formula masih menggunakan kondisi overlap yang sengaja
         dibuat sama... belum membuktikan bahwa kalibrasi tetap konsisten
         ketika resp_tokens dan signal_tokens menghasilkan overlap yang
         berbeda."

    Setup — basis composite SENGAJA berbeda dari primary:
        primary_topic tokens {modal, bisnis, kopi}, helper sama
            → signal basis = 2/3 ≈ 0.6667

        comp_frag tokens {modal, bisnis, kopi}
            fragment_key "Xyz", helper "unrelated content"
            → identity_ratio 0, token_ratio 2/3
            → signal basis (identity) = 0.6667
            → association TIDAK trigger (hanya 1 family)
        composite base_overlap_score = 0.90  ← BASIS RESP, BERBEDA
            → contribution_score = 0.90 (same-topic, tanpa bonus)

    Aturan koreksi basis (Item 5):
        identity basis 0.6667 > 0 → dipakai sebagai calibrated
        basis resp 0.90 tetap di raw_score & trace.evidence_support

    Expected:
        - composite raw = 0.90 (basis resp dipertahankan)
        - composite calibrated = 0.6667 (basis identitas, sebanding)
        - composite evidence_support["token"] = 0.90 (audit basis resp)
        - primary calibrated = 0.6667
        - KEDUA calibrated SAMA meski basis input berbeda
        - normalized keduanya sama → comparability terbukti
    """
    shared_tokens = {"modal": 5, "bisnis": 5, "kopi": 5}

    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary Topic",
        tokens=shared_tokens,
        helper="modal bisnis kopi",
        aggregated="modal bisnis kopi",
    )

    # Fragment composite: token overlap ada, identity (key+helper) tidak
    comp_frag = _make_fragment(
        frag_id="comp_frag",
        topic_key_id="primary_topic",
        tokens=shared_tokens,
        fragment_key="Xyz",
        helper="unrelated content",
        aggregated="",
    )

    filler = _make_fragment(
        frag_id="filler",
        topic_key_id="other_topic",
        tokens={"pqr": 5, "stu": 5},
        fragment_key="Filler",
        helper="filler",
    )

    resp_basis = 0.90  # SENGAJA berbeda dari signal basis 0.6667

    composite = _make_composite(
        sources=[
            ("comp_frag", "primary_topic", resp_basis, ["token", "helper"]),
            ("filler", "other_topic", 0.30, ["token", "helper"]),
        ],
        primary_topic_key_id="primary_topic",
    )

    identity = _make_identity(["modal", "bisnis", "investasi"])

    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[comp_frag, filler],
        composite_analysis=composite,
        parent_fragment_id=None,
    )

    print(f"\nBASIS RESP ≠ SIGNAL (AUDIT KEDUA):")
    print(f"  resp basis composite = {resp_basis}")
    print(f"  signal basis         = {2.0/3.0:.4f}")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"normalized={d.contribution_score:.3f}")
        for t in d.contribution_traces:
            print(f"      {t.source_channel}: raw={t.raw_score:.3f} "
                  f"calibrated={t.calibrated_score:.3f} "
                  f"support={t.evidence_support}")

    comp = _get_dominant(result, "comp_frag")
    prim = _get_dominant(result, "primary_topic")
    assert comp is not None and prim is not None

    signal_basis = 2.0 / 3.0

    # Basis resp dipertahankan di raw
    assert comp.raw_score == pytest.approx(resp_basis, abs=0.01), (
        f"raw composite {comp.raw_score:.3f} harus = basis resp {resp_basis}"
    )

    # Basis resp juga terlihat di trace support (audit)
    comp_trace = next(
        t for t in comp.contribution_traces if t.source_channel == "composite"
    )
    assert comp_trace.evidence_support["token"] == pytest.approx(resp_basis, abs=0.01), (
        "trace.evidence_support harus mempertahankan basis resp untuk audit"
    )

    # INTI: calibrated memakai basis identitas → sebanding dengan primary
    assert comp_trace.calibrated_score == pytest.approx(signal_basis, abs=0.02), (
        f"calibrated composite {comp_trace.calibrated_score:.3f} harus = "
        f"basis identitas {signal_basis:.3f}, bukan basis resp {resp_basis}"
    )

    prim_trace = next(
        t for t in prim.contribution_traces if t.source_channel == "primary"
    )
    assert prim_trace.calibrated_score == pytest.approx(signal_basis, abs=0.02)

    # Kedua calibrated SAMA meski basis input berbeda
    assert comp_trace.calibrated_score == pytest.approx(
        prim_trace.calibrated_score, abs=0.02
    ), (
        "Calibrated harus sebanding meski resp basis ≠ signal basis"
    )

    # normalized keduanya sama (2 families, 1 source, no bonus)
    assert comp.contribution_score == pytest.approx(signal_basis, abs=0.02)
    assert prim.contribution_score == pytest.approx(signal_basis, abs=0.02)
    assert comp.contribution_score == pytest.approx(
        prim.contribution_score, abs=0.02
    ), (
        "Normalized harus sebanding: bukti konsistensi kalibrasi lintas basis"
    )

    # Basis resp TIDAK dipakai sebagai calibrated (bukan 0.90)
    assert abs(comp_trace.calibrated_score - resp_basis) > 0.10, (
        "calibrated tidak boleh memakai basis resp ketika koreksi identitas tersedia"
    )


# ==========================================
# TEST 15: NAMA SAMA, ISI BUKTI BERBEDA (Item 7)
# ==========================================

def test_same_evidence_name_different_concrete_terms(engine: AssociationEngine):
    """
    [UNIT - AUDIT KETIGA ITEM 7] Dua jalur dengan NAMA evidence SAMA
    ("token") tetapi ISI bukti berbeda harus dikenali independen.

    Audit: "Test tersebut belum membedakan isi konkret dua bukti yang
    sama-sama bernama token."

    Kedua call: composite evidence_names = ["token"] — NAMA IDENTIK.
    Yang berbeda hanya terms:
        A: token=["penjualan"]      ≠ parent ["bisnis","modal"]
        B: token=["bisnis","modal"] = parent

    A keys: (LEX,{bisnis,modal})=2, (CTX,{bisnis,modal})=2, (LEX,{penjualan})=1
            → unique 1, total 3 → ratio 1/3 → bonus 0.0333
            → normalized = 0.6667 + 0.0333 ≈ 0.700
    B keys: (LEX,{bisnis,modal})=3, (CTX,{bisnis,modal})=2
            → unique 0, total 2 → ratio 0 → penalty 0.95
            → normalized = 0.6667 × 0.95 ≈ 0.6333
    """
    def build(comp_token_terms: list):
        primary_topic = _make_topic_key(
            key_id="primary_topic", title="Primary", tokens={"primary": 5},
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
            frag_id="filler", topic_key_id="other_topic",
            tokens={"xyz": 5, "abc": 5},
            fragment_key="Filler", helper="filler",
        )
        composite = _make_composite(
            sources=[
                ("shared_frag", "primary_topic", 0.60, ["token"]),
                ("filler", "other_topic", 0.30, ["token"]),
            ],
            primary_topic_key_id="primary_topic",
            terms_map={"shared_frag": {"token": comp_token_terms}},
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

    a = _get_dominant(build(["penjualan"]), "shared_frag")
    b = _get_dominant(build(["bisnis", "modal"]), "shared_frag")
    assert a is not None and b is not None

    print(f"\nNAMA SAMA, ISI BERBEDA (ITEM 7):")
    for tag, d in (("A penjualan", a), ("B sama     ", b)):
        print(f"  {tag}: normalized={d.contribution_score:.3f}")
        for t in d.contribution_traces:
            print(f"      {t.source_channel}: terms={t.evidence_terms}")

    # NAMA evidence composite identik di kedua call
    a_comp = next(t for t in a.contribution_traces if t.source_channel == "composite")
    b_comp = next(t for t in b.contribution_traces if t.source_channel == "composite")
    assert set(a_comp.evidence_support.keys()) == set(b_comp.evidence_support.keys()) == {"token"}

    # ISI berbeda
    assert a_comp.evidence_terms["token"] != b_comp.evidence_terms["token"]

    # raw & jumlah jalur sama
    assert a.raw_score == pytest.approx(b.raw_score, abs=0.01)
    assert len(a.evidence_sources) == len(b.evidence_sources) == 3

    # INTI: normalized berbeda meski nama evidence sama
    assert a.contribution_score > b.contribution_score
    assert (a.contribution_score - b.contribution_score) > 0.05

    a_basis = max(t.calibrated_score for t in a.contribution_traces)
    assert a.contribution_score == pytest.approx(
        a_basis + (0.10 * (1.0 / 3.0)), abs=0.01
    )
    b_basis = max(t.calibrated_score for t in b.contribution_traces)
    assert b.contribution_score == pytest.approx(b_basis * 0.95, abs=0.01)


# ==========================================
# TEST 16: ISI SAMA, NAMA BERBEDA (Item 7)
# ==========================================

def test_same_concrete_terms_different_evidence_name(engine: AssociationEngine):
    """
    [UNIT - AUDIT KETIGA ITEM 7] Dua jalur dengan NAMA evidence BERBEDA
    tetapi ISI bukti SAMA harus dikenali correlated.

    Audit: "dua jalur yang memiliki bukti aktual sama dapat dianggap
    berbeda hanya karena nama evidence yang digunakan berbeda."

    Kedua call: composite evidence_names = ["identity"] — NAMA IDENTIK.
        A: identity=["bisnis","modal"] = parent token terms → SHARED
        B: identity=["penjualan"]      ≠ parent → UNIK

    A keys: (LEX,{bisnis,modal})=2, (CTX,{bisnis,modal})=3
            → unique 0, total 2 → ratio 0 → penalty
    B keys: (LEX,{bisnis,modal})=2, (CTX,{bisnis,modal})=2, (CTX,{penjualan})=1
            → unique 1, total 3 → ratio 1/3 → bonus
    """
    def build(comp_identity_terms: list):
        primary_topic = _make_topic_key(
            key_id="primary_topic", title="Primary", tokens={"primary": 5},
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
            frag_id="filler", topic_key_id="other_topic",
            tokens={"xyz": 5, "abc": 5},
            fragment_key="Filler", helper="filler",
        )
        composite = _make_composite(
            sources=[
                ("shared_frag", "primary_topic", 0.60, ["identity"]),
                ("filler", "other_topic", 0.30, ["identity"]),
            ],
            primary_topic_key_id="primary_topic",
            terms_map={"shared_frag": {"identity": comp_identity_terms}},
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

    a = _get_dominant(build(["bisnis", "modal"]), "shared_frag")
    b = _get_dominant(build(["penjualan"]), "shared_frag")
    assert a is not None and b is not None

    print(f"\nISI SAMA, NAMA BERBEDA (ITEM 7):")
    for tag, d in (("A isi sama ", a), ("B isi beda ", b)):
        print(f"  {tag}: normalized={d.contribution_score:.3f}")
        for t in d.contribution_traces:
            print(f"      {t.source_channel}: terms={t.evidence_terms}")

    # composite memakai NAMA "identity", parent memakai "token"
    a_comp = next(t for t in a.contribution_traces if t.source_channel == "composite")
    a_parent = next(t for t in a.contribution_traces if t.source_channel == "parent")
    assert "identity" in a_comp.evidence_support
    assert "token" in a_parent.evidence_support

    # ISI sama despite nama berbeda
    assert a_comp.evidence_terms["identity"] == a_parent.evidence_terms["token"]

    # INTI: isi sama → correlated → lebih rendah dari isi berbeda
    assert b.contribution_score > a.contribution_score
    assert (b.contribution_score - a.contribution_score) > 0.05

    a_basis = max(t.calibrated_score for t in a.contribution_traces)
    assert a.contribution_score == pytest.approx(a_basis * 0.95, abs=0.01)


# ==========================================
# TEST 17: IDENTITY BASIS NOL (Item 8)
# ==========================================

def test_calibration_when_composite_identity_basis_is_zero(engine: AssociationEngine):
    """
    [UNIT - AUDIT KETIGA ITEM 8] Ketika basis identitas composite dapat
    DIHITUNG tetapi bernilai NOL, fallback resp_tokens TIDAK boleh dipakai.

    Audit: "belum menguji kondisi ketika basis identitas bernilai nol
    dan fallback resp_tokens digunakan."

    Setup:
        comp_frag ADA di candidate_fragments (basis dapat dihitung)
        tokens {xyz, abc} → irisan dengan identity = 0
        base_overlap_score = 0.90 (resp basis, tinggi)
        primary_topic punya irisan → basis 0.6667

    Expected:
        composite calibrated = 0.0 (bukan 0.90)
        composite raw = 0.90 (basis resp tetap untuk audit)
        composite evidence_support["token"] = 0.90 (audit preserved)
        composite normalized = 0.0
        primary normalized > 0
    """
    shared_tokens = {"modal": 5, "bisnis": 5, "kopi": 5}
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary Topic",
        tokens=shared_tokens,
        helper="modal bisnis kopi",
        aggregated="modal bisnis kopi",
    )

    # ADA di frag_map, tetapi TIDAK overlap identity
    comp_frag = _make_fragment(
        frag_id="comp_frag",
        topic_key_id="primary_topic",
        tokens={"xyz": 5, "abc": 5},
        fragment_key="Unrelated",
        helper="unrelated content",
    )
    filler = _make_fragment(
        frag_id="filler", topic_key_id="other_topic",
        tokens={"pqr": 5, "stu": 5},
        fragment_key="Filler", helper="filler",
    )

    resp_basis = 0.90
    composite = _make_composite(
        sources=[
            ("comp_frag", "primary_topic", resp_basis, ["token", "helper"]),
            ("filler", "other_topic", 0.30, ["token", "helper"]),
        ],
        primary_topic_key_id="primary_topic",
        terms_map={
            "comp_frag": {"token": ["xyz"], "helper": ["unrelated"]},
        },
    )

    result = engine.analyze(
        new_fragment_identity=_make_identity(["modal", "bisnis", "investasi"]),
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[comp_frag, filler],
        composite_analysis=composite,
        parent_fragment_id=None,
    )

    print(f"\nIDENTITY BASIS NOL (ITEM 8):")
    for d in result.dominant_sources:
        print(f"  - {d.source_id}: raw={d.raw_score:.3f} "
              f"normalized={d.contribution_score:.3f}")
        for t in d.contribution_traces:
            print(f"      {t.source_channel}: raw={t.raw_score:.3f} "
                  f"calibrated={t.calibrated_score:.3f}")

    comp = _get_dominant(result, "comp_frag")
    prim = _get_dominant(result, "primary_topic")
    assert comp is not None and prim is not None

    comp_trace = next(
        t for t in comp.contribution_traces if t.source_channel == "composite"
    )

    # Basis resp TETAP dipertahankan untuk audit
    assert comp_trace.raw_score == pytest.approx(resp_basis, abs=0.01)
    assert comp_trace.evidence_support["token"] == pytest.approx(resp_basis, abs=0.01)

    # INTI: calibrated NOL, bukan fallback resp 0.90
    assert comp_trace.calibrated_score == pytest.approx(0.0, abs=0.01), (
        f"calibrated {comp_trace.calibrated_score:.3f} harus 0.0 — "
        f"basis identitas dapat dihitung dan hasilnya nol. "
        f"Fallback resp {resp_basis} TIDAK boleh dipakai."
    )
    assert comp.contribution_score == pytest.approx(0.0, abs=0.01)

    # Primary tetap terukur
    assert prim.contribution_score > 0.0

    # Selisih membuktikan dua basis tidak dicampur
    assert abs(comp_trace.calibrated_score - resp_basis) > 0.5


# ==========================================
# [END OF DOMINANCE CALIBRATION TEST SUITE]
# ==========================================

