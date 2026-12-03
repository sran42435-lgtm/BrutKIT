"""
tests/test_metadata_hint_binding.py

[ASSOCIATION EXPANSION - Batch N Part 3 FIXED] VALIDATION SUITE — 5 KONDISI

Menguji target binding behavior dari Batch N (association_engine.py):
    1. primary_topic_hint di-resolve ke target ID dan clue-nya ter-bind
    2. Bound clue HANYA boost target yang match resolved_target_id
    3. Bound boost (1.5×) lebih kuat dari unbound boost
    4. Unbound clue tetap bekerja (backward compat)
    5. Hint yang tidak match ke target manapun silently ignored

Prinsip kunci (dari review arsitek):
    "Hint tidak boleh sekadar menambah token yang bisa boost kandidat
    lain secara tidak semestinya. Hint harus benar-benar terikat ke
    target yang divalidasi."

Konfigurasi yang dipakai:
    - POSITIVE_CLUE_BONUS = 0.10
    - TOPIC_ASSOCIATION_THRESHOLD = 0.35
    - FRAGMENT_ASSOCIATION_THRESHOLD = 0.30
    - MIN_ASSOCIATION_EVIDENCE_FAMILIES = 2
    - MIN_ASSOCIATION_TOKEN_OVERLAP = 0.20

[FIX Batch N Part 3]:
    - Test 3 & 4 disesuaikan: fragment tokens diperluas agar token
      overlap dengan identity < 1.0 (partial overlap). Sebelumnya
      setup 3/3 = 1.0 menyebabkan score sudah cap di 1.0 sebelum
      clue di-apply, sehingga bound vs unbound difference tidak
      terlihat.
    - Setup baru: 3/5 atau 3/4 overlap → base_score ~0.60-0.75,
      memungkinkan clue boost terlihat jelas.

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
    FragmentMetadata,
    ResponseMetadata,
    AssociationClue,
    ClueType,
    GraphNodeType,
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
        helper_description="Test helper",
        representative_tokens=tokens[:5],
        meaningful_tokens=tokens,
        identity_confidence=0.8,
        user_token_count=len(tokens),
        ai_token_count=0,
        combined_token_count=len(tokens),
    )


def _make_metadata(
    primary_hint: str = "",
    topic_hints: list = None,
    fragment_hints: list = None,
) -> ResponseMetadata:
    """Build ResponseMetadata dengan hints yang bisa dikontrol."""
    return ResponseMetadata(
        fragment_key="Test",
        helper_description="Test helper",
        primary_topic_hint=primary_hint,
        positive_clues=[],
        negative_clues=[],
        related_topic_hints=topic_hints or [],
        related_fragment_hints=fragment_hints or [],
        confidence=0.85,
        metadata_version="1",
    )


# ==========================================
# TEST 1: PRIMARY TOPIC HINT RESOLVES AND BINDS
# ==========================================

def test_primary_topic_hint_resolves_and_binds(engine: AssociationEngine):
    """
    [UNIT] primary_topic_hint harus di-resolve ke target ID dan
    clue-nya harus punya resolved_target_id + resolved_target_type.

    Setup:
        - primary_topic_hint = "Bisnis Kopi"
        - Known topic: title="Bisnis Kopi", key_id="topic_bisnis"

    Expected:
        - Clue generated dengan source="metadata_hint:primary"
        - Clue memiliki resolved_target_id="topic_bisnis"
        - Clue memiliki resolved_target_type=TOPIC_KEY
        - Strength tinggi (0.9)

    Ini membuktikan primary_topic_hint (yang sebelumnya diabaikan di
    Batch K.1) sekarang benar-benar diproses.
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary",
        tokens={"primary": 5},
    )
    target_topic = _make_topic_key(
        key_id="topic_bisnis",
        title="Bisnis Kopi",
        tokens={"bisnis": 5, "kopi": 5, "modal": 5},
        helper="bisnis kopi modal usaha",
        aggregated="bisnis kopi modal usaha lengkap",
    )

    metadata = _make_metadata(primary_hint="Bisnis Kopi")
    identity = _make_identity(["bisnis", "kopi", "modal"])

    # Panggil method private langsung untuk verifikasi clue generation
    clues = engine._resolve_metadata_hints_to_clues(
        response_metadata=metadata,
        all_topic_keys=[primary_topic, target_topic],
        candidate_fragments=[],
    )

    print(f"\nPRIMARY HINT BINDING:")
    for c in clues:
        print(f"  - source={c.source} resolved_id={c.resolved_target_id} "
              f"type={c.resolved_target_type} strength={c.strength}")

    # Harus ada minimal 1 clue dari primary hint
    primary_clues = [c for c in clues if c.source == "metadata_hint:primary"]
    assert len(primary_clues) >= 1, (
        "primary_topic_hint harus menghasilkan clue dengan source "
        "'metadata_hint:primary'"
    )

    clue = primary_clues[0]

    # Verify binding
    assert clue.resolved_target_id == "topic_bisnis", (
        f"Expected resolved_target_id='topic_bisnis', got '{clue.resolved_target_id}'"
    )
    assert clue.resolved_target_type == GraphNodeType.TOPIC_KEY
    assert clue.clue_type == ClueType.POSITIVE
    assert clue.strength == 0.9  # high confidence
    assert "bisnis" in clue.tokens or "kopi" in clue.tokens


# ==========================================
# TEST 2: BOUND HINT ONLY BOOSTS MATCHING TARGET
# ==========================================

def test_bound_hint_only_boosts_matching_target(engine: AssociationEngine):
    """
    [UNIT] Bound clue HANYA boost target yang match resolved_target_id.
    Target lain dengan token overlap TIDAK mendapat boost.

    Setup:
        - hint "Modal Bisnis Kopi" resolves ke frag_102 (target yang dituju LLM)
        - frag_99 "Modal Awal" punya token overlap "modal" dengan hint
        - Tanpa binding, frag_99 juga akan ter-boost (misdirection)
        - Dengan binding, frag_99 TIDAK ter-boost

    Expected:
        - frag_102 score dengan bound hint > frag_102 score tanpa hint
        - frag_99 score dengan bound hint == frag_99 score tanpa hint
          (tidak terpengaruh oleh hint yang di-bind ke frag_102)

    Ini membuktikan prevention dari "token overlap yang salah arah".
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary",
        tokens={"primary": 5},
    )

    # Target yang dituju LLM (hint "Modal Bisnis Kopi" resolves ke sini)
    frag_102 = _make_fragment(
        frag_id="frag_102",
        topic_key_id="other_topic",
        tokens={"modal": 5, "bisnis": 5, "kopi": 5, "investasi": 5},
        fragment_key="Modal Bisnis Kopi",
        helper="pembahasan modal bisnis kopi investasi",
        aggregated="modal bisnis kopi investasi lengkap",
    )

    # Fragment lain yang punya token overlap dengan hint TAPI BUKAN target
    # (hanya overlap "modal" saja, bukan "modal bisnis kopi")
    frag_99 = _make_fragment(
        frag_id="frag_99",
        topic_key_id="other_topic_2",
        tokens={"modal": 5, "awal": 5, "usaha": 5, "perencanaan": 5},
        fragment_key="Modal Awal",
        helper="pembahasan modal awal usaha perencanaan",
        aggregated="modal awal usaha perencanaan lengkap",
    )

    # Hint yang resolves ke frag_102
    metadata = _make_metadata(
        topic_hints=[],
        fragment_hints=["Modal Bisnis Kopi"],  # akan match frag_102 via title
    )

    # Identity overlap moderate dengan kedua fragment
    identity = _make_identity(["modal", "investasi", "perencanaan"])

    # === Call 1: dengan bound hint ===
    result_with_hint = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[frag_102, frag_99],
        response_metadata=metadata,
    )

    # === Call 2: tanpa hint (baseline) ===
    result_without_hint = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[frag_102, frag_99],
        response_metadata=None,
    )

    # Extract scores
    frag_102_with = next(
        (t.score for t in result_with_hint.fragment_associations if t.target_id == "frag_102"),
        None,
    )
    frag_102_without = next(
        (t.score for t in result_without_hint.fragment_associations if t.target_id == "frag_102"),
        None,
    )
    frag_99_with = next(
        (t.score for t in result_with_hint.fragment_associations if t.target_id == "frag_99"),
        None,
    )
    frag_99_without = next(
        (t.score for t in result_without_hint.fragment_associations if t.target_id == "frag_99"),
        None,
    )

    print(f"\nBOUND HINT TARGETING:")
    print(f"  frag_102 (target): {frag_102_without} → {frag_102_with}")
    print(f"  frag_99 (non-target): {frag_99_without} → {frag_99_with}")

    # frag_102 harus ter-boost (target yang di-bind)
    if frag_102_with is not None and frag_102_without is not None:
        assert frag_102_with > frag_102_without, (
            f"frag_102 (target) harus ter-boost: "
            f"{frag_102_with:.3f} harus > {frag_102_without:.3f}"
        )

    # frag_99 TIDAK boleh ter-boost oleh hint (karena hint di-bind ke frag_102)
    # Jika frag_99 tidak muncul di kedua result, itu OK (di bawah threshold).
    # Yang penting: jika muncul, score-nya sama (no boost dari hint).
    if frag_99_with is not None and frag_99_without is not None:
        # Toleransi kecil untuk floating point
        assert abs(frag_99_with - frag_99_without) < 0.001, (
            f"frag_99 (non-target) TIDAK boleh ter-boost oleh hint yang "
            f"di-bind ke frag_102. Got {frag_99_with:.3f} vs baseline "
            f"{frag_99_without:.3f}"
        )
    elif frag_99_with is not None and frag_99_without is None:
        # frag_99 muncul dengan hint tapi tidak muncul tanpa hint
        # Ini berarti hint somehow membuat frag_99 lolos threshold — error!
        pytest.fail(
            "frag_99 TIDAK boleh muncul di associations HANYA karena hint "
            "yang di-bind ke frag_102 (misdirection)"
        )


# ==========================================
# TEST 3: BOUND HINT STRONGER THAN UNBOUND (FIXED)
# ==========================================

def test_bound_hint_stronger_than_unbound(engine: AssociationEngine):
    """
    [UNIT] Bound clue memberikan boost LEBIH KUAT dari unbound clue
    dengan strength dan tokens yang sama.

    [FIX] Setup disesuaikan agar base_score < 1.0 (partial overlap 3/5).
    Sebelumnya overlap 3/3 = 1.0 membuat score cap sebelum clue boost
    diterapkan, sehingga bound vs unbound difference tidak terlihat.

    Setup baru:
        - frag_102 dengan 5 tokens (modal, bisnis, kopi, strategi, manajemen)
        - identity dengan 4 tokens (modal, bisnis, kopi, investasi)
        - Overlap = 3/5 = 0.60 (partial)
        - base_score ~0.60, room untuk clue boost

    Expected:
        - frag_102 score di Call A (bound) > Call B (unbound)
        - Difference signifikan karena bound bonus 1.5× strength
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary",
        tokens={"primary": 5},
    )

    # [FIX] frag_102 dengan LEBIH BANYAK tokens agar overlap partial (3/5)
    frag_102 = _make_fragment(
        frag_id="frag_102",
        topic_key_id="other_topic",
        tokens={
            "modal": 5, "bisnis": 5, "kopi": 5,
            "strategi": 5, "manajemen": 5,  # extra tokens agar overlap < 1.0
        },
        fragment_key="Modal Bisnis Strategi",
        helper="modal bisnis kopi strategi manajemen",
        aggregated="modal bisnis kopi strategi manajemen investasi",
    )

    # Identity overlap partial dengan frag_102 (3/5)
    identity = _make_identity(["modal", "bisnis", "kopi", "investasi"])

    # Clue BOUND (resolved ke frag_102)
    bound_clue = AssociationClue(
        clue_type=ClueType.POSITIVE,
        tokens=["modal", "bisnis", "kopi"],
        source="metadata_hint:fragment",
        strength=0.9,
        resolved_target_id="frag_102",
        resolved_target_type=GraphNodeType.FRAGMENT,
    )

    # Clue UNBOUND (tokens sama, source sama, tapi tanpa binding)
    unbound_clue = AssociationClue(
        clue_type=ClueType.POSITIVE,
        tokens=["modal", "bisnis", "kopi"],
        source="metadata_hint:fragment",
        strength=0.9,
        resolved_target_id=None,  # unbound
    )

    # === Call A: dengan bound clue ===
    result_bound = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[frag_102],
        clues=[bound_clue],
    )

    # === Call B: dengan unbound clue ===
    result_unbound = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[frag_102],
        clues=[unbound_clue],
    )

    # Extract scores
    score_bound = next(
        (t.score for t in result_bound.fragment_associations if t.target_id == "frag_102"),
        None,
    )
    score_unbound = next(
        (t.score for t in result_unbound.fragment_associations if t.target_id == "frag_102"),
        None,
    )

    print(f"\nBOUND vs UNBOUND (FIXED):")
    print(f"  Bound score: {score_bound}")
    print(f"  Unbound score: {score_unbound}")

    assert score_bound is not None, "frag_102 harus muncul di bound result"
    assert score_unbound is not None, "frag_102 harus muncul di unbound result"

    # Keduanya harus < 1.0 (karena partial overlap)
    assert score_bound < 1.0, (
        f"Bound score {score_bound} harus < 1.0 (partial overlap setup)"
    )
    assert score_unbound < 1.0, (
        f"Unbound score {score_unbound} harus < 1.0 (partial overlap setup)"
    )

    # Bound harus strictly > unbound
    assert score_bound > score_unbound, (
        f"Bound score ({score_bound:.3f}) harus > unbound score ({score_unbound:.3f}) "
        "karena bound clue memberikan stronger boost (1.5×)"
    )

    # Bonus difference harus signifikan (minimal 0.01)
    diff = score_bound - score_unbound
    assert diff >= 0.01, (
        f"Difference {diff:.3f} terlalu kecil, "
        "bound bonus (1.5×) harus memberikan perbedaan signifikan"
    )
    print(f"  Difference: {diff:.3f} (bound wins by this much)")


# ==========================================
# TEST 4: UNBOUND HINT BACKWARD COMPAT (FIXED)
# ==========================================

def test_unbound_hint_backward_compat(engine: AssociationEngine):
    """
    [UNIT] Clue tanpa resolved_target_id (unbound) tetap bekerja
    seperti sebelum Batch N: token overlap dengan target memberi boost.

    [FIX] Setup disesuaikan agar frag_a base_score < 1.0 (partial overlap).
    Sebelumnya setup 3/3 overlap = 1.0 menyebabkan score cap sebelum
    clue di-apply, sehingga boost tidak terlihat.

    Setup baru:
        - frag_a: 4 tokens (bisnis, kopi, investasi, strategi), overlap 3/4
        - frag_b: 4 tokens (bisnis, travel, wisata, paket), overlap 1/4
        - frag_c: 4 tokens (programming, python, code, java), overlap 0/4
        - identity: 4 tokens (bisnis, kopi, investasi, manajemen)

    Expected:
        - frag_a mendapat boost (full clue overlap 2/2)
        - frag_b mendapat boost lebih kecil (partial clue overlap 1/2)
        - frag_c tidak mendapat boost (no overlap)
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary",
        tokens={"primary": 5},
    )

    # [FIX] frag_a dengan 4 tokens (overlap 3/4 dengan identity)
    frag_a = _make_fragment(
        frag_id="frag_a",
        topic_key_id="other_topic",
        tokens={"bisnis": 5, "kopi": 5, "investasi": 5, "strategi": 5},
        fragment_key="Bisnis Kopi Strategi",
        helper="bisnis kopi investasi strategi",
        aggregated="bisnis kopi investasi strategi",
    )
    # frag_b dengan 4 tokens (overlap 1/4 dengan identity)
    frag_b = _make_fragment(
        frag_id="frag_b",
        topic_key_id="other_topic_2",
        tokens={"bisnis": 5, "travel": 5, "wisata": 5, "paket": 5},
        fragment_key="Bisnis Travel",
        helper="bisnis travel wisata paket",
        aggregated="bisnis travel wisata paket",
    )
    # frag_c dengan 4 tokens (overlap 0/4 dengan identity)
    frag_c = _make_fragment(
        frag_id="frag_c",
        topic_key_id="other_topic_3",
        tokens={"programming": 5, "python": 5, "code": 5, "java": 5},
        fragment_key="Programming",
        helper="programming python code java",
        aggregated="programming python code java",
    )

    # UNBOUND clue (no binding)
    unbound_clue = AssociationClue(
        clue_type=ClueType.POSITIVE,
        tokens=["bisnis", "kopi"],
        source="user_clarification",
        strength=0.7,
        resolved_target_id=None,  # unbound
    )

    # [FIX] Identity dengan 4 tokens (overlap 3/4 dengan frag_a)
    identity = _make_identity(["bisnis", "kopi", "investasi", "manajemen"])

    result_no_clue = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[frag_a, frag_b, frag_c],
    )

    result_with_clue = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic],
        candidate_fragments=[frag_a, frag_b, frag_c],
        clues=[unbound_clue],
    )

    def get_score(result, frag_id):
        return next(
            (t.score for t in result.fragment_associations if t.target_id == frag_id),
            None,
        )

    a_no = get_score(result_no_clue, "frag_a")
    a_with = get_score(result_with_clue, "frag_a")
    b_no = get_score(result_no_clue, "frag_b")
    b_with = get_score(result_with_clue, "frag_b")
    c_no = get_score(result_no_clue, "frag_c")
    c_with = get_score(result_with_clue, "frag_c")

    print(f"\nUNBOUND BACKWARD COMPAT (FIXED):")
    print(f"  frag_a (3/4 overlap): {a_no} → {a_with}")
    print(f"  frag_b (1/4 overlap): {b_no} → {b_with}")
    print(f"  frag_c (0/4 overlap): {c_no} → {c_with}")

    # frag_a harus ter-boost (clue overlap 2/2 = 1.0 penuh)
    assert a_no is not None, "frag_a harus muncul di baseline"
    assert a_with is not None, "frag_a harus muncul dengan clue"
    assert a_no < 1.0, f"frag_a baseline harus < 1.0 (partial overlap), got {a_no}"
    assert a_with > a_no, (
        f"frag_a (full clue overlap) harus ter-boost: "
        f"{a_with:.3f} harus > {a_no:.3f}"
    )

    # frag_b harus ter-boost tapi lebih kecil (clue overlap 1/2 = 0.5)
    if b_no is not None and b_with is not None:
        assert b_with > b_no, (
            f"frag_b (partial clue overlap) harus ter-boost: "
            f"{b_with:.3f} harus > {b_no:.3f}"
        )

    # Boost frag_a > boost frag_b (full clue > partial clue)
    if b_no is not None and b_with is not None:
        boost_a = a_with - a_no
        boost_b = b_with - b_no
        assert boost_a > boost_b, (
            f"Boost frag_a ({boost_a:.3f}) harus > boost frag_b ({boost_b:.3f})"
        )

    # frag_c TIDAK boleh ter-boost (no overlap) — mungkin tidak muncul di kedua result
    if c_no is not None and c_with is not None:
        assert abs(c_with - c_no) < 0.001, (
            f"frag_c (no overlap) TIDAK boleh ter-boost: "
            f"{c_with:.3f} harus ≈ {c_no:.3f}"
        )


# ==========================================
# TEST 5: UNMATCHED HINT SILENTLY IGNORED
# ==========================================

def test_unmatched_hint_silently_ignored(engine: AssociationEngine):
    """
    [UNIT] Hint yang tidak match ke target manapun tidak membuat clue
    dan tidak membuat node baru di association.

    Setup:
        - related_topic_hints: ["Topik XYZ"] (tidak match known topic)
        - related_fragment_hints: ["Fragment ABC"] (tidak match known fragment)
        - primary_topic_hint: "Tidak Ada" (tidak match known topic)

    Expected:
        - _resolve_metadata_hints_to_clues returns 0 clues
        - analyze() tetap bekerja normal tanpa error
        - Tidak ada topic/fragment associations yang muncul dari unmatched hints
    """
    primary_topic = _make_topic_key(
        key_id="primary_topic",
        title="Primary",
        tokens={"primary": 5},
    )
    known_topic = _make_topic_key(
        key_id="known_topic",
        title="Bisnis Kopi",
        tokens={"bisnis": 5, "kopi": 5},
        helper="bisnis kopi",
    )

    # Metadata dengan hints yang TIDAK match ke target manapun
    metadata = _make_metadata(
        primary_hint="Topik Tidak Ada",
        topic_hints=["XYZ Topic", "ABC Topic"],
        fragment_hints=["Fragment Tidak Ada", "Fragment ABC"],
    )

    identity = _make_identity(["bisnis", "kopi", "modal"])

    # Test resolver method directly
    clues = engine._resolve_metadata_hints_to_clues(
        response_metadata=metadata,
        all_topic_keys=[primary_topic, known_topic],
        candidate_fragments=[],
    )

    print(f"\nUNMATCHED HINTS:")
    print(f"  Clues generated: {len(clues)}")
    for c in clues:
        print(f"    - {c.source}: tokens={c.tokens}")

    # Tidak ada clue yang dihasilkan
    assert len(clues) == 0, (
        f"Unmatched hints tidak boleh menghasilkan clue, dapat {len(clues)}"
    )

    # analyze() tetap jalan tanpa error
    result = engine.analyze(
        new_fragment_identity=identity,
        primary_topic_key_id="primary_topic",
        new_fragment_id="new_frag",
        all_topic_keys=[primary_topic, known_topic],
        candidate_fragments=[],
        response_metadata=metadata,
    )

    # Tidak ada topic association ke "nonexistent" target
    all_target_ids = [t.target_id for t in result.topic_associations]
    assert "nonexistent_topic" not in all_target_ids
    assert "Topik Tidak Ada" not in all_target_ids
    assert "XYZ Topic" not in all_target_ids
    assert "ABC Topic" not in all_target_ids

    # metadata_hints_resolved harus 0 di reason
    assert "metadata_hints_resolved=0" in result.reason, (
        f"Expected 'metadata_hints_resolved=0' in reason, got: {result.reason}"
    )

# ==========================================
# TEST: N2-13 / N2-14 MATRIKS BINDING ID + TIPE
# ==========================================

def test_binding_id_type_matrix(engine: AssociationEngine):
    """
    [N2-13 + N2-14] Matriks validasi binding pasangan (ID, type).

    | Clue ID  | Clue type  | Kandidat          | Hasil  |
    | node_001 | TOPIC_KEY  | node_001/TOPIC_KEY | Match  |
    | node_001 | FRAGMENT   | node_001/TOPIC_KEY | Reject |
    | node_001 | TOPIC_KEY  | node_001/FRAGMENT  | Reject |
    | node_002 | TOPIC_KEY  | node_001/TOPIC_KEY | Reject |
    | node_001 | None       | node_001/TOPIC_KEY | Reject |
    | None     | -          | apa pun            | Reject (unbound) |
    """
    def make_clue(target_id, target_type):
        return AssociationClue(
            clue_type=ClueType.POSITIVE,
            tokens=["bisnis"],
            source="metadata_hint:topic",
            strength=0.9,
            resolved_target_id=target_id,
            resolved_target_type=target_type,
        )

    # ID sama + type sama → match
    assert engine._binding_matches(
        make_clue("node_001", GraphNodeType.TOPIC_KEY),
        "node_001", GraphNodeType.TOPIC_KEY,
    ) is True

    # ID sama + type berbeda → reject (dua arah)
    assert engine._binding_matches(
        make_clue("node_001", GraphNodeType.FRAGMENT),
        "node_001", GraphNodeType.TOPIC_KEY,
    ) is False
    assert engine._binding_matches(
        make_clue("node_001", GraphNodeType.TOPIC_KEY),
        "node_001", GraphNodeType.FRAGMENT,
    ) is False

    # ID berbeda + type sama → reject
    assert engine._binding_matches(
        make_clue("node_002", GraphNodeType.TOPIC_KEY),
        "node_001", GraphNodeType.TOPIC_KEY,
    ) is False

    # ID sama + type None → tidak valid binding
    assert engine._binding_matches(
        make_clue("node_001", None),
        "node_001", GraphNodeType.TOPIC_KEY,
    ) is False

    # resolved_target_id None → unbound (jalur token matching)
    unbound = AssociationClue(
        clue_type=ClueType.POSITIVE,
        tokens=["bisnis"],
        source="signal",
        strength=0.5,
        resolved_target_id=None,
    )
    assert engine._binding_matches(
        unbound, "node_001", GraphNodeType.TOPIC_KEY,
    ) is False


# ==========================================
# TEST: SKENARIO C — ID SAMA TIPE BERBEDA, BONUS 0
# ==========================================

def test_scenario_c_id_same_type_different_no_bonus(engine: AssociationEngine):
    """
    [Skenario C] Clue bound FRAGMENT, kandidat TOPIC_KEY dengan ID sama.
    Binding REJECTED → positive bonus 0.

    Bahkan ketika clue.tokens overlap dengan target_tokens, bound clue
    yang type- salah TIDAK boleh jatuh ke token matching. Ia harus
    ditolak sepenuhnya.
    """
    clue = AssociationClue(
        clue_type=ClueType.POSITIVE,
        tokens=["bisnis"],                 # overlap dengan target_tokens
        source="metadata_hint:fragment",
        strength=0.9,
        resolved_target_id="node_001",
        resolved_target_type=GraphNodeType.FRAGMENT,   # type FRAGMENT
    )

    adjusted, pos_used, neg_used = engine._apply_clues(
        base_score=0.5,
        target_id="node_001",
        target_type=GraphNodeType.TOPIC_KEY,           # kandidat TOPIC_KEY
        target_tokens={"bisnis", "kopi"},              # tidak kosong
        target_helper_tokens=set(),
        clues=[clue],
    )

    # Binding ditolak → tidak ada bonus, tidak ada token-matching fallback
    assert adjusted == 0.5, (
        f"Binding type-salah harus ditolak, score tetap 0.5, dapat {adjusted}"
    )
    assert len(pos_used) == 0
    assert len(neg_used) == 0


# ==========================================
# TEST: N2-05 HINT COCOK MELALUI HELPER
# ==========================================

def test_hint_resolves_via_helper_description(engine: AssociationEngine):
    """
    [N2-05] Hint yang TIDAK match title/key tetapi match helper_description
    harus tetap resolve ke target yang benar.

    hint "kebutuhan modal awal pembukaan":
        topic_a title {bisnis,kopi} → title_sim 0, tapi helper match kuat
        topic_b title {perencanaan,modal} → hanya token "modal" lemah
    topic_a harus menang lewat helper.
    """
    topic_a = _make_topic_key(
        key_id="topic_a",
        title="Bisnis Kopi",
        tokens={"bisnis": 5, "kopi": 5},
        helper="pembahasan kebutuhan modal awal dan biaya pembukaan usaha kopi",
    )
    topic_b = _make_topic_key(
        key_id="topic_b",
        title="Perencanaan Modal",
        tokens={"perencanaan": 5, "modal": 5},
        helper="rencana anggaran tahunan",
    )

    metadata = _make_metadata(topic_hints=["kebutuhan modal awal pembukaan"])

    clues = engine._resolve_metadata_hints_to_clues(
        response_metadata=metadata,
        all_topic_keys=[topic_a, topic_b],
        candidate_fragments=[],
    )

    assert len(clues) == 1, f"Harus 1 clue, dapat {len(clues)}"
    assert clues[0].resolved_target_id == "topic_a", (
        "Helper match harus memenangkan topic_a, bukan topic_b yang hanya "
        "berbagi kata 'modal'"
    )
    assert clues[0].resolved_target_type == GraphNodeType.TOPIC_KEY


# ==========================================
# TEST: N2-06 HINT COCOK MELALUI AGGREGATED HELPER
# ==========================================

def test_hint_resolves_via_aggregated_helper(engine: AssociationEngine):
    """
    [N2-06] Hint yang hanya match aggregated_helper_description harus
    tetap resolve ke target yang benar.
    """
    topic_a = _make_topic_key(
        key_id="topic_a",
        title="Bisnis Kopi",
        tokens={"bisnis": 5, "kopi": 5},
        helper="",
        aggregated="mencakup strategi pemasaran digital dan branding online",
    )
    topic_b = _make_topic_key(
        key_id="topic_b",
        title="Perencanaan",
        tokens={"perencanaan": 5},
        helper="",
        aggregated="rencana tahunan",
    )

    metadata = _make_metadata(topic_hints=["strategi pemasaran digital"])

    clues = engine._resolve_metadata_hints_to_clues(
        response_metadata=metadata,
        all_topic_keys=[topic_a, topic_b],
        candidate_fragments=[],
    )

    assert len(clues) == 1
    assert clues[0].resolved_target_id == "topic_a", (
        "Aggregated helper match harus memenangkan topic_a"
    )


# ==========================================
# TEST: N2-07 HINT TOKEN AMBIGU TIDAK MEMAKSA
# ==========================================

def test_hint_ambiguous_tokens_not_forced(engine: AssociationEngine):
    """
    [N2-07] Hint dengan token yang tidak cukup match ke target manapun
    TIDAK boleh memaksakan binding → UNRESOLVED → 0 clue.
    """
    topic_a = _make_topic_key(
        key_id="topic_a", title="Alpha", tokens={"alpha": 5}, helper="",
    )
    topic_b = _make_topic_key(
        key_id="topic_b", title="Beta", tokens={"beta": 5}, helper="",
    )

    metadata = _make_metadata(topic_hints=["gamma delta"])

    clues = engine._resolve_metadata_hints_to_clues(
        response_metadata=metadata,
        all_topic_keys=[topic_a, topic_b],
        candidate_fragments=[],
    )

    assert len(clues) == 0, (
        "Hint tanpa match memadai tidak boleh menghasilkan clue spekulatif"
    )


# ==========================================
# TEST: N2-08 CONFIDENCE BERDEKATAN → AMBIGUOUS
# ==========================================

def test_hint_close_confidence_ambiguous(engine: AssociationEngine):
    """
    [N2-08] Dua kandidat dengan confidence berdekatan → AMBIGUOUS.
    Hint tidak boleh memilih secara paksa → 0 clue.

    Kedua topik punya title & token_profile yang sama-sama match hint
    "modal bisnis" dengan confidence identik → margin 0 < AMBIGUITY_MARGIN.
    """
    topic_a = _make_topic_key(
        key_id="topic_a",
        title="Modal Bisnis Kopi",
        tokens={"modal": 5, "bisnis": 5, "kopi": 5},
        helper="",
    )
    topic_b = _make_topic_key(
        key_id="topic_b",
        title="Modal Bisnis Travel",
        tokens={"modal": 5, "bisnis": 5, "travel": 5},
        helper="",
    )

    metadata = _make_metadata(topic_hints=["modal bisnis"])

    clues = engine._resolve_metadata_hints_to_clues(
        response_metadata=metadata,
        all_topic_keys=[topic_a, topic_b],
        candidate_fragments=[],
    )

    assert len(clues) == 0, (
        "Dua kandidat confidence berdekatan harus AMBIGUOUS, "
        "tidak boleh memilih paksa"
    )


# ==========================================
# TEST: SKENARIO D — SEMANTIC MATCHING FRAGMENT
# ==========================================

def test_semantic_matching_fragment_helper_wins(engine: AssociationEngine):
    """
    [Skenario D] Hint "Modal Awal Kedai Kopi":
        Candidate A: fragment_key "Modal Bisnis Kopi",
                     helper "kebutuhan modal awal dan biaya pembukaan usaha kopi"
        Candidate B: fragment_key "Modal Perjalanan",
                     helper "biaya transportasi dan perjalanan"

    Candidate A harus menang karena helper mendukung "modal awal ... kopi".
    Candidate B tidak boleh dipilih hanya karena kata "modal".
    """
    frag_a = _make_fragment(
        frag_id="frag_a",
        topic_key_id="topic_a",
        tokens={"modal": 5, "bisnis": 5, "kopi": 5},
        fragment_key="Modal Bisnis Kopi",
        helper="kebutuhan modal awal dan biaya pembukaan usaha kopi",
    )
    frag_b = _make_fragment(
        frag_id="frag_b",
        topic_key_id="topic_b",
        tokens={"modal": 5, "perjalanan": 5},
        fragment_key="Modal Perjalanan",
        helper="biaya transportasi dan perjalanan",
    )

    metadata = _make_metadata(fragment_hints=["Modal Awal Kedai Kopi"])

    clues = engine._resolve_metadata_hints_to_clues(
        response_metadata=metadata,
        all_topic_keys=[],
        candidate_fragments=[frag_a, frag_b],
    )

    assert len(clues) == 1, f"Harus 1 clue, dapat {len(clues)}"
    assert clues[0].resolved_target_id == "frag_a", (
        "Candidate A (helper modal awal kopi) harus menang, "
        "Candidate B tidak boleh dipilih hanya karena kata 'modal'"
    )
    assert clues[0].resolved_target_type == GraphNodeType.FRAGMENT
# ==========================================
# [END OF METADATA HINT BINDING TEST SUITE]
# ==========================================

