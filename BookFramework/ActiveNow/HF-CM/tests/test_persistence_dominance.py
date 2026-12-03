"""
tests/test_persistence_dominance.py

[ASSOCIATION EXPANSION - Batch M.4] VALIDATION SUITE — 6 KONDISI

Menguji persistence dominance (Batch M.1 + M.2 + M.3):
    1. Save + read back dominance records
    2. Idempotent save (replace total per fragment_id)
    3. Role & score preserved after roundtrip
    4. Reverse lookup by topic source
    5. Reverse lookup by fragment source
    6. Empty fragment returns empty list (no error)

Prinsip kunci (dari review arsitek):
    "Hasil dominance dapat dipulihkan secara permanen setelah aplikasi
     dimulai ulang."

Kontrak yang divalidasi:
    - save_association_records: DELETE+INSERT per fragment_id (idempotent)
    - get_dominant_sources_for_fragment: reconstruct PRIMARY+SECONDARY
    - get_associations_for_topic: reverse lookup by source_id=topic
    - get_associations_for_fragment: reverse lookup by source_id=fragment

Semua test pakai in-memory SQLite (no file I/O).
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
from datetime import datetime, timedelta
import uuid
from zoneinfo import ZoneInfo

from config import CONFIG
from storage import MemoryStorage
from models import (
    AssociationRecord,
    GraphNodeType,
    AssociationRole,
)


# ==========================================
# FIXTURES
# ==========================================

@pytest.fixture
def storage():
    """In-memory storage untuk isolasi test."""
    return MemoryStorage(db_url="sqlite:///:memory:")


@pytest.fixture
def tz():
    return ZoneInfo(CONFIG.input.DEFAULT_TIMEZONE)


@pytest.fixture
def ref_time(tz):
    return datetime(2023, 10, 25, 14, 0, 0, tzinfo=tz)


# ==========================================
# HELPERS
# ==========================================

def _make_record(
    fragment_id: str,
    source_id: str,
    source_type: GraphNodeType,
    role: AssociationRole,
    contribution_score: float,
    raw_score: float = None,
    evidence: list = None,
    label: str = "",
    margin: float = 0.0,
    created_at: datetime = None,
) -> AssociationRecord:
    """Build AssociationRecord dengan UUID unik."""
    if raw_score is None:
        raw_score = contribution_score
    if evidence is None:
        evidence = []
    if created_at is None:
        created_at = datetime.now()
    return AssociationRecord(
        association_id=str(uuid.uuid4()),
        fragment_id=fragment_id,
        source_id=source_id,
        source_type=source_type,
        contribution_score=contribution_score,
        raw_score=raw_score,
        role=role,
        evidence=evidence,
        label=label,
        margin_over_runner_up=margin,
        created_at=created_at,
        analysis_version="1.0",
    )


def _save_records(storage, records):
    """Helper: save records dalam transaction."""
    with storage.transaction() as tx:
        return storage.save_association_records(tx, records)


# ==========================================
# TEST 1: SAVE AND READ BACK DOMINANCE
# ==========================================

def test_save_and_read_back_dominance(storage: MemoryStorage, ref_time):
    """
    [INTEGRATION] Save 3 dominance records (1 PRIMARY + 2 SECONDARY)
    untuk satu fragment, lalu read back via get_dominant_sources_for_fragment.

    Setup:
        - fragment_id = "frag_001"
        - Record 1: source=topic_a, PRIMARY, score=0.82, margin=0.24
        - Record 2: source=frag_b, SECONDARY, score=0.58, margin=0.16
        - Record 3: source=topic_c, SECONDARY, score=0.42, margin=0.0

    Expected:
        - save_association_records return 3
        - get_dominant_sources_for_fragment return 3 records
        - Records terurut by contribution_score DESC
        - Role dan score preserved
    """
    records = [
        _make_record(
            fragment_id="frag_001",
            source_id="topic_a",
            source_type=GraphNodeType.TOPIC_KEY,
            role=AssociationRole.PRIMARY,
            contribution_score=0.82,
            raw_score=0.75,
            evidence=["primary", "association"],
            label="Bisnis Kopi",
            margin=0.24,
            created_at=ref_time,
        ),
        _make_record(
            fragment_id="frag_001",
            source_id="frag_b",
            source_type=GraphNodeType.FRAGMENT,
            role=AssociationRole.SECONDARY,
            contribution_score=0.58,
            raw_score=0.55,
            evidence=["composite"],
            label="Modal Awal",
            margin=0.16,
            created_at=ref_time,
        ),
        _make_record(
            fragment_id="frag_001",
            source_id="topic_c",
            source_type=GraphNodeType.TOPIC_KEY,
            role=AssociationRole.SECONDARY,
            contribution_score=0.42,
            raw_score=0.40,
            evidence=["association"],
            label="Travel",
            margin=0.0,
            created_at=ref_time,
        ),
    ]

    # Save
    saved_count = _save_records(storage, records)
    print(f"\nSAVE: {saved_count} records")
    assert saved_count == 3

    # Read back
    read_back = storage.get_dominant_sources_for_fragment("frag_001")
    print(f"READ: {len(read_back)} records")
    for r in read_back:
        print(f"  - {r.source_id} ({r.source_type.value}): "
              f"{r.role.value} score={r.contribution_score:.2f} "
              f"label='{r.label}'")

    # Verify count
    assert len(read_back) == 3

    # Verify ordering by contribution_score DESC
    scores = [r.contribution_score for r in read_back]
    assert scores == sorted(scores, reverse=True), (
        f"Records harus terurut DESC by score, got {scores}"
    )

    # Verify specific records preserved
    by_source = {r.source_id: r for r in read_back}
    assert by_source["topic_a"].role == AssociationRole.PRIMARY
    assert by_source["topic_a"].contribution_score == pytest.approx(0.82)
    assert by_source["frag_b"].role == AssociationRole.SECONDARY
    assert by_source["frag_b"].contribution_score == pytest.approx(0.58)
    assert by_source["topic_c"].role == AssociationRole.SECONDARY
    assert by_source["topic_c"].contribution_score == pytest.approx(0.42)


# ==========================================
# TEST 2: IDEMPOTENT SAVE REPLACES PREVIOUS
# ==========================================

def test_idempotent_save_replaces_previous(storage: MemoryStorage, ref_time):
    """
    [INTEGRATION] Save dominance records 2x untuk fragment yang sama
    harus REPLACE total (DELETE + INSERT), bukan accumulate.

    Setup:
        - Save pertama: 2 records (PRIMARY + SECONDARY)
        - Save kedua: 1 record berbeda (PRIMARY baru)

    Expected:
        - Setelah save kedua, hanya 1 record tersisa (yang terbaru)
        - Records lama (dari save pertama) hilang

    Ini membuktikan idempotency: re-analyze fragment → replace total.
    """
    # Save pertama: 2 records
    first_batch = [
        _make_record(
            fragment_id="frag_idem",
            source_id="topic_old_1",
            source_type=GraphNodeType.TOPIC_KEY,
            role=AssociationRole.PRIMARY,
            contribution_score=0.70,
            label="Old Primary",
            created_at=ref_time,
        ),
        _make_record(
            fragment_id="frag_idem",
            source_id="topic_old_2",
            source_type=GraphNodeType.TOPIC_KEY,
            role=AssociationRole.SECONDARY,
            contribution_score=0.45,
            label="Old Secondary",
            created_at=ref_time,
        ),
    ]
    saved_1 = _save_records(storage, first_batch)
    print(f"\nIDEMPOTENT SAVE #1: {saved_1} records")

    # Verify first batch saved
    after_first = storage.get_dominant_sources_for_fragment("frag_idem")
    assert len(after_first) == 2
    first_source_ids = {r.source_id for r in after_first}
    assert first_source_ids == {"topic_old_1", "topic_old_2"}

    # Save kedua: 1 record baru (different sources)
    second_batch = [
        _make_record(
            fragment_id="frag_idem",
            source_id="topic_new",
            source_type=GraphNodeType.TOPIC_KEY,
            role=AssociationRole.PRIMARY,
            contribution_score=0.85,
            label="New Primary",
            created_at=ref_time + timedelta(hours=1),
        ),
    ]
    saved_2 = _save_records(storage, second_batch)
    print(f"IDEMPOTENT SAVE #2: {saved_2} records")

    # Verify hanya record baru yang tersisa
    after_second = storage.get_dominant_sources_for_fragment("frag_idem")
    print(f"AFTER SECOND SAVE: {len(after_second)} records")
    for r in after_second:
        print(f"  - {r.source_id}: {r.role.value} score={r.contribution_score:.2f}")

    assert len(after_second) == 1, (
        f"Idempotent save harus REPLACE total. Expected 1, got {len(after_second)}"
    )
    assert after_second[0].source_id == "topic_new"
    assert after_second[0].contribution_score == pytest.approx(0.85)
    assert after_second[0].label == "New Primary"


# ==========================================
# TEST 3: ROLE AND SCORE PRESERVED AFTER ROUNDTRIP
# ==========================================

def test_role_and_score_preserved_after_roundtrip(storage: MemoryStorage, ref_time):
    """
    [INTEGRATION] Verifikasi semua field penting preserved setelah
    save → read roundtrip (no data loss/corruption).

    Fields yang dicek:
        - source_type (TOPIC_KEY vs FRAGMENT)
        - role (PRIMARY vs SECONDARY)
        - contribution_score (exact float match)
        - raw_score (exact float match)
        - evidence list (JSON array)
        - label string
        - margin_over_runner_up
        - analysis_version
    """
    original = _make_record(
        fragment_id="frag_roundtrip",
        source_id="topic_x",
        source_type=GraphNodeType.TOPIC_KEY,
        role=AssociationRole.PRIMARY,
        contribution_score=0.777,
        raw_score=0.700,
        evidence=["primary", "composite", "association"],
        label="Test Label with Spaces",
        margin=0.215,
        created_at=ref_time,
    )

    # Save
    _save_records(storage, [original])

    # Read back
    read_back = storage.get_dominant_sources_for_fragment("frag_roundtrip")
    assert len(read_back) == 1
    loaded = read_back[0]

    print(f"\nROUNDTRIP VERIFICATION:")
    print(f"  source_type: {loaded.source_type} (expected TOPIC_KEY)")
    print(f"  role: {loaded.role} (expected PRIMARY)")
    print(f"  contribution_score: {loaded.contribution_score}")
    print(f"  raw_score: {loaded.raw_score}")
    print(f"  evidence: {loaded.evidence}")
    print(f"  label: '{loaded.label}'")
    print(f"  margin: {loaded.margin_over_runner_up}")
    print(f"  version: {loaded.analysis_version}")

    # association_id boleh beda (regenerated via UUID) — yang penting fragment_id match
    assert loaded.fragment_id == original.fragment_id
    assert loaded.source_id == original.source_id
    assert loaded.source_type == original.source_type
    assert loaded.role == original.role
    assert loaded.contribution_score == pytest.approx(original.contribution_score, abs=0.001)
    assert loaded.raw_score == pytest.approx(original.raw_score, abs=0.001)
    assert loaded.evidence == original.evidence  # list equality
    assert loaded.label == original.label
    assert loaded.margin_over_runner_up == pytest.approx(original.margin_over_runner_up, abs=0.001)
    assert loaded.analysis_version == original.analysis_version


# ==========================================
# TEST 4: REVERSE LOOKUP BY TOPIC SOURCE
# ==========================================

def test_reverse_lookup_topic_as_source(storage: MemoryStorage, ref_time):
    """
    [INTEGRATION] get_associations_for_topic(topic_id) mengembalikan
    semua records di mana topic berperan sebagai source (bukan subject).

    Setup:
        - 3 records dengan source_id = "topic_shared" (topic X sebagai source)
        - 2 records dengan source_id = "topic_other" (topic Y sebagai source)
        - Total 5 records untuk 5 fragments berbeda

    Expected:
        - get_associations_for_topic("topic_shared") → 3 records
        - get_associations_for_topic("topic_other") → 2 records
        - get_associations_for_topic("nonexistent") → 0 records
    """
    # 3 records dengan source = topic_shared
    records_shared = [
        _make_record(
            fragment_id=f"frag_s_{i}",
            source_id="topic_shared",
            source_type=GraphNodeType.TOPIC_KEY,
            role=AssociationRole.PRIMARY if i == 0 else AssociationRole.SECONDARY,
            contribution_score=0.80 - i * 0.1,
            label=f"Shared Source {i}",
            created_at=ref_time,
        )
        for i in range(3)
    ]

    # 2 records dengan source = topic_other
    records_other = [
        _make_record(
            fragment_id=f"frag_o_{i}",
            source_id="topic_other",
            source_type=GraphNodeType.TOPIC_KEY,
            role=AssociationRole.SECONDARY,
            contribution_score=0.50 - i * 0.05,
            label=f"Other Source {i}",
            created_at=ref_time,
        )
        for i in range(2)
    ]

    # Save semua
    all_records = records_shared + records_other
    saved = _save_records(storage, all_records)
    print(f"\nREVERSE LOOKUP TOPIC: saved {saved} records total")

    # Query topic_shared
    results_shared = storage.get_associations_for_topic("topic_shared")
    print(f"topic_shared: {len(results_shared)} records")
    assert len(results_shared) == 3
    for r in results_shared:
        assert r.source_id == "topic_shared"
        assert r.source_type == GraphNodeType.TOPIC_KEY

    # Query topic_other
    results_other = storage.get_associations_for_topic("topic_other")
    print(f"topic_other: {len(results_other)} records")
    assert len(results_other) == 2
    for r in results_other:
        assert r.source_id == "topic_other"

    # Query nonexistent
    results_none = storage.get_associations_for_topic("nonexistent_topic")
    print(f"nonexistent: {len(results_none)} records")
    assert len(results_none) == 0


# ==========================================
# TEST 5: REVERSE LOOKUP BY FRAGMENT SOURCE
# ==========================================

def test_reverse_lookup_fragment_as_source(storage: MemoryStorage, ref_time):
    """
    [INTEGRATION] get_associations_for_fragment(fragment_id) mengembalikan
    semua records di mana fragment berperan sebagai source (bukan subject).

    Catatan: method ini berbeda dari get_association_records_for_fragment
    yang query by fragment_id sebagai SUBJECT.

    Setup:
        - frag_source_A sebagai source untuk 3 fragments berbeda
        - frag_source_B sebagai source untuk 2 fragments berbeda
        - Total 5 records (semua FRAGMENT source type)

    Expected:
        - get_associations_for_fragment("frag_source_A") → 3 records
        - get_associations_for_fragment("frag_source_B") → 2 records
        - get_associations_for_fragment("nonexistent") → 0 records
    """
    # 3 records dengan source = frag_source_A
    records_a = [
        _make_record(
            fragment_id=f"target_a_{i}",
            source_id="frag_source_A",
            source_type=GraphNodeType.FRAGMENT,
            role=AssociationRole.SECONDARY,
            contribution_score=0.60 - i * 0.05,
            label=f"A Contrib {i}",
            created_at=ref_time,
        )
        for i in range(3)
    ]

    # 2 records dengan source = frag_source_B
    records_b = [
        _make_record(
            fragment_id=f"target_b_{i}",
            source_id="frag_source_B",
            source_type=GraphNodeType.FRAGMENT,
            role=AssociationRole.SECONDARY,
            contribution_score=0.50 - i * 0.05,
            label=f"B Contrib {i}",
            created_at=ref_time,
        )
        for i in range(2)
    ]

    all_records = records_a + records_b
    saved = _save_records(storage, all_records)
    print(f"\nREVERSE LOOKUP FRAGMENT: saved {saved} records total")

    # Query frag_source_A
    results_a = storage.get_associations_for_fragment("frag_source_A")
    print(f"frag_source_A: {len(results_a)} records")
    assert len(results_a) == 3
    for r in results_a:
        assert r.source_id == "frag_source_A"
        assert r.source_type == GraphNodeType.FRAGMENT

    # Query frag_source_B
    results_b = storage.get_associations_for_fragment("frag_source_B")
    print(f"frag_source_B: {len(results_b)} records")
    assert len(results_b) == 2
    for r in results_b:
        assert r.source_id == "frag_source_B"

    # Query nonexistent
    results_none = storage.get_associations_for_fragment("nonexistent_fragment")
    print(f"nonexistent: {len(results_none)} records")
    assert len(results_none) == 0


# ==========================================
# TEST 6: EMPTY FRAGMENT RETURNS EMPTY LIST
# ==========================================

def test_empty_fragment_returns_empty_list(storage: MemoryStorage):
    """
    [INTEGRATION] Query fragment yang tidak punya dominance records
    harus return empty list (bukan None, bukan exception).

    Ini contract untuk caller: tidak perlu cek None, cukup iterasi
    (empty iteration = no-op).

    Tested methods:
        - get_association_records_for_fragment
        - get_dominant_sources_for_fragment
        - get_associations_for_topic
        - get_associations_for_fragment
    """
    print(f"\nEMPTY FRAGMENT QUERIES:")

    # Subject query
    result1 = storage.get_association_records_for_fragment("nonexistent_frag")
    print(f"  get_association_records_for_fragment: {result1}")
    assert isinstance(result1, list)
    assert len(result1) == 0

    # Alias query
    result2 = storage.get_dominant_sources_for_fragment("nonexistent_frag")
    print(f"  get_dominant_sources_for_fragment: {result2}")
    assert isinstance(result2, list)
    assert len(result2) == 0

    # Reverse lookup topic
    result3 = storage.get_associations_for_topic("nonexistent_topic")
    print(f"  get_associations_for_topic: {result3}")
    assert isinstance(result3, list)
    assert len(result3) == 0

    # Reverse lookup fragment
    result4 = storage.get_associations_for_fragment("nonexistent_frag")
    print(f"  get_associations_for_fragment: {result4}")
    assert isinstance(result4, list)
    assert len(result4) == 0


# ==========================================
# [END OF PERSISTENCE DOMINANCE TEST SUITE]
# ==========================================
