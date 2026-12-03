"""
tests/test_topic_router.py

[ASSOCIATION EXPANSION - Batch I.2 + J.4] VALIDATION SUITE — 12 KONDISI

Menguji TopicRouter (Batch D + J.1) yang menentukan apakah input baru
melanjutkan TopicKey aktif (LOCAL MATCH) atau mencari topik baru (GLOBAL).

Prinsip kunci (Batch J.1 - threshold absolut):
    LOCAL-FIRST ROUTING:
        session active state exists?
            ├── tidak → GLOBAL ROUTING
            └── ya → LOCAL TOPIC EVALUATION
                        score >= ACTIVE_TOPIC_MATCH_THRESHOLD (0.45)?
                            ├── ya → ACTIVE_LOCAL_MATCH
                            └── tidak → GLOBAL SEARCH

    MARGIN CHECK DIHAPUS di Batch J.1 untuk konsistensi antara
    route_pre_retrieval() dan route(). Threshold absolut 0.45 adalah
    satu-satunya gate untuk local match.

    CANCELLATION IS FINAL: decision NEW_TOPIC dari cancellation intent
    tidak boleh di-override oleh retrieval result.

Semua test adalah UNIT TEST (tidak menyentuh storage / engine).
Membangun TopicRouter + mock objects (RetrievalResult, TopicKey, dll)
langsung untuk mengisolasi routing logic.

Konfigurasi yang dipakai (dari config.py Batch A2):
    ACTIVE_TOPIC_MATCH_THRESHOLD = 0.45
    LOCAL_VS_GLOBAL_MARGIN = 0.03 (tidak lagi dipakai di routing decision)

[BATCH J.4] Perubahan:
    - test_route_active_local_match_via_margin → RENAME + UPDATE
      (mekanisme sebenarnya: single-token perfect overlap → threshold match)
    - 3 test baru untuk route_pre_retrieval() method (Batch J.1)
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from config import CONFIG
from models import (
    InputEnvelope,
    SessionActiveState,
    TopicKey,
    TopicRouteResult,
    TopicRouteType,
    CandidateScore,
)
from retrieval import RetrievalResult, DecisionType, SignalProfile
from topic_router import TopicRouter


# ==========================================
# FIXTURES
# ==========================================

@pytest.fixture
def tz():
    return ZoneInfo(CONFIG.input.DEFAULT_TIMEZONE)


@pytest.fixture
def router():
    return TopicRouter()


# ==========================================
# HELPERS
# ==========================================

def _make_envelope(text: str, tz, session_id: str = "test_session") -> InputEnvelope:
    """Buat InputEnvelope minimal untuk testing."""
    base_time = datetime(2023, 10, 25, 14, 0, 0, tzinfo=tz)
    return InputEnvelope(
        input_id="inp-1",
        session_id=session_id,
        raw_text=text,
        normalized_text=text.lower(),
        timestamp=base_time,
        timezone=str(tz),
    )


def _make_topic_key(
    key_id: str,
    title: str,
    tokens: dict,
    helper: str = "",
    aggregated: str = "",
    cooc: dict = None,
) -> TopicKey:
    """Buat TopicKey dengan token_profile untuk scoring."""
    return TopicKey(
        key_id=key_id,
        title=title,
        helper_description=helper,
        token_profile=tokens,
        co_occurrence_profile=cooc or {},
        created_at=datetime(2023, 10, 25, 14, 0, 0),
        aggregated_helper_description=aggregated,
    )


def _make_session_state(
    session_id: str,
    active_topic_key_id: str,
    active_depth: int = 1,
) -> SessionActiveState:
    """Buat SessionActiveState dengan active topic."""
    return SessionActiveState(
        session_id=session_id,
        active_topic_key_id=active_topic_key_id,
        active_fragment_id="frag-1",
        active_depth=active_depth,
        last_updated=datetime(2023, 10, 25, 14, 0, 0),
    )


def _make_retrieval(
    decision_type: DecisionType,
    selected_key_id=None,
    candidates=None,
    signal=None,
) -> RetrievalResult:
    """Buat RetrievalResult dengan decision type tertentu."""
    return RetrievalResult(
        decision_type=decision_type,
        candidates=candidates or [],
        selected_key_id=selected_key_id,
        selected_fragment_ids=[],
        signal_profile=signal,
    )


def _make_candidate(key_id: str, title: str, score: float) -> CandidateScore:
    """Buat CandidateScore untuk global retrieval."""
    return CandidateScore(
        key_id=key_id,
        title=title,
        final_score=score,
    )


# ==========================================
# TESTS: NO ACTIVE STATE
# ==========================================

def test_route_no_active_state_global_match(router: TopicRouter, tz):
    """
    [UNIT] Tidak ada active state + retrieval CLEAR → GLOBAL_MATCH.
    
    Ini adalah path paling sederhana: user bicara topik baru, retrieval
    menemukan kandidat CLEAR.
    """
    envelope = _make_envelope("Bahas bisnis kopi modal usaha", tz)
    retrieval = _make_retrieval(
        decision_type=DecisionType.CLEAR,
        selected_key_id="key_bisnis",
        candidates=[_make_candidate("key_bisnis", "Bisnis Kopi", 0.75)],
    )
    
    result = router.route(
        envelope=envelope,
        session_state=None,
        active_topic_key=None,
        retrieval_result=retrieval,
    )
    
    assert isinstance(result, TopicRouteResult)
    assert result.route_type == TopicRouteType.GLOBAL_MATCH
    assert result.selected_topic_key_id == "key_bisnis"
    assert result.local_attempted is False
    assert result.local_matched is False
    assert result.global_search_performed is True


# ==========================================
# TESTS: LOCAL MATCH
# ==========================================

def test_route_active_local_match_via_threshold(router: TopicRouter, tz):
    """
    [UNIT] Active topic dengan overlap token yang cukup
    (score >= ACTIVE_TOPIC_MATCH_THRESHOLD) → ACTIVE_LOCAL_MATCH.
    
    Input: "modal bisnis kopi usaha" (4 token bermakna)
    Active Topic: token_profile = {modal, bisnis, kopi, usaha, rencana} (5 token)
    
    Scoring mechanism (dari _compute_local_score):
        base_score = |intersection| / max(|user_set|, 1)
                   = 4 / 4 = 1.0
    1.0 ≥ 0.45 → LOCAL MATCH
    """
    session_id = "test_session"
    envelope = _make_envelope("modal bisnis kopi usaha", tz, session_id)
    
    active_key = _make_topic_key(
        key_id="key_bisnis",
        title="Bisnis Kopi",
        tokens={"modal": 5, "bisnis": 5, "kopi": 5, "usaha": 5, "rencana": 5},
    )
    session_state = _make_session_state(session_id, "key_bisnis")
    
    # Retrieval tidak penting karena local match menang sebelum global
    retrieval = _make_retrieval(decision_type=DecisionType.CLEAR)
    
    result = router.route(
        envelope=envelope,
        session_state=session_state,
        active_topic_key=active_key,
        retrieval_result=retrieval,
    )
    
    assert result.route_type == TopicRouteType.ACTIVE_LOCAL_MATCH
    assert result.selected_topic_key_id == "key_bisnis"
    assert result.local_attempted is True
    assert result.local_matched is True
    assert result.active_topic_score >= CONFIG.association.ACTIVE_TOPIC_MATCH_THRESHOLD


def test_route_active_local_match_single_token_perfect(router: TopicRouter, tz):
    """
    [UNIT - Batch J.4 RENAME] Single-token input yang PERFECT MATCH dengan
    active topic → ACTIVE_LOCAL_MATCH via threshold absolut.

    Sebelumnya bernama test_route_active_local_match_via_margin (Batch I.2),
    dengan prediksi mekanisme margin check. Ternyata margin check DIHAPUS
    di Batch J.1, dan test tetap PASS karena mekanisme sebenarnya adalah
    threshold absolut.

    Input: "kopi" (1 token)
    Active Topic: {kopi, bisnis, modal} (3 tokens)
    
    Scoring mechanism:
        base_score = |intersection| / max(|user_set|, 1)
                   = 1 / 1 = 1.0
        (Note: denominator adalah len(user_set)=1, bukan len(topic_tokens)=3)

    1.0 ≥ 0.45 → LOCAL MATCH via threshold absolut.

    Ini membuktikan bahwa single-token input yang PERFECT match dengan
    topic vocabulary (e.g. user sebut nama topik tepat) tetap terdeteksi
    sebagai local match, meskipun topiknya punya vocabulary besar.
    """
    session_id = "test_session"
    envelope = _make_envelope("kopi", tz, session_id)
    
    active_key = _make_topic_key(
        key_id="key_bisnis",
        title="Bisnis Kopi",
        tokens={"kopi": 5, "bisnis": 5, "modal": 5},
    )
    session_state = _make_session_state(session_id, "key_bisnis")
    
    # Retrieval CLEAR dengan selected_key_id berbeda (global candidate).
    # Di Batch J.1+ dengan threshold absolut, retrieval ini TIDAK dipakai
    # karena local score = 1.0 sudah menang duluan.
    retrieval = _make_retrieval(
        decision_type=DecisionType.CLEAR,
        selected_key_id="key_kedai",
        candidates=[_make_candidate("key_kedai", "Kedai Kopi", 0.95)],
    )
    
    result = router.route(
        envelope=envelope,
        session_state=session_state,
        active_topic_key=active_key,
        retrieval_result=retrieval,
    )
    
    assert result.route_type == TopicRouteType.ACTIVE_LOCAL_MATCH
    assert result.selected_topic_key_id == "key_bisnis"
    assert result.local_attempted is True
    assert result.local_matched is True
    # Score harus 1.0 (single token, perfect match)
    assert result.active_topic_score >= 0.99


# ==========================================
# TESTS: GLOBAL BEATS LOCAL
# ==========================================

def test_route_global_beats_local(router: TopicRouter, tz):
    """
    [UNIT] Global score jauh lebih tinggi → GLOBAL_MATCH (bukan local).
    
    Input: "travel wisata umroh paket"
    Active Topic (kopi): {kopi, modal, bisnis} → overlap 0/3 = 0.00 < 0.45
    Global best (travel): score 0.95
    Active score 0.00 < 0.45 → threshold TIDAK terpenuhi → GLOBAL wins
    """
    session_id = "test_session"
    envelope = _make_envelope("travel wisata umroh paket", tz, session_id)
    
    active_key = _make_topic_key(
        key_id="key_kopi",
        title="Bisnis Kopi",
        tokens={"kopi": 5, "modal": 5, "bisnis": 5},
    )
    session_state = _make_session_state(session_id, "key_kopi")
    
    # Global kandidat dengan score tinggi (travel topic)
    retrieval = _make_retrieval(
        decision_type=DecisionType.CLEAR,
        selected_key_id="key_travel",
        candidates=[_make_candidate("key_travel", "Paket Wisata", 0.95)],
    )
    
    result = router.route(
        envelope=envelope,
        session_state=session_state,
        active_topic_key=active_key,
        retrieval_result=retrieval,
    )
    
    assert result.route_type == TopicRouteType.GLOBAL_MATCH
    assert result.selected_topic_key_id == "key_travel"
    assert result.local_attempted is True  # local sudah dicoba
    assert result.local_matched is False   # tapi gagal
    assert result.global_search_performed is True


# ==========================================
# TESTS: DECISION PASSTHROUGH
# ==========================================

def test_route_new_topic_from_no_match(router: TopicRouter, tz):
    """
    [UNIT] Retrieval NO_MATCH → NEW_TOPIC.
    
    Tidak ada active state, tidak ada kandidat global yang cocok.
    """
    envelope = _make_envelope("xyz abc random topic", tz)
    retrieval = _make_retrieval(decision_type=DecisionType.NO_MATCH)
    
    result = router.route(
        envelope=envelope,
        session_state=None,
        active_topic_key=None,
        retrieval_result=retrieval,
    )
    
    assert result.route_type == TopicRouteType.NEW_TOPIC
    assert result.selected_topic_key_id is None
    assert result.global_search_performed is True


def test_route_unresolved_from_ambiguous(router: TopicRouter, tz):
    """
    [UNIT] Retrieval AMBIGUOUS → UNRESOLVED.
    
    Router tidak memutuskan mana yang menang; itu tugas memory_engine
    via clarification loop.
    """
    envelope = _make_envelope("kopi", tz)
    retrieval = _make_retrieval(
        decision_type=DecisionType.AMBIGUOUS,
        candidates=[
            _make_candidate("key_bisnis", "Bisnis Kopi", 0.81),
            _make_candidate("key_kedai", "Kedai Kopi", 0.79),
        ],
    )
    
    result = router.route(
        envelope=envelope,
        session_state=None,
        active_topic_key=None,
        retrieval_result=retrieval,
    )
    
    assert result.route_type == TopicRouteType.UNRESOLVED
    assert result.selected_topic_key_id is None
    # Global candidates harus ter-record untuk observability
    assert len(result.global_candidates) >= 1


def test_route_unresolved_from_insufficient(router: TopicRouter, tz):
    """
    [UNIT] Retrieval INSUFFICIENT_EVIDENCE → UNRESOLVED.
    
    Kandidat ada tapi evidence tidak cukup untuk CLEAR decision.
    """
    envelope = _make_envelope("kopi", tz)
    retrieval = _make_retrieval(
        decision_type=DecisionType.INSUFFICIENT_EVIDENCE,
        candidates=[_make_candidate("key_bisnis", "Bisnis Kopi", 0.30)],
    )
    
    result = router.route(
        envelope=envelope,
        session_state=None,
        active_topic_key=None,
        retrieval_result=retrieval,
    )
    
    assert result.route_type == TopicRouteType.UNRESOLVED
    assert result.selected_topic_key_id is None


# ==========================================
# TESTS: CANCELLATION SHORT-CIRCUIT
# ==========================================

def test_route_cancellation_shortcircuit(router: TopicRouter, tz):
    """
    [UNIT] Cancellation intent → NEW_TOPIC tanpa local evaluation.
    
    User bilang "ganti topik, bahas C++ saja" → langsung NEW_TOPIC
    tanpa cek active state. Ini short-circuit penting agar cancellation
    tidak dipaksa menjadi continuation.
    
    [Batch J.1 FIX] Cancellation decision bersifat FINAL — tidak boleh
    di-override oleh retrieval result (CLEAR dengan selected_key_id).
    """
    session_id = "test_session"
    envelope = _make_envelope("ganti topik, bahas C++ saja", tz, session_id)
    
    # Active state ADA, tapi harus diabaikan karena cancellation
    active_key = _make_topic_key(
        key_id="key_kopi",
        title="Bisnis Kopi",
        tokens={"kopi": 5, "modal": 5},
    )
    session_state = _make_session_state(session_id, "key_kopi")
    
    # Signal profile dengan cancellation_intent=True
    signal = SignalProfile(cancellation_intent=True)
    retrieval = _make_retrieval(
        decision_type=DecisionType.CLEAR,
        selected_key_id="key_cpp",
        signal=signal,
    )
    
    result = router.route(
        envelope=envelope,
        session_state=session_state,
        active_topic_key=active_key,
        retrieval_result=retrieval,
    )
    
    assert result.route_type == TopicRouteType.NEW_TOPIC
    assert result.local_attempted is False  # local tidak dijalankan
    assert result.local_matched is False
    # Reason harus mention cancellation
    assert "cancellation" in result.reason.lower()


# ==========================================
# TESTS: OBSERVABILITY
# ==========================================

def test_route_fields_populated(router: TopicRouter, tz):
    """
    [UNIT] Observability fields terisi dengan benar.
    
    Setiap TopicRouteResult harus punya:
        - route_type (enum)
        - selected_topic_key_id (bisa None)
        - active_topic_score (float)
        - local_attempted (bool)
        - local_matched (bool)
        - global_search_performed (bool)
        - reason (string, tidak kosong)
    """
    session_id = "test_session"
    envelope = _make_envelope("modal bisnis kopi", tz, session_id)
    
    active_key = _make_topic_key(
        key_id="key_bisnis",
        title="Bisnis Kopi",
        tokens={"modal": 5, "bisnis": 5, "kopi": 5},
    )
    session_state = _make_session_state(session_id, "key_bisnis")
    retrieval = _make_retrieval(decision_type=DecisionType.CLEAR)
    
    result = router.route(
        envelope=envelope,
        session_state=session_state,
        active_topic_key=active_key,
        retrieval_result=retrieval,
    )
    
    # Check semua field observability
    assert isinstance(result.route_type, TopicRouteType)
    assert isinstance(result.local_attempted, bool)
    assert isinstance(result.local_matched, bool)
    assert isinstance(result.global_search_performed, bool)
    assert isinstance(result.active_topic_score, float)
    assert result.reason  # tidak kosong
    
    # Print untuk observability debugging
    print(f"\nRoute: {result.route_type.value}")
    print(f"  selected: {result.selected_topic_key_id}")
    print(f"  active_score: {result.active_topic_score:.3f}")
    print(f"  local_attempted: {result.local_attempted}")
    print(f"  local_matched: {result.local_matched}")
    print(f"  global_search_performed: {result.global_search_performed}")
    print(f"  reason: {result.reason}")
    
    # Local harus dicoba karena ada active state
    assert result.local_attempted is True


# ==========================================
# TESTS: PRE-RETRIEVAL ROUTING (Batch J.1 + J.4)
# ==========================================

def test_pre_retrieval_local_match_scopes(router: TopicRouter, tz):
    """
    [UNIT - Batch J.4] route_pre_retrieval() dengan strong local match
    → ACTIVE_LOCAL_MATCH dengan global_search_performed=False.

    Contract (Batch J.1):
        - Caller (memory_engine) HARUS restrict retrieval ke active topic
          saat local_matched=True dan global_search_performed=False.
        - Jangan jalankan global search setelahnya.
    """
    session_id = "test_session"
    envelope = _make_envelope("modal bisnis kopi usaha", tz, session_id)

    active_key = _make_topic_key(
        key_id="key_bisnis",
        title="Bisnis Kopi",
        tokens={"modal": 5, "bisnis": 5, "kopi": 5, "usaha": 5},
    )
    session_state = _make_session_state(session_id, "key_bisnis")

    # Tidak perlu signal_profile — router extract dari envelope
    result = router.route_pre_retrieval(
        envelope=envelope,
        session_state=session_state,
        active_topic_key=active_key,
        signal_profile=None,
    )

    assert result.route_type == TopicRouteType.ACTIVE_LOCAL_MATCH
    assert result.selected_topic_key_id == "key_bisnis"
    assert result.local_attempted is True
    assert result.local_matched is True
    # [KEY ASSERTION] Global search TIDAK BOLEH dilakukan setelah local match
    assert result.global_search_performed is False
    # active_topic_score ≥ threshold
    assert result.active_topic_score >= CONFIG.association.ACTIVE_TOPIC_MATCH_THRESHOLD


def test_pre_retrieval_cancellation_forces_new(router: TopicRouter, tz):
    """
    [UNIT - Batch J.4] route_pre_retrieval() dengan cancellation intent
    → NEW_TOPIC, local_attempted=False, global_search_performed=True.

    Contract (Batch J.1):
        - Caller harus force NEW_TOPIC path, abaikan active state.
        - Cancellation decision bersifat FINAL.
    """
    session_id = "test_session"
    envelope = _make_envelope("ganti topik, bahas C++ saja", tz, session_id)

    active_key = _make_topic_key(
        key_id="key_kopi",
        title="Bisnis Kopi",
        tokens={"kopi": 5, "modal": 5},
    )
    session_state = _make_session_state(session_id, "key_kopi")

    # Signal dengan cancellation_intent=True
    signal = SignalProfile(cancellation_intent=True)

    result = router.route_pre_retrieval(
        envelope=envelope,
        session_state=session_state,
        active_topic_key=active_key,
        signal_profile=signal,
    )

    assert result.route_type == TopicRouteType.NEW_TOPIC
    assert result.selected_topic_key_id is None
    # [KEY ASSERTIONS]
    assert result.local_attempted is False   # local tidak dijalankan
    assert result.local_matched is False
    assert result.global_search_performed is True
    assert "cancellation" in result.reason.lower()


def test_pre_retrieval_below_threshold_unresolved(router: TopicRouter, tz):
    """
    [UNIT - Batch J.4] route_pre_retrieval() dengan score < threshold
    → UNRESOLVED, global_search_performed=True.

    Input: "travel wisata umroh" (3 tokens, zero overlap dengan active topic)
    Active: {kopi, modal, bisnis}
    Score: 0/3 = 0.00 < 0.45 → UNRESOLVED

    Contract (Batch J.1):
        - Caller HARUS jalankan retrieval global.
        - Threshold absolut (tidak ada margin check).
    """
    session_id = "test_session"
    envelope = _make_envelope("travel wisata umroh", tz, session_id)

    active_key = _make_topic_key(
        key_id="key_kopi",
        title="Bisnis Kopi",
        tokens={"kopi": 5, "modal": 5, "bisnis": 5},
    )
    session_state = _make_session_state(session_id, "key_kopi")

    result = router.route_pre_retrieval(
        envelope=envelope,
        session_state=session_state,
        active_topic_key=active_key,
        signal_profile=None,
    )

    assert result.route_type == TopicRouteType.UNRESOLVED
    assert result.selected_topic_key_id is None
    # [KEY ASSERTIONS]
    assert result.local_attempted is True    # local dicoba
    assert result.local_matched is False     # tapi gagal
    assert result.global_search_performed is True  # → global search
    # Score harus di bawah threshold
    assert result.active_topic_score < CONFIG.association.ACTIVE_TOPIC_MATCH_THRESHOLD


# ==========================================
# [END OF TOPIC ROUTER TEST SUITE]
# ==========================================
