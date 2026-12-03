"""
topic_router.py
Local-First Topic Routing (Batch D + J.1 + P.1).

Tanggung jawab:
    Memutuskan apakah input baru melanjutkan TopicKey aktif (LOCAL MATCH)
    atau harus mencari topik baru via global search.

Prinsip kunci (dari dokumentasi arsitek):
    "cek dulu TopicKey terakhir/state terakhir; jika cocok jangan langsung
     mencari global."

[BATCH D] Awal implementasi dengan dua method:
    - route(): post-retrieval observability
    - _compute_local_score(): scoring local vs active topic

[BATCH J.1] REVISION - Local-First Pre-Retrieval Control
    Tambah method `route_pre_retrieval()` untuk KONTROL jalur pencarian
    sebelum retrieval dijalankan. Dua method sekarang berbagi aturan
    keputusan yang konsisten (threshold absolut, tanpa margin check).

Alur keputusan (DIKUNCI untuk kedua method):
    1. Cancellation intent? → NEW_TOPIC, global search (force new)
    2. Active state tidak ada? → UNRESOLVED, global search
    3. Active state + score ≥ 0.45? → ACTIVE_LOCAL_MATCH, scope ke active
    4. Active state + score < 0.45? → UNRESOLVED, global search

Aturan penting:
    - TIDAK ada margin check (dihapus sesuai review feedback)
    - Threshold absolut 0.45 adalah satu-satunya gate untuk local match
    - ACTIVE_LOCAL_MATCH menentukan PRIORITAS ruang pencarian,
      BUKAN pengganti analisis identitas fragment atau penentuan struktur
    - Caller (memory_engine) harus menggunakan route result untuk membatasi
      retrieval scope, bukan sekadar observability
    - Cancellation decision bersifat FINAL: tidak boleh di-override oleh
      retrieval result di method route()

Kontrak:
    - Stateless: tidak memegang storage, tidak mengubah state.
    - Caller (memory_engine) resolve TopicKey object dan inject ke route().
    - Continuation intent TIDAK ditangani di sini; itu tugas
      memory_engine._apply_continuation_protection() setelah routing.
    - Cancellation intent langsung short-circuit ke NEW_TOPIC.

Threshold (dari config.AssociationConstants):
    - ACTIVE_TOPIC_MATCH_THRESHOLD = 0.45 (satu-satunya gate lokal)
    - LOCAL_VS_GLOBAL_MARGIN = 0.03 (tidak lagi dipakai di routing decision,
      dipertahankan di config untuk kompatibilitas masa depan)

[BATCH P.1] ACCUMULATED CLARIFICATION INTEGRATION
route_pre_retrieval() sekarang menerima accumulated clarification context
sebagai parameter opsional. Jika tersedia, positive clues dari clarification
digabungkan dengan current envelope signal untuk local scoring.

Rationale (dari review arsitek):
    "Router hanya menggunakan current envelope signal. Contoh: 'Lanjutkan
    pembahasan bisnis kopi.' → 'Yang tentang perencanaan.' → 'Fokus pada
    modal awal.' Jika router hanya baca pesan ketiga, ia kehilangan
    konteks 'bisnis kopi' dan 'perencanaan'."

Strategy:
    - Cancellation detection TETAP pakai current envelope saja
      (marker pembatalan lama tidak boleh terbawa ke turn baru)
    - Local scoring PAKAI combined signal (current + clarification positive clues)
    - Excluded tokens dari clarification dipakai sebagai filter
      (tidak boleh boost topics yang sudah di-exclude)
    - Strength boost: 0.10 (moderate, tidak override current signal)

Backward compat: parameter opsional, default None. Behavior unchanged
jika tidak ada clarification context.
"""

import logging
import re
from typing import Optional, List, Tuple

from config import CONFIG
from models import (
    InputEnvelope,
    SessionActiveState,
    TopicKey,
    TopicRouteResult,
    TopicRouteType,
    ClarificationAccumulation,  # [BATCH P.1] New import
)
from retrieval import RetrievalResult, DecisionType


logger = logging.getLogger(__name__)


class TopicRouter:
    """
    Local-first topic router.

    Dipanggil oleh memory_engine pada dua fase:
    1. PRE-RETRIEVAL (route_pre_retrieval): menentukan scope pencarian
    2. POST-RETRIEVAL (route): observability (backward compat)

    Dependency:
        - Tidak ada (pure decision function).

    Kontrak:
        - Kedua method route adalah PURE function.
        - Tidak mengubah storage, tidak mengubah state.
        - Returns TopicRouteResult dengan reason untuk audit.
    """

    def __init__(self):
        self._cfg = CONFIG.association
        self._signal_cfg = CONFIG.signal

    # ==========================================
    # ENTRY POINTS
    # ==========================================

    def route_pre_retrieval(
        self,
        envelope: InputEnvelope,
        session_state: Optional[SessionActiveState],
        active_topic_key: Optional[TopicKey],
        signal_profile=None,
        accumulated_clarification: Optional[ClarificationAccumulation] = None,
    ) -> TopicRouteResult:
        """
        [BATCH J.1] PRE-RETRIEVAL routing decision.

        Method ini DIPANGGIL SEBELUM retrieval untuk menentukan apakah
        pencarian harus di-scope ke TopicKey aktif atau global.

        [BATCH P.1] Ditambahkan parameter `accumulated_clarification`
        untuk combine current signal dengan clarification context.

        Args:
            envelope: InputEnvelope dari user.
            session_state: SessionActiveState saat ini (bisa None).
            active_topic_key: TopicKey object yang sedang aktif (bisa None).
                              Caller harus resolve dari session_state.active_topic_key_id.
            signal_profile: Optional SignalProfile jika sudah diekstrak
                            (untuk efisiensi; jika None, router extract sendiri).
            accumulated_clarification: [BATCH P.1] Optional ClarificationAccumulation
                            dari clarification loop yang sedang berjalan.
                            Jika tersedia, positive clues dari combined_text
                            dipakai untuk boost local scoring.

        Returns:
            TopicRouteResult dengan interpretasi:
                - route_type=ACTIVE_LOCAL_MATCH, local_matched=True:
                  caller HARUS restrict retrieval ke selected_topic_key_id
                  (active topic + hierarchy lokalnya). Jangan jalankan
                  global search setelahnya.
                - route_type=NEW_TOPIC (cancellation): caller HARUS force
                  new topic path, abaikan retrieval candidate.
                - route_type=UNRESOLVED, local_matched=False:
                  caller harus jalankan retrieval global.

        Alur keputusan:
            1. Cancellation intent → NEW_TOPIC (force global, abaikan active state)
               CATATAN: Cancellation check PAKAI current envelope SAJA,
               bukan clarification (marker pembatalan lama tidak boleh terbawa)
            2. Tidak ada active state → UNRESOLVED (global search)
            3. Score ≥ ACTIVE_TOPIC_MATCH_THRESHOLD → ACTIVE_LOCAL_MATCH (scope)
            4. Score < threshold → UNRESOLVED (global search)

        Catatan penting:
            - Routing hanya menentukan PRIORITAS RUANG PENCARIAN.
            - Analisis identitas fragment dan penentuan struktur hierarki
              tetap dilakukan oleh fragment_identity + fragment_hierarchy
              setelah routing.
            - ACTIVE_LOCAL_MATCH tidak otomatis membuat fragment baru jadi
              anak dari TopicKey aktif; itu ditentukan oleh placement analysis.
        """
        # ==========================================
        # 1. CANCELLATION INTENT SHORT-CIRCUIT
        # ==========================================
        # [BATCH P.1] Cancellation check pakai CURRENT ENVELOPE signal saja.
        # Jangan pakai clarification combined signal karena marker pembatalan
        # dari round lama tidak boleh mempengaruhi keputusan cancellation turn baru.
        if signal_profile is not None and signal_profile.cancellation_intent:
            return TopicRouteResult(
                route_type=TopicRouteType.NEW_TOPIC,
                selected_topic_key_id=None,
                active_topic_score=0.0,
                local_attempted=False,
                local_matched=False,
                global_search_performed=True,
                reason=(
                    "cancellation intent detected -> force new topic "
                    "(pre-retrieval)"
                ),
                global_candidates=[],
            )

        # ==========================================
        # 2. NO ACTIVE STATE → GLOBAL SEARCH
        # ==========================================
        has_active_state = (
            session_state is not None
            and session_state.active_topic_key_id is not None
            and active_topic_key is not None
        )

        if not has_active_state:
            return TopicRouteResult(
                route_type=TopicRouteType.UNRESOLVED,
                selected_topic_key_id=None,
                active_topic_score=0.0,
                local_attempted=False,
                local_matched=False,
                global_search_performed=True,
                reason="no active state -> global search (pre-retrieval)",
                global_candidates=[],
            )

        # ==========================================
        # 3. LOCAL EVALUATION (threshold absolut)
        # ==========================================
        # [BATCH P.1] Extract positive clues dari accumulated clarification
        # untuk boost local scoring.
        clarification_positive_tokens: List[str] = []
        clarification_excluded_tokens: List[str] = []

        if accumulated_clarification is not None:
            # Extract positive tokens dari combined_text (filtered by low-info + excluded)
            clarification_positive_tokens = self._extract_clarification_positive_tokens(
                accumulated_clarification
            )
            clarification_excluded_tokens = list(
                accumulated_clarification.excluded_tokens or []
            )

        active_score = self._compute_local_score(
            envelope=envelope,
            active_key=active_topic_key,
            signal=signal_profile,
            clarification_positive_tokens=clarification_positive_tokens,
            clarification_excluded_tokens=clarification_excluded_tokens,
        )

        # Threshold check — TIDAK ada margin check (per review feedback)
        if active_score >= self._cfg.ACTIVE_TOPIC_MATCH_THRESHOLD:
            # [BATCH P.1] Reason message include clarification context info
            reason_parts = [
                f"local score {active_score:.3f} >= "
                f"ACTIVE_TOPIC_MATCH_THRESHOLD "
                f"{self._cfg.ACTIVE_TOPIC_MATCH_THRESHOLD:.2f}"
            ]
            if clarification_positive_tokens:
                reason_parts.append(
                    f"(with {len(clarification_positive_tokens)} clarification clues)"
                )
            reason_parts.append("-> scope retrieval to active topic (pre-retrieval)")

            return TopicRouteResult(
                route_type=TopicRouteType.ACTIVE_LOCAL_MATCH,
                selected_topic_key_id=session_state.active_topic_key_id,
                active_topic_score=active_score,
                local_attempted=True,
                local_matched=True,
                global_search_performed=False,
                reason=" ".join(reason_parts),
                global_candidates=[],
            )

        # ==========================================
        # 4. LOCAL SCORE BELOW THRESHOLD → GLOBAL SEARCH
        # ==========================================
        return TopicRouteResult(
            route_type=TopicRouteType.UNRESOLVED,
            selected_topic_key_id=None,
            active_topic_score=active_score,
            local_attempted=True,
            local_matched=False,
            global_search_performed=True,
            reason=(
                f"local score {active_score:.3f} < "
                f"ACTIVE_TOPIC_MATCH_THRESHOLD "
                f"{self._cfg.ACTIVE_TOPIC_MATCH_THRESHOLD:.2f} -> "
                f"global search (pre-retrieval)"
            ),
            global_candidates=[],
        )

    def route(
        self,
        envelope: InputEnvelope,
        session_state: Optional[SessionActiveState],
        active_topic_key: Optional[TopicKey],
        retrieval_result: RetrievalResult,
        accumulated_clarification: Optional[ClarificationAccumulation] = None,
    ) -> TopicRouteResult:
        """
        [BATCH D - backward compat] POST-RETRIEVAL routing observability.

        Method ini DIPANGGIL SETELAH retrieval untuk observability.
        Internal-nya delegate ke route_pre_retrieval() untuk konsistensi
        aturan keputusan. Jika pre-routing match lokal, return langsung.
        Jika tidak, gabungkan dengan retrieval result.

        [BATCH J.1] Margin check DIHAPUS untuk konsistensi dengan
        route_pre_retrieval(). Keduanya sekarang pakai threshold absolut
        yang sama. Cancellation decision bersifat FINAL — tidak boleh
        di-override oleh retrieval result.

        [BATCH P.1] Ditambahkan parameter `accumulated_clarification`
        untuk konsistensi dengan route_pre_retrieval.

        Args:
            envelope: InputEnvelope dari user.
            session_state: SessionActiveState saat ini (bisa None).
            active_topic_key: TopicKey object yang sedang aktif (bisa None).
            retrieval_result: Hasil retrieval global (sudah dijalankan caller).
            accumulated_clarification: [BATCH P.1] Optional ClarificationAccumulation.

        Returns:
            TopicRouteResult dengan route_type dan observability fields.
        """
        # Delegate ke pre-retrieval untuk konsistensi aturan
        pre_decision = self.route_pre_retrieval(
            envelope=envelope,
            session_state=session_state,
            active_topic_key=active_topic_key,
            signal_profile=(
                retrieval_result.signal_profile
                if retrieval_result is not None else None
            ),
            accumulated_clarification=accumulated_clarification,
        )

        # [BATCH J.1 FIX] Jika pre-decision adalah cancellation (NEW_TOPIC),
        # return as-is. Cancellation decision bersifat FINAL, tidak boleh
        # di-override oleh retrieval result.
        #
        # Catatan: route_pre_retrieval HANYA menghasilkan NEW_TOPIC ketika
        # cancellation intent terdeteksi (check step 1). Kondisi lain
        # menghasilkan ACTIVE_LOCAL_MATCH atau UNRESOLVED. Jadi check
        # route_type == NEW_TOPIC di sini aman dan eksplisit.
        if pre_decision.route_type == TopicRouteType.NEW_TOPIC:
            return pre_decision

        # Jika local matched, return as-is (tidak perlu global info)
        if pre_decision.local_matched:
            return pre_decision

        # Jika tidak, gabungkan dengan retrieval result
        if retrieval_result is None:
            return pre_decision

        route_type, selected_key_id, global_candidates = (
            self._extract_route_from_retrieval(retrieval_result)
        )

        return TopicRouteResult(
            route_type=route_type,
            selected_topic_key_id=selected_key_id,
            active_topic_score=pre_decision.active_topic_score,
            local_attempted=pre_decision.local_attempted,
            local_matched=False,
            global_search_performed=True,
            reason=f"{pre_decision.reason} | global: {route_type.value}",
            global_candidates=global_candidates,
        )

    # ==========================================
    # LOCAL SCORE COMPUTATION
    # ==========================================

    def _compute_local_score(
        self,
        envelope: InputEnvelope,
        active_key: TopicKey,
        signal,
        clarification_positive_tokens: Optional[List[str]] = None,
        clarification_excluded_tokens: Optional[List[str]] = None,
    ) -> float:
        """
        Hitung skor kecocokan antara input user dan active TopicKey.

        [BATCH P.1] Enhanced dengan accumulated clarification context.
        Positive tokens dari clarification memberikan boost ke score
        jika overlap dengan active topic.

        Formula:
            base = token overlap ratio (|intersection| / |user_tokens|)
            + helper bonus (jika overlap dengan aggregated helper)
            + cooc bonus (jika ada co-occurrence match)
            + continuity bonus (jika continuation intent)
            + clarification boost (jika clarification positive tokens overlap)

        Clamp ke [0.0, 1.0].

        Returns 0.0 jika tidak ada signal / token.

        Parameter `signal` boleh None; method akan extract tokens dari
        envelope langsung jika diperlukan.

        Args:
            envelope: InputEnvelope saat ini.
            active_key: TopicKey aktif untuk di-score.
            signal: Optional SignalProfile (sudah di-extract caller).
            clarification_positive_tokens: [BATCH P.1] Optional list of
                meaningful tokens dari clarification combined_text.
            clarification_excluded_tokens: [BATCH P.1] Optional list of
                excluded tokens dari clarification (untuk filter).

        Returns:
            float in [0.0, 1.0] — local match score.
        """
        if active_key is None:
            return 0.0

        # Extract user tokens (meaningful)
        raw_tokens = re.findall(r'\b\w+\b', envelope.raw_text.lower())
        user_tokens = [
            t for t in raw_tokens if len(t) >= self._signal_cfg.MIN_TOKEN_LENGTH
        ]

        if not user_tokens:
            return 0.0

        user_set = set(user_tokens)

        # Token overlap dengan TopicKey token_profile
        topic_tokens = set(active_key.token_profile.keys()) if active_key.token_profile else set()
        intersection = user_set.intersection(topic_tokens)

        if topic_tokens:
            base_score = len(intersection) / max(len(user_set), 1)
        else:
            base_score = 0.0

        # Bonus: overlap dengan helper description (own atau aggregated)
        helper_bonus = 0.0
        helper_text = (
            (active_key.aggregated_helper_description or "")
            + " "
            + (active_key.helper_description or "")
        ).lower()
        if helper_text.strip():
            helper_tokens = {
                t for t in re.findall(r'\b\w+\b', helper_text)
                if len(t) >= self._signal_cfg.MIN_TOKEN_LENGTH
            }
            if helper_tokens:
                helper_overlap = user_set.intersection(helper_tokens)
                helper_bonus = 0.15 * (len(helper_overlap) / max(len(helper_tokens), 1))

        # Bonus: co-occurrence match
        cooc_bonus = 0.0
        if signal is not None and getattr(signal, "window_pair_strength", None):
            active_cooc = active_key.co_occurrence_profile or {}
            matched_pairs = sum(
                strength
                for pair, strength in signal.window_pair_strength.items()
                if pair in active_cooc
            )
            total_pairs = sum(signal.window_pair_strength.values()) or 1.0
            cooc_bonus = 0.10 * (matched_pairs / total_pairs)

        # Continuity bonus (jika active state sudah stabil)
        continuity_bonus = 0.0
        if signal is not None and getattr(signal, "continuation_intent", False):
            continuity_bonus = 0.05

        # [BATCH P.1] Clarification context bonus
        clarification_bonus = 0.0
        if clarification_positive_tokens:
            # Filter out excluded tokens
            excluded_set = set(t.lower() for t in (clarification_excluded_tokens or []))
            positive_set = {
                t.lower() for t in clarification_positive_tokens
                if t.lower() not in excluded_set
            }

            if positive_set:
                # Overlap dengan topic tokens
                clarification_overlap = positive_set.intersection(topic_tokens)
                if clarification_overlap:
                    # Bonus proportional to overlap ratio, max 0.10
                    ratio = len(clarification_overlap) / max(len(positive_set), 1)
                    clarification_bonus = 0.10 * ratio

        final = base_score + helper_bonus + cooc_bonus + continuity_bonus + clarification_bonus
        return max(0.0, min(1.0, final))

    # ==========================================
    # [BATCH P.1] CLARIFICATION CONTEXT HELPERS
    # ==========================================

    def _extract_clarification_positive_tokens(
        self,
        clarification: ClarificationAccumulation,
    ) -> List[str]:
        """
        Extract meaningful positive tokens dari clarification combined_text.

        Filter:
            - Panjang >= MIN_TOKEN_LENGTH
            - Bukan low-information token
            - Bukan di excluded_tokens (avoid contradiction)

        Args:
            clarification: ClarificationAccumulation dengan combined_text.

        Returns:
            List[str] — meaningful tokens (bisa kosong jika tidak ada evidence).
        """
        combined_text = (clarification.combined_text or "").strip()
        if not combined_text:
            return []

        # Load low-info set sekali untuk efisiensi
        low_info_set = CONFIG.token_quality.LOW_INFORMATION_TOKENS
        min_token_len = self._signal_cfg.MIN_TOKEN_LENGTH

        # Build exclusion set untuk filter
        excluded_set = {
            t.lower() for t in (clarification.excluded_tokens or [])
        }

        # Tokenize combined_text
        raw_tokens = re.findall(r'\b\w+\b', combined_text.lower())
        meaningful_tokens: List[str] = []
        seen: set = set()

        for t in raw_tokens:
            if len(t) < min_token_len:
                continue
            if t in low_info_set:
                continue
            if t in excluded_set:
                continue
            if t in seen:
                continue
            seen.add(t)
            meaningful_tokens.append(t)

        return meaningful_tokens

    # ==========================================
    # GLOBAL ROUTE EXTRACTION
    # ==========================================

    def _get_global_best_score(self, retrieval_result: RetrievalResult) -> float:
        """Ambil final_score dari kandidat global terbaik."""
        if not retrieval_result.candidates:
            return 0.0
        return retrieval_result.candidates[0].final_score

    def _extract_global_candidates(
        self,
        retrieval_result: RetrievalResult,
        limit: int = 3,
    ) -> List[str]:
        """Ambil top-N key_id dari retrieval candidates untuk observability."""
        if not retrieval_result.candidates:
            return []
        return [c.key_id for c in retrieval_result.candidates[:limit]]

    def _extract_route_from_retrieval(
        self,
        retrieval_result: RetrievalResult,
    ) -> Tuple[TopicRouteType, Optional[str], List[str]]:
        """
        Terjemahkan RetrievalResult.decision_type ke TopicRouteType.

        Mapping:
            CLEAR                → GLOBAL_MATCH + selected_key_id
            AMBIGUOUS            → UNRESOLVED (retrieval tidak yakin)
            INSUFFICIENT_EVIDENCE→ UNRESOLVED
            CONTRADICTORY_EVIDENCE → UNRESOLVED
            NO_MATCH             → NEW_TOPIC
            UNRESOLVED_CONTINUATION → UNRESOLVED
            INSUFFICIENT         → UNRESOLVED

        Returns:
            (route_type, selected_key_id, global_candidates)
        """
        decision = retrieval_result.decision_type
        global_candidates = self._extract_global_candidates(retrieval_result)

        if decision == DecisionType.CLEAR:
            return (
                TopicRouteType.GLOBAL_MATCH,
                retrieval_result.selected_key_id,
                global_candidates,
            )

        if decision == DecisionType.NO_MATCH:
            return (
                TopicRouteType.NEW_TOPIC,
                None,
                global_candidates,
            )

        # Semua decision "tidak yakin" → UNRESOLVED
        if decision in (
            DecisionType.AMBIGUOUS,
            DecisionType.INSUFFICIENT,
            DecisionType.INSUFFICIENT_EVIDENCE,
            DecisionType.CONTRADICTORY_EVIDENCE,
            DecisionType.UNRESOLVED_CONTINUATION,
        ):
            return (
                TopicRouteType.UNRESOLVED,
                None,
                global_candidates,
            )

        # Fallback: decision tidak dikenal
        logger.warning(f"TopicRouter: unknown decision_type={decision}, treat as UNRESOLVED")
        return (
            TopicRouteType.UNRESOLVED,
            None,
            global_candidates,
        )
