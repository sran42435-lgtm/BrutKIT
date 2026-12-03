"""
association_engine.py
Cross-Topic & Cross-Fragment Association Analysis (Batch E + K.1 + L.2 + L.5 + L.7 + N + O.4).

Tanggung jawab:
    Setelah fragment memiliki STRUCTURAL home (ownership + hierarchy),
    engine ini menentukan dengan APA SAJA fragment tersebut BERHUBUNGAN:
        - TopicKey lain (selain primary ownership)
        - Fragment spesifik lain (cross-topic atau cross-branch)
        - Sumber dominan (PRIMARY vs SECONDARY)

Prinsip kunci (dari dokumentasi):
    Ownership   = topic_key_id (single, structural)
    Hierarchy   = parent_fragment_id + depth (single path)
    Association = MANY targets (cross-topic & cross-fragment)
    Dominance   = PRIMARY / SECONDARY source ranking

Anti-false-association:
    1. MIN_ASSOCIATION_TOKEN_OVERLAP = 0.20 (floor token overlap)
    2. MIN_ASSOCIATION_EVIDENCE_FAMILIES = 2 (multi-family requirement)
    3. Threshold berbeda per target type
    4. Clue processing (POSITIVE/NEGATIVE/EXCLUSION) adjust skor
    5. Dominance margin (DOMINANT_SOURCE_MARGIN = 0.15)

[BATCH K.1] METADATA HINT RESOLUTION
Phase 0 di analyze() mengubah LLM metadata hints menjadi synthetic POSITIVE clues.

[BATCH L.2 + L.5] LIMA SUMBER DOMINANCE
_rank_dominant_sources() membandingkan 5 kelompok sumber:
    1. Primary structural TopicKey
    2. Structural parent fragment
    3. Composite sources
    4. Topic association targets
    5. Fragment association targets

Deduplication by (source_id, source_type), merge rule MAX (bukan SUM).

[BATCH L.7] TRUE CROSS-FORMULA CALIBRATION
Pipeline kalibrasi:
    RAW SCORE (per jalur, formula & basis input berbeda)
        ↓ SOURCE-SPECIFIC CALIBRATION
    CALIBRATED SCORE (basis kontribusi diperhitungkan)
        ↓ MERGE (MAX calibrated, preserve traces)
        ↓ FAMILY DIVERSITY: 0→0.80 | 1→0.90 | 2→1.00 | 3+→1.05
        ↓ INDEPENDENCE (berbasis bukti aktual)
    NORMALIZED SCORE → DOMINANCE RANKING

[L.7 AUDIT KEDUA] EMPAT PERBAIKAN

ITEM 2 — INDEPENDENCE CHECK MEMBACA BUKTI AKTUAL
    Sebelumnya menghitung keunikan FAMILY:
        family_channel_count[fam] += 1
        unique = jumlah family dengan count == 1

    Masalah: dua jalur dengan family sama belum tentu memakai bukti sama.
        Parent    : token=modal,      identity=perencanaan
        Composite : token=penjualan,  helper=operasional
    Keduanya LEXICAL + CONTEXTUAL, tetapi instrumen pengukurannya berbeda.
    Fungsi lama tidak membaca evidence_support sama sekali.

    Sekarang unit independensi adalah EVIDENCE NAME (kunci evidence_support),
    dikelompokkan per family:
        - evidence name yang dilaporkan TEPAT SATU jalur → bukti unik
        - evidence name yang dilaporkan >1 jalur → bukti shared
        independence_ratio = unique_evidence / total_evidence

    Memakai trace["support"] DAN trace["families"], bukan families saja.

    Konsekuensi yang disengaja: parent {token,identity} vs composite
    {token,helper} vs association {token,identity} menghasilkan
    token(3) shared, identity(2) shared, helper(1) unik → ratio 1/3.
    Bukan 0 seperti perhitungan family-level sebelumnya. Instrumen
    CONTEXTUAL yang berbeda memang bukti yang berbeda.

ITEM 3 — ASSOCIATION MENYERAHKAN SUPPORT AKTUAL
    Sebelumnya dominance mengisi proxy:
        support = {name: target.score for name in target.evidence}
    Semua evidence mendapat skor akhir yang sudah tercampur bonus, clue
    adjustment, dan exclusion penalty.

    Sekarang _score_topic_association dan _score_fragment_association
    mengisi AssociationTarget.evidence_support dengan nilai per-evidence
    yang lolos threshold:
        {"token": token_ratio, "helper": helper_ratio,
         "co_occurrence": cooc_score, "metadata_hint": clue_strength}

    Dominance membaca field itu. Proxy hanya fallback bila field kosong.

ITEM 4 — CONFIDENCE HANYA DARI SUPPORT AKTUAL
    Definisi tetap: rata-rata support evidence yang lolos threshold.
    Karena semua jalur kini mengirim nilai aktual, rata-rata tidak lagi
    tercemar proxy skor akhir.

ITEM 5 — KESETARAAN BASIS KONTRIBUSI (aturan koreksi)
    Masalah: composite mengukur overlap terhadap resp_tokens (jawaban AI),
    primary/parent terhadap signal_tokens (identitas fragment). Keduanya
    rasio overlap tetapi MENGUKUR HAL BERBEDA.

    Penyelesaian — ATURAN KOREKSI BASIS, tanpa koefisien baru:

        Bila sumber composite JUGA overlap dengan identitas fragment
        (basis identitas tersedia dan non-zero), pakai pengukuran itu:
        instrumen menjadi SAMA dengan primary/parent.

        Bila tidak ada koreksi identitas, pertahankan pengukuran basis
        resp-nya sendiri (base_overlap_score dari analyzer).

    Kenapa bukan replace total:
        Mengganti composite dengan basis identitas secara mutlak akan
        men-nol-kan sumber yang berkontribusi nyata pada jawaban tetapi
        tidak overlap dengan identitas fragment baru. Itu menghapus
        capability yang dokumentasi minta dipertahankan:
        "Composite source dapat menjadi PRIMARY."

        Aturan koreksi memperhitungkan perbedaan basis TANPA menghapus
        kontribusi nyata: bila kedua basis tersedia, keduanya mengukur
        sumber yang sama dan basis identitas dipakai karena sebanding
        dengan kanal lain.

    Basis asli composite TETAP dipertahankan untuk audit:
        - raw_score = contribution_score analyzer (resp basis + bonus)
        - trace.evidence_support = nilai per-evidence resp basis

    Fallback berurutan bila basis identitas tidak tersedia:
        1. base_overlap_score analyzer (resp basis, tanpa bonus)
        2. strip CROSS_TOPIC_CONTRIBUTION_BONUS dari contribution_score

EVIDENCE CONFIDENCE
    Rata-rata nilai support dari evidence yang lolos threshold validasi.
    Mengukur KUALITAS BUKTI, bukan besaran kontribusi. TIDAK dipengaruhi
    diversity factor atau independence bonus.

[BATCH N] METADATA HINT TARGET BINDING
Clue memiliki resolved_target_id dan resolved_target_type.

[BATCH O.4] NEGATION SCOPE LIFECYCLE
ACTIVE (penuh) / RESOLVED (0.5×) / EXPIRED (skip).

Kontrak:
    - Stateless: tidak memegang storage, tidak mengubah state.
    - analyze() returns AssociationAnalysis (immutable result).
    - Persistence adalah tanggung jawab caller.
"""

import logging
import re
from typing import Optional, List, Dict, Set, Tuple

from config import CONFIG
from models import (
    FragmentMetadata,
    TopicKey,
    ResponseMetadata,
    AssociationClue,
    AssociationTarget,
    AssociationAnalysis,
    DominantAssociation,
    SourceContributionTrace,
    CompositeSourceAnalysis,
    GraphNodeType,
    ClueType,
    AssociationRole,
    RelationshipType,
    EvidenceFamily,
)
from fragment_identity import FragmentIdentity


logger = logging.getLogger(__name__)


class AssociationEngine:
    """
    Analyzer untuk cross-topic & cross-fragment associations.

    Dependency:
        - Tidak ada (pure analysis function).
        - Caller injects data: TopicKeys, fragments, identity, clues.

    Kontrak:
        - Method analyze() adalah PURE function.
        - Tidak mengubah state, tidak menulis ke storage.
        - Returns AssociationAnalysis dengan semua field observability terisi.
    """

    def __init__(self):
        self._cfg = CONFIG.association
        self._signal_cfg = CONFIG.signal
        self._evidence_cfg = CONFIG.evidence
        self._composite_cfg = CONFIG.composite

    # ==========================================
    # ENTRY POINT
    # ==========================================

    def analyze(
        self,
        new_fragment_identity: Optional[FragmentIdentity],
        primary_topic_key_id: Optional[str],
        new_fragment_id: Optional[str],
        all_topic_keys: List[TopicKey],
        candidate_fragments: List[FragmentMetadata],
        clues: Optional[List[AssociationClue]] = None,
        composite_analysis: Optional[CompositeSourceAnalysis] = None,
        response_metadata: Optional[ResponseMetadata] = None,
        parent_fragment_id: Optional[str] = None,
    ) -> AssociationAnalysis:
        """
        Analisis asosiasi lengkap untuk fragment baru.

        Args:
            new_fragment_identity: identitas fragment (fragment_key, helper, tokens).
            primary_topic_key_id: structural owner (dikecualikan dari associations).
            new_fragment_id: ID fragment baru (dikecualikan untuk mencegah self-association).
            all_topic_keys: semua TopicKey aktif.
            candidate_fragments: fragment kandidat untuk cross-fragment association.
            clues: daftar AssociationClue (dari LLM metadata + signal profile).
            composite_analysis: output CompositeMemoryAnalyzer (Batch 5).
            response_metadata: metadata LLM tervalidasi (opsional, tambahan clue).
            parent_fragment_id: structural parent dari hierarchy placement.

        Returns:
            AssociationAnalysis lengkap dengan topic/fragment associations,
            dominant sources, dan audit trail clue usage.
        """
        clues = list(clues) if clues else []
        result = AssociationAnalysis()

        # Guard: tidak ada identity → tidak bisa associate
        if new_fragment_identity is None or not new_fragment_identity.meaningful_tokens:
            result.reason = "no meaningful fragment identity"
            return result

        # ==========================================
        # PHASE 0: METADATA HINT RESOLUTION (Batch K.1 + N)
        # ==========================================
        hints_resolved_count = 0
        if response_metadata is not None:
            hint_clues = self._resolve_metadata_hints_to_clues(
                response_metadata=response_metadata,
                all_topic_keys=all_topic_keys,
                candidate_fragments=candidate_fragments,
            )
            hints_resolved_count = len(hint_clues)
            if hint_clues:
                clues = hint_clues + clues

        # Ekstrak token pool dari identity (primary evidence)
        signal_tokens = set(new_fragment_identity.meaningful_tokens)

        # Build exclusion set dari EXCLUSION clues (untuk short-circuit)
        # [BATCH O.4] Skip clues dengan scope_status == "EXPIRED"
        exclusion_tokens: Set[str] = set()
        exclusion_target_ids: Set[str] = set()
        for clue in clues:
            if clue.clue_type == ClueType.EXCLUSION:
                if clue.scope_status == "EXPIRED":
                    continue
                exclusion_tokens.update(clue.tokens or [])
                exclusion_target_ids.update(clue.rejected_target_ids or [])

        # ==========================================
        # PHASE 1: TOPIC ASSOCIATIONS
        # ==========================================
        topic_targets: List[AssociationTarget] = []
        topic_positive_clues: List[AssociationClue] = []
        topic_negative_clues: List[AssociationClue] = []

        for key in all_topic_keys:
            if primary_topic_key_id and key.key_id == primary_topic_key_id:
                continue

            if key.key_id in exclusion_target_ids:
                result.rejected_targets.append(key.key_id)
                continue

            target, pos_used, neg_used = self._score_topic_association(
                key=key,
                signal_tokens=signal_tokens,
                clues=clues,
                exclusion_tokens=exclusion_tokens,
                primary_topic_key_id=primary_topic_key_id,
            )

            if target is not None:
                topic_targets.append(target)
                topic_positive_clues.extend(pos_used)
                topic_negative_clues.extend(neg_used)

        topic_targets.sort(key=lambda t: t.score, reverse=True)
        topic_targets = topic_targets[: self._cfg.MAX_TOPIC_ASSOCIATIONS]

        # ==========================================
        # PHASE 2: FRAGMENT ASSOCIATIONS
        # ==========================================
        fragment_targets: List[AssociationTarget] = []
        frag_positive_clues: List[AssociationClue] = []
        frag_negative_clues: List[AssociationClue] = []

        for frag in candidate_fragments:
            if new_fragment_id and frag.fragment_id == new_fragment_id:
                continue

            if frag.fragment_id in exclusion_target_ids:
                result.rejected_targets.append(frag.fragment_id)
                continue

            target, pos_used, neg_used = self._score_fragment_association(
                frag=frag,
                signal_tokens=signal_tokens,
                clues=clues,
                exclusion_tokens=exclusion_tokens,
                primary_topic_key_id=primary_topic_key_id,
            )

            if target is not None:
                fragment_targets.append(target)
                frag_positive_clues.extend(pos_used)
                frag_negative_clues.extend(neg_used)

        fragment_targets.sort(key=lambda t: t.score, reverse=True)
        fragment_targets = fragment_targets[: self._cfg.MAX_FRAGMENT_ASSOCIATIONS]

        # ==========================================
        # PHASE 3: DOMINANCE RANKING (L.7 AUDIT)
        # ==========================================
        dominant_sources = self._rank_dominant_sources(
            topic_targets=topic_targets,
            fragment_targets=fragment_targets,
            all_topic_keys=all_topic_keys,
            candidate_fragments=candidate_fragments,
            primary_topic_key_id=primary_topic_key_id,
            composite_analysis=composite_analysis,
            signal_tokens=signal_tokens,
            parent_fragment_id=parent_fragment_id,
            # [N.2.2] Primary metadata evidence masuk ke dominance
            metadata_clues=clues,
        )

        # ==========================================
        # PHASE 4: AGGREGATE
        # ==========================================
        exclusions_applied: List[AssociationClue] = [
            c for c in clues
            if c.clue_type == ClueType.EXCLUSION and c.scope_status != "EXPIRED"
        ]

        all_positive = self._dedupe_clues(topic_positive_clues + frag_positive_clues)
        all_negative = self._dedupe_clues(topic_negative_clues + frag_negative_clues)

        is_cross_context = (
            any(t.is_cross_topic for t in topic_targets)
            or any(t.is_cross_topic for t in fragment_targets)
        )

        if composite_analysis and composite_analysis.is_composite:
            is_cross_context = True

        result = AssociationAnalysis(
            topic_associations=topic_targets,
            fragment_associations=fragment_targets,
            dominant_sources=dominant_sources,
            is_cross_context=is_cross_context,
            positive_clues_used=all_positive,
            negative_clues_used=all_negative,
            exclusions_applied=exclusions_applied,
            rejected_targets=result.rejected_targets,
            reason=(
                f"topic_associations={len(topic_targets)}, "
                f"fragment_associations={len(fragment_targets)}, "
                f"dominant_sources={len(dominant_sources)}, "
                f"cross_context={is_cross_context}, "
                f"metadata_hints_resolved={hints_resolved_count}"
            ),
        )

        return result

    # ==========================================
    # [BATCH K.1 + N] METADATA HINT RESOLUTION
    # ==========================================

    def _resolve_metadata_hints_to_clues(
        self,
        response_metadata: ResponseMetadata,
        all_topic_keys: List[TopicKey],
        candidate_fragments: List[FragmentMetadata],
    ) -> List[AssociationClue]:
        """
        Convert metadata hints ke synthetic POSITIVE clues dengan target binding.
        """
        if response_metadata is None:
            return []

        clues: List[AssociationClue] = []

        # [N.2.1] Semantic candidates: objek lengkap per target, bukan hanya
        # lookup nama. Resolver mengevaluasi title/key, helper, aggregated
        # helper, dan token_profile — sesuai dokumentasi N.2.1.
        topic_candidates: List[Dict] = [
            {
                "id": k.key_id,
                "type": GraphNodeType.TOPIC_KEY,
                "title_or_key": k.title or "",
                "helper": k.helper_description or "",
                "aggregated": k.aggregated_helper_description or "",
                "token_profile": set(k.token_profile.keys()) if k.token_profile else set(),
            }
            for k in all_topic_keys
        ]
        frag_candidates: List[Dict] = [
            {
                "id": f.fragment_id,
                "type": GraphNodeType.FRAGMENT,
                "title_or_key": f.fragment_key or "",
                "helper": f.fragment_helper_description or "",
                "aggregated": f.aggregated_helper_description or "",
                "token_profile": set(f.token_profile.keys()) if f.token_profile else set(),
            }
            for f in candidate_fragments
        ]
        # Resolve primary_topic_hint
        primary_hint = (response_metadata.primary_topic_hint or "").strip()
        if primary_hint:
            resolved_id, status, _conf, _method = self._resolve_hint_semantic(
                hint=primary_hint,
                candidates=topic_candidates,
            )
            # [N.2.1] Hanya RESOLVED yang menghasilkan clue.
            # AMBIGUOUS / UNRESOLVED tidak boleh membuat binding spekulatif.
            if status == "RESOLVED" and resolved_id is not None:
                clue_tokens = self._tokenize(primary_hint)
                if clue_tokens:
                    clues.append(AssociationClue(
                        clue_type=ClueType.POSITIVE,
                        tokens=list(clue_tokens),
                        source="metadata_hint:primary",
                        strength=0.9,
                        resolved_target_id=resolved_id,
                        resolved_target_type=GraphNodeType.TOPIC_KEY,
                    ))

        # Resolve related_topic_hints
        for hint in (response_metadata.related_topic_hints or []):
            resolved_id, status, _conf, _method = self._resolve_hint_semantic(
                hint=hint,
                candidates=topic_candidates,
            )
            if status != "RESOLVED" or resolved_id is None:
                continue

            clue_tokens = self._tokenize(hint)
            if not clue_tokens:
                continue
            clues.append(AssociationClue(
                clue_type=ClueType.POSITIVE,
                tokens=list(clue_tokens),
                source="metadata_hint:topic",
                strength=0.9,
                resolved_target_id=resolved_id,
                resolved_target_type=GraphNodeType.TOPIC_KEY,
            ))

        # Resolve related_fragment_hints
        for hint in (response_metadata.related_fragment_hints or []):
            resolved_id, status, _conf, _method = self._resolve_hint_semantic(
                hint=hint,
                candidates=frag_candidates,
            )
            if status != "RESOLVED" or resolved_id is None:
                continue

            clue_tokens = self._tokenize(hint)
            if not clue_tokens:
                continue
            clues.append(AssociationClue(
                clue_type=ClueType.POSITIVE,
                tokens=list(clue_tokens),
                source="metadata_hint:fragment",
                strength=0.85,
                resolved_target_id=resolved_id,
                resolved_target_type=GraphNodeType.FRAGMENT,
            ))

        return clues

# ==========================================
    # [N.2.1] SEMANTIC HINT RESOLUTION
    # ==========================================

    def _hint_similarity(
        self,
        hint_tokens: Set[str],
        target_tokens: Set[str],
    ) -> float:
        """
        [N.2.1] Rasio token hint yang tercakup oleh target.
        Konsisten dengan partial matching lama: overlap / len(hint_tokens).
        """
        if not hint_tokens or not target_tokens:
            return 0.0
        overlap = hint_tokens.intersection(target_tokens)
        return len(overlap) / len(hint_tokens)

    def _score_hint_candidate(
        self,
        hint_tokens: Set[str],
        candidate: Dict,
    ) -> float:
        """
        [N.2.1] Confidence semantic satu kandidat dari 4 kelompok evidence:
            title/key, token_profile, helper, aggregated helper.
        Bobot dari CONFIG (total 1.00), bukan satu threshold universal.
        """
        cfg = self._cfg
        title_sim = self._hint_similarity(
            hint_tokens, set(self._tokenize(candidate.get("title_or_key", "")))
        )
        token_sim = self._hint_similarity(
            hint_tokens, candidate.get("token_profile", set())
        )
        helper_sim = self._hint_similarity(
            hint_tokens, set(self._tokenize(candidate.get("helper", "")))
        )
        agg_sim = self._hint_similarity(
            hint_tokens, set(self._tokenize(candidate.get("aggregated", "")))
        )

        # [N.2.1] Confidence = rata-rata terbobot HANYA atas evidence yang
        # benar-benar hadir (similarity > 0).
        #
        # Weighted-sum dengan total bobot tetap 1.00 mendilusi kandidat
        # yang tidak memiliki helper/aggregated: partial title+token overlap
        # yang kuat (2/3) hanya menghasilkan 0.40 dan gagal MIN_MATCH.
        #
        # Dengan normalisasi terhadap bobot evidence yang hadir:
        #   - target tanpa helper tetap bisa resolve lewat identitas kuat
        #   - helper/aggregated yang cocok tetap memperkuat (N2-05/N2-06)
        # Keputusan RESOLVED/AMBIGUOUS/UNRESOLVED tetap diambil di
        # _resolve_hint_semantic memakai confidence + margin, bukan di sini.
        present: List[Tuple[float, float]] = []
        if title_sim > 0.0:
            present.append((cfg.HINT_TITLE_WEIGHT, title_sim))
        if token_sim > 0.0:
            present.append((cfg.HINT_TOKEN_WEIGHT, token_sim))
        if helper_sim > 0.0:
            present.append((cfg.HINT_HELPER_WEIGHT, helper_sim))
        if agg_sim > 0.0:
            present.append((cfg.HINT_AGGREGATED_WEIGHT, agg_sim))

        if not present:
            return 0.0

        total_weight = sum(w for w, _ in present)
        return sum(w * s for w, s in present) / total_weight

    def _resolve_hint_semantic(
        self,
        hint: str,
        candidates: List[Dict],
    ) -> Tuple[Optional[str], str, float, str]:
        """
        [N.2.1] Semantic hint resolution dengan ambiguity handling.

        Returns: (resolved_id, status, confidence, match_method)
            status: "RESOLVED" / "AMBIGUOUS" / "UNRESOLVED"

        Alur:
            1. Exact ID       → RESOLVED (conf 1.0, method exact_id)
            2. Exact title/key → RESOLVED (conf 1.0, method exact_title)
            3. Semantic scoring semua kandidat (4 evidence, bobot CONFIG)
               - best < HINT_SEMANTIC_MIN_MATCH → UNRESOLVED
               - ada kandidat kedua dan (best-second) < AMBIGUITY_MARGIN
                 → AMBIGUOUS (jangan memilih secara paksa)
               - else → RESOLVED (method semantic)

        AMBIGUOUS dan UNRESOLVED TIDAK menghasilkan binding.
        """
        if not hint:
            return None, "UNRESOLVED", 0.0, ""
        hint_stripped = hint.strip()
        if not hint_stripped or not candidates:
            return None, "UNRESOLVED", 0.0, ""

        # 1. Exact ID
        for cand in candidates:
            if cand["id"] == hint_stripped:
                return cand["id"], "RESOLVED", 1.0, "exact_id"

        # 2. Exact title/key (case-insensitive)
        hint_lower = hint_stripped.lower()
        for cand in candidates:
            title = (cand.get("title_or_key") or "").lower().strip()
            if title and title == hint_lower:
                return cand["id"], "RESOLVED", 1.0, "exact_title"

        # 3. Semantic scoring
        hint_tokens = set(self._tokenize(hint_stripped))
        if not hint_tokens:
            return None, "UNRESOLVED", 0.0, ""

        scored: List[Tuple[float, str]] = []
        for cand in candidates:
            conf = self._score_hint_candidate(hint_tokens, cand)
            scored.append((conf, cand["id"]))

        scored.sort(key=lambda item: item[0], reverse=True)

        best_conf, best_id = scored[0]
        second_conf = scored[1][0] if len(scored) > 1 else 0.0

        min_match = self._cfg.HINT_SEMANTIC_MIN_MATCH
        amb_margin = self._cfg.HINT_SEMANTIC_AMBIGUITY_MARGIN

        if best_conf < min_match:
            return None, "UNRESOLVED", best_conf, "semantic"

        # Ambiguity hanya jika ada kandidat kedua yang mendekati
        if len(scored) > 1 and (best_conf - second_conf) < amb_margin:
            return None, "AMBIGUOUS", best_conf, "semantic"

        return best_id, "RESOLVED", best_conf, "semantic"

    def _match_hint_to_target(
        self,
        hint: str,
        by_id: Dict,
        by_title_or_key: Dict[str, str],
    ) -> Optional[str]:
        """Match satu hint ke target ID."""
        if not hint:
            return None

        hint_stripped = hint.strip()

        if hint_stripped in by_id:
            return hint_stripped

        hint_lower = hint_stripped.lower()
        if hint_lower in by_title_or_key:
            return by_title_or_key[hint_lower]

        hint_tokens = set(self._tokenize(hint_stripped))
        if not hint_tokens:
            return None

        best_match: Optional[str] = None
        best_ratio = 0.0

        for title_lower, target_id in by_title_or_key.items():
            title_tokens = set(self._tokenize(title_lower))
            if not title_tokens:
                continue
            overlap = hint_tokens.intersection(title_tokens)
            ratio = len(overlap) / max(len(hint_tokens), 1)
            if ratio > best_ratio and ratio >= 0.5:
                best_ratio = ratio
                best_match = target_id

        return best_match

    # ==========================================
    # TOPIC ASSOCIATION SCORING
    # ==========================================

    def _score_topic_association(
        self,
        key: TopicKey,
        signal_tokens: Set[str],
        clues: List[AssociationClue],
        exclusion_tokens: Set[str],
        primary_topic_key_id: Optional[str],
    ) -> Tuple[Optional[AssociationTarget], List[AssociationClue], List[AssociationClue]]:
        """
        Score satu TopicKey sebagai candidate association target.

        [L.7 AUDIT KEDUA ITEM 3] Mengisi evidence_support dengan nilai
        AKTUAL per evidence yang lolos threshold, bukan skor akhir.
        """
        key_tokens = set(key.token_profile.keys()) if key.token_profile else set()
        if not key_tokens:
            return None, [], []

        overlap = signal_tokens.intersection(key_tokens)
        token_ratio = len(overlap) / len(key_tokens) if key_tokens else 0.0

        if token_ratio < self._cfg.MIN_ASSOCIATION_TOKEN_OVERLAP:
            return None, [], []

        evidence_names: List[str] = ["token"]
        families: Set[EvidenceFamily] = {EvidenceFamily.LEXICAL}
        # [ITEM 3] Support aktual per evidence — hanya yang lolos threshold
        evidence_support: Dict[str, float] = {"token": token_ratio}

        helper_text = (
            (key.aggregated_helper_description or "")
            + " "
            + (key.helper_description or "")
        ).strip()
        helper_tokens = self._tokenize(helper_text)
        helper_ratio = 0.0
        if helper_tokens:
            helper_ratio = (
                len(signal_tokens.intersection(helper_tokens)) / len(helper_tokens)
            )
            if helper_ratio >= self._cfg.MIN_ASSOCIATION_TOKEN_OVERLAP:
                evidence_names.append("helper")
                families.add(EvidenceFamily.CONTEXTUAL)
                evidence_support["helper"] = helper_ratio

        cooc_profile = key.co_occurrence_profile or {}
        cooc_score = 0.0
        if cooc_profile:
            total_w = sum(cooc_profile.values())
            matched_w = sum(cooc_profile.get(t, 0) for t in signal_tokens)
            if total_w > 0:
                cooc_score = matched_w / total_w
                if cooc_score >= self._evidence_cfg.EVIDENCE_SUPPORT_THRESHOLD:
                    if "co_occurrence" not in evidence_names:
                        evidence_names.append("co_occurrence")
                    evidence_support["co_occurrence"] = cooc_score

        if len(families) < self._cfg.MIN_ASSOCIATION_EVIDENCE_FAMILIES:
            return None, [], []

        base_score = max(token_ratio, helper_ratio, cooc_score)

        is_cross = primary_topic_key_id is not None and key.key_id != primary_topic_key_id

        if is_cross:
            base_score = min(1.0, base_score + self._cfg.POSITIVE_CLUE_BONUS * 0.5)

        adjusted_score, pos_used, neg_used = self._apply_clues(
            base_score=base_score,
            target_id=key.key_id,
            target_type=GraphNodeType.TOPIC_KEY,
            target_tokens=key_tokens,
            target_helper_tokens=helper_tokens,
            clues=clues,
        )

        if exclusion_tokens and exclusion_tokens.intersection(key_tokens):
            adjusted_score = max(0.0, adjusted_score - self._cfg.EXCLUSION_PENALTY)

        threshold = (
            self._cfg.CROSS_TOPIC_ASSOCIATION_THRESHOLD
            if is_cross
            else self._cfg.TOPIC_ASSOCIATION_THRESHOLD
        )

        if adjusted_score < threshold:
            return None, [], []

        relationship_type = (
            RelationshipType.RELATED_TO
            if is_cross
            else RelationshipType.REFERENCES
        )

        metadata_hint_used = any(
            c.source.startswith("metadata_hint") for c in pos_used
        )
        if metadata_hint_used and "metadata_hint" not in evidence_names:
            evidence_names.append("metadata_hint")

        # [ITEM 3] Support metadata_hint = strength clue aktual yang terpakai,
        # bukan skor akhir target. Ini nilai bukti yang sebenarnya.
        if metadata_hint_used:
            hint_strengths = [
                c.strength for c in pos_used
                if c.source.startswith("metadata_hint") and c.strength > 0.0
            ]
            if hint_strengths:
                evidence_support["metadata_hint"] = max(hint_strengths)

        target = AssociationTarget(
            target_id=key.key_id,
            target_type=GraphNodeType.TOPIC_KEY,
            score=adjusted_score,
            relationship_type=relationship_type,
            evidence=evidence_names,
            is_cross_topic=is_cross,
            primary_clue=pos_used[0] if pos_used else None,
            evidence_support=evidence_support,
        )

        return target, pos_used, neg_used

    # ==========================================
    # FRAGMENT ASSOCIATION SCORING
    # ==========================================

    def _score_fragment_association(
        self,
        frag: FragmentMetadata,
        signal_tokens: Set[str],
        clues: List[AssociationClue],
        exclusion_tokens: Set[str],
        primary_topic_key_id: Optional[str],
    ) -> Tuple[Optional[AssociationTarget], List[AssociationClue], List[AssociationClue]]:
        """
        Score satu FragmentMetadata sebagai candidate association target.

        [L.7 AUDIT KEDUA ITEM 3] Mengisi evidence_support dengan nilai
        AKTUAL per evidence yang lolos threshold, bukan skor akhir.
        """
        frag_tokens = set(frag.token_profile.keys()) if frag.token_profile else set()

        token_ratio = 0.0
        if frag_tokens:
            overlap = signal_tokens.intersection(frag_tokens)
            token_ratio = len(overlap) / len(frag_tokens)

        identity_text = " ".join(
            t for t in (
                frag.fragment_key,
                frag.fragment_helper_description,
                frag.aggregated_helper_description,
            ) if t
        )
        identity_tokens = self._tokenize(identity_text)
        identity_ratio = 0.0
        if identity_tokens:
            identity_ratio = (
                len(signal_tokens.intersection(identity_tokens)) / len(identity_tokens)
            )

        if (token_ratio < self._cfg.MIN_ASSOCIATION_TOKEN_OVERLAP
                and identity_ratio < self._cfg.MIN_ASSOCIATION_TOKEN_OVERLAP):
            return None, [], []

        evidence_names: List[str] = []
        families: Set[EvidenceFamily] = set()
        # [ITEM 3] Support aktual per evidence
        evidence_support: Dict[str, float] = {}

        if token_ratio >= self._cfg.MIN_ASSOCIATION_TOKEN_OVERLAP:
            evidence_names.append("token")
            families.add(EvidenceFamily.LEXICAL)
            evidence_support["token"] = token_ratio

        if identity_ratio >= self._cfg.MIN_ASSOCIATION_TOKEN_OVERLAP:
            if "identity" not in evidence_names:
                evidence_names.append("identity")
            families.add(EvidenceFamily.CONTEXTUAL)
            evidence_support["identity"] = identity_ratio

        cooc_profile = frag.co_occurrence_profile or {}
        cooc_score = 0.0
        if cooc_profile:
            total_w = sum(cooc_profile.values())
            matched_w = sum(cooc_profile.get(t, 0) for t in signal_tokens)
            if total_w > 0:
                cooc_score = matched_w / total_w
                if cooc_score >= self._evidence_cfg.EVIDENCE_SUPPORT_THRESHOLD:
                    evidence_names.append("co_occurrence")
                    families.add(EvidenceFamily.LEXICAL)
                    evidence_support["co_occurrence"] = cooc_score

        if len(families) < self._cfg.MIN_ASSOCIATION_EVIDENCE_FAMILIES:
            return None, [], []

        base_score = max(token_ratio, identity_ratio, cooc_score)

        is_cross = (
            primary_topic_key_id is not None
            and frag.topic_key_id != primary_topic_key_id
        )

        if is_cross:
            base_score = min(1.0, base_score + self._cfg.POSITIVE_CLUE_BONUS * 0.5)

        all_frag_tokens = frag_tokens.union(identity_tokens)
        adjusted_score, pos_used, neg_used = self._apply_clues(
            base_score=base_score,
            target_id=frag.fragment_id,
            target_type=GraphNodeType.FRAGMENT,
            target_tokens=all_frag_tokens,
            target_helper_tokens=identity_tokens,
            clues=clues,
        )

        if exclusion_tokens and exclusion_tokens.intersection(all_frag_tokens):
            adjusted_score = max(0.0, adjusted_score - self._cfg.EXCLUSION_PENALTY)

        threshold = (
            self._cfg.CROSS_TOPIC_ASSOCIATION_THRESHOLD
            if is_cross
            else self._cfg.FRAGMENT_ASSOCIATION_THRESHOLD
        )

        if adjusted_score < threshold:
            return None, [], []

        relationship_type = (
            RelationshipType.REFERENCES if is_cross else RelationshipType.RELATED_TO
        )

        metadata_hint_used = any(
            c.source.startswith("metadata_hint") for c in pos_used
        )
        if metadata_hint_used and "metadata_hint" not in evidence_names:
            evidence_names.append("metadata_hint")

        # [ITEM 3] Support metadata_hint = strength clue aktual
        if metadata_hint_used:
            hint_strengths = [
                c.strength for c in pos_used
                if c.source.startswith("metadata_hint") and c.strength > 0.0
            ]
            if hint_strengths:
                evidence_support["metadata_hint"] = max(hint_strengths)

        target = AssociationTarget(
            target_id=frag.fragment_id,
            target_type=GraphNodeType.FRAGMENT,
            score=adjusted_score,
            relationship_type=relationship_type,
            evidence=evidence_names,
            is_cross_topic=is_cross,
            primary_clue=pos_used[0] if pos_used else None,
            evidence_support=evidence_support,
        )

        return target, pos_used, neg_used

    # ==========================================
    # CLUE APPLICATION (BATCH N + N.2.3 ENHANCED)
    # ==========================================

    def _binding_matches(
        self,
        clue: AssociationClue,
        target_id: str,
        target_type: GraphNodeType,
    ) -> bool:
        """
        [N.2.3] Validasi binding ketat pasangan (ID, type).

        Matriks validasi:
            id sama + type sama       → True  (match)
            id sama + type berbeda    → False (reject)
            id berbeda + type sama    → False (reject)
            id sama + type None       → False (tidak valid binding)
            resolved_target_id None   → False (unbound, jalur token matching)

        Clue dengan resolved_target_id None TIDAK dihitung sebagai binding;
        ia tetap diproses lewat token matching (backward compat).
        """
        if clue.resolved_target_id is None:
            return False
        if clue.resolved_target_id != target_id:
            return False
        if clue.resolved_target_type is None:
            return False
        return clue.resolved_target_type == target_type

    def _apply_clues(
        self,
        base_score: float,
        target_id: str,
        target_type: GraphNodeType,
        target_tokens: Set[str],
        target_helper_tokens: Set[str],
        clues: List[AssociationClue],
    ) -> Tuple[float, List[AssociationClue], List[AssociationClue]]:
        """
        Apply POSITIVE/NEGATIVE clues ke base score.

        [N.2.3] target_type wajib: binding hanya berlaku bila pasangan
        (resolved_target_id, resolved_target_type) cocok dengan kandidat.
        """
        score = base_score
        pos_used: List[AssociationClue] = []
        neg_used: List[AssociationClue] = []

        all_target_tokens = target_tokens.union(target_helper_tokens)
        # [N.2.3] Early return hanya dicegah oleh binding yang VALID
        # (id + type cocok). Clue dengan id sama tetapi type berbeda
        # TIDAK menahan early return.
        if not all_target_tokens and not any(
            self._binding_matches(c, target_id, target_type) for c in clues
        ):
            return score, pos_used, neg_used

        for clue in clues:
            if clue.clue_type == ClueType.EXCLUSION:
                continue

            if clue.scope_status == "EXPIRED":
                continue

            scope_strength_multiplier = 1.0
            if clue.scope_status == "RESOLVED":
                scope_strength_multiplier = 0.5

            if clue.rejected_target_ids and target_id in clue.rejected_target_ids:
                penalty = self._cfg.EXCLUSION_PENALTY * scope_strength_multiplier
                score = max(0.0, score - penalty)
                neg_used.append(clue)
                continue

            if clue.resolved_target_id is not None:
                # [N.2.3] Binding ketat: (id, type) harus cocok.
                # id sama + type berbeda/None → REJECTED, lanjut ke clue
                # berikutnya tanpa bonus.
                if self._binding_matches(clue, target_id, target_type):
                    strength = clue.strength if clue.strength > 0 else 0.9
                    strength = strength * scope_strength_multiplier
                    bound_bonus = self._cfg.POSITIVE_CLUE_BONUS * strength * 1.5
                    bound_bonus = min(bound_bonus, 0.15)

                    if clue.clue_type == ClueType.POSITIVE:
                        score = min(1.0, score + bound_bonus)
                        pos_used.append(clue)
                    elif clue.clue_type == ClueType.NEGATIVE:
                        score = max(0.0, score - bound_bonus)
                        neg_used.append(clue)
                continue

            clue_tokens = set(clue.tokens or [])
            if not clue_tokens:
                continue
            overlap = clue_tokens.intersection(all_target_tokens)
            if not overlap:
                continue

            strength = clue.strength if clue.strength > 0 else 0.5
            strength = strength * scope_strength_multiplier
            overlap_ratio = len(overlap) / max(len(clue_tokens), 1)

            if clue.clue_type == ClueType.POSITIVE:
                bonus = self._cfg.POSITIVE_CLUE_BONUS * strength * overlap_ratio
                score = min(1.0, score + bonus)
                pos_used.append(clue)

            elif clue.clue_type == ClueType.NEGATIVE:
                penalty = self._cfg.NEGATIVE_CLUE_PENALTY * strength * overlap_ratio
                score = max(0.0, score - penalty)
                neg_used.append(clue)

        return score, pos_used, neg_used

    # ==========================================
    # DOMINANCE RANKING (L.7 AUDIT ITEMS 2-5)
    # ==========================================

    def _rank_dominant_sources(
        self,
        topic_targets: List[AssociationTarget],
        fragment_targets: List[AssociationTarget],
        all_topic_keys: List[TopicKey],
        candidate_fragments: List[FragmentMetadata],
        primary_topic_key_id: Optional[str] = None,
        composite_analysis: Optional[CompositeSourceAnalysis] = None,
        signal_tokens: Optional[Set[str]] = None,
        parent_fragment_id: Optional[str] = None,
        metadata_clues: Optional[List[AssociationClue]] = None,
    ) -> List[DominantAssociation]:
        """
        [L.7 AUDIT] Rank lima sumber dengan basis kontribusi diperhitungkan.

        Pool entry structure:
            {
                "raw_score": float,               # MAX raw across channels
                "normalized_score": float,        # hasil kalibrasi final
                "evidence_sources": Set[str],     # channels
                "evidence_families": Set[EvidenceFamily],
                "source_type": GraphNodeType,
                "label": str,
                "traces": List[Dict],             # provenance per jalur
            }

        Setiap trace menyimpan:
            channel, raw, calibrated, families, support

        Alur:
            1. Setiap jalur computes raw score dengan formula asalnya
            2. _calibrate_contribution() memperhitungkan perbedaan basis
            3. _add_contribution() merge ke pool (MAX raw, preserve traces)
            4. _normalize_contribution_scores() apply diversity + independence
            5. Ranking by normalized_score
        """
        pool: Dict[Tuple[str, GraphNodeType], Dict] = {}

        topic_map = {k.key_id: k for k in all_topic_keys}
        frag_map = {f.fragment_id: f for f in candidate_fragments}

        # --- 1. PRIMARY structural TopicKey ---
        if (primary_topic_key_id
                and primary_topic_key_id in topic_map
                and signal_tokens is not None):
            primary_key = topic_map[primary_topic_key_id]
            raw, families, support = self._score_primary_topic(
                key=primary_key,
                signal_tokens=signal_tokens,
                # [N.2.2] Primary metadata evidence masuk ke scoring
                metadata_clues=metadata_clues,
            )
            if raw > 0.0:
                calibrated = self._calibrate_contribution(
                    channel="primary",
                    raw_score=raw,
                    source_type=GraphNodeType.TOPIC_KEY,
                    source_id=primary_topic_key_id,
                    topic_map=topic_map,
                    frag_map=frag_map,
                    signal_tokens=signal_tokens,
                    is_cross_topic=False,
                )
                self._add_contribution(
                    pool=pool,
                    key_tuple=(primary_topic_key_id, GraphNodeType.TOPIC_KEY),
                    channel="primary",
                    raw_score=raw,
                    calibrated_score=calibrated,
                    families=families,
                    support=support,
                    label=self._extract_target_label(
                        primary_topic_key_id, GraphNodeType.TOPIC_KEY,
                        topic_map, frag_map,
                    ),
                    terms=self._identity_evidence_terms(
                        GraphNodeType.TOPIC_KEY, primary_topic_key_id,
                        topic_map, frag_map, signal_tokens,
                    ),
                )

        # --- 2. PARENT structural fragment ---
        if (parent_fragment_id
                and parent_fragment_id in frag_map
                and signal_tokens is not None):
            parent_frag = frag_map[parent_fragment_id]
            raw, families, support = self._score_parent_fragment(
                frag=parent_frag,
                signal_tokens=signal_tokens,
            )
            if raw > 0.0:
                calibrated = self._calibrate_contribution(
                    channel="parent",
                    raw_score=raw,
                    source_type=GraphNodeType.FRAGMENT,
                    source_id=parent_fragment_id,
                    topic_map=topic_map,
                    frag_map=frag_map,
                    signal_tokens=signal_tokens,
                    is_cross_topic=False,
                )
                self._add_contribution(
                    pool=pool,
                    key_tuple=(parent_fragment_id, GraphNodeType.FRAGMENT),
                    channel="parent",
                    raw_score=raw,
                    calibrated_score=calibrated,
                    families=families,
                    support=support,
                    label=self._extract_target_label(
                        parent_fragment_id, GraphNodeType.FRAGMENT,
                        topic_map, frag_map,
                    ),
                    terms=self._identity_evidence_terms(
                        GraphNodeType.FRAGMENT, parent_fragment_id,
                        topic_map, frag_map, signal_tokens,
                    ),
                )

        # --- 3. COMPOSITE sources ---
        if (composite_analysis is not None
                and composite_analysis.is_composite
                and composite_analysis.sources):
            for source in composite_analysis.sources:
                if not source.fragment_id:
                    continue

                raw = source.contribution_score
                families = self._evidence_names_to_families(
                    source.supporting_evidence_names or []
                )

                # Support AKTUAL dari analyzer (basis resp_tokens).
                # Dipertahankan untuk audit meski calibrated memakai koreksi basis.
                # [AUDIT KETIGA ITEM 6] Tanpa support aktual, JANGAN buat
                # provenance palsu dari skor akhir. Support kosong → confidence
                # tidak dihitung dari angka yang bukan dukungan nyata.
                support = dict(source.evidence_support or {})
                terms = {
                    k: list(v) for k, v in (source.evidence_terms or {}).items()
                }

                base_overlap = (
                    source.base_overlap_score
                    if source.base_overlap_score > 0.0
                    else None
                )

                calibrated = self._calibrate_contribution(
                    channel="composite",
                    raw_score=raw,
                    source_type=GraphNodeType.FRAGMENT,
                    source_id=source.fragment_id,
                    topic_map=topic_map,
                    frag_map=frag_map,
                    signal_tokens=signal_tokens,
                    is_cross_topic=bool(source.is_cross_topic),
                    base_overlap=base_overlap,
                )
                self._add_contribution(
                    pool=pool,
                    key_tuple=(source.fragment_id, GraphNodeType.FRAGMENT),
                    channel="composite",
                    raw_score=raw,
                    calibrated_score=calibrated,
                    families=families,
                    support=support,
                    label=self._extract_target_label(
                        source.fragment_id, GraphNodeType.FRAGMENT,
                        topic_map, frag_map,
                    ),
                    terms=terms,
                )

        # --- 4. TOPIC association targets ---
        for target in topic_targets:
            raw = target.score
            families = self._evidence_names_to_families(target.evidence or [])

            # [AUDIT KETIGA ITEM 6] Support aktual saja. Tanpa itu, kosong —
            # bukan proxy skor akhir yang menghasilkan provenance palsu.
            support = dict(target.evidence_support or {})

            calibrated = self._calibrate_contribution(
                channel="association",
                raw_score=raw,
                source_type=GraphNodeType.TOPIC_KEY,
                source_id=target.target_id,
                topic_map=topic_map,
                frag_map=frag_map,
                signal_tokens=signal_tokens,
                is_cross_topic=bool(target.is_cross_topic),
            )
            self._add_contribution(
                pool=pool,
                key_tuple=(target.target_id, GraphNodeType.TOPIC_KEY),
                channel="association",
                raw_score=raw,
                calibrated_score=calibrated,
                families=families,
                support=support,
                label=self._extract_target_label(
                    target.target_id, GraphNodeType.TOPIC_KEY,
                    topic_map, frag_map,
                ),
                terms=self._identity_evidence_terms(
                    GraphNodeType.TOPIC_KEY, target.target_id,
                    topic_map, frag_map, signal_tokens,
                ),
            )

        # --- 5. FRAGMENT association targets ---
        for target in fragment_targets:
            raw = target.score
            families = self._evidence_names_to_families(target.evidence or [])

            # [AUDIT KETIGA ITEM 6] Support aktual saja, tanpa proxy.
            support = dict(target.evidence_support or {})

            calibrated = self._calibrate_contribution(
                channel="association",
                raw_score=raw,
                source_type=GraphNodeType.FRAGMENT,
                source_id=target.target_id,
                topic_map=topic_map,
                frag_map=frag_map,
                signal_tokens=signal_tokens,
                is_cross_topic=bool(target.is_cross_topic),
            )
            self._add_contribution(
                pool=pool,
                key_tuple=(target.target_id, GraphNodeType.FRAGMENT),
                channel="association",
                raw_score=raw,
                calibrated_score=calibrated,
                families=families,
                support=support,
                label=self._extract_target_label(
                    target.target_id, GraphNodeType.FRAGMENT,
                    topic_map, frag_map,
                ),
                terms=self._identity_evidence_terms(
                    GraphNodeType.FRAGMENT, target.target_id,
                    topic_map, frag_map, signal_tokens,
                ),
            )

        # --- KALIBRASI FINAL: diversity + independence ---
        self._normalize_contribution_scores(pool)

        # --- Ranking by normalized_score ---
        sorted_entries = sorted(
            pool.items(),
            key=lambda item: item[1]["normalized_score"],
            reverse=True,
        )

        dominant: List[DominantAssociation] = []

        for idx, ((source_id, source_type), entry) in enumerate(sorted_entries):
            if len(dominant) >= self._cfg.MAX_DOMINANT_SOURCES:
                break

            normalized_score = entry["normalized_score"]
            raw_score = entry["raw_score"]
            runner_up_score = (
                sorted_entries[idx + 1][1]["normalized_score"]
                if idx + 1 < len(sorted_entries) else 0.0
            )
            margin = normalized_score - runner_up_score

            is_primary = (
                normalized_score >= self._cfg.MIN_PRIMARY_SCORE
                and margin >= self._cfg.DOMINANT_SOURCE_MARGIN
                and idx == 0
            )

            role = AssociationRole.PRIMARY if is_primary else AssociationRole.SECONDARY

            evidence_families_sorted = sorted(
                entry.get("evidence_families", set()),
                key=lambda f: f.value,
            )
            evidence_sources_sorted = sorted(
                entry.get("evidence_sources", set())
            )

            traces = [
                SourceContributionTrace(
                    source_channel=t["channel"],
                    raw_score=t["raw"],
                    calibrated_score=t["calibrated"],
                    evidence_families=sorted(t["families"], key=lambda f: f.value),
                    evidence_support=dict(t["support"]),
                    evidence_terms={
                        k: list(v) for k, v in (t.get("terms", {}) or {}).items()
                    },
                )
                for t in entry.get("traces", [])
            ]

            # [ITEM 4] Confidence dari support aktual semua jalur
            confidence = self._compute_evidence_confidence(entry.get("traces", []))

            dominant.append(DominantAssociation(
                source_id=source_id,
                source_type=source_type,
                contribution_score=normalized_score,
                role=role,
                label=entry["label"],
                margin_over_runner_up=margin,
                raw_score=raw_score,
                evidence_families=evidence_families_sorted,
                evidence_sources=evidence_sources_sorted,
                evidence_confidence=confidence,
                contribution_traces=traces,
            ))

        return dominant

    def _add_contribution(
        self,
        pool: Dict[Tuple[str, GraphNodeType], Dict],
        key_tuple: Tuple[str, GraphNodeType],
        channel: str,
        raw_score: float,
        calibrated_score: float,
        families: Set[EvidenceFamily],
        support: Dict[str, float],
        label: str,
        terms: Optional[Dict[str, list]] = None,
    ) -> None:
        """
        Merge satu jalur kontribusi ke pool dengan provenance utuh.

        Deduplication rule TIDAK berubah:
            - Key: (source_id, source_type)
            - raw_score: MAX (bukan SUM) → mencegah double-counting
            - evidence_sources & evidence_families: UNION

        Setiap jalur disimpan sebagai trace terpisah, sehingga asal raw
        score, calibrated score, dan support aktual dapat ditelusuri
        meskipun hasil akhir hanya satu kandidat.
        """
        trace = {
            "channel": channel,
            "raw": raw_score,
            "calibrated": calibrated_score,
            "families": set(families),
            "support": dict(support),
            # [AUDIT KETIGA] Identitas konkret bukti per evidence name
            "terms": {k: list(v) for k, v in (terms or {}).items()},
        }

        if key_tuple in pool:
            existing = pool[key_tuple]
            existing["raw_score"] = max(existing["raw_score"], raw_score)
            existing["evidence_sources"].add(channel)
            existing["evidence_families"].update(families)
            existing["traces"].append(trace)
        else:
            pool[key_tuple] = {
                "raw_score": raw_score,
                "normalized_score": raw_score,  # di-update oleh normalizer
                "evidence_sources": {channel},
                "evidence_families": set(families),
                "source_type": key_tuple[1],
                "label": label,
                "traces": [trace],
            }

    # ==========================================
    # [Item 2 + 5] SOURCE-SPECIFIC CALIBRATION
    # ==========================================

    def _calibrate_contribution(
        self,
        channel: str,
        raw_score: float,
        source_type: GraphNodeType,
        source_id: str,
        topic_map: Dict[str, TopicKey],
        frag_map: Dict[str, FragmentMetadata],
        signal_tokens: Optional[Set[str]],
        is_cross_topic: bool = False,
        base_overlap: Optional[float] = None,
    ) -> float:
        """
        [Item 2 + 5] Kalibrasi dengan perbedaan basis input DIPERHITUNGKAN.

        Per kanal:
            primary     : raw sudah basis identitas → dipakai langsung
            parent      : raw sudah basis identitas → dipakai langsung
            association : recompute basis identitas (skor akhirnya sudah
                          tercampur cross-topic bonus, clue, exclusion)
            composite   : ATURAN KOREKSI BASIS (lihat di bawah)

        ATURAN KOREKSI BASIS COMPOSITE [Item 5]:
            Composite mengukur overlap terhadap resp_tokens; primary dan
            parent terhadap signal_tokens. Perbedaan basis ini harus
            diperhitungkan, bukan sekadar dicatat.

            1. Bila sumber JUGA overlap dengan identitas fragment
               (basis identitas tersedia dan > 0), pakai pengukuran itu.
               Instrumen menjadi sama dengan kanal lain → sebanding.
            2. Bila tidak ada koreksi identitas, pertahankan pengukuran
               basis resp-nya sendiri (base_overlap_score analyzer).
            3. Bila basis itu pun tidak ada, strip bonus CONFIG.

        Kenapa bukan replace mutlak:
            Mengganti composite dengan basis identitas secara mutlak
            men-nol-kan sumber yang berkontribusi nyata pada jawaban
            tetapi tidak overlap dengan identitas fragment baru. Itu
            menghapus capability yang dokumentasi minta dipertahankan:
            "Composite source dapat menjadi PRIMARY."

            Aturan koreksi memperhitungkan perbedaan basis tanpa
            menghapus kontribusi nyata.

        Basis asli composite tetap untuk audit:
            raw_score = contribution_score analyzer (resp basis + bonus)
            trace.evidence_support = nilai per-evidence resp basis

        TIDAK mengarang koefisien: memakai formula overlap yang sudah ada
        dan bonus yang sudah terdefinisi di CONFIG.

        Returns: calibrated score dalam [0.0, 1.0].
        """
        if channel in ("primary", "parent"):
            # Sudah basis identitas murni — tidak ada bonus maupun beda basis
            return max(0.0, min(1.0, raw_score))

        if channel == "composite":
            # [Item 5] Koreksi basis: bila identitas juga overlap, pakai
            # instrumen yang sama dengan primary/parent.
            if (signal_tokens is not None
                    and source_id in frag_map):
                identity_basis, _, _ = self._score_parent_fragment(
                    frag=frag_map[source_id],
                    signal_tokens=signal_tokens,
                )
                # [AUDIT KETIGA ITEM 5] Basis identitas dipakai bila dapat
                # DIHITUNG — termasuk ketika hasilnya nol.
                #
                # Guard `> 0.0` sebelumnya membuat basis resp kembali
                # dipakai setiap kali irisan identitas nol, mencampur dua
                # basis dalam satu ranking.
                #
                # Sekarang dua kondisi dibedakan:
                #   Fragment ada di frag_map → basis identitas DAPAT
                #   dihitung. Hasilnya dipakai apa adanya, termasuk 0.0.
                #   Fragment tidak ada → basis TIDAK dapat dihitung.
                #   Baru di sini fallback basis resp dipakai.
                #
                # raw_score, base_overlap_score, evidence_support resp
                # tetap utuh di trace untuk audit pada kedua kondisi.
                return max(0.0, min(1.0, identity_basis))

            # Tidak ada koreksi identitas → pertahankan basis resp analyzer
            if base_overlap is not None:
                return max(0.0, min(1.0, base_overlap))

            # Fallback terakhir: strip bonus yang documented di CONFIG
            calibrated = raw_score
            if is_cross_topic:
                calibrated -= self._composite_cfg.CROSS_TOPIC_CONTRIBUTION_BONUS
            return max(0.0, min(1.0, calibrated))

        if channel == "association":
            # Skor akhir tercampur bonus/clue/exclusion → recompute basis identitas
            if signal_tokens is not None:
                if source_type == GraphNodeType.TOPIC_KEY and source_id in topic_map:
                    basis, _, _ = self._score_primary_topic(
                        key=topic_map[source_id],
                        signal_tokens=signal_tokens,
                    )
                    return max(0.0, min(1.0, basis))
                if source_type == GraphNodeType.FRAGMENT and source_id in frag_map:
                    basis, _, _ = self._score_parent_fragment(
                        frag=frag_map[source_id],
                        signal_tokens=signal_tokens,
                    )
                    return max(0.0, min(1.0, basis))

            # Fallback bila objek tidak tersedia
            calibrated = raw_score
            if is_cross_topic:
                calibrated -= self._cfg.POSITIVE_CLUE_BONUS * 0.5
            return max(0.0, min(1.0, calibrated))

        # Kanal tidak dikenal → tidak dikalibrasi
        return max(0.0, min(1.0, raw_score))

    # ==========================================
    # [Item 2] INDEPENDENCE CHECK — BUKTI AKTUAL
    # ==========================================

    def _compute_independence_ratio(
        self,
        traces: List[Dict],
    ) -> float:
        """
        [Item 2] Ukur independensi dari BUKTI AKTUAL, bukan keunikan family.

        Masalah implementasi sebelumnya:
            Hanya menghitung berapa jalur melaporkan setiap FAMILY.
            trace["support"] tidak dibaca sama sekali.

            Akibatnya dua jalur dengan family sama dianggap correlated
            meskipun instrumen pengukurannya berbeda:
                Parent    : token=modal,      identity=perencanaan
                Composite : token=penjualan,  helper=operasional
            Keduanya LEXICAL + CONTEXTUAL, tetapi yang diukur tidak sama.

        Definisi eksplisit (bukan angka arbitrer):
            Unit independensi = EVIDENCE NAME (kunci trace["support"]),
            dikelompokkan di dalam FAMILY (trace["families"]).

            evidence_name dilaporkan TEPAT SATU jalur → bukti unik
            evidence_name dilaporkan >1 jalur         → bukti shared

            independence_ratio = unique_evidence / total_evidence

        Contoh:
            A) Semua kanal {token, helper}
               token(3), helper(3) → unique 0, total 2 → ratio 0.0
               → correlated, tidak ada bonus

            B) Parent {token,identity}, Composite {token,helper},
               Association {token,identity}
               token(3), identity(2), helper(1) → unique 1, total 3 → ratio 0.333
               → sebagian independen: instrumen CONTEXTUAL composite berbeda

            C) Parent {token,identity}, Composite {graph}
               token(1), identity(1), graph(1) → unique 3, total 3 → ratio 1.0
               → sepenuhnya independen

        Memakai trace["support"] DAN trace["families"] sesuai permintaan
        dokumentasi. Tidak ada koefisien baru.

        Returns: ratio dalam [0.0, 1.0]. Single channel → 0.0.
        """
        if len(traces) < 2:
            return 0.0

        # Kumpulkan evidence name per family, hitung berapa jalur melaporkannya.
        # Family dipakai sebagai pengelompokan; evidence name sebagai unit.
        # [AUDIT KETIGA ITEM 2-3] Unit independensi = ISI BUKTI KONKRET,
        # bukan nama kategori evidence.
        #
        # Sebelumnya key = (family, evidence_name). Akibatnya:
        #   parent token=["modal"] vs composite token=["penjualan"]
        # dianggap SHARED hanya karena namanya sama-sama "token".
        #
        # Sekarang key = (family, frozenset(term konkret)):
        #   token=["modal"] vs token=["penjualan"] → key berbeda → UNIK
        #   token=["modal"] vs identity=["modal"]  → key sama    → SHARED
        # Dua arah yang audit minta, keduanya tertutup.
        evidence_channel_count: Dict[Tuple[EvidenceFamily, frozenset], int] = {}

        name_to_family = self._evidence_name_family_map()

        for trace in traces:
            support = trace.get("support", {}) or {}
            terms = trace.get("terms", {}) or {}
            trace_families = trace.get("families", set()) or set()

            if support:
                for name in support.keys():
                    fam = name_to_family.get(name)
                    if fam is None:
                        continue
                    concrete = terms.get(name) or []
                    if concrete:
                        # Identitas bukti = himpunan term aktual
                        key = (fam, frozenset(concrete))
                    else:
                        # Tanpa term konkret, jatuh ke nama evidence.
                        # Tidak mengarang identitas yang tidak ada.
                        key = (fam, frozenset([f"__name__{name}"]))
                    evidence_channel_count[key] = (
                        evidence_channel_count.get(key, 0) + 1
                    )
            else:
                for fam in trace_families:
                    key = (fam, frozenset([f"__family__{fam.value}"]))
                    evidence_channel_count[key] = (
                        evidence_channel_count.get(key, 0) + 1
                    )

        if not evidence_channel_count:
            return 0.0

        total_evidence = len(evidence_channel_count)
        unique_evidence = sum(
            1 for count in evidence_channel_count.values() if count == 1
        )

        return unique_evidence / total_evidence

    def _compute_evidence_confidence(
        self,
        traces: List[Dict],
    ) -> float:
        """
        [Item 4] Tingkat keyakinan terhadap bukti pendukung.

        Definisi: rata-rata nilai support dari evidence yang lolos threshold.

        Akurasi bergantung pada semua jalur mengirim support AKTUAL:
            primary/parent : dari _score_primary_topic / _score_parent_fragment
            composite      : dari CompositeMemoryAnalyzer.evidence_support
            association    : dari AssociationTarget.evidence_support

        Sejak Item 3, association tidak lagi mengirim proxy skor akhir,
        sehingga rata-rata tidak tercemar angka yang sudah tercampur bonus.

        BUKAN normalized_score:
            - tidak dikali diversity factor
            - tidak ditambah independence bonus
            - mengukur KUALITAS bukti, bukan besaran kontribusi

        Returns: confidence dalam [0.0, 1.0]. Tidak ada bukti → 0.0.
        """
        values: List[float] = []
        for trace in traces:
            for value in (trace.get("support", {}) or {}).values():
                values.append(value)

        if not values:
            return 0.0

        return max(0.0, min(1.0, sum(values) / len(values)))

    # ==========================================
    # NORMALISASI FINAL (diversity + independence)
    # ==========================================

    def _normalize_contribution_scores(
        self,
        pool: Dict[Tuple[str, GraphNodeType], Dict],
    ) -> None:
        """
        Normalisasi final setelah basis kontribusi diperhitungkan.

        Basis = MAX CALIBRATED score across traces (bukan raw).

        A. Family diversity factor (dipertahankan dari L.7):
               0 families → 0.80
               1 family   → 0.90
               2 families → 1.00
               3+ families → 1.05

        B. Independence adjustment [Item 2]:
               ratio = _compute_independence_ratio(traces)  # bukti aktual
               ratio > 0 → bonus = min(0.10, 0.05*(n-1)) × ratio
               ratio = 0 → correlated, diversity_factor × 0.95

        C. normalized = (max_calibrated × diversity_factor) + bonus
           clamp [0.0, 1.0]

        raw_score TIDAK diubah — dipertahankan untuk audit trail.
        """
        for entry in pool.values():
            traces = entry.get("traces", [])
            families = entry.get("evidence_families", set())
            sources = entry.get("evidence_sources", set())

            if traces:
                calibrated_basis = max(t["calibrated"] for t in traces)
            else:
                calibrated_basis = entry["raw_score"]

            family_count = len(families)
            source_count = len(sources)

            # (A) Family diversity factor
            if family_count == 0:
                diversity_factor = 0.80
            elif family_count == 1:
                diversity_factor = 0.90
            elif family_count == 2:
                diversity_factor = 1.00
            else:  # 3+
                diversity_factor = 1.05

            # (B) Independence berbasis bukti aktual
            independence_bonus = 0.0
            if source_count >= 2:
                ratio = self._compute_independence_ratio(traces)
                if ratio > 0.0:
                    max_bonus = min(0.10, 0.05 * (source_count - 1))
                    independence_bonus = max_bonus * ratio
                else:
                    diversity_factor *= 0.95

            # (C) Combine
            calibrated = (calibrated_basis * diversity_factor) + independence_bonus
            entry["normalized_score"] = max(0.0, min(1.0, calibrated))

    def _identity_evidence_terms(
        self,
        source_type: GraphNodeType,
        source_id: str,
        topic_map: Dict[str, TopicKey],
        frag_map: Dict[str, FragmentMetadata],
        signal_tokens: Optional[Set[str]],
    ) -> Dict[str, list]:
        """
        [L.7 AUDIT KETIGA] Identitas KONKRET bukti per evidence name,
        diukur terhadap signal_tokens (identitas fragment baru).

        Dipakai untuk primary, parent, dan association — ketiganya
        memakai basis signal_tokens, jadi term-nya dapat dihitung dari
        objek yang sama tanpa mengubah signature scoring yang ada.

        Hanya evidence yang lolos threshold yang dimasukkan, konsisten
        dengan evidence_support. Sorted agar perbandingan deterministik.
        """
        terms: Dict[str, list] = {}
        if not signal_tokens:
            return terms

        threshold = self._cfg.MIN_ASSOCIATION_TOKEN_OVERLAP

        if source_type == GraphNodeType.TOPIC_KEY:
            key = topic_map.get(source_id)
            if key is None:
                return terms
            key_tokens = set(key.token_profile.keys()) if key.token_profile else set()
            tok_overlap = signal_tokens.intersection(key_tokens)
            if key_tokens and len(tok_overlap) / len(key_tokens) >= threshold:
                terms["token"] = sorted(tok_overlap)
            helper_text = (
                (key.aggregated_helper_description or "")
                + " "
                + (key.helper_description or "")
            ).strip()
            helper_tokens = self._tokenize(helper_text)
            if helper_tokens:
                h_overlap = signal_tokens.intersection(helper_tokens)
                if len(h_overlap) / len(helper_tokens) >= threshold:
                    terms["helper"] = sorted(h_overlap)
            return terms

        frag = frag_map.get(source_id)
        if frag is None:
            return terms
        frag_tokens = set(frag.token_profile.keys()) if frag.token_profile else set()
        tok_overlap = signal_tokens.intersection(frag_tokens)
        if frag_tokens and len(tok_overlap) / len(frag_tokens) >= threshold:
            terms["token"] = sorted(tok_overlap)
        identity_text = " ".join(
            t for t in (
                frag.fragment_key,
                frag.fragment_helper_description,
                frag.aggregated_helper_description,
            ) if t
        )
        identity_tokens = self._tokenize(identity_text)
        if identity_tokens:
            i_overlap = signal_tokens.intersection(identity_tokens)
            if len(i_overlap) / len(identity_tokens) >= threshold:
                terms["identity"] = sorted(i_overlap)
        return terms

    def _evidence_name_family_map(self) -> Dict[str, EvidenceFamily]:
        """
        Pemetaan tunggal evidence name → family.

        Dipakai oleh _evidence_names_to_families dan
        _compute_independence_ratio agar keduanya konsisten.
        """
        return {
            # LEXICAL
            "token": EvidenceFamily.LEXICAL,
            "unique_token": EvidenceFamily.LEXICAL,
            "co_occurrence": EvidenceFamily.LEXICAL,
            # CONTEXTUAL
            "description": EvidenceFamily.CONTEXTUAL,
            "helper": EvidenceFamily.CONTEXTUAL,
            "identity": EvidenceFamily.CONTEXTUAL,
            "temporal": EvidenceFamily.CONTEXTUAL,
            "continuity": EvidenceFamily.CONTEXTUAL,
            # RELATIONAL
            "graph": EvidenceFamily.RELATIONAL,
            "metadata_hint": EvidenceFamily.RELATIONAL,
        }

    def _evidence_names_to_families(
        self,
        evidence_names: List[str],
    ) -> Set[EvidenceFamily]:
        """
        Convert evidence name strings ke EvidenceFamily enum set.

        Memakai _evidence_name_family_map agar konsisten dengan
        independence check.

        Returns: set of EvidenceFamily (bisa kosong jika tidak ada match).
        """
        name_to_family = self._evidence_name_family_map()
        families: Set[EvidenceFamily] = set()
        for name in evidence_names:
            family = name_to_family.get(name)
            if family is not None:
                families.add(family)
        return families

    # ==========================================
    # OVERLAP SCORING DENGAN VALIDASI KONSISTEN
    # ==========================================

    def _score_primary_topic(
         self,
         key: TopicKey,
         signal_tokens: Set[str],
         metadata_clues: Optional[List[AssociationClue]] = None,
     ) -> Tuple[float, Set[EvidenceFamily], Dict[str, float]]:
        """
        Score kontribusi Primary TopicKey terhadap IDENTITAS FRAGMENT.

        Ini adalah BASIS REFERENSI untuk kalibrasi: association dan
        composite (bila terkoreksi) memakai formula yang sama agar skor
        dominance dapat dibandingkan.

        Validasi evidence family memakai MIN_ASSOCIATION_TOKEN_OVERLAP,
        konsisten dengan association scoring.

        Returns: (score, evidence_families, evidence_support)
            evidence_support hanya berisi evidence yang LOLOS threshold.
        """
        families: Set[EvidenceFamily] = set()
        support: Dict[str, float] = {}

        if not signal_tokens:
            return 0.0, families, support

        threshold = self._cfg.MIN_ASSOCIATION_TOKEN_OVERLAP

        # Token overlap → LEXICAL
        key_tokens = set(key.token_profile.keys()) if key.token_profile else set()
        token_ratio = 0.0
        if key_tokens:
            overlap = signal_tokens.intersection(key_tokens)
            token_ratio = len(overlap) / len(key_tokens)
            if token_ratio >= threshold:
                families.add(EvidenceFamily.LEXICAL)
                support["token"] = token_ratio

        # Helper overlap → CONTEXTUAL
        helper_text = (
            (key.aggregated_helper_description or "")
            + " "
            + (key.helper_description or "")
        ).strip()
        helper_tokens = self._tokenize(helper_text)
        helper_ratio = 0.0
        if helper_tokens:
            helper_ratio = (
                len(signal_tokens.intersection(helper_tokens)) / len(helper_tokens)
            )
            if helper_ratio >= threshold:
                families.add(EvidenceFamily.CONTEXTUAL)
                support["helper"] = helper_ratio
    
        # [N.2.2] Primary metadata hint sebagai evidence tambahan.
        #
        # Aturan dari dokumentasi:
        #   - Primary hint cocok → tambah evidence
        #   - Hint menunjuk TopicKey lain → jangan memperkuat primary
        #   - Hint tidak resolved → tidak ada bonus
        #   - Hint dan identity bertentangan → jangan otomatis memenangkan
        #   - Negative evidence → kurangi kontribusi
        #
        # Implementasi:
        #   Metadata hanya menambah evidence bila sudah ADA basis identitas
        #   (token atau helper lolos threshold). Ini mencegah metadata
        #   memenangkan dominance sendirian tanpa dukungan struktural.
        #   Negative binding mencegah penambahan (conservative).
        base_score = max(token_ratio, helper_ratio)
        if metadata_clues:
            has_identity_basis = (
                token_ratio >= threshold or helper_ratio >= threshold
            )
            positive_strength = 0.0
            has_negative_binding = False
    
            for clue in metadata_clues:
                if clue.source != "metadata_hint:primary":
                    continue
                # Binding ketat: hanya clue yang terikat ke TopicKey ini
                if not self._binding_matches(
                    clue, key.key_id, GraphNodeType.TOPIC_KEY
                ):
                    continue
                if clue.clue_type == ClueType.NEGATIVE:
                    has_negative_binding = True
                elif clue.clue_type == ClueType.POSITIVE and clue.strength > 0:
                    positive_strength = max(positive_strength, clue.strength)
    
            # Metadata memperkuat hanya jika:
            # 1. Ada basis identitas (jangan menang tanpa token/helper)
            # 2. Tidak ada negative evidence yang bertentangan
            if positive_strength > 0 and has_identity_basis and not has_negative_binding:
                families.add(EvidenceFamily.RELATIONAL)
                support["metadata_hint"] = positive_strength
                base_score = max(base_score, positive_strength)
    
        return base_score, families, support

    def _score_parent_fragment(
        self,
        frag: FragmentMetadata,
        signal_tokens: Set[str],
    ) -> Tuple[float, Set[EvidenceFamily], Dict[str, float]]:
        """
        Score kontribusi Fragment terhadap IDENTITAS FRAGMENT BARU.

        Dipakai untuk:
            - parent structural channel
            - recompute basis association fragment
            - koreksi basis composite (Item 5)

        Validasi evidence family memakai MIN_ASSOCIATION_TOKEN_OVERLAP.

        Returns: (score, evidence_families, evidence_support)
        """
        families: Set[EvidenceFamily] = set()
        support: Dict[str, float] = {}

        if not signal_tokens:
            return 0.0, families, support

        threshold = self._cfg.MIN_ASSOCIATION_TOKEN_OVERLAP

        # Token overlap → LEXICAL
        frag_tokens = set(frag.token_profile.keys()) if frag.token_profile else set()
        token_ratio = 0.0
        if frag_tokens:
            overlap = signal_tokens.intersection(frag_tokens)
            token_ratio = len(overlap) / len(frag_tokens)
            if token_ratio >= threshold:
                families.add(EvidenceFamily.LEXICAL)
                support["token"] = token_ratio

        # Identity overlap → CONTEXTUAL
        identity_text = " ".join(
            t for t in (
                frag.fragment_key,
                frag.fragment_helper_description,
                frag.aggregated_helper_description,
            ) if t
        )
        identity_tokens = self._tokenize(identity_text)
        identity_ratio = 0.0
        if identity_tokens:
            identity_ratio = (
                len(signal_tokens.intersection(identity_tokens)) / len(identity_tokens)
            )
            if identity_ratio >= threshold:
                families.add(EvidenceFamily.CONTEXTUAL)
                support["identity"] = identity_ratio

        return max(token_ratio, identity_ratio), families, support

    # ==========================================
    # HELPERS
    # ==========================================

    def _tokenize(self, text: str) -> Set[str]:
        """Tokenize text dengan filter MIN_TOKEN_LENGTH."""
        if not text:
            return set()
        min_len = self._signal_cfg.MIN_TOKEN_LENGTH
        raw = re.findall(r'\b\w+\b', text.lower())
        return {t for t in raw if len(t) >= min_len}

    def _dedupe_clues(self, clues: List[AssociationClue]) -> List[AssociationClue]:
        """Deduplicate clues by (clue_type, source, tokens-tuple)."""
        seen: Set[Tuple] = set()
        result: List[AssociationClue] = []
        for c in clues:
            key = (c.clue_type.value, c.source, tuple(sorted(c.tokens or [])))
            if key in seen:
                continue
            seen.add(key)
            result.append(c)
        return result

    def _extract_target_label(
        self,
        target_id: str,
        target_type: GraphNodeType,
        topic_map: Dict[str, TopicKey],
        frag_map: Dict[str, FragmentMetadata],
    ) -> str:
        """Ekstrak label human-readable untuk observability."""
        if target_type == GraphNodeType.TOPIC_KEY:
            key = topic_map.get(target_id)
            if key is not None:
                return key.title or target_id[:12]
            return target_id[:12]

        if target_type == GraphNodeType.FRAGMENT:
            frag = frag_map.get(target_id)
            if frag is not None:
                if frag.fragment_key:
                    return frag.fragment_key
                if frag.fragment_helper_description:
                    return frag.fragment_helper_description[:60]
            return target_id[:12]

        return ""



