"""
clue_builder.py
Association Clue Building Utilities (Batch O.2).

Tanggung jawab:
    - Konversi NegationScope ke AssociationClue dengan scope metadata
    - Utility functions untuk clue building (bisa diperluas di batch berikutnya)

[BATCH O.2] NEGATION SCOPE → CLUE CONVERSION
    Mengkonversi List[NegationScope] menjadi List[AssociationClue] dengan
    field scope metadata (negation_marker, scope_round, scope_status).

    Ini memastikan informasi scope (marker, position, raw fragment) tidak
    hilang saat dikirim ke AssociationEngine.

Prinsip:
    - Pure functions (no state, no storage access)
    - Defensive: handle None, empty lists, malformed scopes
    - Backward compat: output selalu valid AssociationClue list

Design rationale (dari review arsitek):
    "Kalimat 'Bukan topik C++' (topic exclusion) vs 'Programnya bukan
    menggunakan C++' (attribute negation) vs 'Bukan tidak menggunakan C++'
    (double negation) — semua diperlakukan sama sebagai exclusion_tokens.
    Negation scope harus dipertahankan sebagai struktur tersendiri."

    File ini menjawab gap tersebut dengan mempertahankan NegationScope
    metadata di setiap AssociationClue.
"""

from typing import List, Tuple, Optional

from models import (
    AssociationClue,
    ClueType,
    NegationScope,
)


def build_negation_scope_clues(
    negation_scopes: Optional[List[NegationScope]],
    scope_round: Optional[int] = None,
    scope_status: str = "ACTIVE",
    source: str = "signal",
    strength: float = 1.0,
) -> Tuple[List[AssociationClue], List[str]]:
    """
    Convert NegationScope list ke AssociationClue list dengan scope metadata.

    Setiap NegationScope menjadi SATU AssociationClue dengan:
        - clue_type = EXCLUSION
        - tokens = scope.target_tokens (normalized)
        - negation_marker = scope.marker (e.g. "bukan", "jangan")
        - scope_round = clarification round (None = direct input)
        - scope_status = lifecycle status ("ACTIVE", "RESOLVED", "EXPIRED")

    Args:
        negation_scopes: list NegationScope dari SignalProfile atau
            ClarificationAccumulation. Boleh None.
        scope_round: clarification round (None = direct input, bukan dari
            clarification loop). Dipakai untuk observability.
        scope_status: lifecycle status — "ACTIVE" (default), "RESOLVED"
            (sudah terjawab), atau "EXPIRED" (TTL habis).
        source: source identifier untuk clue. Default "signal" untuk
            SignalProfile-based scopes, "user_negation" untuk clarification.
        strength: strength untuk semua clues (default 1.0 = hard exclusion).

    Returns:
        Tuple (clues, excluded_tokens):
            - clues: List[AssociationClue] — bisa kosong jika tidak ada scope
              atau semua scopes empty
            - excluded_tokens: List[str] — gabungan semua target_tokens
              (lowercase, deduplicated, sorted). Dipakai caller untuk
              filter envelope_clues (anti-kontradiksi internal).

    Behavior:
        - Empty scopes (target_tokens kosong) di-skip silently
        - Tokens dinormalisasi: lowercase + deduplicate dalam satu scope
        - Final excluded_tokens deduplicated across semua scopes
        - Malformed input (None, not-a-list) → return ([], [])

    Contoh:
        >>> scopes = [
        ...     NegationScope(marker="bukan", target_tokens=["cpp"], ...),
        ...     NegationScope(marker="jangan", target_tokens=["travel"], ...),
        ... ]
        >>> clues, excluded = build_negation_scope_clues(scopes, scope_round=2)
        >>> len(clues)
        2
        >>> clues[0].negation_marker
        'bukan'
        >>> clues[0].scope_round
        2
        >>> excluded
        ['cpp', 'travel']
    """
    # Defensive: handle None atau bukan list
    if not negation_scopes or not isinstance(negation_scopes, list):
        return [], []

    clues: List[AssociationClue] = []
    all_excluded: List[str] = []

    for scope in negation_scopes:
        # Defensive: skip non-NegationScope items (misal dari JSON deserialization)
        if not isinstance(scope, NegationScope):
            continue

        # Skip scope dengan target kosong
        if not scope.target_tokens:
            continue

        # Normalize tokens: lowercase + deduplicate per scope
        tokens = []
        seen = set()
        for t in scope.target_tokens:
            if not t:
                continue
            lower_t = t.lower()
            if lower_t in seen:
                continue
            seen.add(lower_t)
            tokens.append(lower_t)

        # Skip jika setelah normalisasi jadi kosong
        if not tokens:
            continue

        clues.append(AssociationClue(
            clue_type=ClueType.EXCLUSION,
            tokens=tokens,
            source=source,
            strength=strength,
            rejected_target_ids=[],
            # [BATCH O] Scope metadata preserved
            negation_marker=scope.marker if scope.marker else None,
            scope_round=scope_round,
            scope_status=scope_status,
        ))

        # Akumulasi excluded tokens untuk caller
        all_excluded.extend(tokens)

    # Deduplicate final excluded_tokens (across all scopes)
    excluded_tokens = sorted(set(all_excluded))

    return clues, excluded_tokens
