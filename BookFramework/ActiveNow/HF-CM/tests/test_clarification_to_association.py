"""
tests/test_clarification_to_association.py

[ASSOCIATION EXPANSION - Batch K.5] VALIDATION SUITE — 5 KONDISI

Menguji integrasi antara:
    - clarification_state.build_structured_clues() (Batch K.3)
    - AssociationEngine (Batch E + K.1)

Tujuan: memastikan accumulated clarification loop benar-benar menjadi
evidence terstruktur yang dikonsumsi oleh association engine, bukan
sekadar teks yang terkumpul.

Prinsip kunci (dari review Batch K.3):
    Clarification bukan sekadar mengumpulkan teks, tetapi menyimpan
    keputusan semantik (positif / negatif / exclusion) yang bisa dipakai
    ulang oleh AssociationEngine.

Test coverage:
    1. Guard: clarification=None → no clues (safe default)
    2. POSITIVE clue: tokens bermakna dari combined_text → 1 clue
    3. EXCLUSION clue: excluded_tokens → 1 clue strength 1.0
    4. Anti-kontradiksi: excluded tokens TIDAK muncul di POSITIVE
    5. Low-info filtering: "saya, yang, bagaimana" dibuang

Semua test adalah UNIT TEST (tidak menyentuh storage / engine).
Langsung instantiate ClarificationStateManager dengan storage=None
karena method build_structured_clues tidak butuh storage.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
from datetime import datetime
from zoneinfo import ZoneInfo

from config import CONFIG
from models import (
    ClarificationAccumulation,
    NegationScope,
    AssociationClue,
    ClueType,
)
from clarification_state import ClarificationStateManager


# ==========================================
# FIXTURES
# ==========================================

@pytest.fixture
def manager():
    """
    ClarificationStateManager tanpa storage.

    build_structured_clues() adalah pure function yang hanya
    membaca ClarificationAccumulation, tidak menyentuh storage.
    Jadi kita bisa instantiate manager dengan storage=None untuk
    isolasi unit test.
    """
    return ClarificationStateManager(storage=None)


@pytest.fixture
def tz():
    return ZoneInfo(CONFIG.input.DEFAULT_TIMEZONE)


# ==========================================
# HELPERS
# ==========================================

def _make_clarification(
    combined_text: str = "",
    excluded_tokens: list = None,
    excluded_candidate_keys: list = None,
    history: list = None,
    negation_scopes: list = None,
    original_input: str = "lanjut topik kopi kemarin",
) -> ClarificationAccumulation:
    """
    Bangun ClarificationAccumulation dengan parameter custom.
    Default original_input non-empty agar realistic.
    """
    return ClarificationAccumulation(
        original_input=original_input,
        clarification_history=history or [],
        combined_text=combined_text,
        excluded_tokens=excluded_tokens or [],
        excluded_candidate_keys=excluded_candidate_keys or [],
        negation_scopes=negation_scopes or [],
        round_number=1,
        retained_candidate_keys=[],
    )


# ==========================================
# TEST 1: GUARD — NO CLARIFICATION
# ==========================================

def test_clarification_no_context_no_clues(manager: ClarificationStateManager):
    """
    [UNIT] clarification=None → build_structured_clues return [].

    Guard clause paling dasar: jika tidak ada akumulasi klarifikasi,
    method harus return list kosong tanpa crash.
    """
    clues = manager.build_structured_clues(clarification=None)

    print(f"\nNO CONTEXT:")
    print(f"  clues: {clues}")

    assert isinstance(clues, list)
    assert len(clues) == 0


# ==========================================
# TEST 2: POSITIVE CLUE BUILT
# ==========================================

def test_clarification_positive_clue_built(manager: ClarificationStateManager):
    """
    [UNIT] Combined text dengan tokens bermakna → 1 POSITIVE clue.

    Input: "lanjut topik kopi kemarin yang rencana bisnis"
    Expected: 1 POSITIVE clue dengan tokens ["topik", "kopi", "kemarin",
              "rencana", "bisnis"] (low-info dibuang).
    """
    combined = "lanjut topik kopi kemarin yang rencana bisnis"
    clarification = _make_clarification(combined_text=combined)

    clues = manager.build_structured_clues(clarification=clarification)

    print(f"\nPOSITIVE CLUE:")
    print(f"  total clues: {len(clues)}")
    for c in clues:
        print(f"    - type={c.clue_type.value} source={c.source} "
              f"tokens={c.tokens} strength={c.strength}")

    # Filter POSITIVE
    positive_clues = [c for c in clues if c.clue_type == ClueType.POSITIVE]
    assert len(positive_clues) == 1

    pos = positive_clues[0]
    assert pos.source == "user_clarification"
    assert pos.strength == 0.70  # medium-high dari design

    # Tokens bermakna harus masuk (low-info "lanjut", "yang" dibuang)
    tokens_set = set(pos.tokens)
    assert "kopi" in tokens_set
    assert "bisnis" in tokens_set
    assert "rencana" in tokens_set

    # Low-info TIDAK boleh masuk
    assert "lanjut" not in tokens_set  # di LOW_INFORMATION_TOKENS
    assert "yang" not in tokens_set     # di LOW_INFORMATION_TOKENS


# ==========================================
# TEST 3: EXCLUSION CLUE BUILT
# ==========================================

def test_clarification_exclusion_built(manager: ClarificationStateManager):
    """
    [UNIT] excluded_tokens non-empty → 1 EXCLUSION clue strength 1.0.

    User bilang "yang penting bukan cpp" → excluded_tokens=["cpp"].
    Expected: 1 EXCLUSION clue dengan strength 1.0 (hard signal).
    """
    clarification = _make_clarification(
        combined_text="lanjut bisnis kopi",
        excluded_tokens=["cpp", "programming"],
    )

    clues = manager.build_structured_clues(clarification=clarification)

    print(f"\nEXCLUSION CLUE:")
    print(f"  total clues: {len(clues)}")
    for c in clues:
        print(f"    - type={c.clue_type.value} source={c.source} "
              f"tokens={c.tokens} strength={c.strength}")

    # Filter EXCLUSION
    exclusion_clues = [c for c in clues if c.clue_type == ClueType.EXCLUSION]
    assert len(exclusion_clues) == 1

    excl = exclusion_clues[0]
    assert excl.source == "user_negation"
    assert excl.strength == 1.0  # hard signal
    assert set(excl.tokens) == {"cpp", "programming"}


# ==========================================
# TEST 4: ANTI-KONTRADIKSI
# ==========================================

def test_clarification_exclusion_not_in_positive(manager: ClarificationStateManager):
    """
    [UNIT] Token yang di-exclude TIDAK boleh muncul di POSITIVE clue.

    Skenario: user bilang "bisnis kopi yang penting bukan cpp"
        - combined_text: "bisnis kopi yang penting bukan cpp"
        - excluded_tokens: ["cpp"]

    Expected:
        - 1 EXCLUSION clue dengan ["cpp"]
        - 1 POSITIVE clue dengan meaningful tokens
        - "cpp" TIDAK ada di POSITIVE clue tokens (anti-kontradiksi)
        - "yang" (low-info) difilter dari POSITIVE
        - "bukan" (negation marker) difilter dari POSITIVE
        - "penting" adalah token substantif (bukan low-info),
          jadi OK jika lolos filter — fokus test adalah anti-kontradiksi,
          bukan filtering menyeluruh terhadap semua kata non-kunci.

    Invariant yang DITEGAKKAN:
        excluded_tokens ∩ POSITIVE_tokens = ∅
    """
    clarification = _make_clarification(
        combined_text="bisnis kopi yang penting bukan cpp",
        excluded_tokens=["cpp"],
    )

    clues = manager.build_structured_clues(clarification=clarification)

    print(f"\nANTI-KONTRADIKSI:")
    for c in clues:
        print(f"  - type={c.clue_type.value} source={c.source} "
              f"tokens={c.tokens}")

    # Pisahkan clue types
    positive_clues = [c for c in clues if c.clue_type == ClueType.POSITIVE]
    exclusion_clues = [c for c in clues if c.clue_type == ClueType.EXCLUSION]

    assert len(positive_clues) == 1
    assert len(exclusion_clues) == 1

    pos_tokens = set(positive_clues[0].tokens)
    excl_tokens = set(exclusion_clues[0].tokens)

    # EXCLUSION harus mengandung "cpp"
    assert "cpp" in excl_tokens

    # [KUNCI] POSITIVE TIDAK boleh mengandung token yang di-exclude (anti-kontradiksi)
    assert "cpp" not in pos_tokens, (
        "Token yang di-exclude user tidak boleh muncul di POSITIVE clue"
    )

    # Invariant yang lebih kuat: intersection harus kosong
    assert pos_tokens.intersection(excl_tokens) == set(), (
        f"Anti-kontradiksi dilanggar: overlap={pos_tokens.intersection(excl_tokens)}"
    )

    # POSITIVE harus punya meaningful tokens (bisnis, kopi)
    assert "bisnis" in pos_tokens
    assert "kopi" in pos_tokens

    # Low-info tokens difilter
    assert "yang" not in pos_tokens
    assert "bukan" not in pos_tokens  # negation marker

    # CATATAN: "penting" TIDAK difilter karena merupakan token substantif
    # (bukan di LOW_INFORMATION_TOKENS). Ini behavior yang benar —
    # test ini fokus pada anti-kontradiksi, bukan exhaustive filtering.


# ==========================================
# TEST 5: LOW-INFO FILTERING
# ==========================================

def test_clarification_low_info_filtered(manager: ClarificationStateManager):
    """
    [UNIT] Clarification dengan HANYA low-info tokens → 0 POSITIVE clue.

    Input: "saya yang bagaimana tentang itu"
    Semua tokens adalah low-information → harus difilter.

    Expected: 0 POSITIVE clue (atau clue dengan tokens kosong).
    EXCLUSION clue tetap bisa ada jika excluded_tokens non-empty.
    """
    # Semua tokens low-info (di LOW_INFORMATION_TOKENS config)
    clarification = _make_clarification(
        combined_text="saya yang bagaimana tentang itu",
        excluded_tokens=[],
    )

    clues = manager.build_structured_clues(clarification=clarification)

    print(f"\nLOW-INFO FILTER:")
    print(f"  total clues: {len(clues)}")
    for c in clues:
        print(f"    - type={c.clue_type.value} tokens={c.tokens}")

    # Filter POSITIVE
    positive_clues = [c for c in clues if c.clue_type == ClueType.POSITIVE]

    # Tidak boleh ada POSITIVE clue dengan tokens (bisa 0 clue, atau clue kosong)
    # Implementasi bisa return 0 clue ATAU 1 clue dengan tokens=[]
    if len(positive_clues) > 0:
        # Jika ada clue, tokens harus kosong (filter membuang semua)
        assert len(positive_clues[0].tokens) == 0
    else:
        # Tidak ada clue sama sekali juga OK
        pass

    # Verifikasi: tidak ada token low-info yang lolos
    all_positive_tokens: set = set()
    for c in positive_clues:
        all_positive_tokens.update(c.tokens)

    # Token low-info tidak boleh ada di POSITIVE clues
    low_info_examples = {"saya", "yang", "bagaimana", "tentang", "itu"}
    overlap = all_positive_tokens.intersection(low_info_examples)
    assert len(overlap) == 0, (
        f"Low-info tokens lolos ke POSITIVE clue: {overlap}"
    )


# ==========================================
# [END OF CLARIFICATION TO ASSOCIATION TEST SUITE]
# ==========================================
