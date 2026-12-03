"""
models.py
Kontrak Data & State Machine untuk Hybrid Fragmented Compressed Memory (HF-CM).

File ini mendefinisikan bentuk data yang dipertukarkan antar-layer.
ATURAN MUTLAK: Semua pertukaran data harus menggunakan Pydantic models di bawah ini.

[HIERARCHICAL FRAGMENT EXPANSION]
Fragment bukan lagi daftar datar di bawah TopicKey. Fragment adalah NODE HIERARKIS
yang memiliki identitas bagian sendiri (fragment_key), helper description sendiri,
parent, depth, dan hubungan lintas-key.

    TOPIC KEY: Bisnis Kopi
        │
        ├── [depth 0] Pembukaan Bisnis Kopi
        ├── [depth 1] Modal Bisnis Kopi
        │       ├── [depth 2] Modal Murah vs Mahal
        │       └── [depth 2] Harga Pasaran Terkini
        └── [depth 1] Lokasi Usaha

Helper Description mengalir ke ATAS (bukan payload):
    CHILD HELPER → PARENT AGGREGATE → ANCESTOR → ROOT → TOPIC KEY HELPER

Exact memory tetap lossless di payload. Yang naik hanya representasi ringkas.

[ASSOCIATION EXPANSION - Batch A1]
Layer kontrak data diperluas untuk mendukung:
    - ResponseMetadata dari LLM (identitas fragment ditentukan LLM)
    - MetadataValidationResult (partial-valid metadata)
    - TopicRouteResult (local-first routing)
    - AssociationClue (structured positive/negative/exclusion clues)
    - AssociationTarget (cross-topic & cross-fragment associations)
    - DominantAssociation (PRIMARY / SECONDARY source ranking)
    - AssociationAnalysis (output lengkap AssociationEngine)
    - GraphNodeType (explicit typing untuk graph traversal masa depan)

Prinsip:
    Ownership   = topic_key_id (single)
    Hierarchy   = parent_fragment_id + depth
    Association = many targets (cross-topic, cross-fragment)
    Dominance   = PRIMARY vs SECONDARY sources

[BATCH F] GRAPH NODE TYPE FIELDS
MemoryGraphEdge kini memiliki field source_node_type & target_node_type
(optional, default None) untuk membedakan apakah node adalah TopicKey
atau Fragment. Ini penting untuk association edges lintas tipe node.
Backward compat dijaga: field opsional, call-sites existing tidak perlu diubah.
Storage migration (ALTER TABLE) dilakukan terpisah di storage.py Batch F Part 2.

[BATCH N] ASSOCIATION CLUE TARGET BINDING
AssociationClue kini memiliki field opsional untuk resolved target:
    - resolved_target_id: ID target yang berhasil di-resolve dari hint
    - resolved_target_type: GraphNodeType dari target

Ini memungkinkan metadata hint (primary_topic_hint, related_topic_hints,
related_fragment_hints) tidak sekadar menambah token ke clue pool,
tetapi benar-benar terikat ke target spesifik yang tervalidasi.
Backward compat: kedua field opsional, default None.

[BATCH M] PERSISTENCE DOMINANCE
AssociationRecord adalah model persistence untuk dominance ranking.
Berbeda dari MemoryGraphEdge (yang menyimpan relationship) dan
DominantAssociation (yang transient di RAM), AssociationRecord
disimpan permanen di DB untuk memungkinkan:
    - Rekonstruksi dominance tanpa recompute
    - Audit trail provenance fragment
    - Evolution tracking via analysis_version
    - Re-run normalisasi dengan formula baru (via raw_score preserved)

Satu fragment dapat memiliki N AssociationRecords (satu per dominant source).

[BATCH O] NEGATION SCOPE PRESERVATION
AssociationClue kini memiliki field opsional untuk negation scope metadata:
    - negation_marker: marker yang memicu negasi ("bukan", "jangan", dll)
    - scope_round: clarification round asal scope (None = direct input)
    - scope_status: lifecycle status ("ACTIVE", "RESOLVED", "EXPIRED")

Ini memungkinkan AssociationEngine membedakan:
    - "Bukan topik C++" (topic exclusion, scope=clarification)
    - "Programnya bukan menggunakan C++" (attribute negation)
    - "Bukan tidak menggunakan C++" (double negation — jangan di-exclude)

Scope lifecycle:
    - ACTIVE: masih berlaku untuk context saat ini
    - RESOLVED: sudah terjawab oleh input berikutnya
    - EXPIRED: sudah kadaluwarsa (e.g. pindah sesi, TTL habis)

Backward compat: semua field opsional, default values.

[BATCH L.7] TRUE DOMINANCE CALIBRATION
DominantAssociation mempertahankan kontrak kalibrasi lintas-formula:
    - raw_score            : skor mentah dari formula asal (pre-calibration)
    - contribution_score   : normalized score (setelah kalibrasi, dipakai ranking)
    - evidence_families    : keluarga bukti yang mendukung (LEXICAL/CONTEXTUAL/RELATIONAL)
    - evidence_sources     : channels yang mendeteksi (primary/parent/composite/association)
    - evidence_confidence  : tingkat keyakinan terhadap bukti pendukung
    - contribution_traces  : provenance per jalur (raw + calibrated + support)

[L.7 AUDIT] Dua tambahan untuk memenuhi kontrak dokumentasi:

1. evidence_confidence (BUKAN normalized_score)
   Definisi eksplisit: rata-rata nilai support dari evidence yang lolos
   threshold validasi. Mengukur KUALITAS BUKTI, bukan besaran kontribusi.

   Perbedaan peran:
       contribution_score  = seberapa besar kontribusi (setelah kalibrasi)
       evidence_confidence = seberapa yakin kita terhadap bukti pendukung

   Contoh: kandidat dengan 1 evidence kuat (support 0.90) memiliki
   evidence_confidence = 0.90, tetapi contribution_score bisa lebih rendah
   karena single-family penalty. Keduanya TIDAK boleh disamakan.

2. contribution_traces (provenance per jalur)
   Ketika satu sumber ditemukan melalui beberapa jalur (parent + composite
   + association), setiap jalur menggunakan FORMULA BERBEDA. Deduplication
   mengambil MAX, tetapi asal setiap kontribusi harus tetap dapat ditelusuri.

   SourceContributionTrace menyimpan per jalur:
       - source_channel   : nama jalur ("primary"/"parent"/"composite"/"association")
       - raw_score        : skor mentah dari formula jalur tersebut
       - calibrated_score : setelah source-specific calibration
       - evidence_families: families yang didukung jalur ini
       - evidence_support : nilai support per evidence name

   evidence_support dipakai untuk independence check yang memeriksa BUKTI
   AKTUAL per jalur, bukan sekadar jumlah jalur dan jumlah family.

[L.7 AUDIT ITEM 6] COMPOSITE MASUK KONTRAK KALIBRASI YANG SAMA
FragmentSourceContribution kini menyerahkan basis overlap secara eksplisit:
    - base_overlap_score : max(token_ratio, helper_ratio) SEBELUM bonus & cap
    - evidence_support   : nilai aktual per evidence yang lolos threshold

Alasan perbaikan:
    contribution_score = min(1.0, base_overlap + CROSS_TOPIC_CONTRIBUTION_BONUS)

    Karena ada cap min(1.0, ...), downstream TIDAK DAPAT merekonstruksi
    basis overlap dengan mengurangi bonus. Contoh kehilangan informasi:
        overlap 0.95 + bonus 0.15 → capped 1.0
        strip 0.15 → 0.85  (SALAH, overlap asli 0.95)

    Dengan base_overlap_score, kalibrasi membaca basis langsung tanpa
    menebak. contribution_score TETAP tidak berubah sehingga composite
    detection threshold dan sorting tidak bergeser.

[L.7 AUDIT KEDUA — ITEM 1] ASSOCIATION MENYERAHKAN SUPPORT AKTUAL
AssociationTarget kini memiliki evidence_support: dict[str, float].

Masalah yang diperbaiki:
    Sebelumnya AssociationTarget hanya menyimpan evidence: list[str]
    (nama tanpa nilai). Akibatnya dominance mengisi support dengan proxy:

        support = {name: target.score for name in target.evidence}

    Semua evidence mendapat angka yang SAMA, yaitu skor akhir association
    yang sudah tercampur cross-topic bonus, clue adjustment, dan exclusion
    penalty. Padahal nilai aktual bisa sangat berbeda:

        target.score      = 0.80  (skor akhir)
        token overlap     = 0.70
        helper overlap    = 0.45
        co-occurrence     = 0.90
        clue adjustment   = +0.10

    Proxy menghapus perbedaan itu, sehingga:
      - independence check menerima data tidak akurat
      - evidence_confidence dihitung dari angka yang bukan dukungan aktual
      - trace association tidak setara kualitasnya dengan trace
        primary / parent / composite

Dengan evidence_support, jalur association menyerahkan nilai per-evidence
yang sudah lolos threshold, setara dengan tiga jalur lainnya.

Backward compat: field opsional, default {}. Existing code yang hanya
baca evidence (nama) tetap bekerja.
"""
from datetime import datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field

# ==========================================
# ENUMS (State & Decision Definitions)
# ==========================================

class PendingStatus(str, Enum):
    ACTIVE = "ACTIVE"         # Menunggu klarifikasi user
    RESOLVED = "RESOLVED"     # Ambiguitas terselesaikan
    PAUSED = "PAUSED"         # User berpindah topik, pending ditunda
    EXPIRED = "EXPIRED"       # Melewati batas waktu/round

class DecisionType(str, Enum):
    CLEAR = "CLEAR"           # Kandidat tunggal yang kuat
    AMBIGUOUS = "AMBIGUOUS"   # Selisih skor terlalu tipis, wajib klarifikasi
    INSUFFICIENT = "INSUFFICIENT" # Bukti terlalu lemah
    NO_MATCH = "NO_MATCH"     # Tidak ada key yang cocok
    NEW_TOPIC = "NEW_TOPIC"   # Topik baru yang eksplisit
    # [ASSOCIATIVE EVIDENCE LOCKING] Dua state baru.
    # Ketiganya TIDAK sama dan tidak boleh diperlakukan sama:
    #   AMBIGUOUS              -> ada beberapa kandidat kuat
    #   INSUFFICIENT_EVIDENCE  -> tidak ada kandidat yang cukup terbukti
    #   CONTRADICTORY_EVIDENCE -> ada kecocokan, tetapi bukti saling bertentangan
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONTRADICTORY_EVIDENCE = "CONTRADICTORY_EVIDENCE"
    # [MEKANISME 2] Continuation Intent Protection.
    #
    # User JELAS meminta melanjutkan sesuatu ("lanjutkan topik sebelumnya"),
    # tetapi sistem tidak punya bukti cukup untuk menentukan APA yang dilanjutkan.
    #
    # Ini BUKAN NO_MATCH dan BUKAN NEW_TOPIC:
    #   NO_MATCH + continuation intent ≠ NEW_TOPIC
    #
    # Konsekuensi persistence: input ini TIDAK boleh menjadi fragment TopicKey baru,
    # dan respons AI-nya juga TIDAK boleh dipersist sebagai fragment TopicKey baru,
    # sampai candidate ditemukan / ambiguity jelas / user eksplisit buka topik baru.
    UNRESOLVED_CONTINUATION = "UNRESOLVED_CONTINUATION"

class MemoryClassification(str, Enum):
    CONTINUE_TOPIC = "CONTINUE_TOPIC"   # Melanjutkan Topic Key aktif
    NEW_TOPIC = "NEW_TOPIC"             # Membentuk cluster topik baru
    # [NEW] Ditambahkan untuk mendukung skenario reaktivasi (Coffee -> C++ -> Coffee)
    REACTIVATE_TOPIC = "REACTIVATE_TOPIC" 
    CLARIFICATION_ONLY = "CLARIFICATION_ONLY" # Hanya kontrol state, tidak masuk memori besar
    DISCARD = "DISCARD"                 # Tidak layak disimpan (noise)

class RelationshipType(str, Enum):
    CONTINUES = "CONTINUES"
    RELATED_TO = "RELATED_TO"
    REFERENCES = "REFERENCES"
    CROSS_SESSION_LINK = "CROSS_SESSION_LINK"

# [NEW] Enum untuk observabilitas rekonstruksi memori (Review Kedua)
class ReconstructionStatus(str, Enum):
    FULL_SUCCESS = "FULL_SUCCESS"       # Semua fragment berhasil didekompresi
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS" # Sebagian fragment gagal (korup/hilang), sebagian berhasil
    FAILED = "FAILED"                   # Tidak ada memori yang berhasil direkonstruksi
    NO_MEMORY_REQUESTED = "NO_MEMORY_REQUESTED" # Tidak ada permintaan memori

# [ASSOCIATIVE EVIDENCE LOCKING] Tier kualitas token.
# "bagaimana" tidak boleh bernilai setara dengan "kopi" atau "Rp50 juta".
class TokenQuality(str, Enum):
    LOW_INFORMATION = "LOW_INFORMATION"       # saya, ingin, bagaimana, tentang
    NORMAL = "NORMAL"                         # token informasi biasa
    TOPIC_SIGNAL = "TOPIC_SIGNAL"             # kopi, bisnis, pointer
    RARE_SIGNAL = "RARE_SIGNAL"               # muncul di sangat sedikit Topic Key
    NUMERIC_IDENTIFIER = "NUMERIC_IDENTIFIER" # rp50, juta, 15, 2023


# [REASONING PURITY] Evidence Family (Prioritas #2).
# Tiga sumber bukti yang benar-benar INDEPENDEN secara epistemik.
# Banyak sinyal dari keluarga yang sama TIDAK dihitung sebagai bukti ganda.
class EvidenceFamily(str, Enum):
    LEXICAL = "LEXICAL"             # Token, Unique Token, Co-occurrence
    CONTEXTUAL = "CONTEXTUAL"       # Helper Description, Temporal, Continuity
    RELATIONAL = "RELATIONAL"       # Graph, Cross-session relationship


# [MEKANISME 5] Jenis node untuk trend navigation.
# Trend dipakai HANYA untuk navigasi/prioritisasi kandidat, BUKAN identitas final.
class TrendNodeType(str, Enum):
    TOPIC_KEY = "TOPIC_KEY"   # "Lanjutkan topik sebelumnya" → top-N TopicKey
    FRAGMENT = "FRAGMENT"     # "Lanjutkan bisnis kopi" → top-N fragment depth tertentu


# [MEKANISME 5] Hasil penempatan fragment baru dalam hierarchy.
class FragmentPlacementKind(str, Enum):
    ROOT = "ROOT"                       # Fragment pertama TopicKey → depth 0
    CHILD = "CHILD"                     # Parent kuat ditemukan → depth parent + 1
    SIBLING = "SIBLING"                 # Tidak ada parent cukup kuat → branch baru
    DEPTH_CAPPED_ATTACH = "DEPTH_CAPPED_ATTACH"  # MAX_DEPTH tercapai → attach, bukan perdalam


# [ASSOCIATION EXPANSION - Batch A1] Graph Node Type.
#
# Enum ini membedakan node graph secara eksplisit:
#   TOPIC_KEY : node adalah TopicKey (key_id)
#   FRAGMENT  : node adalah Fragment (fragment_id)
#
# Dipakai oleh:
#   1. MemoryGraphEdge.source_node_type / target_node_type (Batch F)
#   2. AssociationEngine saat membuat association edges lintas tipe
#   3. Graph traversal masa depan yang perlu membedakan node type
class GraphNodeType(str, Enum):
    TOPIC_KEY = "TOPIC_KEY"   # Node adalah TopicKey (key_id)
    FRAGMENT = "FRAGMENT"     # Node adalah Fragment (fragment_id)


# [ASSOCIATION EXPANSION - Batch A1] Route Type untuk TopicRouter.
#
# Empat kemungkinan hasil routing:
#   ACTIVE_LOCAL_MATCH  → TopicKey aktif cocok (local-first menang)
#   GLOBAL_MATCH        → Topik ditemukan via pencarian global
#   NEW_TOPIC           → Tidak ada yang cocok, topik baru
#   UNRESOLVED          → Continuation intent tapi target tidak jelas
class TopicRouteType(str, Enum):
    ACTIVE_LOCAL_MATCH = "ACTIVE_LOCAL_MATCH"
    GLOBAL_MATCH = "GLOBAL_MATCH"
    NEW_TOPIC = "NEW_TOPIC"
    UNRESOLVED = "UNRESOLVED"


# [ASSOCIATION EXPANSION - Batch A1] Jenis clue terstruktur.
#
# Tiga kategori:
#   POSITIVE  → clue yang mendukung asosiasi ("modal kopi")
#   NEGATIVE  → clue yang melemahkan tapi bukan exclusion ("tidak yakin")
#   EXCLUSION → clue yang MENOLAK asosiasi ("bukan cpp")
#
# Perbedaan NEGATIVE vs EXCLUSION:
#   NEGATIVE   = mengurangi skor asosiasi (soft)
#   EXCLUSION  = menghilangkan kandidat (hard, dari negation scope)
class ClueType(str, Enum):
    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"
    EXCLUSION = "EXCLUSION"


# [ASSOCIATION EXPANSION - Batch A1] Role dalam dominance ranking.
#
# PRIMARY   = sumber asosiatif paling dominan
# SECONDARY = sumber asosiatif pendukung
class AssociationRole(str, Enum):
    PRIMARY = "PRIMARY"
    SECONDARY = "SECONDARY"


# [N.2.4] Status hasil resolusi metadata hint.
# Ini adalah TARGET RESOLUTION STATUS, bukan METADATA VALIDITY.
# Metadata yang valid secara struktur belum tentu berhasil di-resolve.
class HintResolutionStatus(str, Enum):
    RESOLVED = "RESOLVED"       # Hint terikat ke satu target yang valid
    UNRESOLVED = "UNRESOLVED"   # Hint tidak cocok ke target manapun
    AMBIGUOUS = "AMBIGUOUS"     # Kandidat terlalu dekat, jangan pilih paksa


# [N.2.4] Kategori hint sesuai sumbernya di ResponseMetadata.
class HintCategory(str, Enum):
    PRIMARY = "PRIMARY"                     # primary_topic_hint
    RELATED_TOPIC = "RELATED_TOPIC"         # related_topic_hints
    RELATED_FRAGMENT = "RELATED_FRAGMENT"   # related_fragment_hints


# [N.2.4] Metode matching yang menghasilkan resolusi.
class HintMatchMethod(str, Enum):
    EXACT_ID = "EXACT_ID"           # Match persis ID target
    EXACT_TITLE = "EXACT_TITLE"     # Match persis title / fragment_key
    SEMANTIC = "SEMANTIC"           # Semantic scoring 4 evidence
    NONE = "NONE"                   # Tidak ada match


# ==========================================
# LAYER 1: INPUT GATE
# ==========================================

class InputEnvelope(BaseModel):
    """Representasi standar input mentah dari user."""
    input_id: str
    session_id: str
    raw_text: str
    normalized_text: str
    timestamp: datetime
    timezone: str = "Asia/Jakarta"


# ==========================================
# [MEKANISME 1] NEGATION SCOPE
# ==========================================

class NegationScope(BaseModel):
    """
    [MEKANISME 1] Negative evidence dengan SCOPE, bukan sekadar keberadaan kata.

    "bukan cpp"  → marker="bukan", target=["cpp"]   → cpp DIELIMINASI
    "cpp bukan?" → TIDAK menghasilkan scope ini      → cpp TIDAK dieliminasi

    Karena itu negation harus bagian dari signal extraction dengan posisi,
    bukan `if "bukan" in tokens`.
    """
    marker: str                                     # "bukan", "jangan", "kecuali", "bukan topik"
    target_tokens: list[str] = Field(default_factory=list)
    marker_position: int = 0                        # index karakter marker di raw text
    scope_end_position: int = 0                     # batas akhir scope negation
    raw_fragment: str = ""                          # potongan teks yang memicu scope


# ==========================================
# LAYER 3: SIGNAL ANALYSIS
# ==========================================

class SignalProfile(BaseModel):
    """Hasil ekstraksi sinyal dari bahasa manusia."""
    # [NEW] Field diperkuat sesuai Spesifikasi Penguatan
    raw_tokens: list[str] = Field(default_factory=list)
    tokens: list[str] = Field(default_factory=list)
    normalized_tokens: list[str] = Field(default_factory=list)
    unique_terms: list[str] = Field(default_factory=list)
    unique_tokens: list[str] = Field(default_factory=list)
    topic_signals: list[str] = Field(default_factory=list)
    co_occurrence_signals: list[str] = Field(default_factory=list)
    temporal_signals: list[str] = Field(default_factory=list)
    novel_tokens: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    # [ASSOCIATIVE EVIDENCE LOCKING] Kualitas bukti token.
    # token_quality memetakan setiap token unik ke tier-nya.
    token_quality: dict[str, TokenQuality] = Field(default_factory=dict)
    # Token bernilai identitas tinggi (numerik / identifier).
    numeric_tokens: list[str] = Field(default_factory=list)
    # Token yang jarang muncul di seluruh Topic Key.
    rare_tokens: list[str] = Field(default_factory=list)
    # Token fungsional yang tidak boleh mendominasi scoring.
    low_information_tokens: list[str] = Field(default_factory=list)
    # Co-occurrence berbasis window (bukan hanya bersebelahan).
    # Format sama dengan co_occurrence_signals: "token_a↔token_b"
    window_co_occurrence_signals: list[str] = Field(default_factory=list)
    # Kekuatan per pasangan window: "token_a↔token_b" -> bobot ter-decay.
    window_pair_strength: dict[str, float] = Field(default_factory=dict)
    # [MEKANISME 1] Negative / exclusion evidence.
    # Token yang secara eksplisit DITOLAK user ("bukan cpp" → ["cpp"]).
    excluded_tokens: list[str] = Field(default_factory=list)
    # Scope negation lengkap (marker + target + posisi) untuk audit.
    negation_scopes: list[NegationScope] = Field(default_factory=list)
    # [MEKANISME 2] Continuation intent.
    # True jika input meminta MELANJUTKAN memori, bukan membuka topik baru.
    continuation_intent: bool = False
    continuation_markers: list[str] = Field(default_factory=list)
    # [MEKANISME 1] Explicit cancellation / topic switch.
    # "ganti topik", "lupakan", "batal", "bahas yang lain", "C++ saja"
    cancellation_intent: bool = False
    cancellation_markers: list[str] = Field(default_factory=list)

# ==========================================
# LAYER 4: TOPIC KEY ACTIVATION
# ==========================================

class TopicKey(BaseModel):
    """Pintu asosiasi menuju kelompok memori."""
    key_id: str
    title: str
    helper_description: str
    # [NEW] Field diperkuat sesuai Spesifikasi Penguatan
    representative_tokens: list[str] = Field(default_factory=list)
    unique_tokens: list[str] = Field(default_factory=list)
    token_profile: dict[str, int] = Field(default_factory=dict)
    co_occurrence_profile: dict[str, int] = Field(default_factory=dict)
    created_at: datetime
    updated_at: Optional[datetime] = None
    activation_count: int = 0
    related_fragment_ids: list[str] = Field(default_factory=list)
    status: str = "ACTIVE"
    # [MEKANISME 3] Helper Propagation ke TopicKey.
    #
    # helper_description di atas = identitas OWN TopicKey (dibuat saat topik lahir).
    # aggregated_helper_description = ringkasan TERAGREGASI dari root fragments
    # beserta cabang-cabang yang hidup di bawahnya.
    #
    # Dipisah agar:
    #   1. propagasi bisa diaudit (mana own, mana warisan descendant)
    #   2. pertumbuhan bisa dibatasi tanpa merusak identitas asli
    #   3. mutation gate tetap bisa menolak propagasi (low-info input)
    aggregated_helper_description: str = ""
    # Fragment mana saja yang sudah menyumbang ke aggregated helper.
    # Dipakai untuk dedup agar child yang sama tidak menyumbang berulang.
    helper_source_fragment_ids: list[str] = Field(default_factory=list)

# [ASSOCIATIVE EVIDENCE LOCKING] Profil bukti lengkap satu kandidat.
# Tujuannya bukan menyimpan skor, tetapi menjawab:
# "Berapa JENIS bukti yang benar-benar mendukung kandidat ini?"
class EvidenceProfile(BaseModel):
    """Dimensi kedua dari penilaian kandidat: EVIDENCE STRENGTH."""
    token_score: float = 0.0
    description_score: float = 0.0
    co_occurrence_score: float = 0.0
    unique_token_score: float = 0.0
    temporal_score: float = 0.0
    continuity_score: float = 0.0
    graph_score: float = 0.0

    # Berapa jenis bukti yang >= EVIDENCE_SUPPORT_THRESHOLD.
    supporting_evidence_count: int = 0
    # Berapa jenis bukti yang saling bertentangan.
    contradiction_count: int = 0
    # Nama bukti yang mendukung (untuk audit / debugging).
    supporting_evidence_names: list[str] = Field(default_factory=list)
    # Alasan kontradiksi (untuk audit / debugging).
    contradiction_notes: list[str] = Field(default_factory=list)
    # Kekuatan bukti gabungan (0..1), independen dari final_score.
    evidence_strength: float = 0.0
    # True jika satu evidence menyumbang >= EVIDENCE_DOMINANCE_RATIO.
    is_single_signal_dominated: bool = False
    # [REASONING PURITY] Evidence Family (Prioritas #2).
    # Keluarga bukti yang aktif: LEXICAL / CONTEXTUAL / RELATIONAL.
    # 3 sinyal lexical = 1 keluarga, bukan 3 bukti independen.
    active_evidence_families: list[EvidenceFamily] = Field(default_factory=list)
    evidence_family_count: int = 0
    is_single_family_dominated: bool = False
    # Pemetaan sinyal -> keluarga (untuk audit).
    signal_to_family: dict[str, EvidenceFamily] = Field(default_factory=dict)

class CandidateScore(BaseModel):
    """Hasil scoring aktivasi Topic Key."""
    key_id: str
    title: str
    token_score: float = 0.0
    description_score: float = 0.0
    co_occurrence_score: float = 0.0
    continuity_score: float = 0.0
    temporal_score: float = 0.0
    # [NEW] Skor tambahan untuk Unique Token dan Cross-Session Evidence
    unique_token_score: float = 0.0
    cross_session_score: float = 0.0
    final_score: float = 0.0
    # [ASSOCIATIVE EVIDENCE LOCKING] Kandidat WAJIB membawa alasan pemilihannya.
    # graph_score adalah nama kanonik dokumentasi; nilainya selaras dengan
    # cross_session_score (tidak dihitung dua kali).
    graph_score: float = 0.0
    # Dimensi 1 = final_score (relevance). Dimensi 2 = evidence_strength.
    evidence_strength: float = 0.0
    support_count: int = 0
    contradiction_score: float = 0.0
    # Confidence setelah safety cap diterapkan. BUKAN sekadar final_score.
    confidence: float = 0.0
    # Profil bukti lengkap untuk audit.
    evidence_profile: Optional[EvidenceProfile] = None
    # Catatan keputusan (misal: "single-signal capped", "description contradiction").
    evidence_notes: list[str] = Field(default_factory=list)
    # [REASONING PURITY] Evidence Family (Prioritas #2).
    # Jumlah keluarga bukti berbeda yang mendukung kandidat ini.
    # family_support_count=1 + banyak sinyal = bukti TIDAK beragam.
    family_support_count: int = 0
    evidence_families: list[EvidenceFamily] = Field(default_factory=list)
    is_single_family_dominated: bool = False
    # [REASONING PURITY] Continuity Purity (Prioritas #1).
    # turn_continuity_score = "seberapa kuat kandidat ini melanjutkan state aktif"
    # BERBEDA dari continuity_score di evidence profile yang merupakan salah satu
    # komponen final_score. Field ini dipakai untuk relationship_strength fragment.
    turn_continuity_score: float = 0.0
    # [MEKANISME 1] Exclusion evidence.
    # Skor penalti akibat user secara eksplisit menolak kandidat ini
    # ("yang penting bukan topik cpp").
    exclusion_score: float = 0.0
    # Token kandidat yang terkena negation scope user.
    excluded_matched_tokens: list[str] = Field(default_factory=list)
    # True jika kandidat ini sudah dieliminasi dari shortlist klarifikasi.
    is_excluded: bool = False
    # [MEKANISME 3] Skor dari aggregated helper (warisan descendant).
    # Terpisah dari description_score agar terlihat mana bukti own vs warisan.
    aggregated_helper_score: float = 0.0

# ==========================================
# LAYER 6 & 7: FRAGMENTS & PAYLOADS
# ==========================================

class FragmentMetadata(BaseModel):
    """
    Metadata ringan fragment. Dibaca tanpa membuka payload besar.

    [MEKANISME 3 + 5] Fragment adalah NODE HIERARKIS beridentitas.

    IMMUTABILITY CONTRACT:
        model_config frozen=True DIPERTAHANKAN. Ini penjaga integritas
        exact memory. Helper propagation TIDAK memutasi instance ini.
        Alur propagasi:
            parent.model_copy(update={"aggregated_helper_description": ...})
                → instance BARU
                → storage.update_fragment_helper(session, instance_baru)
        Dengan begitu payload reference & content_hash tidak pernah berubah.

    CHILD COUNT:
        TIDAK disimpan sebagai field (spesifikasi butir 1.3).
        child_count adalah DERIVED value:
            COUNT(FragmentDB.parent_fragment_id == fragment_id)
        Storage menyediakan query terindex. Jika nanti di-cache, itu harus
        diperlakukan sebagai cache, bukan sumber kebenaran.
    """
    model_config = ConfigDict(frozen=True) # Immutable setelah dibuat
    
    fragment_id: str
    topic_key_id: str
    session_id: str
    created_at: datetime
    temporal_index: Optional[datetime] = None
    payload_reference: str # Merujuk ke payload_id
    # [NEW] Field diperkuat sesuai Spesifikasi Penguatan
    content_hash: Optional[str] = None
    sequence_index: int = 0
    source_fragment_ids: list[str] = Field(default_factory=list)
    relationship_strength: float = 0.0
    # [NEW] Skor relevansi fragment terhadap query saat ini (untuk Fragment-Level Ranking)
    relevance_score: float = 0.0
    # [CRITICAL FIX] Profil token & co-occurrence independen milik Fragment untuk True Query-to-Fragment Relevance
    token_profile: dict[str, int] = Field(default_factory=dict)
    co_occurrence_profile: dict[str, int] = Field(default_factory=dict)
    # ==========================================
    # [MEKANISME 3] IDENTITAS FRAGMENT SEBAGAI SUBTOPIK
    # ==========================================
    # Nama bagian ini sendiri. BUKAN TopicKey baru.
    # Contoh: "Modal Bisnis Kopi", "Lokasi Usaha", "Modal Murah vs Mahal"
    fragment_key: str = ""
    # Helper description OWN fragment ini — "fragment ini membahas apa?"
    # Diekstrak dari exact text SEBELUM payload dikompres.
    fragment_helper_description: str = ""
    # ==========================================
    # [MEKANISME 5] HIERARCHY STRUCTURE
    # ==========================================
    # Parent eksplisit. None = root/opening fragment.
    parent_fragment_id: Optional[str] = None
    # Kedalaman node. Definisi DIKUNCI:
    #   depth 0 = root / opening
    #   depth 1 = section utama
    #   depth 2 = child spesifik
    #   depth 3 = spesialisasi lebih dalam (hanya jika MAX_FRAGMENT_DEPTH >= 3)
    depth: int = 0
    # ==========================================
    # [MEKANISME 3] HELPER PROPAGATION (child → parent → root → TopicKey)
    # ==========================================
    # Ringkasan helper dari anak-cucu. BOUNDED + DEDUPLICATED.
    # BUKAN append mentah seluruh isi child.
    descendant_helper_evidence: list[str] = Field(default_factory=list)
    # Representasi agregat: own helper + ringkasan descendant terpilih.
    # Inilah yang dipakai retrieval untuk membedakan "Modal Bisnis Kopi"
    # dari "Lokasi Bisnis Kopi" meski keduanya di TopicKey yang sama.
    aggregated_helper_description: str = ""
    # Fragment mana yang sudah menyumbang ke descendant evidence (dedup).
    helper_contributor_ids: list[str] = Field(default_factory=list)
    # ==========================================
    # [MEKANISME 4] CROSS-KEY COMPOSITE
    # ==========================================
    # True jika fragment ini lahir dari >= 2 sumber bermakna yang berbeda.
    # Primary ownership TETAP topic_key_id (single foreign key).
    # Multi-source direpresentasikan lewat source_fragment_ids + graph edges,
    # BUKAN dengan dua primary TopicKey.
    is_composite: bool = False
    # TopicKey asal dari source fragments (derived, untuk audit/navigation).
    source_topic_key_ids: list[str] = Field(default_factory=list)

class CompressedPayload(BaseModel):
    """Memori besar yang dikompresi lossless."""
    model_config = ConfigDict(frozen=True) # Immutable, mencegah korupsi historis
    
    payload_id: str
    compressed_blob: bytes
    checksum: str
    compression_algorithm: str = "zstd"
    original_size: int
    compressed_size: int

# [ASSOCIATIVE EVIDENCE LOCKING] Memori hasil rekonstruksi membawa metadata bukti.
# Context Builder harus mengurutkan berdasarkan kualitas bukti,
# BUKAN sekadar "memori terbaru".
class RetrievedMemory(BaseModel):
    """Exact memory yang sudah direkonstruksi + metadata kualitas bukti."""
    fragment_id: str
    text: str
    timestamp: str
    topic_key_id: str
    # Kualitas bukti fragment-level.
    relevance_score: float = 0.0
    temporal_score: float = 0.0
    graph_score: float = 0.0
    evidence_strength: float = 0.0
    # Penanda apakah fragment cocok persis dengan constraint waktu user.
    exact_temporal_match: bool = False
    # [REASONING PURITY] Fragment Graph Evidence (Prioritas #4).
    # Skor graph dihitung dari edge nyata (CONTINUES / CROSS_SESSION_LINK),
    # BUKAN dari relationship_strength metadata. 0 jika tidak ada edge.
    fragment_graph_score: float = 0.0
    graph_edge_count: int = 0
    graph_path_types: list[str] = Field(default_factory=list)
    # [REASONING PURITY] Temporal Distance Quality (Prioritas #5).
    # Skor berdasarkan kedekatan fragment dengan waktu yang diminta,
    # bukan hanya "apakah masuk range".
    temporal_distance_score: float = 0.0
    temporal_distance_minutes: Optional[float] = None
    # ==========================================
    # [MEKANISME 3] HIERARCHY CONTEXT FRAMING
    # ==========================================
    # Dipakai ContextBuilder untuk membingkai memori sebagai struktur:
    #   TOPIC: Bisnis Kopi
    #   SECTION: Modal Bisnis Kopi (depth 1)
    #   SUBSECTION: Modal Murah vs Mahal (depth 2)
    #   EXACT MEMORY: <text tidak diubah>
    #
    # PENTING: framing ini HANYA metadata. Field `text` di atas tetap
    # exact memory apa adanya — tidak boleh dimodifikasi.
    topic_key_title: str = ""
    fragment_key: str = ""
    fragment_helper_description: str = ""
    parent_fragment_id: Optional[str] = None
    depth: int = 0
    # [MEKANISME 4] Sumber composite (untuk framing "berasal dari A + B").
    source_fragment_ids: list[str] = Field(default_factory=list)
    is_composite: bool = False

# ==========================================
# LAYER 2 & 15: FAST STATE & AMBIGUITY
# ==========================================

class PendingState(BaseModel):
    """
    State sementara untuk menangani ambiguitas dan klarifikasi.

    [MEKANISME 1] Pending bukan lagi "satu pertanyaan → satu jawaban".
    Ia adalah STATE YANG BERKEMBANG:

        original_input
            + clarification_history[0]
            + clarification_history[1]
            + ...
            + negative evidence
            ↓
        combined evidence → re-rank → candidate set MENYEMPIT

    SUMBER KEBENARAN = original_input + clarification_history.
    combined_clarification_text hanyalah CACHE/derived value, bukan source of truth.
    """
    pending_id: str
    session_id: str
    original_input: str
    candidate_keys: list[str]
    candidate_scores: dict[str, float]
    assistant_question: str
    clarification_round: int = 1
    created_at: datetime
    # [NEW] Field diperkuat sesuai Spesifikasi Penguatan
    last_updated_at: Optional[datetime] = None
    status: PendingStatus = PendingStatus.ACTIVE
    temporal_reference: Optional[str] = None
    origin_session_id: Optional[str] = None
    # ==========================================
    # [MEKANISME 1] RECURSIVE AMBIGUITY ACCUMULATION
    # ==========================================
    # Jawaban klarifikasi berurutan (round 1, round 2, ...).
    # Inilah sumber kebenaran akumulasi, bersama original_input.
    clarification_history: list[str] = Field(default_factory=list)
    # DERIVED CACHE: original_input + seluruh history, siap di-extract.
    # Boleh diregenerasi kapan saja dari original_input + history.
    combined_clarification_text: str = ""
    # Kandidat yang dieliminasi oleh negative evidence ("bukan topik cpp").
    excluded_candidate_keys: list[str] = Field(default_factory=list)
    # Token yang ditolak user, dipakai untuk exclusion scoring.
    excluded_tokens: list[str] = Field(default_factory=list)
    # Riwayat penyempitan kandidat per round.
    # Contoh: [[A,B,C], [A,B], [A]] — membuktikan C tidak muncul lagi di round 2.
    candidate_history: list[list[str]] = Field(default_factory=list)


# ==========================================
# [MEKANISME 3] SESSION ACTIVE STATE ("STATE NOW")
# ==========================================

class SessionActiveState(BaseModel):
    """
    [MEKANISME 3] Current Conversational State.

    Ketika percakapan sedang membahas "Bisnis Kopi → Modal Bisnis Kopi",
    sistem tidak perlu selalu membandingkan ulang seluruh kandidat untuk
    setiap kelanjutan lokal.

    TETAPI: active state BUKAN probabilitas permanen.
    Jika evidence menunjukkan "bisnis travel", sistem tetap harus berpindah.
    Active state adalah EVIDENCE KUAT, bukan pengunci.
    """
    session_id: str
    active_topic_key_id: Optional[str] = None
    active_fragment_id: Optional[str] = None
    active_depth: int = 0
    last_updated: Optional[datetime] = None


# ==========================================
# [MEKANISME 5] FRAGMENT PLACEMENT
# ==========================================

class FragmentPlacementResult(BaseModel):
    """
    [MEKANISME 5] Hasil Fragment Placement Analysis.

    Alur:
        New Fragment
            → compare with root/opening context
            → compare with depth-1 fragments
            → find strongest parent candidate
            ├── strong enough  → CHILD (depth parent + 1)
            └── not strong     → SIBLING (branch baru)

    MAX_FRAGMENT_DEPTH adalah HARD STRUCTURAL BOUNDARY.
    Jika parent terbaik sudah di depth maksimum, sistem TIDAK boleh
    menciptakan depth+1. Ia harus DEPTH_CAPPED_ATTACH pada node terdalam
    yang diizinkan.
    """
    kind: FragmentPlacementKind = FragmentPlacementKind.ROOT
    parent_fragment_id: Optional[str] = None
    depth: int = 0
    # Skor parent terbaik dan runner-up (untuk membuktikan margin).
    match_score: float = 0.0
    runner_up_score: float = 0.0
    margin: float = 0.0
    # True jika placement dibatasi oleh MAX_FRAGMENT_DEPTH.
    depth_capped: bool = False
    reason: str = ""
    # Kandidat parent yang dipertimbangkan (untuk audit "bukan sekadar fragment terbaru").
    considered_parent_ids: list[str] = Field(default_factory=list)


class FragmentCandidateScore(BaseModel):
    """
    [MEKANISME 3 + 5] Skor kandidat fragment.

    Dipakai untuk DUA keperluan:
        1. Fragment-level retrieval (query → fragment mana yang relevan)
        2. Hierarchy placement (fragment baru → parent mana yang tepat)

    Memisahkan fragment_key / own helper / aggregated helper / token / cooc
    agar terlihat sumber bukti mana yang memenangkan penempatan.
    """
    fragment_id: str
    fragment_key: str = ""
    topic_key_id: str = ""
    depth: int = 0
    parent_fragment_id: Optional[str] = None
    # Skor per sumber bukti.
    fragment_key_score: float = 0.0
    helper_score: float = 0.0
    aggregated_helper_score: float = 0.0
    token_score: float = 0.0
    co_occurrence_score: float = 0.0
    temporal_score: float = 0.0
    graph_score: float = 0.0
    recency_score: float = 0.0
    final_score: float = 0.0
    # Bukti pendukung (untuk audit).
    supporting_evidence_names: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# ==========================================
# [MEKANISME 4] CROSS-KEY COMPOSITE SOURCE
# ==========================================

class FragmentSourceContribution(BaseModel):
    """
    [MEKANISME 4] Kontribusi satu sumber terhadap respons baru.

    Tidak cukup hanya token overlap. Harus ada:
        evidence threshold + distinct source evidence + contribution strength
    agar semua fragment bertema "kopi" tidak otomatis saling menjadi source.

    [L.7 AUDIT ITEM 6] BASIS OVERLAP DISERAHKAN EKSPLISIT
    Dua field tambahan agar composite masuk kontrak kalibrasi yang sama
    dengan primary / parent / association:

        base_overlap_score : max(token_ratio, helper_ratio) SEBELUM bonus & cap
        evidence_support   : nilai aktual per evidence yang lolos threshold
                             {"token": ..., "helper": ..., "graph": ...}

    Kenapa base_overlap_score diperlukan:
        contribution_score = min(1.0, base_overlap + CROSS_TOPIC_CONTRIBUTION_BONUS)

        Adanya cap min(1.0, ...) membuat downstream TIDAK BISA
        merekonstruksi basis overlap dengan mengurangi bonus:
            overlap 0.95 + bonus 0.15 → capped 1.0
            strip 0.15 → 0.85  (SALAH, overlap asli 0.95)

        Dengan basis yang diserahkan langsung, kalibrasi tidak menebak.

    Kenapa evidence_support diperlukan:
        Independence check harus memeriksa BUKTI AKTUAL per jalur, bukan
        sekadar jumlah jalur dan jumlah family. Nilai per-evidence ini
        memungkinkan perbandingan antar jalur (composite vs parent vs
        association) untuk menentukan apakah bukti benar-benar independen.

    Catatan token pool:
        Composite menilai overlap terhadap resp_tokens (jawaban AI),
        sedangkan primary/parent menilai terhadap signal_tokens (identitas
        fragment). Perbedaan ini dicatat pada trace, tidak dihilangkan.

    Backward compat:
        contribution_score TIDAK berubah. Ia tetap dipakai untuk composite
        detection threshold dan sorting, sehingga perilaku deteksi tidak
        bergeser. Kedua field baru opsional dengan default.
    """
    fragment_id: str
    topic_key_id: str = ""
    fragment_key: str = ""
    contribution_score: float = 0.0
    supporting_evidence_names: list[str] = Field(default_factory=list)
    # True jika sumber ini berasal dari TopicKey berbeda dari primary.
    is_cross_topic: bool = False
    # [L.7 AUDIT ITEM 6] Basis overlap murni SEBELUM cross-topic bonus & cap.
    # Diserahkan agar kalibrasi tidak perlu merekonstruksi dengan pengurangan.
    base_overlap_score: float = 0.0
    # [L.7 AUDIT ITEM 6] Nilai support aktual per evidence yang lolos threshold.
    # Dipakai untuk independence check dan evidence_confidence.
    evidence_support: dict[str, float] = Field(default_factory=dict)
    # [L.7 AUDIT KETIGA ITEM 1] Identitas KONKRET bukti per evidence name.
    # evidence_support menyimpan nama + angka; field ini menyimpan ISI bukti.
    # Contoh: {"token": ["modal", "usaha"], "helper": ["perencanaan"]}
    # Basis composite adalah resp_tokens, jadi term di sini berasal dari
    # irisan resp_tokens dengan token/helper fragment. Sorted untuk
    # perbandingan deterministik antar jalur.
    evidence_terms: dict[str, list[str]] = Field(default_factory=dict)

class CompositeSourceAnalysis(BaseModel):
    """
    [MEKANISME 4] Hasil deteksi multi-source response.

    Jika >= 2 sumber benar-benar berkontribusi:
        source_fragment_ids = [A, B, ...]
        + graph edges A → NewFragment, B → NewFragment

    Primary TopicKey TETAP SATU (ownership tidak dipecah).
    """
    is_composite: bool = False
    sources: list[FragmentSourceContribution] = Field(default_factory=list)
    source_fragment_ids: list[str] = Field(default_factory=list)
    distinct_topic_count: int = 0
    primary_topic_key_id: Optional[str] = None
    reason: str = ""


# ==========================================
# [MEKANISME 3] HELPER PROPAGATION RESULT
# ==========================================

class HelperPropagationResult(BaseModel):
    """
    [MEKANISME 3] Audit propagasi helper child → parent → root → TopicKey.

    Yang naik BUKAN seluruh isi child, melainkan representasi ringkas,
    terkontrol, deduplicated, dengan batas panjang dan jumlah kontribusi.
    """
    propagated: bool = False
    updated_fragment_ids: list[str] = Field(default_factory=list)
    updated_topic_key_id: Optional[str] = None
    contributions_added: int = 0
    contributions_deduplicated: int = 0
    # True jika ada kontribusi dipotong karena batas panjang/jumlah.
    truncated: bool = False
    # Kedalaman rantai propagasi yang benar-benar dilalui.
    chain_depth: int = 0
    reason: str = ""


# ==========================================
# [MEKANISME 5] TREND NAVIGATION
# ==========================================

class TrendCandidate(BaseModel):
    """
    [MEKANISME 5] Kandidat navigasi berbasis aktivitas cabang.

    Dipakai HANYA ketika user meminta continuation tanpa menunjuk bagian spesifik:
        "Lanjutkan topik sebelumnya"  → TOPIC_KEY candidates
        "Lanjutkan bisnis kopi"       → FRAGMENT candidates (depth tertentu)

    SINYAL UTAMA = jumlah anak / fragment (branch richness).
    Recency & temporal hanya bukti TAMBAHAN.

    PENTING: banyak child ≠ pasti maksud user.
    Trend = navigation / candidate prioritization evidence,
            BUKAN final topic identity.
    """
    node_id: str
    node_type: TrendNodeType = TrendNodeType.TOPIC_KEY
    label: str = ""
    helper_description: str = ""
    depth: int = 0
    parent_fragment_id: Optional[str] = None
    # Sinyal utama.
    child_count: int = 0
    fragment_count: int = 0
    # Sinyal tambahan.
    recency_score: float = 0.0
    temporal_score: float = 0.0
    evidence_score: float = 0.0
    # Skor komposit untuk ranking.
    trend_score: float = 0.0
    # Apakah node ini masih bisa di-expand (depth < MAX_FRAGMENT_DEPTH).
    expandable: bool = True


# ==========================================
# [MEKANISME 1] CLARIFICATION ACCUMULATION VALUE OBJECT
# ==========================================

class ClarificationAccumulation(BaseModel):
    """
    [MEKANISME 1] Paket evidence klarifikasi yang dikirim ke RetrievalEngine.

    Retrieval tidak boleh hanya menganalisis jawaban terakhir.
    "yang rencana kopi" sendiri terlalu miskin bukti; ia harus dibaca bersama
    "lanjutkan topik kopi kemarin".
    """
    original_input: str = ""
    clarification_history: list[str] = Field(default_factory=list)
    combined_text: str = ""
    excluded_tokens: list[str] = Field(default_factory=list)
    excluded_candidate_keys: list[str] = Field(default_factory=list)
    negation_scopes: list[NegationScope] = Field(default_factory=list)
    round_number: int = 0
    # Kandidat yang masih kompetitif dari round sebelumnya (untuk narrowing).
    retained_candidate_keys: list[str] = Field(default_factory=list)


# ==========================================
# LAYER 13: GRAPH RELATIONSHIPS
# ==========================================

class MemoryGraphEdge(BaseModel):
    """
    Hubungan antar node dalam graf memori.

    [BATCH F] Ditambahkan field source_node_type dan target_node_type
    (opsional, default None) untuk membedakan apakah node adalah
    TopicKey atau Fragment.

    Backward compatibility:
        Kedua field bersifat OPTIONAL dengan default None. Call-sites existing
        (memory_engine._persist_memory, test suites) yang membuat edge tanpa
        field baru tetap berjalan — field akan terisi None.

    Migration path:
        - storage.py Batch F Part 2 akan ALTER TABLE graph_edges untuk
          menambahkan kolom source_node_type dan target_node_type.
        - Call-sites baru (Batch G) akan mengisi field eksplisit.
        - Graph traversal masa depan dapat filter by node_type.

    Use cases:
        - FRAGMENT → FRAGMENT : CONTINUES, RELATED_TO, REFERENCES
        - FRAGMENT → TOPIC_KEY: fragment dikaitkan dengan topic lain
        - TOPIC_KEY → FRAGMENT: topic menunjukkan fragment unggulan
        - FRAGMENT → FRAGMENT (cross-key): composite association
    """
    edge_id: str
    # [NEW] Renamed dari source_id/target_id agar eksplisit node-based sesuai Spesifikasi
    source_node_id: str # Bisa TopicKey ID atau Fragment ID
    target_node_id: str
    relationship_type: RelationshipType
    weight: float = 1.0
    # [NEW] Field diperkuat sesuai Spesifikasi Penguatan
    strength: float = 1.0
    evidence: str = ""
    created_at: datetime
    # [BATCH F] Explicit node type untuk kedua ujung edge.
    #
    # None (default) = tipe tidak ditentukan, backward compat behavior.
    # GraphNodeType.TOPIC_KEY = node adalah TopicKey (key_id).
    # GraphNodeType.FRAGMENT = node adalah Fragment (fragment_id).
    #
    # AssociationEngine (Batch E) akan mengisi field ini saat membuat
    # association edges lintas tipe. memory_engine._persist_memory akan
    # mengisi field ini untuk edge struktural (CONTINUES, CROSS_SESSION_LINK,
    # REFERENCES dari composite).
    source_node_type: Optional[GraphNodeType] = None
    target_node_type: Optional[GraphNodeType] = None

# ==========================================
# LAYER 5, 9, 11, 16: ENGINE DECISIONS & I/O
# ==========================================

class EngineDecision(BaseModel):
    """Keputusan yang diambil oleh Decision Gate."""
    decision_type: DecisionType
    selected_key_id: Optional[str] = None
    selected_fragment_ids: list[str] = Field(default_factory=list)
    pending_state: Optional[PendingState] = None
    message: str = ""
    # [ASSOCIATIVE EVIDENCE LOCKING] Keputusan harus bisa diaudit.
    confidence: float = 0.0
    support_count: int = 0
    evidence_strength: float = 0.0
    contradiction_score: float = 0.0
    decision_reason: str = ""
    # [REASONING PURITY] Evidence Family (Prioritas #2).
    family_support_count: int = 0
    evidence_families: list[EvidenceFamily] = Field(default_factory=list)
    # [MEKANISME 1] Kandidat yang dieliminasi oleh negative evidence.
    excluded_candidate_keys: list[str] = Field(default_factory=list)
    # [MEKANISME 2] Intent melanjutkan terdeteksi pada input ini.
    continuation_intent: bool = False
    # [MEKANISME 5] Kandidat navigasi saat continuation tanpa target spesifik.
    trend_candidates: list[TrendCandidate] = Field(default_factory=list)

class ModelRequest(BaseModel):
    """Konteks yang dirakit untuk dikirim ke Model API."""
    system_context: str = ""
    past_memory: str = ""
    current_user_message: str

class ModelResponse(BaseModel):
    """
    Respons dari Model API.

    [ASSOCIATION EXPANSION - Batch A1]
    Ditambahkan field internal_metadata yang berisi ResponseMetadata
    dari LLM. Field ini optional dengan default None untuk backward
    compat dengan FakeLLMClient existing.

    Alur yang diharapkan:
        LLM.generate(request)
            → response_text
            → internal_metadata (jika provider mendukung)

    Jika internal_metadata None atau invalid, memory_engine akan
    fallback ke heuristic FragmentIdentityExtractor (Batch 2).
    """
    response_text: str
    tokens_used: int = 0
    # [ASSOCIATION EXPANSION - Batch A1] Metadata internal dari LLM.
    # None jika provider tidak mendukung structured metadata.
    # Akan divalidasi oleh ResponseMetadataValidator di response_metadata.py.
    internal_metadata: Optional["ResponseMetadata"] = None

class TurnAnalysisResult(BaseModel):
    """Hasil analisis apakah turn baru layak menjadi memori."""
    classification: MemoryClassification
    continuity_score: float = 0.0
    new_topic_score: float = 0.0
    active_topic_key_id: Optional[str] = None
    # [ASSOCIATIVE EVIDENCE LOCKING] EVIDENCE BEFORE MUTATION.
    # Field ini yang menentukan boleh/tidaknya token_profile, co_occurrence,
    # dan helper_description milik Topic Key diperbarui.
    evidence_strength: float = 0.0
    support_count: int = 0
    contradiction_score: float = 0.0
    mutation_allowed: bool = True
    description_update_allowed: bool = True
    mutation_reason: str = ""
    # [REASONING PURITY] Continuity Purity (Prioritas #1).
    # turn_continuity_score menjawab: "seberapa kuat turn ini melanjutkan
    # state aktif?" — BERBEDA dari continuity_score kandidat.
    # Inilah nilai yang dipersist ke relationship_strength fragment.
    turn_continuity_score: float = 0.0
    # Sumber bukti continuity (untuk audit: "overlap", "history", "fragments").
    continuity_evidence_sources: list[str] = Field(default_factory=list)
    # [MEKANISME 2] Continuation Intent Protection.
    continuation_intent: bool = False
    # True jika continuation intent ada TAPI target tidak teridentifikasi.
    # Konsekuensi: JANGAN persist fragment TopicKey baru.
    unresolved_continuation: bool = False
    # [MEKANISME 3] Active fragment state yang dipakai sebagai evidence.
    active_fragment_id: Optional[str] = None
    active_depth: int = 0

class EngineResult(BaseModel):
    """Output final dari Global Orchestrator (Layer 16) ke User/App."""
    assistant_response: str
    decision: EngineDecision
    retrieved_memory_ids: list[str] = Field(default_factory=list)
    active_topic_key_id: Optional[str] = None
    persistence_status: str = "SUCCESS" # SUCCESS, FAILED, SKIPPED
    # [NEW] Status observabilitas rekonstruksi memori persis (Review Kedua)
    reconstruction_status: ReconstructionStatus = ReconstructionStatus.NO_MEMORY_REQUESTED
    # [ASSOCIATIVE EVIDENCE LOCKING] Memori terstruktur dengan metadata bukti.
    # retrieved_memory_ids tetap dipertahankan untuk kompatibilitas.
    retrieved_memories: list[RetrievedMemory] = Field(default_factory=list)
    # Ringkasan bukti untuk transparansi / debugging.
    evidence_summary: str = ""
    # [ASSOCIATIVE EVIDENCE LOCKING] SELURUH kandidat, termasuk yang DITOLAK.
    # Tanpa ini, pemanggil hanya bisa melihat pemenang dan tidak bisa menjawab
    # "KENAPA memori B tidak dipilih" (Dokumentasi butir 4: kandidat harus
    # membawa alasan pemilihannya). Setiap entri membawa support_count,
    # contradiction_score, confidence, dan evidence_notes.
    candidates: list[CandidateScore] = Field(default_factory=list)
    # [REASONING PURITY] Ringkasan kemurnian reasoning (untuk audit/debug).
    reasoning_purity_summary: str = ""
    # [FIX — Batch D] Continuity Purity observability.
    #
    # Nilai turn_continuity_score AKTUAL yang dihitung saat turn ini diproses,
    # dan yang dipersist ke fragment.relationship_strength.
    #
    # Kenapa perlu di-expose:
    #   Menghitung ulang nilai ini SETELAH persist tidak menghasilkan angka yang
    #   sama, karena 3 inputnya sudah berubah state:
    #     1. token_profile TopicKey sudah diperbarui dengan token turn ini
    #     2. history_ratio berubah karena fragment baru sudah masuk window
    #     3. active_frag_rel mengambil fragment terbaru — yaitu fragment yang
    #        sedang diuji sendiri (self-reference)
    #
    #   Dengan field ini, invariant "relationship_strength == turn_continuity"
    #   dapat diverifikasi langsung tanpa rekonstruksi ulang.
    turn_continuity_score: float = 0.0
    # Sumber bukti continuity untuk audit: "overlap", "history", "fragments",
    # "-novelty(0.20)", "-contradiction(0.15)".
    continuity_evidence_sources: list[str] = Field(default_factory=list)
    # ==========================================
    # [MEKANISME 3] ACTIVE FRAGMENT STATE
    # ==========================================
    active_fragment_id: Optional[str] = None
    active_depth: int = 0
    # ==========================================
    # [MEKANISME 5] HIERARCHY PLACEMENT
    # ==========================================
    # Fragment yang baru dibuat pada turn ini (jika ada).
    created_fragment_id: Optional[str] = None
    fragment_placement: Optional[FragmentPlacementResult] = None
    # ==========================================
    # [MEKANISME 3] HELPER PROPAGATION
    # ==========================================
    helper_propagation: Optional[HelperPropagationResult] = None
    # ==========================================
    # [MEKANISME 4] COMPOSITE MULTI-SOURCE
    # ==========================================
    composite_analysis: Optional[CompositeSourceAnalysis] = None
    # ==========================================
    # [MEKANISME 5] TREND NAVIGATION
    # ==========================================
    trend_candidates: list[TrendCandidate] = Field(default_factory=list)
    # ==========================================
    # [MEKANISME 1] CLARIFICATION ACCUMULATION
    # ==========================================
    clarification_round: int = 0
    clarification_history: list[str] = Field(default_factory=list)
    excluded_candidate_keys: list[str] = Field(default_factory=list)
    # ==========================================
    # [MEKANISME 2] CONTINUATION PROTECTION
    # ==========================================
    continuation_intent: bool = False
    # ==========================================
    # [ASSOCIATION EXPANSION - Batch A1]
    # ==========================================
    # Hasil routing topik (local-first vs global).
    topic_route: Optional["TopicRouteResult"] = None
    # Hasil analisis asosiasi (cross-topic & cross-fragment).
    association_analysis: Optional["AssociationAnalysis"] = None
    # Metadata yang divalidasi dari LLM (jika tersedia).
    validated_metadata: Optional["MetadataValidationResult"] = None


# ==========================================
# [ASSOCIATION EXPANSION - Batch A1]
# LAYER 17: RESPONSE METADATA & ASSOCIATION
# ==========================================
#
# Kelompok model baru untuk mendukung mekanisme:
#   - AI-generated response metadata (internal identity)
#   - Local-first topic routing
#   - Cross-topic & cross-fragment associations
#   - Structured clue extraction (POSITIVE / NEGATIVE / EXCLUSION)
#   - Dominance ranking (PRIMARY / SECONDARY sources)
#
# Seluruh model baru ini OPTIONAL dalam konteks existing pipeline.
# memory_engine.py di Batch G akan mulai memanfaatkan model-model ini,
# tetapi 75 test existing tidak terpengaruh karena semua field baru
# memiliki default.
# ==========================================


class ResponseMetadata(BaseModel):
    """
    [ASSOCIATION EXPANSION] Metadata internal yang dihasilkan LLM.

    Ini adalah kontrak untuk structured output dari LLM, di mana LLM
    MENENTUKAN identitas internal fragment SEBELUM respons disimpan,
    bukan sistem menebak identitas itu dari heuristic setelah jawaban
    selesai.

    Field-field:
        fragment_key          : nama bagian yang dipilih LLM (e.g. "Modal Bisnis Kopi")
        helper_description    : ringkasan internal (e.g. "Pembahasan modal awal usaha")
        primary_topic_hint    : topik utama yang dianggap LLM (e.g. "Bisnis Kopi")
        positive_clues        : token/phrase yang mendukung asosiasi
        negative_clues        : token/phrase yang melemahkan asosiasi (soft)
        related_topic_hints   : nama TopicKey lain yang berhubungan
        related_fragment_hints: nama/ID fragment lain yang berhubungan
        confidence            : seberapa yakin LLM dengan metadata ini (0..1)
        metadata_version      : versi kontrak metadata (untuk evolusi aman)

    Kenapa optional di ModelResponse:
        Tidak semua LLM provider mendukung structured output. Jika LLM
        mengembalikan metadata None/malformed, sistem akan fallback ke
        heuristic FragmentIdentityExtractor (Batch 2).
    """
    fragment_key: str = ""
    helper_description: str = ""
    primary_topic_hint: str = ""
    positive_clues: list[str] = Field(default_factory=list)
    negative_clues: list[str] = Field(default_factory=list)
    related_topic_hints: list[str] = Field(default_factory=list)
    related_fragment_hints: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    metadata_version: str = "1"


class MetadataValidationResult(BaseModel):
    """
    [ASSOCIATION EXPANSION] Hasil validasi ResponseMetadata.

    Metadata bisa valid SEBAGIAN:
        - fragment_identity_valid  : fragment_key + helper boleh dipakai
        - topic_hints_valid        : related_topic_hints boleh dipakai
        - fragment_hints_valid     : related_fragment_hints boleh dipakai

    Ini lebih kuat daripada mekanisme all-or-nothing. Jika LLM menghasilkan
    identity yang akurat tapi topic hint salah, identity tetap dipakai.

    is_valid = True jika minimal fragment_identity_valid True.
    rejection_reasons berisi alasan bagian yang ditolak (untuk observability).
    """
    metadata: Optional[ResponseMetadata] = None
    is_valid: bool = False
    fragment_identity_valid: bool = False
    # [N.2.4] Validasi format primary_topic_hint secara terpisah,
    # konsisten dengan topic_hints_valid dan fragment_hints_valid.
    primary_hint_valid: bool = False
    topic_hints_valid: bool = False
    fragment_hints_valid: bool = False
    rejection_reasons: list[str] = Field(default_factory=list)
    # Confidence setelah validasi (bisa lebih rendah dari confidence awal).
    validated_confidence: float = 0.0


# ==========================================
# [N.2.4] METADATA HINT RESOLUTION RESULT
# ==========================================
# Struktur hasil resolusi SATU hint. Menampung apa yang sebelumnya
# dikembalikan sebagai tuple oleh _resolve_hint_semantic:
#     (resolved_id, status, confidence, match_method)
#
# PEMISAHAN KONSEP (dokumentasi N.2.4):
#     METADATA VALIDITY (MetadataValidationResult)
#         = apakah struktur metadata valid (format, confidence, field)
#     TARGET RESOLUTION CONFIDENCE (MetadataHintResolution)
#         = apakah hint menunjuk ke target yang benar
#
# Metadata yang valid secara struktur BELUM TENTU menunjuk ke target
# yang benar. Keduanya tidak boleh dicampurkan.
class MetadataHintResolution(BaseModel):
    """
    [N.2.4] Hasil resolusi satu metadata hint ke target.

    Field:
        original_hint        : teks hint asli
        hint_category        : PRIMARY / RELATED_TOPIC / RELATED_FRAGMENT
        resolved_target_id   : ID target hasil resolusi (None jika tidak)
        resolved_target_type : GraphNodeType target (None jika tidak)
        match_confidence     : confidence matching (0.0 - 1.0)
        match_method         : EXACT_ID / EXACT_TITLE / SEMANTIC / NONE
        resolution_status    : RESOLVED / UNRESOLVED / AMBIGUOUS

    Aturan penting (dokumentasi N.2.4):
        Hint UNRESOLVED / AMBIGUOUS tidak boleh:
            - Membuat TopicKey baru
            - Membuat Fragment baru
            - Memberi bonus berdasarkan partial token overlap
            - Mengubah structural ownership
        Hint hanya boleh memperkuat target yang sudah ditemukan dan
        tervalidasi.
    """
    original_hint: str
    hint_category: HintCategory = HintCategory.PRIMARY
    resolved_target_id: Optional[str] = None
    resolved_target_type: Optional[GraphNodeType] = None
    match_confidence: float = 0.0
    match_method: HintMatchMethod = HintMatchMethod.NONE
    resolution_status: HintResolutionStatus = HintResolutionStatus.UNRESOLVED


class TopicRouteResult(BaseModel):
    """
    [ASSOCIATION EXPANSION] Hasil local-first topic routing.

    Alur routing:
        NEW INPUT
            ↓
        SESSION ACTIVE STATE?
            ├── tidak ada → GLOBAL ROUTING
            └── ada → LOCAL TOPIC EVALUATION
                        ↓
                    score >= ACTIVE_TOPIC_MATCH_THRESHOLD?
                        ├── ya → ACTIVE_LOCAL_MATCH
                        └── tidak → GLOBAL SEARCH
                                        ↓
                                    ranking global
                                        ↓
                                    GLOBAL_MATCH / NEW_TOPIC / UNRESOLVED

    Empat kemungkinan route_type:
        ACTIVE_LOCAL_MATCH  → TopicKey aktif cocok (local-first menang)
        GLOBAL_MATCH        → Topik ditemukan via pencarian global
        NEW_TOPIC           → Tidak ada yang cocok, topik baru
        UNRESOLVED          → Continuation intent tapi target tidak jelas

    Field-field untuk observability:
        selected_topic_key_id : TopicKey yang dipilih (None jika NEW_TOPIC/UNRESOLVED)
        active_topic_score    : skor match dengan active state (0 jika tidak ada active)
        local_attempted       : True jika local evaluation dijalankan
        local_matched         : True jika local match menang
        global_search_performed : True jika global search dijalankan
        reason                : penjelasan singkat keputusan routing
    """
    route_type: TopicRouteType = TopicRouteType.UNRESOLVED
    selected_topic_key_id: Optional[str] = None
    active_topic_score: float = 0.0
    local_attempted: bool = False
    local_matched: bool = False
    global_search_performed: bool = False
    reason: str = ""
    # Kandidat top-3 dari global search (untuk observability).
    global_candidates: list[str] = Field(default_factory=list)


class AssociationClue(BaseModel):
    """
    [ASSOCIATION EXPANSION] Clue terstruktur untuk association analysis.

    ClueType:
        POSITIVE  → mendukung asosiasi ("modal kopi" dari metadata positive_clues)
        NEGATIVE  → melemahkan asosiasi soft ("tidak yakin" dari metadata negative_clues)
        EXCLUSION → menolak asosiasi hard ("bukan cpp" dari negation scope)

    Source bisa:
        "metadata"           : dari ResponseMetadata LLM
        "signal"             : dari SignalProfile user input
        "response"           : dari AI response text
        "composite"          : dari CompositeSourceAnalysis
        "metadata_hint:topic"    : dari resolved related_topic_hints (Batch K.1)
        "metadata_hint:fragment" : dari resolved related_fragment_hints (Batch K.1)
        "metadata_hint:primary"  : dari resolved primary_topic_hint (Batch N)
        "user_prompt"        : dari current envelope (Batch K.7)
        "user_clarification" : dari accumulated clarification (Batch K.3)
        "user_negation"      : dari negation scope (Batch K.3)

    Strength menentukan seberapa kuat clue ini mempengaruhi skor asosiasi.

    [BATCH N] TARGET BINDING
    Ditambahkan field opsional untuk resolved target:
        resolved_target_id   : ID target yang berhasil di-resolve dari hint
        resolved_target_type : GraphNodeType dari target

    Jika kedua field ini terisi, clue BUKAN sekadar token yang bisa match
    kandidat mana saja, melainkan benar-benar menunjuk ke target spesifik
    yang sudah tervalidasi. Ini mencegah "token overlap" yang salah arah
    (misalnya hint "Modal Bisnis Kopi" match ke fragment "Modal Awal"
    padahal target sebenarnya adalah fragment spesifik lainnya).

    Backward compat: kedua field opsional, default None. Call-sites
    existing yang tidak set field ini tetap jalan (clue berfungsi sebagai
    token-based boost saja).

    [BATCH O] NEGATION SCOPE PRESERVATION
    Ditambahkan 3 field opsional untuk negation scope metadata:
        negation_marker : marker yang memicu negasi ("bukan", "jangan",
                          "kecuali", "tanpa"). None untuk non-negation clues.
        scope_round   : clarification round asal scope. None = direct input
                        (bukan dari clarification loop).
        scope_status  : lifecycle status — "ACTIVE", "RESOLVED", "EXPIRED".
                        Default "ACTIVE" (backward compat dengan clues existing).

    Scope lifecycle:
        ACTIVE   → masih berlaku, harus di-apply ke association
        RESOLVED → sudah terjawab oleh input berikutnya (bisa di-skip
                   atau dipakai dengan strength rendah)
        EXPIRED  → sudah kadaluwarsa (TTL habis, sesi baru, dll) — skip total

    Manfaat:
        - AssociationEngine bisa skip clues dengan status RESOLVED/EXPIRED
        - Observability: kita tahu dari round mana negation berasal
        - Future enhancement: double-negation detection bisa pakai
          negation_marker + position untuk analisis yang lebih canggih

    Backward compat: semua field opsional, default values tidak mengubah
    behavior clue yang sudah ada (tanpa scope metadata = backward compat
    sama seperti sebelum Batch O).
    """
    clue_type: ClueType = ClueType.POSITIVE
    tokens: list[str] = Field(default_factory=list)
    source: str = ""
    strength: float = 0.0
    # Untuk EXCLUSION clue: target kandidat spesifik yang ditolak.
    rejected_target_ids: list[str] = Field(default_factory=list)
    # [BATCH N] Resolved target (opsional). Jika terisi, clue bound ke target spesifik.
    resolved_target_id: Optional[str] = None
    resolved_target_type: Optional[GraphNodeType] = None
    # [BATCH O] Negation scope metadata (opsional).
    # Hanya diisi untuk EXCLUSION clues yang berasal dari negation scope.
    # Untuk non-negation clues (POSITIVE/NEGATIVE), field ini tetap None.
    negation_marker: Optional[str] = None
    scope_round: Optional[int] = None
    scope_status: str = "ACTIVE"


class AssociationTarget(BaseModel):
    """
    [ASSOCIATION EXPANSION] Target asosiasi (TopicKey atau Fragment).

    target_type: "TOPIC_KEY" atau "FRAGMENT"
    relationship_type: CONTINUES / RELATED_TO / REFERENCES / CROSS_SESSION_LINK
    score: kekuatan asosiasi (0..1)
    evidence: daftar nama evidence yang mendukung ("token", "helper", "graph", "metadata")
    is_cross_topic: True jika target berasal dari TopicKey berbeda dari primary

    Dibedakan dari MemoryGraphEdge:
        AssociationTarget = hasil analisis (sebelum persist)
        MemoryGraphEdge   = record tersimpan di DB (setelah persist)

    [L.7 AUDIT KEDUA — ITEM 1] SUPPORT AKTUAL PER EVIDENCE
    Ditambahkan evidence_support: dict[str, float] agar jalur association
    menyerahkan nilai aktual setiap evidence, bukan hanya nama.

    Masalah yang diperbaiki:
        Tanpa field ini, dominance mengisi support dengan proxy:
            support = {name: target.score for name in target.evidence}

        Semua evidence mendapat angka yang SAMA — yaitu skor akhir yang
        sudah tercampur cross-topic bonus, clue adjustment, dan exclusion
        penalty. Nilai aktual bisa sangat berbeda:

            target.score    = 0.80  (skor akhir)
            token overlap   = 0.70
            helper overlap  = 0.45
            co-occurrence   = 0.90
            clue adjustment = +0.10

        Proxy menghapus perbedaan itu, sehingga independence check dan
        evidence_confidence menerima data yang bukan dukungan aktual.

    Kontrak pengisian:
        - Hanya evidence yang LOLOS threshold validasi yang dimasukkan
        - Nilai adalah skor evidence itu sendiri, BUKAN target.score
        - Contoh: {"token": 0.70, "helper": 0.45, "co_occurrence": 0.90}

    Dengan ini trace association setara kualitasnya dengan trace
    primary / parent / composite.

    Backward compat: field opsional, default {}. Existing code yang hanya
    baca evidence (nama) tetap bekerja.
    """
    target_id: str
    target_type: GraphNodeType = GraphNodeType.FRAGMENT
    score: float = 0.0
    relationship_type: RelationshipType = RelationshipType.RELATED_TO
    evidence: list[str] = Field(default_factory=list)
    is_cross_topic: bool = False
    # Optional: clue yang paling berkontribusi pada asosiasi ini.
    primary_clue: Optional[AssociationClue] = None
    # [L.7 AUDIT KEDUA ITEM 1] Nilai support AKTUAL per evidence name.
    # Hanya evidence yang lolos threshold. BUKAN pengulangan target.score.
    # Dipakai untuk independence check dan evidence_confidence.
    evidence_support: dict[str, float] = Field(default_factory=dict)
    # [L.7 AUDIT KETIGA ITEM 1] Identitas KONKRET bukti per evidence name.
    # Basis association adalah signal_tokens (identitas fragment baru),
    # jadi term di sini berasal dari irisan signal_tokens dengan
    # token/helper/identity target. Sorted untuk perbandingan deterministik.
    # Contoh: {"token": ["bisnis", "kopi"], "helper": ["bisnis", "kopi"]}
    evidence_terms: dict[str, list[str]] = Field(default_factory=dict)

# ==========================================
# [BATCH L.7 AUDIT] SOURCE CONTRIBUTION PROVENANCE
# ==========================================
#
# Ketika satu sumber (TopicKey atau Fragment) ditemukan melalui beberapa
# jalur berbeda, setiap jalur menggunakan FORMULA YANG BERBEDA:
#
#   primary     → max(token_ratio, helper_ratio) atas signal_tokens
#   parent      → max(token_ratio, identity_ratio) atas signal_tokens
#   composite   → max(token_ratio, helper_ratio) atas RESP_TOKENS + cross-topic bonus
#   association → max(token, helper/identity, cooc) + cross-topic bonus + clue adjustment
#
# Deduplication mengambil MAX untuk mencegah double-counting, tetapi
# informasi asal setiap kontribusi TIDAK BOLEH hilang. Model ini
# menyimpan provenance per jalur agar:
#
#   1. Auditor dapat menelusuri jalur mana yang menghasilkan skor tertinggi
#   2. Source-specific calibration dapat diterapkan per jalur (bukan setelah merge)
#   3. Independence check dapat memeriksa BUKTI AKTUAL per jalur,
#      bukan sekadar menghitung jumlah jalur dan jumlah family
#
# Contoh penggunaan:
#   Fragment A ditemukan melalui 3 jalur:
#       traces = [
#           SourceContributionTrace(
#               source_channel="parent",
#               raw_score=0.68,
#               calibrated_score=0.68,
#               evidence_families=[LEXICAL, CONTEXTUAL],
#               evidence_support={"token": 0.68, "identity": 0.60},
#           ),
#           SourceContributionTrace(
#               source_channel="composite",
#               raw_score=0.73,
#               calibrated_score=0.63,   # basis overlap dari composite analyzer
#               evidence_families=[LEXICAL, CONTEXTUAL],
#               evidence_support={"token": 0.63, "helper": 0.55},
#           ),
#       ]
#
# Independence check membandingkan isi evidence_support antar jalur,
# bukan hanya menghitung keunikan nama family.
# ==========================================


class SourceContributionTrace(BaseModel):
    """
    [BATCH L.7 AUDIT] Provenance satu jalur kontribusi ke sumber dominan.

    Satu sumber dapat ditemukan melalui beberapa jalur (primary, parent,
    composite, association). Setiap jalur punya formula berbeda, sehingga
    raw score dan calibrated score harus disimpan TERPISAH per jalur.

    Field:
        source_channel   : nama jalur — "primary" / "parent" / "composite" / "association"
        raw_score        : skor mentah dari formula jalur ini (pre-calibration)
        calibrated_score : skor setelah source-specific calibration
        evidence_families: families yang didukung jalur ini (setelah validasi threshold)
        evidence_support : nilai support per evidence name (untuk independence check)

    Kenapa evidence_support penting:
        Independence check tidak boleh hanya menghitung jumlah jalur dan
        jumlah family. Dua jalur yang sama-sama melaporkan LEXICAL + CONTEXTUAL
        mungkin menggunakan token dan deskripsi yang SAMA → correlated.

        Dengan evidence_support, engine dapat membandingkan nilai aktual:
            parent    : {"token": 0.68, "identity": 0.60}
            composite : {"token": 0.63, "helper": 0.55}
        → kedua jalur mengukur overlap yang mirip → correlated evidence.

        Sebaliknya, dua jalur dengan family sama tetapi nilai bukti berbeda
        dapat dikenali sebagai independen.

    Backward compat: model baru, tidak mengubah model existing.
    """
    source_channel: str  # "primary" / "parent" / "composite" / "association"
    raw_score: float = 0.0
    calibrated_score: float = 0.0
    evidence_families: list[EvidenceFamily] = Field(default_factory=list)
    # Nilai support per evidence name, e.g. {"token": 0.67, "helper": 0.55}
    evidence_support: dict[str, float] = Field(default_factory=dict)
    # [L.7 AUDIT KETIGA ITEM 1] Identitas KONKRET bukti per evidence name.
    # Ini yang memungkinkan independence check membandingkan ISI bukti,
    # bukan hanya nama kategori:
    #   token=["modal"]     vs token=["penjualan"] → BERBEDA → independen
    #   token=["modal"]     vs identity=["modal"]  → SAMA    → correlated
    # Tanpa field ini, dua jalur dengan nama evidence sama selalu dianggap
    # shared meskipun bukti konkretnya tidak beririsan.
    evidence_terms: dict[str, list[str]] = Field(default_factory=dict)

class DominantAssociation(BaseModel):
    """
    [ASSOCIATION EXPANSION] Sumber asosiatif paling dominan.

    Role:
        PRIMARY   = kontributor utama (e.g. score >= 0.7)
        SECONDARY = kontributor pendukung (e.g. score 0.3 - 0.6)

    Margin = score primary - score runner-up.
    Jika margin < DOMINANT_SOURCE_MARGIN (default 0.15), role SECONDARY
    tidak diberikan karena sumber dianggap setara.

    Ini berbeda dari parent_fragment_id:
        parent_fragment_id  = satu structural parent (hierarchy)
        DominantAssociation = banyak associative sources (ranking)

    [BATCH L.7] TRUE CALIBRATION CONTRACT
    Kontrak lengkap yang harus dipertahankan setiap kandidat dominance:

        raw_score            : skor mentah dari formula asal (pre-calibration)
        contribution_score   : normalized score (setelah kalibrasi, dipakai ranking)
        evidence_families    : keluarga bukti yang mendukung (LEXICAL/CONTEXTUAL/RELATIONAL)
        evidence_sources     : channels yang mendeteksi sumber ini
        evidence_confidence  : tingkat keyakinan terhadap bukti pendukung
        contribution_traces  : provenance per jalur (raw + calibrated + support)

    [L.7 AUDIT] evidence_confidence — DEFINISI EKSPLISIT
    evidence_confidence BUKAN normalized_score. Keduanya punya peran berbeda:

        contribution_score  = seberapa BESAR kontribusi (setelah kalibrasi)
        evidence_confidence = seberapa YAKIN kita terhadap bukti pendukung

    Definisi: rata-rata nilai support dari evidence yang LOLOS threshold
    validasi. Nilai ini diturunkan dari bukti aktual, bukan angka arbitrer.

    Contoh perbedaan:
        Kandidat dengan 1 evidence kuat (support 0.90):
            evidence_confidence = 0.90  (bukti kuat)
            contribution_score  = 0.81  (0.90 × 0.90 single-family penalty)

        Kandidat dengan 2 evidence lemah (support 0.25, 0.22):
            evidence_confidence = 0.235 (bukti lemah)
            contribution_score  = 0.25  (0.25 × 1.00 baseline)

    Confidence TIDAK dipengaruhi family diversity factor atau independence
    bonus — itu hanya mempengaruhi contribution_score.

    Akurasi confidence bergantung pada semua jalur mengirim support AKTUAL.
    Karena itu AssociationTarget.evidence_support wajib diisi dengan nilai
    per-evidence, bukan pengulangan skor akhir.

    [L.7 AUDIT] contribution_traces — PROVENANCE PER JALUR
    Deduplication mengambil MAX score, tetapi asal setiap kontribusi tetap
    dapat ditelusuri melalui contribution_traces. Setiap trace menyimpan
    raw_score, calibrated_score, evidence_families, dan evidence_support
    dari jalur tersebut.

    Ini memungkinkan:
        - Audit: jalur mana yang menghasilkan skor tertinggi
        - Independence check: bandingkan bukti aktual antar jalur
        - Re-calibration: hitung ulang dengan formula baru tanpa kehilangan data

    Backward compat:
        - Semua field baru opsional dengan default
        - Existing code yang hanya baca contribution_score tetap bekerja
        - Raw score preservation memungkinkan re-normalization di masa depan
    """
    source_id: str
    source_type: GraphNodeType = GraphNodeType.FRAGMENT
    contribution_score: float = 0.0  # normalized score (setelah kalibrasi L.7)
    role: AssociationRole = AssociationRole.SECONDARY
    # Label untuk observability (fragment_key atau topic title).
    label: str = ""
    # Margin terhadap runner-up (jika role PRIMARY).
    margin_over_runner_up: float = 0.0
    # [BATCH L.7] Raw score sebelum kalibrasi (untuk audit trail).
    raw_score: float = 0.0
    # [BATCH L.7] Evidence families yang mendukung (LEXICAL, CONTEXTUAL, RELATIONAL).
    evidence_families: list[EvidenceFamily] = Field(default_factory=list)
    # [BATCH L.7] Evidence sources / channels yang mendeteksi.
    evidence_sources: list[str] = Field(default_factory=list)
    # [L.7 AUDIT item 1] Tingkat keyakinan terhadap bukti pendukung.
    # Definisi: rata-rata nilai support evidence yang lolos threshold validasi.
    # BUKAN normalized_score — mengukur kualitas bukti, bukan besaran kontribusi.
    evidence_confidence: float = 0.0
    # [L.7 AUDIT item 5] Provenance per jalur sebelum deduplication.
    # Setiap trace menyimpan raw + calibrated + families + support dari satu jalur.
    contribution_traces: list[SourceContributionTrace] = Field(default_factory=list)


class AssociationAnalysis(BaseModel):
    """
    [ASSOCIATION EXPANSION] Hasil lengkap analisis asosiasi.

    Output dari AssociationEngine (Batch D).

    Tiga kategori hasil:
        topic_associations    : list AssociationTarget ke TopicKey lain
        fragment_associations : list AssociationTarget ke Fragment lain
        dominant_sources      : list DominantAssociation (PRIMARY/SECONDARY)

    is_cross_context = True jika ada minimal satu asosiasi lintas TopicKey
    (mirip dengan is_composite di CompositeSourceAnalysis, tapi lebih umum).

    Field-field tambahan:
        positive_clues_used   : clue POSITIVE yang benar-benar terpakai
        negative_clues_used   : clue NEGATIVE yang benar-benar terpakai
        exclusions_applied    : clue EXCLUSION yang diterapkan
        rejected_targets      : target yang ditolak karena exclusion

    Catatan: AssociationAnalysis TIDAK menggantikan CompositeSourceAnalysis.
    CompositeSourceAnalysis fokus pada "apakah respons composite?" (Mekanisme 4).
    AssociationAnalysis fokus pada "dengan apa saja fragment ini berhubungan?"
    (layer baru di atas composite).
    """
    topic_associations: list[AssociationTarget] = Field(default_factory=list)
    fragment_associations: list[AssociationTarget] = Field(default_factory=list)
    dominant_sources: list[DominantAssociation] = Field(default_factory=list)
    is_cross_context: bool = False
    # Audit trail clue usage.
    positive_clues_used: list[AssociationClue] = Field(default_factory=list)
    negative_clues_used: list[AssociationClue] = Field(default_factory=list)
    exclusions_applied: list[AssociationClue] = Field(default_factory=list)
    rejected_targets: list[str] = Field(default_factory=list)
    reason: str = ""


# ==========================================
# [BATCH M] PERSISTENCE DOMINANCE
# ==========================================
#
# Model baru untuk menyimpan hasil dominance ranking secara permanen.
#
# Perbedaan dengan model transient:
#   - DominantAssociation: computed in-memory saat analyze(), tidak persist
#   - AssociationRecord: written ke DB, dapat direkonstruksi tanpa recompute
#
# Perbedaan dengan MemoryGraphEdge:
#   - MemoryGraphEdge: relationship antar node (edges of graph)
#   - AssociationRecord: provenance ranking untuk satu fragment
#     (metadata tentang fragment, bukan edge)
#
# Use cases:
#   1. Rekonstruksi dominance setelah app restart (tanpa re-run AssociationEngine)
#   2. Audit trail provenance fragment (siapa sumber PRIMARY/SECONDARY)
#   3. Evolution tracking: bandingkan hasil dominance dari algorithm versions
#   4. Re-normalization: raw_score tersimpan, bisa dinormalisasi ulang dengan
#      formula baru tanpa kehilangan data asli
#
# Persistence strategy:
#   - association_id (UUID): primary key, enable idempotent save
#   - fragment_id (FK): link ke fragment yang dianalisis
#   - source_id + source_type: polymorphic link ke TopicKey atau Fragment
#   - contribution_score: normalized score (dipakai ranking)
#   - raw_score: pre-normalization score (untuk audit)
#   - role: PRIMARY atau SECONDARY
#   - evidence: list of evidence sources (e.g. ["primary", "composite"])
#   - created_at: waktu pencatatan
#   - analysis_version: versi algoritma dominance (untuk evolution tracking)
#
# Idempotency:
#   - Caller (memory_engine._persist_memory) generate UUID per record
#   - Storage method harus cek existence sebelum insert
#   - Atau gunakan INSERT OR REPLACE dengan unique constraint
#     (fragment_id, source_id, source_type) — hanya 1 record per
#     fragment+source pair, yang terbaru menang
#
# Migration path:
#   - storage.py Batch M.2 akan CREATE TABLE association_records
#   - Index pada (fragment_id), (source_id, source_type), (role)
#   - Backward compat: tabel baru, tidak ganggu existing tables
#
# [L.7 AUDIT NOTE]
#   evidence_confidence dan contribution_traces saat ini hanya tersedia di
#   DominantAssociation (transient). Persistence field tersebut adalah bagian
#   dari Batch M.5 (persistence audit integrity) sesuai roadmap dokumentasi,
#   karena membutuhkan perubahan storage.py (kolom DB baru).
# ==========================================


class AssociationRecord(BaseModel):
    """
    [BATCH M] Persistent dominance record.

    Satu record = satu sumber dominan (PRIMARY atau SECONDARY) untuk
    satu fragment. Satu fragment bisa memiliki banyak AssociationRecords
    (satu per dominant source).

    Field wajib (no default):
        - association_id: UUID unique per record
        - fragment_id: FK ke fragment yang dianalisis
        - source_id: ID sumber kontribusi (TopicKey atau Fragment)
        - source_type: GraphNodeType dari source
        - contribution_score: normalized score (untuk ranking)
        - raw_score: pre-normalization score (untuk audit)
        - role: AssociationRole (PRIMARY atau SECONDARY)
        - created_at: waktu pencatatan

    Field opsional:
        - evidence: list nama evidence sources (default [])
        - label: human-readable label (default "")
        - margin_over_runner_up: margin vs rank berikutnya (default 0.0)
        - analysis_version: versi algoritma (default "1.0")

    Perbedaan dari DominantAssociation (transient):
        - AssociationRecord memiliki raw_score (untuk audit/recompute)
        - AssociationRecord memiliki association_id (unique PK)
        - AssociationRecord memiliki analysis_version (evolution tracking)
        - DominantAssociation hanya computed in-memory saat analyze()

    Perbedaan dari MemoryGraphEdge (relationship):
        - MemoryGraphEdge merepresentasikan hubungan antar node
        - AssociationRecord merepresentasikan ranking provenance
        - Keduanya bisa koeksis: edge untuk graph traversal, record untuk audit

    Contoh penggunaan:
        # Saat fragment baru di-persist:
        records = []
        for dominant in analysis.dominant_sources:
            records.append(AssociationRecord(
                association_id=str(uuid.uuid4()),
                fragment_id=new_fragment_id,
                source_id=dominant.source_id,
                source_type=dominant.source_type,
                contribution_score=dominant.contribution_score,
                raw_score=raw_scores[dominant.source_id],  # from pool
                role=dominant.role,
                evidence=list(evidence_sources[dominant.source_id]),
                label=dominant.label,
                margin_over_runner_up=dominant.margin_over_runner_up,
                created_at=envelope.timestamp,
                analysis_version="1.0",
            ))
        storage.save_association_records(tx, records)

        # Saat reconstruct dominance:
        records = storage.get_dominant_sources_for_fragment(fragment_id)
        primary = [r for r in records if r.role == AssociationRole.PRIMARY]
        secondary = [r for r in records if r.role == AssociationRole.SECONDARY]
    """
    # === PRIMARY KEY ===
    association_id: str  # UUID, unique per record

    # === FOREIGN REFERENCES ===
    fragment_id: str  # FK to fragments.id
    source_id: str    # FK to topic_keys.id OR fragments.id (see source_type)
    source_type: GraphNodeType  # TOPIC_KEY atau FRAGMENT

    # === SCORES ===
    contribution_score: float  # normalized score (0..1), dipakai ranking
    raw_score: float           # pre-normalization score (0..1), untuk audit

    # === RANKING ===
    role: AssociationRole  # PRIMARY atau SECONDARY
    margin_over_runner_up: float = 0.0  # margin vs rank berikutnya

    # === OBSERVABILITY ===
    evidence: list[str] = Field(default_factory=list)  # e.g. ["primary", "composite"]
    label: str = ""  # human-readable (fragment_key atau topic title)

    # === METADATA ===
    created_at: datetime  # waktu pencatatan
    analysis_version: str = "1.0"  # versi algoritma dominance


# Rebuild ModelResponse setelah ResponseMetadata didefinisikan (forward reference).
ModelResponse.model_rebuild()
EngineResult.model_rebuild()
# AssociationRecord tidak perlu rebuild (no forward refs)


