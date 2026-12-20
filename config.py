"""
config.py - every tunable lives here. Override paths/keys via environment variables.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

# --------------------------------------------------------------------------- paths
PROJECT_DIR = Path(__file__).resolve().parent


def _load_dotenv(path: Path):
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


_load_dotenv(PROJECT_DIR / ".env")
CORPUS_DIR = Path(os.getenv("UPSC_CORPUS_DIR", r"D:\. UPSC CSE MATERIAL\RAG MATERIALS"))
FILE_LIST = Path(os.getenv("UPSC_FILE_LIST", str(CORPUS_DIR / "file_list.txt")))

DATA_DIR = Path(os.getenv("UPSC_DATA_DIR", str(PROJECT_DIR / "data")))
CHROMA_DIR = DATA_DIR / "chroma"
CORPUS_DB = DATA_DIR / "corpus.sqlite"       # chunk text + metadata (feeds BM25)
STATE_DB = DATA_DIR / "state.sqlite"         # study progress
MANIFEST = DATA_DIR / "ingest_manifest.json" # incremental-ingest bookkeeping
EXPORT_DIR = DATA_DIR / "exports"            # notes / DPPs / exams / JSON state export
LOG_DIR = DATA_DIR / "logs"
for _d in (DATA_DIR, CHROMA_DIR, EXPORT_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- models
CHROMA_COLLECTION = "upsc_corpus"
EMBED_MODEL = os.getenv("UPSC_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
EMBED_DEVICE = os.getenv("UPSC_EMBED_DEVICE", "")  # "", "cpu", "cuda"
# Cloud: query embeddings via fastembed (ONNX, no PyTorch) and dense search via numpy (no Chroma needed).
EMBED_BACKEND = os.getenv("UPSC_EMBED_BACKEND", "fastembed")   # | fastembed
VECTORS_FILE = DATA_DIR / "vectors.npz"


def _default_vector_backend() -> str:
    if os.getenv("UPSC_VECTORS"):
        return os.getenv("UPSC_VECTORS", "chroma").lower()
    if os.getenv("UPSC_CLOUD") == "1":
        return "numpy"
    import importlib.util
    return "chroma" if importlib.util.find_spec("chromadb") is not None else "numpy"


VECTOR_BACKEND = _default_vector_backend()                                 # chroma | numpy
EMBED_CACHE = Path(os.getenv("UPSC_EMBED_CACHE", str(DATA_DIR / "models")))
USE_RERANKER = os.getenv("UPSC_RERANK", "0") == "1"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATE_MULT = 4          # candidate pool = k * this, per retriever
RRF_K = 60

# LLM provider: "groq" (primary, fast), "mistral" (fallback), "gemini", "openai", "anthropic", or "ollama".
# Without a running LLM the system still retrieves/parses/drills PYQs and builds extractive summaries,
# while rich notes, explanations, AI tutor chat, DPPs and grading use the configured LLM.
LLM_PROVIDER = os.getenv("UPSC_LLM_PROVIDER", "groq").lower()
FALLBACK_LLM_PROVIDER = os.getenv("UPSC_FALLBACK_LLM_PROVIDER", "mistral").lower()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
FREELLM_API_KEY = os.getenv("FREELLM_API_KEY", "")
FREELLM_URL = os.getenv("FREELLM_URL", "http://127.0.0.1:31415/v1")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "16384"))
_DEFAULT_MODEL = {
    "freellm": "auto",
    "groq": "qwen/qwen3.8-27b",
    "mistral": "mistral-small-latest",
    "ollama": "qwen2.5:7b",
    "gemini": "gemini-flash-lite-latest",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-6",
}
LLM_MODEL = os.getenv("UPSC_LLM_MODEL", _DEFAULT_MODEL.get(LLM_PROVIDER, "llama-3.3-70b-versatile"))
LLM_MAX_TOKENS = 4096
# characters of context per LLM call; longer chapters are map-reduced. Keep lower for local models.
MAX_CONTEXT_CHARS = int(os.getenv("UPSC_MAX_CONTEXT_CHARS", "10000" if LLM_PROVIDER == "groq" else ("20000" if LLM_PROVIDER == "ollama" else "40000")))

# --------------------------------------------------------------------------- ingestion
MIN_TEXT_CHARS_PER_PAGE = 40     # below this, a page is treated as scanned -> OCR hook
OCR_BACKEND = os.getenv("UPSC_OCR", "tesseract")  # pytesseract | claude | none (claude needs an Anthropic key)
OCR_LANG = "eng"
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "")      # e.g. C:\Program Files\Tesseract-OCR\tesseract.exe
OCR_DPI = int(os.getenv("UPSC_OCR_DPI", "300"))
OCR_WORKERS = int(os.getenv("UPSC_OCR_WORKERS", str(max(1, (os.cpu_count() or 2) - 1))))
OCR_CACHE_DIR = DATA_DIR / "ocr_cache"          # OCR is slow: results are cached per file-hash + page
CHAPTER_OVERRIDES = PROJECT_DIR / "chapter_overrides.json"   # optional manual chapter maps (see audit)
INGEST_VERSION = 4                              # bump => every file is re-ingested automatically
LINK_MIN_SIM = float(os.getenv("UPSC_LINK_MIN_SIM", "0.50"))  # cosine floor for a 'confident' PYQ->chapter link
CHUNK_CHARS = 1100
CHUNK_OVERLAP_CHARS = 200
MIN_CHUNK_CHARS = 350
EMBED_BATCH = 32

# --------------------------------------------------------------------------- subjects
# family = coarse bucket used for NCERT <-> PYQ matching
FAMILY_OF = {
    "Ancient History": "History", "Medieval History": "History", "Modern History": "History",
    "History": "History", "Art & Culture": "Art & Culture", "Geography": "Geography",
    "Polity": "Polity", "Economy": "Economy", "Science & Technology": "Science & Technology",
    "Environment & Ecology": "Environment & Ecology", "Sociology": "Sociology",
    "Current Affairs": "Current Affairs",
}
# A Geography chapter should also pull Environment PYQs, etc.
RELATED_FAMILIES = {
    "History": ["History", "Art & Culture"],
    "Art & Culture": ["Art & Culture", "History"],
    "Geography": ["Geography", "Environment & Ecology"],
    "Science & Technology": ["Science & Technology", "Environment & Ecology"],
    "Environment & Ecology": ["Environment & Ecology", "Geography", "Science & Technology"],
    "Economy": ["Economy", "Current Affairs"],
    "Polity": ["Polity", "Current Affairs"],
    "Sociology": ["Polity", "Art & Culture", "History"],
    "Current Affairs": ["Current Affairs"],
}
# Which Mains GS papers matter for which family (first = primary)
MAINS_PAPERS_FOR = {
    "History": [1], "Art & Culture": [1], "Geography": [1, 3], "Sociology": [1, 2, 4],
    "Polity": [2, 4], "Economy": [3], "Science & Technology": [3],
    "Environment & Ecology": [3], "Current Affairs": [2, 3],
}
# Order in which NCERT subjects are scheduled across the 75 days
SUBJECT_ORDER = ["Polity", "History", "Geography", "Environment & Ecology", "Economy",
                 "Art & Culture", "Science & Technology", "Sociology"]

_SUBJECT_RULES = [  # (regex, subject)
    (r"ancient", "Ancient History"), (r"medieval", "Medieval History"),
    (r"modern", "Modern History"), (r"histor", "History"),
    (r"\bart\b|culture|heritage|craft", "Art & Culture"), (r"current", "Current Affairs"),
    (r"environment|ecolog", "Environment & Ecology"), (r"geograph", "Geography"),
    (r"econom", "Economy"), (r"polity|civics|politi|constitution", "Polity"),
    (r"scien|biolog|physics|chemistry|technolog", "Science & Technology"),
    (r"sociolog", "Sociology"),
]


def canonical_subject(*texts: str) -> tuple[str, str]:
    """Return (subject, family) from folder/file name hints; ('Unknown','Unknown') if none."""
    for t in texts:
        low = (t or "").lower()
        for rx, subj in _SUBJECT_RULES:
            if re.search(rx, low):
                return subj, FAMILY_OF[subj]
    return "Unknown", "Unknown"


# Light keyword topic tagger used for PYQ chunks (drives mistake log + weakness matrix)
TOPIC_KEYWORDS = {
    "History": {
        "Indus & Vedic": ["harappa", "indus", "vedic", "rigveda"],
        "Mauryan-Gupta, Buddhism & Jainism": ["maurya", "ashoka", "gupta", "buddh", "jain"],
        "Sangam & South India": ["sangam", "chola", "pallava", "chera", "pandya", "vijayanagara"],
        "Delhi Sultanate & Mughals": ["sultanate", "mughal", "akbar", "aurangzeb", "khilji", "tughlaq"],
        "Bhakti-Sufi": ["bhakti", "sufi", "kabir", "nanak"],
        "Colonial Rule & Economy": ["east india company", "regulating act", "permanent settlement",
                                    "ryotwari", "drain of wealth", "charter act", "viceroy"],
        "1857 & Early Nationalism": ["1857", "revolt", "national congress", "moderate", "swadeshi"],
        "Gandhian Phase & Freedom Struggle": ["gandhi", "non-cooperation", "civil disobedience",
                                              "quit india", "satyagraha"],
        "Social Reform": ["brahmo", "arya samaj", "reform", "aligarh"],
        "World History": ["revolution", "world war", "industrial revolution", "colonialism"],
    },
    "Art & Culture": {
        "Architecture & Sculpture": ["temple", "stupa", "sculpture", "architecture", "cave"],
        "Painting & Crafts": ["painting", "miniature", "craft", "textile"],
        "Performing Arts": ["dance", "music", "classical", "raga", "theatre"],
        "Literature, Religion & Philosophy": ["literature", "veda", "upanishad", "darshan", "text"],
        "UNESCO & Heritage": ["unesco", "heritage", "festival", "gi tag"],
    },
    "Geography": {
        "Geomorphology": ["rock", "earthquake", "volcan", "plate", "landform", "weathering"],
        "Climatology": ["monsoon", "cyclone", "climate", "atmosphere", "wind", "pressure"],
        "Oceanography": ["ocean", "tide", "current", "salinity", "coral"],
        "Indian Physical Geography": ["himalaya", "river", "plateau", "plain", "drainage", "soil"],
        "Resources & Economic Geography": ["mineral", "agricultur", "industry", "crop", "irrigation"],
        "Human Geography": ["population", "migration", "settlement", "urban", "census"],
    },
    "Polity": {
        "Constitution Making & Features": ["preamble", "constituent assembly", "basic structure", "schedule"],
        "Fundamental Rights, DPSP & Duties": ["fundamental right", "dpsp", "directive principle", "article 21", "writ"],
        "Union Executive & Legislature": ["president", "parliament", "lok sabha", "rajya sabha", "speaker", "bill"],
        "Judiciary": ["supreme court", "high court", "judicial", "pil", "tribunal"],
        "Federalism & Local Govt": ["panchayat", "municipal", "federal", "state legislature", "governor", "finance commission"],
        "Bodies & Governance": ["election commission", "cag", "upsc", "niti", "lokpal", "rti"],
    },
    "Economy": {
        "Macro Basics & National Income": ["gdp", "gnp", "national income", "inflation", "growth"],
        "Money, Banking & Finance": ["rbi", "bank", "repo", "monetary", "bond", "nbfc", "sebi"],
        "Public Finance & Budget": ["budget", "fiscal", "tax", "gst", "subsid", "deficit"],
        "External Sector": ["trade", "exchange rate", "wto", "balance of payments", "fdi"],
        "Agriculture, Industry & Planning": ["msp", "agricultur", "five year plan", "industrial", "poverty"],
    },
    "Science & Technology": {
        "Physics & Space": ["satellite", "isro", "laser", "radiation", "energy", "nuclear"],
        "Chemistry & Materials": ["acid", "metal", "polymer", "chemical", "alloy"],
        "Biology & Health": ["cell", "dna", "vaccine", "disease", "virus", "gene", "nutrition"],
        "IT, Defence & Emerging Tech": ["ai", "blockchain", "5g", "missile", "quantum", "nano"],
    },
    "Environment & Ecology": {
        "Ecology Basics": ["ecosystem", "food chain", "biome", "succession", "niche"],
        "Biodiversity & Conservation": ["biodiversity", "national park", "iucn", "wildlife", "ramsar", "sanctuary"],
        "Climate & Pollution": ["climate", "carbon", "ozone", "pollution", "unfccc", "emission"],
    },
    "Sociology": {
        "Indian Society & Social Structure": ["caste", "tribe", "family", "kinship", "village"],
        "Social Change & Institutions": ["modernis", "globalis", "urbanis", "movement", "gender"],
    },
    "Current Affairs": {"Current Affairs": ["scheme", "summit", "index", "mission", "report"]},
}


def tag_topic(family: str, text: str) -> str:
    low = text.lower()
    best, best_n = "General", 0
    for topic, kws in TOPIC_KEYWORDS.get(family, {}).items():
        n = sum(low.count(k) for k in kws)
        if n > best_n:
            best, best_n = topic, n
    return best


# --------------------------------------------------------------------------- Mains directives
DIRECTIVE_GUIDE = {
    "critically examine": "Probe the issue from both sides, test the premise, then give a reasoned judgement.",
    "critically analyse": "Break into components, weigh strengths vs. weaknesses, conclude with a verdict.",
    "critically evaluate": "Judge merit/demerit with evidence; end with a balanced assessment.",
    "critically discuss": "Present multiple perspectives with evaluation, not mere description.",
    "comment": "Give an opinion supported by facts and reasoning; be balanced.",
    "discuss": "Explore all key dimensions (what/why/how), with arguments for and against where relevant.",
    "elucidate": "Make clear and explain with illustrations, examples or data.",
    "analyse": "Dissect into parts, show relationships, causes and consequences.",
    "analyze": "Dissect into parts, show relationships, causes and consequences.",
    "examine": "Inspect closely: causes, nature, impact; keep it evidence-led.",
    "evaluate": "Assess worth/effectiveness against criteria; conclude on balance.",
    "assess": "Weigh the extent, impact or success; reach a measured conclusion.",
    "explain": "Clarify how/why with reasoning and examples.",
    "highlight": "Bring out the key points prominently; no need for long exposition.",
    "elaborate": "Expand on the point in detail with supporting facts.",
    "illustrate": "Use examples/case studies to demonstrate the point.",
    "justify": "Defend the statement with arguments and evidence.",
    "substantiate": "Support the claim with concrete evidence.",
    "enumerate": "List points one by one, briefly.",
    "distinguish": "Bring out differences clearly.",
    "compare": "Show similarities and differences, then conclude.",
    "account for": "Give reasons/causes.",
    "bring out": "Identify and present the main features/aspects.",
    "what do you understand": "Define the concept first, then expand with dimensions and examples.",
}

# --------------------------------------------------------------------------- sprint structure
SPRINT_DAYS = 75
BLOCK_DAYS = 15                    # Quarterly (every 15 days) blocks -> 5 quarters in 75 days
DPP_EVERY = 7                      # day % 7 == 0 -> Weekly 6-DPP pack (Days 7,14,21,28,35,42,49,56,63,70)
EXAM_DAYS = (15, 30, 45, 60, 75)   # Quarterly (every 15 days) Grand Exam
REVISION_EXAM_EVERY = 15           # day>75: mock every 15 days
DPP_SHEETS = 6
EXAM_MCQS = 30
EXAM_MAINS = 4
DAILY_MAINS = int(os.getenv("UPSC_DAILY_MAINS", "1"))
MCQ_MARK = 2.0                     # CSE Prelims GS-I scale
MCQ_NEGATIVE = 2.0 / 3.0
ERROR_TAGS = ("concept_gap", "misread_question", "factual_trap", "guess_error")


# --------------------------------------------------------------------------- automation / app
APP_PIN = os.getenv("UPSC_PIN", "")                 # set a PIN if the app is reachable beyond your own Wi-Fi
SERVER_HOST = os.getenv("UPSC_HOST", "0.0.0.0")
DAILY_MCQS = int(os.getenv("UPSC_DAILY_MCQS", "25"))
NTFY_TOPIC = os.getenv("UPSC_NTFY_TOPIC", "")       # optional phone push via the free ntfy.sh app
STATIC_DIR = PROJECT_DIR / "static"

# --------------------------------------------------------------------------- cloud / time
CLOUD = os.getenv("UPSC_CLOUD", "") == "1"
TZ = os.getenv("UPSC_TZ", "Asia/Kolkata")
DAILY_HOUR = int(os.getenv("UPSC_DAILY_HOUR", "5"))      # server generates the day's packet from this hour
PUBLIC_URL = os.getenv("UPSC_PUBLIC_URL", "")            # used in the phone notification link
ADMIN_TOKEN = os.getenv("UPSC_ADMIN_TOKEN", "")          # enables /api/admin/upload for index deployment
SERVER_PORT = int(os.getenv("PORT", os.getenv("UPSC_PORT", "8000")))


def now():
    import datetime as dt
    try:
        from zoneinfo import ZoneInfo
        return dt.datetime.now(ZoneInfo(TZ))
    except Exception:
        return dt.datetime.now()


def today():
    return now().date()


# Common UPSC acronyms expanded during BM25 sparse retrieval
UPSC_ACRONYMS = {
    "dpsp": "directive principles state policy",
    "fr": "fundamental rights",
    "fd": "fundamental duties",
    "cag": "comptroller auditor general",
    "rbi": "reserve bank india",
    "sebi": "securities exchange board",
    "niti": "national institution transforming india",
    "gst": "goods services tax",
    "fdi": "foreign direct investment",
    "bop": "balance payments",
    "msp": "minimum support price",
    "unfccc": "united nations framework convention climate change",
    "iucn": "international union conservation nature",
    "isro": "indian space research organisation",
    "gdp": "gross domestic product",
    "nbfc": "non banking financial company",
    "pil": "public interest litigation",
    "sc": "supreme court",
    "hc": "high court",
    "ec": "election commission",
    "fc": "finance commission",
    "ut": "union territory",
}
