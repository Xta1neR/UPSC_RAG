"""
study_engine.py - the six stages. All generation is grounded in retrieved chunks:
  * corpus facts carry [source_file, p. X] citations
  * anything beyond the corpus is tagged [Exam Synthesis — Outside Corpus]
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import config
import planner
from retriever import Hit, HybridRetriever, format_cite
from state_manager import StateManager

OUTSIDE = "[Exam Synthesis — Outside Corpus]"

GROUNDING_RULES = f"""You are a rigorous exam-prep mentor for UPSC CSE (Prelims + Mains) and UPSC CAPF Assistant Commandant (Paper-I objective; Paper-II general studies, essay & comprehension).
STRICT GROUNDING RULES
1. Every factual claim taken from CONTEXT must end with a citation in exactly this form: [source_file, p. X] (copy it from the chunk header; never invent pages).
2. Anything NOT supported by CONTEXT - exam framing, CAPF Paper-II perspective, current-affairs links, extra examples/data, synthesis - must be tagged {OUTSIDE}.
3. Never fabricate article numbers, dates, statistics or names. If CONTEXT is silent, write 'Not covered in retrieved corpus' instead of guessing.
4. Be dense and exam-oriented; use markdown headings/bullets; no filler."""


# =========================================================================== LLM wrapper
class _RateLimitError(RuntimeError):
    def __init__(self, msg: str, retry_after: float = 0.0):
        super().__init__(msg)
        self.retry_after = retry_after


class LLMUnavailable(RuntimeError):
    pass


class LLM:
    """Provider-agnostic chat wrapper: Groq (primary), Mistral (fallback), Gemini, OpenAI, Anthropic, or Ollama."""

    def __init__(self, state: StateManager | None = None):
        self.state = state
        self._ollama_ok: tuple[float, bool] = (0.0, False)
        self._freellm_ok: tuple[float, bool] = (0.0, False)

    def _key_for(self, provider: str) -> str:
        s = self.state
        if s:
            scoped = s.get_meta(f"llm_api_key_{provider}")
            if scoped:
                return scoped
            cfg_prov = (s.get_meta("llm_provider") or config.LLM_PROVIDER).lower().strip()
            if provider == cfg_prov and s.get_meta("llm_api_key"):
                return s.get_meta("llm_api_key") or ""
        return {
            "freellm": config.FREELLM_API_KEY,
            "groq": config.GROQ_API_KEY,
            "mistral": config.MISTRAL_API_KEY,
            "anthropic": config.ANTHROPIC_API_KEY,
            "gemini": config.GEMINI_API_KEY,
            "openai": config.OPENAI_API_KEY,
        }.get(provider, "")

    def freellm_url(self) -> str:
        s = self.state
        return ((s.get_meta("freellm_url") if s else None) or config.FREELLM_URL).strip()

    def cfg(self) -> tuple[str, str, str, str]:
        s = self.state
        provider = (s.get_meta("llm_provider") if s else None) or config.LLM_PROVIDER
        provider = provider.lower().strip()
        model = (s.get_meta("llm_model") if s else None) or config._DEFAULT_MODEL.get(provider, config.LLM_MODEL)
        api_key = self._key_for(provider)
        base_url = self.freellm_url() if provider == "freellm" else ((s.get_meta("ollama_url") if s else None) or config.OLLAMA_URL)
        return provider, model, api_key, base_url

    @property
    def provider(self) -> str:
        return self.cfg()[0]

    @staticmethod
    def _openai_base(url: str) -> str:
        u = url.rstrip("/")
        if u.endswith("/chat/completions"):
            u = u[:-len("/chat/completions")]
        return u if u.endswith("/v1") else f"{u}/v1"

    def freellm_models(self) -> list[str]:
        import requests
        base = self._openai_base(self.freellm_url())
        key = self._key_for("freellm")
        hdrs = {"Authorization": f"Bearer {key}"} if key else {}
        try:
            r = requests.get(f"{base}/models", headers=hdrs, timeout=1.0)
            if r.ok:
                return [m.get("id", "") for m in r.json().get("data", []) if m.get("id")]
        except Exception:
            pass
        return []

    def ollama_models(self) -> list[str]:
        import requests
        s = self.state
        ollama_url = (s.get_meta("ollama_url") if s else None) or config.OLLAMA_URL
        try:
            r = requests.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=1.0)
            if r.ok:
                return [m.get("name", "") for m in r.json().get("models", []) if m.get("name")]
        except Exception:
            pass
        return []

    def _provider_available(self, provider: str) -> bool:
        if provider == "ollama":
            now = time.time()
            if now - self._ollama_ok[0] > 15.0:
                self._ollama_ok = (now, bool(self.ollama_models()))
            return self._ollama_ok[1]
        if provider == "freellm":
            if self._key_for("freellm") or (self.state and self.state.get_meta("freellm_url")):
                return True
            now = time.time()
            if now - self._freellm_ok[0] > 15.0:
                self._freellm_ok = (now, bool(self.freellm_models()))
            return self._freellm_ok[1]
        return bool(self._key_for(provider))

    @property
    def available(self) -> bool:
        primary = self.cfg()[0]
        if self._provider_available(primary):
            return True
        fb = config.FALLBACK_LLM_PROVIDER
        return bool(fb and fb != primary and self._provider_available(fb))

    @staticmethod
    def _raise_http(r, provider: str) -> None:
        if r.ok:
            return
        detail = ""
        try:
            data = r.json()
            err = data.get("error") if isinstance(data, dict) else None
            if isinstance(err, dict):
                detail = err.get("message") or str(err)
            elif isinstance(err, str):
                detail = err
            elif isinstance(data, dict) and data.get("message"):
                detail = str(data["message"])
        except Exception:
            detail = (r.text or "").strip()[:200]
        raise RuntimeError(f"{provider} HTTP {r.status_code}: {detail or r.reason}")

    def _call_provider(self, provider: str, model: str, api_key: str, ollama_url: str,
                       user: str, system: str, max_tokens: int, temperature: float,
                       history: list[dict] | None = None) -> str:
        import requests
        msgs = [{"role": "system", "content": system}]
        for h in (history or [])[-8:]:
            if h.get("role") in ("user", "assistant") and h.get("content"):
                msgs.append({"role": h["role"], "content": str(h["content"])})
        msgs.append({"role": "user", "content": user})

        if provider == "groq":
            r = requests.post("https://api.groq.com/openai/v1/chat/completions",
                              headers={"Authorization": f"Bearer {api_key}"},
                              json={"model": model, "max_tokens": max_tokens, "temperature": temperature,
                                    "messages": msgs},
                              timeout=180)
            if r.status_code == 429:
                ra = float(r.headers.get("retry-after") or 0)
                raise _RateLimitError("groq rate limited (429)", ra)
            self._raise_http(r, "groq")
            return r.json()["choices"][0]["message"]["content"]
        if provider == "mistral":
            r = requests.post("https://api.mistral.ai/v1/chat/completions",
                              headers={"Authorization": f"Bearer {api_key}"},
                              json={"model": model, "max_tokens": max_tokens, "temperature": temperature,
                                    "messages": msgs},
                              timeout=180)
            if r.status_code == 429:
                ra = float(r.headers.get("retry-after") or 0)
                raise _RateLimitError("mistral rate limited (429)", ra)
            self._raise_http(r, "mistral")
            return r.json()["choices"][0]["message"]["content"]
        if provider == "freellm":
            base = self._openai_base(ollama_url)
            hdrs = {"Authorization": f"Bearer {api_key or 'freellm'}"}
            no_think_msgs = list(msgs)
            no_think_msgs[0] = {
                "role": "system",
                "content": system + "\n\nOutput ONLY the final answer; never include <think> tags or internal reasoning.",
            }
            r = requests.post(f"{base}/chat/completions",
                              headers=hdrs,
                              json={"model": model, "max_tokens": max_tokens, "temperature": temperature,
                                    "messages": no_think_msgs},
                              timeout=180)
            if r.status_code == 429:
                ra = float(r.headers.get("retry-after") or 0)
                raise _RateLimitError("freellm rate limited (429)", ra)
            self._raise_http(r, "freellm")
            return r.json()["choices"][0]["message"]["content"]
        if provider == "openai":
            r = requests.post("https://api.openai.com/v1/chat/completions",
                              headers={"Authorization": f"Bearer {api_key}"},
                              json={"model": model, "max_tokens": max_tokens, "temperature": temperature,
                                    "messages": msgs},
                              timeout=180)
            self._raise_http(r, "openai")
            return r.json()["choices"][0]["message"]["content"]
        if provider == "gemini":
            contents = []
            for m in msgs[1:]:
                role = "model" if m["role"] == "assistant" else "user"
                contents.append({"role": role, "parts": [{"text": m["content"]}]})
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": api_key},
                json={
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": contents,
                    "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
                },
                timeout=180,
            )
            if r.status_code == 429:
                ra = float(r.headers.get("retry-after") or 0)
                raise _RateLimitError("gemini rate limited (429)", ra)
            self._raise_http(r, "gemini")
            cand = r.json()["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in cand)
        if provider == "ollama":
            r = requests.post(f"{ollama_url.rstrip('/')}/api/chat",
                              json={"model": model, "stream": False,
                                    "options": {"temperature": temperature, "num_ctx": config.OLLAMA_NUM_CTX,
                                                "num_predict": max_tokens},
                                    "messages": msgs},
                              timeout=900)
            self._raise_http(r, "ollama")
            return r.json()["message"]["content"]
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        r = client.messages.create(model=model, max_tokens=max_tokens, temperature=temperature,
                                   system=system, messages=msgs[1:])
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")

    @staticmethod
    def _clean_output(text: str) -> str:
        t = _THINK_BLOCK_RE.sub("", text or "")
        t = _THINK_OPEN_RE.sub("", t).strip()
        if _REASONING_LEAD_RE.match(t):
            m = _ANSWER_START_RE.search(t)
            if not m:
                raise ValueError("LLM output truncated during reasoning")
            t = t[m.start():].strip()
        if not t:
            raise ValueError("LLM returned empty output")
        return t

    def complete(self, user: str, system: str = GROUNDING_RULES, max_tokens: int | None = None,
                 temperature: float = 0.2, history: list[dict] | None = None) -> str:
        import requests
        if not self.available:
            raise LLMUnavailable("No LLM configured - add GROQ_API_KEY / MISTRAL_API_KEY in .env or Settings.")
        primary, model, api_key, ollama_url = self.cfg()
        targets: list[tuple[str, str, str]] = []
        if self._provider_available(primary):
            targets.append((primary, model, api_key))
        fb = config.FALLBACK_LLM_PROVIDER
        if fb and fb != primary and self._provider_available(fb):
            targets.append((fb, config._DEFAULT_MODEL.get(fb, "mistral-small-latest"), self._key_for(fb)))

        mtok = max_tokens or config.LLM_MAX_TOKENS
        errs = []
        for prov, mod, key in targets:
            for attempt in range(3):
                try:
                    raw = self._call_provider(prov, mod, key, ollama_url, user, system, mtok, temperature, history)
                    return self._clean_output(raw)
                except _RateLimitError as e:
                    errs.append(f"{prov}: {e}")
                    if e.retry_after > 65:
                        break
                    wait = max(e.retry_after + 2.0, 35.0 if attempt == 0 else 62.0)
                    time.sleep(min(65.0, wait))
                except requests.ConnectionError as e:
                    errs.append(f"{prov}: {e}")
                    break
                except ValueError as e:
                    errs.append(f"{prov}: {e}")
                    break
                except Exception as e:
                    errs.append(f"{prov}: {e}")
                    time.sleep(min(6, 2 * (attempt + 1)))
        raise RuntimeError(f"LLM call failed ({' | '.join(errs[:2])})")


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_OPEN_RE = re.compile(r"<think>.*$", re.S | re.I)
_REASONING_LEAD_RE = re.compile(
    r"^(?:here(?:'s| is) a thinking process|thinking process|let's think|let me analyze|"
    r"we need to (?:produce|answer|respond|provide|explain|output|follow)|internal reasoning)\b",
    re.I,
)
_ANSWER_START_RE = re.compile(
    r"(?m)^(?:\*\*Correct Answer|\*\*Introduction|#{1,4}\s+\S|---\s*$|\*\*1\.|SCORE:)"
)


def build_context(hits: list[Hit], max_chars: int = config.MAX_CONTEXT_CHARS) -> str:
    out, used = [], 0
    for i, h in enumerate(hits, 1):
        block = f"### CHUNK {i} {h.cite} ({h.meta.get('doc_type')}, {h.meta.get('chapter_or_topic')})\n{h.text}\n"
        if used + len(block) > max_chars:
            break
        out.append(block)
        used += len(block)
    return "\n".join(out)


_BRACKET_PDF_RE = re.compile(r"\[([^\[\]]*\.pdf[^\[\]]*)\]", re.I)
_CITE_PART_RE = re.compile(r"([^,;\[\]]+?\.pdf),\s*pp?\.\s*(\d+)(?:[-–](\d+))?", re.I)


def verify_citations(text: str, hits: list[Hit]) -> list[str]:
    """Return any [source_file, p. X] citations in `text` not backed by `hits` (supports multi-citation brackets)."""
    unverified: list[str] = []
    for bm in _BRACKET_PDF_RE.finditer(text or ""):
        inner = bm.group(1)
        parts = list(_CITE_PART_RE.finditer(inner))
        if not parts:
            continue
        for m in parts:
            sf = m.group(1).strip().lower()
            p1 = int(m.group(2))
            p2 = int(m.group(3) or p1)
            matched = any(
                h.meta.get("source_file", "").lower() == sf
                and int(h.meta.get("page_start", 0) or 0) <= p2
                and int(h.meta.get("page_end", 0) or 0) >= p1
                for h in hits
            )
            if not matched:
                cite = f"[{m.group(1).strip()}, p. {p1}" + (f"-{p2}" if p2 != p1 else "") + "]"
                if cite not in unverified:
                    unverified.append(cite)
    return unverified


_NOISE_SECTION_RE = re.compile(
    r"^(?:read a cartoon|source\s+[a-z0-9]+|activity\b|let'?s\s+(?:discuss|work|imagine|do)|"
    r"do you know|box\s*\d+|check your progress|exercises?|new words|intext questions)\b",
    re.I,
)


def _clean_sections(hits: list[Hit]) -> list[str]:
    out = []
    for h in hits:
        s = (h.meta.get("section") or "").strip()
        if s and not _NOISE_SECTION_RE.match(s) and s not in out:
            out.append(s)
    return out


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:60]


# =========================================================================== PYQ parsing
@dataclass
class PYQ:
    chunk_id: str
    q_no: int
    year: int
    stem: str
    options: dict
    answer: str | None
    explanation: str
    subject: str
    topic: str
    source_file: str
    page: int
    raw: str

    def render(self, show_answer=False, number: int | None = None) -> str:
        head = f"**Q{number or self.q_no}.** " + (f"({self.year}) " if self.year else "")
        opts = "\n".join(f"   ({k}) {v}" for k, v in self.options.items())
        s = f"{head}{self.stem}\n{opts}"
        if show_answer and self.answer:
            s += f"\n   ✔ Answer: ({self.answer})"
        return s + f"\n   _{self.source_file}, p. {self.page}_"


from pyq_parse import parse_question_text


def is_complete_stem(stem: str) -> bool:
    """Reject mid-sentence / page-split fragments so only complete Prelims questions are served."""
    s = stem.strip()
    if len(s) < 15:
        return False
    if s[0].islower():
        return False
    if re.match(r"^(?:2|3|4|II|III|IV)\.\s+", s):
        return False
    return True


def parse_pyq(hit: Hit) -> PYQ | None:
    p = parse_question_text(hit.text)
    if not p or not is_complete_stem(p["stem"]):
        return None
    m = hit.meta
    answer = p["answer"] or (m.get("answer") or None)
    return PYQ(hit.id, int(m.get("q_no", 0)), int(m.get("year", 0)), p["stem"], p["options"], answer,
               p["explanation"], m.get("subject", ""), m.get("chapter_or_topic", ""), m.get("source_file", ""),
               int(m.get("page_start", 0)), hit.text)


@dataclass
class MainsQ:
    chunk_id: str
    text: str
    source_file: str
    page: int
    gs_paper: int
    year: int
    topic: str
    marks: str = ""
    words: str = ""
    origin: str = "corpus"


_MAINS_WATERMARK_RE = re.compile(
    r"\s*(?:UnlockIAS\s*\|.*|www\.unlockias\.in\S*.*|\b(?:19|20)\d{2}\s+GS-[IVX1-4]+\s+\d+(?:\.\d+)?M\b.*)$",
    re.I,
)


def parse_mains(hit: Hit) -> MainsQ:
    t = re.sub(r"\s+", " ", hit.text).strip()
    t = re.sub(r"^(?:Q(?:uestion)?\.?\s*)?\d{1,3}\s*[\.\):]\s*", "", t)
    mk = re.search(r"\(?\b(\d{1,2}(?:\.\d+)?)\s*(?:marks?|M)\b\)?", t, re.I)
    wd = re.search(r"\b(\d{2,3})\s*(?:words|W)\b", t, re.I)
    t = _MAINS_WATERMARK_RE.sub("", t).strip()
    m = hit.meta
    return MainsQ(hit.id, t, m.get("source_file", ""), int(m.get("page_start", 0)), int(m.get("gs_paper", 0)),
                  int(m.get("year", 0)), m.get("chapter_or_topic", ""),
                  mk.group(1) if mk else "", wd.group(1) if wd else "")


def directive_breakdown(q: str) -> str:
    q = _MAINS_WATERMARK_RE.sub("", q or "").strip()
    low = q.lower()
    found = [d for d in sorted(config.DIRECTIVE_GUIDE, key=len, reverse=True) if re.search(rf"\b{re.escape(d)}\b", low)]
    # keep only the most specific hit per overlapping directive (e.g. 'critically examine' hides 'examine')
    chosen = []
    for d in found:
        if not any(d in c and d != c for c in chosen):
            chosen.append(d)
    parts = [p.strip() for p in re.split(r"[;?]|\band\b(?=\s+(?:also\s+)?(?:suggest|discuss|examine|analy[sz]e|evaluate|assess|highlight))", q) if len(p.strip()) > 12]
    lines = ["**Directive breakdown**"]
    if chosen:
        for d in chosen:
            lines.append(f"- **{d.title()}** → {config.DIRECTIVE_GUIDE[d]}")
    else:
        lines.append("- No standard directive detected - treat as *Discuss*: cover dimensions, evidence, balance.")
    lines.append(f"- Sub-parts to cover: {len(parts) or 1}" + ("".join(f"\n   {i}. {p}" for i, p in enumerate(parts, 1)) if len(parts) > 1 else ""))
    return "\n".join(lines)


# =========================================================================== engine
class StudyEngine:
    def __init__(self, state: StateManager | None = None, retriever: HybridRetriever | None = None,
                 llm: LLM | None = None):
        self.state = state or StateManager()
        self.ret = retriever or HybridRetriever()
        self.llm = llm or LLM(self.state)

    # ---------------------------------------------------------------- helpers
    def _gen(self, prompt: str, fallback_hits: list[Hit] | None = None, **kw) -> str:
        if not self.llm.available:
            msg = "⚠ No LLM configured (set MISTRAL_API_KEY, or UPSC_LLM_PROVIDER=ollama) - generation disabled. Retrieved evidence only:\n\n"
            return msg + (build_context(fallback_hits or [], 8000) or "(nothing retrieved)")
        return self.llm.complete(prompt, **kw)

    def _ncert_context(self, query: str, family: str | None, k=5) -> list[Hit]:
        fams = config.RELATED_FAMILIES.get(family, [family]) if family else None
        return self.ret.search(query, k=k, doc_type="ncert", subject_family=fams)

    # ================================================================ STAGE 1 - notes
    def notes(self, subject: str, class_level: int | None, chapter_query: str, day: int | None = None,
              chapter: dict | None = None, orig_chapter: str | None = None,
              page_start: int | None = None, page_end: int | None = None,
              source_file: str | None = None) -> str:
        day = day or self.state.get_day()
        lookup_name = orig_chapter or chapter_query
        if chapter is None:
            cands = self.ret.find_chapters(subject, class_level, lookup_name)
            if source_file:
                exact = [c for c in cands if c["source_file"] == source_file]
                if exact:
                    cands = exact
            if not cands:
                return f"No NCERT chapter matched '{chapter_query}' for {subject} class {class_level}. Try `chapters` to list them."
            chapter = dict(cands[0])
            if orig_chapter:
                chapter["orig_chapter"] = orig_chapter
                chapter["chapter"] = chapter_query
            if page_start is not None and page_end is not None:
                chapter["ps"], chapter["pe"] = page_start, page_end
        hits = self.ret.get_chapter_chunks(chapter["source_path"], chapter.get("orig_chapter", chapter["chapter"]))
        if page_start is not None and page_end is not None:
            sliced = [h for h in hits if page_start <= int(h.meta.get("page_start", 0) or 0) <= page_end]
            if sliced:
                hits = sliced
        if not hits:
            return "Chapter has no indexed chunks."
        sections = _clean_sections(hits)
        fam = chapter["subject_family"]
        header = (f"# {chapter['chapter']}\n*{chapter['subject']} · Class {chapter['class_level']} · "
                  f"{chapter['source_file']} pp.{chapter['ps']}-{chapter['pe']}*\n\n")

        if not self.llm.available:
            sec_lines = "\n".join(f"- {s}" for s in sections[:40]) or "- Core concepts from chapter"
            excerpts = []
            for h in hits[:8]:
                snippet = re.sub(r"\s+", " ", h.text).strip()[:420]
                excerpts.append(f"- {snippet}... {h.cite}")
            body = (
                f"## 1. Topic Map / Overview\n{sec_lines}\n\n"
                f"## 2. High-Yield NCERT Excerpts\n" + "\n".join(excerpts) + "\n\n"
                f"## 3. Prelims & Mains Tip\n"
                f"- Focus on definitions, chronology, and exceptions in `{chapter['source_file']}` (pp. {chapter['ps']}-{chapter['pe']}).\n"
                f"- *Connect an AI provider (Gemini, Mistral, OpenAI, Anthropic, or Ollama) in Settings to auto-synthesize full UPSC revision notes.*"
            )
        else:
            if config.MAX_CONTEXT_CHARS <= 12000:
                budget = config.MAX_CONTEXT_CHARS * 2
                total = sum(len(h.text) for h in hits)
                if total > budget and hits:
                    step = total / budget
                    hits = [h for i, h in enumerate(hits) if int(i / step) != int((i - 1) / step) or i == 0]
            batches, cur, used = [], [], 0
            for h in hits:
                if used + len(h.text) > config.MAX_CONTEXT_CHARS and cur:
                    batches.append(cur); cur, used = [], 0
                cur.append(h); used += len(h.text) + 120
            batches.append(cur)
            checklist = "\n".join(f"- {s}" for s in sections[:80]) or "(no explicit headings detected)"
            if len(batches) == 1:
                body = self._notes_final(build_context(batches[0]), checklist, chapter)
            else:
                partials = []
                pmtok = 1800 if config.MAX_CONTEXT_CHARS <= 12000 else None
                for i, b in enumerate(batches, 1):
                    partials.append(self.llm.complete(
                        f"CONTEXT (part {i}/{len(batches)} of chapter '{chapter['chapter']}'):\n{build_context(b)}\n\n"
                        "Write compact working notes for this part only: every sub-topic, key definitions/mechanisms/"
                        "chronology/articles/institutions/exceptions, and likely Prelims traps. Cite every fact "
                        "[source_file, p. X].", max_tokens=pmtok))
                per_part = max(1200, (config.MAX_CONTEXT_CHARS - 600) // len(partials))
                joined = "\n\n".join(f"## PART {i} NOTES\n{p[:per_part]}" for i, p in enumerate(partials, 1))
                body = self._notes_final(joined, checklist, chapter, from_partials=True)
        md = header + body
        out_dir = config.EXPORT_DIR / "notes"
        out_dir.mkdir(exist_ok=True)
        path = out_dir / f"day{day:02d}_{_slug(chapter['subject'])}_{_slug(chapter['chapter'])}.md"
        path.write_text(md, encoding="utf-8")
        self.state.log_study(day, "notes", chapter["subject"], fam, chapter["class_level"], chapter["source_file"],
                             chapter["chapter"], f"{chapter['ps']}-{chapter['pe']}", str(path))
        return md + f"\n\n_Saved: {path}_"

    def _notes_final(self, context: str, checklist: str, chapter: dict, from_partials=False) -> str:
        src = "PARTIAL NOTES (already cited)" if from_partials else "CONTEXT"
        if len(context) > config.MAX_CONTEXT_CHARS:
            context = context[:config.MAX_CONTEXT_CHARS] + "\n\n[...trimmed to fit model context limit]"
        mtok = 3000 if config.MAX_CONTEXT_CHARS <= 16000 else 6000
        return self.llm.complete(f"""{src} for NCERT chapter "{chapter['chapter']}" ({chapter['subject']}, Class {chapter['class_level']}):

{context}

SECTION CHECKLIST (headings detected in the chapter - the Topic Map must cover every real sub-topic):
{checklist}

Produce exam-ready notes with EXACTLY these four sections:
## 1. Topic Map / Overview
Hierarchical map of every sub-topic in the chapter (one line each on what it covers).
## 2. High-Yield Exam Points
Definitions, mechanisms/processes, chronology/timelines, articles/institutions/concepts/terms, exceptions & special cases. Bullets, each cited.
## 3. Prelims Trap Radar
Extreme generalisations (only/all/never/always), swappable terms, subtle exceptions, commonly confused pairs - each with the correct version, cited.
## 4. CSE & CAPF Angle
- Prelims MCQ patterns this chapter feeds (statement-type, match-the-following, chronology).
- Mains-style analytical framing: 3-4 likely question themes with a one-line approach.
- CAPF Paper-I and Paper-II themes (internal security, society, governance, economy, contemporary issues) - tag every point that goes beyond the context with {OUTSIDE}.""",
                                 max_tokens=mtok)

    # ================================================================ STAGE 2 - prelims PYQ drill
    def prelims_questions(self, topic_query: str, family: str | None = None, n: int = 10,
                          chapters: list[tuple[str, str]] | None = None) -> list[PYQ]:
        """`chapters` = [(source_file, chapter)]: PYQs matched to these chapters at index time come first
        (unseen, keyed ones preferred); semantic search fills any shortfall."""
        fams = config.RELATED_FAMILIES.get(family, [family]) if family else None
        served = self.state.served_ids("prelims")
        out: list[PYQ] = []
        seen: set[str] = set()
        if chapters:
            for h in self.ret.linked_pyqs(chapters, "prelims_pyq", exclude_ids=served, max_rank=2):
                q = parse_pyq(h)
                if q and q.chunk_id not in seen:
                    seen.add(q.chunk_id)
                    out.append(q)
            out.sort(key=lambda q: q.answer is None)          # keyed questions first (stable)
        if len(out) < n:
            for exclude in (served | seen, seen):               # fall back to repeats if the pool is exhausted
                hits = self.ret.search(topic_query, k=n * 3, doc_type="prelims_pyq", subject_family=fams, exclude_ids=exclude)
                qs = [q for q in (parse_pyq(h) for h in hits) if q]
                out += [q for q in qs if q.chunk_id not in {o.chunk_id for o in out}]
                if len(out) >= min(n, 3):
                    break
        return out[:n]

    def mark_pyq_served(self, qs: list[PYQ], day: int):
        for q in qs:
            self.state.mark_served("prelims", q.chunk_id, day)

    def explain_pyq(self, q: PYQ) -> str:
        fam = config.FAMILY_OF.get(q.subject)
        ctx = self._ncert_context(q.stem + " " + " ".join(q.options.values()), fam, k=4)
        pyq_hit = Hit(q.chunk_id, q.raw, {"source_file": q.source_file, "page_start": q.page, "page_end": q.page,
                                          "doc_type": "prelims_pyq", "chapter_or_topic": q.topic})
        key = f"The PYQ source lists the answer key as ({q.answer})." if q.answer else \
              f"No answer key was parsed from the PYQ chunk - derive the answer from CONTEXT; if CONTEXT cannot settle it, say so and tag your reasoning {OUTSIDE}."
        return self._gen(f"""CONTEXT:
{build_context([pyq_hit] + ctx)}

QUESTION:
{q.render()}

{key}
Respond with exactly:
**Correct Answer:** (x) - one-line justification
**Concept & Elimination Note:** the concept being tested (cited), then eliminate EACH wrong option in one line, naming the trap type (extreme word, swapped term, partial truth, etc.).""",
                         fallback_hits=[pyq_hit] + ctx, max_tokens=2500)

    def record_pyq_answer(self, q: PYQ, user_answer: str, day: int, error_tag: str | None = None,
                          context="drill") -> int:
        if not q.answer:           # no key parsed -> cannot grade, so do not pollute the mistake log
            return 0
        return self.state.record_attempt(day=day, context=context, qid=q.chunk_id, doc_type="prelims_pyq",
                                         subject=q.subject, topic=q.topic, source_file=q.source_file, page=q.page,
                                         user_answer=user_answer.strip().lower()[:1], correct_answer=q.answer,
                                         error_tag=error_tag)

    # ================================================================ STAGE 3 - mains
    def mains_questions(self, topic_query: str, family: str | None = None, n: int = 2,
                        papers: list[int] | None = None, chapters: list[tuple[str, str]] | None = None) -> list[MainsQ]:
        papers = papers or config.MAINS_PAPERS_FOR.get(family or "", [])
        served = self.state.served_ids("mains")
        picked: list[MainsQ] = []
        if chapters:                                             # index-time matches first
            for h in self.ret.linked_pyqs(chapters, "mains_pyq", exclude_ids=served, max_rank=1):
                if len(h.text) > 40 and len(picked) < n:
                    picked.append(parse_mains(h))
            if len(picked) == n:
                return picked
        for pool_excl in (served, set()):
            hits = self.ret.search(topic_query, k=n * 8, doc_type="mains_pyq", exclude_ids=pool_excl)
            qs = [parse_mains(h) for h in hits if len(h.text) > 40]
            qs.sort(key=lambda q: (q.gs_paper not in papers,))   # stable: preferred papers first, relevance kept
            for q in qs:
                if q.chunk_id not in {p.chunk_id for p in picked}:
                    picked.append(q)
                if len(picked) == n:
                    return picked
        return picked

    def mark_mains_served(self, qs: list[MainsQ], day: int):
        for q in qs:
            self.state.mark_served("mains", q.chunk_id, day)

    def mains_skeleton(self, q: MainsQ, family: str | None = None) -> str:
        ctx = self._ncert_context(q.text, family, k=6)
        ctx += self.ret.search(q.text, k=2, doc_type="mains_pyq", exclude_ids={q.chunk_id})
        return self._gen(f"""CONTEXT:
{build_context(ctx)}

MAINS QUESTION (GS-{q.gs_paper}, {q.source_file} p.{q.page}): {q.text}

Give a structured answer skeleton (target ~{q.words or 250} words):
**Introduction** (2 lines: definition/context/hook).
**Core dimensions** - 4-6 bullets; each with the argument plus a supporting example/data/constitutional or institutional angle. Cite corpus facts; tag extra examples/data {OUTSIDE}.
**Way forward / Conclusion** - balanced, solution-oriented, forward-looking.
**CAPF Paper-II angle** (1-2 lines on how to reframe as essay/comprehension/analysis) - tag {OUTSIDE}.""",
                         fallback_hits=ctx, max_tokens=2800)

    # ================================================================ STAGE 4 - DPP pack
    def build_dpp_pack(self, pack_day: int | None = None) -> list[dict]:
        pack_day = pack_day or self.state.get_day()
        study_days = self.state.studied_days(pack_day, config.DPP_SHEETS)
        if not study_days:                                    # nothing logged -> fall back to the plan
            study_days = [d for d in range(max(1, pack_day - 9), pack_day) if planner.day_kind(d) == "study"][-6:]
        sheets = []
        for no in range(1, config.DPP_SHEETS + 1):
            d = study_days[(no - 1) % len(study_days)] if study_days else pack_day - 1
            logged = [r for r in self.state.studied_range(d, d) if r["stage"] == "notes"]
            plan = planner.plan_for_day(self.state, d)
            topics = [dict(subject=r["subject"], family=r["subject_family"], class_level=r["class_level"],
                           source_file=r["source_file"], chapter=r["chapter"]) for r in logged] or \
                     [dict(subject=i["subject"], family=i["subject_family"], class_level=i["class_level"],
                           source_file=i["source_file"], chapter=i["chapter"]) for i in plan.get("items", [])]
            sheets.append(self._dpp_sheet(pack_day, no, d, topics))
        return sheets

    def _chapter_context(self, topics: list[dict], budget=22000) -> list[Hit]:
        hits: list[Hit] = []
        for t in topics:
            path = next((c["source_path"] for c in self.ret.db.list_chapters(subject_family=t["family"])
                         if c["chapter"] == t["chapter"] and c["source_file"] == t["source_file"]), None)
            if path:
                hits += self.ret.get_chapter_chunks(path, t["chapter"])
        total = sum(len(h.text) for h in hits)
        if total > budget and hits:                         # evenly subsample to the budget
            step = total / budget
            hits = [h for i, h in enumerate(hits) if int(i / step) != int((i - 1) / step) or i == 0]
        return hits

    def _dpp_sheet(self, pack_day: int, no: int, study_day: int, topics: list[dict]) -> dict:
        label = "; ".join(f"{t['subject']}: {t['chapter']}" for t in topics) or "(no topic logged)"
        fams = list(dict.fromkeys(t["family"] for t in topics))
        query = " ".join(t["chapter"] for t in topics)
        ctx = self._chapter_context(topics)
        pyqs = []
        if query.strip():
            for fam in fams[:2] or [None]:
                pyqs += self.prelims_questions(query, fam, n=3)
        pyqs = list({q.chunk_id: q for q in pyqs}.values())[:5]
        generated = self._gen(f"""CONTEXT (study-day {study_day} topics: {label}):
{build_context(ctx)}

Create DPP-{no}. Use ONLY the context for facts.
## Section A - Concept & Short-Answer (5 questions, 5-10 marks each, mixed Mains/CAPF Paper-II style)
## Section B - MCQs (8 questions; UPSC statement-type/match/assertion-reason; options (a)-(d))
Then print a line exactly: =====ANSWER KEY=====
Then an answer key: Section A = 3-4 bullet pointers per question; Section B = correct option + one-line reason. Cite [source_file, p. X]; tag extras {OUTSIDE}.""",
                             fallback_hits=ctx, max_tokens=4500)
        sheet_part, _, key_part = generated.partition("=====ANSWER KEY=====")
        sec_c = "\n\n".join(q.render(number=i) for i, q in enumerate(pyqs, 1)) or "_No topic-matched PYQs found._"
        key_c = "\n".join(f"- Q{i}: ({q.answer or 'key not parsed - run `pyq` Stage 2 explanation'})  _{q.source_file}, p. {q.page}_"
                          for i, q in enumerate(pyqs, 1))
        week = max(1, pack_day // config.DPP_EVERY)
        sheet_md = (f"# DPP-{no} · Week {week} · Study Day {study_day}\n**Topics:** {label}\n\n{sheet_part.strip()}\n\n"
                    f"## Section C - Topic-matched Prelims PYQs\n{sec_c}")
        key_md = f"# DPP-{no} Answer Key\n\n{key_part.strip()}\n\n### Section C key\n{key_c}"
        did = self.state.save_dpp(week, pack_day, no, study_day, topics, sheet_md, key_md)
        for q in pyqs:
            self.state.mark_served("prelims", q.chunk_id, pack_day)
        out = config.EXPORT_DIR / "dpp"
        out.mkdir(exist_ok=True)
        (out / f"day{pack_day:02d}_DPP-{no}.md").write_text(sheet_md, encoding="utf-8")
        (out / f"day{pack_day:02d}_DPP-{no}_KEY.md").write_text(key_md, encoding="utf-8")
        return dict(id=did, sheet_no=no, study_day=study_day, topics=topics, sheet_md=sheet_md, key_md=key_md)

    # ================================================================ STAGE 5 - grading
    def grade(self, kind: str, question: str, answer: str, ref: str = "", topic_hint: str = "",
              day: int | None = None, dpp_id: int | None = None, key_md: str = "") -> str:
        day = day or self.state.get_day()
        query = (topic_hint + " " + question)[:600] + " " + answer[:400]
        _, fam = config.canonical_subject(topic_hint) if topic_hint else ("", "Unknown")
        fams = config.RELATED_FAMILIES.get(fam, [fam]) if fam != "Unknown" else None
        hits = self.ret.search(query, k=8) + self.ret.search(question[:400], k=4, doc_type="ncert", subject_family=fams)
        hits = list({h.id: h for h in hits}.values())
        keyblock = f"\nOFFICIAL ANSWER KEY FOR THIS SHEET (generated from corpus earlier):\n{key_md}\n" if key_md else ""
        fb = self._gen(f"""CONTEXT (retrieved from the corpus):
{build_context(hits)}
{keyblock}
QUESTION / SHEET:
{question}

CANDIDATE ANSWER:
{answer}

Grade strictly like a UPSC/CAPF examiner. Use exactly these headings:
## 1. Directive & Structure
(directive identified, was it obeyed? intro-body-conclusion, word-limit/time discipline)
## 2. Factual Accuracy & Grounding
List claims as: ✅ verified [source_file, p. X] | ⚠ NOT FOUND in retrieved chunks (unverified - may be right, check before trusting) | ❌ contradicted [source_file, p. X]. Flag every inaccuracy explicitly.
## 3. Coverage & Value Addition
Missed sub-parts, missing counter-arguments, examples/data, CSE vs CAPF analytical depth. Tag anything beyond the corpus {OUTSIDE}.
## 4. Model Improvement
A concise high-scoring introduction, refined bullet points for the body, and a balanced conclusion.
Calibrate strictly to real UPSC CSE Mains marking: 0-2 = off-topic/poor, 3-4.5 = average/partial, 5-6 = good structured answer, 6.5-7.5 = exceptional topper-grade (never award >= 8/10 unless virtually flawless with rich data, constitutional articles, and balanced conclusion).
Finish with a single line: SCORE: x/10  and a second line: ERROR_TAGS: comma-separated from {', '.join(config.ERROR_TAGS)} (or none).""",
                       fallback_hits=hits, max_tokens=3500, temperature=0.1)
        sm = re.search(r"SCORE:\s*([\d.]+)\s*/\s*10", fb)
        score = float(sm.group(1)) if sm else None
        sid = self.state.save_submission(kind, ref, day, question[:4000], answer, fb, score)
        if dpp_id:
            self.state.save_dpp_feedback(dpp_id, answer, fb, score)
        tm = re.search(r"ERROR_TAGS:\s*(.+)", fb)
        if tm and score is not None and score < 6:       # low scores seed the mistake log by topic
            tags = [t.strip() for t in tm.group(1).split(",") if t.strip() in config.ERROR_TAGS]
            topic = (topic_hint or question)[:60]
            self.state.record_attempt(day=day, context=f"{kind}:{ref}", qid=f"sub{sid}", doc_type=kind, subject=topic_hint or "Mains",
                                      topic=topic, source_file="", page=0, user_answer="x", correct_answer="y",
                                      error_tag=(tags[0] if tags else "concept_gap"))
        return fb

    # ================================================================ STAGE 6 - monthly exam
    def _llm_mcqs(self, topics: list[dict], n: int) -> list[dict]:
        if not self.llm.available or n <= 0:
            return []
        ctx = []
        for t in topics[:6]:
            ctx += self.ret.search(t["chapter"], k=3, doc_type="ncert")
        raw = self.llm.complete(f"""CONTEXT:
{build_context(ctx, 30000)}

Write {n} UPSC Prelims-style MCQs strictly from the context (statement-type preferred), mixed difficulty.
Return ONLY a JSON list: [{{"stem": "...", "options": {{"a":"","b":"","c":"","d":""}}, "answer": "a", "explanation": "cited [source_file, p. X]", "subject": "...", "topic": "..."}}]""",
                                max_tokens=5000, temperature=0.4)
        try:
            data = json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip())
        except json.JSONDecodeError:
            return []
        return [d for d in data if isinstance(d, dict) and set(d.get("options", {})) == set("abcd") and d.get("answer") in list("abcd")]

    def generate_exam(self, day: int | None = None) -> dict:
        day = day or self.state.get_day()
        start = max(1, day - config.BLOCK_DAYS + 1)
        block = planner.block_of(day) if day <= config.SPRINT_DAYS else (day - config.SPRINT_DAYS) // config.REVISION_EXAM_EVERY + 3
        studied = self.state.studied_range(start, day)
        if not studied:
            plan_items = [i for d in range(start, day + 1) for i in planner.plan_for_day(self.state, d).get("items", [])]
            studied = [dict(subject=i["subject"], subject_family=i["subject_family"], chapter=i["chapter"],
                            source_file=i["source_file"], class_level=i["class_level"]) for i in plan_items]
        topics = list({(r["subject_family"], r["chapter"]): dict(subject=r["subject"], family=r["subject_family"], chapter=r["chapter"])
                       for r in studied}.values())
        weak = self.state.weak_topics(8)
        used = self.state.attempted_qids() | self.state.served_ids("exam")

        # --- MCQs: 50% weak-topic driven, 50% evenly across studied families
        n_total = config.EXAM_MCQS
        fam_list = list(dict.fromkeys(t["family"] for t in topics)) or list(config.FAMILY_OF.values())[:6]
        queries: list[tuple[str, str | None]] = [(f"{w['subject']} {w['topic']}", config.FAMILY_OF.get(w["subject"])) for w in weak]
        n_weak = n_total // 2 if weak else 0
        mcqs: list[dict] = []
        seen: set[str] = set()

        def take(query, fam, want):
            got = 0
            for h in self.ret.search(query, k=want * 3, doc_type="prelims_pyq",
                                     subject_family=config.RELATED_FAMILIES.get(fam, [fam]) if fam else None,
                                     exclude_ids=used | seen):
                q = parse_pyq(h)
                if q and q.answer and h.id not in seen:
                    seen.add(h.id)
                    mcqs.append(dict(id=h.id, stem=q.stem, options=q.options, answer=q.answer, explanation=q.explanation,
                                     subject=q.subject, topic=q.topic, source_file=q.source_file, page=q.page,
                                     origin="prelims_pyq", weak=bool(want and query in [w for w, _ in queries])))
                    got += 1
                    if got == want:
                        break

        if weak:
            per = max(1, math.ceil(n_weak / len(queries)))
            for qtext, fam in queries:
                if len(mcqs) < n_weak:
                    take(qtext, fam, min(per, n_weak - len(mcqs)))
        per_fam = max(1, math.ceil((n_total - len(mcqs)) / len(fam_list)))
        for fam in fam_list:
            chap_q = " ".join(t["chapter"] for t in topics if t["family"] == fam)[:400] or fam
            if len(mcqs) < n_total:
                take(chap_q, fam, min(per_fam, n_total - len(mcqs)))
        if len(mcqs) < n_total:                                       # top up with grounded LLM MCQs
            for i, d in enumerate(self._llm_mcqs(topics, n_total - len(mcqs))):
                mcqs.append(dict(id=f"gen-{day}-{i}", stem=d["stem"], options=d["options"], answer=d["answer"],
                                 explanation=d.get("explanation", ""), subject=d.get("subject", "Mixed"),
                                 topic=d.get("topic", "Mixed"), source_file="(generated from NCERT context)", page=0,
                                 origin="llm_generated"))
        mcqs = mcqs[:n_total]

        # --- Mains / analytical
        mains: list[dict] = []
        q_text = " ".join(t["chapter"] for t in topics)[:500] or "governance society economy security"
        weak_q = " ".join(f"{w['subject']} {w['topic']}" for w in weak[:3])
        for qtext in (weak_q or q_text, q_text, q_text):
            if len(mains) >= config.EXAM_MAINS - 1:
                break
            for mq in self.mains_questions(qtext, None, n=config.EXAM_MAINS, papers=[1, 2, 3, 4]):
                if mq.chunk_id not in {m["id"] for m in mains} and mq.chunk_id not in self.state.served_ids("exam_mains"):
                    mains.append(dict(id=mq.chunk_id, text=mq.text, source_file=mq.source_file, page=mq.page,
                                      gs_paper=mq.gs_paper, topic=mq.topic, origin="mains_pyq"))
                    break
        if self.llm.available:
            ctx = [h for t in topics[:6] for h in self.ret.search(t["chapter"], k=2, doc_type="ncert")]
            essay = self.llm.complete(f"CONTEXT:\n{build_context(ctx, 20000)}\n\nSet ONE CAPF Paper-II style analytical essay/comprehension question (internal security, society, governance, economy or contemporary issue) linked to these topics. Output the question only (<=60 words), then on a new line {OUTSIDE}.",
                                      max_tokens=300, temperature=0.6)
            mains.append(dict(id=f"gen-essay-{day}", text=essay, source_file="(generated)", page=0, gs_paper=0,
                              topic="CAPF Paper-II", origin="llm_generated"))
        mains = mains[:config.EXAM_MAINS]

        content = dict(day=day, block=block, range=[start, day], mcqs=mcqs, mains=mains,
                       weak_targeted=[f"{w['subject']} / {w['topic']}" for w in weak])
        eid = self.state.save_exam(block, day, content)
        for m in mcqs:
            self.state.mark_served("exam", m["id"], day)
        for m in mains:
            self.state.mark_served("exam_mains", m["id"], day)
        self._export_exam(eid, content)
        return dict(id=eid, **content)

    def _export_exam(self, eid: int, c: dict):
        out = config.EXPORT_DIR / "exams"
        out.mkdir(exist_ok=True)
        paper = [f"# Quarterly Grand Exam #{eid} - Day {c['day']} (covers Days {c['range'][0]}-{c['range'][1]})",
                 f"Marking: +{config.MCQ_MARK} / -{config.MCQ_NEGATIVE:.2f}. Weak topics targeted: {', '.join(c['weak_targeted']) or 'none yet'}\n",
                 "## Part A - MCQs"]
        key = [f"# Exam #{eid} Answer Key"]
        for i, m in enumerate(c["mcqs"], 1):
            paper.append(f"**Q{i}.** {m['stem']}\n" + "\n".join(f"   ({k}) {v}" for k, v in m["options"].items()) + "\n")
            key.append(f"Q{i}: ({m['answer']})  [{m['topic']}]  _{m['source_file']}, p. {m['page']}_  {m['explanation'][:300]}")
        paper.append("## Part B - Analytical / Mains")
        for i, m in enumerate(c["mains"], 1):
            paper.append(f"**B{i}.** {m['text']}  _(GS-{m['gs_paper']}, {m['source_file']})_\n")
        (out / f"exam{eid}_day{c['day']}_paper.md").write_text("\n".join(paper), encoding="utf-8")
        (out / f"exam{eid}_day{c['day']}_key.md").write_text("\n".join(key), encoding="utf-8")

    def score_exam(self, exam_id: int, answers: dict[int, str], error_tags: dict[int, str] | None = None) -> str:
        """answers: {question_number(1-based): 'a'..'d'}; blank/missing = unattempted (no penalty)."""
        ex = self.state.get_exam(exam_id)
        if not ex:
            return "Exam not found."
        c, day = ex["content"], ex["day"]
        topic_rows: dict[tuple, dict] = {}
        correct = wrong = skipped = 0
        for i, m in enumerate(c["mcqs"], 1):
            ua = (answers.get(i) or "").lower()
            key = (m["subject"], m["topic"])
            row = topic_rows.setdefault(key, dict(subject=m["subject"], topic=m["topic"], attempted=0, correct=0, skipped=0, tags=[]))
            if not ua:
                skipped += 1; row["skipped"] += 1
                continue
            tag = (error_tags or {}).get(i)
            if tag is None and ua != m["answer"]:
                tag = "guess_error"
            self.state.record_attempt(day=day, context=f"exam:{exam_id}", qid=m["id"], doc_type=m["origin"], subject=m["subject"],
                                      topic=m["topic"], source_file=m["source_file"], page=m["page"], user_answer=ua,
                                      correct_answer=m["answer"], error_tag=tag)
            row["attempted"] += 1
            if ua == m["answer"]:
                correct += 1; row["correct"] += 1
            else:
                wrong += 1; row["tags"].append(tag)
        score = correct * config.MCQ_MARK - wrong * config.MCQ_NEGATIVE
        max_score = len(c["mcqs"]) * config.MCQ_MARK
        matrix = []
        for r in topic_rows.values():
            acc = (r["correct"] / r["attempted"] * 100) if r["attempted"] else 0.0
            band = "Strong" if acc >= 75 else "Moderate" if acc >= 50 else "WEAK"
            if not r["attempted"]:
                band = "Unattempted"
            dom = max(set(r["tags"]), key=r["tags"].count) if r["tags"] else "-"
            matrix.append(dict(r, accuracy=round(acc), band=band, dominant_error=dom))
        order = {"WEAK": 0, "Unattempted": 1, "Moderate": 2, "Strong": 3}
        matrix.sort(key=lambda r: (order[r["band"]], r["accuracy"]))
        priority = [dict(subject=r["subject"], topic=r["topic"], accuracy=r["accuracy"], dominant_error=r["dominant_error"])
                    for r in matrix if r["band"] in ("WEAK", "Unattempted", "Moderate")]
        self.state.finish_exam(exam_id, score, max_score, dict(matrix=matrix, priority=priority,
                                                               correct=correct, wrong=wrong, skipped=skipped))
        return self.exam_report(exam_id)

    def exam_report(self, exam_id: int) -> str:
        ex = self.state.get_exam(exam_id)
        if not ex or not ex.get("weakness_json"):
            return "Exam not scored yet. Use `exam --id N --score` (interactive) or `--answers file`."
        w = json.loads(ex["weakness_json"])
        lines = [f"# Topic-Wise Mastery & Weakness Report - Exam #{exam_id} (Day {ex['day']})",
                 f"**Score:** {ex['score']:.2f} / {ex['max_score']:.0f}   |   Correct {w['correct']} · Wrong {w['wrong']} · Skipped {w['skipped']}\n",
                 "| Subject | Topic | Attempted | Correct | Accuracy | Mastery | Dominant error |", "|---|---|---|---|---|---|---|"]
        for r in w["matrix"]:
            lines.append(f"| {r['subject']} | {r['topic']} | {r['attempted']} | {r['correct']} | {r['accuracy']}% | {r['band']} | {r['dominant_error']} |")
        errs: dict[str, int] = {}
        for m in self.state.mistakes(unresolved_only=True, limit=500):
            errs[m["error_tag"]] = errs.get(m["error_tag"], 0) + 1
        if errs:
            lines.append("\n**Open mistake-log error profile:** " + ", ".join(f"{k}: {v}" for k, v in sorted(errs.items(), key=lambda kv: -kv[1])))
        lines.append("\n## Post-Day-75 revision priority (feeds revision mode)")
        for i, p in enumerate(w["priority"][:12], 1):
            lines.append(f"{i}. {p['subject']} / {p['topic']} - {p['accuracy']}% ({p['dominant_error']})")
        lines.append("\n_Mains/analytical part: submit your answers with `submit --kind mains` for rubric grading._")
        report = "\n".join(lines)
        (config.EXPORT_DIR / "exams" / f"exam{exam_id}_report.md").write_text(report, encoding="utf-8")
        return report

    # ================================================================ DAILY SUMMARY & RAG AI AGENT
    def daily_summary(self, day: int, plan: dict, n_mcqs: int, n_mains: int) -> str:
        kind = plan.get("kind", "study")
        items = plan.get("items", [])
        if kind == "exam":
            return (
                f"### Quarterly Grand Exam — Day {day}\n"
                f"Today is your **15-day Grand Exam** covering Days {max(1, day - config.BLOCK_DAYS + 1)}–{day}.\n\n"
                f"- **Part A:** {config.EXAM_MCQS} Prelims-style MCQs (+2 / −0.67 negative marking)\n"
                f"- **Part B:** {config.EXAM_MAINS} Mains / Analytical writing questions\n"
                f"- **Goal:** Benchmark retention, expose weak topics, and calibrate your next 15-day quarter."
            )
        if kind == "dpp":
            return (
                f"### Weekly 6-DPP Consolidation — Day {day}\n"
                f"Today is your **Weekly 6-DPP Practice Day** covering the past 6 study days.\n\n"
                f"- **6 DPP Sheets:** Concept short-answers + UPSC statement-type MCQs + Topic PYQs\n"
                f"- **Revision Drill:** {n_mcqs} mixed Prelims PYQs + {n_mains} Mains writing question\n"
                f"- **Goal:** Lock in this week's NCERTs before moving forward."
            )
        if not items:
            return (
                f"### Day {day} Overview\n"
                f"{plan.get('note', 'PYQ consolidation & active recall day.')}\n\n"
                f"- **Prelims Drill:** {n_mcqs} topic-matched PYQs\n"
                f"- **Mains Writing:** {n_mains} analytical question"
            )

        chap_lines = []
        ctx_hits: list[Hit] = []
        for it in items:
            chap_lines.append(f"- **{it['chapter']}** ({it['subject']}, Class {it['class_level']} · `{it['source_file']}` pp.{it['pages']})")
            orig_ch = it.get("orig_chapter", it["chapter"])
            sp = next((c["source_path"] for c in self.ret.db.list_chapters(subject_family=it["subject_family"])
                       if c["chapter"] == orig_ch and c["source_file"] == it["source_file"]), "")
            hits = self.ret.get_chapter_chunks(sp, orig_ch) if (self.ret.db and sp) else []
            if it.get("page_start") is not None and it.get("page_end") is not None:
                hits = [h for h in hits if it["page_start"] <= int(h.meta.get("page_start", 0) or 0) <= it["page_end"]] or hits
            if hits:
                ctx_hits.extend(hits[:3])

        if self.llm.available and ctx_hits:
            try:
                return self.llm.complete(
                    f"DAY {day} OF 75-DAY UPSC CSE FOUNDATION PLAN\n"
                    f"Chapters to read today:\n" + "\n".join(chap_lines) + "\n\n"
                    f"CONTEXT EXCERPTS:\n{build_context(ctx_hits, 14000)}\n\n"
                    f"Write a crisp, high-clarity Daily Summary (150-220 words) with:\n"
                    f"1. **Today's Mission** (what connects today's chapters & why they matter for UPSC CSE)\n"
                    f"2. **Core Themes to Watch For** (3-4 bullet points cited [source_file, p. X])\n"
                    f"3. **Daily Flow**: Read {len(items)} NCERT chapter(s) -> Review Revision Notes -> Solve {n_mcqs} Topic PYQs -> Write {n_mains} Mains Answer.",
                    max_tokens=900,
                    temperature=0.2,
                )
            except Exception:
                pass

        fams = ", ".join(plan.get("pyq_families") or ["General Studies"])
        papers = ", ".join(f"GS-{p}" for p in (plan.get("mains_papers") or [1]))
        return (
            f"### Today's Mission — Day {day} ({fams})\n"
            f"Build your foundation across **{len(items)} NCERT chapter(s)** mapped to **{papers}**, then test recall with **{n_mcqs} topic-linked Prelims PYQs** and **{n_mains} Mains writing question**.\n\n"
            + "\n".join(chap_lines) + "\n\n"
            f"**Recommended Flow:**\n"
            f"1. Read the chapter(s) below & mark each complete\n"
            f"2. Review & customize your **Revision Notes**\n"
            f"3. Attempt **{n_mcqs} Prelims PYQs** on these exact topics\n"
            f"4. Draft **1 Mains Answer** with directive breakdown & rubric grading"
        )

    def chat(self, question: str, scope: str = "today", day: int | None = None,
             history: list[dict] | None = None) -> dict:
        """Interactive RAG AI Agent grounded in the NCERT + PYQ corpus."""
        q = question.strip()
        if not q:
            return dict(answer_md="Ask a question about any NCERT concept, PYQ, or UPSC topic.", citations=[], used_llm=False)

        hits: list[Hit] = []
        if scope == "today" and day:
            plan = planner.plan_for_day(self.state, day)
            fams = plan.get("pyq_families") or None
            chs = [(i["source_file"], i.get("orig_chapter", i["chapter"])) for i in plan.get("items", []) if i.get("source_file")]
            # Pull chapter-specific hits + semantic hits in today's families
            for sf, ch in chs[:3]:
                sp = next((c["source_path"] for c in self.ret.db.list_chapters()
                           if c["source_file"] == sf and c["chapter"] == ch), None)
                if sp:
                    ch_hits = self.ret.get_chapter_chunks(sp, ch)
                    # Score chapter chunks lightly by keyword overlap with question
                    q_words = set(re.findall(r"[a-z0-9]{3,}", q.lower()))
                    ch_hits.sort(key=lambda h: sum(1 for w in q_words if w in h.text.lower()), reverse=True)
                    hits.extend(ch_hits[:4])
            hits.extend(self.ret.search(q, k=6, subject_family=fams))
        elif scope == "ncert":
            hits = self.ret.search(q, k=8, doc_type="ncert")
        elif scope == "pyq":
            hits = self.ret.search(q, k=5, doc_type="prelims_pyq") + self.ret.search(q, k=3, doc_type="mains_pyq")
        else:
            hits = self.ret.search(q, k=8)

        # Deduplicate while preserving order
        seen: set[str] = set()
        uniq: list[Hit] = []
        for h in hits:
            if h.id not in seen:
                seen.add(h.id)
                uniq.append(h)
        uniq = uniq[:8]

        citations = [
            dict(
                source_file=h.meta.get("source_file", ""),
                page_start=h.meta.get("page_start", 0),
                page_end=h.meta.get("page_end", 0),
                chapter=h.meta.get("chapter_or_topic", ""),
                doc_type=h.meta.get("doc_type", ""),
                snippet=re.sub(r"\s+", " ", h.text).strip()[:240],
            )
            for h in uniq
        ]

        llm_err = ""
        if self.llm.available:
            try:
                ans = self.llm.complete(
                    f"RETRIEVED CORPUS CONTEXT:\n{build_context(uniq, 18000)}\n\n"
                    f"ASPIRANT QUESTION: {q}\n\n"
                    f"Answer clearly for UPSC CSE preparation. Cite corpus facts as [source_file, p. X] and tag any broader exam synthesis as {OUTSIDE}.",
                    max_tokens=1600,
                    temperature=0.25,
                    history=history,
                )
                bad_cites = verify_citations(ans, uniq)
                if bad_cites:
                    ans += f"\n\n*⚠ Unverified citation(s) not in retrieved passages: {', '.join(bad_cites)}*"
                return dict(answer_md=ans, citations=citations, used_llm=True, unverified_citations=bad_cites)
            except Exception as ex:
                llm_err = f"\n\n*AI synthesis fallback ({type(ex).__name__}): showing grounded RAG passages.*"

        if not uniq:
            return dict(
                answer_md="No matching passages found in the indexed corpus. Try rephrasing or switching scope to **All Materials**.",
                citations=[],
                used_llm=False,
            )

        bullets = []
        for h in uniq[:5]:
            snip = re.sub(r"\s+", " ", h.text).strip()[:360]
            bullets.append(f"- **{h.meta.get('chapter_or_topic') or h.meta.get('source_file')}** {h.cite}: {snip}...")
        ans = (
            "### Grounded RAG Passages\n"
            "Here are the most relevant passages from your NCERT & PYQ corpus:\n\n"
            + "\n".join(bullets)
            + (llm_err or "\n\n*Tip: Add GROQ_API_KEY / MISTRAL_API_KEY in `.env` or Settings for conversational AI synthesis.*")
        )
        return dict(answer_md=ans, citations=citations, used_llm=False)
