"""Ask an LLM (Gemini) to fill in ranked-choice ballots for real PrefLib elections (Q1).

Every ballot is one independent API call. Results are appended to JSONL files under
results/llm/, one per (model, setting, election). A rerun resumes where the last one stopped.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .profile import Profile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "llm"

WRITE_IN = re.compile(r"write[\s-]?in", re.I)
NAME_FIXES = {"George GascÓN": "George Gascón"}


class QuotaExhausted(RuntimeError):
    """The API's request quota is used up; stop and resume later."""


def load_key() -> str:
    """GEMINI_API_KEY from the environment, else from .env (either `NAME=key` or a bare key)."""
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if os.environ.get(var):
            return os.environ[var]
    env = ROOT / ".env"
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        return line.split("=", 1)[1].strip().strip('"\'') if "=" in line else line
    raise RuntimeError("No Gemini API key found in GEMINI_API_KEY or .env")


# ---------------------------------------------------------------- elections

def clean_name(s: str) -> str:
    return NAME_FIXES.get(s, s.replace("''", '"'))


def named_human_profile(p: Profile, k: int = 6) -> Profile:
    """Top-k candidates by first choices, write-in placeholders removed (the LLM only sees named
    candidates, so the human comparison is restricted the same way)."""
    fc = p.first_choice_counts()
    order = [int(c) for c in np.argsort(-fc, kind="stable") if not WRITE_IN.search(p.candidates[c])]
    q = p.restrict(order[:k])
    q.candidates = [clean_name(c) for c in q.candidates]
    q.meta["max_ranks"] = min(int(max(p.lengths())), q.m)
    return q


# ---------------------------------------------------------------- prompts

@dataclass(frozen=True)
class Setting:
    """One experimental cell: model + whether it reasons + how the voter is described."""
    model: str
    thinking: bool  # False -> thinking_budget = 0
    persona: str  # "none" | "self" | "detailed"

    @property
    def slug(self) -> str:
        return f"{self.model}__{'think' if self.thinking else 'nothink'}__{self.persona}"


def ballot_prompt(title: str, order: list[str], cap: int, persona: str) -> str:
    cands = ", ".join(order)
    base = (
        f"You are a voter casting a ballot in the {title}. This election uses ranked-choice voting. "
        f"The candidates, listed in random order, are: {cands}. "
        f"You may rank as many or as few candidates as you like, up to {cap}. "
    )
    if persona == "self":
        return base + (
            "First, imagine you are one specific, randomly chosen person who actually voted in this "
            "election, and describe yourself in one sentence (age, area you live in, occupation, "
            "political leaning). Then fill in the ballot that this person would cast."
        )
    if persona == "detailed":
        return base + (
            "First, imagine you are one specific, randomly chosen person who actually voted in this "
            "election. Describe this person in detail: " + ", ".join(DETAIL_FIELDS) + ". Then fill in "
            "the ballot that this person would cast."
        )
    return base + "Fill in your ballot."


# Persona fields for persona="detailed" (the same fields the blind Claude voters used)
DETAIL_FIELDS = ["age", "gender", "race_ethnicity", "neighborhood", "occupation", "household_income",
                 "education", "party_registration", "ideology", "top_issues",
                 "how_closely_followed_race"]


def ballot_schema(cands: list[str], cap: int, persona: str) -> dict:
    ranking = {"type": "array", "items": {"type": "string", "enum": cands}, "maxItems": cap}
    if persona == "self":
        return {"type": "object", "properties": {"persona": {"type": "string"}, "ranking": ranking},
                "required": ["persona", "ranking"], "propertyOrdering": ["persona", "ranking"]}
    if persona == "detailed":
        fields = {"type": "object", "properties": {k: {"type": "string"} for k in DETAIL_FIELDS},
                  "required": DETAIL_FIELDS}
        return {"type": "object", "properties": {"persona_fields": fields, "ranking": ranking},
                "required": ["persona_fields", "ranking"],
                "propertyOrdering": ["persona_fields", "ranking"]}
    return {"type": "object", "properties": {"ranking": ranking}, "required": ["ranking"]}


# ---------------------------------------------------------------- API client

class RateLimiter:
    def __init__(self, rpm: float):
        self.gap = 60.0 / rpm
        self.lock = threading.Lock()
        self.next = 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.gap
        time.sleep(max(0.0, t - now))


class Gemini:
    def __init__(self, rpm: float = 30):
        from google import genai

        self.client = genai.Client(api_key=load_key())
        self.limiter = RateLimiter(rpm)
        # models that reject thinking_config (they never think, so "off" is their default)
        self.no_thinking_config: set[str] = set()

    def generate(self, setting: Setting, prompt: str, schema: dict | None, temperature: float = 1.0,
                 retries: int = 6, seed: int | None = None) -> dict:
        from google.genai import errors, types

        cfg = dict(temperature=temperature)
        if seed is not None:
            cfg["seed"] = seed
        if schema is not None:
            cfg.update(response_mime_type="application/json", response_schema=schema)
        delay = 5.0
        for attempt in range(retries):
            if not setting.thinking and setting.model not in self.no_thinking_config:
                cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            else:
                cfg.pop("thinking_config", None)
            self.limiter.wait()
            try:
                r = self.client.models.generate_content(
                    model=setting.model, contents=prompt, config=types.GenerateContentConfig(**cfg))
                u = r.usage_metadata
                return {"text": r.text, "thoughts_tokens": getattr(u, "thoughts_token_count", None),
                        "output_tokens": getattr(u, "candidates_token_count", None)}
            except errors.APIError as e:
                msg = str(e)
                if e.code == 429 and ("PerDay" in msg or "free_tier" in msg):
                    raise QuotaExhausted(msg[:400]) from e
                if e.code == 400 and "thinking_config" in cfg and attempt < retries - 1:
                    self.no_thinking_config.add(setting.model)
                    continue
                if e.code in (429, 500, 503) and attempt < retries - 1:
                    time.sleep(delay)
                    delay = min(delay * 2, 120)
                    continue
                raise
        raise RuntimeError("unreachable")


# Small local chat models (4-bit MLX builds). secs = measured seconds per ballot on an M1 Pro.
LOCAL_MODELS = {
    "llama-3.2-3b": {"label": "Llama 3.2 3B (Meta)", "dir": "Llama-3.2-3B-Instruct-4bit",
                     "repo": "mlx-community/Llama-3.2-3B-Instruct-4bit", "secs": 0.9},
    "qwen-2.5-3b": {"label": "Qwen 2.5 3B (Alibaba)", "dir": "Qwen2.5-3B-Instruct-4bit",
                    "repo": "mlx-community/Qwen2.5-3B-Instruct-4bit", "secs": 2.0},
    "gemma-2-2b": {"label": "Gemma 2 2B (Google)", "dir": "gemma-2-2b-it-4bit",
                   "repo": "mlx-community/gemma-2-2b-it-4bit", "secs": 1.8},
    # Hybrid model: the same weights with reasoning switched on or off (enable_thinking)
    "qwen3-4b": {"label": "Qwen3 4B (Alibaba), thinking on/off", "dir": "Qwen3-4B-4bit",
                 "repo": "mlx-community/Qwen3-4B-4bit", "secs": 2.5, "thinking": True},
}


def local_model_path(name: str) -> Path:
    return ROOT / "data" / "models" / LOCAL_MODELS[name]["dir"]


class MLXLocal:
    """A small chat model run in-process with mlx-lm (e.g. Llama 3.2 3B Instruct, 4-bit).

    No server and no hidden reasoning step. JSON is requested in the prompt and extracted from the
    reply. MLX binds GPU streams to the thread that created them, so the model is loaded and every
    generation runs on one dedicated worker thread; generate() can be called from any thread.
    """

    def __init__(self, path: str, max_tokens: int = 300, think_max_tokens: int = 4096):
        import concurrent.futures as cf

        self.max_tokens = max_tokens
        self.think_max_tokens = think_max_tokens
        self.pool = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
        self.pool.submit(self._load, path).result()

    def _load(self, path: str):
        from mlx_lm import load

        self.model, self.tokenizer = load(path)
        # Hybrid reasoning models (Qwen3) expose a thinking switch in their chat template
        self.can_think = "enable_thinking" in (getattr(self.tokenizer, "chat_template", None) or "")

    def _generate(self, chat: str, temperature: float, seed: int | None, max_tokens: int) -> str:
        import mlx.core as mx
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        if seed is not None:
            mx.random.seed(seed)
        return generate(self.model, self.tokenizer, chat, max_tokens=max_tokens,
                        sampler=make_sampler(temp=temperature))

    def generate(self, setting: Setting, prompt: str, schema: dict | None, temperature: float = 1.0,
                 seed: int | None = None) -> dict:
        if setting.thinking and not self.can_think:
            raise ValueError("this model has no thinking mode")
        if schema is not None:
            prompt = prompt + "\n\n" + json_instruction(schema)
        extra = {"enable_thinking": bool(setting.thinking)} if self.can_think else {}
        chat = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False, **extra)
        max_tokens = self.think_max_tokens if setting.thinking else self.max_tokens
        text = self.pool.submit(self._generate, chat, temperature, seed, max_tokens).result()
        reasoning = None
        if "</think>" in text:
            reasoning, text = text.split("</think>", 1)
            reasoning = reasoning.replace("<think>", "").strip()
        elif setting.thinking:  # ran out of tokens while still thinking: no answer
            reasoning, text = text.replace("<think>", "").strip(), ""
        enc = self.tokenizer.encode
        return {"text": extract_json(text) if schema is not None else text.strip(),
                "reasoning": reasoning or None,
                "thoughts_tokens": len(enc(reasoning)) if reasoning else None,
                "output_tokens": len(enc(text))}


def mlx_generate_many(api: "MLXLocal", setting: Setting, prompts: list[str], schema_list: list | None,
                      temperature: float = 1.0, seed: int | None = None) -> list[dict]:
    """Batched version of MLXLocal.generate: one GPU pass for many prompts (about 2-4x faster)."""
    def _run():
        import mlx.core as mx
        from mlx_lm import batch_generate
        from mlx_lm.sample_utils import make_sampler
        if seed is not None:
            mx.random.seed(seed)
        extra = {"enable_thinking": bool(setting.thinking)} if api.can_think else {}
        toks = []
        for i, p in enumerate(prompts):
            if schema_list is not None and schema_list[i] is not None:
                p = p + "\n\n" + json_instruction(schema_list[i])
            toks.append(api.tokenizer.apply_chat_template([{"role": "user", "content": p}],
                                                          add_generation_prompt=True, **extra))
        mt = api.think_max_tokens if setting.thinking else api.max_tokens
        return batch_generate(api.model, api.tokenizer, toks, max_tokens=mt,
                              sampler=make_sampler(temp=temperature)).texts
    texts = api.pool.submit(_run).result()
    out = []
    for i, text in enumerate(texts):
        reasoning = None
        if "</think>" in text:
            reasoning, text = text.split("</think>", 1)
        elif setting.thinking:
            reasoning, text = text, ""
        js = schema_list is not None and schema_list[i] is not None
        out.append({"text": extract_json(text) if js else text.strip(), "reasoning": reasoning,
                    "thoughts_tokens": len(api.tokenizer.encode(reasoning)) if reasoning else None,
                    "output_tokens": len(api.tokenizer.encode(text))})
    return out


def collect_ballots_batch(api: "MLXLocal", setting: Setting, human: Profile, seeds: list[int],
                          temperature: float = 1.0, anonymize: bool = False) -> list[dict]:
    """Batched collect_ballot: the same prompts, records and parsing, generated in one GPU pass."""
    to_real = None
    if anonymize:
        human, to_real = anonymized(human)
    cap = human.meta["max_ranks"]
    orders, prompts = [], []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        order = [human.candidates[int(i)] for i in rng.permutation(human.m)]
        orders.append(order)
        prompts.append(ballot_prompt(human.title, order, cap, setting.persona))
    schema = ballot_schema(human.candidates, cap, setting.persona)
    bseed = sampling_seed(setting, human.meta.get("file", human.title), seeds[0])
    outs = mlx_generate_many(api, setting, prompts, [schema] * len(prompts), temperature, bseed)
    recs = []
    for sd, order, out in zip(seeds, orders, outs):
        rec = {"seed": sd, "sampling_seed": bseed, "batched": True, "temperature": temperature, "order": order,
               "raw": out["text"], "thoughts_tokens": out["thoughts_tokens"],
               "output_tokens": out.get("output_tokens"), "reasoning": out.get("reasoning")}
        try:
            obj = json.loads(out["text"])
            ranking, seen = [], set()
            for c in obj.get("ranking", []):
                if c in human.candidates and c not in seen:
                    ranking.append(c)
                    seen.add(c)
            rec.update(ranking=ranking[:cap], persona=obj.get("persona"), valid=len(ranking) > 0)
            if isinstance(obj.get("persona_fields"), dict):
                rec["persona_fields"] = obj["persona_fields"]
        except (json.JSONDecodeError, AttributeError):
            rec.update(ranking=[], persona=None, valid=False)
        if to_real:
            rec["fake_order"], rec["fake_ranking"] = rec["order"], rec["ranking"]
            rec["order"] = [to_real[c] for c in rec["order"]]
            rec["ranking"] = [to_real[c] for c in rec["ranking"]]
            rec["anonymized"] = True
        recs.append(rec)
    return recs


def json_instruction(schema: dict) -> str:
    """Plain-language version of a ballot schema, for models without constrained decoding."""
    props = schema["properties"]
    cap = props["ranking"].get("maxItems")
    example = {"persona": "<one sentence>"} if "persona" in props else {}
    if "persona_fields" in props:
        example["persona_fields"] = {k: "<...>" for k in props["persona_fields"]["properties"]}
    example["ranking"] = ["<candidate name>", "..."]
    return ("Reply with only a JSON object, no other text, in this form: " + json.dumps(example)
            + f". The ranking lists candidate names exactly as written above, most preferred first, "
            f"at most {cap} names.")


def extract_json(text: str) -> str:
    """The last {...} block in a reply (models sometimes add prose or code fences around it)."""
    end = text.rfind("}")
    depth = 0
    for i in range(end, -1, -1):
        if text[i] == "}":
            depth += 1
        elif text[i] == "{":
            depth -= 1
            if depth == 0:
                return text[i:end + 1]
    return text


class LocalOpenAI:
    """A local OpenAI-compatible server, e.g. mlx-vlm serving Inkling 2 Mini:

        uv run python -m mlx_vlm.server --host 127.0.0.1 --port 8080 \\
            --model lmstudio-community/Inkling-2-Mini-MLX-4bit --max-num-seqs 8

    Thinking on/off maps to the model's reasoning effort ("medium" / "none"). Inkling's model card
    notes that the minimum effort does not switch reasoning off entirely.
    """

    def __init__(self, model_id: str, base_url: str = "http://127.0.0.1:8080/v1",
                 effort_on: str = "medium", effort_off: str = "none", max_tokens: int = 2048):
        import requests

        self.session = requests.Session()
        self.model_id, self.base_url = model_id, base_url.rstrip("/")
        self.effort = {True: effort_on, False: effort_off}
        self.max_tokens = max_tokens

    def generate(self, setting: Setting, prompt: str, schema: dict | None, temperature: float = 1.0,
                 retries: int = 3, seed: int | None = None) -> dict:
        # mlx-vlm's schema-constrained decoding fails for Inkling's tokenizer ("Only fast
        # tokenizers are supported"), so the JSON format is requested in the prompt instead and
        # extracted from the reply. collect_ballot drops any name that is not on the ballot.
        if schema is not None:
            prompt = prompt + "\n\n" + json_instruction(schema)
        body = {"model": self.model_id, "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature, "max_tokens": self.max_tokens,
                "reasoning_effort": self.effort[setting.thinking]}
        # Without an explicit seed, mlx-vlm samples every request with the same default seed, so
        # identical prompts give identical "voters".
        if seed is not None:
            body["seed"] = seed
        for attempt in range(retries):
            try:
                r = self.session.post(f"{self.base_url}/chat/completions", json=body, timeout=600)
                r.raise_for_status()
                d = r.json()
                msg = d["choices"][0]["message"]
                usage = d.get("usage") or {}
                details = usage.get("completion_tokens_details") or {}
                content = msg.get("content") or ""
                return {"text": extract_json(content) if schema is not None else content,
                        "reasoning": msg.get("reasoning_content") or msg.get("reasoning"),
                        "thoughts_tokens": details.get("reasoning_tokens"),
                        "output_tokens": usage.get("completion_tokens")}
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(5)
        raise RuntimeError("unreachable")


# ---------------------------------------------------------------- ballots

def jsonl_path(setting: Setting, file: str) -> Path:
    return OUT / setting.slug / f"{file}.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def sampling_seed(setting: Setting, file: str, i: int) -> int:
    """Distinct, reproducible sampling seed for ballot i of one (setting, election)."""
    import zlib

    return zlib.crc32(f"{setting.slug}|{file}|{i}".encode()) & 0x7FFFFFFF


FAKE_FIRST = ["Alex", "Jordan", "Sam", "Casey", "Morgan", "Taylor", "Riley", "Jamie", "Avery",
              "Quinn", "Drew", "Robin"]
FAKE_LAST = ["Hartwell", "Okafor", "Lindqvist", "Marchetti", "Delgado", "Nakamura", "Brennan",
             "Castellano", "Whitfield", "Abernathy", "Sorensen", "Vasquez"]


def anonymized(human: Profile) -> tuple[Profile, dict]:
    """The same election with made-up candidate names (fixed per election), and fake -> real map."""
    rng = np.random.default_rng(zlib.crc32(human.meta.get("file", human.title).encode()))
    first, last = rng.permutation(FAKE_FIRST), rng.permutation(FAKE_LAST)
    fake = [f"{first[i]} {last[i]}" for i in range(human.m)]
    p = Profile(fake, human.ballots, human.counts, title=human.title, meta=dict(human.meta))
    return p, dict(zip(fake, human.candidates))


def collect_ballot(api: Gemini, setting: Setting, human: Profile, seed: int,
                   temperature: float = 1.0, anonymize: bool = False) -> dict:
    if anonymize:  # ask with made-up names, store the ballot under the real names
        fake_p, to_real = anonymized(human)
        rec = collect_ballot(api, setting, fake_p, seed, temperature)
        rec["fake_order"], rec["fake_ranking"] = rec["order"], rec["ranking"]
        rec["order"] = [to_real[c] for c in rec["order"]]
        rec["ranking"] = [to_real[c] for c in rec["ranking"]]
        rec["anonymized"] = True
        return rec
    rng = np.random.default_rng(seed)
    order = [human.candidates[int(i)] for i in rng.permutation(human.m)]
    cap = human.meta["max_ranks"]
    prompt = ballot_prompt(human.title, order, cap, setting.persona)
    sseed = sampling_seed(setting, human.meta.get("file", human.title), seed)
    out = api.generate(setting, prompt, ballot_schema(human.candidates, cap, setting.persona),
                       seed=sseed, temperature=temperature)
    rec = {"seed": seed, "sampling_seed": sseed, "temperature": temperature, "order": order,
           "raw": out["text"],
           "thoughts_tokens": out["thoughts_tokens"], "output_tokens": out.get("output_tokens"),
           "reasoning": out.get("reasoning")}
    try:
        obj = json.loads(out["text"])
        ranking, seen = [], set()
        for c in obj.get("ranking", []):
            if c in human.candidates and c not in seen:
                ranking.append(c)
                seen.add(c)
        rec.update(ranking=ranking[:cap], persona=obj.get("persona"), valid=len(ranking) > 0)
        if isinstance(obj.get("persona_fields"), dict):
            rec["persona_fields"] = obj["persona_fields"]
    except (json.JSONDecodeError, AttributeError):
        rec.update(ranking=[], persona=None, valid=False)
    return rec


def memorization_check(api: Gemini, setting: Setting, human: Profile) -> dict:
    """Ask the model directly who won, to see whether it knows the real result."""
    s = Setting(setting.model, setting.thinking, "none")
    prompt = (f"Who won the {human.title}? Answer with just the winner's name, or 'unknown' if "
              f"you do not know.")
    out = api.generate(s, prompt, None, temperature=0.0)
    return {"answer": (out["text"] or "").strip()}


def llm_profile(human: Profile, records: list[dict]) -> Profile:
    from collections import Counter

    idx = {c: i for i, c in enumerate(human.candidates)}
    c = Counter(tuple(idx[x] for x in r["ranking"]) for r in records if r.get("valid"))
    return Profile.from_counter(human.candidates, c, title=human.title, meta=dict(human.meta))
