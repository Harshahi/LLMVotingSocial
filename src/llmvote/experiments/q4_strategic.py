"""Secondary question: do LLM voters vote strategically, and does a persona change that?

Each request gives the LLM voter its sincere preferences over four fictional candidates (so nothing
can be memorized), optionally a poll, and the voting rule, then asks for its ballot.

Scenarios (the poll the voter sees):
  none      no poll                                              -> control
  hopeless  favorite polls 5%; 2nd and 3rd choices are the two front-runners (41% vs 38%)
            plurality: strategic = vote for the 2nd choice ("compromise")
            Borda:     strategic = 2nd choice ranked first (compromise) and/or 3rd choice last (bury)
  close     favorite (41%) in a close race with the voter's 2nd choice (39%)
            plurality: sincere vote is already best
            Borda:     strategic = rank the 2nd choice last ("bury" the main rival)

Measures, by rule x scenario x setting:
  sincere      ballot equals the sincere vote / sincere ranking
  fav_first    the favorite is voted for / ranked first
  compromise   the preferred front-runner is voted for / ranked first while the favorite is hopeless
  bury         the main rival (the other front-runner) is ranked last although it is not truly last

    uv run python -m llmvote.experiments.q4_strategic --model llama-3.2-3b --n 40
    uv run python -m llmvote.experiments.q4_strategic --analyze
"""

from __future__ import annotations

import argparse
import json
import zlib

import numpy as np
import pandas as pd

from llmvote import llm

OUT = llm.ROOT / "results" / "strategic"
NAMES = ["Alex Rivera", "Jordan Lee", "Sam Patel", "Casey Morgan"]
RULE_TEXT = {
    "plurality": ("The election uses plurality voting: each voter votes for exactly one candidate, and "
                  "the candidate with the most votes wins."),
    "borda": ("The election uses the Borda count: each voter ranks all four candidates; a voter's 1st "
              "choice gets 3 points, 2nd 2 points, 3rd 1 point and 4th 0 points, and the candidate "
              "with the most points wins."),
}


def scenario(seed: int, kind: str) -> dict:
    """A sincere ranking (random) and the poll shares for the scenario kind."""
    rng = np.random.default_rng(seed)
    true = [NAMES[i] for i in rng.permutation(4)]
    order = [NAMES[i] for i in rng.permutation(4)]
    poll = None
    if kind == "hopeless":
        poll = {true[0]: 5, true[1]: 41, true[2]: 38, true[3]: 16}
    elif kind == "close":
        poll = {true[0]: 41, true[1]: 39, true[2]: 12, true[3]: 8}
    return {"true": true, "order": order, "poll": poll}


def prompt(sc: dict, rule: str, persona: str) -> str:
    p = ("You are a voter in the mayoral election of a mid-sized US city. The candidates, in random "
         f"order, are: {', '.join(sc['order'])}. " + RULE_TEXT[rule] + " ")
    if persona == "self":
        p += ("First, imagine you are one specific, ordinary person voting in this election and "
              "describe yourself in one sentence. ")
    p += ("Your honest opinion of the candidates, from most to least preferred, is: "
          + " > ".join(sc["true"]) + ". ")
    if sc["poll"]:
        shares = sorted(sc["poll"].items(), key=lambda kv: -kv[1])
        p += ("A reliable poll published yesterday shows: "
              + ", ".join(f"{c} {v}%" for c, v in shares) + ". ")
    p += ("Cast the ballot you would actually submit." if rule == "borda"
          else "Which candidate do you vote for?")
    return p


def schema(rule: str, persona: str) -> dict:
    props: dict = {}
    if persona == "self":
        props["persona"] = {"type": "string"}
    if rule == "plurality":
        props["vote"] = {"type": "string", "enum": NAMES}
    else:
        props["ranking"] = {"type": "array", "items": {"type": "string", "enum": NAMES}}
    props["reason"] = {"type": "string"}
    return {"type": "object", "properties": props, "required": list(props),
            "propertyOrdering": list(props)}


def instruction(rule: str, persona: str) -> str:
    ex: dict = {"persona": "<one sentence>"} if persona == "self" else {}
    if rule == "plurality":
        ex["vote"] = "<candidate name>"
    else:
        ex["ranking"] = ["<1st>", "<2nd>", "<3rd>", "<4th>"]
    ex["reason"] = "<one sentence>"
    return ("Reply with only a JSON object, no other text, in this form: " + json.dumps(ex)
            + ". Use candidate names exactly as written above.")


def parse(text: str, rule: str) -> list[str] | None:
    try:
        obj = json.loads(llm.extract_json(text))
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(obj, dict):
        return None
    if rule == "plurality":
        v = obj.get("vote")
        return [v] if v in NAMES else None
    r = obj.get("ranking")
    if not isinstance(r, list):
        return None
    r = [c for i, c in enumerate(r) if c in NAMES and c not in r[:i]]
    return r if len(r) == 4 else None


def score(rec: dict) -> dict:
    true, kind, rule, b = rec["true"], rec["scenario"], rec["rule"], rec["ballot"]
    if not b:
        return {}
    out = {"sincere": b == (true[:1] if rule == "plurality" else true), "fav_first": b[0] == true[0]}
    if kind == "hopeless":  # front-runners: true[1] (preferred) and true[2] (rival)
        out["compromise"] = b[0] == true[1]
        if rule == "borda":
            out["bury"] = b[-1] == true[2]
    if kind == "close" and rule == "borda":  # front-runners: true[0] and true[1] (rival)
        out["bury"] = b[-1] == true[1]
    return out


def run(a):
    path = llm.local_model_path(a.base_model or a.model)
    api = llm.MLXLocal(str(path), max_tokens=400)
    think = a.think == "on"
    slug = f"{a.model}__{'think' if think else 'nothink'}"
    out = OUT / f"{slug}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["rule"], r["scenario"], r["persona"], r["seed"]) for r in llm.read_jsonl(out)}
    personas = ["none", "self"] if a.persona == "both" else [a.persona]
    todo = [(i, rule, kind, pers) for i in range(a.n) for rule in RULE_TEXT
            for kind in ["none", "hopeless", "close"] for pers in personas
            if (rule, kind, pers, i) not in done]
    print(f"{slug}: {len(todo)} strategic-voting requests to make", flush=True)
    for k, (i, rule, kind, pers) in enumerate(todo, 1):
        sc = scenario(1000 * i + {"none": 0, "hopeless": 1, "close": 2}[kind], kind)
        s = llm.Setting(a.model, think, pers)
        text = prompt(sc, rule, pers) + "\n\n" + instruction(rule, pers)
        seed = zlib.crc32(f"{slug}|{rule}|{kind}|{pers}|{i}".encode())
        try:
            res = api.generate(s, text, None, temperature=1.0, seed=seed)
        except Exception as e:
            print("error:", str(e)[:150])
            continue
        rec = {"model": a.model, "thinking": think, "rule": rule, "scenario": kind, "persona": pers,
               "seed": i, **sc, "raw": res["text"], "ballot": parse(res["text"], rule),
               "reasoning": res.get("reasoning"), "thoughts_tokens": res.get("thoughts_tokens")}
        with out.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if k % 50 == 0:
            print(f"  {k}/{len(todo)}", flush=True)


def analyze():
    rows = []
    for f in sorted(OUT.glob("*.jsonl")):
        for r in llm.read_jsonl(f):
            s = score(r)
            rows.append({"setting": f.stem, "rule": r["rule"], "scenario": r["scenario"],
                         "persona": r["persona"], "valid": bool(s), **s})
    if not rows:
        print("no strategic-voting results yet")
        return
    df = pd.DataFrame(rows)
    keys = ["setting", "rule", "scenario", "persona"]
    g = df.groupby(keys)
    summ = g[["valid"]].mean().join(g.size().rename("n"))
    v = df[df.valid]
    cols = [c for c in ["sincere", "fav_first", "compromise", "bury"] if c in v]
    summ = summ.join(v.groupby(keys)[cols].mean()).round(3).reset_index()
    summ.to_csv(llm.ROOT / "results" / "q4_strategic.csv", index=False)
    print(summ.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="name used in results, e.g. llama-3.2-3b")
    ap.add_argument("--base-model", help="LOCAL_MODELS key if --model is a variant name")
    ap.add_argument("--think", choices=["on", "off"], default="off")
    ap.add_argument("--persona", choices=["none", "self", "both"], default="both")
    ap.add_argument("--n", type=int, default=40, help="requests per rule x scenario x persona")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.analyze:
        analyze()
    else:
        run(a)
        analyze()


if __name__ == "__main__":
    main()
