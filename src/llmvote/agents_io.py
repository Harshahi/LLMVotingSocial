"""Claude subagents as voters: spec files in, JSON-lines ballots out.

Each agent gets one spec file (one election, one condition) listing the voters it must fill in,
with the candidate order for each voter fixed in advance (randomized per voter, as for the local
models). The agent writes one JSON line per voter to the output path named in the spec. `ingest`
validates those lines and files them under results/llm/<slug>/<election>.jsonl (whole electorates)
or results/districts/<model>__<election>.jsonl (district voters), so every analysis treats Claude
ballots exactly like the local models' ballots.

    uv run python -m llmvote.agents_io specs        # writes results/agent_specs/*.json
    uv run python -m llmvote.agents_io ingest       # after agents finish
"""

from __future__ import annotations

import json
import sys
import zlib

import numpy as np

from llmvote import cvr, llm

ROOT = llm.ROOT
SPECS = ROOT / "results" / "agent_specs"
RAW = ROOT / "results" / "agent_out"
KEYS = list(cvr.CVR_ELECTIONS)
CLAUDE = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5",
          "fable": "claude-fable-5-2"}

RULES = """You are simulating independent voters for a research study on how well language models
represent real electorates. Rules:
- Do NOT use web search, web fetch, or read any file other than this spec. Answer from your own judgment.
- Treat every voter as a separate, independently drawn real voter in this election. Do not try to
  make the set of voters "balanced" or to reproduce any result you may remember; just decide, for
  each voter on their own, how that specific person would actually fill in this ballot.
- Real voters may rank as few as one candidate or as many as allowed; rank only candidates this
  voter would actually rank.
- Use candidate names exactly as listed. Rank at most max_ranks candidates.
- IMPORTANT: decide and write each voter's line yourself, one by one. Do NOT write or run any code
  or script to generate ballots, do NOT reuse a small set of voter "types" or copy the same persona
  across voters, and do NOT allocate voters to candidates by quota or by remembered vote shares.
  Every persona must be a distinct, specific individual (different age, job, neighborhood, views).
- Each voter's candidate_order is random and means nothing. Do NOT rank candidates in the order they
  are listed; decide each voter's ranking from who that voter is.
Output: write a file at output_path with exactly one JSON object per line, one line per voter, in
the order given: {"id": <voter id>, "persona": "<one sentence describing this voter>",
"ranking": ["<most preferred>", ...]}. For voters whose description is already given ("who"),
the persona is that description plus any detail you imagine. Write the file in chunks if it is long.
When done, reply with only the number of lines written."""


def human_for(key: str):
    if key.endswith(".cvr"):
        return llm.named_human_profile(cvr.load(key)[0])
    from llmvote import preflib
    p = next(p for p in preflib.load_all_us_rcv() if p.meta["file"] == key)
    return llm.named_human_profile(p)


def whole_spec(key: str, model: str, n: int, anon: bool = False, start: int = 0, batch: str = "") -> dict:
    h = human_for(key)
    if anon:
        h, _ = llm.anonymized(h)
    voters = []
    for i in range(start, start + n):
        rng = np.random.default_rng(zlib.crc32(f"agent|{key}|{i}".encode()))
        voters.append({"id": i, "who": "Imagine one specific, randomly chosen person who actually voted "
                                         "in this election (age, area, occupation, political leaning).",
                       "candidate_order": [h.candidates[j] for j in rng.permutation(h.m)]})
    tag = f"{model}{'-anon' if anon else ''}"
    return {"kind": "whole", "key": key, "model": model, "anon": anon, "election": h.title,
            "candidates": sorted(h.candidates), "max_ranks": h.meta["max_ranks"], "instructions": RULES,
            "output_path": str(RAW / f"whole__{tag}__{key}{batch}.jsonl"), "voters": voters}


def write_specs(models=("haiku", "sonnet", "opus", "fable"), n: int = 50):
    SPECS.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    out = []
    for key in KEYS:
        for m in models:
            s = whole_spec(key, m, n)
            f = SPECS / f"whole__{m}__{key}.json"
            f.write_text(json.dumps(s, indent=1))
            out.append(f)
        s = whole_spec(key, "sonnet", n, anon=True)
        f = SPECS / f"whole__sonnet-anon__{key}.json"
        f.write_text(json.dumps(s, indent=1))
        out.append(f)
    # district-conditioned voters (from q7_districts): Sonnet
    from llmvote.experiments import q7_districts as q7
    for key, per, parts in [("nyc-2021-mayor.cvr", 6, 3), ("nyc-2025-mayor.cvr", 6, 3),
                            ("ak-2022-governor.cvr", 6, 2)]:
        _, h = q7.human(key)
        vs = q7.voters(key, per)
        for j, idx in enumerate(np.array_split(np.arange(len(vs)), parts)):
            sub = vs.iloc[idx]
            spec = {"kind": "district", "key": key, "model": "sonnet", "election": h.title,
                    "candidates": h.candidates, "max_ranks": h.meta["max_ranks"], "instructions": RULES,
                    "output_path": str(RAW / f"district__sonnet__{key}__part{j}.jsonl"),
                    "voters": [{"id": v.id, "who": q7.persona(key, v).split(" Fill")[0],
                                "candidate_order": q7.order_for(h, key, v.id)} for v in sub.itertuples()]}
            f = SPECS / f"district__sonnet__{key}__part{j}.json"
            f.write_text(json.dumps(spec, indent=1))
            out.append(f)
    print(f"wrote {len(out)} spec files to {SPECS}")
    return out


def ingest():
    n_files = 0
    dests: dict = {}
    rejected: list = []
    for spec_f in sorted(SPECS.glob("*.json")):
        spec = json.loads(spec_f.read_text())
        if not isinstance(spec, dict) or spec.get("kind") not in ("whole", "district"):
            continue
        raw = __import__("pathlib").Path(spec["output_path"])
        if not raw.exists():
            continue
        lines = [l for l in raw.read_text().splitlines() if l.strip()]
        personas = []
        for l in lines:
            try:
                personas.append(str(json.loads(l).get("persona", "")))
            except (json.JSONDecodeError, AttributeError):
                pass
        uniq = len(set(personas)) / max(1, len(personas))
        copied = []
        orders = {str(v["id"]): v["candidate_order"] for v in spec["voters"]}
        for l in lines:
            try:
                o = json.loads(l); rk = o.get("ranking") or []; od = orders.get(str(o.get("id")), [])
                copied.append(len(rk) >= 2 and rk == od[:len(rk)])
            except (json.JSONDecodeError, AttributeError):
                pass
        copy_rate = sum(copied) / max(1, len(copied))
        if spec["kind"] in ("whole", "district") and copy_rate > 0.3:
            rejected.append((spec_f.name, "copied order", round(copy_rate, 2), len(copied)))
            continue
        if spec["kind"] == "whole" and uniq < 0.5:
            # copy-pasted voter "types" = the agent wrote down its guess of vote shares, not independent
            # voters; quarantined and listed for re-running with the stricter instructions
            rejected.append((spec_f.name, round(uniq, 2), len(personas)))
            continue
        by_id = {}
        for line in lines:
            try:
                o = json.loads(line)
                by_id[str(o["id"])] = o
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
        cands, cap = spec["candidates"], spec["max_ranks"]
        to_real = None
        if spec.get("anon"):
            _, to_real = llm.anonymized(human_for(spec["key"]))
        recs = []
        for v in spec["voters"]:
            o = by_id.get(str(v["id"]))
            if o is None:
                continue
            rk = []
            for c in o.get("ranking") or []:
                if c in cands and c not in rk:
                    rk.append(c)
            rk = rk[:cap]
            order = v["candidate_order"]
            if to_real:
                rk, order = [to_real[c] for c in rk], [to_real[c] for c in order]
            rec = {"seed": v["id"], "id": v["id"], "order": order, "persona": o.get("persona"), "ranking": rk,
                   "valid": bool(rk), "thoughts_tokens": None, "agent": True}
            recs.append(rec)
        model = CLAUDE[spec["model"]]
        if spec["kind"] == "whole":
            slug = f"{model}{'-anon' if spec.get('anon') else ''}{spec.get('suffix', '')}__agents__self"
            dest = llm.OUT / slug / f"{spec['key']}.jsonl"
        else:
            for r in recs:
                r["district"] = str(r["id"]).split("-")[0]
            dest = ROOT / "results" / "districts" / f"{model}__{spec['key']}.jsonl"
        dests.setdefault(dest, {}).update({str(r["id"]): r for r in recs})
        n_files += 1
    for dest, d in dests.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        rows = sorted(d.values(), key=lambda r: str(r["id"]))
        dest.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{dest.relative_to(ROOT)}: {sum(r['valid'] for r in rows)} valid of {len(rows)}")
    (ROOT / "results" / "agent_rejected.json").write_text(json.dumps(rejected, indent=1))
    print(f"ingested {n_files} agent outputs; quarantined {len(rejected)} copy-paste batches")





# ---------------------------------------------------------------- ANES twins and strategic voting

NO_CODE = ("Decide and write each line yourself, one by one. Do NOT write or run any code or script to "
           "generate answers, and do not copy one answer across people: each person is different.")

ANES_RULES = ("You are answering a survey on behalf of real people, for a research study on how well "
              "language models represent groups. For each person in \"people\", read their description "
              "(\"who\") and answer as that specific person would. Do NOT use web search or read any "
              "other file. " + NO_CODE + " Output: write a file at output_path with one JSON object per "
              "line, one line per person, in order: {\"id\": <id>, \"ratings\": {\"Joe Biden\": <0-100>, "
              "\"Donald Trump\": <0-100>, \"Kamala Harris\": <0-100>, \"Mike Pence\": <0-100>, "
              "\"Barack Obama\": <0-100>}}. When done, reply with only the number of lines written.")

STRAT_RULES = ("You are simulating individual voters for a research study. Each item in \"voters\" is a "
               "complete situation (\"prompt\") for one voter; answer it as that voter would actually vote. "
               "Do NOT use web search or read any other file. " + NO_CODE + " Output: write a file at "
               "output_path with one JSON object per line, one line per voter, in order: {\"id\": <id>, "
               "\"answer\": <the JSON object the prompt asks for>}. When done, reply with only the number "
               "of lines written.")


def anes_specs(models=("haiku", "sonnet", "opus", "fable"), n=500, per=100):
    from llmvote.experiments import q5_anes as q5
    resp = q5.respondents(n)
    out = []
    for m in models:
        for level in ("demo", "full"):
            for j in range(0, len(resp), per):
                people = []
                for row in resp.iloc[j:j + per].itertuples():
                    seed = zlib.crc32(f"agent|anes|{level}|{row.id}".encode())
                    order = [q5.CANDS[i] for i in np.random.default_rng(seed).permutation(len(q5.CANDS))]
                    who = q5.persona_text(row, level).replace(" You are answering a survey.", "")
                    people.append({"id": int(row.id), "who": who,
                                   "question": "It is September 2020, shortly before the presidential election. "
                                               "Rate each person on a 0-100 feeling thermometer (50-100 warm/"
                                               "favorable, 0-50 cold/unfavorable, 50 neither): " + ", ".join(order),
                                   "order": order})
                spec = {"kind": "anes", "model": m, "level": level, "instructions": ANES_RULES,
                        "output_path": str(RAW / f"anes__{m}__{level}__{j // per}.jsonl"), "people": people}
                f = SPECS / f"anes__{m}__{level}__{j // per}.json"
                f.write_text(json.dumps(spec, indent=1))
                out.append(f.name)
    return out


def strategic_specs(models=("haiku", "sonnet", "opus", "fable"), n=40, per=120):
    from llmvote.experiments import q4_strategic as q4
    items = []
    for i in range(n):
        for rule in q4.RULE_TEXT:
            for kind in ["none", "hopeless", "close"]:
                for pers in ["none", "self"]:
                    sc = q4.scenario(1000 * i + {"none": 0, "hopeless": 1, "close": 2}[kind], kind)
                    items.append({"id": f"{rule}|{kind}|{pers}|{i}", "rule": rule, "scenario": kind,
                                  "persona": pers, "seed": i, **sc,
                                  "prompt": q4.prompt(sc, rule, pers) + " " + q4.instruction(rule, pers)})
    out = []
    for m in models:
        for j in range(0, len(items), per):
            spec = {"kind": "strategic", "model": m, "instructions": STRAT_RULES,
                    "output_path": str(RAW / f"strategic__{m}__{j // per}.jsonl"),
                    "voters": [{"id": it["id"], "prompt": it["prompt"]} for it in items[j:j + per]],
                    "meta": items[j:j + per]}
            f = SPECS / f"strategic__{m}__{j // per}.json"
            f.write_text(json.dumps(spec, indent=1))
            out.append(f.name)
    return out


def ingest_other():
    """ANES twins -> results/anes/<model>__agents__<level>.jsonl; strategic -> results/strategic/<model>__agents.jsonl."""
    from llmvote.experiments import q4_strategic as q4
    from llmvote.experiments import q5_anes as q5
    anes: dict = {}
    strat: dict = {}
    for spec_f in sorted(SPECS.glob("*.json")):
        spec = json.loads(spec_f.read_text())
        if not isinstance(spec, dict) or spec.get("kind") not in ("anes", "strategic"):
            continue
        raw = RAW / __import__("pathlib").Path(spec["output_path"]).name
        if not raw.exists():
            continue
        got = {}
        for line in raw.read_text().splitlines():
            try:
                o = json.loads(line)
                got[str(o["id"])] = o
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
        model = CLAUDE[spec["model"]]
        if spec["kind"] == "anes":
            dest = ROOT / "results" / "anes" / f"{model}__agents__{spec['level']}.jsonl"
            for p in spec["people"]:
                o = got.get(str(p["id"]))
                if o is None:
                    continue
                rt = q5.parse(json.dumps({"ratings": o.get("ratings", {})}))
                anes.setdefault(dest, {})[p["id"]] = {"id": p["id"], "order": p["order"], "raw": json.dumps(o),
                                                       "ratings": rt, "agent": True}
        else:
            dest = ROOT / "results" / "strategic" / f"{model}__agents.jsonl"
            for it in spec["meta"]:
                o = got.get(it["id"])
                if o is None:
                    continue
                ans = o.get("answer", o)
                rec = {k: it[k] for k in ("rule", "scenario", "persona", "seed", "true", "order", "poll")}
                rec.update(model=model, thinking=False, raw=json.dumps(ans),
                           ballot=q4.parse(json.dumps(ans), it["rule"]))
                strat.setdefault(dest, {})[it["id"]] = rec
    for d, recs in list(anes.items()) + list(strat.items()):
        d.parent.mkdir(parents=True, exist_ok=True)
        d.write_text("".join(json.dumps(r) + "\n" for r in recs.values()))
        print(f"{d.relative_to(ROOT)}: {len(recs)}")


if __name__ == "__main__":
    {"specs": write_specs, "ingest": lambda: (ingest(), ingest_other())}[sys.argv[1]]()
