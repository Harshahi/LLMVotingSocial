"""Q1 pilot: collect LLM ballots for the PrefLib RCV elections.

    uv run python -m llmvote.experiments.q1_llm_ballots --n 50
    uv run python -m llmvote.experiments.q1_llm_ballots --models gemini-3.5-flash --think both --persona both

Ballots are collected round-robin across elections and settings (ballot 1 everywhere, then ballot
2, ...), so a run cut short by quota still covers every election evenly. Reruns resume. Writes
results/llm/<setting>/<file>.jsonl and results/llm/memorization.jsonl.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import threading
import warnings

from llmvote import llm, preflib

warnings.filterwarnings("ignore", category=SyntaxWarning)

SKIP = {"00018-00000001.soi", "00018-00000003.soi"}


def settings_from_args(a) -> list[llm.Setting]:
    thinks = {"on": [True], "off": [False], "both": [False, True]}[a.think]
    personas = {"none": ["none"], "self": ["self"], "detailed": ["detailed"],
                "both": ["none", "self"]}[a.persona]
    return [llm.Setting(m, t, p) for m in a.models for t in thinks for p in personas]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["gemini-3.5-flash"])
    ap.add_argument("--think", choices=["on", "off", "both"], default="off")
    ap.add_argument("--persona", choices=["none", "self", "detailed", "both"], default="both")
    ap.add_argument("--max-tokens", type=int, default=300, help="answer length cap (mlx backend)")
    ap.add_argument("--anonymize", action="store_true",
                    help="replace candidate names with made-up ones (control for name recognition); "
                         "give the run its own --models name, e.g. llama-3.2-3b-anon")
    ap.add_argument("--batch", type=int, default=1, help="mlx backend: ballots generated per GPU pass")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="sampling temperature; give the run its own --models name, e.g. llama-3.2-3b-t0.5")
    ap.add_argument("--n", type=int, default=50, help="ballots per election per setting")
    ap.add_argument("--elections", nargs="*", help="PrefLib file names (default: all 33)")
    ap.add_argument("--rpm", type=float, default=60, help="max requests per minute")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-memorization", action="store_true")
    ap.add_argument("--backend", choices=["gemini", "local", "mlx"], default="gemini",
                    help="local = an OpenAI-compatible server (e.g. mlx-vlm serving Inkling 2 Mini); "
                         "mlx = a small chat model run in-process with mlx-lm (path in --local-model)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--local-model", default="lmstudio-community/Inkling-2-Mini-MLX-4bit",
                    help="model id sent to the local server; --models sets the name used in results")
    a = ap.parse_args()

    humans = {}
    from llmvote import cvr
    for p in list(preflib.load_all_us_rcv()) + cvr.load_all():
        f = p.meta["file"]
        if f in SKIP or (a.elections and f not in a.elections):
            continue
        humans[f] = llm.named_human_profile(p)
    settings = settings_from_args(a)
    if a.backend == "local":
        api = llm.LocalOpenAI(a.local_model, a.base_url)
    elif a.backend == "mlx":
        api = llm.MLXLocal(a.local_model, max_tokens=a.max_tokens)
    else:
        api = llm.Gemini(rpm=a.rpm)
    lock = threading.Lock()
    stop = threading.Event()

    # memorization check: one question per (model, thinking) and election
    if not a.no_memorization:
        mem_path = llm.OUT / "memorization.jsonl"
        done = {(r["model"], r["thinking"], r["file"]) for r in llm.read_jsonl(mem_path)}
        for s in {llm.Setting(x.model, x.thinking, "none") for x in settings}:
            for f, h in humans.items():
                if (s.model, s.thinking, f) in done or stop.is_set():
                    continue
                try:
                    rec = llm.memorization_check(api, s, h)
                except llm.QuotaExhausted as e:
                    print("Quota exhausted during memorization check:", str(e)[:200])
                    stop.set()
                    break
                except Exception as e:
                    print(f"memorization check failed for {s.model} {f}: {str(e)[:150]}")
                    continue
                rec.update(model=s.model, thinking=s.thinking, file=f, title=h.title,
                           candidates=h.candidates)
                mem_path.parent.mkdir(parents=True, exist_ok=True)
                with mem_path.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")

    # ballots: build the round-robin to-do list
    have = {(s.slug, f): len(llm.read_jsonl(llm.jsonl_path(s, f))) for s in settings for f in humans}
    todo = [(i, s, f) for i in range(a.n) for s in settings for f in humans if have[(s.slug, f)] <= i]
    print(f"{len(settings)} settings x {len(humans)} elections x {a.n} ballots; "
          f"{len(todo)} to collect")

    def work(item):
        i, s, f = item
        if stop.is_set():
            return 0
        try:
            rec = llm.collect_ballot(api, s, humans[f], seed=i, temperature=a.temperature,
                                     anonymize=a.anonymize)
        except llm.QuotaExhausted as e:
            if not stop.is_set():
                print("Quota exhausted; stopping. Rerun later to resume.\n ", str(e)[:200])
            stop.set()
            return 0
        except Exception as e:  # keep going on a single bad call
            print(f"error on {s.slug} {f} #{i}: {str(e)[:150]}")
            return 0
        path = llm.jsonl_path(s, f)
        with lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
        return 1

    if a.backend == "mlx" and a.batch > 1:
        from collections import defaultdict
        groups = defaultdict(list)
        for i, s, f in todo:
            groups[(s, f)].append(i)
        got = k = 0
        # round-robin over (setting, election) so partial runs stay balanced
        chunks = [(s, f, ids[j:j + a.batch]) for (s, f), ids in groups.items() for j in range(0, len(ids), a.batch)]
        chunks.sort(key=lambda c: c[2][0])
        for s, f, ids in chunks:
            try:
                recs = llm.collect_ballots_batch(api, s, humans[f], ids, temperature=a.temperature,
                                                 anonymize=a.anonymize)
            except Exception as e:
                print(f"error on {s.slug} {f} batch: {str(e)[:150]}")
                continue
            path = llm.jsonl_path(s, f)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as fh:
                for rec in recs:
                    fh.write(json.dumps(rec) + "\n")
            got += len(recs)
            k += 1
            if k % 10 == 0:
                print(f"  {got}/{len(todo)} collected", flush=True)
        print(f"collected {got} ballots this run")
        return

    got = 0
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for k, ok in enumerate(ex.map(work, todo), 1):
            got += ok
            if k % 100 == 0:
                print(f"  {k}/{len(todo)} attempted, {got} collected", flush=True)
    print(f"collected {got} ballots this run")


if __name__ == "__main__":
    main()
