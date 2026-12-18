"""Streamlit app: LLM voters and voting rules.

    uv run streamlit run app.py
"""

from __future__ import annotations

import json
import warnings
from collections import Counter
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from llmvote import perturb, preflib, rules
from llmvote.profile import Profile

warnings.filterwarnings("ignore", category=SyntaxWarning)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RULE_LABELS = {
    "plurality": "Plurality",
    "irv": "Instant-runoff (IRV)",
    "borda": "Borda",
    "copeland": "Copeland",
    "schulze": "Schulze",
}
RULE_HELP = {
    "plurality": "Most first choices wins.",
    "irv": "Drop the last-place candidate and move their ballots to each voter's next choice; "
           "repeat until someone has a majority.",
    "borda": "Points by position (m-1 for 1st, m-2 for 2nd, ..., 0 for unranked); most points wins.",
    "copeland": "Most head-to-head wins.",
    "schulze": "Head-to-head, with a careful way of resolving loops.",
}
# Plain-language names for the distortions, mapped to the names used in results/*.csv
DISTORTIONS = {
    "Stereotype (ballot length kept)": "homogenize_len",
    "Stereotype (bloc's most common ballot)": "homogenize",
    "Trivial: everyone's most common ballot": "homogenize_all",
    "Complete ballots, realistic": "complete",
    "Complete ballots, random": "complete_uniform",
    "Random ballots": "noise",
    "Truncate ballots": "truncate",
}
DISTORTION_HELP = {
    "homogenize_len": "Each affected voter's ballot is replaced by the most common ballot among voters "
                      "with the same first choice and the same ballot length. Mimics an LLM that votes "
                      "like the 'typical' member of a group.",
    "homogenize": "Each affected voter's ballot is replaced by the most common ballot of their "
                  "first-choice bloc. That ballot is often a bullet vote, so this also shortens ballots.",
    "homogenize_all": "Trivial baseline. Each affected voter's ballot is replaced by the single most "
                      "common ballot in the whole election, ignoring their own first choice. Votes "
                      "simply move to the front-runner, so the winner changing here is expected, not "
                      "interesting.",
    "complete": "Each affected voter ranks every candidate. The missing choices are copied from real "
                "voters with the same opening choices. Mimics an LLM that never stops ranking.",
    "complete_uniform": "Each affected voter ranks every candidate, with the missing choices in random "
                        "order.",
    "noise": "Each affected voter's ballot is replaced by a random ranking of the same length. Mimics a "
             "careless or noisy LLM.",
    "truncate": "Every ballot is cut to at most the chosen number of choices.",
}

from llmvote.llm import clean_name  # noqa: E402  (fixes PrefLib name mangling, e.g. "GascÓN")

# Races that filled more than one seat (single-winner IRV shows only one of the winners)
MULTI_SEAT = {
    "00018-00000002.soi": 3,  # 2009 Minneapolis Park Board at-large
    "00018-00000004.soi": 2,  # 2009 Minneapolis Board of Estimate and Taxation
    "00016-00000001.toi": 2,  # 2009 Aspen City Council
}

def mechanism(file: str, seats: int | None) -> str:
    """The counting method the jurisdiction used (the ballots themselves are all ranked)."""
    if file.startswith("00018-") and seats:  # Minneapolis multi-seat races
        return (f"Single transferable vote, the multi-seat form of ranked-choice voting, "
                f"electing {seats} people from the same ballots.")
    if seats:  # Aspen City Council
        return f"A ranked-choice count electing {seats} people."
    return ("Instant-runoff voting (ranked-choice), one seat: the last-place candidate is "
            "eliminated and their ballots move to each voter's next choice until someone has a majority.")


st.set_page_config(page_title="LLM Voters", page_icon="🗳️", layout="wide")


# ---------------------------------------------------------------- data & helpers

@st.cache_resource(show_spinner="Loading the PrefLib elections (first run downloads them)...")
def load_elections() -> dict[str, Profile]:
    skip = {"00018-00000001.soi", "00018-00000003.soi"}  # duplicates with write-ins
    return {p.meta["file"]: p for p in preflib.load_all_us_rcv() if p.meta["file"] not in skip}


def election_label(p: Profile) -> str:
    return f"{p.title}  ({p.n:,} voters)"


def name(p: Profile, c: int | None) -> str:
    return "none" if c is None else p.candidates[c]


def apply_distortion(p: Profile, key: str, strength: float, seed: int) -> Profile:
    rng = np.random.default_rng(seed)
    if key == "homogenize_len":
        return perturb.homogenize(p, strength, rng, group_of=lambda b: (b[0], len(b)))
    if key == "homogenize":
        return perturb.homogenize(p, strength, rng)
    if key == "homogenize_all":
        return perturb.homogenize(p, strength, rng, group_of=lambda b: 0)
    if key == "complete":
        return perturb.complete(p, strength, rng)
    if key == "complete_uniform":
        return perturb.complete(p, strength, rng, imputation="uniform")
    if key == "noise":
        return perturb.noise(p, strength, rng)
    if key == "truncate":
        return perturb.truncate(p, int(strength))
    raise ValueError(key)


def profile_summary(p: Profile) -> dict:
    L = p.lengths()
    return {
        "Voters": p.n,
        "Average ballot length": float(np.average(L, weights=p.counts)),
        "Bullet votes": float(p.counts[L == 1].sum() / p.n),
        "Distinct ballots": len(p.ballots),
        "Exhausted by IRV final": rules.irv_final_round(p)["irv_exhausted"],
    }


def winners_table(p: Profile) -> pd.DataFrame:
    w = rules.all_winners(p)
    return pd.DataFrame({
        "Rule": [RULE_LABELS[r] for r in w],
        "Winner": [name(p, c) for c in w.values()],
        "How it works": [RULE_HELP[r] for r in w],
    })


def margins_frame(p: Profile) -> pd.DataFrame:
    M = p.margins()
    rows = []
    for a in range(p.m):
        for b in range(p.m):
            if a != b:
                rows.append({"Row candidate": p.candidates[a], "Column candidate": p.candidates[b],
                             "Margin (voters)": int(M[a, b]), "Margin (% of voters)": M[a, b] / p.n * 100})
    return pd.DataFrame(rows)


def margins_heatmap(p: Profile) -> alt.Chart:
    df = margins_frame(p)
    order = [p.candidates[c] for c in np.argsort(-rules.copeland_scores(p), kind="stable")]
    base = alt.Chart(df).encode(
        x=alt.X("Column candidate:N", sort=order, title="... against this candidate"),
        y=alt.Y("Row candidate:N", sort=order, title="This candidate ..."),
    )
    lim = max(1.0, df["Margin (% of voters)"].abs().max())
    heat = base.mark_rect().encode(
        color=alt.Color("Margin (% of voters):Q", scale=alt.Scale(scheme="redblue", domain=[-lim, lim]),
                        title="Wins by (% of voters)"),
        tooltip=["Row candidate", "Column candidate", "Margin (voters)",
                 alt.Tooltip("Margin (% of voters):Q", format=".1f")],
    )
    text = base.mark_text(fontSize=11).encode(text=alt.Text("Margin (% of voters):Q", format="+.1f"))
    return (heat + text).properties(height=40 * p.m + 40)


def irv_rounds_frame(p: Profile) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(rules.irv_rounds(p), start=1):
        row = {"Round": i}
        row.update({p.candidates[c]: v for c, v in r["tallies"].items()})
        row["Exhausted ballots"] = r["exhausted"]
        row["Outcome"] = (f"{p.candidates[r['winner']]} wins with a majority" if r["winner"] is not None
                          else f"{p.candidates[r['eliminated']]} eliminated")
        rows.append(row)
    return pd.DataFrame(rows).set_index("Round")


def condorcet_text(p: Profile) -> str:
    M = p.margins()
    cw = rules.condorcet_winner(M)
    if cw is not None:
        return f"**Condorcet winner: {p.candidates[cw]}** (beats every other candidate head to head)."
    smith = rules.smith_set(M)
    return ("**No Condorcet winner.** Head-to-head results loop among: "
            + ", ".join(p.candidates[c] for c in smith) + ".")


# ---------------------------------------------------------------- pages

def page_intro():
    st.title("LLM voters and voting rules")
    st.markdown(
        """
Researchers increasingly ask AI language models (LLMs) to answer *as if* they were real people:
"you are a 45-year-old nurse from Oakland, how would you vote?". This project asks whether such
fake electorates can stand in for real voters, and which voting rules break when they can't.

**What's in this app**

1. **Voting rules 101 (no LLM)**: edit a small election and watch five counting rules disagree.
2. **Explore a real election (no LLM)**: 33 real ranked-choice elections from US cities (PrefLib).
3. **Distortion playground (no LLM)**: change real ballots with simple rules that imitate mistakes an LLM might make (no AI involved), and see if the winner changes.
4. **Results across all elections (no LLM)**: the distortion experiments on all 33 elections.
5. **LLM ballots vs. real ballots (real LLM ballots)**: summary of ballots written by real LLMs.
6. **LLM votes vs. real votes, distributions (real LLM ballots)**: compare LLM and real votes in detail, and generate more LLM ballots.
7. **Hypotheses, strategic voting, demographics (real LLM ballots)**: each hypothesis from the proposal (H1-H3), whether LLM voters vote strategically, and LLM "twins" of real survey respondents compared group by group (party, race, age, education, gender).

**The finding so far** (real ballots only, no LLM yet): *random* mistakes cancel out, but
*systematic* ones, like making every voter in a group vote the same way, change winners in close
races, even when only a small share of voters is affected.
"""
    )


GLOSSARY = """
**Ballots and voters**

| Term | Meaning |
| --- | --- |
| Ranked ballot | A ballot where the voter lists candidates in order: 1st choice, 2nd choice, and so on. |
| Truncation | Ranking fewer candidates than allowed. Very common: most voters rank only 1 to 3. |
| Bullet vote / single-choice ballot | A ballot that ranks only one candidate. |
| Bloc | All voters with the same first choice (the "Ed Lee bloc"). |
| Electorate | The whole set of ballots in an election: real voters, or a set of LLM voters. |
| Top 6 candidates | To keep things comparable, most pages keep each election's 6 candidates with the most first choices and drop the rest from every ballot. |

**Counting**

| Term | Meaning |
| --- | --- |
| Plurality | Most first choices wins. |
| IRV (instant-runoff voting) | Drop the last-place candidate, move their ballots to each voter's next choice, and repeat until someone has a majority. What US cities call ranked-choice voting. |
| Exhausted ballot | Under IRV, a ballot whose ranked candidates have all been eliminated, so it no longer counts. |
| Transfer | A ballot moving to its next choice after its current candidate is eliminated. Close IRV races are often decided by transfers. |
| Borda | Points by position: more points for higher ranks. Most points wins. |
| Head to head | Comparing two candidates directly: how many voters rank A above B, and B above A. |
| Condorcet winner | A candidate who beats every other candidate head to head. Most elections have one. |
| Cycle | Head-to-head results that loop (A beats B, B beats C, C beats A), so there is no Condorcet winner. |
| Copeland | Most head-to-head wins. |
| Schulze | A head-to-head rule that resolves cycles by overruling the weakest link (explained below). |
| Rules agree | All five rules pick the same winner. |

**Closeness**

| Term | Meaning |
| --- | --- |
| Margin | How far ahead the winner was, as a share of all voters. A 2% margin means a swing of about 1 voter in 100 could change the result. |
| IRV final-round margin | The gap between the last two candidates in IRV's final round, as a share of all voters. |
| Plurality margin | The gap in first choices between first and second place. |
| Close race | Here, a margin under about 10%. These are the races where winners flipped. |

**Experiments with distorted ballots (Results and Distortion playground pages, no LLM: real ballots changed by code)**

| Term | Meaning |
| --- | --- |
| Distortion | A deliberate change to real ballots that mimics a mistake an LLM might make. |
| Stereotype | A voter's ballot is replaced by the most common ballot of their bloc, as if an LLM voted like the "typical" member of a group. "Ballot length kept" matches voters only with others who ranked the same number of candidates. |
| Complete ballots | Voters who stopped early are made to rank every candidate. "Realistic" copies what similar real voters ranked next; "random" fills in at random. |
| Random ballots | A voter's ballot is replaced by a random ranking: a careless voter. |
| Truncate ballots | Every ballot is cut to at most N choices. |
| Strength / voters affected | The share of voters the distortion is applied to: 10% means 1 voter in 10. |
| Run | One random repetition of a distortion. Results are averaged over many runs. |
| Winner changes / flips | The rule elects someone different after the distortion than before. |
| Breaking strength | The smallest share of voters that must be distorted before the winner changes in at least half the runs. "Never" means it did not change even at 100%. |

**LLM voters (the two "real LLM ballots" pages)**

| Term | Meaning |
| --- | --- |
| LLM | Large language model, an AI system such as Claude, Gemini or Llama. |
| Persona | A described person the LLM votes as. "Invented persona" means the LLM makes one up; "detailed persona" adds age, party, income and more. |
| Simulated / fake electorate | Ballots written by an LLM instead of real voters. |
| First-choice distance | How different the LLM's first-choice shares are from the real ones: 0 = identical, 1 = completely different. "First-choice match" is 1 minus this. |
| Distinct ballots per voter | Variety: how many different ballots appear, divided by the number of voters. Lower means more voters cast identical ballots. |
| Share casting their bloc's most common ballot | How stereotyped an electorate is: 1 would mean every bloc votes identically. |
| Memorization / "knows the winner" | Whether the model already remembers who won, which would contaminate the test. |
| Score | A rough ranking of how well an LLM electorate matches the real one (first-choice match, minus penalties for a wrong winner or wrong truncation). For picking examples, not a formal measure. |
"""


def page_rules_101():
    st.header("Voting rules 101 (no LLM)")
    with st.expander("Glossary: what the words on the other pages mean", expanded=True):
        st.markdown(GLOSSARY)
    st.markdown(
        "Each row is a group of voters who cast the same ballot. Leave later choices blank to "
        "**truncate** (rank fewer candidates). Edit the numbers or choices and the winners update."
    )
    cands = ["A", "B", "C", "D"]
    default = pd.DataFrame([
        {"Voters": 4, "1st": "A", "2nd": "B", "3rd": "C", "4th": ""},
        {"Voters": 3, "1st": "C", "2nd": "B", "3rd": "A", "4th": ""},
        {"Voters": 2, "1st": "B", "2nd": "C", "3rd": "A", "4th": ""},
    ])
    opts = [""] + cands
    edited = st.data_editor(
        default, num_rows="dynamic", hide_index=True, width="content",
        column_config={
            "Voters": st.column_config.NumberColumn(min_value=0, max_value=10_000, step=1),
            **{c: st.column_config.SelectboxColumn(options=opts) for c in ["1st", "2nd", "3rd", "4th"]},
        },
        key="toy",
    )
    counter: Counter = Counter()
    for _, r in edited.iterrows():
        k = int(r["Voters"]) if pd.notna(r["Voters"]) else 0
        ballot = []
        for col in ["1st", "2nd", "3rd", "4th"]:
            v = r[col]
            if isinstance(v, str) and v and v not in ballot:
                ballot.append(v)
        if k > 0 and ballot:
            counter[tuple(ballot)] += k
    used = sorted({c for b in counter for c in b})
    if len(used) < 2:
        st.info("Add ballots that mention at least two candidates.")
        return
    idx = {c: i for i, c in enumerate(used)}
    p = Profile.from_counter(used, Counter({tuple(idx[c] for c in b): k for b, k in counter.items()}))

    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Who wins?")
        st.dataframe(winners_table(p), hide_index=True, width="stretch")
        st.markdown(condorcet_text(p))
    with c2:
        st.subheader("Borda points")
        st.dataframe(pd.DataFrame({"Candidate": used, "Points": rules.borda_scores(p).astype(int)}),
                     hide_index=True)
    st.subheader("Instant-runoff, round by round")
    st.dataframe(irv_rounds_frame(p), width="stretch")
    st.subheader("Head to head")
    st.caption("Each cell: by how much the row candidate beats the column candidate, as % of voters "
               "(negative = loses). A voter who ranks one candidate and not the other prefers the ranked one.")
    st.altair_chart(margins_heatmap(p), width="stretch")
    schulze_section(p)


def strengths_frame(p: Profile) -> pd.DataFrame:
    S = rules.schulze_strengths(p.margins())
    return pd.DataFrame(S.astype(int), index=[f"from {c}" for c in p.candidates],
                        columns=[f"to {c}" for c in p.candidates])


def schulze_section(p: Profile):
    st.subheader("How Schulze works")
    st.markdown(
        """
Schulze starts from the head-to-head results. Think of each head-to-head win as an arrow from the
winner to the loser, labelled with the winning margin (in voters).

1. **Paths.** You can get from A to C directly, or through another candidate (A beats B, B beats C).
2. **A path is only as strong as its weakest arrow.** A path with wins of 3 and 5 has strength 3.
3. **Strongest path.** For every pair, find the strongest path from X to Y, and the strongest from Y to X.
4. **Winner.** X beats Y if X's strongest path to Y is stronger than Y's strongest path to X. The
   Schulze winner beats everyone this way.

If there is a Condorcet winner, Schulze picks it. Schulze matters when the head-to-head results
**loop**, because it then throws out the weakest link in the loop.
"""
    )
    st.markdown("**Worked example: a loop.** 9 voters:")
    ex = Profile.from_counter(list("ABC"), Counter({(0, 1, 2): 4, (1, 2, 0): 3, (2, 0, 1): 2}))
    st.dataframe(pd.DataFrame([
        {"Voters": 4, "1st": "A", "2nd": "B", "3rd": "C"},
        {"Voters": 3, "1st": "B", "2nd": "C", "3rd": "A"},
        {"Voters": 2, "1st": "C", "2nd": "A", "3rd": "B"},
    ]), hide_index=True, width="content")
    M = ex.margins()
    st.markdown(
        f"""
Head to head: **A beats B by {M[0, 1]}** (6 to 3), **B beats C by {M[1, 2]}** (7 to 2), and
**C beats A by {M[2, 0]}** (5 to 4). That is a loop, so there is no Condorcet winner, and
Copeland is a three-way tie (each candidate has one win and one loss).

Strongest paths, where each cell is the strongest path from the row candidate to the column candidate:
"""
    )
    st.dataframe(strengths_frame(ex), width="content")
    S = rules.schulze_strengths(M)
    st.markdown(
        f"""
- **A vs B:** A's strongest path to B is {int(S[0, 1])} (the direct win). B's strongest path to A
  goes B → C → A, with strength min(5, 1) = {int(S[1, 0])}. A wins.
- **A vs C:** A → B → C has strength min(3, 5) = {int(S[0, 2])}, while C → A is only {int(S[2, 0])}. A wins.
- **B vs C:** {int(S[1, 2])} against {int(S[2, 1])}. B wins.

**Schulze elects A.** The weakest link in the loop, C's 1-vote win over A, is the one that gets
overruled.
"""
    )
    if p.m >= 2:
        with st.expander("Strongest paths for the election you edited above"):
            st.dataframe(strengths_frame(p), width="content")
            st.caption("Schulze winner: " + ", ".join(p.candidates[c] for c in rules.schulze_set(p)))


def election_picker(key: str, default_k: int = 6) -> tuple[Profile, Profile]:
    els = load_elections()
    files = sorted(els, key=lambda f: els[f].title)
    f = st.selectbox("Election", files, format_func=lambda f: election_label(els[f]), key=f"{key}-el")
    e = els[f]
    k = st.slider("Keep the top-k candidates (by first choices)", 2, min(10, e.m), min(default_k, e.m),
                  key=f"{key}-k",
                  help="Minor candidates are deleted from every ballot. The experiments use k = 6.")
    return e, e.top_k(k)


def page_explore():
    st.header("Explore a real election (no LLM)")
    st.caption("Real ballots from US ranked-choice elections, 2006-2012, via PrefLib.org. "
               "No voter demographics are available.")
    e, p = election_picker("explore")
    s = profile_summary(p)
    cols = st.columns(5)
    cols[0].metric("Voters", f"{s['Voters']:,}")
    cols[1].metric("Average ballot length", f"{s['Average ballot length']:.2f}")
    cols[2].metric("Bullet votes", f"{s['Bullet votes']:.0%}")
    cols[3].metric("Distinct ballots", f"{s['Distinct ballots']:,}")
    cols[4].metric("Exhausted by IRV final", f"{s['Exhausted by IRV final']:.0%}")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("First choices")
        fc = pd.DataFrame({"Candidate": p.candidates, "Voters": p.first_choice_counts()})
        st.altair_chart(alt.Chart(fc).mark_bar().encode(
            x=alt.X("Voters:Q"), y=alt.Y("Candidate:N", sort="-x"), tooltip=["Candidate", "Voters"]),
            width="stretch")
    with c2:
        st.subheader("How many candidates each voter ranked")
        L = pd.DataFrame({"Ranked": p.lengths(), "Voters": p.counts}).groupby("Ranked").Voters.sum()
        st.altair_chart(alt.Chart(L.reset_index()).mark_bar().encode(
            x=alt.X("Ranked:O", title="Candidates ranked"), y="Voters:Q", tooltip=["Ranked", "Voters"]),
            width="stretch")

    st.subheader("Who was put in office")
    seats = MULTI_SEAT.get(e.meta["file"])
    max_ranked = int(max(e.lengths()))
    st.markdown(f"**How this race was decided:** {mechanism(e.meta['file'], seats)} "
                f"The most candidates any voter ranked on these ballots is **{max_ranked}**"
                + (", which matches the 3-rank limit on this city's ballot." if max_ranked == 3 else "."))
    elected = clean_name(e.candidates[rules.irv(e)])
    if seats:
        st.info(f"This race filled **{seats} seats**, so more than one person took office. "
                f"A single-winner instant-runoff count of all the ballots gives **{elected}**, "
                f"one of the people elected; the city's multi-seat count is not reproduced here.")
    else:
        st.success(f"**{elected}** took office.")
        st.caption("Instant-runoff count of every ballot, all candidates and write-ins included. "
                   "This is the method the city used, and it matches the official winner.")

    st.subheader("Winners under each rule (top candidates only)")
    st.dataframe(winners_table(p), hide_index=True, width="stretch")
    st.markdown(condorcet_text(p))
    clo = rules.closeness(p)
    st.caption(f"How close it was: IRV final-round margin {clo['irv_final_margin']:.1%} of voters; "
               f"plurality margin {clo['plurality_margin']:.1%}.")

    tab1, tab2, tab3 = st.tabs(["Instant-runoff rounds", "Head to head", "Most common ballots"])
    with tab1:
        st.dataframe(irv_rounds_frame(p), width="stretch")
    with tab2:
        st.altair_chart(margins_heatmap(p), width="stretch")
    with tab3:
        order = np.argsort(-p.counts)[:20]
        st.dataframe(pd.DataFrame({
            "Ballot": [" > ".join(p.candidates[c] for c in p.ballots[i]) for i in order],
            "Voters": p.counts[order],
            "Share": [f"{p.counts[i] / p.n:.1%}" for i in order],
        }), hide_index=True, width="stretch")


@st.cache_data(show_spinner=False)
def run_distortion(file: str, k: int, key: str, strength: float, seeds: int):
    p = load_elections()[file].top_k(k)
    w0 = rules.all_winners(p)
    per_seed, stats = [], []
    for seed in range(seeds):
        q = apply_distortion(p, key, strength, seed)
        per_seed.append(rules.all_winners(q))
        stats.append(profile_summary(q))
    return w0, per_seed, pd.DataFrame(stats).mean().to_dict(), profile_summary(p)


@st.cache_data(show_spinner=False)
def sweep(file: str, k: int, key: str, seeds: int) -> pd.DataFrame:
    p = load_elections()[file].top_k(k)
    w0 = rules.all_winners(p)
    grid = [1, 2, 3] if key == "truncate" else [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0]
    rows = []
    for s in grid:
        for seed in range(1 if key == "truncate" else seeds):
            w = rules.all_winners(apply_distortion(p, key, s, seed))
            for r in w:
                rows.append({"strength": s, "rule": RULE_LABELS[r], "changed": w[r] != w0[r]})
    return pd.DataFrame(rows).groupby(["strength", "rule"]).changed.mean().reset_index()


def page_playground():
    st.header("Distortion playground (no LLM)")
    st.info("**No LLM is used on this page.** It takes real voters' ballots, changes some of them with "
            "simple rules written in code (each rule imitates a mistake an LLM voter might make), and "
            "recounts to see whether the winner changes. To see ballots written by actual LLMs, use the "
            "two pages marked \"real LLM ballots\".")
    st.markdown("Random distortions are repeated several times with different random draws.")
    e, p = election_picker("play")
    k = p.m
    label = st.selectbox("Distortion", list(DISTORTIONS))
    key = DISTORTIONS[label]
    st.info(DISTORTION_HELP[key])
    c1, c2 = st.columns(2)
    if key == "truncate":
        strength = c1.slider("Maximum ballot length", 1, k, 1)
        seeds = 1
    else:
        strength = c1.slider("Share of voters affected", 0.0, 1.0, 0.25, 0.05, format="%.2f")
        seeds = c2.slider("Random runs", 1, 50, 10)

    w0, per_seed, after, before = run_distortion(e.meta["file"], k, key, float(strength), seeds)
    rows = []
    for r in w0:
        new = Counter(ws[r] for ws in per_seed)
        changed = sum(v for c, v in new.items() if c != w0[r]) / len(per_seed)
        top_new = [c for c, _ in new.most_common() if c != w0[r]]
        rows.append({
            "Rule": RULE_LABELS[r],
            "Real winner": name(p, w0[r]),
            "Runs where the winner changed": f"{changed:.0%}",
            "Most common new winner": name(p, top_new[0]) if top_new else "",
        })
    st.subheader("Does the winner change?")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("What the distortion did to the ballots")
    cmp = pd.DataFrame({"Real": before, "Distorted (average over runs)": after})
    fmt = {"Voters": "{:,.0f}", "Average ballot length": "{:.2f}", "Bullet votes": "{:.1%}",
           "Distinct ballots": "{:,.0f}", "Exhausted by IRV final": "{:.1%}"}
    st.dataframe(cmp.apply(lambda col: [fmt[i].format(v) for i, v in col.items()]),
                 width="stretch")

    st.subheader("Across all strengths")
    if st.button("Run a sweep for this election"):
        with st.spinner("Recounting..."):
            sw = sweep(e.meta["file"], k, key, max(seeds, 5))
        xt = "Max ballot length" if key == "truncate" else "Voters affected"
        order = list(RULE_LABELS.values())
        # One small panel per rule: lines on a shared chart hide each other when rules tie.
        chart = alt.Chart(sw).mark_line(point=True).encode(
            x=alt.X("strength:Q", title=xt,
                    axis=alt.Axis(format="d" if key == "truncate" else "%", tickCount=4)),
            y=alt.Y("changed:Q", title="Runs where the winner changed",
                    axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("rule:N", sort=order, legend=None),
            tooltip=["rule", alt.Tooltip("strength:Q", title=xt), alt.Tooltip("changed:Q", format=".0%")],
        ).properties(width=150, height=170).facet(
            facet=alt.Facet("rule:N", sort=order, title=None), columns=5)
        st.altair_chart(chart, width="content")


def page_results():
    st.header("Results across all 33 elections (no LLM)")
    f1, f2 = RESULTS / "q2_robustness.csv", RESULTS / "q2_breaking.csv"
    if not f1.exists():
        st.warning("No results yet. Run `uv run python -m llmvote.experiments.q2_robustness` "
                   "and `uv run python -m llmvote.experiments.q2_margins` first.")
        return
    df = pd.read_csv(f1)
    st.markdown("Each real election (top 6 candidates) is distorted at several strengths, 20 runs "
                "each, and recounted. A line shows the share of elections whose winner changed.")

    inv = {v: k for k, v in DISTORTIONS.items()}
    avail = [d for d in DISTORTIONS.values() if d in set(df.perturbation) and d != "truncate"]
    with st.expander("What the distortions and terms on this page mean"):
        st.markdown(
            "**No LLM is used here.** Each distortion is a simple rule, written in code, that changes some "
            "real voters' ballots to imitate a mistake an LLM voter might make.\n\n"
            "**The distortions**\n\n"
            + "\n".join(f"- **{label}:** {DISTORTION_HELP[key]}" for label, key in DISTORTIONS.items()
                        if key in avail)
            + "\n\n**The terms**\n\n"
            "- **Share of voters affected (x-axis):** how many voters the distortion is applied to. "
            "0.25 means 1 voter in 4.\n"
            "- **Run:** which voters get distorted is random, so each setting is repeated 20 times "
            "and the results are averaged.\n"
            "- **Share of elections whose winner changed (y-axis):** across the 33 elections, how often "
            "the chosen rule elects someone different after the distortion than with the real ballots.\n"
            "- **Rule:** the counting method being checked: plurality, instant-runoff (IRV), Borda, "
            "Copeland or Schulze (see Voting rules 101).\n"
            "- **Rules all agree:** all five rules elect the same person. The dashed line is how often "
            "that happens with the real, undistorted ballots (76%).\n"
            "- **Margin:** how far ahead the winner was, as a share of all voters. For IRV, the gap "
            "between the last two candidates in the final round.\n"
            "- **Breaking strength:** the smallest share of voters that must be distorted before the "
            "winner changes in at least half the runs. \"Never\" (top row of that chart) means it "
            "didn't change even with every voter distorted.\n"
            "- **Why plurality never changes:** the stereotype and complete-ballot distortions keep "
            "every voter's first choice, and plurality only counts first choices."
        )
    chosen = st.multiselect("Distortions", avail, default=[d for d in ["homogenize_len", "complete", "noise"]
                                                                if d in avail],
                            format_func=lambda d: inv[d])
    rule = st.selectbox("Rule", list(RULE_LABELS), index=1, format_func=RULE_LABELS.get)
    d = df[df.perturbation.isin(chosen)]
    g = d.groupby(["perturbation", "strength"])[f"flip_{rule}"].mean().reset_index()
    g["Distortion"] = g.perturbation.map(inv)
    st.altair_chart(alt.Chart(g).mark_line(point=True).encode(
        x=alt.X("strength:Q", title="Share of voters affected"),
        y=alt.Y(f"flip_{rule}:Q", title="Share of elections whose winner changed",
                axis=alt.Axis(format="%")),
        color="Distortion:N",
        tooltip=["Distortion", "strength", alt.Tooltip(f"flip_{rule}:Q", format=".1%")],
    ), width="stretch")

    st.subheader("Do the five rules agree?")
    base = df[df.perturbation == "none"].rules_agree.mean()
    ag = d.groupby(["perturbation", "strength"]).rules_agree.mean().reset_index()
    ag["Distortion"] = ag.perturbation.map(inv)
    line = alt.Chart(ag).mark_line(point=True).encode(
        x=alt.X("strength:Q", title="Share of voters affected"),
        y=alt.Y("rules_agree:Q", title="Elections where all 5 rules agree", axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 1])),
        color="Distortion:N",
        tooltip=["Distortion", "strength", alt.Tooltip("rules_agree:Q", format=".0%")])
    ref = alt.Chart(pd.DataFrame({"y": [base]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y:Q")
    st.altair_chart(line + ref, width="stretch")
    st.caption(f"Dashed line: real elections ({base:.0%} agree).")

    if f2.exists():
        st.subheader("How close must a race be to flip?")
        st.markdown("**Breaking strength** = the smallest share of affected voters at which the winner "
                    "changes in at least half the runs. Elections that never flipped are shown at the top.")
        bt = pd.read_csv(f2)
        pert = st.selectbox("Distortion ", [p for p in avail if p in set(bt.perturbation)],
                            format_func=lambda d: inv[d])
        b = bt[(bt.perturbation == pert) & (bt.rule == rule)].copy()
        b["Flipped"] = np.isfinite(b.breaking_strength)
        b["y"] = np.where(b.Flipped, b.breaking_strength, 1.15)
        b["Breaking strength"] = [f"{s:.0%}" if np.isfinite(s) else "never" for s in b.breaking_strength]
        st.altair_chart(alt.Chart(b).mark_circle(size=90).encode(
            x=alt.X("margin:Q", scale=alt.Scale(type="log"), title="Margin (share of voters, log scale)",
                    axis=alt.Axis(format="%")),
            y=alt.Y("y:Q", title="Breaking strength (top row = never)", scale=alt.Scale(domain=[0, 1.2]),
                    axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1.0])),
            color=alt.Color("Flipped:N", scale=alt.Scale(domain=[True, False], range=["#2f6fdb", "#bbbbbb"])),
            tooltip=["title", alt.Tooltip("margin:Q", format=".1%"), "Breaking strength"],
        ), width="stretch")
        flipped = b[b.Flipped]
        if len(flipped):
            st.caption(f"{len(flipped)} of {len(b)} elections flipped; the widest margin among them was "
                       f"{flipped.margin.max():.1%} of voters.")


def page_llm():
    st.header("LLM ballots vs. real ballots (real LLM ballots)")
    f = RESULTS / "q1_calibration.csv"
    if not f.exists():
        st.warning("No LLM results yet. Run `uv run python -m llmvote.experiments.q1_llm_ballots` "
                   "and then `uv run python -m llmvote.experiments.q1_calibration`.")
        return
    df = pd.read_csv(f)
    st.markdown(
        "Each LLM ballot is one independent request: the model is told it is a voter in a real "
        "election and fills in a ranked ballot. *Persona = self* means it first invents a random "
        "voter and then votes as that person. Human numbers that depend on sample size come from "
        "random samples of real voters of the same size."
    )
    small = df.n_llm.min()
    if small < 20:
        st.warning(f"Some LLM electorates have only {small} ballots; treat these numbers as a smoke test.")
    mode = df["mode"] if "mode" in df else np.where(df.thinking, "think", "nothink")
    mode_labels = {"think": "thinking", "nothink": "low reasoning",
                   "joint": "all voters written at once, had seen real results",
                   "agents": "fresh agent per race, blind, detailed personas"}
    df["setting"] = (df.model + " · " + pd.Series(mode, index=df.index).map(mode_labels).fillna(
        pd.Series(mode, index=df.index)) + " · persona: " + df.persona)
    metrics = {
        "Average ballot length": ("human_mean_len", "llm_mean_len"),
        "Bullet votes (share)": ("human_bullet", "llm_bullet"),
        "Distinct ballots per voter": ("human_distinct", "llm_distinct"),
        "Share casting their bloc's most common ballot": ("human_modal_share", "llm_modal_share"),
    }
    m = st.selectbox("Measure", list(metrics))
    h, l = metrics[m]
    lim = float(max(df[h].max(), df[l].max())) * 1.05
    diag = alt.Chart(pd.DataFrame({"x": [0, lim], "y": [0, lim]})).mark_line(
        strokeDash=[4, 4], color="gray").encode(x="x:Q", y="y:Q")
    pts = alt.Chart(df).mark_circle(size=80).encode(
        x=alt.X(f"{h}:Q", title=f"Real voters: {m}"), y=alt.Y(f"{l}:Q", title=f"LLM voters: {m}"),
        color=alt.Color("setting:N", title="Setting"),
        tooltip=["title", "setting", alt.Tooltip(f"{h}:Q", format=".2f"), alt.Tooltip(f"{l}:Q", format=".2f")])
    st.altair_chart(diag + pts, width="stretch")
    st.caption("One dot per election and setting. On the dashed line, the LLM matches real voters.")

    df["fc_match"] = (1 - df.fc_tv) * 100
    st.subheader("Summary by setting")
    cols = ["n_llm", "fc_match", "flip_irv", "flip_copeland", "knows_winner"]
    st.dataframe(df.groupby("setting")[cols].mean().rename(columns={
        "n_llm": "Ballots per election", "fc_match": "First-choice match (%)",
        "flip_irv": "IRV winner differs", "flip_copeland": "Copeland winner differs",
        "knows_winner": "Model names the real winner"}).round(2), width="stretch")

    st.subheader("By election")
    st.dataframe(df[["title", "setting", "n_llm", "fc_match", "llm_top_first_choice", "real_irv_winner", "llm_irv_winner",
                     "human_bullet", "llm_bullet"]].rename(columns={
        "title": "Election", "setting": "Setting", "n_llm": "Ballots", "fc_match": "First-choice match (%)",
        "llm_top_first_choice": "LLM first-choice leader", "real_irv_winner": "Real IRV winner",
        "llm_irv_winner": "LLM IRV winner", "human_bullet": "Real single-choice share",
        "llm_bullet": "LLM single-choice share"}).round(2), hide_index=True, width="stretch")

    st.subheader("Sample invented voters")
    pers = []
    dirs = sorted(set((RESULTS / "llm").glob("*__self")) | set((RESULTS / "llm").glob("*__detailed")))
    for d in dirs:
        for jf in sorted(d.glob("*.jsonl"))[:5]:
            for line in jf.read_text().splitlines()[:3]:
                r = json.loads(line)
                if r.get("persona"):
                    pers.append({"setting": d.name, "election": jf.stem, "persona": r["persona"],
                                 "reasoning": r.get("reasoning", ""),
                                 "ballot": " > ".join(r["ranking"])})
    if pers:
        st.dataframe(pd.DataFrame(pers), hide_index=True, width="stretch")


# ---------------------------------------------------------------- LLM vs real distributions

SETTING_LABELS = {
    "llama-3.2-3b__nothink__none": "Llama 3.2 3B, no persona",
    "llama-3.2-3b__nothink__self": "Llama 3.2 3B, invented persona",
    "inkling-2-mini__nothink__self": "Inkling 2 Mini, thinking OFF, invented persona",
    "claude-opus-5-5__agents__detailed": "Claude, blind, detailed persona",
    "claude-opus-5-5__joint__self": "Claude, not blind",
    "gemini-3.5-flash-lite__nothink__none": "Gemini Flash-Lite, no persona",
    "gemini-3.5-flash-lite__nothink__self": "Gemini Flash-Lite, invented persona",
    "qwen-2.5-3b__nothink__none": "Qwen 2.5 3B, no persona",
    "qwen-2.5-3b__nothink__self": "Qwen 2.5 3B, invented persona",
    "gemma-2-2b__nothink__none": "Gemma 2 2B, no persona",
    "gemma-2-2b__nothink__self": "Gemma 2 2B, invented persona",
    "qwen3-4b__nothink__self": "Qwen3 4B, thinking OFF, invented persona",
    "llama-3.2-3b-anon__nothink__self": "Llama 3.2 3B, made-up candidate names",
    "llama-3.2-3b-t0.5__nothink__self": "Llama 3.2 3B, temperature 0.5",
    "llama-3.2-3b-t1.5__nothink__self": "Llama 3.2 3B, temperature 1.5",
    "llama-3.2-3b__nothink__detailed": "Llama 3.2 3B, detailed persona",
    "qwen3-4b__nothink__detailed": "Qwen3 4B, thinking OFF, detailed persona",
    "qwen3-4b__think__self": "Qwen3 4B, thinking ON, invented persona",
    "qwen3-4b__nothink__none": "Qwen3 4B, thinking OFF, no persona",
    "qwen3-4b__think__none": "Qwen3 4B, thinking ON, no persona",
    "inkling-2-mini__think__self": "Inkling 2 Mini, thinking ON, invented persona",
}
TYPE_FIELDS = {"party_registration": "Party", "ideology": "Ideology", "age": "Age band",
               "race_ethnicity": "Race / ethnicity", "gender": "Gender", "education": "Education",
               "household_income": "Income", "how_closely_followed_race": "Followed the race"}


def llm_dir() -> Path:
    return RESULTS / "llm"


def setting_label(slug: str) -> str:
    return SETTING_LABELS.get(slug, slug.replace("__", " · "))


def read_records(slug: str, file: str) -> list[dict]:
    from llmvote import llm as L

    return [r for r in L.read_jsonl(llm_dir() / slug / f"{file}.jsonl") if r.get("valid") and r.get("ranking")]


def age_band(v) -> str:
    try:
        a = int(str(v).split()[0].split("-")[0])
    except (ValueError, IndexError):
        return str(v)
    return "18-29" if a < 30 else "30-44" if a < 45 else "45-64" if a < 65 else "65+"


def dist_frame(view: str, human: Profile, sources: dict[str, list[tuple]]) -> pd.DataFrame:
    """Rows: (group, source, count, share). `sources` maps a label to (ballot tuple, weight) pairs."""
    rows = []
    for src, items in sources.items():
        total = sum(w for _, w in items)
        c: Counter = Counter()
        for b, w in items:
            if view == "First choice":
                c[b[0]] += w
            elif view == "Ranked anywhere on the ballot":
                for x in b:
                    c[x] += w
            elif view == "Second choice":
                if len(b) >= 2:
                    c[b[1]] += w
                else:
                    c["(no 2nd choice)"] += w
            elif view == "Number of candidates ranked":
                c[f"{len(b)} ranked"] += w
            elif view == "Full ballot (most common)":
                c[" > ".join(b)] += w
        for g, k in c.items():
            rows.append({"group": g, "source": src, "count": int(k), "share": k / total if total else 0})
    return pd.DataFrame(rows)


class BallotJob:
    """One background ballot-collection job at a time, shared across reruns (start / stop / progress)."""

    def __init__(self):
        import threading

        self.lock = threading.Lock()
        self.thread = None
        self.stop = threading.Event()
        self.state = {"running": False, "done": 0, "total": 0, "label": "", "error": None,
                      "started": 0.0, "finished_id": 0}

    def start(self, api, setting, human, file, n):
        import threading
        import time

        from llmvote import llm as L

        if self.state["running"]:
            return
        self.stop.clear()
        self.state.update(running=True, done=0, total=n, error=None, started=time.time(),
                          label=f"{setting_label(setting.slug)} · {human.title}")

        def run():
            path = L.jsonl_path(setting, file)
            path.parent.mkdir(parents=True, exist_ok=True)
            first = len(L.read_jsonl(path))
            try:
                for i in range(n):
                    if self.stop.is_set():
                        break
                    rec = L.collect_ballot(api, setting, human, seed=first + i)
                    with path.open("a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    self.state["done"] = i + 1
            except Exception as e:  # surfaced in the UI
                self.state["error"] = str(e)[:300]
            finally:
                self.state["running"] = False
                self.state["finished_id"] += 1

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()


@st.cache_resource
def ballot_job() -> BallotJob:
    return BallotJob()


@st.cache_resource(show_spinner="Loading the model into memory (a few seconds)...")
def load_local_model(name: str):
    from llmvote import llm as L

    return L.MLXLocal(str(L.local_model_path(name)))


def available_generators() -> dict:
    """label -> {name, secs, kind} for every model that can run right now."""
    from llmvote import llm as L

    out = {}
    for name, m in L.LOCAL_MODELS.items():
        if (L.local_model_path(name) / ".complete").exists():
            out[f"{m['label']}, about {m['secs']:.0f} s per ballot"] = {"name": name, "secs": m["secs"],
                                                                         "kind": "mlx"}
    try:
        import requests

        if requests.get("http://127.0.0.1:8080/health", timeout=1).ok:
            out["Inkling 2 Mini (local server), about 43 s per ballot"] = {
                "name": "inkling-2-mini", "secs": 43.0, "kind": "server"}
    except Exception:
        pass
    return out


def add_ballots_ui(file: str, human: Profile):
    from llmvote import llm as L

    st.subheader("Add more LLM ballots")
    job = ballot_job()
    avail = available_generators()
    if not avail:
        st.info("No local model is available yet.")
        return
    c1, c2, c3 = st.columns([2, 1, 1])
    gen = c1.selectbox("Model", list(avail), key="gen-model")
    persona = c2.selectbox("Persona", ["self", "none"], key="gen-persona",
                           format_func=lambda x: {"self": "invented persona", "none": "no persona"}[x])
    n = c3.number_input("Ballots to add", 1, 1000, 25, step=5, key="gen-n")
    g = avail[gen]
    secs = n * g["secs"]
    st.caption(f"Expected time: about **{secs / 60:.1f} minutes**" if secs >= 90
               else f"Expected time: about **{secs:.0f} seconds**")
    b1, b2, _ = st.columns([1, 1, 4])
    if b1.button("Start", type="primary", disabled=job.state["running"]):
        setting = L.Setting(g["name"], False, persona)
        api = (load_local_model(g["name"]) if g["kind"] == "mlx"
               else L.LocalOpenAI(str(ROOT / "data/models/Inkling-2-Mini-MLX-4bit")))
        job.start(api, setting, human, file, int(n))
    if b2.button("Stop", disabled=not job.state["running"]):
        job.stop.set()
    job_progress()


@st.fragment(run_every=1.0)
def job_progress():
    import time

    job = ballot_job()
    s = job.state
    if s["running"]:
        el = time.time() - s["started"]
        left = el / s["done"] * (s["total"] - s["done"]) if s["done"] else s["total"] * 1.0
        st.progress(s["done"] / max(1, s["total"]),
                    text=f"{s['label']}: {s['done']}/{s['total']} ballots, about {left:.0f} s left"
                         + (" (stopping after this ballot)" if job.stop.is_set() else ""))
    elif s["finished_id"] and st.session_state.get("seen_job") != s["finished_id"]:
        st.session_state["seen_job"] = s["finished_id"]
        st.rerun()  # refresh charts with the new ballots
    elif s["finished_id"]:
        msg = f"Last run: added {s['done']} of {s['total']} ballots ({s['label']})."
        st.error(msg + " Error: " + s["error"]) if s["error"] else st.success(msg)


@st.cache_data(show_spinner=False, ttl=5)
def quality_table(slug: str) -> pd.DataFrame:
    """How well one LLM electorate reproduces each real election it voted in."""
    from llmvote import llm as L
    from llmvote.experiments.q1_calibration import compare

    els = load_elections()
    rows = []
    for jf in sorted((llm_dir() / slug).glob("*.jsonl")):
        if jf.stem not in els:
            continue
        human = L.named_human_profile(els[jf.stem])
        lp = L.llm_profile(human, L.read_jsonl(jf))
        if lp.n < 10:
            continue
        c = compare(human, lp, reps=30)
        margin = rules.irv_final_round(human)["irv_final_margin"]
        score = (1 - c["fc_tv"]) * 100 - (0 if c["real_irv_winner"] == c["llm_irv_winner"] else 15) \
            - abs(c["human_bullet"] - c["llm_bullet"]) * 30
        rows.append({"file": jf.stem, "Election": human.title, "LLM ballots": lp.n,
                     "Score (0-100)": round(max(0, score)), "First-choice match": 1 - c["fc_tv"],
                     "Right winner": "yes" if c["real_irv_winner"] == c["llm_irv_winner"] else "no",
                     "Real winner": c["real_irv_winner"], "LLM winner": c["llm_irv_winner"],
                     "Real margin": margin})
    return pd.DataFrame(rows).sort_values("Score (0-100)", ascending=False) if rows else pd.DataFrame()


def page_distributions():
    from llmvote import llm as L

    st.header("LLM votes vs. real votes (real LLM ballots)")
    if not llm_dir().exists():
        st.warning("No LLM ballots yet.")
        return
    els = load_elections()
    files = sorted({f.stem for d in llm_dir().glob("*__*__*") for f in d.glob("*.jsonl")} & set(els))
    if not files:
        st.warning("No LLM ballots for these elections yet.")
        return
    # Which elections does a model simulate best? Ranked list, best first.
    all_slugs = sorted(d.name for d in llm_dir().glob("*__*__*") if any(d.glob("*.jsonl")))
    default_slug = "llama-3.2-3b__nothink__self" if "llama-3.2-3b__nothink__self" in all_slugs else all_slugs[0]
    with st.expander("Best-simulated elections (pick one of these)", expanded=True):
        qs = st.selectbox("Rank elections by how well this electorate matches the real voters",
                          all_slugs, index=all_slugs.index(default_slug), format_func=setting_label)
        qt = quality_table(qs)
        if qt.empty:
            st.info("This electorate has no election with 10 or more ballots yet.")
        else:
            st.dataframe(qt.drop(columns=["file"]), hide_index=True, width="stretch", column_config={
                "First-choice match": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                "Real margin": st.column_config.NumberColumn(format="percent",
                                                             help="IRV final-round margin, share of voters"),
            })
            st.caption("Score = first-choice match (0-100), minus 15 if the instant-runoff winner is wrong, "
                       "minus a penalty for getting the share of single-choice ballots wrong. "
                       "Elections are listed best first.")
    ranked = qt.file.tolist() if not qt.empty else []
    files = [f for f in ranked if f in files] + [f for f in files if f not in ranked]
    stars = set(ranked[:5])
    file = st.selectbox("Election", files,
                        format_func=lambda f: ("★ " if f in stars else "") + election_label(els[f]))
    human = L.named_human_profile(els[file])
    slugs = sorted(d.name for d in llm_dir().glob("*__*__*") if (d / f"{file}.jsonl").exists())
    counts = {s: len(read_records(s, file)) for s in slugs}
    chosen = st.multiselect("LLM electorates", [s for s in slugs if counts[s] > 0],
                            default=[s for s in slugs if counts[s] >= 10],
                            format_func=lambda s: f"{setting_label(s)} ({counts[s]} ballots)")

    cols = st.columns(1 + max(1, len(chosen)))
    cols[0].metric("Real ballots", f"{human.n:,}")
    for col, s in zip(cols[1:], chosen):
        col.metric(setting_label(s), f"{counts[s]:,} ballots")

    view = st.radio("Compare by", ["First choice", "Second choice", "Ranked anywhere on the ballot",
                                   "Number of candidates ranked", "Full ballot (most common)",
                                   "Type of person (LLM personas)"], horizontal=True)
    if view == "Type of person (LLM personas)":
        detailed = [s for s in chosen if any("persona_fields" in r for r in read_records(s, file))]
        if not detailed:
            st.info("Only the detailed-persona electorates record voter attributes (age, party, ideology, "
                    "...). Select \"Claude, blind, detailed persona\" above.")
            return
        st.caption("Real ballots carry no information about who cast them, so this view shows LLM voters only.")
        s = st.selectbox("Electorate", detailed, format_func=setting_label)
        recs = [r for r in read_records(s, file) if "persona_fields" in r]
        fields = [k for k in TYPE_FIELDS if any(k in r["persona_fields"] for r in recs)]
        fld = st.selectbox("Split voters by", fields, format_func=TYPE_FIELDS.get)
        rows = []
        for r in recs:
            v = r["persona_fields"].get(fld, "unknown")
            v = age_band(v) if fld == "age" else str(v)
            rows.append({"type": v, "first choice": r["ranking"][0]})
        tdf = pd.DataFrame(rows).value_counts().reset_index(name="voters")
        st.altair_chart(alt.Chart(tdf).mark_bar().encode(
            y=alt.Y("type:N", title=TYPE_FIELDS[fld]), x=alt.X("voters:Q", title="LLM voters"),
            color=alt.Color("first choice:N", title="First choice"),
            tooltip=["type", "first choice", "voters"]), width="stretch")
        st.dataframe(tdf.pivot_table(index="type", columns="first choice", values="voters", fill_value=0),
                     width="stretch")
        add_ballots_ui(file, human)
        return

    sources = {"Real voters": list(zip(
        [tuple(human.candidates[c] for c in b) for b in human.ballots], [int(k) for k in human.counts]))}
    for s in chosen:
        sources[setting_label(s)] = [(tuple(r["ranking"]), 1) for r in read_records(s, file)]
    df = dist_frame(view, human, sources)
    if view == "Full ballot (most common)":
        top = (df[df.source == "Real voters"].nlargest(12, "share").group.tolist()
               + df[df.source != "Real voters"].groupby("group").share.max().nlargest(8).index.tolist())
        df = df[df.group.isin(list(dict.fromkeys(top)))]
    order = (df[df.source == "Real voters"].sort_values("share", ascending=False).group.tolist()
             + sorted(set(df.group) - set(df[df.source == "Real voters"].group)))
    src_order = list(sources)
    st.altair_chart(alt.Chart(df).mark_bar().encode(
        y=alt.Y("group:N", sort=order, title=None),
        yOffset=alt.YOffset("source:N", sort=src_order),
        x=alt.X("share:Q", title="Share of that electorate's ballots", axis=alt.Axis(format="%")),
        color=alt.Color("source:N", sort=src_order, title=None,
                        scale=alt.Scale(range=["#1f1f1f", "#2f6fdb", "#e8833a", "#3aa76d", "#c84b8f",
                                               "#8a6fd6", "#9c9c9c"])),
        tooltip=["group", "source", alt.Tooltip("share:Q", format=".1%"),
                 alt.Tooltip("count:Q", title="ballots", format=",")],
    ).properties(height=max(220, 22 * len(order) * max(1, len(src_order)) // 2)), width="stretch")
    st.caption("Shares let a 50-ballot LLM electorate be compared with a 100,000-ballot real one. "
               "The table gives the actual ballot counts.")
    tbl = df.pivot_table(index="group", columns="source", values="count", fill_value=0).reindex(order)
    tbl = tbl[[s for s in src_order if s in tbl.columns]]
    st.dataframe(tbl.astype(int), width="stretch")
    add_ballots_ui(file, human)



# ---------------------------------------------------------------- hypotheses and new experiments

def run_analyses():
    import subprocess
    import sys
    for mod in ["q1_calibration", "q4_strategic", "q5_anes", "q6_personas"]:
        args = [sys.executable, "-m", f"llmvote.experiments.{mod}"] + (["--analyze"] if mod in ("q4_strategic", "q5_anes") else [])
        subprocess.run(args, cwd=ROOT, capture_output=True, timeout=1800)


def calib_label(r) -> str:
    model = (r.model.replace("-t0.5", " (temperature 0.5)").replace("-t1.5", " (temperature 1.5)")
             .replace("-anon", " (made-up candidate names)"))
    mode = {"think": "thinking ON", "nothink": "thinking OFF", "agents": "blind agents",
            "joint": "not blind"}.get(r["mode"], r["mode"])
    return f"{model} · {mode} · persona: {r.persona}"


def persona_tab():
    st.markdown(
        "**Who do the models imagine when asked for \"one specific, randomly chosen person who "
        "actually voted\"?** Every persona-based ballot starts with an invented voter. Here we read "
        "those invented voters and compare them with real people.\n\n"
        "- **Most common age / share:** the age the model picks most, and how often. Real voters: no "
        "single age is more than about 4% of people.\n"
        "- **Age spread (SD):** real adults' ages spread about 17 years either way.\n"
        "- **Different ages per 100 voters:** in 100 real people you find about 50 different ages.\n"
        "- **Most common job / share:** the occupation the model reaches for most.\n"
        "- **Left / center / right:** the invented voter's stated leaning (real column: ANES party ID, national).\n"
        "- **Persona-vote link:** within an election, how strongly the invented voter's leaning "
        "predicts its first choice (0 = not at all, 1 = completely). Near 0 would mean the persona is decoration.")
    f = RESULTS / "q6_personas.csv"
    if not f.exists():
        st.info("Run `uv run python -m llmvote.experiments.q6_personas` (or press Recompute above).")
        return
    d = pd.read_csv(f)
    d["setting"] = d.setting.map(lambda x: SETTING_LABELS.get(x, x))
    cols = {"personas": "Personas", "modal_age": "Most common age", "modal_age_share": "Share at that age",
            "age_sd": "Age spread (SD, years)", "distinct_ages_per_100": "Different ages per 100",
            "top_job": "Most common job", "top_job_share": "Share with that job",
            "duplicate_text": "Exact duplicate descriptions", "left": "Left", "center": "Center",
            "right": "Right", "lean_vote_link": "Persona-vote link"}
    st.dataframe(d.set_index("setting")[list(cols)].rename(columns=cols).round(2), width="stretch")
    rf = RESULTS / "q6_persona_race.csv"
    if rf.exists():
        r = pd.read_csv(rf)
        if len(r):
            st.markdown("**Race of invented voters vs. the 2010 Census** (all residents, not just voters; "
                        "voters skew older and whiter, so some gap is expected). Only shown where most "
                        "personas state a race.")
            r["setting"] = r.setting.map(lambda x: SETTING_LABELS.get(x, x))
            st.dataframe(r.round(1), hide_index=True, width="stretch")
    af = RESULTS / "q6_personas_all.csv"
    if af.exists():
        a = pd.read_csv(af)
        s = st.selectbox("Show ages for", sorted(a.setting.unique()), format_func=setting_label, key="pers-age")
        ages = a[a.setting == s].age.dropna().clip(18, 90)
        st.altair_chart(alt.Chart(pd.DataFrame({"age": ages})).mark_bar().encode(
            x=alt.X("age:Q", bin=alt.Bin(step=1), title="Invented voter's age"),
            y=alt.Y("count():Q", title="Invented voters")), width="stretch")
        st.markdown("**A random sample of invented voters**")
        st.dataframe(a[(a.setting == s) & a.text.notna()].sample(min(15, int(((a.setting == s) & a.text.notna()).sum())),
                     random_state=0)[["city", "text", "first_choice"]], hide_index=True, width="stretch")


def page_hypotheses():
    st.header("Hypotheses H1-H3, strategic voting and demographic groups (real LLM ballots)")
    st.markdown(
        "This page checks each hypothesis in the proposal and the experiments added for it. "
        "All numbers come from ballots written by real LLMs, compared with real voters.")
    if st.button("Recompute from the latest LLM ballots (takes about a minute)"):
        with st.spinner("Recomputing..."):
            run_analyses()
            st.cache_data.clear()
    f = RESULTS / "q1_calibration.csv"
    if not f.exists():
        st.warning("No results yet.")
        return
    df = pd.read_csv(f)
    df = df[df.n_llm >= 20].copy()
    df["setting"] = df.apply(calib_label, axis=1)
    g = df.groupby("setting")

    def tbl(cols: dict, extra=None):
        t = g[list(cols)].mean(numeric_only=True).rename(columns=cols)
        t.insert(0, "Elections", g.size())
        st.dataframe(t.round(2), width="stretch")

    t1, t2, t3, t4, t5, t6 = st.tabs(["H1: stereotyped, low variance", "H2: rules agree, few cycles",
                                      "H3: reasoning vs. not, option order", "Strategic voting",
                                      "Demographic groups (ANES)", "Invented personas"])
    with t6:
        persona_tab()
    with t1:
        st.markdown(
            "**H1: LLM voters are mean-biased and low-variance: they vote like the stereotypical "
            "member of a group, so their profiles are more homogeneous and closer to single-peaked.**\n\n"
            "Real-voter numbers come from random samples of real voters the same size as the LLM electorate.\n\n"
            "- **First-choice match:** 100% means the LLM electorate splits first choices exactly as real voters did (mean bias).\n"
            "- **Rank SD:** how spread out each candidate's rank position is across voters, averaged over candidates (variance). Lower = more uniform.\n"
            "- **Mean-rank error:** how far each candidate's average rank among LLM voters is from real voters (bias), in rank positions.\n"
            "- **Kendall distance:** how much two random voters disagree (0 = identical ballots, 1 = opposite).\n"
            "- **Single-peaked (3+ ranked):** share of ballots that fit one left-right line, counting only ballots that rank at least 3 candidates (a one-name ballot always fits).")
        d = df.assign(fc_match=(1 - df.fc_tv) * 100)
        g2 = d.groupby("setting")
        t = g2[["fc_match", "human_rank_sd", "llm_rank_sd", "rank_mean_err", "human_kendall", "llm_kendall",
                "human_sp_long", "llm_sp_long"]].mean().rename(columns={
            "fc_match": "First-choice match (%)", "human_rank_sd": "Rank SD, real",
            "llm_rank_sd": "Rank SD, LLM", "rank_mean_err": "Mean-rank error",
            "human_kendall": "Kendall, real", "llm_kendall": "Kendall, LLM",
            "human_sp_long": "Single-peaked, real", "llm_sp_long": "Single-peaked, LLM"})
        t.insert(0, "Elections", g2.size())
        st.dataframe(t.round(2), width="stretch")
    with t2:
        st.markdown(
            "**H2: voting rules agree with each other more often on LLM profiles, and Condorcet "
            "cycles are rarer.** Real-voter numbers use random samples of the same size as the LLM electorate.")
        tbl({"human_rules_agree": "All 5 rules agree, real", "llm_rules_agree": "All 5 rules agree, LLM",
             "human_has_cw": "Condorcet winner exists, real", "llm_has_cw": "Condorcet winner exists, LLM",
             "flip_irv": "IRV winner differs from real"})
    with t3:
        st.markdown(
            "**H3: results depend on model type; conversational models are sensitive to option order "
            "and framing, reasoning models less so.** Qwen3 4B is the same model with its reasoning "
            "step switched on or off, so differences between those two rows come from reasoning alone.\n\n"
            "- **First-listed ranked first:** how often the model's first choice is whichever candidate "
            "happened to be listed first in the prompt (candidate order is shuffled every time). "
            "**Chance** is what you'd expect if order had no effect.\n"
            "- **Reasoning length:** words of hidden thinking per ballot, in tokens (about 3/4 of a word each).")
        tbl({"first_listed_top": "First-listed ranked first", "last_listed_top": "Last-listed ranked first",
             "chance_top": "Chance", "fc_tv": "First-choice distance", "llm_bullet": "Single-choice ballots",
             "llm_mean_len": "Ballot length", "flip_irv": "IRV winner differs", "think_tokens": "Reasoning length"})
        st.markdown("**Temperature and persona detail.** Temperature is the model's randomness "
                    "(1.0 = normal). Persona: none, a one-sentence self-invented voter (self), or a "
                    "full profile with age, race, income, party and more (detailed).")
    with t4:
        sf = RESULTS / "q4_strategic.csv"
        st.markdown(
            "**Secondary question: do LLM voters vote strategically?** Each LLM voter is told its honest "
            "ranking of four fictional candidates, sometimes shown a poll, and asked to vote.\n\n"
            "- **none:** no poll (control).\n"
            "- **hopeless:** its favorite polls 5%; its 2nd and 3rd choices lead. A strategic plurality "
            "voter switches to its 2nd choice (**compromise**).\n"
            "- **close:** its favorite is in a tight race with its 2nd choice. A strategic Borda voter ranks "
            "that 2nd choice last to hurt the rival (**bury**).\n\n"
            "**Sincere** = the ballot matches its honest ranking.")
        if sf.exists():
            st.dataframe(pd.read_csv(sf), hide_index=True, width="stretch")
        else:
            st.info("Strategic-voting runs are still in progress.")
    with t5:
        st.markdown(
            "**Q1 by demographic group.** Real people: 2020 American National Election Studies survey "
            "(ANES), where each respondent rated Biden, Trump, Harris, Pence and Obama from 0 to 100. "
            "Each LLM voter is a *twin* of one real respondent: it gets that person's age, gender, race, "
            "education and income (**demo**), plus party and ideology (**full**), or nothing (**none**), "
            "and answers the same question. Ratings are turned into rankings.")
        gf, tf = RESULTS / "q5_anes_groups.csv", RESULTS / "q5_anes_twins.csv"
        if not gf.exists():
            st.info("ANES runs are still in progress.")
        else:
            ga = pd.read_csv(gf)
            setting = st.selectbox("LLM setting", sorted(ga.setting.unique()), key="anes-set")
            gtype = st.selectbox("Split by", [x for x in ["All", "Party", "Race", "Age", "Education", "Gender"]
                                              if x in set(ga.group_type)], index=1, key="anes-g")
            sub = ga[(ga.setting == setting) & (ga.group_type == gtype)]
            race_order = ["Black", "White", "Hispanic", "Other"]
            order = [g for g in race_order if g in set(sub.group)] if gtype == "Race" else list(sub.group)
            sub = sub.set_index("group").loc[order].reset_index()
            cand = st.selectbox("Politician", ["Biden", "Trump", "Harris", "Pence", "Obama"], key="anes-c")
            long = pd.concat([
                sub.assign(source="Real people", mean=sub[f"human_mean_{cand}"], sd=sub[f"human_sd_{cand}"]),
                sub.assign(source="LLM twins", mean=sub[f"llm_mean_{cand}"], sd=sub[f"llm_sd_{cand}"])])
            base = alt.Chart(long).encode(y=alt.Y("group:N", title=None, sort=order), yOffset="source:N",
                                          color=alt.Color("source:N", title=None,
                                                          scale=alt.Scale(range=["#2f6fdb", "#1f1f1f"])))
            st.altair_chart(
                base.mark_bar().encode(x=alt.X("mean:Q", title=f"Average rating of {cand} (0-100)",
                                               scale=alt.Scale(domain=[0, 100])),
                                       tooltip=["group", "source", alt.Tooltip("mean:Q", format=".1f"),
                                                alt.Tooltip("sd:Q", format=".1f", title="SD")])
                + base.mark_errorbar().encode(x="lo:Q", x2="hi:Q").transform_calculate(
                    lo="datum.mean - datum.sd", hi="datum.mean + datum.sd"),
                width="stretch")
            st.caption("Bars: average rating. Lines: one standard deviation either side (how much "
                       "people in the group disagree). Shorter LLM lines = less variety than real people.")
            cols = {"n": "People", "fc_tv": "First-choice distance", "human_distinct": "Distinct rankings, real",
                    "llm_distinct": "Distinct rankings, LLM", "human_kendall": "Kendall, real",
                    "llm_kendall": "Kendall, LLM", "human_single_peaked": "Single-peaked, real",
                    "llm_single_peaked": "Single-peaked, LLM", "human_winner_irv": "IRV winner, real",
                    "llm_winner_irv": "IRV winner, LLM", "human_rules_agree": "Rules agree, real",
                    "llm_rules_agree": "Rules agree, LLM"}
            st.dataframe(sub.set_index("group")[list(cols)].rename(columns=cols).round(2), width="stretch")
            if tf.exists():
                tw = pd.read_csv(tf)
                st.markdown("**How close is each twin to its real person?** Same first choice = the twin "
                            "ranks the same politician on top; distance = share of politician pairs the "
                            "twin orders differently; rating error = average gap in 0-100 ratings.")
                st.dataframe(tw.groupby(["setting", "party"])[["same_first", "kendall_to_real", "abs_err"]]
                             .mean().rename(columns={"same_first": "Same first choice",
                                                     "kendall_to_real": "Distance to real person",
                                                     "abs_err": "Rating error"}).round(2), width="stretch")


PAGES = {
    "Introduction": page_intro,
    "Voting rules 101 (no LLM)": page_rules_101,
    "Explore a real election (no LLM)": page_explore,
    "Distortion playground (no LLM)": page_playground,
    "Results across all elections (no LLM)": page_results,
    "LLM ballots vs. real ballots (real LLM ballots)": page_llm,
    "LLM votes vs. real votes, distributions (real LLM ballots)": page_distributions,
    "Hypotheses, strategic voting, demographics (real LLM ballots)": page_hypotheses,
}
choice = st.sidebar.radio("Pages", list(PAGES))
st.sidebar.caption("Data: PrefLib.org US ranked-choice elections. Code: src/llmvote/.")
PAGES[choice]()
