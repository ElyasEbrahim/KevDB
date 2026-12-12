"""Phase 20 data (experiments/database/protocol/p20.txt): IBM's DecideBench (the decide-study package, data release v1.0, Apache-2.0)
with its recorded decisions, read offline from data/p20/ (experiments/database/p20_fetch.sh). Nothing here calls a model.

    python experiments/database/p20_data.py build       rebuild the Movies and Products tables with DecideBench's own rules (ported from
                                                       study/decide/bench_{movies,products}.py), check them against the text hashes decide-sql
                                                       publishes, read the recordings and the lineage of every T6/T7 instance into data/p20/built/
    python experiments/database/p20_data.py inventory  structure only: sizes, groups, votes, recordings, overlap with phase 16; no label is read
                                                       together with a model's answer

Domains and tiers with recorded decisions of the three decision models: Vehicles S and M, Movies S, Products S. With P20_REHEARSAL=1 every
human label is replaced right after loading by one simulated from pplx-decider-v1.2's probabilities (simulate), so a rehearsal never
computes anything on real labels.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from paths import DATA, OUT

REHEARSAL = os.environ.get("P20_REHEARSAL") == "1"
P20 = DATA / "p20"
STUDY = P20 / "decide-study" / "study"
SQLPKG = P20 / "decide-sql"
RAW = P20 / "raw"
BUILT = P20 / "built"
RT = DATA / "rotten_tomatoes"
ANSWERS = OUT / "p20"  # Jev's and Kev-0.8B's answers on part A's reviews (p20_collect.py)
RESULTS = OUT / ("p20_rehearsal" if REHEARSAL else "p20")
SEED = 20261211
DMS = ("pplx-decider-v1.2", "pplx-decider-flash-v1.2", "elephant-1")
SHORT = {"pplx-decider-v1.2": "pplx", "pplx-decider-flash-v1.2": "flash", "elephant-1": "elephant", "jev": "jev", "kev-0.8b": "kev-0.8b"}
TIERS = (("vehicles", "s"), ("vehicles", "m"), ("movies", "s"), ("products", "s"))
SUITE = {("vehicles", "s"): "nhtsa_s_atoms", ("vehicles", "m"): "nhtsa_m_atoms", ("movies", "s"): "movies_s_reviews",
         ("products", "s"): "products_s_reviews"}
ATOMS = {"vehicles": ("fire", "crash", "injury", "towed"), "movies": ("positive",), "products": ("positive", "negative")}
ROOT_KEY = {"vehicles": "vid", "movies": "mid", "products": "pid"}
RT_SHA = {"rotten_tomatoes_movies.csv": "7a2e0e33d77def8b5da502227d9465a07c4131055c5a4c55d0653e2a490512bf",
          "rotten_tomatoes_movie_reviews.csv": "fce65e53761e807276a16a2f1409da13148450036518323b2b37202142cb322f"}
ELECTRONICS = RAW / "electronics_head250k.jsonl"
ELECTRONICS_SHA = "68528fed721ea793929211c9948fdbfa9692966da86b6666aa1d90026dd81f22"
FORBIDDEN = re.compile(r"\b(copy|attach|install|load|pragma|export|import|call|create|insert|update|delete|drop|alter|set)\b|read_|write_|glob\(",
                       re.I)


def sha256(path: Path) -> str:
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            d.update(chunk)
    return d.hexdigest()


def text_hash(s: str) -> str:
    """decide-sql's key of a text (util.h)."""
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:20]


# ---------------------------------------------------------------- the two rebuilt domains (DecideBench's builders, ported unchanged)

AUTO_TITLE = re.compile(r"^\s*(one|two|three|four|five)\s+stars?\s*$", re.I)
TAGS = re.compile(r"<br\s*/?>", re.I)


def _clean(s) -> str:
    if not isinstance(s, str):
        return ""
    return re.sub(r"[ \t]+", " ", TAGS.sub("\n", s)).strip()


def _tier_ranks(index: pd.Index, counts: pd.Series, seed: int) -> pd.Series:
    """DecideBench's tier order: five strata by number of texts, a random permutation in each, interleaved."""
    rng = np.random.default_rng(seed)
    strata = pd.qcut(counts.rank(method="first"), 5, labels=False)
    ranks = pd.Series(np.inf, index=index)
    for s in range(5):
        idx = rng.permutation(counts.index[strata == s])
        ranks[idx] = np.arange(len(idx)) * 5 + s
    return ranks


def build_products(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """study/decide/bench_products.py: Amazon Reviews 2023 Electronics, first 250,000 lines; tiers sample products with >= 3 reviews."""
    if sha256(ELECTRONICS) != ELECTRONICS_SHA:
        raise SystemExit(f"{ELECTRONICS} is not the file DecideBench was built from")
    src = duckdb.connect()
    r = src.execute(f"""SELECT parent_asin, asin, user_id, timestamp, rating, title, text AS body, helpful_vote,
                               verified_purchase FROM read_json_auto('{ELECTRONICS}')""").df()
    src.close()
    r["title"] = r.title.map(_clean).map(lambda t: "" if AUTO_TITLE.match(t) else t)
    r["body"] = r.body.map(_clean)
    r["text"] = [f"{t}\n{b}" if t else b for t, b in zip(r.title, r.body)]
    r = r[r.text.str.len() >= 30].drop_duplicates(["user_id", "asin", "timestamp", "body"])
    r = r[r.rating.isin([1.0, 2.0, 3.0, 4.0, 5.0])]
    counts = r.groupby("parent_asin").size().rename("reviews")
    p = counts.reset_index().sort_values("parent_asin").reset_index(drop=True)
    p["pid"] = np.arange(len(p))
    u = r.groupby("user_id").size().rename("reviews").reset_index().sort_values("user_id").reset_index(drop=True)
    u["uid"] = np.arange(len(u))
    r = r.merge(p[["parent_asin", "pid"]], on="parent_asin").merge(u[["user_id", "uid"]], on="user_id")
    r = r.sort_values(["pid", "uid", "timestamp"]).reset_index(drop=True)
    r["rid"] = np.arange(len(r))
    r["g_stars"] = r.rating.astype(int)
    r["g_positive"] = r.g_stars >= 4
    r["g_negative"] = r.g_stars <= 2
    r["year"] = pd.to_datetime(r.timestamp, unit="ms").dt.year
    elig = p[p.reviews >= 3]
    p["tier_rank"] = _tier_ranks(p.index, elig.reviews, 20261108).values
    r["ih"] = r.text.map(text_hash)
    con.register("p_df", p)
    con.register("r_df", r)
    con.execute("CREATE TABLE product AS SELECT pid, parent_asin, reviews, tier_rank FROM p_df")
    con.execute("""CREATE TABLE review AS SELECT rid, pid, uid, asin, verified_purchase AS verified, helpful_vote AS helpful_votes,
                   timestamp, year, g_stars, g_positive, g_negative, ih FROM r_df""")
    for t, k in (("s", 1250), ("m", 7500)):
        con.execute(f"CREATE TABLE tier_{t} AS SELECT pid FROM product WHERE isfinite(tier_rank) ORDER BY tier_rank LIMIT {k}")
    return r


def build_movies(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """study/decide/bench_movies.py: the Rotten Tomatoes files behind SemBench's Movie scenario (checked by SHA-256)."""
    for name, want in RT_SHA.items():
        if sha256(RT / name) != want:
            raise SystemExit(f"{RT / name} is not the file DecideBench was built from")
    m = pd.read_csv(RT / "rotten_tomatoes_movies.csv", encoding="latin-1")
    r = pd.read_csv(RT / "rotten_tomatoes_movie_reviews.csv",
                    usecols=["id", "reviewId", "creationDate", "criticName", "isTopCritic", "originalScore", "publicatioName", "reviewText",
                             "scoreSentiment"])
    r = r[r.reviewText.notna() & (r.reviewText.str.len() >= 30) & r.scoreSentiment.isin(["POSITIVE", "NEGATIVE"])]
    r = r.drop_duplicates("reviewId")
    m = m[m.id.isin(r.id)].drop_duplicates("id")
    counts = r.groupby("id").size().rename("reviews")
    m = m.merge(counts, left_on="id", right_index=True)
    m = m.sort_values("id").reset_index(drop=True)
    m["mid"] = np.arange(len(m))
    r = r.merge(m[["id", "mid"]], on="id")
    r["g_positive"] = r.scoreSentiment == "POSITIVE"
    genres = m[["mid", "genre"]].dropna().assign(genre=lambda d: d.genre.str.split(r",\s*")).explode("genre")
    rng = np.random.default_rng(20261107)
    strata = pd.qcut(m.reviews.rank(method="first"), 5, labels=False)
    ranks = pd.Series(np.empty(len(m)), index=m.index)
    for s in range(5):
        idx = rng.permutation(m.index[strata == s])
        ranks[idx] = np.arange(len(idx)) * 5 + s
    m["tier_rank"] = ranks.values
    r["ih"] = r.reviewText.map(text_hash)
    con.register("m_df", m)
    con.register("r_df", r)
    con.register("g_df", genres)
    con.execute("CREATE TABLE movie AS SELECT mid, id, title, reviews, tier_rank FROM m_df")
    con.execute("CREATE TABLE movie_genre AS SELECT mid, genre FROM g_df")
    con.execute("""CREATE TABLE review AS SELECT reviewId AS rid, mid, criticName AS critic, publicatioName AS publication,
                   isTopCritic AS top_critic, creationDate AS date, g_positive, ih FROM r_df""")
    for t, k in (("s", 500), ("m", 5000)):
        con.execute(f"CREATE TABLE tier_{t} AS SELECT mid FROM movie ORDER BY tier_rank LIMIT {k}")
    return r


def check_hashes(con: duckdb.DuckDBPyConnection, domain: str) -> str:
    """decide-sql's datasets.check: the tier-S texts must be the ones the recorded decisions were made on."""
    ref = pd.read_parquet(SQLPKG / "data" / domain / "items.parquet")
    got = con.execute(f"SELECT rid AS item_id, ih FROM review JOIN tier_s USING ({ROOT_KEY[domain]}) ORDER BY 1").df()
    got["item_id"] = got.item_id.astype(np.int64)
    m = ref.merge(got.rename(columns={"ih": "ih_got"}), on="item_id", how="outer")
    bad = int((m.ih != m.ih_got).sum())
    if bad:
        raise SystemExit(f"{domain}: {bad} of {len(ref)} tier-S texts differ from the recorded decisions' texts")
    return f"{domain}: all {len(ref):,} tier-S texts match decide-sql's text hashes"


# ---------------------------------------------------------------- recordings

def _decision_tape(suite: str, model: str, atoms: tuple) -> pd.DataFrame:
    """One decision model's packed decisions: P(yes) per item and atom; the last record per decision counts (by time). The tape's gold
    column is not read."""
    files = sorted((STUDY / "results" / "raw" / suite / model / "packed").glob("shard-*.parquet"))
    d = pd.concat([pd.read_parquet(f, columns=["item_id", "qid", "p", "error", "ts"]) for f in files], ignore_index=True)
    d = d[d.error.isna() & d.qid.isin(atoms)].sort_values("ts", kind="stable").drop_duplicates(["item_id", "qid"], keep="last")
    t = d.pivot(index="item_id", columns="qid", values="p")
    t.index = t.index.astype(np.int64)
    return t


LLM_DIRS = (STUDY / "results" / "llm", STUDY / "results" / "rev1" / "frontier" / "llm")


def llm_variants(suite: str) -> list[tuple[str, str, Path]]:
    out = []
    for base in LLM_DIRS:
        for f in sorted(base.glob(f"*/*/{suite}.jsonl")):
            out.append((f.parent.parent.name, f.parent.name, f))
    return out


def _llm_answers(path: Path, atoms: tuple) -> pd.DataFrame:
    """A recorded LLM's yes/no answer per item and atom (the last record per decision counts; no answer: -1)."""
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if r["qid"] in atoms:
            rows[(int(r["item_id"]), r["qid"])] = -1 if r.get("answer") is None else int(r["answer"])
    s = pd.Series(rows)
    s.index = s.index.set_names(["item_id", "qid"])
    return s.unstack("qid")


@dataclass
class Tier:
    """One domain and tier: the items (rows), the structured columns, human labels and every recorded answer, aligned by row."""

    domain: str
    tier: str
    items: pd.DataFrame  # item_id, root and structured columns, sorted by item_id
    gold: dict  # atom -> (N,) 0/1
    p: dict  # (decider, atom) -> (N,) P(yes)
    llm: dict = field(default_factory=dict)  # (llm/variant, atom) -> (N,) 0/1/-1
    ref: dict = field(default_factory=dict)  # (strict | lenient, atom) -> (N,) 0/1, the LLM panel's text reference

    @property
    def N(self) -> int:
        return len(self.items)

    @property
    def name(self) -> str:
        return f"{self.domain}_{self.tier}"


def _items(con: duckdb.DuckDBPyConnection, domain: str, tier: str) -> pd.DataFrame:
    if domain == "vehicles":
        q = f"""SELECT c.cid AS item_id, c.vid AS root, v.make, v.year AS model_year, g_fire, g_crash, g_injury, g_towed
                FROM complaint c JOIN tier_{tier} USING (vid) JOIN vehicle v USING (vid)"""
    elif domain == "movies":
        q = f"""SELECT r.rid AS item_id, r.mid AS root, r.critic, r.top_critic, r.g_positive,
                       (SELECT string_agg(genre, '|' ORDER BY genre) FROM movie_genre g WHERE g.mid = r.mid) AS genres
                FROM review r JOIN tier_{tier} USING (mid)"""
    else:
        q = f"""SELECT r.rid AS item_id, r.pid AS root, r.uid, r.helpful_votes, r.year, r.verified, r.g_positive, r.g_negative
                FROM review r JOIN tier_{tier} USING (pid)"""
    df = con.execute(q).df()
    df["item_id"] = df.item_id.astype(np.int64)
    return df.sort_values("item_id").reset_index(drop=True)


def _connect(domain: str, read_only: bool = True) -> duckdb.DuckDBPyConnection:
    path = STUDY / "data" / "bench" / "nhtsa.duckdb" if domain == "vehicles" else BUILT / f"{domain}.duckdb"
    return duckdb.connect(str(path), read_only=read_only)


def lineage(con: duckdb.DuckDBPyConnection, inst: dict) -> pd.DataFrame:
    """decide-sql's Instance.lineage_sql over the instance's literals: (answer, literal, item) per event; executed only if it is a plain
    SELECT, with DuckDB's external access switched off."""
    parts = []
    for i, lit in enumerate(inst["lits"]):
        rel = lit["rel"]
        if not rel.lstrip().upper().startswith("SELECT") or FORBIDDEN.search(rel) or ";" in rel:
            raise SystemExit(f"{inst['qid']}: unexpected lineage SQL, not executed: {rel[:120]}")
        parts.append(f"SELECT DISTINCT CAST(ans AS VARCHAR) AS ans, {i} AS lit, item_id FROM ({rel})")
    return con.execute(" UNION ALL ".join(parts)).df()


def instances(tier: str, templates=("T6", "T7")) -> list[dict]:
    return [r for r in map(json.loads, open(STUDY / "results" / "bench" / f"instances_{tier}.jsonl")) if r["template"] in templates]


def build() -> None:
    BUILT.mkdir(parents=True, exist_ok=True)
    for domain, fn in (("products", build_products), ("movies", build_movies)):
        path = BUILT / f"{domain}.duckdb"
        if path.exists():
            path.unlink()
        con = duckdb.connect(str(path))
        frame = fn(con)
        print(check_hashes(con, domain))
        if domain == "products":  # part A's texts for Jev and Kev-0.8B: tier-S reviews with a helpful vote (local only, not committed)
            tier_s = set(con.execute("SELECT pid FROM tier_s").df().pid)
            sel = frame[frame.pid.isin(tier_s) & (frame.helpful_vote >= 1)]
            with open(BUILT / "products_s_voted_texts.jsonl", "w") as f:
                for row in sel.itertuples():
                    f.write(json.dumps({"item_id": int(row.rid), "title": row.title, "body": row.body}) + "\n")
        con.close()
    meta = []
    for domain, tier in TIERS:
        con = _connect(domain)
        con.execute("SET enable_external_access = false")
        items = _items(con, domain, tier)
        ids = pd.Index(items.item_id)
        suite = SUITE[(domain, tier)]
        cols = {}
        for model in DMS:
            t = _decision_tape(suite, model, ATOMS[domain]).reindex(ids)
            for a in ATOMS[domain]:
                cols[f"p|{model}|{a}"] = t[a].to_numpy(float)
        if tier == "s":
            for model, variant, path in llm_variants(suite):
                t = _llm_answers(path, ATOMS[domain]).reindex(ids)
                for a in ATOMS[domain]:
                    if a in t:
                        cols[f"llm|{model}/{variant}|{a}"] = t[a].fillna(-1).to_numpy(np.int64)
            ref = pd.read_parquet(STUDY / "results" / "rev1" / "frontier" / f"text_reference_{domain}.parquet",
                                  columns=["item_id", "atom", "final_label"])
            ref["item_id"] = ref.item_id.astype(np.int64)
            for a in ATOMS[domain]:
                lab = ref[ref.atom == a].set_index("item_id").final_label.reindex(ids)
                cols[f"ref|strict|{a}"] = (lab == "yes").astype(np.int64).to_numpy()
                cols[f"ref|lenient|{a}"] = lab.isin(["yes", "ambiguous"]).astype(np.int64).to_numpy()
                cols[f"ref|missing|{a}"] = lab.isna().astype(np.int64).to_numpy()
        out = pd.concat([items, pd.DataFrame(cols)], axis=1)
        out.to_parquet(BUILT / f"{domain}_{tier}.parquet")
        pos = pd.Series(np.arange(len(items)), index=ids)
        (BUILT / "lineage" / tier).mkdir(parents=True, exist_ok=True)
        for inst in instances(tier):
            if inst["domain"] != domain:
                continue
            lin = lineage(con, inst).drop_duplicates(["ans", "lit", "item_id"])
            codes, keys = pd.factorize(lin.ans)
            rows = pos.reindex(lin.item_id.astype(np.int64)).to_numpy()
            if np.isnan(rows.astype(float)).any():
                raise SystemExit(f"{inst['qid']}: lineage items outside the tier")
            np.savez_compressed(BUILT / "lineage" / tier / f"{inst['qid']}.npz", group=codes.astype(np.int64), row=rows.astype(np.int64),
                                keys=np.array(keys, dtype=str))
            meta.append({"qid": inst["qid"], "template": inst["template"], "domain": domain, "tier": tier, "kind": inst["kind"],
                         "k": inst["k"], "atom": inst["lits"][0]["atom"], "neg": bool(inst["lits"][0]["neg"]), "literals": len(inst["lits"]),
                         "description": inst["description"], "groups": int(len(keys)), "events": int(len(lin))})
        con.close()
        print(f"{domain} {tier}: {len(items):,} items, {len(cols)} answer columns")
    (BUILT / "instances.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{len(meta)} T6/T7 instances with their lineage -> {BUILT / 'lineage'}")


# ---------------------------------------------------------------- loading

_TIERS: dict = {}


def tier(domain: str, tier_: str) -> Tier:
    if (domain, tier_) in _TIERS:
        return _TIERS[(domain, tier_)]
    df = pd.read_parquet(BUILT / f"{domain}_{tier_}.parquet")
    gold, p, llm, ref = {}, {}, {}, {}
    for c in df.columns:
        parts = c.split("|")
        if parts[0] == "p":
            p[(parts[1], parts[2])] = np.clip(df[c].to_numpy(float), 0.0, 1.0)
        elif parts[0] == "llm":
            llm[(parts[1], parts[2])] = df[c].to_numpy(np.int64)
        elif parts[0] == "ref":
            ref[(parts[1], parts[2])] = df[c].to_numpy(np.int64)
    for a in ATOMS[domain]:
        gold[a] = df[f"g_{a}"].astype(float).to_numpy()
    items = df[[c for c in df.columns if "|" not in c and not c.startswith("g_")]]
    t = Tier(domain, tier_, items, gold, p, llm, ref)
    _TIERS[(domain, tier_)] = simulate(t) if REHEARSAL else t
    return _TIERS[(domain, tier_)]


def simulate(t: Tier) -> Tier:
    """Rehearsal only: each atom's labels drawn from pplx-decider-v1.2's probabilities with a planted miscalibration and a planted random
    effect per root (sd 1 on the logit scale; the study reports 0.7-1.8), so that decisions within a root are dependent. Products'
    positive labels also lean negative on much-voted reviews. Nothing here reads a real label; gold is overwritten before any use."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 99, len(t.domain), len(t.tier)]))
    roots = pd.factorize(t.items.root)[0]
    gold = {}
    for j, a in enumerate(ATOMS[t.domain]):
        p = np.clip(t.p[("pplx-decider-v1.2", a)], 0.01, 0.99)
        p = np.where(np.isnan(p), 0.5, p)
        effect = rng.normal(0, 1.0, roots.max() + 1)[roots]
        logit = 1.2 * np.log(p / (1 - p)) - 0.3 + effect + rng.normal(0, 0.5, len(p))
        if t.domain == "products" and a == "positive":
            v = np.log1p(t.items.helpful_votes.to_numpy(float))
            logit = logit - 0.4 * (v - v.mean())
        gold[a] = (rng.random(len(p)) < 1 / (1 + np.exp(-logit))).astype(float)
    return Tier(t.domain, t.tier, t.items, gold, t.p, t.llm, t.ref)


@dataclass
class Lineage:
    qid: str
    meta: dict
    group: np.ndarray  # (events,) answer code
    row: np.ndarray  # (events,) row of the tier's items
    keys: np.ndarray  # (G,) answer values

    @property
    def G(self) -> int:
        return len(self.keys)


def instance_meta() -> list[dict]:
    return json.loads((BUILT / "instances.json").read_text())


def load_lineage(tier_: str, qid: str) -> Lineage:
    meta = next(m for m in instance_meta() if m["qid"] == qid and m["tier"] == tier_)
    z = np.load(BUILT / "lineage" / tier_ / f"{qid}.npz")
    return Lineage(qid, meta, z["group"], z["row"], z["keys"])


# ---------------------------------------------------------------- inventory (structure only)

def inventory() -> None:
    meta = instance_meta()
    for domain, tier_ in TIERS:
        t = tier(domain, tier_)
        roots = t.items.root.value_counts()
        print(f"\n== {domain} tier {tier_.upper()}: {t.N:,} texts, {roots.size:,} roots; texts per root median {roots.median():.0f}, "
              f"mean {roots.mean():.1f}, max {roots.max()}; roots with 1 text {int((roots == 1).sum())}, 2-4 {int(((roots >= 2) & (roots <= 4)).sum())}, "
              f">= 10 {int((roots >= 10).sum())}")
        for (model, a), p in t.p.items():
            miss = int(np.isnan(p).sum())
            if miss:
                print(f"  {model} {a}: {miss} texts without a decision")
        full = sorted({m for (m, a) in t.p if not np.isnan(t.p[(m, a)]).any()})
        print(f"  decision models answering every text: {', '.join(SHORT[m] for m in full)}")
        if t.llm:
            for (name, a), v in sorted(t.llm.items()):
                print(f"  LLM {name} {a}: answered {(v >= 0).mean():.1%}")
            for a in ATOMS[domain]:
                print(f"  text reference {a}: present for {1 - t.ref[('missing', a)].mean():.1%}")
        if domain == "vehicles":
            print(f"  makes {t.items.make.nunique()}; model years {t.items.model_year.min()}-{t.items.model_year.max()}")
        if domain == "movies":
            ng = t.items.genres.fillna("").map(lambda s: len([g for g in s.split("|") if g]))
            print(f"  genres per review: {ng.value_counts().sort_index().to_dict()}; critics {t.items.critic.nunique():,}")
        if domain == "products":
            v = t.items.helpful_votes.to_numpy()
            print(f"  reviews with >= 1 helpful vote: {(v >= 1).sum():,}; votes {v.sum():,}")
        for m in (m for m in meta if m["domain"] == domain and m["tier"] == tier_):
            lin = load_lineage(tier_, m["qid"])
            sizes = np.bincount(lin.group, minlength=lin.G)
            reuse = len(lin.row) / max(1, len(np.unique(lin.row)))
            k = "" if m["k"] is None else f" k={m['k']}"
            neg = " (negated)" if m["neg"] else ""
            print(f"  {m['qid']} {m['template']} {m['kind']:6s} atom {m['atom']}{neg}{k}: {lin.G} groups, {len(lin.row):,} events on "
                  f"{len(np.unique(lin.row)):,} texts (x{reuse:.2f}); group size median {np.median(sizes):.0f}, max {sizes.max()}  | {m['description']}")


def phase16_overlap() -> None:
    """Movies of tier S against phase 16's D1 (SemBench sf_16000 reviews): shared reviews by review id."""
    d1 = pd.read_csv(DATA / "sembench/files/movie/data/sf_16000/Reviews.csv", usecols=["reviewId"])
    t = tier("movies", "s")
    shared = np.intersect1d(d1.reviewId.astype(str).to_numpy(), t.items.item_id.astype(str).to_numpy())
    print(f"\nphase 16's D1: {len(d1):,} reviews; DecideBench Movies tier S: {t.N:,}; shared by review id: {len(shared):,}")


if __name__ == "__main__":
    cmd = sys.argv[1:]
    if cmd == ["build"]:
        build()
    elif cmd == ["inventory"]:
        inventory()
        phase16_overlap()
    else:
        sys.exit(__doc__)
