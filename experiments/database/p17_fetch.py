"""Fetch phase 17's papers and their citations per year from three open APIs (no key, no cost). Safe to re-run: every response is stored and
not fetched again.

  arXiv             title, abstract, the primary category the authors chose and the published DOI they gave (if any), for every paper with
                    a computer-science category first submitted from 2020-01-01 to 2020-05-31 (UTC, arXiv's <published>); one request per
                    day, 3 s apart as arXiv asks
  OpenAlex          citations received per year (counts_by_year): the record found by the arXiv DOI, plus the published record if OpenAlex
                    keeps it apart
  Semantic Scholar  the published DOI of papers whose OpenAlex record is still the bare preprint and whose authors gave none on arXiv

The 100-paper check on 2026-11-01 found that OpenAlex has merged most preprints with their published version, but keeps about one in nine apart
(NeRF's arXiv record has 523 citations, its ECCV record most of the rest); adding the separate published record brought OpenAlex's totals from 72%
to 91% of Semantic Scholar's. Without a key Semantic Scholar answers about one request in several seconds, so it is asked only where needed,
slowly, within a time budget; papers it does not reach keep the citations of their arXiv record (counted in the manifest).

Matching a returned OpenAlex record to its paper: by its DOI (the arXiv DOI or the authors' published DOI), else by an exact match of the
normalised title within the request, else by the arXiv links among its locations (fetched for those records only). A published record is added
only if its title and the paper's share at least two words and at least half of the shorter title's words (a guard against a wrong DOI).

Writes into experiments/database/data/p17/ (not committed): raw/ (every response, gzip, named by its request), papers.jsonl (papers whose primary
category is cs.*), citations.jsonl (one line per paper) and manifest.json (requests, bytes received, checks, SHA-256 of each output).
Run from the repository root:
    .venv/bin/python -I experiments/database/p17_fetch.py
"""

import datetime as dt
import gzip
import hashlib
import http.client
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "p17"
RAW = DATA / "raw"
FIRST, LAST = dt.date(2020, 1, 1), dt.date(2020, 5, 31)
YEARS = range(2021, 2026)  # citing years: five full years after the window
AGENT = "KevDB phase 17 data fetch (https://github.com/ElyasEbrahim/KevDB)"
NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom", "o": "http://a9.com/-/spec/opensearch/1.1/"}
ARXIV_ID = re.compile(r"(?:arxiv\.org/(?:abs|pdf)/|10\.48550/arxiv\.)(\d{4}\.\d{4,5})", re.I)
OPENALEX = "https://api.openalex.org/works?"
SELECT = "id,doi,type,title,cited_by_count,counts_by_year"
S2_SECONDS = 7200  # time budget for Semantic Scholar (without a key it answered about one 100-id request a minute on 2026-11-01)
S2_PAUSE, S2_WAIT = 6.0, 20.0

stats = Counter()


def log(*args):
    print(dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S"), *args, flush=True)


def get(url, data=None, headers=None, pause=0.0, tries=8):
    """One HTTP request, retried on 429, 5xx and network errors with growing waits; returns the body."""
    for attempt in range(tries):
        req = urllib.request.Request(url, data=data, headers={"User-Agent": AGENT, **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                body = r.read()
            stats["requests"] += 1
            stats["bytes"] += len(body)
            time.sleep(pause)
            return body
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
        except (OSError, http.client.HTTPException):
            if attempt == tries - 1:
                raise
        stats["retries"] += 1
        time.sleep(min(120, 5 * 2 ** attempt))


def stored(path, fetch):
    """The response stored at path; fetched and stored first if missing."""
    if not path.exists():
        body = fetch()
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_bytes(gzip.compress(body, mtime=0))
        part.rename(path)
    return gzip.decompress(path.read_bytes())


def named(folder, request):
    return RAW / folder / (hashlib.sha256(request.encode()).hexdigest()[:20] + ".json.gz")


def chunks(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def norm(title):
    return re.sub(r"[^a-z0-9]", "", (title or "").lower())


def words(title):
    return set(re.findall(r"[a-z0-9]{3,}", (title or "").lower()))


def bare(doi):
    return (doi or "").lower().removeprefix("https://doi.org/")


# arXiv ---------------------------------------------------------------------------------------------------------------------------------------

def parse_feed(body):
    root = ET.fromstring(body)
    entries = []
    for e in root.findall("a:entry", NS):
        m = re.fullmatch(r"https?://arxiv\.org/abs/(.+?)(v\d+)", e.find("a:id", NS).text.strip())
        doi = e.find("x:doi", NS)
        doi = doi.text.split()[0].lower() if doi is not None and doi.text and doi.text.split() else None
        entries.append({"id": m.group(1), "version": m.group(2), "published": e.find("a:published", NS).text,
                        "updated": e.find("a:updated", NS).text, "primary": e.find("x:primary_category", NS).get("term"),
                        "categories": [c.get("term") for c in e.findall("a:category", NS)],
                        "title": " ".join(e.find("a:title", NS).text.split()),
                        "abstract": " ".join(e.find("a:summary", NS).text.split()), "doi": doi})
    return int(root.find("o:totalResults", NS).text), entries


def arxiv_query(lo, hi):
    return "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({
        "search_query": f"cat:cs.* AND submittedDate:[{lo} TO {hi}]", "start": 0, "max_results": 2000,
        "sortBy": "submittedDate", "sortOrder": "ascending"})


def arxiv_day(day):
    """Every entry with a computer-science category submitted from day 00:00 to the next day 00:00 (both ends included); refetched until the
    number of entries equals totalResults, which arXiv's API sometimes misses on the first try."""
    url = arxiv_query(day.strftime("%Y%m%d0000"), (day + dt.timedelta(days=1)).strftime("%Y%m%d0000"))

    def fetch():
        for attempt in range(6):
            body = get(url, pause=3.0)
            total, entries = parse_feed(body)
            if total < 2000 and len(entries) == total:
                return body
            stats["arxiv_short_pages"] += 1
            time.sleep(10 * (attempt + 1))
        raise RuntimeError(f"arXiv returned an incomplete page for {day} after 6 tries")

    return parse_feed(stored(RAW / "arxiv" / f"{day}.xml.gz", fetch))


def arxiv_month_total(year, month):
    """totalResults for a whole month, as a check on the sum of the days."""
    nxt = dt.date(year + month // 12, month % 12 + 1, 1)
    url = arxiv_query(f"{year}{month:02d}010000", nxt.strftime("%Y%m%d0000")).replace("max_results=2000", "max_results=1")
    return parse_feed(stored(RAW / "arxiv" / f"total-{year}-{month:02d}.xml.gz", lambda: get(url, pause=3.0)))[0]


def fetch_papers():
    papers, seen = {}, Counter()
    day = FIRST - dt.timedelta(days=1)  # one day either side in case the API's dates were not UTC; <published> decides
    while day <= LAST + dt.timedelta(days=1):
        total, entries = arxiv_day(day)
        for e in entries:
            seen[e["id"]] += 1
            if FIRST <= dt.date.fromisoformat(e["published"][:10]) <= LAST:
                papers.setdefault(e["id"], e)
        stats["arxiv_days"] += 1
        if stats["arxiv_days"] % 10 == 0:
            log(f"arXiv: {day}, {len(papers)} papers so far, {stats['bytes'] / 1e6:.1f} MB received")
        day += dt.timedelta(days=1)
    by_month = Counter(p["published"][:7] for p in papers.values())
    months = {f"2020-{m:02d}": {"sum_of_days": by_month[f"2020-{m:02d}"], "month_total": arxiv_month_total(2020, m)} for m in range(1, 6)}
    return papers, months, sum(n > 1 for n in seen.values())


# OpenAlex ------------------------------------------------------------------------------------------------------------------------------------

def openalex(flt, select):
    url = OPENALEX + urllib.parse.urlencode({"filter": flt, "per-page": 200, "select": select})
    res = json.loads(stored(named("openalex", url), lambda: get(url, pause=0.2)))
    assert res["meta"]["count"] == len(res["results"]) <= 200, flt[:80]
    return res["results"]


def fetch_arxiv_records(ids, papers):
    """arXiv id -> OpenAlex records found through its arXiv DOI, matched by DOI, title or locations; and every record seen."""
    works, via = {}, defaultdict(set)
    unresolved = set()
    for chunk in chunks(ids, 50):
        inside = set(chunk)
        own = {papers[i]["doi"]: i for i in chunk if papers[i]["doi"]}
        titles = defaultdict(list)
        for i in chunk:
            titles[norm(papers[i]["title"])].append(i)
        for w in openalex("doi:" + "|".join(f"10.48550/arxiv.{i}" for i in chunk), SELECT):
            works[w["id"]] = w
            d = bare(w["doi"])
            if d.startswith("10.48550/arxiv.") and d[15:] in inside:
                via[d[15:]].add(w["id"])
            elif d in own:
                via[own[d]].add(w["id"])
            elif len(titles.get(norm(w["title"]), [])) == 1:
                via[titles[norm(w["title"])][0]].add(w["id"])
                stats["matched_by_title"] += 1
            else:
                unresolved.add(w["id"])
    log(f"OpenAlex: {len(works)} records found by arXiv DOI; {stats['matched_by_title']} matched by title, {len(unresolved)} left for their locations")
    wanted = set(ids)
    for chunk in chunks(sorted(unresolved), 50):
        for w in openalex("openalex:" + "|".join(x.rsplit("/", 1)[1] for x in chunk), "id,locations"):
            found = set()
            for loc in w["locations"] or []:
                for u in (loc.get("landing_page_url"), loc.get("pdf_url")):
                    found |= set(ARXIV_ID.findall(u or ""))
            for i in found & wanted:
                via[i].add(w["id"])
                stats["matched_by_locations"] += 1
    return works, via


def merged_already(i, works, via):
    """OpenAlex has merged this paper's arXiv record into a published record (its DOI is not an arXiv DOI)."""
    return any(bare(works[w]["doi"]) and not bare(works[w]["doi"]).startswith("10.48550/arxiv.") for w in via.get(i, ()))


# Semantic Scholar ----------------------------------------------------------------------------------------------------------------------------

def fetch_s2(ids):
    """arXiv id -> (published DOI or None, Semantic Scholar's citation count) for the ids it reaches within S2_SECONDS of refusals."""
    out = {}
    url = "https://api.semanticscholar.org/graph/v1/paper/batch?fields=externalIds,citationCount"
    started = time.monotonic()
    for k, chunk in enumerate(chunks(ids, 100)):
        body = json.dumps({"ids": [f"arXiv:{i}" for i in chunk]})
        path = named("s2", url + body)
        while not path.exists() and time.monotonic() - started < S2_SECONDS:
            try:
                stored(path, lambda: get(url, data=body.encode(), headers={"Content-Type": "application/json"}, pause=S2_PAUSE, tries=1))
            except (urllib.error.HTTPError, OSError, http.client.HTTPException):
                stats["s2_refused"] += 1
                time.sleep(S2_WAIT)
        if not path.exists():
            stats["s2_ids_not_reached"] += len(chunk)
            continue
        res = json.loads(gzip.decompress(path.read_bytes()))
        assert len(res) == len(chunk)
        for i, r in zip(chunk, res):
            if r is not None:
                doi = (r.get("externalIds") or {}).get("DOI")
                doi = doi.lower() if doi and not doi.lower().startswith("10.48550/") else None
                out[i] = (doi, r.get("citationCount"))
        if k % 10 == 9:
            log(f"Semantic Scholar: {(k + 1) * 100} of {len(ids)} ids, {stats['s2_refused']} refusals so far")
    return out


# Published records -------------------------------------------------------------------------------------------------------------------------

def fetch_published(ids, papers, published, works, via):
    """arXiv id -> OpenAlex records found through its published DOI that are not already its arXiv record, if the titles agree."""
    need = defaultdict(list)
    for i in ids:
        doi = published.get(i)
        if doi and not any(bare(works[w]["doi"]) == doi for w in via.get(i, ())):
            need[doi].append(i)
    usable = sorted(d for d in need if not re.search(r"[|,\s]", d))  # characters OpenAlex's filter syntax cannot carry
    stats["published_dois_unusable"] = len(need) - len(usable)
    extra = defaultdict(set)
    for chunk in chunks(usable, 50):
        for w in openalex("doi:" + "|".join(chunk), SELECT):
            works.setdefault(w["id"], w)
            for i in need.get(bare(w["doi"]), []):
                if w["id"] in via.get(i, ()):
                    continue
                mine, theirs = words(papers[i]["title"]), words(w["title"])
                if len(mine & theirs) >= max(2, min(len(mine), len(theirs)) / 2):  # OpenAlex sometimes keeps only a short title ("Inf-VAE")
                    extra[i].add(w["id"])
                else:
                    stats["published_rejected_by_title"] += 1
    return extra


def per_year(works, ids):
    by = Counter()
    for w in ids:
        for c in works[w]["counts_by_year"]:
            by[c["year"]] += c["cited_by_count"]
    return {str(y): by[y] for y in YEARS}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    papers, months, repeated = fetch_papers()
    cs = sorted(i for i, p in papers.items() if p["primary"].startswith("cs."))
    log(f"arXiv: {len(papers)} papers in the window, {len(cs)} with a cs.* primary category, {sum(1 for i in cs if papers[i]['doi'])} with a DOI")
    works, via = fetch_arxiv_records(cs, papers)
    ask = [i for i in cs if not papers[i]["doi"] and not merged_already(i, works, via)]
    log(f"Semantic Scholar: {len(ask)} papers whose OpenAlex record is not merged and who gave no DOI")
    s2 = fetch_s2(ask)
    published = {**{i: v[0] for i, v in s2.items() if v[0]}, **{i: papers[i]["doi"] for i in cs if papers[i]["doi"]}}
    extra = fetch_published(cs, papers, published, works, via)

    owners = defaultdict(set)  # an OpenAlex record claimed by two papers cannot attribute its citations; both are flagged
    for i in cs:
        for w in via.get(i, set()) | extra.get(i, set()):
            owners[w].add(i)
    shared = {i for o in owners.values() if len(o) > 1 for i in o}

    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / "papers.jsonl", "w") as f:
        for i in cs:
            f.write(json.dumps({k: papers[i][k] for k in ("id", "published", "primary", "categories", "title", "abstract", "doi")}) + "\n")
    with open(DATA / "citations.jsonl", "w") as f:
        for i in cs:
            arx, pub = sorted(via.get(i, ())), sorted(extra.get(i, ()))
            doi, n = s2.get(i, (None, None))
            f.write(json.dumps({"id": i, "found": bool(arx or pub), "shared_record": i in shared, "openalex_arxiv": arx,
                                "openalex_published": pub, "by_year": per_year(works, arx + pub), "by_year_arxiv_record": per_year(works, arx),
                                "published_doi": published.get(i), "published_doi_from": "arxiv" if papers[i]["doi"] else ("s2" if doi else None),
                                "s2_asked": i in set(ask), "s2_citations": n}) + "\n")

    raw = sorted(p for p in RAW.rglob("*.gz"))
    digest = hashlib.sha256("".join(f"{p.relative_to(DATA)} {sha256(p)}\n" for p in raw).encode()).hexdigest()
    found = [i for i in cs if via.get(i) or extra.get(i)]
    manifest = {
        "started": started, "finished": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "window": [str(FIRST), str(LAST)], "citing_years": [YEARS[0], YEARS[-1]],
        "requests_this_run": stats["requests"], "bytes_received_this_run": stats["bytes"], "retries_this_run": stats["retries"],
        "arxiv_short_pages_this_run": stats["arxiv_short_pages"],
        "arxiv": {"days": stats["arxiv_days"], "papers_in_window": len(papers), "primary_cs": len(cs), "ids_in_two_day_queries": repeated,
                  "with_published_doi": sum(1 for i in cs if papers[i]["doi"]), "months": months,
                  "primary": Counter(papers[i]["primary"] for i in cs).most_common()},
        "openalex": {"found": len(found), "found_by_arxiv_doi": sum(1 for i in cs if via.get(i)), "matched_by_title": stats["matched_by_title"],
                     "matched_by_locations": stats["matched_by_locations"], "with_separate_published_record": len(extra),
                     "only_through_published_doi": sum(1 for i in extra if not via.get(i)), "papers_sharing_a_record": len(shared),
                     "published_dois_unusable": stats["published_dois_unusable"],
                     "published_rejected_by_title": stats["published_rejected_by_title"]},
        "semantic_scholar": {"asked": len(ask), "reached": len(ask) - stats["s2_ids_not_reached"], "known": len(s2),
                             "with_published_doi": sum(1 for v in s2.values() if v[0]), "refusals_this_run": stats["s2_refused"]},
        "files": {"papers.jsonl": sha256(DATA / "papers.jsonl"), "citations.jsonl": sha256(DATA / "citations.jsonl"),
                  "raw": {"files": len(raw), "bytes": sum(p.stat().st_size for p in raw), "sha256_of_list": digest}},
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    log(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    sys.exit(main())
