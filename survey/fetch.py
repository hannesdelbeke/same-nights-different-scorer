#!/usr/bin/env python3
"""Draw a random list of recent open access papers and pull out their passages about scoring. python fetch.py [how many, default 165]
Writes drawn.csv (the first N papers in reading order; new papers in the database change the draw). sample.csv holds the papers as drawn and read on 2026-12-27. passages.txt holds quotes for reading and isn't published."""
import csv, html, json, random, re, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = int(sys.argv[1]) if len(sys.argv) > 1 else 165
Q = ('OPEN_ACCESS:y AND SRC:MED AND ABSTRACT:polysomnography AND (ABSTRACT:compared OR ABSTRACT:versus OR ABSTRACT:controls OR ABSTRACT:placebo OR ABSTRACT:crossover) '
     'AND PUB_TYPE:"Journal Article" NOT PUB_TYPE:review AND FIRST_PDATE:[2024-01-01 TO 2026-12-26]')
WORD = re.compile(r"\b(scorers?|scored|scoring|raters?|technicians?|technologists?|AASM|Rechtschaffen|blind(ed)?|inter-?(scorer|rater))\b", re.I)


def get(u):
    for wait in (2, 5, None):
        try:
            return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python"}), timeout=20).read().decode()
        except Exception as e:
            if wait is None:
                return ""
            time.sleep(wait)


def papers():
    out, cur = [], "*"
    while True:
        j = json.loads(get("https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode({"query": Q, "format": "json", "pageSize": 1000, "cursorMark": cur})))
        out += [(r["pmcid"], r.get("doi", ""), r.get("pubYear", ""), r["title"]) for r in j["resultList"]["result"] if r.get("pmcid")]
        if j.get("nextCursorMark", cur) == cur or not j["resultList"]["result"]:
            return sorted(set(out))
        cur = j["nextCursorMark"]


def passages(p):
    x = get(f"https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_xml/{p[0]}/unicode"); out, ab = [], []
    for sec, t in re.findall(r'<infon key="section_type">(\w+)</infon>.*?<text>(.*?)</text>', x, re.S):
        t = re.sub(r"\s+", " ", html.unescape(t))
        if sec == "ABSTRACT":
            ab.append(t)
        elif sec not in ("REF", "TITLE", "COMP_INT", "AUTH_CONT"):
            s = re.split(r"(?<=[.;]) (?=[A-Z])", t); keep = [i for i, y in enumerate(s) if WORD.search(y)]
            if keep and sec in ("METHODS", "SUPPL", "RESULTS", "DISCUSS", "TABLE", "FIG"):
                out += [f"{sec[0]}: {s[i][:260]}" for i in keep if sec == "METHODS" or re.search(r"scorer|rater|technician|technologist|inter-", s[i], re.I)]
    return ["A: " + " ".join(ab)[:330]] + out if x else []


if __name__ == "__main__":
    P = papers(); random.Random(20261227).shuffle(P)
    with open(HERE / "drawn.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["order", "pmcid", "doi", "year", "title"]); w.writerows([i + 1, *p] for i, p in enumerate(P[:N]))
    with ThreadPoolExecutor(3) as ex:
        T = list(ex.map(passages, P[:N]))
    with open(HERE / "passages.txt", "w") as f:
        for i, (p, t) in enumerate(zip(P, T)):
            f.write(f"\n## {i+1} {p[0]} {p[3][:160]}\n" + "\n".join(t[:14]) + "\n")
    print(len(P), "papers match,", sum(bool(t) for t in T), "of", N, "readable")
