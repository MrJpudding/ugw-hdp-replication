import json, urllib.request, urllib.parse, xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

OUT = Path(r"e:\Antigravity_Project\PhD_Thesis\research\loops\loop-01-deconfounded-ea-hdp\02_ideas")
OUT.mkdir(parents=True, exist_ok=True)

QUERIES = {
    "Q1_size_deconfounded_HDP": {
        "openalex": 'title_and_abstract.search:"heterogeneous defect prediction",title_and_abstract.search:residual|deconfound|confounding|orthogonal|"size-controlled"',
        "arxiv": 'all:"defect prediction" AND (all:confounding OR all:deconfound OR all:residualize OR all:"class size")',
    },
    "Q2_unbalanced_OT_HDP": {
        "openalex": 'title_and_abstract.search:"defect prediction",title_and_abstract.search:"optimal transport"|"Gromov-Wasserstein"|"unbalanced"',
        "arxiv": 'all:"defect prediction" AND (all:"optimal transport" OR all:"Gromov-Wasserstein" OR all:Wasserstein)',
    },
    "Q3_feature_graph_correlation_alignment_HDP": {
        "openalex": 'title_and_abstract.search:"heterogeneous defect prediction",title_and_abstract.search:"correlation matrix"|"feature graph"|"second-order"|"structural alignment"',
        "arxiv": 'all:"heterogeneous defect prediction" AND (all:graph OR all:correlation OR all:alignment)',
    },
    "Q4_negative_transfer_fallback_unsupervised_HDP": {
        "openalex": 'title_and_abstract.search:"defect prediction",title_and_abstract.search:"negative transfer"|"abstention"|"fallback"|"selective transfer"',
        "arxiv": 'all:"defect prediction" AND (all:"negative transfer" OR all:abstain OR all:fallback OR all:selective)',
    },
    "Q5_effort_aware_ranking_HDP_ONE": {
        "openalex": 'title_and_abstract.search:"heterogeneous defect prediction",title_and_abstract.search:"effort-aware"|"Popt"|"IFA"|"MATTER"|"ManualUp"',
        "arxiv": 'all:"effort-aware" AND all:"defect prediction"',
    },
    "Q6_dynamic_multisource_selection_HDP": {
        "openalex": 'title_and_abstract.search:"heterogeneous defect prediction",title_and_abstract.search:"dynamic selection"|"multi-source selection"|"ensemble selection"',
        "arxiv": 'all:"defect prediction" AND (all:"dynamic selection" OR all:"multi-source")',
    },
}

def q_oa(flt, n=12):
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode({"filter": flt, "sort": "cited_by_count:desc", "per-page": n})
    req = urllib.request.Request(url, headers={"User-Agent": "PhD_Thesis_NoveltyAudit/1.0"})
    data = json.loads(urllib.request.urlopen(req, timeout=25).read().decode("utf-8"))
    out = []
    for w in data.get("results", []):
        src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
        out.append({
            "title": w.get("title"),
            "year": w.get("publication_year"),
            "venue": src,
            "cited": w.get("cited_by_count"),
            "doi": w.get("doi"),
            "authors": [a["author"]["display_name"] for a in (w.get("authorships") or [])[:4]],
        })
    return out

def q_arxiv(sq, n=10):
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode({"search_query": sq, "start": 0, "max_results": n, "sortBy": "relevance"})
    req = urllib.request.Request(url, headers={"User-Agent": "PhD_Thesis_NoveltyAudit/1.0"})
    root = ET.fromstring(urllib.request.urlopen(req, timeout=25).read().decode("utf-8"))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in root.findall("a:entry", ns):
        out.append({
            "title": " ".join(e.find("a:title", ns).text.split()),
            "year": e.find("a:published", ns).text[:4],
            "url": e.find("a:id", ns).text.strip(),
            "authors": [a.find("a:name", ns).text for a in e.findall("a:author", ns)][:4],
        })
    return out

log = {"search_date": str(date.today()), "databases": ["OpenAlex", "arXiv"], "queries": {}}
for k, cfg in QUERIES.items():
    oa_res, ax_res = [], []
    try:
        oa_res = q_oa(cfg["openalex"])
    except Exception as e:
        oa_res = [{"error": str(e)}]
    try:
        ax_res = q_arxiv(cfg["arxiv"])
    except Exception as e:
        ax_res = [{"error": str(e)}]
    log["queries"][k] = {"query_openalex": cfg["openalex"], "query_arxiv": cfg["arxiv"], "openalex": oa_res, "arxiv": ax_res}
    print(f"=== {k}: OA={len(oa_res)}, arXiv={len(ax_res)} ===")
    for item in oa_res[:5]:
        if "title" in item:
            print(f"  [OA {item['year']}] ({item['cited']}) [{str(item['venue'])[:28]}] {item['title']} | {item['doi']}")
    for item in ax_res[:4]:
        if "title" in item:
            print(f"  [arXiv {item['year']}] {item['title']} | {item['url']}")

(OUT / "novelty_search_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
print("Saved novelty_search_log.json")
