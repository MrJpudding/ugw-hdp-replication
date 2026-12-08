import fitz, json, urllib.request
from pathlib import Path

pdf_path = Path(r"e:\Antigravity_Project\PhD_Thesis\literature\external_hdp_papers\pdfs\EXT15_arXiv2026_CausalitySoftwareAnalytics.pdf")
req = urllib.request.Request("https://arxiv.org/pdf/2602.16091v1.pdf", headers={"User-Agent": "Mozilla/5.0"})
data = urllib.request.urlopen(req, timeout=30).read()
if data[:4] == b"%PDF":
    pdf_path.write_bytes(data)
    doc = fitz.open(pdf_path)
    txt = "\n".join([f"\n--- PAGE {i} ---\n" + p.get_text("text") for i, p in enumerate(doc, 1)])
    out = Path(r"e:\Antigravity_Project\PhD_Thesis\literature\external_hdp_papers\texts\EXT15_arXiv2026_CausalitySoftwareAnalytics.txt")
    out.write_text(txt.replace("\x00", ""), encoding="utf-8")
    print(f"Downloaded EXT15: {len(doc)} pages, {len(txt)} chars")
    print(txt[:2500])

for doi in ["10.1109/qrs.2019.00015", "10.1016/j.infsof.2022.106892", "10.1145/3742474"]:
    url = f"https://api.openalex.org/works/https://doi.org/{doi}"
    w = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "PhD_Thesis/1.0"}), timeout=20).read().decode())
    inv = w.get("abstract_inverted_index") or {}
    words = sorted([(pos, word) for word, poss in inv.items() for pos in poss])
    abst = " ".join(word for _, word in words)
    print(f"\n=== {doi} ({w.get('publication_year')}) {w.get('title')} ===")
    print("Authors:", [a["author"]["display_name"] for a in (w.get("authorships") or [])])
    print("Abstract:", abst[:900])
