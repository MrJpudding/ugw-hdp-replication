import json
import urllib.request

ENDPOINTS = [
    ("Zenodo_Defectors_7708984", "https://zenodo.org/api/records/7708984"),
    ("GitHub_InconsistentLabels_root", "https://api.github.com/repos/sticeran/InconsistentLabels/contents"),
    ("GitHub_InconsistentLabels_data", "https://api.github.com/repos/sticeran/InconsistentLabels/contents/data"),
    ("GitHub_InconsistentLabels_datasets", "https://api.github.com/repos/sticeran/InconsistentLabels/contents/datasets"),
    ("GitHub_MATTER_root", "https://api.github.com/repos/liu906/MATTER/contents"),
    ("Zenodo_UnifiedBug_Search", "https://zenodo.org/api/records?q=Unified+Bug+Dataset+Ferenc&size=3"),
    ("Zenodo_BugHunter_Search", "https://zenodo.org/api/records?q=BugHunter+Dataset+Ferenc&size=2"),
]

for name, url in ENDPOINTS:
    print(f"\n=== {name} ===")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "PhD-Thesis-Metadata-Audit"})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode("utf-8"))
        if isinstance(data, dict) and "files" in data:
            title = data.get("metadata", {}).get("title", "")
            print(f"Title: {title}")
            total = 0
            for f in data["files"]:
                sz = f.get("size", 0)
                total += sz
                print(f"  FILE: {f['key']} ({sz/1e6:.2f} MB) -> {f['links'].get('self', '')}")
            print(f"  TOTAL: {total/1e6:.2f} MB")
        elif isinstance(data, list):
            for item in data[:30]:
                print(f"  [{item.get('type')}] {item.get('name')} ({item.get('size', 0)/1e3:.1f} KB)")
        elif isinstance(data, dict) and "hits" in data:
            for h in data["hits"]["hits"]:
                print(f"  RECORD id={h['id']} title={h.get('metadata', {}).get('title', '')[:90]}")
                for f in h.get("files", [])[:8]:
                    print(f"    FILE: {f['key']} ({f.get('size', 0)/1e6:.2f} MB)")
    except Exception as e:
        print(f"  ERROR: {e}")
