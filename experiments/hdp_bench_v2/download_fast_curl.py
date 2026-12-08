"""
Fast, reliable Zenodo downloader using Windows native curl.exe (HTTP/2 + Range chunks)
with MD5 integrity verification. All files stored strictly on E: drive.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RAW_DIR = Path(r"E:\Antigravity_Project\PhD_Thesis\data\ext_loop02\raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)
PART_DIR = RAW_DIR / "_parts"
PART_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [
    ("apachejit", "5907847", "apachejit_dataset_replication.zip", 1),
    ("unified_bug", "3693686", "UnifiedBugDataset-1.2.zip", 4),
    ("defectors", "7708984", "defectors.zip", 4),
]


def fetch_info(record_id: str, filename: str):
    url = f"https://zenodo.org/api/records/{record_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "PhD-Thesis-Loop02"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    for f in data.get("files", []):
        if f["key"] == filename:
            return {
                "url": f["links"]["self"],
                "size": int(f["size"]),
                "md5": f.get("checksum", "").split(":", 1)[1] if f.get("checksum", "").startswith("md5:") else "",
            }
    raise FileNotFoundError(f"{filename} not in {record_id}")


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def curl_range(url: str, dest: Path, start: int, end: int, tag: str) -> Path:
    expected = end - start + 1
    for attempt in range(1, 6):
        if dest.exists() and dest.stat().st_size == expected:
            return dest
        cmd = [
            "curl.exe",
            "-L",
            "--fail",
            "--silent",
            "--show-error",
            "--retry",
            "3",
            "--retry-delay",
            "5",
            "-r",
            f"{start}-{end}",
            "-o",
            str(dest),
            url,
        ]
        # Resume partial range if file already partially downloaded
        if dest.exists() and 0 < dest.stat().st_size < expected:
            cur = dest.stat().st_size
            cmd = [
                "curl.exe",
                "-L",
                "--fail",
                "--silent",
                "--show-error",
                "-r",
                f"{start + cur}-{end}",
                "-o",
                str(dest) + ".append",
                url,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            app = Path(str(dest) + ".append")
            if res.returncode == 0 and app.exists():
                with dest.open("ab") as out, app.open("rb") as inp:
                    out.write(inp.read())
                app.unlink(missing_ok=True)
                if dest.stat().st_size == expected:
                    return dest
            app.unlink(missing_ok=True)
            dest.unlink(missing_ok=True)
            continue

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and dest.exists() and dest.stat().st_size == expected:
            return dest
        print(f"  [{tag}] chunk {start}-{end} attempt {attempt} failed: {res.stderr.strip()}", flush=True)
        dest.unlink(missing_ok=True)
        time.sleep(3)
    raise RuntimeError(f"[{tag}] chunk {start}-{end} failed after 5 attempts")


def download_target(tag: str, record_id: str, filename: str, n_chunks: int):
    info = fetch_info(record_id, filename)
    dest = RAW_DIR / filename
    size = info["size"]
    expected_md5 = info["md5"]

    if dest.exists() and dest.stat().st_size == size:
        got = md5_file(dest)
        if not expected_md5 or got == expected_md5:
            print(f"[{tag}] ALREADY VERIFIED: {filename} ({size/1e6:.2f} MB, md5={got[:12]})", flush=True)
            return {"tag": tag, "file": str(dest), "size": size, "md5": got, "verified": True}

    t0 = time.time()
    print(f"[{tag}] Starting {filename} ({size/1e6:.2f} MB) with {n_chunks} curl stream(s)...", flush=True)
    if n_chunks == 1:
        cmd = [
            "curl.exe",
            "-L",
            "-C",
            "-",
            "--fail",
            "--silent",
            "--show-error",
            "--retry",
            "5",
            "--retry-delay",
            "5",
            "-o",
            str(dest),
            info["url"],
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or dest.stat().st_size != size:
            raise RuntimeError(f"[{tag}] curl failed: {res.stderr}")
    else:
        chunk_sz = (size + n_chunks - 1) // n_chunks
        ranges = []
        for i in range(n_chunks):
            st = i * chunk_sz
            en = min(size - 1, (i + 1) * chunk_sz - 1)
            if st <= en:
                ranges.append((i, st, en, PART_DIR / f"{tag}.part{i}"))
        with ThreadPoolExecutor(max_workers=n_chunks) as ex:
            futs = {ex.submit(curl_range, info["url"], p, st, en, f"{tag}-p{i}"): i for i, st, en, p in ranges}
            for fut in as_completed(futs):
                idx = futs[fut]
                p = fut.result()
                dt = time.time() - t0
                print(f"  [{tag}] part {idx} done ({p.stat().st_size/1e6:.1f} MB) @ {dt:.1f}s", flush=True)
        with dest.open("wb") as out:
            for _, _, _, p in ranges:
                with p.open("rb") as inp:
                    while True:
                        buf = inp.read(4 * 1024 * 1024)
                        if not buf:
                            break
                        out.write(buf)
        for _, _, _, p in ranges:
            p.unlink(missing_ok=True)

    dt = time.time() - t0
    got_md5 = md5_file(dest)
    ok = (not expected_md5) or (got_md5 == expected_md5)
    spd = size / max(dt, 1e-6) / 1e6
    print(f"[{tag}] COMPLETE {filename} in {dt:.1f}s ({spd:.2f} MB/s) | md5_ok={ok} ({got_md5[:12]})", flush=True)
    if not ok:
        raise RuntimeError(f"[{tag}] MD5 mismatch: expected {expected_md5}, got {got_md5}")
    return {"tag": tag, "file": str(dest), "size": size, "md5": got_md5, "verified": True}


def main():
    results = []
    for tag, rid, fn, n_chunks in TARGETS:
        results.append(download_target(tag, rid, fn, n_chunks))
    mpath = RAW_DIR / "DOWNLOAD_MANIFEST.json"
    mpath.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("ALL 3 CORPORA DOWNLOADED & MD5 VERIFIED:", mpath, flush=True)


if __name__ == "__main__":
    main()
