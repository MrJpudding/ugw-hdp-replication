"""
Finish downloading defectors.zip (2223.30 MB) by reusing already-completed part0 & part3
and fetching the remaining middle byte range [555825843, 1667477528] in resilient 64 MB
micro-chunks (4 parallel curl streams) so Zenodo never drops long TCP connections.
Verifies exact official Zenodo MD5 checksum upon reassembly.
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
PART_DIR = RAW_DIR / "_parts"
MICRO_DIR = PART_DIR / "defectors_mid"
MICRO_DIR.mkdir(parents=True, exist_ok=True)


def fetch_defectors_info():
    req = urllib.request.Request("https://zenodo.org/api/records/7708984", headers={"User-Agent": "PhD-Thesis-Loop02"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    for f in data["files"]:
        if f["key"] == "defectors.zip":
            return f["links"]["self"], int(f["size"]), f["checksum"].split(":", 1)[1]
    raise FileNotFoundError("defectors.zip not found")


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_micro(url: str, idx: int, start: int, end: int) -> Path:
    dest = MICRO_DIR / f"mid_{idx:02d}.bin"
    expected = end - start + 1
    for attempt in range(1, 8):
        if dest.exists() and dest.stat().st_size == expected:
            return dest
        cmd = [
            "curl.exe",
            "-L",
            "--fail",
            "--silent",
            "--show-error",
            "--connect-timeout",
            "30",
            "--max-time",
            "240",
            "-r",
            f"{start}-{end}",
            "-o",
            str(dest),
            url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and dest.exists() and dest.stat().st_size == expected:
            return dest
        dest.unlink(missing_ok=True)
        time.sleep(2)
    raise RuntimeError(f"micro chunk {idx} ({start}-{end}) failed after 7 attempts")


def main():
    url, total_size, expected_md5 = fetch_defectors_info()
    dest = RAW_DIR / "defectors.zip"
    if dest.exists() and dest.stat().st_size == total_size and md5_file(dest) == expected_md5:
        print("defectors.zip ALREADY COMPLETE & MD5 VERIFIED!")
        return

    chunk_sz = (total_size + 3) // 4
    p0 = PART_DIR / "defectors.part0"
    p3 = PART_DIR / "defectors.part3"
    p0_exp = chunk_sz
    p3_start = 3 * chunk_sz
    p3_exp = total_size - p3_start
    assert p0.exists() and p0.stat().st_size == p0_exp, f"part0 size mismatch: {p0.stat().st_size} vs {p0_exp}"
    assert p3.exists() and p3.stat().st_size == p3_exp, f"part3 size mismatch: {p3.stat().st_size} vs {p3_exp}"

    mid_start = chunk_sz
    mid_end = p3_start - 1
    micro_sz = 64 * 1024 * 1024  # 64 MB chunks (~40s each, immune to Zenodo socket resets)
    jobs = []
    idx = 0
    cur = mid_start
    while cur <= mid_end:
        en = min(mid_end, cur + micro_sz - 1)
        jobs.append((idx, cur, en))
        cur = en + 1
        idx += 1

    t0 = time.time()
    print(f"[defectors] Reusing part0 + part3 (1111.6 MB). Fetching {len(jobs)} x 64MB micro-chunks (1111.7 MB) with 4 streams...", flush=True)
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(download_micro, url, i, st, en): i for i, st, en in jobs}
        for fut in as_completed(futs):
            i = futs[fut]
            fut.result()
            done_cnt += 1
            dt = time.time() - t0
            print(f"  [defectors] micro {i:02d} done ({done_cnt}/{len(jobs)}) @ {dt:.1f}s", flush=True)

    print("[defectors] Reassembling defectors.zip...", flush=True)
    with dest.open("wb") as out:
        for src_p in [p0] + [MICRO_DIR / f"mid_{i:02d}.bin" for i, _, _ in jobs] + [p3]:
            with src_p.open("rb") as inp:
                while True:
                    buf = inp.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)

    got_sz = dest.stat().st_size
    got_md5 = md5_file(dest)
    dt = time.time() - t0
    print(f"[defectors] COMPLETE size={got_sz} (expected={total_size}) md5_ok={got_md5 == expected_md5} ({got_md5[:12]}) in {dt:.1f}s", flush=True)
    assert got_sz == total_size and got_md5 == expected_md5, f"Verification failed: sz={got_sz}/{total_size}, md5={got_md5}/{expected_md5}"

    # Clean up partial chunks after MD5 verification
    for f in MICRO_DIR.glob("*.bin"):
        f.unlink(missing_ok=True)
    for f in PART_DIR.glob("defectors.part*"):
        f.unlink(missing_ok=True)
    print("[defectors] Cleaned temporary chunks. READY FOR AST EXTRACTION!", flush=True)


if __name__ == "__main__":
    main()
