"""Build the preprocessed 384px fundus cache + manifest (resumable, parallel).

    py -3.12 -m dr_pipeline.build_cache [--workers 12]
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from multiprocessing import Pool

from .data import MANIFEST, ROOT, _cache_one, discover_records, write_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    records = discover_records()
    print(f"Discovered {len(records)} labelled images", flush=True)
    started = time.perf_counter()
    failed: set[str] = set()
    errors: list[str] = []
    jobs = [(str(r.source_path), str(r.cache_path)) for r in records]
    with Pool(args.workers) as pool:
        for done, (target, error) in enumerate(pool.imap_unordered(_cache_one, jobs, chunksize=16), 1):
            if error:
                failed.add(target)
                errors.append(error)
            if done % 2000 == 0 or done == len(jobs):
                rate = done / (time.perf_counter() - started)
                print(f"  cached {done}/{len(jobs)}  ({rate:.0f} img/s)", flush=True)
    write_manifest(records, failed)
    usable = [r for r in records if str(r.cache_path) not in failed]
    summary = {
        "total_discovered": len(records),
        "usable": len(usable),
        "corrupt_or_unreadable": len(failed),
        "errors": errors[:50],
        "by_split": dict(Counter(r.split for r in usable)),
        "by_source": dict(Counter(r.source for r in usable)),
        "by_grade": {str(k): v for k, v in sorted(Counter(r.label for r in usable).items())},
        "by_split_grade": {s: {str(k): v for k, v in sorted(Counter(r.label for r in usable if r.split == s).items())}
                            for s in ("train", "val", "calib", "test")},
        "seconds": round(time.perf_counter() - started, 1),
    }
    (ROOT / "data" / "cache" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "errors"}, indent=2))
    print(f"Manifest: {MANIFEST}")


if __name__ == "__main__":
    main()
