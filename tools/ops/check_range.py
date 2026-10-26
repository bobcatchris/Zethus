"""HTTP Range check for the gateway's media routes (Z-005).

The frontend timeline scrubs a ``<video>``; browsers only seek inside a file that answers
``Range:`` requests with ``206 Partial Content``. This checks both routes that serve media:

* ``/outputs/...``                      (StaticFiles mount)
* ``/api/v1/outputs/file/<name>``       (gallery route, FileResponse)

    python tools/ops/check_range.py                         # in-process against app.main (no server, no GPU)
    python tools/ops/check_range.py --base http://127.0.0.1:31100 --file <name-in-outputs/videos>

Exit code 0 only when every case passes.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUTS_VIDEOS = ROOT / "outputs" / "videos"
MEDIA = (".mp4", ".mov", ".webm", ".mkv")


def newest_media() -> Path | None:
    files = [p for p in OUTPUTS_VIDEOS.iterdir() if p.is_file() and p.suffix.lower() in MEDIA] \
        if OUTPUTS_VIDEOS.is_dir() else []
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def check_route(client, label: str, url: str, disk: Path) -> list:
    data = disk.read_bytes()
    size = len(data)
    results = []

    def case(name, ok, detail=""):
        results.append((f"{label} {name}", bool(ok), detail))

    full = client.get(url)
    case("no Range -> 200 + Accept-Ranges", full.status_code == 200 and full.headers.get("accept-ranges") == "bytes"
         and len(full.content) == size, f"status={full.status_code} accept-ranges={full.headers.get('accept-ranges')}")

    head = client.head(url)
    case("HEAD advertises Accept-Ranges + length", head.status_code == 200 and head.headers.get("accept-ranges") == "bytes"
         and int(head.headers.get("content-length", -1)) == size,
         f"status={head.status_code} content-length={head.headers.get('content-length')}")

    first = client.get(url, headers={"Range": "bytes=0-99"})
    case("bytes=0-99 -> 206 + Content-Range", first.status_code == 206
         and first.headers.get("content-range") == f"bytes 0-{min(99, size - 1)}/{size}"
         and first.content == data[:100], f"status={first.status_code} content-range={first.headers.get('content-range')} len={len(first.content)}")

    mid = size // 2
    opened = client.get(url, headers={"Range": f"bytes={mid}-"})
    case("bytes=N- (open ended) -> 206 to EOF", opened.status_code == 206
         and opened.headers.get("content-range") == f"bytes {mid}-{size - 1}/{size}" and opened.content == data[mid:],
         f"status={opened.status_code} content-range={opened.headers.get('content-range')} len={len(opened.content)}")

    suffix = client.get(url, headers={"Range": "bytes=-50"})
    case("bytes=-50 (suffix) -> last 50 bytes", suffix.status_code == 206
         and suffix.headers.get("content-range") == f"bytes {size - 50}-{size - 1}/{size}" and suffix.content == data[-50:],
         f"status={suffix.status_code} content-range={suffix.headers.get('content-range')}")

    window = client.get(url, headers={"Range": f"bytes={mid}-{mid + 4095}"})
    end = min(mid + 4095, size - 1)
    case("bytes=N-M mid-file window -> exact slice", window.status_code == 206 and window.content == data[mid:end + 1],
         f"status={window.status_code} len={len(window.content)}")

    # RFC 9110 spells the unsatisfied-range header `bytes */<length>`; Starlette 0.52 sends `*/<length>`.
    # Both carry the length and the 416 status is what clients act on, so either form passes; the form
    # seen is printed so a framework upgrade that changes it is visible.
    beyond = client.get(url, headers={"Range": f"bytes={size + 10}-"})
    seen = beyond.headers.get("content-range")
    case(f"start past EOF -> 416 + length ({seen})", beyond.status_code == 416 and seen in (f"bytes */{size}", f"*/{size}"),
         f"status={beyond.status_code} content-range={seen}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", help="live server base URL; default is in-process against app.main")
    parser.add_argument("--file", help="file name inside outputs/videos (default: newest media file)")
    args = parser.parse_args()

    disk = (OUTPUTS_VIDEOS / args.file) if args.file else newest_media()
    if disk is None or not disk.is_file():
        print("no media file in outputs/videos to test against")
        return 2
    print(f"target file: {disk.name} ({disk.stat().st_size} bytes)")

    if args.base:
        import httpx
        client = httpx.Client(base_url=args.base, timeout=30.0)
        mode = f"live {args.base}"
    else:
        sys.path.insert(0, str(ROOT / "backend"))
        from fastapi.testclient import TestClient
        from app.main import app
        client = TestClient(app)            # no `with`: lifespan (worker spawn) is not started
        mode = "in-process app.main"
    print(f"mode: {mode}")

    results = []
    results += check_route(client, "/outputs", f"/outputs/videos/{disk.name}", disk)
    results += check_route(client, "/api/v1/outputs/file", f"/api/v1/outputs/file/{disk.name}", disk)

    width = max(len(name) for name, _, _ in results)
    for name, ok, detail in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name.ljust(width)}  {'' if ok else detail}")
    failed = [name for name, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} cases passed")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
