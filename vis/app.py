from __future__ import annotations

import argparse
import json
import mimetypes
import sys
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from vis.config import STATIC_DIR
    from vis.data_loader import build_dataset, write_dataset_copy
else:
    from .config import STATIC_DIR
    from .data_loader import build_dataset, write_dataset_copy


class VisRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, dataset: dict, static_dir: Path, **kwargs) -> None:
        self.dataset = dataset
        self.static_dir = static_dir
        super().__init__(*args, directory=str(static_dir), **kwargs)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/dataset":
            payload = json.dumps(self.dataset, ensure_ascii=False).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if parsed.path == "/":
            self.path = "/index.html"
        else:
            self.path = parsed.path
        return super().do_GET()

    def guess_type(self, path: str) -> str:
        if path.endswith(".js"):
            return "application/javascript; charset=utf-8"
        guessed, _ = mimetypes.guess_type(path)
        return guessed or "application/octet-stream"


def run_server(host: str, port: int, build_only: bool) -> None:
    dataset = build_dataset()
    dataset_path = write_dataset_copy(dataset)
    print(f"Dataset written to {dataset_path}")

    if build_only:
        return

    handler = partial(VisRequestHandler, dataset=dataset, static_dir=STATIC_DIR)
    httpd = ThreadingHTTPServer((host, port), handler)
    print(f"Serving HRPO vis at http://{host}:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        httpd.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the HRPO linked-view visualization server.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind the local HTTP server.")
    parser.add_argument("--port", default=8765, type=int, help="Port to bind the local HTTP server.")
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Only build the dataset JSON and exit without starting the server.",
    )
    args = parser.parse_args()
    run_server(args.host, args.port, args.build_only)


if __name__ == "__main__":
    main()
