#!/usr/bin/env python3
# +============================================================+
# |                    University of Ottawa                    |
# | MIA5100 - Foundations and Applications of Machine Learning |
# +------------------------------------------------------------+
# |                        Team Members                        |
# +------------------------------------------------------------+
# | Guilherme Soares Jardim                                    |
# | Gustavo De Faro Orlando                                    |
# | Julio Cesar Pescuite Goncalves Batista                     |
# | Kulbir Singh                                               |
# | Suyash Sinha                                               |
# +============================================================+

"""
Local web app: click a point on a map of Canada and see the wildfire-ignition forecast
for the cells around it, for one day, the next 7 days or a typical month. HTTP layer only; the
prediction logic lives in webapp/api.py.

Usage (run from the project root, after `python -m modeling train` and `score-grid`):
    python -m webapp.server            # then open http://127.0.0.1:8000
    python -m webapp.server --port 8080
    python -m webapp.server --next-7-days-model ""     # daily model only
"""

import argparse
import json
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from modeling.config import MODEL_PATH, NEXT_7_DAYS_MODEL_PATH
from webapp.api import WildfireAPI

INDEX_HTML = Path(__file__).with_name("static") / "index.html"


class Handler(BaseHTTPRequestHandler):
    """Serves the map page and the /api/info and /api/predict JSON endpoints."""

    api = None              # WildfireAPI instance, set in main()

    def _send(self, status, body, content_type="application/json"):
        """Write a response.

        Args:
            status: HTTP status code.
            body: bytes, or a JSON-serialisable object.
            content_type: Content-Type header value.
        """
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            # the browser cancelled the request (a newer click replaced it): nobody to answer
            self.close_connection = True

    def do_GET(self):
        """Route GET requests: / (page), /api/info and
        /api/predict?lat&lon&radius_km&date=YYYY-MM-DD[&days=1|7]  or  ...&month=1-12."""
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            return self._send(200, INDEX_HTML.read_bytes(), "text/html; charset=utf-8")
        if url.path == "/api/info":
            return self._send(200, self.api.info())
        if url.path == "/api/predict":
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                return self._send(200, self.api.predict(q["lat"], q["lon"],
                                                        q.get("radius_km", 25),
                                                        date=q.get("date"), month=q.get("month"),
                                                        days=q.get("days", 1)))
            except (KeyError, ValueError, FileNotFoundError) as e:
                msg = f"Missing parameter {e}" if isinstance(e, KeyError) else str(e)
                return self._send(400, {"error": msg})
            except Exception as e:
                traceback.print_exc()
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        self._send(404, {"error": "not found"})


def main():
    """Parse --host/--port/--model, load the API and serve until Ctrl+C."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default=MODEL_PATH, help="daily model")
    ap.add_argument("--next-7-days-model", default=NEXT_7_DAYS_MODEL_PATH,
                    help="7-day model (the option is hidden if the file is missing)")
    args = ap.parse_args()

    print("Loading models, fire history and fuel grid ...")
    Handler.api = WildfireAPI(args.model, args.next_7_days_model)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Wildfire map running at http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
