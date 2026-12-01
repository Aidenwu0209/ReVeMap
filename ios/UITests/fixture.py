"""Loopback receiver containing only synthetic history records for the simulator smoke test."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json


class Receiver(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/sessions":
            payload = {
                "current": None,
                "sessions": [
                    {"id": "scan_20261201_120000_aa", "mode": "ipad", "status": "completed",
                     "frames": 12, "points": 240, "display_name": "Gallery Room"},
                    {"id": "scan_20261201_120100_bb", "mode": "ipad", "status": "captured",
                     "frames": 8, "points": 160, "display_name": "Workshop Room"},
                ],
            }
        elif self.path == "/api/models":
            payload = {"models": []}
        else:
            self.send_error(404)
            return
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8765), Receiver) as server:
        server.serve_forever()
