import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from benchmark_server import measure

class BenchmarkStreamTests(unittest.TestCase):
    def run_stream(self, include_usage):
        chunks = [
            {"choices": [{"delta": {"content": "hello"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]
        if include_usage:
            chunks.append({"choices": [], "usage": {
                "prompt_tokens": 8, "completion_tokens": 3,
                "prompt_tokens_details": {"cached_tokens": 0},
            }})
        body = b"".join(b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks) + b"data: [DONE]\n\n"
        received = []
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *args):
                pass
            def do_POST(self):
                received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        server = HTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=lambda: server.serve_forever(poll_interval=.01))
        worker.start()
        try:
            result = measure(f"http://127.0.0.1:{server.server_port}/v1/chat/completions", "fixture", 42, "fixture-session", 2)
            self.assertEqual(received[0]["seed"], 42)
            self.assertEqual(received[0]["thinking"], {"type": "disabled"})
            return result
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())

    def test_complete_stream_reports_server_counts(self):
        result = self.run_stream(True)
        self.assertEqual(result["completion_tokens"], 3)
        self.assertEqual(result["prompt_tokens"], 8)
        self.assertEqual(result["cached_tokens"], 0)
        self.assertGreater(result["decode_tokens_per_second"], 0)
        self.assertGreater(result["elapsed_ms"], result["ttft_ms"])

    def test_missing_usage_cannot_be_reported_as_a_benchmark(self):
        with self.assertRaisesRegex(RuntimeError, "incomplete stream"):
            self.run_stream(False)

if __name__ == "__main__":
    unittest.main()
