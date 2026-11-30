"""HTTP behaviour and security controls of the local server."""
import contextlib
import io
import json
import socket
import threading
import time
import unittest
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory

from app import catalog
from app import server as server_module
from app.assistant import Assistant
from app.config import ROOT, load_brand
from app.knowledge import load_policy
from app.server import AppServer, RateLimiter, encode_json, first_clause, render

BRAND = load_brand()


class ServerCase(unittest.TestCase):
    rate_limit = 1000

    def setUp(self):
        self.logs = io.StringIO()
        redirect = contextlib.redirect_stderr(self.logs)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)
        self.server = AppServer(0, Assistant(load_policy(), BRAND["name"]), BRAND, rate_limit=self.rate_limit)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, body=None, headers=None):
        connection = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def post(self, path, payload, headers=None):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        merged = {"Content-Type": "application/json", **(headers or {})}
        status, _, raw = self.request("POST", path, body, merged)
        return status, json.loads(raw)


class PageTests(ServerCase):
    def test_pages_render_with_security_headers(self):
        for path in ("/", "/playbook"):
            status, headers, body = self.request("GET", path)
            self.assertEqual(status, 200, path)
            self.assertIn("default-src 'self'", headers["Content-Security-Policy"])
            self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
            self.assertEqual(headers["X-Frame-Options"], "DENY")
            self.assertNotIn(b"{{", body)
            self.assertIn(BRAND["name"].encode(), body)
            self.assertIn(b"Rizwana Zahoor", body)

    def test_server_header_hides_python_version(self):
        _, headers, _ = self.request("GET", "/")
        self.assertEqual(headers["Server"], "LocalPolicyAssistant")

    def test_assets(self):
        for path in ("/assets/app.css", "/assets/app.js", "/assets/brand/mark.svg", "/favicon.ico"):
            self.assertEqual(self.request("GET", path)[0], 200, path)

    def test_head_has_no_body(self):
        status, _, body = self.request("HEAD", "/")
        self.assertEqual((status, body), (200, b""))

    def test_only_listed_files_are_served(self):
        for path in (
            "/assets/../../run.py", "/assets/%2e%2e/%2e%2e/run.py", "/../.env", "/.env",
            "/app/config.py", "/data/policy.json", "/assets/", "/assets/brand/../../index.html",
        ):
            self.assertEqual(self.request("GET", path)[0], 404, path)

    def test_foreign_host_is_refused(self):
        status, _, _ = self.request("GET", "/", headers={"Host": "evil.example"})
        self.assertEqual(status, 403)

    def test_unsupported_method(self):
        status, headers, _ = self.request("DELETE", "/")
        self.assertEqual(status, 501)
        self.assertIn("Content-Security-Policy", headers)

    def test_health_exposes_no_secret(self):
        status, _, body = self.request("GET", "/api/health")
        data = json.loads(body)
        self.assertEqual((status, data["ai_available"], data["model"]), (200, False, None))
        self.assertNotIn(b"key", body.lower())

    def test_overview(self):
        items = json.loads(self.request("GET", "/api/overview")[2])["items"]
        self.assertEqual(len(items), 11)
        bereavement = next(i for i in items if i["name"] == "Bereavement leave")
        self.assertIn("3 working days", bereavement["headline"])


class ApiTests(ServerCase):
    def test_ask(self):
        status, data = self.post("/api/ask", {"question": "How long is maternity leave?"})
        self.assertEqual((status, data["status"]), (200, "answered"))
        self.assertIn("60 calendar days", data["text"])

    def test_same_origin_is_allowed(self):
        status, _ = self.post(
            "/api/ask", {"question": "sick leave"},
            {"Origin": f"http://127.0.0.1:{self.port}", "Sec-Fetch-Site": "same-origin"},
        )
        self.assertEqual(status, 200)

    def test_cross_site_is_refused(self):
        for headers in ({"Origin": "https://evil.example"}, {"Origin": "null"}, {"Sec-Fetch-Site": "cross-site"}):
            self.assertEqual(self.post("/api/ask", {"question": "sick leave"}, headers)[0], 403, headers)

    def test_form_post_is_refused(self):
        status, _ = self.post("/api/ask", b"question=x", {"Content-Type": "application/x-www-form-urlencoded"})
        self.assertEqual(status, 415)

    def test_large_body_is_refused(self):
        self.assertEqual(self.post("/api/ask", {"question": "x" * 5000})[0], 413)

    def test_bad_input(self):
        for payload in (b"{", b"[1]", b'"text"', b"\xff\xfe", b"[" * 3000):
            self.assertEqual(self.post("/api/ask", payload)[0], 400, payload[:20])
        for payload in ({}, {"question": ""}, {"question": 7}, {"question": "x" * 501}):
            self.assertEqual(self.post("/api/ask", payload)[0], 400, payload)

    def test_unknown_route(self):
        self.assertEqual(self.post("/api/admin", {})[0], 404)

    def test_notice(self):
        status, data = self.post("/api/notice", {"days": 12})
        self.assertEqual((status, data["notice_calendar_days"]), (200, 30))
        self.assertEqual(self.post("/api/notice", {"days": "many"})[0], 400)

    def test_use_ai_must_be_a_real_boolean(self):
        data = self.post("/api/ask", {"question": "How long is maternity leave?", "use_ai": "false"})[1]
        self.assertEqual(data["mode"], "policy_text")

    def test_questions_are_not_logged(self):
        self.post("/api/ask", {"question": "PRIVATE-MARKER about my sick leave"})
        self.request("GET", "/?note=PRIVATE-MARKER")
        self.assertIn("/api/ask", self.logs.getvalue())
        self.assertNotIn("PRIVATE-MARKER", self.logs.getvalue())


class NewEndpointTests(ServerCase):
    def stream(self, payload):
        status, headers, raw = self.request(
            "POST", "/api/ask/stream", json.dumps(payload).encode(), {"Content-Type": "application/json"}
        )
        return status, headers, raw

    def test_stream_reports_stages_then_the_answer(self):
        status, headers, raw = self.stream({"question": "How long is maternity leave?"})
        events = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual((status, headers["Content-Type"].split(";")[0]), (200, "application/x-ndjson"))
        self.assertIn("default-src 'self'", headers["Content-Security-Policy"])
        self.assertEqual(
            [(e["name"], e["state"]) for e in events[:-1]],
            [("retrieve", "started"), ("retrieve", "done"), ("gate", "started"), ("gate", "done"),
             ("generate", "skipped"), ("validate", "started"), ("validate", "done")],
        )
        self.assertEqual(events[-1]["event"], "answer")
        for key in ("trace", "document", "failure", "ai_calls_remaining"):
            self.assertIn(key, events[-1]["answer"])

    def test_stream_rejects_bad_input_before_streaming(self):
        status, headers, raw = self.stream({"question": ""})
        self.assertEqual(status, 400)
        self.assertIn("application/json", headers["Content-Type"])
        self.assertIn("error", json.loads(raw))

    def test_stream_has_the_same_guards(self):
        self.assertEqual(self.post("/api/ask/stream", {"question": "x"}, {"Origin": "https://evil.example"})[0], 403)
        self.assertEqual(self.post("/api/ask/stream", b"x", {"Content-Type": "text/plain"})[0], 415)

    def test_knowledge(self):
        data = json.loads(self.request("GET", "/api/knowledge")[2])
        document = data["documents"][0]
        self.assertEqual((document["integrity"], document["clause_count"]), ("verified", len(data["clauses"])))
        self.assertEqual((data["retrieval"]["embeddings"], data["retrieval"]["vector_store"]), (False, False))
        self.assertFalse(data["ingestion"]["upload_supported"])

    def test_integrity_is_a_real_comparison(self):
        assistant = self.server.assistant
        with TemporaryDirectory() as folder:
            self.assertEqual(catalog.knowledge(assistant, Path(folder))["documents"][0]["integrity"], "missing")
            (Path(folder) / assistant.policy.meta["source_file"]).write_bytes(b"altered")
            self.assertEqual(catalog.knowledge(assistant, Path(folder))["documents"][0]["integrity"], "mismatch")

    def test_quality_reflects_the_files(self):
        data = json.loads(self.request("GET", "/api/quality")[2])
        saved = json.loads((ROOT / "eval" / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(data["evaluation"]["by_split"], saved["by_split"])
        self.assertEqual(len(data["evaluation"]["cases"]), len(saved["cases"]))
        self.assertEqual(data["human_evaluation"]["status"], "none")
        status = {c["name"]: c["status"] for c in data["capabilities"]}
        for name in ("Embeddings", "Vector store", "Human evaluation", "Multi-part questions"):
            self.assertEqual(status[name], "not_implemented", name)
        with TemporaryDirectory() as folder:
            self.assertEqual(catalog.quality(Path(folder))["contrast"], {"passed": 0, "total": 0})

    def test_source_pdf(self):
        status, headers, body = self.request("GET", "/source.pdf")
        self.assertEqual((status, headers["Content-Type"]), (200, "application/pdf"))
        self.assertTrue(headers["Content-Disposition"].startswith("inline"))
        self.assertEqual(body, (ROOT / "data" / "source" / "ContextIQ_leave_policy.pdf").read_bytes())


class RobustnessTests(ServerCase):
    def raw(self, data, wait=5.0):
        with socket.create_connection(("127.0.0.1", self.port), timeout=wait) as connection:
            connection.sendall(data)
            reply = b""
            while True:
                chunk = connection.recv(65536)
                if not chunk:
                    return reply
                reply += chunk

    def test_lone_surrogate_still_gets_a_reply(self):
        self.assertIn(b"?", encode_json({"text": "a\ud800b"}))
        status, data = self.post("/api/ask", {"question": "How long is maternity leave? \ud800"})
        self.assertEqual((status, data["status"]), (200, "answered"))

    def test_unparseable_request_target(self):
        host = f"Host: 127.0.0.1:{self.port}\r\n".encode()
        for line, expected in (
            (b"POST http://[/ HTTP/1.1\r\n" + host + b"Content-Length: 0\r\nContent-Type: application/json\r\n\r\n", b" 404 "),
            (b"POST http://[/ HTTP/1.1\r\n" + host + b"\r\n", b" 411 "),
            (b"GET http://[/ HTTP/1.1\r\n" + host + b"\r\n", b" 404 "),
        ):
            self.assertIn(expected, self.raw(line).split(b"\r\n")[0] + b" ")
        self.assertNotIn("Traceback", self.logs.getvalue())

    def test_trickled_body_is_cut_off(self):
        original = server_module.BODY_DEADLINE_SECONDS
        server_module.BODY_DEADLINE_SECONDS = 0.5
        self.addCleanup(setattr, server_module, "BODY_DEADLINE_SECONDS", original)
        stop = threading.Event()
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as connection:
            connection.sendall(
                f"POST /api/ask HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n"
                "Content-Type: application/json\r\nContent-Length: 400\r\n\r\n".encode()
            )

            def drip():
                while not stop.wait(0.1):
                    try:
                        connection.sendall(b" ")
                    except OSError:
                        return

            sender = threading.Thread(target=drip, daemon=True)
            started = time.monotonic()
            sender.start()
            reply = connection.recv(65536)
            stop.set()
            sender.join(1)
        self.assertIn(b" 408 ", reply.split(b"\r\n")[0])
        self.assertLess(time.monotonic() - started, 2.0)


class RateLimitTests(ServerCase):
    rate_limit = 3

    def test_requests_are_limited(self):
        statuses = [self.post("/api/ask", {"question": "sick leave"})[0] for _ in range(5)]
        self.assertEqual(statuses, [200, 200, 200, 429, 429])


class UnitTests(unittest.TestCase):
    def test_rate_limit_window_moves(self):
        now = [0.0]
        limiter = RateLimiter(1, window=60, clock=lambda: now[0])
        self.assertTrue(limiter.allow())
        self.assertFalse(limiter.allow())
        now[0] = 60.0
        self.assertTrue(limiter.allow())

    def test_template_values_are_escaped(self):
        self.assertEqual(render("<p>{{brand.name}}</p>", {"brand.name": "<script>"}), "<p>&lt;script&gt;</p>")

    def test_first_clause_keeps_bracketed_conditions(self):
        self.assertEqual(first_clause("5 days (a, b) or 3 days, full pay"), "5 days (a, b) or 3 days")

    def test_server_binds_to_this_computer_only(self):
        server = AppServer(0, Assistant(load_policy(), "x"), BRAND)
        self.addCleanup(server.server_close)
        self.assertEqual(server.server_address[0], "127.0.0.1")


if __name__ == "__main__":
    unittest.main()
