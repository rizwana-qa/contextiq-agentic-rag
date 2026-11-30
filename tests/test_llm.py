"""OpenRouter client and settings, tested against a local stand-in server. No real calls."""
import json
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from app.config import ConfigError, Settings, load_settings, validate_base_url
from app.llm import ChatReply, LLMError, OpenRouterClient, ToolCall, read_usage

FAKE_KEY = "sk-or-test-not-a-real-key"


class StubServer:
    """Replies with a preset status and body, and records what it received."""

    def __init__(self, status=200, body=b"", headers=None):
        stub = self
        self.requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                stub.requests.append((self.path, dict(self.headers), self.rfile.read(length)))
                self.send_response(status)
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def completion(text="ok [S1]", finish="stop"):
    return json.dumps({"choices": [{"message": {"content": text}, "finish_reason": finish}]}).encode()


class ClientTests(unittest.TestCase):
    def stub(self, *args, **kwargs):
        server = StubServer(*args, **kwargs)
        self.addCleanup(server.close)
        return server

    def client(self, url):
        return OpenRouterClient(Settings(api_key=FAKE_KEY, base_url=url, timeout_seconds=5))

    def test_request_shape(self):
        server = self.stub(200, completion())
        self.assertEqual(self.client(server.url).complete("sys", "user"), "ok [S1]")
        path, headers, raw = server.requests[0]
        body = json.loads(raw)
        self.assertEqual(path, "/chat/completions")
        self.assertEqual(headers["Authorization"], f"Bearer {FAKE_KEY}")
        self.assertEqual(body["model"], "openai/gpt-5.4-mini")
        self.assertEqual(body["max_tokens"], 350)
        self.assertEqual(body["reasoning"], {"effort": "none"})

    def failure(self, *args, **kwargs):
        server = self.stub(*args, **kwargs)
        with self.assertRaises(LLMError) as caught:
            self.client(server.url).complete("sys", "user")
        message = str(caught.exception)
        self.assertNotIn(FAKE_KEY, message)
        return message

    def test_http_errors_are_explained_without_echoing_the_response(self):
        for status, phrase in ((401, "key was rejected"), (402, "insufficient credit"), (429, "rate limit"), (500, "HTTP 500")):
            message = self.failure(status, b'{"error":"secret detail"}')
            self.assertIn(phrase, message)
            self.assertNotIn("secret detail", message)

    def test_redirect_is_refused_and_key_is_not_forwarded(self):
        other = self.stub(200, completion())
        for status in (301, 302, 307, 308):
            self.failure(status, b"", headers={"Location": other.url + "/steal"})
        self.assertEqual(other.requests, [])

    def test_bad_payloads(self):
        for body in (b"not json", b"{}", b'{"choices":[]}', completion(""), completion("cut", "length"), b"x" * 200_001):
            self.failure(200, body)

    def test_unreachable_service(self):
        with self.assertRaises(LLMError):
            self.client("http://127.0.0.1:1").complete("sys", "user")


class RawServer:
    """Sends raw bytes, optionally slowly, to imitate a broken or dripping service."""

    def __init__(self, chunks, delay=0.0):
        self.stop = threading.Event()
        self.socket = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self.socket.getsockname()[1]}"

        def serve():
            try:
                connection, _ = self.socket.accept()
                with connection:
                    connection.recv(65536)
                    for chunk in chunks:
                        connection.sendall(chunk)
                        if self.stop.wait(delay):
                            break
            except OSError:
                pass

        threading.Thread(target=serve, daemon=True).start()

    def close(self):
        self.stop.set()
        self.socket.close()


class BrokenServiceTests(unittest.TestCase):
    def fail(self, chunks, delay=0.0, timeout=5.0):
        server = RawServer(chunks, delay)
        self.addCleanup(server.close)
        client = OpenRouterClient(Settings(api_key=FAKE_KEY, base_url=server.url, timeout_seconds=timeout))
        started = time.monotonic()
        with self.assertRaises(LLMError) as caught:
            client.complete("sys", "user")
        self.assertNotIn(FAKE_KEY, str(caught.exception))
        return caught.exception, time.monotonic() - started

    def test_dripped_body_hits_the_total_deadline(self):
        head = b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n"
        error, elapsed = self.fail([head] + [b"x"] * 60, delay=0.1, timeout=0.5)
        self.assertEqual(error.kind, "timeout")
        self.assertLess(elapsed, 2.0)

    def test_dripped_headers_hit_the_total_deadline(self):
        error, elapsed = self.fail([b"H", b"T", b"T", b"P"] * 15, delay=0.1, timeout=0.5)
        self.assertEqual(error.kind, "timeout")
        self.assertLess(elapsed, 2.0)

    def test_incomplete_and_malformed_replies(self):
        for reply in (
            b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nshort",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n50\r\nshort",
            b"not http at all\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nX: " + b"a" * 70000 + b"\r\n\r\n",
            b"",
        ):
            error, _ = self.fail([reply])
            self.assertEqual(error.kind, "model_error", reply[:40])


TOOLS = [{"type": "function", "function": {"name": "notice_planner", "parameters": {"type": "object"}}}]
CALL = {"id": "call_1", "type": "function", "function": {"name": "notice_planner", "arguments": '{"working_days": 3}'}}
USAGE = {
    "prompt_tokens": 120, "completion_tokens": 30, "cost": 0.00042,
    "completion_tokens_details": {"reasoning_tokens": 12},
}


def turn(message, finish="stop", usage=None):
    body = {"choices": [{"message": message, "finish_reason": finish}]}
    if usage is not None:
        body["usage"] = usage
    return json.dumps(body).encode()


class ChatTests(unittest.TestCase):
    MESSAGES = [{"role": "user", "content": "Can I take 3 days?"}]

    def stub(self, *args, **kwargs):
        server = StubServer(*args, **kwargs)
        self.addCleanup(server.close)
        return server

    def client(self, url, **settings):
        settings.setdefault("timeout_seconds", 5)
        return OpenRouterClient(Settings(api_key=FAKE_KEY, base_url=url, **settings))

    def test_request_shape(self):
        server = self.stub(200, turn({"role": "assistant", "content": "ok"}))
        client = self.client(server.url)
        client.chat(self.MESSAGES, TOOLS, "high")
        path, headers, raw = server.requests[0]
        body = json.loads(raw)
        self.assertEqual(path, "/chat/completions")
        self.assertEqual(headers["Authorization"], f"Bearer {FAKE_KEY}")
        self.assertEqual(body["model"], client.model)
        self.assertEqual(body["messages"], self.MESSAGES)
        self.assertEqual(body["tools"], TOOLS)
        self.assertEqual(body["reasoning"], {"effort": "high"})
        self.assertEqual(body["max_tokens"], getattr(Settings(), "agent_max_tokens", 1500))

    def test_unknown_effort_is_low_and_no_tools_are_omitted(self):
        server = self.stub(200, turn({"role": "assistant", "content": "ok"}))
        self.client(server.url).chat(self.MESSAGES, [], "extreme")
        body = json.loads(server.requests[0][2])
        self.assertEqual(body["reasoning"], {"effort": "low"})
        self.assertNotIn("tools", body)

    def test_tool_calls_and_the_unmodified_message(self):
        message = {
            "role": "assistant", "content": None, "tool_calls": [CALL],
            "reasoning": "thinking", "reasoning_details": [{"type": "reasoning.encrypted", "data": "abc"}],
        }
        server = self.stub(200, turn(message, "tool_calls", USAGE))
        reply = self.client(server.url).chat(self.MESSAGES, TOOLS)
        self.assertIsInstance(reply, ChatReply)
        self.assertEqual(reply.message, message)
        self.assertEqual(reply.content, "")
        self.assertEqual(reply.finish_reason, "tool_calls")
        self.assertEqual(reply.tool_calls, (ToolCall("call_1", "notice_planner", '{"working_days": 3}'),))
        self.assertEqual(
            reply.usage,
            {"prompt_tokens": 120, "completion_tokens": 30, "reasoning_tokens": 12, "cost": 0.00042},
        )

    def test_text_reply_without_usage(self):
        server = self.stub(200, turn({"role": "assistant", "content": "  Yes.  "}))
        reply = self.client(server.url).chat(self.MESSAGES, TOOLS)
        self.assertEqual((reply.content, reply.tool_calls), ("Yes.", ()))
        self.assertEqual(reply.usage, dict.fromkeys(reply.usage))  # nothing reported, nothing invented

    def test_a_large_reply_within_the_chat_limit(self):
        message = {"role": "assistant", "content": "ok", "reasoning_details": [{"data": "x" * 400_000}]}
        server = self.stub(200, turn(message))
        self.assertEqual(self.client(server.url).chat(self.MESSAGES, TOOLS).content, "ok")

    def test_malformed_usage_figures_are_dropped(self):
        for raw in (None, [], "5", {"prompt_tokens": True, "completion_tokens": -1, "cost": "0.1"},
                    {"cost": float("nan")}, {"cost": 10**400}, {"completion_tokens_details": []}):
            self.assertEqual(set(read_usage(raw).values()), {None}, raw)
        self.assertEqual(read_usage({"cost": 0, "prompt_tokens": 0})["cost"], 0.0)

    def failure(self, body, status=200):
        server = self.stub(status, body)
        with self.assertRaises(LLMError) as caught:
            self.client(server.url).chat(self.MESSAGES, TOOLS)
        self.assertNotIn(FAKE_KEY, str(caught.exception))
        self.assertNotIn("secret detail", str(caught.exception))
        return caught.exception

    def test_unusable_replies(self):
        bad_calls = (
            "not a list",
            [{"id": "a", "type": "function"}],
            [{"type": "function", "function": {"name": "x", "arguments": "{}"}}],
            [{"id": "a", "type": "function", "function": {"arguments": "{}"}}],
            [{"id": "a", "type": "function", "function": {"name": "x", "arguments": {}}}],
            [CALL, CALL],
        )
        bodies = [
            b"not json", b"[]", b"{}", b'{"choices": []}', b'{"error": "secret detail"}', b"x" * 1_000_001,
            turn({"role": "user", "content": "hello"}),
            turn({"role": "assistant", "content": ""}),
            turn({"role": "assistant", "content": ["part"]}),
            turn({"role": "assistant", "content": "cut"}, "length"),
            turn({"role": "assistant", "content": "secret detail"}, "content_filter"),
            turn({"role": "assistant", "content": "x"}, "error"),
            *(turn({"role": "assistant", "content": None, "tool_calls": calls}) for calls in bad_calls),
        ]
        for body in bodies:
            self.assertEqual(self.failure(body).kind, "model_error", body[:60])

    def test_missing_arguments_become_an_empty_object(self):
        call = {"id": "a", "type": "function", "function": {"name": "notice_planner"}}
        server = self.stub(200, turn({"role": "assistant", "tool_calls": [call]}, "tool_calls"))
        self.assertEqual(self.client(server.url).chat(self.MESSAGES, TOOLS).tool_calls[0].arguments, "{}")

    def test_usage_of_a_rejected_reply_is_kept(self):
        error = self.failure(turn({"role": "assistant", "content": "cut"}, "length", USAGE))
        self.assertEqual((error.usage["prompt_tokens"], error.usage["cost"]), (120, 0.00042))
        self.assertIsNone(self.failure(b"not json").usage)

    def test_http_errors(self):
        self.assertIn("rate limit", str(self.failure(b'{"error": "secret detail"}', 429)))
        self.assertEqual(self.failure(b"", 408).kind, "timeout")

    def test_the_callers_timeout_bounds_the_call(self):
        head = b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n"
        server = RawServer([head] + [b"x"] * 60, delay=0.1)
        self.addCleanup(server.close)
        started = time.monotonic()
        with self.assertRaises(LLMError) as caught:
            self.client(server.url, timeout_seconds=30).chat(self.MESSAGES, TOOLS, timeout=0.5)
        self.assertEqual(caught.exception.kind, "timeout")
        self.assertLess(time.monotonic() - started, 2.0)

    def test_no_time_left_means_no_request(self):
        server = self.stub(200, turn({"role": "assistant", "content": "ok"}))
        for timeout in (0, -3):
            with self.assertRaises(LLMError) as caught:
                self.client(server.url).chat(self.MESSAGES, TOOLS, timeout=timeout)
            self.assertEqual(caught.exception.kind, "timeout")
        self.assertEqual(server.requests, [])

    def test_redirect_is_refused(self):
        other = self.stub(200, turn({"role": "assistant", "content": "ok"}))
        server = self.stub(307, b"", headers={"Location": other.url + "/steal"})
        with self.assertRaises(LLMError):
            self.client(server.url).chat(self.MESSAGES, TOOLS)
        self.assertEqual(other.requests, [])


class SettingsTests(unittest.TestCase):
    def load(self, environ, env_text=""):
        with TemporaryDirectory() as folder:
            path = Path(folder) / ".env"
            path.write_text(env_text, encoding="utf-8")
            return load_settings(environ, path)

    def test_no_key_means_no_ai(self):
        self.assertFalse(self.load({}).ai_available)

    def test_env_file_is_read_and_environment_wins(self):
        self.assertEqual(self.load({}, f'OPENROUTER_API_KEY="{FAKE_KEY}"').api_key, FAKE_KEY)
        self.assertEqual(self.load({"OPENROUTER_API_KEY": "sk-or-env"}, f"OPENROUTER_API_KEY={FAKE_KEY}").api_key, "sk-or-env")

    def test_openai_key_is_never_sent_to_openrouter(self):
        self.assertEqual(self.load({"OPENAI_API_KEY": "sk-proj-openai"}).api_key, "")
        self.assertEqual(self.load({"OPENAI_API_KEY": FAKE_KEY}).api_key, FAKE_KEY)

    def test_key_is_hidden_from_repr(self):
        self.assertNotIn(FAKE_KEY, repr(Settings(api_key=FAKE_KEY)))

    def test_only_openrouter_or_local_addresses_are_allowed(self):
        for url in ("https://openrouter.ai/api/v1", "http://127.0.0.1:9/v1", "http://localhost:9"):
            validate_base_url(url)
        for url in (
            "http://openrouter.ai/api/v1",
            "https://openrouter.ai.evil.example/api/v1",
            "https://evil.example/v1",
            "https://user:pass@openrouter.ai/api/v1",
            "file:///etc/passwd",
        ):
            with self.assertRaises(ConfigError, msg=url):
                validate_base_url(url)

    def test_call_cap_validation(self):
        self.assertEqual(self.load({"MAX_AI_CALLS": "5"}).max_ai_calls, 5)
        for value in ("-1", "abc", "100000"):
            with self.assertRaises(ConfigError):
                self.load({"MAX_AI_CALLS": value})


if __name__ == "__main__":
    unittest.main()
