"""The paid embedding experiment, run against a local stand-in. No outside calls, no real key."""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from app.config import load_settings
from app.knowledge import load_policy

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import experiment_embeddings as experiment  # noqa: E402

KEY = "test-key-not-real"


def fake_vector(text):
    """Word counts hashed into 64 slots, so texts that share words come out similar."""
    vector = [0.0] * 64
    vector[0] = 0.01  # never a zero vector
    for word in text.lower().split():
        vector[hashlib.sha256(word.strip("?.,:;()").encode()).digest()[0] % 64] += 1.0
    return vector


class FakeService:
    def __init__(self):
        self.requests = []
        self.status = 200
        self.body = None  # set to override the normal reply
        service = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                service.requests.append((self.path, self.headers["Authorization"], sent))
                reply = service.body
                if reply is None:
                    rows = [{"object": "embedding", "index": i, "embedding": fake_vector(t)}
                            for i, t in enumerate(sent["input"])]
                    # Out of order on purpose: the index field is what counts.
                    reply = {"object": "list", "data": rows[::-1], "model": sent["model"],
                             "usage": {"prompt_tokens": 100, "total_tokens": 100, "cost": 0.000002}}
                data = json.dumps(reply).encode()
                self.send_response(service.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/api/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class EmbeddingExperimentTests(unittest.TestCase):
    def setUp(self):
        self.service = FakeService()
        self.addCleanup(self.service.close)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.out = self.folder / "embedding_results.json"

    def settings(self, **extra):
        values = {"OPENROUTER_API_KEY": KEY, "LLM_BASE_URL": self.service.url, **extra}
        return load_settings(values, self.folder / "no-env-file")  # never reads the real .env

    def run_main(self, settings, reply="y"):
        asked = []

        def ask(prompt):
            asked.append(prompt)
            return reply

        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = experiment.main(settings, ask, self.out)
        return code, printed.getvalue(), asked

    def test_nothing_is_sent_without_a_yes(self):
        for reply in ("", "n", "no thanks"):
            code, printed, asked = self.run_main(self.settings(), reply)
            self.assertEqual((code, len(asked)), (0, 1))
            self.assertIn("Nothing was sent.", printed)
        self.assertEqual(self.service.requests, [])
        self.assertFalse(self.out.exists())

    def test_nothing_is_sent_without_a_key_or_with_calls_switched_off(self):
        for settings in (self.settings(OPENROUTER_API_KEY=""), self.settings(MAX_AI_CALLS="0")):
            code, printed, asked = self.run_main(settings)
            self.assertEqual((code, asked), (1, []))
            self.assertIn("Nothing was sent.", printed)
        self.assertEqual(self.service.requests, [])

    def test_a_key_from_another_provider_is_not_sent_to_openrouter(self):
        settings = load_settings({"OPENROUTER_API_KEY": KEY}, self.folder / "no-env-file")
        self.assertIn("openrouter.ai", settings.base_url)
        code, printed, asked = self.run_main(settings)
        self.assertEqual((code, asked), (1, []))
        self.assertNotIn(KEY, printed)

    def test_a_full_run_saves_scores_without_the_key_or_policy_text(self):
        code, printed, _ = self.run_main(self.settings())
        self.assertEqual(code, 0, printed)
        paths = {path for path, _, _ in self.service.requests}
        headers = {header for _, header, _ in self.service.requests}
        self.assertEqual((paths, headers), ({"/api/v1/embeddings"}, {f"Bearer {KEY}"}))
        sent = [text for _, _, body in self.service.requests for text in body["input"]]
        self.assertEqual(len(sent), len(set(sent)))
        self.assertTrue(all(len(body["input"]) <= experiment.BATCH for _, _, body in self.service.requests))

        saved = self.out.read_text(encoding="utf-8")
        report = json.loads(saved)
        self.assertNotIn(KEY, saved + printed)
        for section in load_policy().sections:
            self.assertNotIn(section.text[:60], saved)
        self.assertEqual(report["usage"]["requests"], len(self.service.requests))
        self.assertEqual(report["usage"]["prompt_tokens"], 100 * len(self.service.requests))
        self.assertEqual(len(report["methods"]), len(experiment.CONFIGS) + 2)
        for data in report["methods"].values():
            for group in ("tuned", "unseen"):
                tally = data[group]
                self.assertLessEqual(tally["top1"], tally["top3"])
                self.assertLessEqual(tally["top5"], tally["questions"])
        today = report["refusal"]["app_today"]["unseen"]
        self.assertEqual((today["wrong_answers"], today["should_refuse"]), (2, 8))

    def test_service_errors_stop_the_run_and_save_nothing(self):
        cases = (
            (402, {"error": {"code": 402, "message": "private detail"}}, "insufficient credit"),
            (401, {"error": {"code": 401, "message": "private detail"}}, "key was rejected"),
            (200, {"error": {"code": 402, "message": "private detail"}}, "insufficient credit"),
            (200, {"data": []}, "expected format"),
            (200, {"data": [{"index": 0, "embedding": ["x"]}]}, "expected format"),
            (200, [], "expected format"),
        )
        for status, body, expected in cases:
            self.service.status, self.service.body = status, body
            code, printed, _ = self.run_main(self.settings())
            self.assertEqual(code, 1, printed)
            self.assertIn(expected, printed)
            self.assertNotIn("private detail", printed)
            self.assertNotIn(KEY, printed)
            self.assertFalse(self.out.exists())


class ScoringTests(unittest.TestCase):
    def test_ranking_puts_the_closest_vector_first(self):
        ranked = experiment.similarity_ranking([1.0, 0.0], [[0.0, 1.0], [1.0, 0.0]])
        self.assertEqual([i for i, _ in ranked], [1, 0])

    def test_fusion_rewards_items_both_rankings_like(self):
        self.assertEqual(experiment.fuse([0, 1, 2], [2, 0, 1])[0], 0)
        self.assertEqual(experiment.fuse([], [3, 1]), [3, 1])

    def test_threshold_separates_when_it_can_and_prefers_refusing_on_ties(self):
        rows = [(0.9, True), (0.8, True), (0.3, False)]
        self.assertTrue(0.3 < experiment.choose_threshold(rows) < 0.8)
        tie = experiment.choose_threshold([(0.5, True), (0.5, False)])
        self.assertGreater(tie, 0.5)

    def test_vectors_are_checked_and_scaled(self):
        self.assertEqual(experiment.unit([3, 4]), [0.6, 0.8])
        for bad in ([], [0, 0], [1, float("nan")], [True, 1], "12"):
            with self.assertRaises(ValueError):
                experiment.unit(bad)


if __name__ == "__main__":
    unittest.main()
