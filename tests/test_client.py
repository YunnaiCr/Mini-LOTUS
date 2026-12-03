"""SGLang 客户端测试：用本地假的 HTTP 服务，不需要 GPU。"""

from __future__ import annotations

import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from engine.client import SGLangClient, SGLangConfig, extract_json

SCHEMA = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"]},
        "complaints": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["sentiment", "complaints"],
}


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length) or b"{}")
        prompt = payload.get("text", "")
        state = self.server.state  # type: ignore[attr-defined]
        state["calls"] += 1

        if state["fail_first"] > 0:
            state["fail_first"] -= 1
            self.send_response(500)
            self.end_headers()
            return

        if state["delay"]:
            time.sleep(state["delay"])

        if state["bad_json"]:
            text = "抱歉，我无法回答"
        else:
            text = json.dumps(
                {
                    "sentiment": "negative" if "差" in prompt else "positive",
                    "complaints": [],
                },
                ensure_ascii=False,
            )

        body = json.dumps(
            {
                "text": text,
                "meta_info": {
                    "prompt_tokens": max(len(prompt) // 2, 1),
                    "cached_tokens": state["cached"],
                    "e2e_latency": 0.01,
                },
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:  # 静音
        return


class ClientTestBase(unittest.TestCase):
    state: dict[str, object]

    def start_server(self, **overrides: object) -> None:
        self.state = {
            "calls": 0,
            "fail_first": 0,
            "delay": 0.0,
            "bad_json": False,
            "cached": 5,
        }
        self.state.update(overrides)
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        server.state = self.state  # type: ignore[attr-defined]
        self.server = server
        self.port = server.server_address[1]
        self.thread = threading.Thread(target=server.serve_forever, daemon=True)
        self.thread.start()
        cfg = SGLangConfig(base_url=f"http://127.0.0.1:{self.port}", max_retries=0)
        self.client = SGLangClient(cfg)

    def tearDown(self) -> None:
        if getattr(self, "server", None):
            self.server.shutdown()
            self.server.server_close()


class TestExtractJson(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})

    def test_fenced(self):
        self.assertEqual(extract_json('```json\n{"a": 1}\n```'), {"a": 1})

    def test_with_prefix_text(self):
        self.assertEqual(extract_json('结果是：{"a": 1} 以上'), {"a": 1})

    def test_not_json(self):
        self.assertIsNone(extract_json("完全不是 JSON"))


class TestClient(ClientTestBase):
    def test_basic_and_order(self):
        self.start_server()
        prompts = ["物流太差了", "音质不错", "价格太差了"]
        results = self.client.generate(prompts, SCHEMA)
        self.assertEqual(len(results), 3)
        self.assertTrue(all(r.ok for r in results), [r.error for r in results])
        # 顺序必须与输入一致
        self.assertEqual([r.data["sentiment"] for r in results], ["negative", "positive", "negative"])
        self.assertEqual(self.state["calls"], 3)

    def test_cached_tokens_parsed(self):
        self.start_server(cached=123)
        res = self.client.generate(["测试"], SCHEMA)[0]
        self.assertEqual(res.cached_tokens, 123)
        self.assertGreater(res.prompt_tokens, 0)
        self.assertEqual(res.new_tokens, res.prompt_tokens - 123 if res.prompt_tokens > 123 else 0)

    def test_retry_recovers(self):
        self.start_server(fail_first=1)
        self.client.config.max_retries = 2
        res = self.client.generate(["用差评测试"], SCHEMA)[0]
        self.assertTrue(res.ok, res.error)
        self.assertEqual(self.state["calls"], 2)

    def test_bad_output_marks_failure(self):
        self.start_server(bad_json=True)
        res = self.client.generate(["任意"], SCHEMA)[0]
        self.assertFalse(res.ok)
        self.assertIn("JSON", res.error or "")

    def test_concurrency_is_faster(self):
        self.start_server(delay=0.05)
        prompts = [f"评论{i}" for i in range(16)]
        start = time.perf_counter()
        results = self.client.generate(prompts, SCHEMA, concurrency=8)
        elapsed = time.perf_counter() - start
        self.assertTrue(all(r.ok for r in results))
        # 串行需要 16 * 0.05 = 0.8s；并发 8 应显著更快
        self.assertLess(elapsed, 0.5, f"并发没有生效，耗时 {elapsed:.2f}s")

    def test_empty(self):
        self.start_server()
        self.assertEqual(self.client.generate([], SCHEMA), [])

    def test_flush_and_health(self):
        self.start_server()
        # 假服务没实现 /health 与 /flush_cache，只验证不抛异常
        self.assertIsInstance(self.client.health(), bool)
        self.assertIsInstance(self.client.flush_cache(), bool)


if __name__ == "__main__":
    unittest.main(verbosity=2)
