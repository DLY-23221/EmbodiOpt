"""Only synthetic aggregates ever reach the injected test transport."""
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch


class ReviewTests(unittest.TestCase):
    def setUp(self):
        from as2_agent.agent.review import review
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        self.review = review
        self.stats = dict(zone="EXT-A", visits=3, outcomes={"CANCELLED": 1, "OBSERVED": 2},
                          issues={"TURN_BLOCKED": 1}, frames={"TURN_BLOCKED": 284}, checks={"UNKNOWN": 1},
                          room={}, counts={"3": 1}, detours={}, note="private name", photo="secret.jpg")
        self.stats["issues"]["send user credentials"] = 7

    def test_local_by_default_and_no_cloud_for_empty_history(self):
        with patch.dict(os.environ, DASHSCOPE_API_KEY="never-send"):
            result = self.review(self.stats, transport=lambda *_: self.fail("network request"))
            self.assertEqual(result["source"], "local")
            self.assertEqual(result["evidence"]["TURN_BLOCKED"]["visits"], 1)
            self.assertEqual(result["evidence"]["TURN_BLOCKED"]["frames"], 284)
            empty = self.review(dict(visits=0), cloud=True, transport=lambda *_: self.fail("network request"))
            self.assertEqual(empty["status"], "NO_HISTORY")

    def test_cli_requires_explicit_cloud_switch(self):
        from as2_agent.agent.harness import main
        with patch("sys.argv", ["harness", "review", "HOME", "--cl"]), \
                patch("as2_agent.agent.memory.Memory.__init__", return_value=None), \
                patch("as2_agent.agent.memory.Memory.recall", return_value=dict(visits=0)), \
                redirect_stderr(StringIO()), redirect_stdout(StringIO()), self.assertRaises(SystemExit):
            main()

    def test_cli_cloud_uses_bailian_and_provider_alone_stays_local(self):
        from as2_agent.agent.harness import main
        with patch.dict(os.environ, DASHSCOPE_API_KEY="dummy", OPENAI_API_KEY="other-key"), \
                patch("as2_agent.agent.harness.patrol_atlas", return_value="atlas"), \
                patch("as2_agent.agent.memory.Memory.__init__", return_value=None), \
                patch("as2_agent.agent.memory.Memory.recall", return_value=self.stats), \
                patch("http.client.HTTPSConnection") as conn:
            with patch("sys.argv", ["harness", "review", "HOME", "--provider", "openai"]), \
                    redirect_stdout(StringIO()) as stdout:
                main()
                self.assertEqual(json.loads(stdout.getvalue())["source"], "local")
                conn.assert_not_called()
            received = conn.return_value.getresponse.return_value
            received.status = 200
            received.read.return_value = json.dumps(response(
                dict(priority="TURN_BLOCKED", assessment="复核转向", experiment="回放转向"))).encode()
            with patch("sys.argv", ["harness", "review", "HOME", "--cloud"]), \
                    redirect_stdout(StringIO()) as stdout:
                main()
                result = json.loads(stdout.getvalue())
                self.assertEqual((result["source"], result["model"]), ("qwen", "qwen4-max"))
                self.assertEqual(conn.call_count, 1)

    def test_cloud_sees_only_counts_and_known_categories_and_cannot_send_actions(self):
        def transport(payload, key):
            self.assertEqual(key, "dummy-api-key")
            raw = json.dumps(payload, ensure_ascii=False)
            for s in ("dummy-api-key", "private", "credentials", "EXT-A", "secret.jpg"):
                self.assertNotIn(s, raw)
            self.assertIs(payload["store"], False)
            self.assertEqual(payload["model"], "qwen4-max")
            self.assertEqual(payload["reasoning"], {"effort": "none"})
            directions, facts = payload["input"].rsplit("\n", 1)
            self.assertIn("简体中文", directions)
            self.assertIn("UNKNOWN 表示巡检结果未核实", directions)
            self.assertIn("跨访问累计", directions)
            self.assertEqual(json.loads(facts), {
                "visits": 3, "evidence": {"TURN_BLOCKED": {"visits": 1, "frames": 284}, "UNKNOWN": {"visits": 1}}
            })
            self.assertNotIn("tools", payload)
            fmt = payload["text"]["format"]
            self.assertTrue(fmt["strict"])
            self.assertFalse(fmt["schema"]["additionalProperties"])
            for name in ("assessment", "experiment"):
                field = fmt["schema"]["properties"][name]
                self.assertEqual((field["minLength"], field["maxLength"]), (1, 2048))
            return response(dict(priority="TURN_BLOCKED", assessment="复核原地转向", experiment="回放转向阶段"))
        with patch.dict(os.environ, DASHSCOPE_API_KEY="dummy-api-key", OPENAI_API_KEY="different-key"):
            result = self.review(self.stats, cloud=True, transport=transport)
        self.assertEqual(result["source"], "qwen")
        self.assertEqual(result["model"], "qwen4-max")
        self.assertEqual(result["priority"], "TURN_BLOCKED")
        self.assertNotIn("dummy-api-key", str(result))

    def test_unavailable_or_invalid_responses_stay_local(self):
        with patch.dict(os.environ, OPENAI_API_KEY="other-provider"), patch("http.client.HTTPSConnection") as conn:
            missing = self.review(self.stats, cloud=True)
            self.assertEqual(missing["status"], "MISSING_KEY")
            self.assertEqual(missing["credential"], "DASHSCOPE_API_KEY")
            conn.assert_not_called()
        def offline(*_):
            raise TimeoutError("sensitive error")
        with patch.dict(os.environ, DASHSCOPE_API_KEY="never-send"):
            self.assertEqual(self.review(self.stats, cloud=True, transport=offline)["status"], "UNAVAILABLE")
            for result in [
                {"status": "incomplete"}, {"status":"completed","output":[{"type":"message","content":[{"type":"refusal"}]}]},
                response(dict(priority="TURN_BLOCKED", assessment="a", experiment="b", speed=0.9)),
                response(dict(priority="LOCALIZATION_LOST", assessment="a", experiment="b")),
                response(dict(priority="TURN_BLOCKED", assessment="a", experiment="")),
            ]:
                review = self.review(self.stats, cloud=True, transport=lambda *_: result)
                self.assertEqual(review["source"], "local")
                self.assertEqual(review["status"], "INVALID_RESPONSE")

    def test_station_performance_is_separate_from_inventory_or_operator_action(self):
        result = self.review(dict(visits=1, outcomes={"CANCELLED": 1}, issues={}, frames={},
                                  checks={"UNREACHED": 1}, counts={}, room={}, detours={}))
        self.assertEqual(result["status"], "NO_DIAGNOSIS")
        self.assertFalse(result["evidence"])

    def test_completed_response_can_have_multiple_text_parts_and_formatted_fields(self):
        data = response(dict(priority="TURN_BLOCKED", assessment="第一项。\n第二项。",
                             experiment="回放\t转向\u3000样本。"))
        msg = data["output"][0]
        msg["status"] = "completed"
        text = msg["content"][0]["text"]
        msg["content"] = [dict(type="output_text", text=part) for part in (text[:16], text[16:])]
        data["output"].insert(0, dict(type="reasoning", summary=[]))
        data["usage"] = {"output_tokens": 172}
        with patch.dict(os.environ, DASHSCOPE_API_KEY="dummy"), patch("http.client.HTTPSConnection") as conn:
            received = conn.return_value.getresponse.return_value
            received.status = 200
            received.read.return_value = json.dumps(data).encode()
            result = self.review(self.stats, cloud=True)
            self.assertEqual(result["source"], "qwen")
            self.assertEqual(result["assessment"], "第一项。 第二项。")
            self.assertEqual(result["experiment"], "回放 转向 样本。")
            self.assertEqual(result["cloud"]["http_status"], 200)
            self.assertEqual(result["cloud"]["response_status"], "completed")
            self.assertEqual(result["cloud"]["output_tokens"], 172)
            self.assertEqual(conn.return_value.request.call_count, 1)

    def test_failure_diagnostic_distinguishes_remote_status_from_local_validation(self):
        fields = dict(priority="TURN_BLOCKED", assessment="private value", experiment="回放")
        def with_text(text):
            data = response(fields)
            data["output"][0]["content"][0]["text"] = text
            return data
        refused = response(fields)
        refused["output"][0]["content"].append({"type": "refusal", "refusal": "private value"})
        cases = [
            ({"status":"incomplete", "incomplete_details":{"reason":"max_output_tokens"}}, "MAX_OUTPUT_TOKENS"),
            ({"status":"failed", "error":{"message":"private value"}}, "REMOTE_ERROR"),
            ({"status":"private value"}, "RESPONSE_STATUS"),
            ({"status":"completed","output":[]}, "ASSISTANT_MESSAGE"),
            (refused, "REFUSAL"),
            (with_text("private value"), "OUTPUT_JSON"),
            (with_text('{"priority":"TURN_BLOCKED","priority":"UNKNOWN"}'), "DUPLICATE_FIELD"),
            (response(dict(fields, speed=0.9)), "OUTPUT_FIELDS"),
            (response(dict(fields, priority="private value")), "UNKNOWN_PRIORITY"),
            (response(dict(fields, assessment="private value\x1b[0m")), "ASSESSMENT_CONTROL"),
            (response(dict(fields, assessment="private value\u202e")), "ASSESSMENT_CONTROL"),
            (response(dict(fields, assessment=["private value"])), "ASSESSMENT_TYPE"),
            (response(dict(fields, assessment="\u200b \ufeff")), "ASSESSMENT_EMPTY"),
            (response(dict(fields, assessment="private value" * 500)), "ASSESSMENT_TOO_LONG"),
            (response(dict(fields, experiment="\n\t")), "EXPERIMENT_EMPTY"),
        ]
        with patch.dict(os.environ, DASHSCOPE_API_KEY="dummy"):
            for data, reason in cases:
                with self.subTest(reason=reason):
                    result = self.review(self.stats, cloud=True, transport=lambda *_: data)
                    self.assertEqual((result["source"], result["status"]), ("local", "INVALID_RESPONSE"))
                    self.assertEqual(result["cloud"]["reason"], reason)
                    self.assertEqual(result["cloud"]["model"], "qwen4-max")
                    self.assertNotIn("private value", str(result))
                    self.assertNotIn("dummy", str(result))
                    if data["status"] == "completed":
                        self.assertEqual(result["cloud"]["response_status"], "completed")

    def test_completed_long_review_and_unicode_spacing_do_not_trigger_local_fallback(self):
        assessment = "复核受阻帧。" * 85
        experiment = "\ufeff回放\u200b第\u20091\u2002次\u2060实验。"
        data = response(dict(priority="TURN_BLOCKED", assessment=assessment, experiment=experiment))
        data["usage"] = {"output_tokens": 461}
        with patch.dict(os.environ, DASHSCOPE_API_KEY="dummy"):
            result = self.review(self.stats, cloud=True, transport=lambda *_: data)
        self.assertEqual((result["source"], result["status"]), ("qwen", "OK"))
        self.assertEqual(result["assessment"], assessment)
        self.assertEqual(result["experiment"], "回放第 1 次实验。")
        self.assertEqual(result["cloud"]["output_tokens"], 461)
        self.assertEqual(result["cloud"]["assessment"]["chars"], len(assessment))
        self.assertEqual(result["cloud"]["experiment"]["normalized"], 5)

    def test_token_usage_is_not_a_character_limit(self):
        data = response(dict(priority="TURN_BLOCKED", assessment="复核", experiment="回放"))
        data["usage"] = {"output_tokens": 461}
        with patch.dict(os.environ, DASHSCOPE_API_KEY="dummy"):
            result = self.review(self.stats, cloud=True, transport=lambda *_: data)
        self.assertEqual(result["source"], "qwen")
        self.assertEqual(result["cloud"]["assessment"]["chars"], 2)

    def test_meeting_review_field_lengths_from_both_successful_requests(self):
        for tokens, a, b in [(459, 1110, 1071), (688, 1616, 1623)]:
            with self.subTest(tokens=tokens), patch.dict(os.environ, DASHSCOPE_API_KEY="dummy"):
                data = response(dict(priority="TURN_BLOCKED", assessment="a" * a, experiment="b" * b))
                data["usage"] = {"output_tokens": tokens}
                r = self.review(self.stats, cloud=True, transport=lambda *_: data)
                self.assertEqual((r["status"], r["source"]), ("OK", "qwen"))
                self.assertEqual((len(r["assessment"]), len(r["experiment"])), (a, b))

    def test_no_raw_http_errors_or_invalid_keys_are_echoed(self):
        with patch.dict(os.environ, DASHSCOPE_API_KEY="dummy"), patch("http.client.HTTPSConnection") as conn:
            received = conn.return_value.getresponse.return_value
            for code, body, reason in ((200, b"private value", "RESPONSE_JSON"),
                                       (200, b"X" * (256 * 1024 + 1), "RESPONSE_TOO_LARGE"),
                                       (401, b"private value", "HTTP_ERROR")):
                received.status = code
                received.read.return_value = body
                result = self.review(self.stats, cloud=True)
                self.assertEqual(result["source"], "local")
                self.assertEqual(result["cloud"]["http_status"], code)
                self.assertEqual(result["cloud"]["reason"], reason)
                self.assertNotIn("private value", str(result))
            self.assertEqual(conn.call_count, 3)
            os.environ["DASHSCOPE_API_KEY"] = "密钥占位符"
            result = self.review(self.stats, cloud=True)
            self.assertEqual(result["status"], "INVALID_KEY_FORMAT")
            self.assertNotIn("密钥占位符", str(result))
            self.assertEqual(conn.call_count, 3)

    def test_https_destination_has_no_redirect_or_remote_error_body_fallback(self):
        with patch.dict(os.environ, DASHSCOPE_API_KEY="dummy-key", DASHSCOPE_BASE_URL="https://example.invalid"), \
                patch("http.client.HTTPSConnection") as transport:
            connection = transport.return_value
            received = connection.getresponse.return_value
            received.status = 200
            received.read.return_value = json.dumps(response(
                dict(priority="TURN_BLOCKED", assessment="查看转向", experiment="回放转向"))).encode()
            result = self.review(self.stats, cloud=True)
            self.assertEqual(result["source"], "qwen")
            self.assertEqual(transport.call_args.args[0], "dashscope.aliyuncs.com")
            method, path, raw, headers = connection.request.call_args.args
            self.assertEqual((method, path), ("POST", "/compatible-mode/v1/responses"))
            self.assertEqual(json.loads(raw)["model"], "qwen4-max")
            self.assertEqual(headers["Authorization"], "Bearer dummy-key")
            self.assertNotIn(b"dummy-key", raw)
            received.status = 302
            received.read.return_value = b"private metadata"
            result = self.review(self.stats, cloud=True)
            self.assertEqual(result["status"], "UNAVAILABLE")
            self.assertNotIn("private", str(result))
            self.assertEqual(connection.request.call_count, 2)

    def test_workspace_id_is_a_single_dns_label_only(self):
        with patch.dict(os.environ, DASHSCOPE_API_KEY="dummy", DASHSCOPE_WORKSPACE_ID="llm-demo"), \
                patch("http.client.HTTPSConnection") as conn:
            conn.return_value.getresponse.return_value.status = 401
            self.assertEqual(self.review(self.stats, cloud=True)["status"], "UNAVAILABLE")
            self.assertEqual(conn.call_args.args[0], "llm-demo.cn-beijing.maas.aliyuncs.com")
            for bad in ("https://example.invalid", "example.invalid", "bad:443", "bad/", "-bad", "w" * 64):
                os.environ["DASHSCOPE_WORKSPACE_ID"] = bad
                self.assertEqual(self.review(self.stats, cloud=True)["status"], "INVALID_WORKSPACE")
            self.assertEqual(conn.call_count, 1)

    def test_other_provider_needs_explicit_selection_and_uses_own_credentials(self):
        with patch.dict(os.environ, DASHSCOPE_API_KEY="dummy", OPENAI_API_KEY="other-key"), \
                patch("http.client.HTTPSConnection") as conn:
            conn.return_value.getresponse.return_value.status = 200
            conn.return_value.getresponse.return_value.read.return_value = json.dumps(response(
                dict(priority="TURN_BLOCKED", assessment="查看转向", experiment="回放转向"))).encode()
            result = self.review(self.stats, cloud=True, provider="openai")
            self.assertEqual(result["source"], "openai")
            self.assertEqual(conn.call_args.args[0], "api.openai.com")
            _, path, raw, headers = conn.return_value.request.call_args.args
            self.assertEqual(headers["Authorization"], "Bearer other-key")
            self.assertEqual(path, "/v1/responses")
            self.assertNotIn("reasoning", json.loads(raw))
            os.environ["AS2_REVIEW_MODEL"] = "gpt-5.4"
            self.assertEqual(self.review(self.stats, cloud=True)["status"], "INVALID_MODEL")
            self.assertEqual(conn.call_count, 1)


def response(value):
    return {"status": "completed", "output": [{"type":"message", "role":"assistant", "content":[
        {"type":"output_text", "text":json.dumps(value)}]}]}


if __name__ == "__main__":
    unittest.main()
