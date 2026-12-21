"""NemoChonk host wiring: its templates, output parser, effort mapping, pre-tokenizer and server plumbing.

    python -m unittest serve.test_nemochonk

The engine's forward path lives in engine/src/poly/nemochonk.cpp; these tests cover everything on the Python side
without a GPU or the 34 GB model: the GGUF's embedded short template, the full Mistral/NemoChonk template that ships
with the server, the [THINK]/[TOOL_CALLS]/[TOOL_RESULTS] output parser, reasoning_effort (default high, mapped to the
template's low/high/max), stop/control tokens and tool_choice="none" bans.
"""
from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import strata_tokenizer as ST  # noqa: E402
from serve import frontend, toolformat  # noqa: E402
from serve.frontend import (ChatTemplate, TemplateRequestError, NemochonkOutputParser,  # noqa: E402
                            nemochonk_effort_level, nemochonk_forced_call, nemochonk_template_kwargs,
                            parser_for_template)
from serve.server import (ByteTokenizer, MockEngine, Service, clean_shared_defaults,  # noqa: E402
                          load_chat_template)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "nemochonk_chat_template.jinja"
FULL_TEMPLATE = Path(__file__).resolve().parent / "nemochonk_chat_template.jinja"
SCHEMA = [{"name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}}}]
TOOL = {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city.",
                                         "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                        "required": ["city"]}}}
THINK, THINK_END = "[THINK]", "[/THINK]"
CALLS, ARGS = "[TOOL_CALLS]", "[ARGS]"
RESULTS, RESULTS_END = "[TOOL_RESULTS]", "[/TOOL_RESULTS]"
EOS = "</s>"


class NemoTokens(ByteTokenizer):
    """A byte tokenizer with NemoChonk's control tokens and pre-tokenizer name (as the GGUF extractor writes it)."""
    SPECIALS = ["<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
                "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
                THINK, THINK_END, CALLS, ARGS, RESULTS, RESULTS_END, "[IMG]"]
    pre = "tekken-num3"
    special_ids = {"tokenizer.ggml.bos_token_id": 256, "tokenizer.ggml.eos_token_id": 257}

    def __init__(self):
        self.tokens = [bytes([i]).decode("latin1") for i in range(256)] + list(self.SPECIALS)


class RecordingEngine(MockEngine):
    def __init__(self, tok, reply, **kw):
        super().__init__(tok, reply, **kw)
        self.info = {"logit_bias": 1}
        self.calls: list[dict] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append({"ids": list(ids), "sampling": dict(sampling or {})})
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


def said(evs, kind):
    return "".join(e.text for e in evs if e.kind == kind)


def calls_of(evs):
    return [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]


class EmbeddedTemplate(unittest.TestCase):
    def test_embedded_template_renders_a_text_turn(self):
        tpl = ChatTemplate(FIXTURE)
        out = tpl.render(
            [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello."}],
            bos_token="<s>", eos_token="</s>")
        self.assertEqual(
            out,
            '<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]'
            '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'
            '[INST]Hello.[/INST]')

    def test_assistant_turn_ends_with_eos_and_effort_is_passed_through(self):
        tpl = ChatTemplate(FIXTURE)
        out = tpl.render(
            [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "There"},
             {"role": "user", "content": "Again"}],
            bos_token="<s>", eos_token="</s>", reasoning_effort="high")
        self.assertIn('[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]', out)
        self.assertIn("[INST]Hi[/INST]There</s>[INST]Again[/INST]", out)


class FullTemplate(unittest.TestCase):
    def setUp(self):
        self.tpl = ChatTemplate(FULL_TEMPLATE)

    def render(self, messages, tools=None, **kw):
        return self.tpl.render(messages, tools=tools, bos_token="<s>", eos_token="</s>", **kw)

    def test_bundled_template_is_the_full_mistral_nemochonk_template(self):
        src = FULL_TEMPLATE.read_text(encoding="utf-8")
        self.assertIn("[AVAILABLE_TOOLS]", src)
        self.assertIn("[TOOL_CALLS]", src)
        self.assertIn("[TOOL_RESULTS]", src)
        self.assertEqual(toolformat.tool_format(src), "nemochonk")
        self.assertIs(parser_for_template(src), NemochonkOutputParser)

    def test_default_effort_is_high_and_invalid_efforts_raise(self):
        out = self.render([{"role": "user", "content": "Hello."}])
        self.assertIn('[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]', out)
        out = self.render([{"role": "user", "content": "Hello."}], reasoning_effort="max")
        self.assertIn('[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS]', out)
        with self.assertRaises(TemplateRequestError):
            self.render([{"role": "user", "content": "Hello."}], reasoning_effort="bogus")

    def test_tools_are_listed_after_the_system_prompt_in_openai_shape(self):
        out = self.render([{"role": "system", "content": "Be brief."},
                           {"role": "user", "content": "Weather in Paris?"}], tools=[TOOL])
        self.assertTrue(out.startswith("<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]["))
        self.assertIn('"type": "function"', out)
        self.assertIn('"name": "get_weather"', out)
        self.assertIn("[/AVAILABLE_TOOLS][MODEL_SETTINGS]", out)
        self.assertIn("[INST]Weather in Paris?[/INST]", out)
        self.assertLess(out.index("[/AVAILABLE_TOOLS]"), out.index("[MODEL_SETTINGS]"))

    def test_history_reasoning_tool_calls_and_tool_results(self):
        out = self.render([
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "reasoning_content": "Let me check.", "content": "",
             "tool_calls": [{"id": "c1", "type": "function",
                             "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "Sunny, 20 C"},
            {"role": "user", "content": "Thanks"},
        ], tools=[TOOL])
        self.assertIn("[/INST]" + THINK + "Let me check." + THINK_END, out)
        self.assertIn(self.render_tool_call(), out)
        self.assertIn(RESULTS + "Sunny, 20 C" + RESULTS_END, out)
        self.assertIn("<s>", out)
        self.assertNotIn("</s>[/INST]", out)

    def render_tool_call(self):
        return CALLS + 'get_weather' + ARGS + '{"city": "Paris"}</s>'


class PreTokenizer(unittest.TestCase):
    def test_tekken_num3_is_a_known_pre_tokenizer(self):
        self.assertEqual(ST.pre_tokenizer_kind("tekken-num3"), "poly")
        tok = ST.Tokenizer(["a"], [], pre="tekken-num3")
        self.assertTrue(tok.ignore_merges)

    def test_numbers_split_into_right_aligned_groups_of_three(self):
        pieces = ST.Tokenizer(["a"], [], pre="tekken-num3")._pieces
        self.assertEqual(pieces("1234"), ["1", "234"])
        self.assertEqual(pieces("12345"), ["12", "345"])
        self.assertEqual(pieces("123456"), ["123", "456"])
        self.assertEqual(pieces("1234567"), ["1", "234", "567"])
        self.assertEqual(pieces("7"), ["7"])
        self.assertEqual(pieces("a1234b"), ["a", "1", "234", "b"])
        self.assertEqual(pieces("Hello,  world!\n"), ["Hello", ",", " ", " world", "!\n"])


class Parser(unittest.TestCase):
    def read(self, text, step=10_000, **kw):
        p = NemochonkOutputParser(**kw)
        evs = [e for i in range(0, len(text), step) for e in p.feed(text[i:i + step])]
        return evs + p.finish()

    def test_thinking_then_content_and_optional_thinking_however_it_arrives(self):
        for step in (1, 5, 10_000):
            with self.subTest(step=step):
                evs = self.read(THINK + "the capital" + THINK_END + "Rome", step)
                self.assertEqual((said(evs, "reasoning"), said(evs, "content")), ("the capital", "Rome"))
                evs = self.read("Rome", step)
                self.assertEqual((said(evs, "reasoning"), said(evs, "content")), ("", "Rome"))

    def test_tool_call_with_content_and_without_thinking(self):
        call = CALLS + 'get_weather' + ARGS + '{"city": "Paris"}'
        for text, content in ((call, ""), ("Let me check." + call, "Let me check.")):
            for step in (1, 3, 10_000):
                with self.subTest(text=text, step=step):
                    evs = self.read(text, step, tools=SCHEMA)
                    self.assertEqual(calls_of(evs), [("get_weather", {"city": "Paris"})])
                    self.assertEqual(said(evs, "content"), content)
                    self.assertEqual(said(evs, "reasoning"), "")

    def test_tool_calls_end_an_unclosed_reasoning_block(self):
        for step in (1, 7, 10_000):
            with self.subTest(step=step):
                evs = self.read(THINK + "I'm thinking" + CALLS + 'get_weather' + ARGS + '{"city": "Paris"}',
                                step, tools=SCHEMA)
                self.assertEqual(said(evs, "reasoning"), "I'm thinking")
                self.assertEqual(calls_of(evs), [("get_weather", {"city": "Paris"})])

    def test_parallel_calls_and_trailing_newlines(self):
        text = ("I will check." + CALLS + 'get_weather' + ARGS + '{"city": "Paris"}'
                + CALLS + 'get_weather' + ARGS + '{"city": "Rome"}')
        for step in (1, 4, 10_000):
            with self.subTest(step=step):
                evs = self.read(text, step, tools=SCHEMA)
                self.assertEqual(calls_of(evs), [("get_weather", {"city": "Paris"}),
                                                 ("get_weather", {"city": "Rome"})])
                self.assertEqual(said(evs, "content"), "I will check.")

    def test_json_strings_with_braces_and_tag_text_stay_in_the_arguments(self):
        tools = [{"name": "run", "parameters": {"properties": {"code": {"type": "string"}}}}]
        code = 'print("a } [TOOL_CALLS] \\" b")'
        text = CALLS + "run" + ARGS + '{"code": ' + __import__("json").dumps(code) + "}" + "Done."
        for step in (1, 5, 10_000):
            with self.subTest(step=step):
                evs = self.read(text, step, tools=tools)
                self.assertEqual(calls_of(evs), [("run", {"code": code})])
                self.assertEqual(said(evs, "content"), "Done.")

    def test_stream_tools_announces_a_call_and_keeps_its_id(self):
        text = CALLS + 'get_weather' + ARGS + '{"city": "Paris"}' + "Done."
        evs = self.read(text, 1, tools=SCHEMA, stream_tools=True)
        self.assertEqual([e.kind for e in evs if e.kind.startswith("tool_")],
                         ["tool_start", "tool_args", "tool_call"])
        calls = [e for e in evs if e.kind == "tool_call"]
        self.assertEqual(evs[0].call.id, calls[0].call.id)
        self.assertEqual(calls[0].call.arguments, {"city": "Paris"})

    def test_a_call_of_undeclared_tool_or_with_no_tools_stays_text(self):
        text = CALLS + 'rm' + ARGS + '{"x": 1}'
        evs = self.read(text, 4, tools=SCHEMA)
        self.assertEqual(calls_of(evs), [])
        self.assertEqual(said(evs, "content"), text)
        p = NemochonkOutputParser(thinking=False, tools=None, declared_only=True)
        evs = p.feed(text) + p.finish()
        self.assertEqual(calls_of(evs), [])
        self.assertEqual(said(evs, "content"), text)

    def test_malformed_or_cut_calls_stay_text(self):
        broken = CALLS + 'get_weather' + ARGS + '{"city": "Par'
        evs = self.read(broken, 3, tools=SCHEMA)
        self.assertEqual(calls_of(evs), [])
        self.assertEqual(said(evs, "content"), broken)
        bad_json = CALLS + 'get_weather' + ARGS + '{city: Paris}' + "ok"
        evs = self.read(bad_json, 2, tools=SCHEMA)
        self.assertEqual(calls_of(evs), [])
        self.assertIn("get_weather", said(evs, "content"))

    def test_tool_result_markers_are_control_wrappers(self):
        for step in (1, 5, 10_000):
            evs = self.read("before" + RESULTS + "sunny" + RESULTS_END + "after", step)
            self.assertEqual(said(evs, "content"), "beforesunnyafter")

    def test_forced_call_opening(self):
        self.assertEqual(nemochonk_forced_call("<tool_call>\n<function=get_weather>\n"),
                         CALLS + "get_weather" + ARGS)
        self.assertEqual(nemochonk_forced_call("<tool_call>\n"), CALLS)
        self.assertIsNone(nemochonk_forced_call(None))
        evs = self.read(CALLS + "get_weather" + ARGS + '{"city": "Paris"}', 3, tools=SCHEMA,
                        stream_tools=True)
        self.assertEqual(calls_of(evs), [("get_weather", {"city": "Paris"})])


class EffortMapping(unittest.TestCase):
    def tearDown(self):
        frontend.use_family(None)

    def test_effort_kwargs_maps_into_low_high_max(self):
        frontend.use_family("nemochonk")
        for given, want in (("none", "low"), ("off", "low"), ("minimal", "low"), ("low", "low"),
                            ("medium", "high"), ("high", "high"), ("xhigh", "max"), ("max", "max")):
            with self.subTest(given=given):
                self.assertEqual(frontend.effort_kwargs(given), {"reasoning_effort": want})
        with self.assertRaises(ValueError):
            frontend.effort_kwargs("ludicrous")

    def test_template_kwargs_defaults_high_and_clamps(self):
        self.assertEqual(nemochonk_template_kwargs({}), {"reasoning_effort": "high"})
        self.assertEqual(nemochonk_template_kwargs({"reasoning_effort": "medium"}), {"reasoning_effort": "high"})
        self.assertEqual(nemochonk_template_kwargs({"reasoning_effort": "xhigh"}), {"reasoning_effort": "max"})
        self.assertEqual(nemochonk_template_kwargs({"enable_thinking": False}), {"reasoning_effort": "low"})
        self.assertEqual(nemochonk_effort_level(None), "high")
        self.assertEqual(nemochonk_effort_level("high"), "high")

    def test_clean_shared_defaults_accepts_nemochonk_efforts(self):
        for eff in ("none", "off", "minimal", "low", "medium", "high", "xhigh", "max"):
            self.assertEqual(clean_shared_defaults({"reasoning_effort": eff}, nemochonk=True),
                             {"reasoning_effort": eff})
        with self.assertRaises(ValueError):
            clean_shared_defaults({"reasoning_effort": "extreme"}, nemochonk=True)


class ServiceWiring(unittest.TestCase):
    def setUp(self):
        self.addCleanup(frontend.use_family, None)
        self.tok = NemoTokens()
        self.tpl = ChatTemplate(FULL_TEMPLATE)
        self.svc = Service(MockEngine(self.tok, "hi"), self.tok, self.tpl)
        self.chat = [{"role": "user", "content": "Hello."}]

    def test_parser_call_format_stop_tokens_and_ban_ids(self):
        self.assertEqual(self.svc.call_format, "nemochonk")
        self.assertIs(self.svc.parser_cls, NemochonkOutputParser)
        self.assertEqual(self.svc.stop_ids, {257})              # the GGUF's eos (</s>)
        self.assertEqual(self.svc.tool_call_ban_ids, (268,))    # [TOOL_CALLS]
        self.assertTrue(self.svc.openai_tools)
        self.assertEqual(self.svc.supported_reasoning_efforts(), ["low", "high", "max"])
        self.assertEqual(self.svc.effective_effort_position(), "start")
        info = self.svc.reasoning_effort_info()
        self.assertEqual((info["default_effort"], info["supported_efforts"]), ("high", ["low", "high", "max"]))

    def test_render_prompt_defaults_high_and_maps_efforts(self):
        for kwargs, effort in (({}, "high"), ({"reasoning_effort": "low"}, "low"),
                               ({"reasoning_effort": "medium"}, "high"),
                               ({"reasoning_effort": "high"}, "high"),
                               ({"reasoning_effort": "xhigh"}, "max"),
                               ({"reasoning_effort": "max"}, "max"),
                               ({"enable_thinking": False}, "low")):
            with self.subTest(kwargs=kwargs):
                text = self.svc.render_prompt(self.chat, None, kwargs)
                self.assertIn(f'[MODEL_SETTINGS]{{"reasoning_effort": "{effort}"}}[/MODEL_SETTINGS]', text)
                self.assertTrue(text.endswith("[INST]Hello.[/INST]"), text)

    def test_config_effort_is_the_default_when_the_request_names_none(self):
        self.svc.config_effort = "high"
        self.assertEqual(self.svc.reasoning_effort_info()["default_effort"], "high")
        text = self.svc.render_prompt(self.chat, None, {})
        self.assertIn('"reasoning_effort": "high"', text)

    def test_tools_are_rendered_with_their_function_wrapped(self):
        text = self.svc.render_prompt([{"role": "user", "content": "Weather?"}], [TOOL["function"]], {})
        self.assertIn('[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather"', text)
        self.assertIn("[/AVAILABLE_TOOLS]", text)

    def test_a_reply_runs_through_the_parser(self):
        self.svc.engine = MockEngine(self.tok, THINK + "thinking" + THINK_END + "Sunny."
                                     + CALLS + "get_weather" + ARGS + '{"city": "Paris"}' + EOS)
        ids, thinking, max_new = self.svc.prepare(self.chat, SCHEMA, {}, 128)
        self.assertTrue(thinking)
        evs = [e for k, e in self.svc.run(ids, thinking, SCHEMA, max_new, {}, threading.Event())
               if k == "event"]
        self.assertEqual(said(evs, "reasoning"), "thinking")
        self.assertEqual(said(evs, "content"), "Sunny.")
        self.assertEqual(calls_of(evs), [("get_weather", {"city": "Paris"})])

    def test_tool_choice_none_keeps_the_prefix_bans_the_opener_and_suppresses_calls(self):
        eng = RecordingEngine(self.tok, THINK + "plan" + THINK_END
                              + CALLS + "get_weather" + ARGS + '{"city": "Paris"}' + EOS)
        self.svc.engine = eng
        msgs = [{"role": "user", "content": "Weather?"}]
        ids, thinking, max_new = self.svc.prepare(msgs, [TOOL["function"]], {}, 256)
        self.assertIn("get_weather", self.tok.decode(ids))
        evs = [e for k, e in self.svc.run(ids, thinking, [TOOL["function"]], max_new, {},
                                          threading.Event(), suppress_tools=True) if k == "event"]
        self.assertEqual(eng.calls[0]["ids"], ids)
        self.assertEqual(eng.calls[0]["sampling"].get("logit_bias"), {268: -100.0})
        self.assertEqual(calls_of(evs), [])
        self.assertEqual(said(evs, "reasoning"), "plan")
        self.assertEqual(said(evs, "content").replace("", ""),
                         CALLS + "get_weather" + ARGS + '{"city": "Paris"}')

    def test_forced_call_through_run(self):
        force = self.svc.force_text("<tool_call>\n<function=get_weather>\n")
        self.assertEqual(force, CALLS + "get_weather" + ARGS)
        tok = self.tok

        class ForcedEngine(RecordingEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                self.calls.append({"ids": list(ids), "sampling": dict(sampling or {})})
                prompt = tok.decode(ids)
                reply = ('{"city": "Paris"}' if prompt.endswith(force) else THINK + "plan" + THINK_END) + EOS
                for t in tok.encode(reply, parse_special=True)[:max_new]:
                    yield t

        self.svc.engine = ForcedEngine(tok, "unused")
        ids, thinking, max_new = self.svc.prepare([{"role": "user", "content": "Weather?"}],
                                                  [TOOL["function"]], {}, 256, force=force)
        evs = [e for k, e in self.svc.run(ids, thinking, [TOOL["function"]], max_new, {},
                                          threading.Event(), force) if k == "event"]
        self.assertEqual(calls_of(evs), [("get_weather", {"city": "Paris"})])
        self.assertEqual(len(self.svc.engine.calls), 2)
        self.assertTrue(tok.decode(self.svc.engine.calls[1]["ids"]).endswith(force))


class AlwaysThinking(unittest.TestCase):
    """NemoChonk has no thinking-off mode: low still opens [THINK].  A client's disable_thinking request is mapped
    to low, but the server must still treat the reply as thinking so answer_room closes it before max_tokens."""

    class Engine(MockEngine):
        def __init__(self, tok):
            super().__init__(tok, "", max_context=32768)
            self.prompts = []

        def generate(self, ids, max_new, sampling, cancel, embeddings=None):
            self.prompts.append(list(ids))
            prompt = self.tok.decode(ids)
            text = "Final answer: 4" if prompt.endswith(THINK_END) else THINK + "thinking " * 1000
            for t in (self.tok.encode(text, parse_special=True) + self.tok.encode(EOS, parse_special=True))[:max_new]:
                if cancel.is_set():
                    return
                yield t

    def setUp(self):
        self.addCleanup(frontend.use_family, None)
        self.tok = NemoTokens()
        self.eng = self.Engine(self.tok)
        self.svc = Service(self.eng, self.tok, ChatTemplate(FULL_TEMPLATE))
        self.chat = [{"role": "user", "content": "2+2?"}]

    def reply(self, max_tokens):
        ids, thinking, max_new = self.svc.prepare(self.chat, None, {"enable_thinking": False}, max_tokens)
        self.assertTrue(thinking)
        done = None
        evs = []
        for kind, x in self.svc.run(ids, thinking, None, max_new, {}, threading.Event()):
            if kind == "event":
                evs.append(x)
            elif kind == "done":
                done = x
        return said(evs, "reasoning"), said(evs, "content"), done

    def test_disable_thinking_request_is_still_treated_as_thinking(self):
        ids, thinking, max_new = self.svc.prepare(self.chat, None, {"enable_thinking": False}, 128)
        self.assertTrue(thinking)
        self.assertEqual(max_new, 128)
        self.assertIn('[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]', self.tok.decode(ids))

    def test_short_task_cap_gets_answer_room_and_the_short_wrap(self):
        reasoning, content, done = self.reply(64)
        self.assertEqual(content, "Final answer: 4")
        self.assertEqual(done["finish"], "stop")
        # A second pass continues from the prefix with NemoChonk's own [/THINK] token (not the 16-token English wrap).
        self.assertEqual(len(self.eng.prompts), 2)
        self.assertTrue(self.tok.decode(self.eng.prompts[1]).endswith(THINK_END))
        self.assertLess(len(self.eng.prompts[1]) - len(self.eng.prompts[0]), 40)

    def test_template_cap_48_is_left_to_the_client_retry(self):
        reasoning, content, done = self.reply(48)
        self.assertEqual(content, "")
        self.assertEqual(done["finish"], "length")
        self.assertEqual(len(self.eng.prompts), 1)
        reasoning, content, done = self.reply(48 + 1024)
        self.assertEqual(content, "Final answer: 4")
        self.assertEqual(done["finish"], "stop")


class TemplateSelection(unittest.TestCase):
    def test_a_short_embedded_template_selects_the_bundled_full_template(self):
        tok = NemoTokens()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "chat_template.jinja").write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
            tpl = load_chat_template(p, tok)
            self.assertIn("[AVAILABLE_TOOLS]", tpl.source)
            self.assertIn("[TOOL_CALLS]", tpl.source)
            # a tokenizer that is not NemoChonk keeps its own template
            other = NemoTokens()
            other.pre = "qwen35"
            self.assertNotIn("[AVAILABLE_TOOLS]", load_chat_template(p, other).source)


if __name__ == "__main__":
    unittest.main()
