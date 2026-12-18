"""NemoChonk scaffolding: its embedded chat template, catalog entry and tekken-num3 pre-tokenizer.

    python -m unittest serve.test_nemochonk

NemoChonk (architecture "nemochonk") is recognised and its GGUF metadata/tensors are validated, but the strata-poly
compute path is not implemented yet; these tests cover the non-compute pieces that are real.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import strata_tokenizer as ST  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "nemochonk_chat_template.jinja"


class Template(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
