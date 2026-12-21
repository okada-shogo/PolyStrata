"""Tests for setup.py's NemoChonk Nano 95B A7B Preview family: its pinned AtomicChat IQ2_M file, the full
Mistral/NemoChonk chat template written over the GGUF's short embedded one, reasoning_effort default high, the
one-card/one-request notes, strata_inspect recognition and the catalog's SCAFFOLD status.

    python -m unittest tools.test_setup_nemochonk
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
from tools import test_setup_glm as glm_tests  # noqa: E402

FAM = setup.FAMILIES["nemochonk"]
FILE = "NemoChonk-Nano-95B-A7B-Preview-IQ2_M.gguf"
REV = "33135485d074dfb14ae97e65f0c42b35b320fa89"
SIZE = 34709497440
SHA = "c2dd934ffc6a39a110ba631eacce42eba028d86d7238b731d33153f4380ebd02"
FULL_TEMPLATE = ROOT / "serve" / "nemochonk_chat_template.jinja"


class Pins(unittest.TestCase):
    def test_the_file_and_repository(self):
        self.assertEqual(list(setup.family_models("nemochonk")), ["IQ2_M"])
        self.assertEqual(FAM["hf"], f"https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/{REV}/"
                                    "NemoChonk-Nano-95B-A7B-Preview-IQ2_M/")
        self.assertRegex(FAM["hf"], r"/resolve/[0-9a-f]{40}/")
        self.assertEqual((setup.model_file(FAM, "IQ2_M", 1), setup.model_shards(FAM, "IQ2_M")), (FILE, 1))
        self.assertEqual(FAM["sha256"], {FILE: (SIZE, SHA)})
        d = FAM["models"]["IQ2_M"]
        self.assertAlmostEqual(SIZE / 1e9, d["download_gb"], delta=0.05)
        self.assertLess(d["arena_gb"], d["download_gb"])
        self.assertEqual(d["ram_gb"], round(setup.poly_ram_need(d, 8.0)))
        self.assertIs(FAM["one_card"], True)
        self.assertIs(FAM["one_request"], True)
        self.assertIs(FAM["vision"], False)

    def test_its_architecture_and_template(self):
        self.assertEqual(setup.POLY_GGUF_ARCHS["nemochonk"], ("nemochonk",))
        self.assertEqual(FAM["chat_template"], "serve/nemochonk_chat_template.jinja")
        self.assertTrue((ROOT / FAM["chat_template"]).is_file())
        src = FULL_TEMPLATE.read_text(encoding="utf-8")
        for marker in ("[AVAILABLE_TOOLS]", "[MODEL_SETTINGS]", "[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]"):
            self.assertIn(marker, src)
        self.assertIn("default('high', true)", src)

    def test_strata_inspect_recognises_arch_and_poly_rows(self):
        import strata_inspect as SI
        self.assertEqual(SI.POLY_ARCHS["nemochonk"], FAM["title"])
        kind, sentence = SI.verdict({"arch": "nemochonk"}, {})
        self.assertEqual(kind, "family")
        self.assertIn("NemoChonk Nano 95B A7B Preview", sentence)
        self.assertIn("--gguf-dir", sentence)
        rows = SI.poly_rows()
        self.assertEqual(rows["nemochonk/IQ2_M"]["archs"], ["nemochonk"])
        self.assertEqual(rows["nemochonk/IQ2_M"]["files"], [FILE])
        self.assertEqual(rows["nemochonk/IQ2_M"]["pins"][FILE], [SIZE, SHA])
        table = json.loads((ROOT / "data" / "gguf_fingerprints.json").read_text(encoding="utf-8"))
        self.assertEqual(table["nemochonk/IQ2_M"], rows["nemochonk/IQ2_M"])

    def test_the_catalog_keeps_it_scaffold_until_end_to_end_is_verified(self):
        from serve import models
        self.assertEqual(models.BACKENDS["nemochonk"], "nemochonk")
        self.assertIn("nemochonk", models.SCAFFOLD)
        self.assertIn("not yet verified end-to-end", models.SCAFFOLD["nemochonk"])
        self.assertIn("TODO", (ROOT / "serve" / "models.py").read_text(encoding="utf-8"))
        g = {"backend": models.BACKENDS["nemochonk"], "runnable": False}
        self.assertFalse(g["runnable"])


class Main(unittest.TestCase):
    setUp, tearDown, main = glm_tests.Main.setUp, glm_tests.Main.tearDown, glm_tests.Main.main

    def test_install(self):
        self.downloads, self.runs, self.verified = [], [], []
        code, out, cfg = self.main(family="nemochonk", ram=64.0, vram=8188 / 1024)
        self.assertEqual(code, 0, out)
        self.assertEqual(self.downloads, [FAM["hf"] + FILE])
        self.assertEqual(self.verified, [(FILE, SIZE, SHA)])
        self.assertEqual([Path(r[1]).name for r in self.runs], ["strata_tokenizer.py"])
        pack = self.t / "data" / "packs" / "nemochonk-iq2_m"
        tpl = pack / "tokenizer" / "chat_template.jinja"
        self.assertTrue(tpl.is_file())
        self.assertEqual(tpl.read_text(encoding="utf-8"), FULL_TEMPLATE.read_text(encoding="utf-8"))
        self.assertIn("chat template", out)
        args = cfg["args"]
        self.assertEqual(Path(args[args.index("--model") + 1]), self.t / "models" / "nemochonk-IQ2_M" / FILE)
        self.assertEqual(args[args.index("--max-context") + 1], "32768")
        self.assertEqual(Path(args[args.index("--expert-profile") + 1]), pack / "expert-profile.txt")
        for flag in ("--draft-model", "--tail-skip", "--prompt-batch", "--kv", "--vision", "--batch"):
            self.assertNotIn(flag, args)
        self.assertEqual(cfg["model_name"], "nemochonk-nano-95b-a7b-preview-iq2_m")
        self.assertEqual(cfg["display_name"], "NemoChonk Nano 95B A7B Preview IQ2_M")
        self.assertEqual(cfg["reasoning_effort"], "high")
        self.assertEqual(cfg["parallel"], 1)
        self.assertNotIn("vision", cfg)
        self.assertNotIn("mtp", cfg)

    def test_parallel_is_refused_as_one_request_only(self):
        self.downloads, self.runs, self.verified = [], [], []
        code, out, cfg = self.main(["--parallel", "2"], family="nemochonk", ram=64.0, vram=8188 / 1024)
        self.assertEqual(code, 0, out)
        self.assertIn("one request at a time", out)
        self.assertEqual(cfg["parallel"], 1)

    def test_two_cards_fall_back_to_one(self):
        self.downloads, self.runs, self.verified = [], [], []
        code, out, cfg = self.main(["--gpus", "0,1"], family="nemochonk", ram=64.0, vram=8188 / 1024, n_gpus=2)
        self.assertEqual(code, 0, out)
        self.assertIn("runs on one card so far", out)
        self.assertNotIn("layer_split", cfg)
        self.assertNotIn("--layer-split", cfg["args"])

    def test_a_custom_reasoning_effort_is_kept(self):
        self.downloads, self.runs, self.verified = [], [], []
        code, out, cfg = self.main(family="nemochonk", ram=64.0, vram=8188 / 1024)
        self.assertEqual(code, 0, out)
        cfg_path = self.t / "strata-nemochonk-iq2_m.json"
        saved = json.loads(cfg_path.read_text())
        saved["reasoning_effort"] = "high"
        cfg_path.write_text(json.dumps(saved))
        code, out, cfg = self.main(family="nemochonk", ram=64.0, vram=8188 / 1024)
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(cfg_path.read_text())["reasoning_effort"], "high")

    def test_an_existing_full_template_is_not_written_again(self):
        self.downloads, self.runs, self.verified = [], [], []
        code, out, _ = self.main(family="nemochonk", ram=64.0, vram=8188 / 1024)
        self.assertEqual(code, 0, out)
        self.assertIn("chat template", out)
        self.downloads, self.runs, self.verified = [], [], []
        code, out, _ = self.main(family="nemochonk", ram=64.0, vram=8188 / 1024)
        self.assertEqual(code, 0, out)
        self.assertEqual(self.downloads, [])
        self.assertNotIn("chat template", out)


if __name__ == "__main__":
    unittest.main()
