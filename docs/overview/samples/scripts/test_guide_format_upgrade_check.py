# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the layout of upgrade guides in the upgrade guide format.

See docs/dev/upgrade-guide-format.md. The overview table must match the output
of tools/scripts/upgrade-guide-glance.py.
"""

import importlib.util
import pathlib
import tempfile
import unittest

from test_recovery_upgrade_check import DOCS

REPO = DOCS.parent
NOTES = DOCS / "overview/release-notes"
GUIDES = [
    NOTES / "1.0.4-to-1.1.1-upgrade.md",
    NOTES / "1.1.0-to-1.1.1-upgrade.md",
]
GLANCE_TOOL = REPO / "tools/scripts/upgrade-guide-glance.py"


def load_glance():
    spec = importlib.util.spec_from_file_location("upgrade_guide_glance", GLANCE_TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


glance = load_glance()


class UpgradeGuideFormatChecks(unittest.TestCase):
    def sections(self, guide):
        return glance.read_page(guide)

    def test_overview_table_matches_the_stage_tables(self):
        for guide in GUIDES:
            with self.subTest(guide=guide.name):
                sections = self.sections(guide)
                self.assertEqual(
                    glance.glance(sections), glance.current_glance(sections),
                    f"Regenerate it: python3 tools/scripts/upgrade-guide-glance.py --update {guide.relative_to(REPO)}")

    def test_overview_comes_before_the_first_stage(self):
        for guide in GUIDES:
            with self.subTest(guide=guide.name):
                sections = self.sections(guide)
                overview = glance.glance_section(sections)
                self.assertIsNotNone(overview)
                first = glance.stages(sections)[0]
                self.assertLess(overview.line, first.line)
                procedure = [s for s in sections if s.procedure]
                self.assertTrue(all(overview.line < s.line for s in procedure))

    def test_every_procedure_section_with_commands_is_a_stage(self):
        for guide in GUIDES:
            for section in self.sections(guide):
                if section.procedure and section.has_command_block():
                    with self.subTest(guide=guide.name, section=section.title):
                        self.assertTrue(section.stage_rows(), "add a stage table under this heading")

    def test_each_stage_has_the_table_do_and_done_when(self):
        for guide in GUIDES:
            for stage in glance.stages(self.sections(guide)):
                with self.subTest(guide=guide.name, stage=stage.title):
                    rows = stage.stage_rows()
                    keys = [key for key, _ in rows]
                    # A row the guide does not answer is left out; the others keep their order.
                    self.assertEqual([key for key in glance.STAGE_KEYS if key in keys], keys)
                    self.assertIn("Applies when", keys)
                    self.assertTrue(all(value for _, value in rows))
                    self.assertNotIn("Not stated", " ".join(value for _, value in rows))
                    if "Recovery" in keys:
                        self.assertTrue(dict(rows)["Recovery"].startswith(glance.RECOVERY))
                    prose = stage.prose()
                    first = next(n for n, text in prose if text)
                    self.assertTrue(prose[[n for n, _ in prose].index(first)][1].startswith("| Item |"),
                                    "the stage table comes first under the heading")
                    labels = stage.labels()
                    do = [n for n, label in labels if label == "Do"]
                    done = [n for n, label in labels if label == "Done when"]
                    self.assertEqual(1, len(do))
                    self.assertEqual(1, len(done))
                    self.assertLess(do[0], done[0])
                    later = [n for n, _ in labels if n > done[0]]
                    end = later[0] if later else float("inf")
                    condition = [text for n, text in prose if done[0] < n < end and text]
                    self.assertTrue(condition, "'Done when' needs a condition before the next label")
                    manual = [n for n, label in labels if label == "Manual"]
                    self.assertTrue(all(n > done[0] for n in manual), "'Manual' comes after 'Done when'")
                    self.assertEqual([], stage.labels_next_to_lists(),
                                     "a label next to a list joins that list; put a paragraph between them")

    def test_overview_keeps_the_recovery_condition(self):
        self.assertEqual("Before", glance.recovery_cell("Before the recovery boundary."))
        self.assertEqual("After", glance.recovery_cell("After the recovery boundary. A rollback does not remove it."))
        self.assertEqual("Crosses, unless X ran; this stage is then after it",
                         glance.recovery_cell("Crosses the recovery boundary, unless X ran; this stage is then after it. More."))
        self.assertEqual("Crosses, unless [3. Expand](#3-expand) ran",
                         glance.recovery_cell("Crosses the recovery boundary, unless [3. Expand](#3-expand) ran. More."))

    def test_a_label_next_to_a_list_is_reported(self):
        page = "\n".join([
            "## 1. First", "", "- Do:", "", "- a step", "", "Text.", "", "```bash", "- not a list", "```", "",
            "- Done when:", "", "It works.", "", "- Manual: the output.", "",
        ])
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp, "guide.md")
            path.write_text(page)
            section = glance.read_page(path)[1]
        self.assertEqual([(3, "Do"), (13, "Done when"), (17, "Manual")], section.labels())
        self.assertEqual([3], section.labels_next_to_lists())

    def test_headings_inside_fenced_blocks_do_not_count(self):
        page = "\n".join([
            "## 1. First", "", "~~~bash", "# a shell comment", "~~~~", "",
            "## 2. Second", "", "````bash", "# another comment", "```", "````", "",
        ])
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp, "guide.md")
            path.write_text(page)
            sections = glance.read_page(path)
        self.assertEqual(["", "1. First", "2. Second"], [section.title for section in sections])
        self.assertTrue(all(section.procedure for section in sections[1:]))

    def test_no_stage_returns_before_the_recovery_boundary(self):
        for guide in GUIDES:
            with self.subTest(guide=guide.name):
                crossed = False
                for stage in glance.stages(self.sections(guide)):
                    position = glance.recovery_position(dict(stage.stage_rows()).get("Recovery", ""))
                    if crossed:
                        self.assertNotEqual("Before", position, stage.title)
                    crossed = crossed or position in ("Crosses", "After")


if __name__ == "__main__":
    unittest.main()
