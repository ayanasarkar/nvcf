#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate the "Stages at a glance" table of a self-hosted upgrade guide.

    upgrade-guide-glance.py PAGE...           print the table of each page
    upgrade-guide-glance.py --update PAGE...  write the table into each page

A stage is a heading inside a numbered procedure section (`## 1. ...`) whose
own text starts with a stage table. The table has the rows Applies when,
Interruption, If it fails and Recovery, in that order; a row that the guide
cannot answer is left out, and its cell in the overview stays empty. The generated table has one row for
each stage, in page order. See docs/dev/upgrade-guide-format.md.

The docs check uses Python 3 already, so this tool uses the Python 3 standard
library only. It reads the pages and writes only with --update.
"""
import argparse
import pathlib
import re
import sys

STAGE_KEYS = ("Applies when", "Interruption", "If it fails", "Recovery")
RECOVERY = (
    "Before the recovery boundary",
    "Crosses the recovery boundary",
    "After the recovery boundary",
)
GLANCE_TITLE = "Stages at a glance"
GLANCE_HEADER = (
    "| Stage | Applies when | Interruption | Recovery boundary |",
    "| --- | --- | --- | --- |",
)
PROCEDURE = re.compile(r"^\d+\. ")
# Each label is a list item of its own; a Manual: item holds its text on the same line.
STAGE_LABEL = re.compile(r"^- (?:(Do|Done when):|(Manual): .*)$")
LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s")
HEADING = re.compile(r"^(#{1,6}) (.*\S)\s*$")
FENCE = re.compile(r"^(`{3,}|~{3,})")


class Section:
    """A heading and the lines up to the next heading."""

    def __init__(self, level, title, line, procedure):
        self.level, self.title, self.line, self.procedure = level, title, line, procedure
        self.body = []  # (line number, text, inside a fenced block)

    @property
    def slug(self):
        text = self.title.replace("`", "").lower()
        text = re.sub(r"[^a-z0-9 _-]", "", text)
        return re.sub(r"\s+", "-", text.strip())

    def prose(self):
        return [(number, text.strip()) for number, text, fenced in self.body if not fenced]

    def labels(self):
        """Do, Done when and Manual label lines, as (line number, label), in page order."""
        found = []
        for number, text in self.prose():
            match = STAGE_LABEL.match(text)
            if match:
                found.append((number, match.group(1) or match.group(2)))
        return found

    def labels_next_to_lists(self):
        """Label lines whose nearest non-blank neighbor is a list item.

        Markdown joins such a label to that list, so the list renders differently.
        """
        body = [(number, text, fenced) for number, text, fenced in self.body if text.strip()]
        found = []
        for index, (number, text, fenced) in enumerate(body):
            if fenced or not STAGE_LABEL.match(text.strip()):
                continue
            neighbors = body[index - 1:index] + body[index + 1:index + 2]
            if any(not n_fenced and LIST_ITEM.match(n_text) for _, n_text, n_fenced in neighbors):
                found.append(number)
        return found

    def has_command_block(self):
        return any(fenced for _, _, fenced in self.body)

    def stage_rows(self):
        """Rows of the stage table, as (key, value), in page order."""
        rows = []
        for _, text in self.prose():
            if text.startswith("|") and text.endswith("|"):
                cells = [cell.strip() for cell in text.strip("|").split("|", 1)]
                if len(cells) == 2 and cells[0] in STAGE_KEYS:
                    rows.append((cells[0], cells[1]))
        return rows


def read_page(path):
    """Split a page into sections. Headings inside fenced blocks do not count."""
    sections = [Section(0, "", 0, False)]
    fence, procedure = None, False
    for number, raw in enumerate(pathlib.Path(path).read_text().split("\n"), 1):
        stripped = raw.strip()
        if fence is None and FENCE.match(stripped):
            fence = FENCE.match(stripped).group(0)
            sections[-1].body.append((number, raw, True))
            continue
        if fence is not None:
            # A fence closes with a run of the same character at least as long.
            if stripped.startswith(fence) and stripped.strip(fence[0]) == "":
                fence = None
            sections[-1].body.append((number, raw, True))
            continue
        match = HEADING.match(raw)
        if match:
            level, title = len(match.group(1)), match.group(2)
            if level <= 2:
                procedure = level == 2 and bool(PROCEDURE.match(title))
            sections.append(Section(level, title, number, procedure))
            continue
        sections[-1].body.append((number, raw, False))
    return sections


def stages(sections):
    return [s for s in sections if s.procedure and s.stage_rows()]


def recovery_position(value):
    for prefix in RECOVERY:
        if value.startswith(prefix):
            return prefix.split(" ")[0]
    return ""


def recovery_cell(value):
    """The position, with any condition that the first Recovery sentence adds."""
    position = recovery_position(value)
    if not position:
        return ""
    rest = value[len(position + " the recovery boundary"):]
    return position + first_sentence(rest).rstrip(".")


def first_sentence(text):
    """Text up to the first ". " outside a Markdown link."""
    depth = 0
    for index, char in enumerate(text):
        if char in "[(":
            depth += 1
        elif char in ")]":
            depth = max(depth - 1, 0)
        elif text.startswith(". ", index) and depth == 0:
            return text[:index]
    return text


def glance(sections):
    rows = list(GLANCE_HEADER)
    for stage in stages(sections):
        fields = dict(stage.stage_rows())
        rows.append("| [{}](#{}) | {} | {} | {} |".format(
            stage.title, stage.slug, fields.get("Applies when", ""),
            fields.get("Interruption", ""), recovery_cell(fields.get("Recovery", ""))))
    return rows


def glance_section(sections):
    return next((s for s in sections if s.level == 2 and s.title == GLANCE_TITLE), None)


def current_glance(sections):
    """The table under the overview heading, as written in the page."""
    section = glance_section(sections)
    if section is None:
        return None
    return [text for _, text in section.prose() if text.startswith("|")]


def update(path):
    sections = read_page(path)
    section = glance_section(sections)
    if section is None:
        raise SystemExit(f"{path}: add a '## {GLANCE_TITLE}' heading before the first procedure section")
    lines = pathlib.Path(path).read_text().split("\n")
    table = [n for n, text, fenced in section.body if not fenced and text.strip().startswith("|")]
    new = glance(sections)
    if table:
        lines[table[0] - 1:table[-1]] = new
    else:
        text = [n for n, body, _ in section.body if body.strip()]
        after = text[-1] if text else section.line
        lines[after:after] = ["", *new]
    pathlib.Path(path).write_text("\n".join(lines))


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pages", nargs="+", metavar="PAGE")
    parser.add_argument("--update", action="store_true", help="write the table into each page")
    args = parser.parse_args(argv)
    for page in args.pages:
        if args.update:
            update(page)
        else:
            if len(args.pages) > 1:
                print(f"{page}:")
            print("\n".join(glance(read_page(page))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
