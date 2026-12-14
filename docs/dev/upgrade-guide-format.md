# Upgrade guide format

Self-hosted upgrade guides under `docs/overview/release-notes/` give each
stage of the procedure the same layout. The operator then finds the same
information in the same place in each stage. The 1.0.4 to 1.1.1 and 1.1.0 to
1.1.1 guides use this format. Use it for later upgrade guides.

## Stages

The procedure is the set of numbered second-level sections, such as
`## 3. Drain pending work`. Inside the procedure:

- A numbered section without lower headings is one stage.
- A numbered section with lower headings has one stage for each lowest
  heading that does work. The text above the first lower heading stays
  where it is.

Sections outside the procedure, such as `## What changes`,
`## Troubleshooting` and `## Rollback boundary`, are reference material and do
not use the format. A conditional stage stays at its place in the procedure.

## A stage

````markdown
### Apply the dependency stage

| Item | This stage |
| --- | --- |
| Applies when | Always. |
| Interruption | Cassandra restarts one pod at a time. |
| If it fails | Investigate each failed job before you continue. Do not disable hooks. |
| Recovery | Crosses the recovery boundary. The migrations add columns, and a rollback does not remove them. |

- Do:

(the explanation and the commands of the stage)

- Done when:

(the completion condition that the guide states)

- Manual: the `nodetool status` and `get jobs` output.
````

The stage table comes first under the heading. Its rows:

| Row | Content |
| --- | --- |
| Applies when | Required. `Always.`, or a condition the operator can check. |
| Interruption | The services the stage stops or restarts. For a stage that only reads, write `None.` and what the commands do. |
| If it fails | The action that the guide gives when the stage fails. |
| Recovery | Starts with `Before the recovery boundary`, `Crosses the recovery boundary` or `After the recovery boundary`. A condition can follow in the same sentence, and the overview shows it. |

The recovery boundary is the first stage that a return to the previous
packages does not undo. No stage after it is before it.

`- Do:` and `- Done when:` are list items of their own, with a blank line
before and after. `Do:` holds the explanation and the commands. `Done when:`
holds the condition that completes the stage. Add a `- Manual:` item after it
only when a person reads output to decide, and name that output. Keep the
stage content outside the list item, so the command blocks keep their
indentation. Do not put a label next to another list: Markdown joins the two
lists. Put a paragraph between them.

## Rules

- Take every statement from the guide or from the pages and stack
  inventories it relies on. A guide that names the releases that change,
  such as a `What changes` table, answers which services a stage rolls. A
  statement that the guide makes for the whole upgrade, such as "stop and
  use your reviewed recovery procedure" under `Rollback boundary`, answers
  `If it fails` for each stage that changes the installation.
- When the guide does not answer a row other than `Applies when`, leave the
  row out. Do not write
  `Not stated`. List the open rows in the Pull Request for the guide owners.
- Do not split, merge, reorder or edit a command block. When a block applies
  and checks together, `Done when:` names the condition and the block stays
  in `Do:`.
- Keep the text of each heading. Other pages and tests link to the anchors.
- Do not give a duration unless the guide has a measured value.

## Stages at a glance

Each guide has a `## Stages at a glance` section before the first procedure
section. It has one short paragraph and a table with one row for each stage.
The table is generated from the stage tables; do not edit it by hand:

```bash
python3 tools/scripts/upgrade-guide-glance.py --update docs/overview/release-notes/<guide>.md
```

A row that a stage leaves out shows as an empty cell.

## Tests

`docs/overview/samples/scripts/test_guide_format_upgrade_check.py` lists the
guides in the format. It fails when the overview differs from the generated
table, when a procedure section with commands has no stage table, or when a
stage misses `Do:` or `Done when:`. Add a new guide to its `GUIDES` list.
`tools/ci/check-docs` runs it:

```bash
python3 -m unittest discover -s docs/overview/samples/scripts -p 'test_*_upgrade_check.py'
```
