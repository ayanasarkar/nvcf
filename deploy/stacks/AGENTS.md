# AGENTS.md - Deployment Stacks

## Purpose

This subtree owns the Helmfile stacks and their release inventories. Read
[`INVENTORY.md`](INVENTORY.md) before adding, removing, or changing a chart,
container image, hook image, operator-created image, or downloadable stack
resource.

## Stack Boundaries

- `self-managed/` owns the NVCF control-plane stack.
- `nvcf-compute-plane/` owns the NVCF compute-plane stack.
- `observability/` owns shared observability infrastructure.
- Each stack owns its own `release-inventory.yaml` and release asset.
- Each stack releases from its own `release-deploy/stacks/<stack>/vX.Y`
  branch and advances its trains independently. All three started at `1.0.0`.
- Each stack has its own documentation tree (`docs/self-managed/`,
  `docs/compute-plane/`, `docs/observability/`) published as a Fern tab. One
  docs release selector records the qualified combination. Shared pages live
  in `docs/overview/`. Follow `docs/dev/docs-editions.md` for docs releases.
- Do not reference another stack's Helmfile state from an inventory config.
- Keep a dependency in the stack that installs or creates it.
- Follow the nearest nested `AGENTS.md` when it adds stack-specific guidance.

## Stack Versions

A stack's version comes only from the `VERSION` file in its directory, not
from commit or pull request titles. The stacks never run semantic-release, so
a breaking `!` title such as `feat(stack)!:` does not make a major release.

- A branch cut releases the train named in `VERSION` and opens a pull request
  that bumps `VERSION` on `main` to the next minor (`X.Y+1.0`). Release
  branches only add patches.
- Nothing bumps a stack's major automatically. Without a `VERSION` change, a
  breaking change ships in the next minor train.

### Breaking stack changes

A change is breaking when an existing install cannot take it as an ordinary
upgrade. Examples include a one-way data or schema migration, a new major
version of a pinned chart or service, and a removed or renamed setting.

For a breaking change, compare `VERSION` with the highest major the stack has
already released or cut. Count both stable tags and release branches: a train
can be cut before its first stable tag exists, and `main` has already moved
to that train's next minor by then.

```bash
stack=self-managed   # or nvcf-compute-plane, observability
tags=$(git ls-remote --tags --refs origin "deploy/stacks/$stack/v*") &&
branches=$(git ls-remote --heads origin "release-deploy/stacks/$stack/v*") &&
printf '%s\n%s\n' "$tags" "$branches" \
  | grep -E '/v[0-9]+\.[0-9]+(\.[0-9]+)?$' \
  | sed -E 's|.*/v([0-9]+)\..*|\1|' | sort -n | tail -1   # highest cut major
cat "deploy/stacks/$stack/VERSION"                       # next train
```

If either `git ls-remote` fails, the command prints nothing. Fix the error and
run it again; never decide from a partial result.

- If the major in `VERSION` is higher than the highest cut major, an earlier
  change already bumped it. Leave `VERSION` alone.
- Otherwise, set `VERSION` to the next major (`M+1.0.0`, where `M` is the
  highest cut major) in the same pull request. For example, with a `v2.0`
  branch cut and `VERSION` at `2.1.0`, set `VERSION` to `3.0.0`.

Branch cuts are manual and can land while a breaking pull request is open.
For example, `VERSION` is already `2.0.0`, so the pull request leaves it alone,
and then `v2.0` is cut and `main` moves to `2.1.0` before it merges. Run the
check when you review a breaking stack change, and again on the rebased branch
right before it merges. If a train was cut in between, raise `VERSION` before
merging.

See "Release branches" in
[`docs/dev/github-release-process.md`](../../docs/dev/github-release-process.md).

## Dependency Changes

For every dependency change:

1. Update the owning Helmfile, chart values, or stack configuration.
2. Give an optional release an explicit condition and inventory render profile.
3. Update the owning stack's `release-inventory.yaml`.
4. Add registry and repository overrides for images that customers must mirror.
   Declare every image registry and repository in the stack's
   `environments/base.yaml`, with no literal default in a `.gotmpl` file.
   `TestStackImageSources` in `tools/docs-version-sync` enforces this.
5. Record images that do not appear in rendered Kubernetes `image` fields.
6. Update the artifact classification in `docs/version-catalog/main.yaml`.
7. If the change alters which trains of another stack this stack works with,
   whether the minimum is raised, lowered, or a train entry changes, update
   the `compatibility:` block in `docs/version-catalog/main.yaml` in the same
   change (for example `compute-plane: "1.2+"`). It generates
   `docs/overview/compatibility-matrix.md`.
8. Run the stack tests and the inventory and documentation checks described in
   [`INVENTORY.md`](INVENTORY.md).
9. After the stack release publishes its inventory asset, update the catalog
   and generated manifest in a documentation sync change.

A dependency is not fully distributed when the released inventory or generated
manifest omits one of its charts, images, or downloadable resources.

## Required and Optional Artifacts

- Mark an artifact `required` when the default stack installation needs it to
  become ready or perform its baseline function.
- Mark an artifact `optional` when only an optional feature, provider, add-on,
  or non-default mode needs it.
- An artifact used only by an optional release remains optional for the stack.
- List a customer-provided prerequisite as a prerequisite, not as a distributed
  stack artifact.

## Validation

Run from the repository root unless a command says otherwise:

```bash
make -C deploy/stacks/self-managed test
make -C deploy/stacks/nvcf-compute-plane test-local
make -C deploy/stacks/observability test
go test -C tools/docs-version-sync ./...
NVCF_IMAGE_CATALOG_E2E=1 go test -C tools/docs-version-sync -run '^(TestStackImageSources|TestStackImageSourcesReportsEachFailure)$' -count=1
go run -C tools/docs-version-sync . --target main
./tools/ci/check-doc-version-sync
./tools/ci/check-docs
git diff --check
```

Do not hand-edit generated blocks in `docs/overview/manifest.md`,
`docs/overview/compatibility-matrix.md`, or any other generated block under
the product docs trees. The CI check
against the latest released inventory is warn-only for now. Generated-document
consistency remains blocking. Treat a release-drift warning as follow-up work
and keep the local checks clean for a dependency change.
