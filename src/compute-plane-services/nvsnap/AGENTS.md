# Working on nvsnap

Rules for anyone changing this tree, people and coding agents alike. The
root `AGENTS.md` applies too: commit messages, pull requests and public
content hygiene.

## Build and test

From `src/compute-plane-services/nvsnap`:

```bash
go build ./...
make test
go test -race ./internal/agent/ ./internal/webhook/
golangci-lint run --new-from-rev origin/main ./...
make check-docs
```

From the repository root, after adding or removing Go files:

```bash
bazel run //:gazelle -- src/compute-plane-services/nvsnap
bazel test //src/compute-plane-services/nvsnap/internal/agent:agent_test
```

`internal/agent/rbac_test.go` checks that the agent's ClusterRole in
`deploy/helm/nvsnap/templates/agent-rbac.yaml` allows every typed client call
the agent makes. Add the rule in the same change as the call.

## Writing docs

Write for a reader who wants an answer, not for a reviewer who wants every
caveat.

- **Lead with the answer.** The first screen says what the reader came for:
  what it does, the number, the command, the decision. Context, method and
  caveats come after it, or in the linked page that owns them.
- **Numbers in tables.** A result is a row: workload, cold, with nvsnap,
  speed-up. How it was measured goes below the table, once.
- **Say it once.** Each fact lives in one page; others link to it. Do not
  restate a design doc in the README or a runbook.
- **Short sentences, no hedging.** Cut "note that", "it is worth noting",
  "in order to", and qualifiers that change nothing. Keep a caveat only when
  it changes what the reader does.
- **Evidence stays, but out of the way.** Every number keeps its source
  (raw data, code path), in a footnote, a details section or the linked
  results file.
- **Delete what is stale** rather than annotating it.

## Capture and restore changes

These rules apply to any change that touches how an instance is captured,
admitted, held, frozen, dumped, restored or released: `internal/agent`
(checkpoint, restore, group, freeze, hold, companion, gpushare, CRIU files),
`internal/webhook` (placeholder admission), `docker/agent/gpushare`, and the
agent RBAC.

### Invariants

Every such change keeps these. Cite them by number in reviews.

1. Nothing a running engine depends on stops before the engine does.
   Companions (etcd, NATS, frontends) are held only once every GPU rank is
   suspended (`docs/design/STOP-THE-WORLD-CAPTURE.md`). An engine that loses
   a lease during a capture is saved while shutting down, and its restore
   finishes the shutdown.
2. One restore per pod. A member, companions included, is restored by
   exactly one group restore. Two leaders never share a member.
3. A capture restores only into an instance of the same shape: the same
   ranks, companions and replica count. Identical pod specs do not make two
   instances the same shape.
4. Admission does not depend on the order in which pods are deleted or
   recreated, or on API server latency. Test the bad order.
5. Fail closed. When the agent cannot decide (an API read fails, a member is
   missing, a count is unknown), the pod starts cold. A cold start is slow; a
   wrong restore is an outage.
6. Restored means serving. A restore returning does not prove it. The
   agent's automatic check after a capture only watches the restored pods
   stay ready; release validation (below) checks that the restored engine
   answers requests and keeps its leases.
7. Every hold, freeze, lock and claim is released or expires on every path:
   success, abort, timeout, cancellation and agent restart.

### Before coding

- Write the failing test first. The pull request shows it failing on the
  code before the change.
- Test the wiring, not only the helper. A helper test alone does not prove
  the change is used: add a wiring test that drives the production call
  site, and show it fails when that call site is removed or reordered. Show
  that a concurrency test fails without the lock, claim or precondition it
  is meant to prove.
- When a change alters what counts as an instance or a member, or the order
  of capture or restore steps, update the design doc under `docs/design/`
  first and get it reviewed.

### Adversarial review

Required before a capture or restore change is marked ready:

1. A reviewer who did not write the change (another agent, model or person)
   reviews it adversarially. Give the reviewer the diff, the goal and the
   invariants above, not your own conclusions.
2. Ask the reviewer to break the change, invariant by invariant: bad
   deletion orders, partial failures, timeouts, concurrent leaders, several
   replicas sharing companions, tens of ranks, slow or restarting agents,
   and clusters without optional APIs.
3. Fix each confirmed finding with a test, or answer it in the pull request
   with the reason it does not apply.
4. Summarize the review and its outcome in the pull request description.

### Validation before release

Unit tests do not prove capture and restore. Before releasing a build that
changes either:

- Run the group capture and restore conformance scenarios on a multi-node
  GPU cluster, including the lease scenario: an engine that stops when its
  companion stops answering. A fix for a regression shows the scenario
  failing on the build before the fix and passing on the fix.
- Capture a multi-node instance of a production-sized model, then run at
  least five restore cycles in place and one restore into a new instance.
  Each cycle ends with zero restarts after a soak and a correct answer.
- Cite the exact build with every result. A result from another build does
  not validate this one.
- In a bug fix, name the change that introduced the bug.

## In-process shim changes

These rules apply to code that runs inside the workload's own process:
`docker/agent/gpushare` (`gpushare.c`, `nvsnap_ibv.c`,
`nvsnap-gpu-suspend.c`) and anything else loaded with `LD_PRELOAD`. The shim
shares the application's fd table, memory, threads and driver objects, so a
mistake here corrupts the workload rather than failing a capture.

### Ownership invariants

Every shim change keeps these, as well as 1–7 above. Cite them by number.

- **8.** The shim touches only what it created. It never closes, `dup2`s over,
  writes to or frees an fd, socket, buffer, allocation or driver object the
  application created or can still reach, unless the application's own call
  asks for exactly that: an output such as the `wc` array of `ibv_poll_cq` or
  the pointer `cuMemAlloc` returns through, or a release such as the free
  behind the application's `cuMemFree`. Nothing the application did not ask
  for is ever changed. The one exception is the checkpoint itself: from
  `quiesce` until the process resumes, the checkpoint steps in
  `docs/design/GPUSHARE.md` may save, replace, free and recreate
  application-owned GPU state, under the gating and failure handling that
  document describes.
- **9.** A number is not an identity. Before acting on a recorded fd, handle or
  pointer, check that it still names the same object. For an fd that means
  the same open file description, proven with `kcmp(KCMP_FILE)` against an
  fd the shim holds; `st_dev` and `st_ino` are not enough, because reopening
  the same device gives the same pair. If identity can't be proven, treat it
  as not ours. The application may have closed it, and the kernel or driver
  may have reused the number for something else. A check proves identity
  only at the moment it runs: if application threads can still close or
  reuse the number before the action completes, the check is not enough.
  The shim's own duplicate is no safer: it lives in the same fd table, so
  the application can close it (for example with `close_range`) and reuse
  its number. If the application closes both numbers and reuses them for
  one new file, `kcmp` matches, but the file is not ours. So the reference
  that `kcmp` compares against must be one the application could not
  have closed at any time since the shim took it, for example a copy
  held outside the application's fd table. If the only reference is in
  the shared table, identity is not proven: treat the fd as not ours.
  Any fd action with an effect that cannot be taken back
  (a write, close, `dup2`/`dup3` over a number, `mmap`, an ioctl that
  changes state) runs only while no application thread can run. A check
  made after the action is not protection: the bytes or the close have
  already happened. Re-proving identity afterwards is acceptable only for
  actions with no effect outside the shim, such as reading shim-owned
  state, and a mismatch there is a failure of that step (invariant 11),
  never success.
- **10.** What the application has seen is the application's. Once it has polled a
  completion or a call has returned to it, the buffer, work request and
  result belong to the application. Restore never replays, reposts or
  rewrites them; it replays only work the application posted and has not
  yet seen complete.
- **11.** A failed step undoes only what it changed. When suspend, release or load
  fails part way, roll back exactly the objects that step changed. Leave
  the rest as the application had them, and allocate nothing new on a
  full device.
- **12.** Bounded and non-blocking. No lock is held across a call into the
  driver or the application unless it has a timeout. Fixed tables refuse
  a new entry when full and never overwrite an old one.
- **13.** Interpose as little as possible. Wrapping a new symbol (`getenv`,
  `close`, `dlopen` and the like) changes every process in every pod that
  loads the shim. It needs a design note in `docs/design/GPUSHARE.md` and
  its own adversarial review, and never arrives as the fix for a review
  finding.

### Hostile-application tests

The host suite under `tests/gpushare/host` runs against stub drivers that
behave the way we expect. A shim change also adds or extends cases where the
application misbehaves in the way the change is exposed to:

- closes an fd and gets the same number back for a socket or another device
  before suspend or restore;
- reuses a receive buffer immediately after polling its completion;
- calls into the same API from a second thread during quiesce, suspend or
  load;
- releases a handle or mapping it created, then creates another that gets
  the same value;
- forks, or exits, while the shim holds a lock.

For a bug fix, show each new case failing on the code before the change.
A case that guards behaviour the change must keep may pass before and after.

### Fixing a review finding

- Fix the finding with the narrowest change that closes it. If closing it
  needs a new mechanism, a new interposed symbol or a change in what the shim
  owns, stop: write the design note and get it reviewed first.
- For shim code, the adversarial review (above) runs before the pull request
  opens, with invariants 8–13 as the checklist, not after it.
- One owner at a time for the shim. Parallel fixes to `gpushare.c` or
  `nvsnap_ibv.c` on separate branches get one combined adversarial review
  before any of them merges.
