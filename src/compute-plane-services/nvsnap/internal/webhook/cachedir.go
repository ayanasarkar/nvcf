/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// cachedir mode (the "ember" cache-reuse path) — capture/restore of a
// single canonical cache+model directory, mounted directly with NO
// overlayfs.
//
// Idea: redirect every JIT/compile cache an engine writes (torch
// inductor, triton, deep_gemm, sgl_kernel, flashinfer, NIM TRT engines)
// PLUS the model (HF_HOME) into ONE canonical path — m.CacheDir, e.g.
// "/opt/nvsnap" — set IDENTICALLY at capture and restore. Path
// consistency is what lets the engine reuse prebuilt kernels instead of
// recompiling (DeepSeek graph capture 379s→38s when the path matches).
//
//   - Capture pod (no restore-from): inject the env vars + an emptyDir
//     at m.CacheDir. The engine populates it; the agent (cachedir mode)
//     captures ONLY that dir as the rox PVC root.
//   - Restore pod (CaptureMethod=="cachedir"): mount the rox read-only
//     at m.CacheDir (model stays RO — the big part, never copied), shadow
//     the cache subtree <CacheDir>/cache with a writable emptyDir seeded
//     by a nvsnap-seed-cache init container (cp from the rox), prewarm the
//     rox tree into page cache with a nvsnap-prewarm init container, and run
//     the pod's own command untouched. No shim: a cachedir restore is a warm
//     cold-start of THIS pod, so its entrypoint runs exactly as authored.
//
// Why the writable cache shadow (ember rule #3, verified): engines write
// JIT/log/lock files into the cache at startup — flashinfer opens
// $HOME/.cache/flashinfer/<ver>/flashinfer_jit.log at import, which
// hard-crashes (OSError [Errno 30] Read-only file system) on a pure-RO
// mount. "Whatever path HOME points to must be writable." The cache is
// small (SGLang JIT ~56 MB, NIM ~1.5 GB) so the seed copy is cheap; the
// model (<CacheDir>/model, HF_HOME) is large and read-only safe (rule #4)
// so it stays RO-mounted from the rox. No overlayfs anywhere — the
// writable layer is a plain emptyDir shadow-mount.

package webhook

import (
	"context"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strings"

	corev1 "k8s.io/api/core/v1"

	"go.opentelemetry.io/otel/attribute"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/tracing"
)

const (
	// cacheDirVolumeName is the rox PVC (restore) / emptyDir (capture)
	// mounted at m.CacheDir.
	cacheDirVolumeName = "nvsnap-cachedir"
	// CacheDirVolumeName is cacheDirVolumeName for the agent, which
	// captures a fallback pod's cachedir from it (criu_fallback.go).
	CacheDirVolumeName = cacheDirVolumeName

	// cacheRWVolumeName is the writable emptyDir that shadows the cache
	// subtree (<CacheDir>/cache) on restore. The rox is RO, but the
	// engine writes JIT/log/lock files into the cache at startup
	// (flashinfer_jit.log → EROFS on a pure-RO mount, verified). A
	// seed-cache init container copies the rox's cache subtree into this
	// emptyDir, then the main container mounts it RW over <CacheDir>/cache
	// — same path as capture (compile-cache reuse) AND writable. The
	// model (<CacheDir>/model) stays RO from the rox (never copied).
	// See ember-cache-env.md "On a shared read-only (ROX) store".
	cacheRWVolumeName = "nvsnap-cache-rw"

	// cacheSeedSrcPath is where the seed-cache init container mounts the
	// rox (RO) to copy the cache subtree from.
	cacheSeedSrcPath = "/nvsnap-cachedir-src"
	// cacheSeedDstPath is where the seed-cache init container mounts the
	// writable emptyDir to copy into.
	cacheSeedDstPath = "/nvsnap-cache-rw"
)

// cacheEnvEntry is one templated env var: a Name and a Value carrying
// {root}/{cache}/{model} placeholders resolved against m.CacheDir.
type cacheEnvEntry struct{ Name, Value string }

// defaultCacheEnvTemplate is the built-in cache+model env set, used when
// no ConfigMap template is mounted (Mutator.CacheEnvFile empty/absent or
// unreadable). Fail-safe: a missing or garbled ConfigMap never breaks
// admission — we silently fall back to this.
//
//   - cache subtree (<root>/cache): writable, seed-copied at restore.
//     Only the compile caches point here (CachedirCompileDirs), never HOME: a
//     pod's HOME holds its credentials, and the cache is seeded into
//     pods of other namespaces.
//   - model (<root>/model): large + read-only safe, RO-mounted, never
//     seed-copied. NIM_CACHE_PATH (NIM profile + TRT engines) and HF_HOME
//     share it (NIM writes ngc/, HF writes hub/ — no collision). Keeping
//     them OUT of <root>/cache is what stops the seed-copy from dragging
//     the whole model into the writable emptyDir every restore.
//   - switches: VLLM_ENABLE_STARTUP_PLAN makes vLLM (0.27+) persist its
//     KV-memory profiling result under VLLM_CACHE_ROOT/startup_plan, so
//     a warm boot skips the memory measurement and the CUDA-graph memory
//     estimation pass. Off by default upstream; a stale plan is ignored
//     by fingerprint and free-memory checks, so it is safe to force on.
//     Anything the engine can write to disk should land in the cache.
func defaultCacheEnvTemplate() []cacheEnvEntry {
	return []cacheEnvEntry{
		{"TORCHINDUCTOR_CACHE_DIR", "{cache}/torchinductor"},
		{"TRITON_CACHE_DIR", "{cache}/.triton/cache"},
		{"VLLM_CACHE_ROOT", "{cache}/.cache/vllm"},
		{"VLLM_ENABLE_STARTUP_PLAN", "1"},
		{"CUDA_CACHE_PATH", "{cache}/.nv/ComputeCache"},
		{"NIM_CACHE_PATH", "{model}"},
		{"HF_HOME", "{model}"},
	}
}

// CachedirCompileDirs are the compile caches by env name, each at its
// place under the cachedir: the only names an env template may point into
// the cachedir outside its model subtree, and the only subtrees the CRIU
// fallback captures. HOME, and any other home, config or data path, never
// points there: an engine or its user keeps credentials there (.netrc,
// .ssh, .aws, .config, the Hugging Face token), and the cache is captured
// and seeded into pods of other namespaces.
var CachedirCompileDirs = map[string]string{
	"TORCHINDUCTOR_CACHE_DIR": "cache/torchinductor", "TRITON_CACHE_DIR": "cache/.triton/cache",
	"VLLM_CACHE_ROOT": "cache/.cache/vllm", "CUDA_CACHE_PATH": "cache/.nv/ComputeCache",
}

// cacheEnvSafe reports whether e, resolved under root, may be set: HOME
// never; a path in the cachedir outside its model subtree only for a
// compile cache at its own place.
func cacheEnvSafe(e corev1.EnvVar, root string) bool {
	if e.Name == "HOME" {
		return false
	}
	rel, err := filepath.Rel(root, e.Value)
	if !filepath.IsAbs(e.Value) || err != nil || rel == ".." || strings.HasPrefix(rel, "../") {
		return true
	}
	return cachedirPathSafe(e.Name, filepath.ToSlash(rel))
}

// cachedirPathSafe reports whether env name may point at rel, a path in
// the cachedir volume: in the model subtree (never captured nor seeded),
// or a compile cache at its own place.
func cachedirPathSafe(name, rel string) bool {
	under := func(rel, d string) bool { return rel == d || strings.HasPrefix(rel, d+"/") }
	d := CachedirCompileDirs[name]
	return under(rel, "model") || d != "" && under(rel, d)
}

// expandEnvRefs expands s as the kubelet expands a container's env value:
// $(NAME) of a name in defined is its value, $$ is $, and anything else,
// an undefined name included, stays as written.
func expandEnvRefs(s string, defined map[string]string) string {
	out, _ := expandEnv(s, defined)
	return out
}

// expandEnv is expandEnvRefs, and whether s refers to a name not in
// defined (an escaped $$( is not a reference).
func expandEnv(s string, defined map[string]string) (string, bool) {
	var b strings.Builder
	missing := false
	unclosed := false // no ')' after this point: no reference can close
	for i := 0; i < len(s); i++ {
		if s[i] != '$' || i+1 == len(s) {
			b.WriteByte(s[i])
			continue
		}
		switch {
		case s[i+1] == '$':
			b.WriteByte('$')
			i++
		case s[i+1] == '(' && !unclosed:
			end := strings.IndexByte(s[i+2:], ')')
			if end < 0 {
				unclosed = true
				b.WriteByte('$')
				continue
			}
			ref := s[i : i+3+end]
			if v, ok := defined[ref[2:len(ref)-1]]; ok {
				b.WriteString(v)
			} else {
				b.WriteString(ref)
				missing = true
			}
			i += 2 + end
		default:
			b.WriteByte('$')
		}
	}
	return b.String(), missing
}

// CachedirDenial is an env var (or the working directory, "workingDir")
// that points into the cachedir volume where a credential may be kept:
// Path is in the volume, relative to it and slash-separated.
type CachedirDenial struct{ Name, Path string }

// CachedirEnvDenied judges, with CachedirJudge, the env of each container
// of pod mounting the cachedir volume as the kubelet will set it (each
// value expanded against the entries before it) and its working
// directory. A credential an engine keeps at a denied path would be
// captured and seeded into pods of other namespaces: admission gives no
// cachedir to a pod with one.
//
// A value from a reference (valueFrom, envFrom: a Secret, a ConfigMap, a
// pod field) is not known here and is not judged, nor what refers to it;
// the capture judges the values the processes run with
// (CachedirJudge, agent cachedirDenials).
func CachedirEnvDenied(pod *corev1.Pod) []CachedirDenial {
	var out []CachedirDenial
	cs := append(append([]corev1.Container{}, pod.Spec.InitContainers...), pod.Spec.Containers...)
	for i := range cs {
		c := &cs[i]
		if len(CachedirMounts(c)) == 0 {
			continue
		}
		defined := map[string]string{}
		env := make([]corev1.EnvVar, 0, len(c.Env))
		for _, e := range c.Env {
			if e.ValueFrom != nil {
				delete(defined, e.Name) // unknown: a reference to it stays as written
				env = append(env, corev1.EnvVar{Name: e.Name, ValueFrom: e.ValueFrom})
				continue
			}
			v := expandEnvRefs(e.Value, defined)
			defined[e.Name] = v
			env = append(env, corev1.EnvVar{Name: e.Name, Value: v})
		}
		// The kubelet passes the working directory to the runtime as written.
		out = append(out, CachedirJudge(c.VolumeMounts, env, c.WorkingDir)...)
	}
	return out
}

// CachedirMounts returns c's mounts of the cachedir volume.
func CachedirMounts(c *corev1.Container) []corev1.VolumeMount {
	var mounts []corev1.VolumeMount
	for _, vm := range c.VolumeMounts {
		if vm.Name == cacheDirVolumeName {
			mounts = append(mounts, vm)
		}
	}
	return mounts
}

// CachedirJudge is the one rule, at admission and at capture: the value
// each env name ends with (a path list, split) and the working directory
// (one path) of a container, given all of its mounts, that lands in the
// cachedir volume other than where cachedirPathSafe allows. A path lands
// on the deepest mount holding it, at that mount's subtree: its subPath,
// or its subPathExpr expanded from the env as the kubelet expands it. A
// path on a cachedir mount whose subtree cannot be resolved (it refers to
// a name whose last binding is not known: ValueFrom, or none) denies. A
// binding with ValueFrom is a value not known here, and is not judged.
func CachedirJudge(mounts []corev1.VolumeMount, env []corev1.EnvVar, workingDir string) []CachedirDenial {
	final, order := map[string]corev1.EnvVar{}, []string{}
	for _, e := range env {
		if _, ok := final[e.Name]; !ok {
			order = append(order, e.Name)
		}
		final[e.Name] = e
	}
	known := map[string]string{} // final bindings whose value is known
	for n, e := range final {
		if e.ValueFrom == nil {
			known[n] = e.Value
		}
	}
	resolved := make([]corev1.VolumeMount, len(mounts))
	for i, vm := range mounts {
		resolved[i] = vm
		if vm.SubPathExpr != "" {
			sub, missing := expandEnv(vm.SubPathExpr, known)
			resolved[i].SubPath, resolved[i].SubPathExpr = sub, ""
			if missing {
				resolved[i].SubPathExpr = vm.SubPathExpr // unresolved
			}
		}
	}
	var out []CachedirDenial
	judge := func(name, p string) {
		rel, in, known := inCachedirVolume(resolved, p)
		switch {
		case !known:
			out = append(out, CachedirDenial{Name: name, Path: "(subtree unresolved)"})
		case in && !cachedirPathSafe(name, rel):
			out = append(out, CachedirDenial{Name: name, Path: rel})
		}
	}
	for _, n := range order {
		if final[n].ValueFrom != nil {
			continue // not known here; the capture judges the process's value
		}
		for _, p := range filepath.SplitList(final[n].Value) {
			judge(n, p)
		}
	}
	judge("workingDir", workingDir)
	return out
}

// inCachedirVolume maps p, an absolute path in a container, to its path
// in the cachedir volume (slash-separated) when the deepest of mounts
// holding it, the last of equals, is of the cachedir volume; known is
// false when that mount's subtree is unresolved.
func inCachedirVolume(mounts []corev1.VolumeMount, p string) (rel string, in, known bool) {
	if !filepath.IsAbs(p) {
		return "", false, true
	}
	p = filepath.Clean(p)
	var deepest *corev1.VolumeMount
	var r string
	for i := range mounts {
		mp := filepath.Clean(mounts[i].MountPath)
		d, err := filepath.Rel(mp, p)
		if err != nil || d == ".." || strings.HasPrefix(d, "../") || deepest != nil && len(mp) < len(filepath.Clean(deepest.MountPath)) {
			continue
		}
		deepest, r = &mounts[i], d
	}
	switch {
	case deepest == nil || deepest.Name != cacheDirVolumeName:
		return "", false, true
	case deepest.SubPathExpr != "":
		return "", true, false
	}
	return filepath.ToSlash(filepath.Join(deepest.SubPath, r)), true, true
}

// parseCacheEnvTemplate parses `NAME=value` lines (blank lines and lines
// starting with # are skipped). Returns nil if no valid entry is found, so
// the caller falls back to the built-in default.
func parseCacheEnvTemplate(data string) []cacheEnvEntry {
	out := make([]cacheEnvEntry, 0, strings.Count(data, "\n")+1)
	for line := range strings.SplitSeq(data, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		k = strings.TrimSpace(k)
		if !ok || k == "" {
			continue
		}
		out = append(out, cacheEnvEntry{Name: k, Value: strings.TrimSpace(v)})
	}
	return out
}

// resolveCacheEnv resolves a template against `root` (m.CacheDir): the
// cache subtree at <root>/cache, the model at <root>/model. Set IDENTICALLY
// at capture and restore — path consistency is the whole point.
func resolveCacheEnv(tmpl []cacheEnvEntry, root string) []corev1.EnvVar {
	rep := strings.NewReplacer(
		"{cache}", filepath.Join(root, "cache"),
		"{model}", filepath.Join(root, "model"),
		"{root}", root,
	)
	out := make([]corev1.EnvVar, 0, len(tmpl))
	for _, e := range tmpl {
		out = append(out, corev1.EnvVar{Name: e.Name, Value: filepath.Clean(rep.Replace(e.Value))})
	}
	return out
}

// cacheDirEnvVars returns the built-in default cache+model env set rooted
// at `root`. Kept as a free function for the no-ConfigMap path and tests;
// the Mutator method cacheEnvVars layers the ConfigMap override on top.
func cacheDirEnvVars(root string) []corev1.EnvVar {
	return resolveCacheEnv(defaultCacheEnvTemplate(), root)
}

// cacheEnvVars resolves the cache+model env set for a CAPTURE pod from the
// mounted ConfigMap template (Mutator.CacheEnvFile) when present, else the
// built-in default. Fail-safe: any read/parse problem → default, never an
// admission failure. The injected result is also (filtered) stamped into
// the manifest at capture as the per-checkpoint single source of truth;
// restore replays from the manifest, never from this file again.
func (m *Mutator) cacheEnvVars(root string) []corev1.EnvVar {
	tmpl := defaultCacheEnvTemplate()
	if m.CacheEnvFile != "" {
		if b, err := os.ReadFile(m.CacheEnvFile); err == nil {
			if parsed := parseCacheEnvTemplate(string(b)); len(parsed) > 0 {
				tmpl = parsed
			}
		}
	}
	var kept []corev1.EnvVar
	for _, e := range resolveCacheEnv(tmpl, root) {
		if cacheEnvSafe(e, root) {
			kept = append(kept, e)
		} else {
			m.logger().WithField("name", e.Name).Warn("cachedir: the env template points a variable into the cache other than a compile cache at its place; not setting it")
		}
	}
	return kept
}

// sortedEnvVars converts a stamped CacheEnv map into a name-sorted env
// slice — deterministic patch order for the restore replay.
func sortedEnvVars(env map[string]string) []corev1.EnvVar {
	names := make([]string, 0, len(env))
	for k := range env {
		names = append(names, k)
	}
	sort.Strings(names)
	out := make([]corev1.EnvVar, 0, len(names))
	for _, k := range names {
		out = append(out, corev1.EnvVar{Name: k, Value: env[k]})
	}
	return out
}

// cacheDirCapturePatches injects the cache/model env vars and an emptyDir
// at m.CacheDir onto a CAPTURE pod (one with no restore-from). The engine
// writes its caches + model there; the agent's cachedir capture grabs the
// whole dir as the rox PVC root. No-op when cachedir mode is off or the
// main-container index is out of range.
func (m *Mutator) cacheDirCapturePatches(pod *corev1.Pod) []PatchOp {
	return m.cacheDirCapturePatchesFor(pod, false)
}

// cacheDirCapturePatchesFor is cacheDirCapturePatches with the opt-in
// label check skipped for an elected leader, which is chosen by the
// election rather than by the chart author.
func (m *Mutator) cacheDirCapturePatchesFor(pod *corev1.Pod, elected bool) []PatchOp {
	// With CRIU capture a pod is captured whole; no cachedir capture runs.
	if m.CacheDir == "" || m.CRIUCapture {
		return nil
	}
	// Opt-in only: inject the cachedir capture plumbing into pods explicitly
	// labeled for capture (nvsnap.io/capture: "true"), matching the rootfs
	// capture watcher. Un-labeled pods (system/infra, helm-chart miniservice,
	// anything not meant for capture) are left untouched. See CaptureLabel.
	if !elected && pod.Labels[CaptureLabel] != "true" {
		return nil
	}
	return m.cacheDirPatches(pod)
}

// fallbackCacheDirPatches is the cachedir of a fallback pod of a CRIU
// cluster whose model is not in a model volume (criu_fallback.go): the
// decoration a labelled pod gets without CRIU, with the model under the
// cachedir, and the fallback's capture and seed. The configuration is
// opted in already, so no label is needed.
//
// A model path the workload points at storage of its own (HF_HOME on its
// model-cache claim, say) is kept: the fallback pod then reads and
// downloads its model where it would without nvsnap, as a pod under CRIU
// does. Only the model is left out of the cachedir then; its other caches
// still go there.
func (m *Mutator) fallbackCacheDirPatches(pod *corev1.Pod, fb CRIUFallback) []PatchOp {
	if m.CacheDir == "" || m.MainContainer < 0 || m.MainContainer >= len(pod.Spec.Containers) {
		return nil
	}
	main := pod.Spec.Containers[m.MainContainer]
	patches := m.cacheDirPatchesKeeping(pod, m.ownModelEnv(pod, &main))
	if patches == nil {
		return nil
	}
	return append(patches, m.fallbackPatches(pod, &main, fb)...)
}

// ownModelEnv names the model-path variables of the cachedir env (HF_HOME,
// NIM_CACHE_PATH by default) whose value in main, the one the container
// gets (the last entry of the name), is a literal path on a persistent
// volume of the pod (a claim or a host path) mounted there and not under
// the cachedir. Any other value is not kept, and the cachedir holds the
// model then, as before:
//   - a path in the image's own filesystem, or on an emptyDir;
//   - a value from a reference, or with $(VAR) expansion, which admission
//     cannot resolve;
//   - a path the cachedir's own mounts would hide: one of them (its root,
//     or its cache or model directory) holds the path and lies over the
//     persistent mount. A claim mounted inside the cachedir lies over the
//     cachedir's emptyDir, as a nested mount lies over its parent, and is
//     kept.
func (m *Mutator) ownModelEnv(pod *corev1.Pod, main *corev1.Container) map[string]bool {
	var own map[string]bool
	for _, e := range m.cacheEnvVars(m.CacheDir) {
		// A root given with a trailing slash classifies as its clean form.
		if classifyCacheEnv(e, path.Clean(m.CacheDir)) != envModelPath {
			continue
		}
		var last *corev1.EnvVar
		for i := range main.Env {
			if main.Env[i].Name == e.Name {
				last = &main.Env[i]
			}
		}
		if last == nil || last.ValueFrom != nil || strings.Contains(last.Value, "$(") {
			continue
		}
		if at, ok := persistentMountOf(pod, main, last.Value); !ok || m.cacheDirHides(path.Clean(last.Value), at) {
			continue
		}
		if own == nil {
			own = map[string]bool{}
		}
		own[e.Name] = true
	}
	return own
}

// pathUnder reports whether clean path p is base or inside it.
func pathUnder(p, base string) bool {
	return p == base || strings.HasPrefix(p, strings.TrimSuffix(base, "/")+"/")
}

// cacheDirHides reports whether a mount the cachedir adds (its root, and
// its cache and model directories) holds clean path p and lies over at, the
// pod's own mount holding p: a mount lies over every mount above it, and
// the cachedir adds none where the pod mounts its own.
func (m *Mutator) cacheDirHides(p, at string) bool {
	root := path.Clean(m.CacheDir)
	for _, mp := range []string{root, path.Join(root, cacheSubdir), path.Join(root, "model")} {
		if pathUnder(p, mp) && !pathUnder(at, mp) {
			return true
		}
	}
	return false
}

// persistentMountOf returns the clean mount path of the mount of c that
// holds absolute path p, and whether it is a persistent volume claim or a
// host path: the deepest of c's mounts that holds p decides, as a nested
// mount hides its parent's storage.
func persistentMountOf(pod *corev1.Pod, c *corev1.Container, p string) (string, bool) {
	if !path.IsAbs(p) {
		return "", false
	}
	p = path.Clean(p)
	var deepest *corev1.VolumeMount
	for i := range c.VolumeMounts {
		vm := &c.VolumeMounts[i]
		if pathUnder(p, path.Clean(vm.MountPath)) && (deepest == nil || len(path.Clean(vm.MountPath)) > len(path.Clean(deepest.MountPath))) {
			deepest = vm
		}
	}
	if deepest == nil {
		return "", false
	}
	for _, v := range pod.Spec.Volumes {
		if v.Name == deepest.Name {
			return path.Clean(deepest.MountPath), v.PersistentVolumeClaim != nil || v.HostPath != nil
		}
	}
	return "", false
}

// cacheDirPatches injects the cache/model env vars and an emptyDir at
// m.CacheDir into the main container; nil when it cannot or need not.
func (m *Mutator) cacheDirPatches(pod *corev1.Pod) []PatchOp {
	return m.cacheDirPatchesKeeping(pod, nil)
}

// cacheDirPatchesKeeping is cacheDirPatches without the variables in keep,
// which the main container keeps as it sets them.
func (m *Mutator) cacheDirPatchesKeeping(pod *corev1.Pod, keep map[string]bool) []PatchOp {
	if m.MainContainer < 0 || m.MainContainer >= len(pod.Spec.Containers) {
		return nil
	}
	// A model already served from a cluster model cache (NVCA rewrites the
	// pod's model volume to its read-only claim) is left alone: the
	// cachedir env would point the engine at a second download and the
	// capture would hold a second copy of the model next to that claim.
	if modelServedFromClusterCache(pod) {
		m.logger().WithField("pod", pod.Namespace+"/"+pod.Name).Info("cachedir: model served from a cluster model cache; not injecting the capture cachedir")
		return nil
	}
	main := pod.Spec.Containers[m.MainContainer]

	// Idempotency: if the cache volume/mount is already present (re-admit,
	// or the workload pre-wired it), don't double-inject.
	for _, vm := range main.VolumeMounts {
		if vm.Name == cacheDirVolumeName || vm.MountPath == m.CacheDir {
			return nil
		}
	}

	var envs []corev1.EnvVar // what the patch sets: the template less what the pod keeps
	for _, e := range m.cacheEnvFor(m.CacheDir+"/cache", m.CacheDir+"/model") {
		if !keep[e.Name] {
			envs = append(envs, e)
		}
	}
	subdirs := m.cacheDirSubdirMounts(&main)
	// Judged as the pod will run: its env and mounts, then the patch's.
	probe := pod.DeepCopy()
	pc := &probe.Spec.Containers[m.MainContainer]
	pc.Env = append(pc.Env, envs...)
	pc.VolumeMounts = append(pc.VolumeMounts, corev1.VolumeMount{Name: cacheDirVolumeName, MountPath: m.CacheDir})
	for _, p := range subdirs {
		pc.VolumeMounts = append(pc.VolumeMounts, p.Value.(corev1.VolumeMount)) //nolint:forcetypeassert // cacheDirSubdirMounts adds mounts
	}
	if denied := CachedirEnvDenied(probe); len(denied) > 0 {
		names := make([]string, 0, len(denied))
		for _, d := range denied {
			names = append(names, d.Name)
		}
		m.logger().WithFields(map[string]any{"pod": pod.Namespace + "/" + pod.Name, "env": names}).
			Warn("cachedir: the pod points env into the cache other than a compile cache at its place; not injecting the cachedir")
		return nil
	}
	patches := make([]PatchOp, 0, 5+len(envs))
	if pod.Spec.Volumes == nil {
		patches = append(patches, PatchOp{Op: "add", Path: "/spec/volumes", Value: []any{}})
	}
	if main.VolumeMounts == nil {
		patches = append(patches, PatchOp{
			Op:    "add",
			Path:  fmt.Sprintf("/spec/containers/%d/volumeMounts", m.MainContainer),
			Value: []any{},
		})
	}
	if main.Env == nil {
		patches = append(patches, PatchOp{
			Op:    "add",
			Path:  fmt.Sprintf("/spec/containers/%d/env", m.MainContainer),
			Value: []any{},
		})
	}

	patches = append(patches, PatchOp{
		Op:   "add",
		Path: "/spec/volumes/-",
		Value: corev1.Volume{
			Name:         cacheDirVolumeName,
			VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}},
		},
	}, PatchOp{
		Op:    "add",
		Path:  fmt.Sprintf("/spec/containers/%d/volumeMounts/-", m.MainContainer),
		Value: corev1.VolumeMount{Name: cacheDirVolumeName, MountPath: m.CacheDir},
	})
	for _, e := range envs {
		patches = append(patches, appendEnv(m.MainContainer, e))
	}
	patches = append(patches, subdirs...)
	return patches
}

// cacheDirSubdirMounts mounts <CacheDir>/cache and <CacheDir>/model of the
// cachedir emptyDir into the main container as subPath mounts. An emptyDir
// starts empty, and NIM refuses to start when NIM_CACHE_PATH does not exist
// ("Unable to read from NIM_CACHE_PATH", dev1 2026-09-28). The kubelet
// creates a subPath directory before the container starts, with the mode of
// the volume's root: world-writable for an emptyDir, so an engine of any
// user can write there.
//
// This replaces an init container that ran mkdir in the workload's image:
// that borrowed the image's limits, and an image without a shell, or built
// for another architecture, crash-looped in the init. A mount runs nothing.
func (m *Mutator) cacheDirSubdirMounts(main *corev1.Container) []PatchOp {
	var patches []PatchOp
	for _, sub := range []string{cacheSubdir, "model"} {
		path := filepath.Join(m.CacheDir, sub)
		taken := false
		for _, vm := range main.VolumeMounts {
			taken = taken || filepath.Clean(vm.MountPath) == path
		}
		if taken {
			continue // the pod mounts its own volume there
		}
		patches = append(patches, PatchOp{Op: "add", Path: fmt.Sprintf("/spec/containers/%d/volumeMounts/-", m.MainContainer),
			Value: corev1.VolumeMount{Name: cacheDirVolumeName, MountPath: path, SubPath: sub}})
	}
	return patches
}

// tryL2CacheDir injects a cachedir RESTORE: the rox PVC mounted
// read-only at m.CacheDir directly (no overlayfs), the cache/model env
// vars set identically to capture, a nvsnap-seed-cache init container
// that copies the cache subtree into a writable emptyDir, and, when
// prewarm is on (storage profile default, or the pod's NVSNAP_PREWARM), a
// nvsnap-prewarm init container that reads the tree into the page cache.
// The pod's command is left as authored (cacheDirRestorePatches). Returns
// (patches, nil) on success and (nil, ErrNotFound) when the rox isn't
// Bound (caller falls back to L1).
func (m *Mutator) tryL2CacheDir(ctx context.Context, pod *corev1.Pod, hash string, manifest checkpointstore.Manifest) ([]PatchOp, error) {
	ctx, span := tracing.Tracer().Start(ctx, "webhook.cachedir_restore")
	defer span.End()
	span.SetAttributes(attribute.String("nvsnap.hash", checkpointstore.ShortHash(hash)))

	if m.CacheDir == "" {
		return nil, fmt.Errorf("cachedir restore: Mutator.CacheDir not configured")
	}
	if m.MainContainer < 0 || m.MainContainer >= len(pod.Spec.Containers) {
		return nil, fmt.Errorf("MainContainer index %d out of range (have %d containers)",
			m.MainContainer, len(pod.Spec.Containers))
	}
	// Resolve the rox PVC (ErrNotFound = not Bound → caller falls to L1).
	pm, err := m.L2Backend.Mount(ctx, hash, cacheDirVolumeMeta(m.CacheDir, pod.Namespace))
	if err != nil {
		return nil, err
	}
	// Cache/model env: REPLAYED from the manifest (the per-checkpoint
	// single source of truth), verbatim, so the paths match exactly what
	// the capture pod ran with regardless of any later ConfigMap edit.
	// Fall back to recomputing from CacheDir for pre-v0.1.0 cachedir
	// captures that predate the stamped CacheEnv. NOTE: never read the
	// live ConfigMap here; that would reintroduce the path-drift the
	// stamp exists to prevent.
	var envs []corev1.EnvVar
	if len(manifest.CacheEnv) > 0 {
		envs = sortedEnvVars(manifest.CacheEnv)
	} else {
		envs = cacheDirEnvVars(m.CacheDir)
	}
	return m.cacheDirRestorePatches(pod, pm.Volume, envs)
}

// cacheDirVolumeMeta is the L2 mount request for the cachedir rox.
func cacheDirVolumeMeta(cacheDir, namespace string) checkpointstore.VolumeMeta {
	return checkpointstore.VolumeMeta{
		Name:      cacheDirVolumeName,
		MountPath: cacheDir,
		Type:      "cachedir",
		Namespace: namespace,
	}
}

// cacheDirRestorePatches builds the cachedir restore decoration around a
// rox volume: the rox mounted read-only at m.CacheDir, a writable emptyDir
// shadowing the cache subtree seeded from the rox, the page-cache prewarm,
// and the cache env. The volume may name a claim that does not exist yet
// (an election follower); nothing here checks the cluster.
func (m *Mutator) cacheDirRestorePatches(pod *corev1.Pod, roxVol corev1.Volume, envs []corev1.EnvVar) ([]PatchOp, error) {
	if m.MainContainer < 0 || m.MainContainer >= len(pod.Spec.Containers) {
		return nil, fmt.Errorf("MainContainer index %d out of range (have %d containers)",
			m.MainContainer, len(pod.Spec.Containers))
	}
	roxVol.Name = cacheDirVolumeName
	if roxVol.PersistentVolumeClaim != nil {
		roxVol.PersistentVolumeClaim.ReadOnly = true
	}

	main := pod.Spec.Containers[m.MainContainer]
	for _, vm := range main.VolumeMounts {
		if vm.Name == cacheDirVolumeName || vm.MountPath == m.CacheDir {
			return nil, nil // already wired
		}
	}

	patches := make([]PatchOp, 0, 11+len(envs))
	if pod.Spec.Volumes == nil {
		patches = append(patches, PatchOp{Op: "add", Path: "/spec/volumes", Value: []any{}})
	}
	if main.VolumeMounts == nil {
		patches = append(patches, PatchOp{
			Op:    "add",
			Path:  fmt.Sprintf("/spec/containers/%d/volumeMounts", m.MainContainer),
			Value: []any{},
		})
	}
	if main.Env == nil {
		patches = append(patches, PatchOp{
			Op:    "add",
			Path:  fmt.Sprintf("/spec/containers/%d/env", m.MainContainer),
			Value: []any{},
		})
	}

	// Volumes:
	//   - roxVol: rox PVC (RO) — the captured cache+model tree.
	cacheRWVol := corev1.Volume{Name: cacheRWVolumeName, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}
	vols := []corev1.Volume{roxVol, cacheRWVol}
	for i := range vols {
		patches = append(patches, PatchOp{Op: "add", Path: "/spec/volumes/-", Value: vols[i]})
	}
	// Main-container mounts. Order matters for nested paths: rox at
	// <CacheDir> first (model RO), then the writable emptyDir shadowing
	// <CacheDir>/cache (the JIT cache, RW). The model under
	// <CacheDir>/model stays read-only from the rox.
	cacheSub := filepath.Join(m.CacheDir, "cache")
	for _, vm := range []corev1.VolumeMount{
		{Name: cacheDirVolumeName, MountPath: m.CacheDir, ReadOnly: true},
		{Name: cacheRWVolumeName, MountPath: cacheSub},
	} {
		patches = append(patches, PatchOp{
			Op:    "add",
			Path:  fmt.Sprintf("/spec/containers/%d/volumeMounts/-", m.MainContainer),
			Value: vm,
		})
	}

	// Two reader steps, shared with the model-volume branch (reader_steps.go):
	// the seed copies the rox's cache subtree into the writable emptyDir so
	// the compile caches are present at the same path and writable, and the
	// sweep reads the rox tree, model included, into the page cache ahead of
	// the engine. The model is never copied; it stays read-only from the rox.
	// Both run as root: the rox files are root-owned (the engine wrote them at
	// capture), so a non-root image user cannot even stat them; cp -a keeps
	// that ownership and the chmod opens the per-pod scratch copy to whatever
	// UID the engine runs as. Whether the sweep runs is a property of the
	// volume (70B A/B in docs/results/PREWARM-2026-09.md): the storage profile decides, and
	// the pod's own NVSNAP_PREWARM=0/1 wins.
	rox := volumeAt{Volume: cacheDirVolumeName, Path: cacheSeedSrcPath}
	inits := []corev1.Container{seedStep("nvsnap-seed-cache", &main, rox, "cache", volumeAt{Volume: cacheRWVolumeName, Path: cacheSeedDstPath}, "", "restore cache", rootPosture, false)}
	if sweep, ok := m.sweepStep("nvsnap-prewarm", &main, rox, rootPosture); ok {
		inits = append(inits, sweep)
	}
	patches = m.withHelperVolume(pod, appendInits(pod, patches, inits...))

	// NOTE: do NOT set HF_HUB_OFFLINE here. It only suppresses benign HF
	// negative-cache (.no_exist) warnings, but vLLM's arg_utils keys off
	// HF_HUB_OFFLINE to rewrite --model from the repo-id to the resolved
	// local snapshot path (engine/arg_utils.py: "when use hf offline,
	// replace model ... to local model path"). Capture (cold, online) keeps
	// the repo-id, so offline-at-restore changes the model string ->
	// different vLLM torch.compile config_hash -> compile-cache MISS ->
	// ~20s recompile every restore (gpt-oss-120b, 2026-06-19). The warnings
	// are harmless; the recompile is not. Leave offline unset so capture and
	// restore compute the same config_hash and the compile cache is reused.
	for _, e := range envs {
		patches = append(patches, appendEnv(m.MainContainer, e))
	}

	// The command is left exactly as authored. The old shim rewrite exec'd
	// the CAPTURED pod's argv, which for the bash-wrapper convention was the
	// idle sleep, so the restored pod seeded 2.2GB and then exited without
	// serving (dev1, 2026-09-24). Nothing here needs a wrapper.
	// No securityContext, SYS_ADMIN or seccomp changes: this path only adds
	// volumes, mounts, env and a copying init container.
	return patches, nil
}

// prewarmChunkBytes is the read unit of the sweep: 256 MiB, 16 dd blocks
// of 16 MiB, so a handful of multi-gigabyte safetensors still spread over
// every reader.
const prewarmChunkBytes = 256 << 20

// nvcaModelVolumeName is the volume NVCA gives a container function's
// model; when its source is a PersistentVolumeClaim the model comes from
// the NVCA model cache.
const nvcaModelVolumeName = "model-data"

// modelServedFromClusterCache reports whether the pod's model volume is a
// claim rather than pod-local storage.
func modelServedFromClusterCache(pod *corev1.Pod) bool {
	for i := range pod.Spec.Volumes {
		v := &pod.Spec.Volumes[i]
		if v.Name == nvcaModelVolumeName && v.PersistentVolumeClaim != nil {
			return true
		}
	}
	return false
}
