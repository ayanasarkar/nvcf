package agent

import (
	"bytes"
	"context"
	"errors"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/mux"
	"github.com/sirupsen/logrus"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace/noop"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

const (
	hostileNetrc = "machine hub login u password NETRC-SECRET"
	hostileToken = "hf_TOKEN-SECRET"
)

// peerGet calls one of the peer API's checkpoint handlers as a peer would.
func peerGet(h http.HandlerFunc, id, path string) (code int, body string) {
	target := "/v1/checkpoints/" + id
	if path != "" {
		target += "?path=" + url.QueryEscape(path)
	}
	req := mux.SetURLVars(httptest.NewRequestWithContext(context.Background(), http.MethodGet, target, http.NoBody), map[string]string{"id": id})
	rec := httptest.NewRecorder()
	h(rec, req)
	return rec.Code, rec.Body.String()
}

// writeCapture lays out capture id under the agent's checkpoint directory:
// the manifest (raw JSON) and the tree's files.
func writeCapture(t *testing.T, a *Agent, id, manifest string, files map[string]string) {
	t.Helper()
	dir := filepath.Join(a.config.CheckpointDir, id)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	for rel, body := range files {
		p := filepath.Join(dir, webhook.FallbackCaptureTree, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, webhook.FallbackManifestFile), []byte(manifest), 0o644); err != nil {
		t.Fatal(err)
	}
}

// An upgraded peer serves a cachedir capture only as the receiving side
// would accept it: a formatless (legacy HOME) capture is withheld from
// the manifest, listing and file requests, and so is a file the
// capture's manifest does not list.
func TestHostile_PeerAPIWithholdsWhatTheReaderRefuses(t *testing.T) {
	kernel := "kernel"
	for name, tc := range map[string]struct {
		manifest string
		files    map[string]string
		planted  string
	}{
		"formatless capture": {
			manifest: `{"files":[{"path":"cache/.netrc","size":42}]}`,
			files:    map[string]string{"cache/.netrc": hostileNetrc},
			planted:  "cache/.netrc",
		},
		"file the manifest does not list": {
			manifest: `{"format":"compile-caches","files":[{"path":"cache/torchinductor/k.py","size":6}]}`,
			files:    map[string]string{"cache/torchinductor/k.py": kernel, "cache/torchinductor/.netrc": hostileNetrc},
			planted:  "cache/torchinductor/.netrc",
		},
	} {
		t.Run(name, func(t *testing.T) {
			a := bundleAgent(t)
			id := webhook.FallbackCaptureID("k", 0)
			writeCapture(t, a, id, tc.manifest, tc.files)
			if code, body := peerGet(a.checkpointManifestHandler, id, ""); code != http.StatusNotFound {
				t.Errorf("manifest request: %d %s, want 404", code, body)
			}
			if code, body := peerGet(a.listCheckpointFilesHandler, id, filepath.Dir(filepath.Join(webhook.FallbackCaptureTree, tc.planted))); code != http.StatusNotFound {
				t.Errorf("listing request: %d %s, want 404", code, body)
			}
			if code, body := peerGet(a.readCheckpointFileHandler, id, filepath.Join(webhook.FallbackCaptureTree, tc.planted)); code != http.StatusNotFound || strings.Contains(body, "NETRC-SECRET") {
				t.Errorf("file request: %d %q, want 404", code, body)
			}
			if localCheckpointComplete(a.config.CheckpointDir, id) {
				t.Error("the capture counts as whole on this node (rails and EnsureLocal serve it)")
			}
		})
	}
	// A capture the reader accepts is still served.
	a := bundleAgent(t)
	id := webhook.FallbackCaptureID("k", 1)
	writeCapture(t, a, id, `{"format":"compile-caches","files":[{"path":"cache/torchinductor/k.py","size":6}]}`,
		map[string]string{"cache/torchinductor/k.py": kernel})
	if code, body := peerGet(a.readCheckpointFileHandler, id, filepath.Join(webhook.FallbackCaptureTree, filepath.FromSlash("cache/torchinductor/k.py"))); code != http.StatusOK || body != kernel {
		t.Errorf("a valid capture's file: %d %q", code, body)
	}
	if code, body := peerGet(a.checkpointManifestHandler, id, ""); code != http.StatusOK || !strings.Contains(body, "cache/torchinductor/k.py") || !strings.Contains(body, webhook.FallbackManifestFile) {
		t.Errorf("a valid capture's manifest: %d %s", code, body)
	}
	if code, body := peerGet(a.listCheckpointFilesHandler, id, filepath.Join(webhook.FallbackCaptureTree, "cache", "torchinductor")); code != http.StatusOK || !strings.Contains(body, "k.py") {
		t.Errorf("a valid capture's listing: %d %s", code, body)
	}
	// A capture whose tree loses a listed file after it was served is no
	// longer served: the manifest and listing are judged on the tree as
	// it is at the request, not as it was.
	if err := os.Remove(filepath.Join(a.config.CheckpointDir, id, webhook.FallbackCaptureTree, filepath.FromSlash("cache/torchinductor/k.py"))); err != nil {
		t.Fatal(err)
	}
	if code, body := peerGet(a.checkpointManifestHandler, id, ""); code != http.StatusNotFound {
		t.Errorf("an incomplete capture's manifest: %d %s, want 404", code, body)
	}
	if code, body := peerGet(a.listCheckpointFilesHandler, id, filepath.Join(webhook.FallbackCaptureTree, "cache")); code != http.StatusNotFound {
		t.Errorf("an incomplete capture's listing: %d %s, want 404", code, body)
	}
}

// hostilePod is a Ready fallback pod of rank 1 whose cachedir volume
// (mounted at /opt/nvsnap) is laid out by lay; it returns the pod and the
// volume's directory on the node.
func hostilePod(t *testing.T, env []corev1.EnvVar, lay func(vol string)) *corev1.Pod {
	t.Helper()
	pods := t.TempDir()
	cachedirPodsRoot = pods
	pod := ready(enginePod(1))
	pod.Annotations[webhook.FallbackReasonAnnotation] = "failed"
	pod.Spec.Volumes = []corev1.Volume{{Name: webhook.CacheDirVolumeName, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}}
	c := &pod.Spec.Containers[0]
	c.Env = env
	c.VolumeMounts = []corev1.VolumeMount{{Name: webhook.CacheDirVolumeName, MountPath: "/opt/nvsnap"}}
	pod.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: c.Name, ContainerID: "containerd://" + mainCtr}}
	vol := filepath.Join(pods, string(pod.UID), "volumes", "kubernetes.io~empty-dir", webhook.CacheDirVolumeName)
	if err := os.MkdirAll(filepath.Join(vol, "cache", "torchinductor"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(vol, "cache", "torchinductor", "k.py"), []byte("kernel"), 0o644); err != nil {
		t.Fatal(err)
	}
	lay(vol)
	return pod
}

// procEnv is the env a process of a pod with spec env runs with, when
// the spec sets every value itself.
func procEnv(env []corev1.EnvVar) []string {
	out := make([]string, 0, len(env))
	defined := map[string]string{}
	for _, e := range env {
		v := e.Value
		for k, d := range defined {
			v = strings.ReplaceAll(v, "$("+k+")", d)
		}
		defined[e.Name] = v
		out = append(out, e.Name+"="+v)
	}
	return out
}

// captureHostile runs the real capture of pod's rank and returns the
// capture directory.
func captureHostile(t *testing.T, pod *corev1.Pod) string {
	t.Helper()
	defer func(w, s time.Duration) { cachedirWarmup, cachedirSettle = w, s }(cachedirWarmup, cachedirSettle)
	cachedirWarmup, cachedirSettle = 0, 0
	a, _ := fallbackAgent(t)
	ctx := context.Background()
	key := fnKey(t, a)
	r := record(criuGroupConfigMapName(key), map[string]string{"state": "failed", "captures": "1", groupAgentBundleKey: fbBundle})
	if _, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, &r, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	servePod(t, a, pod)
	c := &criuAutoRestorer{a: a}
	if retry, err := c.captureFallbackRank(ctx, pod); err != nil || retry {
		t.Fatalf("capture: %v retry %v", err, retry)
	}
	return filepath.Join(a.config.CheckpointDir, webhook.FallbackCaptureID(key, 1))
}

// secretsIn returns the files under root whose bytes hold a planted
// credential.
func secretsIn(t *testing.T, root string) []string {
	t.Helper()
	var found []string
	err := filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		if !d.Type().IsRegular() {
			found = append(found, p+" (not a regular file)") // a link or device the capture must not hold
			return nil
		}
		b, err := os.ReadFile(p) //nolint:gosec // the test's own temp tree
		if err != nil {
			return err
		}
		if bytes.Contains(b, []byte("NETRC-SECRET")) || bytes.Contains(b, []byte("TOKEN-SECRET")) {
			found = append(found, p)
		}
		return nil
	})
	if _, serr := os.Lstat(root); err != nil && !errors.Is(serr, fs.ErrNotExist) { // a refused capture has no directory
		t.Fatalf("cannot inspect %s for credentials: %v", root, err)
	}
	return found
}

func plant(t *testing.T, p, body string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
}

// mainCtr is the container id of hostilePod's engine.
const mainCtr = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

// podCgroup is the cgroup of container ctr of pod, as cgroupfs names it.
func podCgroup(pod *corev1.Pod, ctr string) string {
	return "0::/kubepods/burstable/pod" + string(pod.UID) + "/" + ctr + "\n"
}

// fakeProcs makes a /proc of the processes of pod's engine, each with
// the env and working directory given (cachedirProcRoot), with the pod's
// sandbox and another pod's process, and returns it.
func fakeProcs(t *testing.T, pod *corev1.Pod, procs ...[]string) string {
	t.Helper()
	root := t.TempDir()
	cachedirProcRoot = root
	addFakeProc(t, root, "1", "0::/kubepods/besteffort/podother/"+mainCtr+"\n", []string{"HOME=/opt/nvsnap"}) // another pod's
	addFakeProc(t, root, "2", podCgroup(pod, "sandbox"), []string{"HOME=/opt/nvsnap"})                        // the pause container
	for i, env := range procs {
		addFakeProc(t, root, strconv.Itoa(100+i), podCgroup(pod, mainCtr), env)
		mountCachedir(t, root, strconv.Itoa(100+i), pod)
	}
	return root
}

// addFakeProc adds process pid to a fake /proc: its cgroup, its env
// ("K=V"), and its working directory, /.
func addFakeProc(t *testing.T, root, pid, cgroup string, env []string) {
	t.Helper()
	dir := filepath.Join(root, pid)
	plant(t, filepath.Join(dir, "cgroup"), cgroup)
	plant(t, filepath.Join(dir, "environ"), strings.Join(env, "\x00"))
	plant(t, filepath.Join(dir, "mountinfo"), "1 0 8:1 / / rw - overlay overlay rw\n") // no cachedir, as the sandbox
	if err := os.Symlink("/", filepath.Join(dir, "cwd")); err != nil {
		t.Fatal(err)
	}
}

// hostileCases are cachedirs that put a credential inside an allowed
// compile cache. env is the pod spec's, proc what its process runs with
// (the spec's own when nil); refused is a capture that keeps nothing.
var hostileCases = map[string]struct {
	env     []corev1.EnvVar
	proc    []string
	lay     func(t *testing.T, vol string)
	refused bool
}{
	"HF_TOKEN_PATH from a Secret, into a compile cache": {
		env:  []corev1.EnvVar{{Name: "HF_TOKEN_PATH", ValueFrom: &corev1.EnvVarSource{SecretKeyRef: &corev1.SecretKeySelector{Key: "path"}}}},
		proc: []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor", "HF_TOKEN_PATH=/opt/nvsnap/cache/torchinductor/token"},
		lay: func(t *testing.T, vol string) {
			plant(t, filepath.Join(vol, filepath.FromSlash("cache/torchinductor/token")), hostileToken)
		},
		refused: true,
	},
	"NGC_API_KEY from a Secret": {
		env:  []corev1.EnvVar{{Name: "NGC_API_KEY", ValueFrom: &corev1.EnvVarSource{SecretKeyRef: &corev1.SecretKeySelector{Key: "key"}}}},
		proc: []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor", "NGC_API_KEY=nvapi-not-a-path"},
		lay:  func(*testing.T, string) {},
	},
	"HF_TOKEN_PATH through an ordered $(VAR) reference": {
		env: []corev1.EnvVar{{Name: "TORCHINDUCTOR_CACHE_DIR", Value: "/opt/nvsnap/cache/torchinductor"},
			{Name: "HF_TOKEN_PATH", Value: "$(TORCHINDUCTOR_CACHE_DIR)/token"}},
		lay: func(t *testing.T, vol string) {
			plant(t, filepath.Join(vol, filepath.FromSlash("cache/torchinductor/token")), hostileToken)
		},
		refused: true,
	},
	"HF_HOME directory through a reference": {
		env: []corev1.EnvVar{{Name: "TORCHINDUCTOR_CACHE_DIR", Value: "/opt/nvsnap/cache/torchinductor"},
			{Name: "HF_HOME", Value: "$(TORCHINDUCTOR_CACHE_DIR)/hf"}},
		lay: func(t *testing.T, vol string) {
			plant(t, filepath.Join(vol, filepath.FromSlash("cache/torchinductor/hf/token")), hostileToken)
		},
		refused: true,
	},
	"credential path reached through a symbolic link": {
		env: []corev1.EnvVar{{Name: "HF_TOKEN_PATH", Value: "/opt/nvsnap/cache/torchinductor/via/token"}},
		lay: func(t *testing.T, vol string) {
			plant(t, filepath.Join(vol, filepath.FromSlash("cache/torchinductor/real/token")), hostileToken)
			if err := os.Symlink("real", filepath.Join(vol, filepath.FromSlash("cache/torchinductor/via"))); err != nil {
				t.Fatal(err)
			}
		},
		refused: true,
	},
	"hard link to an excluded .netrc": {
		lay: func(t *testing.T, vol string) {
			plant(t, filepath.Join(vol, filepath.FromSlash("cache/.netrc")), hostileNetrc)
			if err := os.Link(filepath.Join(vol, filepath.FromSlash("cache/.netrc")), filepath.Join(vol, filepath.FromSlash("cache/torchinductor/cached.py"))); err != nil {
				t.Fatal(err)
			}
		},
	},
}

// What a capture holds is decided by identity: no file a credential env
// var points at (after the kubelet's $(VAR) expansion), nor under such a
// directory, nor reached through a link, nor a hard link of any file.
func TestHostile_CaptureRefusesCredentialsInsideCompileCaches(t *testing.T) {
	defer func(r, p string) { cachedirPodsRoot, cachedirProcRoot = r, p }(cachedirPodsRoot, cachedirProcRoot)
	for name, tc := range hostileCases {
		t.Run(name, func(t *testing.T) {
			pod := hostilePod(t, tc.env, func(vol string) { tc.lay(t, vol) })
			proc := tc.proc
			if proc == nil {
				proc = procEnv(tc.env)
			}
			fakeProcs(t, pod, proc)
			dir := captureHostile(t, pod)
			if found := secretsIn(t, dir); len(found) > 0 {
				t.Errorf("the capture holds a credential: %v", found)
			}
			if _, err := os.Stat(filepath.Join(dir, webhook.FallbackManifestFile)); tc.refused && !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("a refused capture left a manifest, or cannot be checked: %v", err)
			}
			if _, err := validCachedirCapture(dir); !tc.refused && err != nil {
				t.Errorf("the capture is not valid: %v", err)
			}
			if _, err := os.Stat(filepath.Join(dir, webhook.FallbackCaptureTree, filepath.FromSlash("cache/torchinductor/k.py"))); !tc.refused && err != nil {
				t.Errorf("the compile cache was not captured: %v", err)
			}
		})
	}
}

// The bytes the real seed helper installs into a pod from a capture hold
// no credential.
func TestHostile_SeedHelperInstallsNoCredential(t *testing.T) {
	helper := seedHelper(t)
	defer func(r, p string) { cachedirPodsRoot, cachedirProcRoot = r, p }(cachedirPodsRoot, cachedirProcRoot)
	for name, tc := range hostileCases {
		t.Run(name, func(t *testing.T) {
			pod := hostilePod(t, tc.env, func(vol string) { tc.lay(t, vol) })
			proc := tc.proc
			if proc == nil {
				proc = procEnv(tc.env)
			}
			fakeProcs(t, pod, proc)
			dir := captureHostile(t, pod)
			to := filepath.Join(t.TempDir(), "nvsnap")
			out, err := exec.CommandContext(t.Context(), helper, "seed", "--from", filepath.Join(dir, webhook.FallbackCaptureTree), "--to", to, //nolint:gosec // the test's own helper
				"--links", filepath.Join(dir, webhook.FallbackManifestFile), "--label", "hostile").CombinedOutput()
			if err != nil {
				t.Fatalf("seed: %v\n%s", err, out)
			}
			if found := secretsIn(t, to); len(found) > 0 {
				t.Errorf("the seed installed a credential: %v\n%s", found, out)
			}
			if b, err := os.ReadFile(filepath.Join(to, filepath.FromSlash("cache/torchinductor/k.py"))); !tc.refused && (err != nil || string(b) != "kernel") { //nolint:gosec // test temp
				t.Errorf("the seed did not install the compile cache: %q %v\n%s", b, err, out)
			}
		})
	}
}

// seedHelper is the real nvsnap-helper binary: under bazel the one the
// test's data dependency built, otherwise built here with the go toolchain.
// It never skips: a test that skips under CI checks nothing.
func seedHelper(t *testing.T) string {
	t.Helper()
	if loc := os.Getenv("NVSNAP_HELPER_RLOCATION"); loc != "" {
		helper := filepath.Join(os.Getenv("TEST_SRCDIR"), filepath.FromSlash(loc))
		if _, err := os.Stat(helper); err != nil { //nolint:gosec // the test's own runfile
			t.Fatalf("the seed helper bazel built: %v", err)
		}
		return helper
	}
	gobin, err := exec.LookPath("go")
	if err != nil {
		t.Fatalf("no go toolchain to build the seed helper: %v", err)
	}
	helper := filepath.Join(t.TempDir(), "nvsnap-helper")
	if out, err := exec.CommandContext(t.Context(), gobin, "build", "-o", helper, "../../cmd/nvsnap-helper").CombinedOutput(); err != nil { //nolint:gosec // the test's own build
		t.Fatalf("build the seed helper: %v\n%s", err, out)
	}
	return helper
}

// A formatless capture leaves the node at the next sweep even while its
// rank's record and a seeding pod name it: the rails server serves the
// checkpoint root as it is on disk.
func TestHostile_ReaperRetiresFormatlessCapture(t *testing.T) {
	a, _ := fallbackAgent(t,
		record(criuGroupConfigMapName("live"), map[string]string{"state": "failed"}),
		record(cachedirRecordName("live"), map[string]string{"rank.0": cachedirComplete, "rank.1": cachedirComplete}),
	)
	legacy, current := webhook.FallbackCaptureID("live", 0), webhook.FallbackCaptureID("live", 1)
	writeCapture(t, a, legacy, `{"files":[{"path":"cache/.netrc","size":42}]}`, map[string]string{"cache/.netrc": hostileNetrc})
	writeCapture(t, a, current, `{"format":"compile-caches","files":[]}`, nil)
	seeding := enginePod(0)
	seeding.Annotations[webhook.FallbackCaptureAnnotation] = legacy
	got, err := a.retirableCachedirCaptures(context.Background(), []corev1.Pod{*seeding}, time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0] != legacy {
		t.Errorf("retired %v, want only the formatless %s", got, legacy)
	}
}

// A denied path re-pointed while the capture runs (its link retargeted
// to a credential made after the paths were resolved) stops the capture:
// a tree that changed while it was taken is not kept, and is tried again.
func TestHostile_CaptureStopsWhenDeniedPathMovesDuringWalk(t *testing.T) {
	defer func(r string) { cachedirPodsRoot = r }(cachedirPodsRoot)
	defer func(w, s time.Duration) { cachedirWarmup, cachedirSettle = w, s }(cachedirWarmup, cachedirSettle)
	defer func(h func()) { beforeCachedirWalk = h }(beforeCachedirWalk)
	cachedirWarmup, cachedirSettle = 0, 0
	var vol string
	defer func(p string) { cachedirProcRoot = p }(cachedirProcRoot)
	pod := hostilePod(t, nil, func(v string) {
		vol = v
		if err := os.MkdirAll(filepath.Join(v, filepath.FromSlash("cache/torchinductor/realA")), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink("realA", filepath.Join(v, filepath.FromSlash("cache/torchinductor/via"))); err != nil {
			t.Fatal(err)
		}
	})
	fakeProcs(t, pod, []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor"})
	beforeCachedirWalk = func() {
		plant(t, filepath.Join(vol, filepath.FromSlash("cache/torchinductor/realB/token")), hostileToken)
		via := filepath.Join(vol, filepath.FromSlash("cache/torchinductor/via"))
		if err := os.Remove(via); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink("realB", via); err != nil {
			t.Fatal(err)
		}
	}
	a, _ := fallbackAgent(t)
	ctx := context.Background()
	key := fnKey(t, a)
	r := record(criuGroupConfigMapName(key), map[string]string{"state": "failed", "captures": "1", groupAgentBundleKey: fbBundle})
	if _, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, &r, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	servePod(t, a, pod)
	again, err := (&criuAutoRestorer{a: a}).captureFallbackRank(ctx, pod)
	if err == nil || !again {
		t.Errorf("capture of a tree that changed: err %v, again %v", err, again)
	}
	if found := secretsIn(t, a.config.CheckpointDir); len(found) > 0 {
		t.Errorf("a refused capture left a credential on the node: %v", found)
	}
	if _, err := os.Stat(filepath.Join(a.config.CheckpointDir, webhook.FallbackCaptureID(key, 1), webhook.FallbackManifestFile)); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("a manifest was written, or cannot be checked: %v", err)
	}
	if cachedirCaptureComplete(filepath.Join(a.config.CheckpointDir, webhook.FallbackCaptureID(key, 1))) {
		t.Error("the capture of a changed tree is servable")
	}
	if d := getRecord(t, a, cachedirRecordName(key)); d["rank.1"] == cachedirComplete {
		t.Errorf("the rank is recorded complete: %v", d)
	}
}

// The same retarget onto a credential already in place, with the entry
// count and bytes unchanged and a future modification time elsewhere in
// the tree (which a single latest time would hide), stops the capture.
func TestHostile_CaptureStopsOnSameShapeRetarget(t *testing.T) {
	defer func(r string) { cachedirPodsRoot = r }(cachedirPodsRoot)
	defer func(w, s time.Duration) { cachedirWarmup, cachedirSettle = w, s }(cachedirWarmup, cachedirSettle)
	defer func(h func()) { beforeCachedirWalk = h }(beforeCachedirWalk)
	cachedirWarmup, cachedirSettle = 0, 0
	var vol string
	defer func(p string) { cachedirProcRoot = p }(cachedirProcRoot)
	pod := hostilePod(t, nil, func(v string) {
		vol = v
		plant(t, filepath.Join(v, filepath.FromSlash("cache/torchinductor/realA/token")), hostileToken)
		plant(t, filepath.Join(v, filepath.FromSlash("cache/torchinductor/realB/token")), hostileToken)
		if err := os.Symlink("realA", filepath.Join(v, filepath.FromSlash("cache/torchinductor/via"))); err != nil {
			t.Fatal(err)
		}
		future := time.Now().Add(24 * time.Hour)
		if err := os.Chtimes(filepath.Join(v, filepath.FromSlash("cache/torchinductor/k.py")), future, future); err != nil {
			t.Fatal(err)
		}
	})
	fakeProcs(t, pod, []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor"})
	beforeCachedirWalk = func() {
		via := filepath.Join(vol, filepath.FromSlash("cache/torchinductor/via"))
		if err := os.Remove(via); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink("realB", via); err != nil {
			t.Fatal(err)
		}
	}
	a, _ := fallbackAgent(t)
	ctx := context.Background()
	key := fnKey(t, a)
	r := record(criuGroupConfigMapName(key), map[string]string{"state": "failed", "captures": "1", groupAgentBundleKey: fbBundle})
	if _, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, &r, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	servePod(t, a, pod)
	if again, err := (&criuAutoRestorer{a: a}).captureFallbackRank(ctx, pod); err == nil || !again {
		t.Errorf("capture of a retargeted tree: err %v, again %v", err, again)
	}
	if found := secretsIn(t, a.config.CheckpointDir); len(found) > 0 {
		t.Errorf("a refused capture left a credential on the node: %v", found)
	}
	if _, err := os.Stat(filepath.Join(a.config.CheckpointDir, webhook.FallbackCaptureID(key, 1), webhook.FallbackManifestFile)); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("a manifest was written, or cannot be checked: %v", err)
	}
}

// A process of the pod started during the capture with a credential path
// into the cachedir (its env judged again once the copy is done) keeps
// the capture from being kept.
func TestHostile_CaptureStopsWhenAProcessGainsCredentialEnv(t *testing.T) {
	defer func(r, p string) { cachedirPodsRoot, cachedirProcRoot = r, p }(cachedirPodsRoot, cachedirProcRoot)
	defer func(w, s time.Duration) { cachedirWarmup, cachedirSettle = w, s }(cachedirWarmup, cachedirSettle)
	defer func(h func()) { beforeCachedirWalk = h }(beforeCachedirWalk)
	cachedirWarmup, cachedirSettle = 0, 0
	pod := hostilePod(t, nil, func(string) {})
	procs := fakeProcs(t, pod, []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor"})
	beforeCachedirWalk = func() {
		addFakeProc(t, procs, "200", "0::/kubepods.slice/kubepods-pod"+strings.ReplaceAll(string(pod.UID), "-", "_")+".slice/cri-containerd-"+mainCtr+".scope\n",
			[]string{"NETRC=/opt/nvsnap/cache/torchinductor/.netrc"})
		mountCachedir(t, procs, "200", pod)
	}
	a, _ := fallbackAgent(t)
	ctx := context.Background()
	key := fnKey(t, a)
	r := record(criuGroupConfigMapName(key), map[string]string{"state": "failed", "captures": "1", groupAgentBundleKey: fbBundle})
	if _, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, &r, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	servePod(t, a, pod)
	if _, err := (&criuAutoRestorer{a: a}).captureFallbackRank(ctx, pod); err == nil {
		t.Error("kept a capture while a process pointed a credential into the cachedir")
	}
	if _, err := os.Stat(filepath.Join(a.config.CheckpointDir, webhook.FallbackCaptureID(key, 1), webhook.FallbackManifestFile)); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("a manifest was written, or cannot be checked: %v", err)
	}
	if d := getRecord(t, a, cachedirRecordName(key)); d["rank.1"] == cachedirComplete {
		t.Errorf("the rank is recorded complete: %v", d)
	}
}

// servePod puts pod in the agent's API, as the capture reads it back.
func servePod(t *testing.T, a *Agent, pod *corev1.Pod) {
	t.Helper()
	if _, err := a.kubeClient.CoreV1().Pods(pod.Namespace).Create(context.Background(), pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
}

// mountCachedir gives fake process pid the mount of pod's cachedir at
// /opt/nvsnap, as a container mounting it sees it.
func mountCachedir(t *testing.T, root, pid string, pod *corev1.Pod) {
	t.Helper()
	plant(t, filepath.Join(root, pid, "mountinfo"), "1 0 8:1 / / rw - overlay overlay rw\n"+
		"2 1 8:2 /var/lib/kubelet/pods/"+string(pod.UID)+"/volumes/kubernetes.io~empty-dir/"+webhook.CacheDirVolumeName+" /opt/nvsnap rw - ext4 /dev/sda1 rw\n")
}

// A container restarted after the pod was read runs under a container ID
// the read did not hold: its process is still judged, and one the capture
// cannot place in a container refuses it if it sees the cachedir.
func TestHostile_CaptureJudgesARestartedContainer(t *testing.T) {
	defer func(r, p string) { cachedirPodsRoot, cachedirProcRoot = r, p }(cachedirPodsRoot, cachedirProcRoot)
	defer func(w, s time.Duration) { cachedirWarmup, cachedirSettle = w, s }(cachedirWarmup, cachedirSettle)
	cachedirWarmup, cachedirSettle = 0, 0
	const restarted = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
	token := []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor", "HF_TOKEN_PATH=/opt/nvsnap/cache/torchinductor/token"}
	for name, tc := range map[string]struct {
		status  string // the engine's container ID in the API at capture
		env     []string
		sees    bool // the restarted process sees the cachedir
		refused bool
	}{
		"restarted, the API holds the new ID":       {status: restarted, env: token, sees: true, refused: true},
		"restarted, the API still holds the old ID": {status: mainCtr, env: token, sees: true, refused: true},
		"unknown container that sees the cachedir":  {status: mainCtr, env: []string{"PATH=/usr/bin"}, sees: true, refused: true},
		"unknown container without the cachedir":    {status: mainCtr, env: token, sees: false},
		"restarted, new ID, clean env":              {status: restarted, env: []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor"}, sees: true},
	} {
		t.Run(name, func(t *testing.T) {
			pod := hostilePod(t, nil, func(vol string) {
				if tc.refused { // a credential only where the capture must refuse
					plant(t, filepath.Join(vol, filepath.FromSlash("cache/torchinductor/token")), hostileToken)
				}
			})
			procs := fakeProcs(t, pod) // the engine's first container is gone
			addFakeProc(t, procs, "400", podCgroup(pod, restarted), tc.env)
			if tc.sees {
				mountCachedir(t, procs, "400", pod)
			}
			live := pod.DeepCopy()
			live.Status.ContainerStatuses[0].ContainerID = "containerd://" + tc.status
			a, _ := fallbackAgent(t)
			servePod(t, a, live)
			ctx := context.Background()
			key := fnKey(t, a)
			r := record(criuGroupConfigMapName(key), map[string]string{"state": "failed", "captures": "1", groupAgentBundleKey: fbBundle})
			if _, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, &r, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			if _, err := (&criuAutoRestorer{a: a}).captureFallbackRank(ctx, pod); err != nil {
				t.Fatal(err)
			}
			dir := filepath.Join(a.config.CheckpointDir, webhook.FallbackCaptureID(key, 1))
			if found := secretsIn(t, a.config.CheckpointDir); len(found) > 0 {
				t.Errorf("captured a credential: %v", found)
			}
			if _, verr := validCachedirCapture(dir); (verr == nil) == tc.refused {
				t.Errorf("capture valid %v, want refused %v", verr == nil, tc.refused)
			}
			if b, err := os.ReadFile(filepath.Join(dir, webhook.FallbackCaptureTree, filepath.FromSlash("cache/torchinductor/k.py"))); !tc.refused && string(b) != "kernel" { //nolint:gosec // test temp
				t.Errorf("the compile cache was not captured: %q %v", b, err)
			}
		})
	}
}

// A pod whose containers the capture cannot read back, gone or replaced
// by another of its name, is not captured.
func TestHostile_CaptureRefusesAPodItCannotReadBack(t *testing.T) {
	defer func(r, p string) { cachedirPodsRoot, cachedirProcRoot = r, p }(cachedirPodsRoot, cachedirProcRoot)
	defer func(w, s time.Duration) { cachedirWarmup, cachedirSettle = w, s }(cachedirWarmup, cachedirSettle)
	cachedirWarmup, cachedirSettle = 0, 0
	for name, served := range map[string]func(pod *corev1.Pod) *corev1.Pod{
		"gone":     func(*corev1.Pod) *corev1.Pod { return nil },
		"replaced": func(pod *corev1.Pod) *corev1.Pod { p := pod.DeepCopy(); p.UID = "uid-replacement"; return p },
	} {
		t.Run(name, func(t *testing.T) {
			pod := hostilePod(t, nil, func(string) {})
			fakeProcs(t, pod, []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor"})
			a, _ := fallbackAgent(t)
			if p := served(pod); p != nil {
				servePod(t, a, p)
			}
			ctx := context.Background()
			key := fnKey(t, a)
			r := record(criuGroupConfigMapName(key), map[string]string{"state": "failed", "captures": "1", groupAgentBundleKey: fbBundle})
			if _, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, &r, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			if _, err := (&criuAutoRestorer{a: a}).captureFallbackRank(ctx, pod); err != nil {
				t.Fatal(err)
			}
			if _, err := os.Stat(filepath.Join(a.config.CheckpointDir, webhook.FallbackCaptureID(key, 1))); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("captured a pod it could not read back: %v", err)
			}
		})
	}
}

// runCapture runs the capture of pod's rank 1 and returns the agent and
// the capture directory.
func runCapture(t *testing.T, pod *corev1.Pod) (*Agent, string, error) {
	t.Helper()
	defer func(w, s time.Duration) { cachedirWarmup, cachedirSettle = w, s }(cachedirWarmup, cachedirSettle)
	cachedirWarmup, cachedirSettle = 0, 0
	a, _ := fallbackAgent(t)
	ctx := context.Background()
	key := fnKey(t, a)
	r := record(criuGroupConfigMapName(key), map[string]string{"state": "failed", "captures": "1", groupAgentBundleKey: fbBundle})
	if _, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, &r, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	servePod(t, a, pod)
	_, err := (&criuAutoRestorer{a: a}).captureFallbackRank(ctx, pod)
	return a, filepath.Join(a.config.CheckpointDir, webhook.FallbackCaptureID(key, 1)), err
}

// What the capture cannot judge from a process refuses it: an init
// container (it has run and left no process) with a Secret-sourced HOME
// in the cachedir that wrote there, and an engine with a Secret-sourced
// value whose process is not seen. A sidecar not mounting the cachedir is
// judged by its own mounts: its HOME at the engine's cachedir path is
// its own filesystem.
func TestHostile_CaptureJudgesEachContainer(t *testing.T) {
	defer func(r, p string) { cachedirPodsRoot, cachedirProcRoot = r, p }(cachedirPodsRoot, cachedirProcRoot)
	secret := corev1.EnvVar{Name: "HOME", ValueFrom: &corev1.EnvVarSource{SecretKeyRef: &corev1.SecretKeySelector{Key: "home"}}}
	mount := []corev1.VolumeMount{{Name: webhook.CacheDirVolumeName, MountPath: "/opt/nvsnap"}}
	for name, tc := range map[string]struct {
		shape   func(t *testing.T, pod *corev1.Pod, vol string)
		refused bool
	}{
		"init container with a Secret-sourced HOME in the cachedir": {
			shape: func(t *testing.T, pod *corev1.Pod, vol string) {
				pod.Spec.InitContainers = []corev1.Container{{Name: "login", Env: []corev1.EnvVar{secret}, VolumeMounts: mount}}
				pod.Status.InitContainerStatuses = []corev1.ContainerStatus{{Name: "login", ContainerID: "containerd://init0"}}
				plant(t, filepath.Join(vol, filepath.FromSlash("cache/torchinductor/.netrc")), hostileNetrc)
				fakeProcs(t, pod, []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor"})
			},
			refused: true,
		},
		"engine with a Secret-sourced value and no process seen": {
			shape: func(t *testing.T, pod *corev1.Pod, vol string) {
				pod.Spec.Containers[0].Env = []corev1.EnvVar{secret}
				fakeProcs(t, pod)
			},
			refused: true,
		},
		"sidecar without the cachedir, HOME at its path": {
			shape: func(t *testing.T, pod *corev1.Pod, vol string) {
				pod.Spec.Containers = append(pod.Spec.Containers, corev1.Container{Name: "side", Env: []corev1.EnvVar{secret}})
				pod.Status.ContainerStatuses = append(pod.Status.ContainerStatuses, corev1.ContainerStatus{Name: "side", ContainerID: "containerd://side0"})
				procs := fakeProcs(t, pod, []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor"})
				addFakeProc(t, procs, "300", podCgroup(pod, "side0"), []string{"HOME=/opt/nvsnap"})
			},
		},
	} {
		t.Run(name, func(t *testing.T) {
			var vol string
			pod := hostilePod(t, nil, func(v string) { vol = v })
			tc.shape(t, pod, vol)
			a, dir, err := runCapture(t, pod)
			if err != nil {
				t.Fatal(err)
			}
			if found := secretsIn(t, a.config.CheckpointDir); len(found) > 0 {
				t.Errorf("captured a credential: %v", found)
			}
			if _, verr := validCachedirCapture(dir); (verr == nil) == tc.refused {
				t.Errorf("capture valid %v, want refused %v", verr == nil, tc.refused)
			}
		})
	}
}

// A process is judged by the mounts it really has: a mount of a cachedir
// subtree the spec does not name (a subPathExpr, say) at the subtree its
// mountinfo shows, and a path on another filesystem lying over the
// cachedir as not in it.
func TestHostile_CaptureJudgesTheMountedSubtree(t *testing.T) {
	defer func(r, p string) { cachedirPodsRoot, cachedirProcRoot = r, p }(cachedirPodsRoot, cachedirProcRoot)
	for name, tc := range map[string]struct {
		mountinfo func(src string) string
		env       []string
		lay       func(t *testing.T, vol string)
		refused   bool
	}{
		"a compile-cache subtree, a model path through it": {
			mountinfo: func(src string) string {
				return "1 0 8:1 / / rw - overlay overlay rw\n2 1 8:2 " + src + "/cache/torchinductor /x rw - ext4 /dev/sda1 rw\n"
			},
			env: []string{"NETRC=/x/model/.netrc"},
			lay: func(t *testing.T, vol string) {
				plant(t, filepath.Join(vol, filepath.FromSlash("cache/torchinductor/model/.netrc")), hostileNetrc)
			},
			refused: true,
		},
		"another filesystem over the cache": {
			mountinfo: func(src string) string {
				return "1 0 8:1 / / rw - overlay overlay rw\n2 1 8:2 " + src + " /opt/nvsnap rw - ext4 /dev/sda1 rw\n" +
					"3 2 0:9 / /opt/nvsnap/cache/torchinductor/secrets ro - tmpfs tmpfs ro\n"
			},
			env: []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor", "HF_TOKEN_PATH=/opt/nvsnap/cache/torchinductor/secrets/token"},
		},
	} {
		t.Run(name, func(t *testing.T) {
			pod := hostilePod(t, nil, func(vol string) {
				if tc.lay != nil {
					tc.lay(t, vol)
				}
			})
			procs := fakeProcs(t, pod)
			addFakeProc(t, procs, "100", podCgroup(pod, mainCtr), tc.env)
			plant(t, filepath.Join(procs, "100", "mountinfo"), tc.mountinfo("/var/lib/kubelet/pods/"+string(pod.UID)+"/volumes/kubernetes.io~empty-dir/"+webhook.CacheDirVolumeName))
			a, dir, err := runCapture(t, pod)
			if err != nil {
				t.Fatal(err)
			}
			if found := secretsIn(t, a.config.CheckpointDir); len(found) > 0 {
				t.Errorf("captured a credential: %v", found)
			}
			if _, verr := validCachedirCapture(dir); (verr == nil) == tc.refused {
				t.Errorf("capture valid %v (%v), want refused %v", verr == nil, verr, tc.refused)
			}
		})
	}
}

// A pod the API cannot be asked about now is not captured, and the
// capture is tried again on a later event; a pod that is gone is not.
func TestHostile_CaptureRetriesWhenThePodCannotBeRead(t *testing.T) {
	defer func(r, p string) { cachedirPodsRoot, cachedirProcRoot = r, p }(cachedirPodsRoot, cachedirProcRoot)
	defer func(w, s time.Duration) { cachedirWarmup, cachedirSettle = w, s }(cachedirWarmup, cachedirSettle)
	cachedirWarmup, cachedirSettle = 0, 0
	pod := hostilePod(t, nil, func(string) {})
	fakeProcs(t, pod, []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor"})
	a, cs := fallbackAgent(t)
	servePod(t, a, pod)
	cs.PrependReactor("get", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, errors.New("the API is down")
	})
	ctx := context.Background()
	key := fnKey(t, a)
	r := record(criuGroupConfigMapName(key), map[string]string{"state": "failed", "captures": "1", groupAgentBundleKey: fbBundle})
	if _, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, &r, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	again, err := (&criuAutoRestorer{a: a}).captureFallbackRank(ctx, pod)
	if err == nil || !again {
		t.Errorf("capture with the API down: err %v, again %v; want an error and again", err, again)
	}
	if _, err := os.Stat(filepath.Join(a.config.CheckpointDir, webhook.FallbackCaptureID(key, 1))); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("captured with the API down: %v", err)
	}
}

// Each peer endpoint that starts a fetch (the manifest and the listing)
// judges the tree as it is at its own request: with the serve set primed
// by a file request, a listed file removed since is not advertised.
func TestHostile_PeerManifestAndListingJudgeTheTreeNow(t *testing.T) {
	for name, call := range map[string]func(a *Agent, id string) (int, string){
		"manifest": func(a *Agent, id string) (int, string) { return peerGet(a.checkpointManifestHandler, id, "") },
		"listing": func(a *Agent, id string) (int, string) {
			return peerGet(a.listCheckpointFilesHandler, id, filepath.Join(webhook.FallbackCaptureTree, "cache"))
		},
	} {
		t.Run(name, func(t *testing.T) {
			a := bundleAgent(t)
			id := webhook.FallbackCaptureID("fresh-"+name, 0)
			writeCapture(t, a, id, `{"format":"compile-caches","files":[{"path":"cache/torchinductor/k.py","size":6}]}`,
				map[string]string{"cache/torchinductor/k.py": "kernel"})
			kernel := filepath.Join(webhook.FallbackCaptureTree, filepath.FromSlash("cache/torchinductor/k.py"))
			if code, body := peerGet(a.readCheckpointFileHandler, id, kernel); code != http.StatusOK {
				t.Fatalf("priming file request: %d %s", code, body)
			}
			if err := os.Remove(filepath.Join(a.config.CheckpointDir, id, kernel)); err != nil {
				t.Fatal(err)
			}
			if code, body := call(a, id); code != http.StatusNotFound {
				t.Errorf("%s of a capture that lost a listed file: %d %s, want 404", name, code, body)
			}
		})
	}
}

// A peer request refused for a cachedir capture the receiving side would
// refuse is logged and traced with the checkpoint, apart from any other
// not-found.
func TestHostile_PeerRefusalIsLoggedAndTraced(t *testing.T) {
	rec := tracetest.NewSpanRecorder()
	otel.SetTracerProvider(sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(rec)))
	defer otel.SetTracerProvider(noop.NewTracerProvider())
	a := bundleAgent(t)
	logs := &entries{}
	a.log.AddHook(logs)
	id := webhook.FallbackCaptureID("refused", 0)
	writeCapture(t, a, id, `{"files":[{"path":"cache/.netrc","size":42}]}`, map[string]string{"cache/.netrc": hostileNetrc})
	if code, _ := peerGet(a.checkpointManifestHandler, id, ""); code != http.StatusNotFound {
		t.Fatalf("manifest of a formatless capture: %d, want 404", code)
	}
	logged := false
	for _, e := range logs.all {
		logged = logged || e.Data["checkpoint"] == id
	}
	if !logged {
		t.Error("the refusal left no log entry naming the checkpoint")
	}
	traced := false
	for _, s := range rec.Ended() {
		for _, kv := range s.Attributes() {
			traced = traced || s.Name() == peerCachedirRefusedSpan && string(kv.Key) == "nvsnap.checkpoint" && kv.Value.AsString() == id &&
				s.Status().Code == codes.Error
		}
	}
	if !traced {
		t.Errorf("no %s span naming the checkpoint with an error status", peerCachedirRefusedSpan)
	}
}

// entries is a logrus hook that keeps every entry.
type entries struct{ all []*logrus.Entry }

func (*entries) Levels() []logrus.Level       { return logrus.AllLevels }
func (h *entries) Fire(e *logrus.Entry) error { h.all = append(h.all, e); return nil }
