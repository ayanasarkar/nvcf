package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// v1CacheTree lays out a cachedir as a pod leaves it: the compile caches,
// and the credentials an engine or its user keeps under HOME, which a v1
// template once pointed at the cachedir.
func v1CacheTree(t *testing.T) (src string, creds, caches []string) {
	t.Helper()
	src = t.TempDir()
	creds = []string{"cache/.netrc", "cache/.ssh/id_ed25519", "cache/.aws/credentials",
		"cache/.config/gh/hosts.yml", "cache/.cache/huggingface/token"}
	caches = []string{"cache/torchinductor/k.py", "cache/.triton/cache/x/k.cubin",
		"cache/.cache/vllm/plan.json", "cache/.nv/ComputeCache/index"}
	for _, f := range append(append([]string{}, creds...), caches...) {
		p := filepath.Join(src, f)
		if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte("secret-or-kernel"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	return src, creds, caches
}

// A capture holds the compile caches and never a credential.
func TestV1CachedirCapture_NoCredentials(t *testing.T) {
	a := bundleAgent(t)
	src, creds, caches := v1CacheTree(t)
	id := webhook.FallbackCaptureID("k", 0)
	man, err := a.writeCachedirCapture(src, id, nil)
	if err != nil {
		t.Fatal(err)
	}
	tree := filepath.Join(a.config.CheckpointDir, id, webhook.FallbackCaptureTree)
	inManifest := map[string]bool{}
	for _, f := range man.Files {
		inManifest[f.Path] = true
	}
	for _, f := range creds {
		if _, err := os.Lstat(filepath.Join(tree, f)); err == nil || inManifest[f] {
			t.Errorf("captured the credential %s", f)
		}
	}
	for _, f := range caches {
		if _, err := os.Stat(filepath.Join(tree, f)); err != nil || !inManifest[f] {
			t.Errorf("compile cache %s not captured: %v", f, err)
		}
	}
	if err := completeCachedirCapture(filepath.Join(a.config.CheckpointDir, id)); err != nil {
		t.Errorf("a compile-cache capture is served: %v", err)
	}
}

// A capture written before this fix (no format) is not served, even when
// every file it holds is a compile cache the current format allows: the
// format alone decides.
func TestV1LegacyCapture_NotServed(t *testing.T) {
	for _, format := range []string{"", cachedirFormat} {
		dir := t.TempDir()
		tree := filepath.Join(dir, webhook.FallbackCaptureTree)
		if err := os.MkdirAll(filepath.Join(tree, "cache", "torchinductor"), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(tree, "cache", "torchinductor", "k.py"), []byte("kernel"), 0o600); err != nil {
			t.Fatal(err)
		}
		man := map[string]any{"files": []map[string]any{{"path": "cache/torchinductor/k.py", "size": 6}}}
		if format != "" {
			man["format"] = format
		}
		b, _ := json.Marshal(man)
		if err := os.WriteFile(filepath.Join(dir, webhook.FallbackManifestFile), b, 0o600); err != nil {
			t.Fatal(err)
		}
		if err := completeCachedirCapture(dir); (err == nil) != (format != "") {
			t.Errorf("format %q: served %v (%v), want served only with the format", format, err == nil, err)
		}
	}
}

// A rank recorded complete before this fix is neither named to the webhook
// nor left as it is: the next Ready pod of the rank captures it again.
func TestV1LegacyRank_CapturedAgain(t *testing.T) {
	a, _ := fallbackAgent(t)
	c := &criuAutoRestorer{a: a}
	pods := t.TempDir()
	defer func(w, s time.Duration, r string) { cachedirWarmup, cachedirSettle, cachedirPodsRoot = w, s, r }(cachedirWarmup, cachedirSettle, cachedirPodsRoot)
	cachedirWarmup, cachedirSettle, cachedirPodsRoot = 0, 0, pods
	pod := ready(enginePod(1))
	pod.Annotations[webhook.FallbackReasonAnnotation] = "failed"
	pod.Spec.Volumes = []corev1.Volume{{Name: webhook.CacheDirVolumeName, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}}
	vol := filepath.Join(pods, string(pod.UID), "volumes", "kubernetes.io~empty-dir", webhook.CacheDirVolumeName)
	if err := os.MkdirAll(filepath.Dir(vol), 0o755); err != nil {
		t.Fatal(err)
	}
	src, _, _ := v1CacheTree(t)
	if err := os.Rename(src, vol); err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	key := fnKey(t, a)
	for _, r := range []corev1.ConfigMap{
		record(criuGroupConfigMapName(key), map[string]string{"state": "failed", "captures": "1", groupAgentBundleKey: fbBundle}),
		record(cachedirRecordName(key), map[string]string{"rank.1": cachedirComplete, "node.1": "elsewhere"}),
	} {
		if _, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, &r, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	if fb, ok := a.criuFallbackFor(ctx, "fn", "cache://cfg", 1, ""); !ok || fb.Reason != "failed" || fb.Capture != "" {
		t.Errorf("want the fallback without the legacy rank's capture: %+v %v", fb, ok)
	}
	servePod(t, a, pod)
	if retry, err := c.captureFallbackRank(ctx, pod); err != nil || retry {
		t.Fatalf("capture: %v retry %v", err, retry)
	}
	if d := getRecord(t, a, cachedirRecordName(key)); d["rank.1"] != cachedirComplete || d["format.1"] != cachedirFormat || d["node.1"] != "n0" {
		t.Fatalf("legacy rank not captured again: %v", d)
	}
}
