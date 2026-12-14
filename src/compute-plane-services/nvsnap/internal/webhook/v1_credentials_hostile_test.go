package webhook

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
)

// Admission judges a capture pod's env as the kubelet will set it: after
// $(VAR) expansion, in order. A credential path that lands in the
// cachedir outside a compile cache's own place keeps the pod from being
// given the cachedir at all.
func TestHostile_AdmissionExpandsEnvBeforeJudging(t *testing.T) {
	m := &Mutator{CacheDir: "/opt/nvsnap", MainContainer: 0}
	torch := corev1.EnvVar{Name: "TORCHINDUCTOR_CACHE_DIR", Value: "/opt/nvsnap/cache/torchinductor"}
	for name, tc := range map[string]struct {
		env    []corev1.EnvVar
		dir    string
		from   []corev1.EnvFromSource
		inject bool
	}{
		"ordered $(VAR) reference into a compile cache": {env: []corev1.EnvVar{torch, {Name: "HF_TOKEN_PATH", Value: "$(TORCHINDUCTOR_CACHE_DIR)/token"}}},
		"nested references":                             {env: []corev1.EnvVar{torch, {Name: "X", Value: "$(TORCHINDUCTOR_CACHE_DIR)/x"}, {Name: "NETRC", Value: "$(X)/.netrc"}}},
		"literal path into a compile cache":             {env: []corev1.EnvVar{{Name: "HF_TOKEN_PATH", Value: "/opt/nvsnap/cache/torchinductor/token"}}},
		"one entry of a path list":                      {env: []corev1.EnvVar{{Name: "KUBECONFIG", Value: "/etc/k:/opt/nvsnap/cache/.cache/vllm/k"}}},
		"working directory in the cache":                {dir: "/opt/nvsnap/cache/torchinductor"},
		"HOME onto the cache":                           {env: []corev1.EnvVar{{Name: "HOME", Value: "/opt/nvsnap/cache"}}},
		// The kubelet leaves a reference to a name not yet defined, and an
		// escaped one, as written: a relative path, outside the cachedir.
		"reference before its definition": {env: []corev1.EnvVar{{Name: "HF_TOKEN_PATH", Value: "$(TORCHINDUCTOR_CACHE_DIR)/token"}, torch}, inject: true},
		"escaped reference":               {env: []corev1.EnvVar{torch, {Name: "HF_TOKEN_PATH", Value: "$$(TORCHINDUCTOR_CACHE_DIR)/token"}}, inject: true},
		"compile cache at its place":      {env: []corev1.EnvVar{torch}, inject: true},
		"model path":                      {env: []corev1.EnvVar{{Name: "HF_HOME", Value: "/opt/nvsnap/model"}}, inject: true},
		// A value admission cannot see is judged by the capture, from the
		// process's own env: the pod is given the cachedir.
		"HF_TOKEN_PATH from a Secret": {env: []corev1.EnvVar{torch, {Name: "HF_TOKEN_PATH", ValueFrom: &corev1.EnvVarSource{SecretKeyRef: &corev1.SecretKeySelector{Key: "k"}}}}, inject: true},
		"NGC_API_KEY from a Secret":   {env: []corev1.EnvVar{{Name: "NGC_API_KEY", ValueFrom: &corev1.EnvVarSource{SecretKeyRef: &corev1.SecretKeySelector{Key: "k"}}}}, inject: true},
		"value from a ConfigMap":      {env: []corev1.EnvVar{{Name: "HF_HOME", ValueFrom: &corev1.EnvVarSource{ConfigMapKeyRef: &corev1.ConfigMapKeySelector{Key: "k"}}}}, inject: true},
		"reference to a Secret value": {env: []corev1.EnvVar{{Name: "D", ValueFrom: &corev1.EnvVarSource{SecretKeyRef: &corev1.SecretKeySelector{Key: "k"}}}, {Name: "HF_TOKEN_PATH", Value: "$(D)/token"}}, inject: true},
		"envFrom":                     {from: []corev1.EnvFromSource{{SecretRef: &corev1.SecretEnvSource{}}}, inject: true},
		"pod name":                    {env: []corev1.EnvVar{{Name: "POD", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.name"}}}, {Name: "LOGS", Value: "/logs/$(POD)"}}, inject: true},
	} {
		t.Run(name, func(t *testing.T) {
			pod := cacheDirPod()
			pod.Spec.Containers[0].Env = tc.env
			pod.Spec.Containers[0].WorkingDir = tc.dir
			pod.Spec.Containers[0].EnvFrom = tc.from
			if p := m.cacheDirCapturePatches(pod); (p != nil) != tc.inject {
				t.Errorf("cachedir injected %v, want %v", p != nil, tc.inject)
			}
		})
	}
}

// Admission judges each path where it really lands: the deepest of all of
// the container's mounts decides (a claim over part of the cachedir is
// not the cachedir), the working directory is one path, and only the
// value each name ends with is judged, including what an earlier value
// gave a later reference.
func TestHostile_AdmissionJudgesWhereEachPathLands(t *testing.T) {
	claim := corev1.Volume{Name: "own", VolumeSource: corev1.VolumeSource{PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "c"}}}
	for name, tc := range map[string]struct {
		env    []corev1.EnvVar
		dir    string
		mount  string // the pod's own claim, mounted here
		inject bool
	}{
		"a claim over the cache holds the path": {env: []corev1.EnvVar{{Name: "HF_TOKEN_PATH", Value: "/opt/nvsnap/cache/token"}}, mount: "/opt/nvsnap/cache", inject: true},
		"the cache under the claim's sibling":   {env: []corev1.EnvVar{{Name: "HF_TOKEN_PATH", Value: "/opt/nvsnap/cache/token"}}, mount: "/opt/nvsnap/other"},
		"a working directory with a colon":      {dir: "/tmp/a:/opt/nvsnap/cache", inject: true},
		// The kubelet passes the working directory to the runtime as written.
		"a working directory with a reference": {env: []corev1.EnvVar{{Name: "D", Value: "nvsnap/cache"}}, dir: "/opt/$(D)", inject: true},
		"a value the template replaces":        {env: []corev1.EnvVar{{Name: "HF_HOME", Value: "/opt/nvsnap/cache/hf"}}, inject: true},
		"a reference to a replaced value": {env: []corev1.EnvVar{{Name: "X", Value: "/opt/nvsnap/cache/hf"},
			{Name: "NETRC", Value: "$(X)/.netrc"}, {Name: "X", Value: "/tmp"}}},
	} {
		t.Run(name, func(t *testing.T) {
			m := &Mutator{CacheDir: "/opt/nvsnap", MainContainer: 0}
			pod := cacheDirPod()
			pod.Spec.Containers[0].Env = tc.env
			pod.Spec.Containers[0].WorkingDir = tc.dir
			if tc.mount != "" {
				pod.Spec.Volumes = []corev1.Volume{claim}
				pod.Spec.Containers[0].VolumeMounts = []corev1.VolumeMount{{Name: "own", MountPath: tc.mount}}
			}
			if p := m.cacheDirCapturePatches(pod); (p != nil) != tc.inject {
				t.Errorf("cachedir injected %v, want %v", p != nil, tc.inject)
			}
		})
	}
}

// The probe admission judges is the env the patch sets: a variable the
// workload keeps (its model path on its own claim) is not the template's
// in the probe either, so a later template entry referring to it expands
// as it will in the pod.
func TestHostile_AdmissionProbeKeepsWhatThePatchKeeps(t *testing.T) {
	tmpl := filepath.Join(t.TempDir(), "env")
	if err := os.WriteFile(tmpl, []byte("HF_HOME={model}\nMODEL_INDEX=$(HF_HOME)2\nTORCHINDUCTOR_CACHE_DIR={cache}/torchinductor\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	m := &Mutator{CacheDir: "/opt/nvsnap", MainContainer: 0, CacheEnvFile: tmpl}
	pod := cacheDirPod()
	pod.Spec.Volumes = []corev1.Volume{{Name: "models", VolumeSource: corev1.VolumeSource{PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "m"}}}}
	main := &pod.Spec.Containers[0]
	main.VolumeMounts = []corev1.VolumeMount{{Name: "models", MountPath: "/opt/models"}}
	main.Env = []corev1.EnvVar{{Name: "HF_HOME", Value: "/opt/models"}}
	keep := m.ownModelEnv(pod, main)
	if !keep["HF_HOME"] {
		t.Fatalf("HF_HOME on the claim not kept: %v", keep)
	}
	p := m.cacheDirPatchesKeeping(pod, keep)
	if p == nil {
		t.Fatal("refused the cachedir for a value the pod will not have (MODEL_INDEX=/opt/nvsnap/model2)")
	}
	added := map[string]bool{}
	for _, op := range p {
		if e, ok := op.Value.(corev1.EnvVar); ok && op.Op == "add" {
			added[e.Name] = true
		}
	}
	if added["HF_HOME"] || !added["MODEL_INDEX"] {
		t.Errorf("the patch sets %v; want MODEL_INDEX and not HF_HOME (the pod keeps its own)", added)
	}
}

// A mount whose subtree comes from the env (subPathExpr) is judged at the
// subtree the env gives it, and a subtree that cannot be resolved denies.
func TestHostile_JudgeResolvesSubPathExpr(t *testing.T) {
	at := func(expr string) []corev1.VolumeMount {
		return []corev1.VolumeMount{{Name: cacheDirVolumeName, MountPath: "/x", SubPathExpr: expr}}
	}
	for name, tc := range map[string]struct {
		mounts []corev1.VolumeMount
		env    []corev1.EnvVar
		denied bool
	}{
		"model path through a compile-cache subtree": {mounts: at("$(S)"),
			env: []corev1.EnvVar{{Name: "S", Value: "cache/torchinductor"}, {Name: "NETRC", Value: "/x/model/.netrc"}}, denied: true},
		"compile cache through its subtree": {mounts: at("$(S)"),
			env: []corev1.EnvVar{{Name: "S", Value: "cache"}, {Name: "TORCHINDUCTOR_CACHE_DIR", Value: "/x/torchinductor"}}},
		"subtree from a value not known": {mounts: at("$(S)"),
			env: []corev1.EnvVar{{Name: "HF_HOME", Value: "/x/hub"}}, denied: true},
		"model through its subtree": {mounts: at("model/$(S)"),
			env: []corev1.EnvVar{{Name: "S", Value: "a"}, {Name: "HF_HOME", Value: "/x/hub"}}},
		// $$ is a literal $: the subtree is model/$(S), resolved.
		"an escaped reference in the subtree": {mounts: at("model/$$(S)"),
			env: []corev1.EnvVar{{Name: "HF_HOME", Value: "/x/hub"}}},
		// The last binding of S is a reference admission cannot read: the
		// earlier S=model does not decide the subtree.
		"a subtree from a binding a reference replaced": {mounts: at("$(S)"),
			env: []corev1.EnvVar{{Name: "S", Value: "model"}, {Name: "S", ValueFrom: &corev1.EnvVarSource{ConfigMapKeyRef: &corev1.ConfigMapKeySelector{Key: "s"}}},
				{Name: "HF_HOME", Value: "/x/hub"}}, denied: true},
	} {
		t.Run(name, func(t *testing.T) {
			pod := cacheDirPod() // judged as admission judges a pod: env as written
			pod.Spec.Containers[0].VolumeMounts, pod.Spec.Containers[0].Env = tc.mounts, tc.env
			if got := CachedirEnvDenied(pod); (len(got) > 0) != tc.denied {
				t.Errorf("denials %v, want denied %v", got, tc.denied)
			}
		})
	}
}

// Expanding a value is linear in its length: escaped dollars with no
// closing parenthesis do not rescan the rest of the value.
func TestHostile_ExpandEnvRefsIsLinear(t *testing.T) {
	s := strings.Repeat("$$", 1<<20) + "$(A"
	done := make(chan string, 1)
	go func() { done <- expandEnvRefs(s, map[string]string{"A": "a"}) }()
	select {
	case got := <-done:
		if want := strings.Repeat("$", 1<<20) + "$(A"; got != want {
			t.Errorf("expanded to %d bytes, want %d", len(got), len(want))
		}
	case <-time.After(5 * time.Second):
		t.Fatal("expanding 2 MiB of escaped dollars took over 5s")
	}
}
