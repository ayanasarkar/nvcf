// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"context"
	"slices"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/election"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelvolume"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
)

const fbCheckpoints = "/var/lib/containerd/nvsnap-checkpoints"

// fallbackModelMutator is a CRIU cluster's mutator for a model reader,
// every GPU pod under the library, whose configurations fall back as fb
// says (none when ok is false).
func fallbackModelMutator(t *testing.T, fb CRIUFallback, ok bool) (*Mutator, *corev1.Pod, *int) {
	t.Helper()
	kc := fake.NewSimpleClientset()
	m, _ := mvMutatorReader(t, modelvolume.ModeBlock, "", election.RoleFollower, kc)
	m.CRIUCapture, m.Kube, m.GPUShareByDefault, m.CheckpointHostRoot = true, kc, true, fbCheckpoints
	asked := 0
	m.CRIUFallback = func(_ context.Context, ns, uri string, ordinal int, _ string) (CRIUFallback, bool) {
		asked++
		if ns != "sr-fn" || !strings.HasPrefix(uri, "cache://") || ordinal != 0 {
			t.Errorf("asked for %s %s %d", ns, uri, ordinal)
		}
		return fb, ok
	}
	completeModelPV(t, kc, scoped("sr-fn", ngcFunctionKey))
	return m, ngcFunctionPod(), &asked
}

func admit(t *testing.T, m *Mutator, pod *corev1.Pod) *corev1.Pod {
	t.Helper()
	patches, err := m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	return applyPatches(t, pod, patches)
}

func fbEnv(c corev1.Container) map[string]string {
	env := map[string]string{}
	for _, e := range c.Env {
		env[e.Name] = e.Value
	}
	return env
}

func volumeNamed(p *corev1.Pod, name string) *corev1.Volume {
	for i := range p.Spec.Volumes {
		if p.Spec.Volumes[i].Name == name {
			return &p.Spec.Volumes[i]
		}
	}
	return nil
}

func initNamed(p *corev1.Pod, name string) *corev1.Container {
	for i := range p.Spec.InitContainers {
		if p.Spec.InitContainers[i].Name == name {
			return &p.Spec.InitContainers[i]
		}
	}
	return nil
}

// A model reader whose configuration does not start under the library
// goes without it, gets the cachedir, and is seeded from its rank's
// capture once the agent has it on the node.
func TestCRIUFallbackGPUShareFailedReader(t *testing.T) {
	id := FallbackCaptureID("k", 0)
	m, pod, _ := fallbackModelMutator(t, CRIUFallback{Reason: FallbackGPUShareFailed, Capture: id}, true)
	got := admit(t, m, pod)
	main := got.Spec.Containers[0]
	if strings.Contains(fbEnv(main)["LD_PRELOAD"], GPUShareLibPath) {
		t.Error("the library was placed for a configuration that does not start under it")
	}
	if v := volumeNamed(got, cacheDirVolumeName); v == nil || v.EmptyDir == nil {
		t.Fatalf("no cachedir: %v", got.Spec.Volumes)
	}
	if env := fbEnv(main); env["TRITON_CACHE_DIR"] != "/opt/nvsnap/cache/.triton/cache" || env["HOME"] != "" {
		t.Errorf("want the compile caches in the cachedir and HOME untouched: %v", env)
	}
	a := got.Annotations
	if a[CaptureMethodAnnotation] != "cachedir" || a[FallbackReasonAnnotation] != FallbackGPUShareFailed || a[FallbackCaptureAnnotation] != id {
		t.Errorf("annotations %v", a)
	}
	capture, readyDir := volumeNamed(got, fallbackCaptureVolume), volumeNamed(got, fallbackReadyVolume)
	if capture == nil || capture.HostPath == nil || capture.HostPath.Path != fbCheckpoints+"/"+id {
		t.Fatalf("capture volume %+v", capture)
	}
	if readyDir == nil || readyDir.HostPath == nil || readyDir.HostPath.Path != fbCheckpoints+"/"+FallbackReadySubdir+"/"+id {
		t.Fatalf("ready volume %+v", readyDir)
	}
	seed := initNamed(got, fallbackSeedInit)
	if seed == nil {
		t.Fatal("no seed")
	}
	cmd := strings.Join(seed.Command, " ")
	for _, want := range []string{"seed --from " + fallbackCaptureMount + "/" + FallbackCaptureTree + " --to /opt/nvsnap",
		"--marker " + fallbackReadyMount + "/" + FallbackReadyFile, "--deadline 900",
		"--links " + fallbackCaptureMount + "/" + FallbackManifestFile} {
		if !strings.Contains(cmd, want) {
			t.Errorf("seed %q lacks %q", cmd, want)
		}
	}
	for _, c := range got.Spec.Containers {
		for _, vm := range c.VolumeMounts {
			if vm.Name == fallbackCaptureVolume || vm.Name == fallbackReadyVolume {
				t.Errorf("container %s mounts %s: only the seed may", c.Name, vm.Name)
			}
		}
	}
	if initNamed(got, cacheSeedInitName) != nil || got.Labels[CacheCaptureLabel] != "" {
		t.Error("the compile-cache set ran for a fallback pod")
	}
}

// A capture or restore that failed keeps the library (a later CRIU attempt
// needs it); without a capture of its rank yet the pod is only stamped for
// one.
func TestCRIUFallbackFailedKeepsTheLibrary(t *testing.T) {
	m, pod, _ := fallbackModelMutator(t, CRIUFallback{Reason: "failed"}, true)
	got := admit(t, m, pod)
	if !strings.Contains(fbEnv(got.Spec.Containers[0])["LD_PRELOAD"], GPUShareLibPath) {
		t.Error("the library was dropped for a capture that failed")
	}
	if got.Annotations[FallbackReasonAnnotation] != "failed" || got.Annotations[FallbackCaptureAnnotation] != "" {
		t.Errorf("annotations %v", got.Annotations)
	}
	if volumeNamed(got, cacheDirVolumeName) == nil || initNamed(got, fallbackSeedInit) != nil || volumeNamed(got, fallbackCaptureVolume) != nil {
		t.Error("want the cachedir and no seed")
	}
}

// A configuration CRIU serves is decorated as before: no cachedir.
func TestCRIUFallbackNoneLeavesCRIUAlone(t *testing.T) {
	m, pod, asked := fallbackModelMutator(t, CRIUFallback{}, false)
	got := admit(t, m, pod)
	if *asked != 1 {
		t.Errorf("asked %d times", *asked)
	}
	if volumeNamed(got, cacheDirVolumeName) != nil || got.Annotations[FallbackReasonAnnotation] != "" {
		t.Error("a configuration CRIU serves fell back")
	}
	if !strings.Contains(fbEnv(got.Spec.Containers[0])["LD_PRELOAD"], GPUShareLibPath) {
		t.Error("the library is missing")
	}
}

// A capture name that is not one segment of the capture prefix never
// becomes a host path.
func TestCRIUFallbackRefusesOtherPaths(t *testing.T) {
	for _, bad := range []string{"../etc", "cachedir-k/../../x", "other-0", ".."} {
		m, pod, _ := fallbackModelMutator(t, CRIUFallback{Reason: "failed", Capture: bad}, true)
		got := admit(t, m, pod)
		if volumeNamed(got, fallbackCaptureVolume) != nil || got.Annotations[FallbackCaptureAnnotation] != "" {
			t.Errorf("%q became a capture mount", bad)
		}
	}
}

// A pod whose model is not in a model volume gets the cachedir with the
// model under it, as a labelled pod does without CRIU.
func TestCRIUFallbackWithoutModelVolume(t *testing.T) {
	id := FallbackCaptureID("k", 0)
	m := &Mutator{Backend: newBackend(t), CacheDir: "/opt/nvsnap", Composer: &rootfsonly.HashInputComposer{CUDADriverMajor: 610}, CRIUCapture: true,
		CheckpointHostRoot: fbCheckpoints,
		CRIUFallback: func(context.Context, string, string, int, string) (CRIUFallback, bool) {
			return CRIUFallback{Reason: "restore-failed", Capture: id}, true
		}}
	pod := gpuRank("engine-0", metav1.OwnerReference{Kind: "StatefulSet", Name: "engine"})
	got := admit(t, m, pod)
	env := fbEnv(got.Spec.Containers[0])
	if env["HOME"] != "" || env["TORCHINDUCTOR_CACHE_DIR"] != "/opt/nvsnap/cache/torchinductor" || !strings.HasPrefix(env["HF_HOME"], "/opt/nvsnap/model") {
		t.Errorf("env %v", env)
	}
	if volumeNamed(got, cacheDirVolumeName) == nil || initNamed(got, fallbackSeedInit) == nil || got.Annotations[FallbackCaptureAnnotation] != id {
		t.Errorf("want the cachedir seeded from %s: %v", id, got.Spec.InitContainers)
	}
}

// A fallback pod keeps a model path its chart points at storage of its own
// (#3836): it reads and downloads the model where it would without nvsnap.
// Its compile caches still go to the cachedir, and a model path nvsnap's
// cachedir can hold better (the image's filesystem, an emptyDir, a value
// admission cannot read) is moved there as before.
func TestCRIUFallbackKeepsTheWorkloadsModelPath(t *testing.T) {
	id := FallbackCaptureID("k", 0)
	pvc := corev1.Volume{Name: "models", VolumeSource: corev1.VolumeSource{
		PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "model-cache"}}}
	host := corev1.Volume{Name: "models", VolumeSource: corev1.VolumeSource{
		HostPath: &corev1.HostPathVolumeSource{Path: "/raid/models"}}}
	scratch := corev1.Volume{Name: "models", VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}
	ref := &corev1.EnvVarSource{ConfigMapKeyRef: &corev1.ConfigMapKeySelector{Key: "hf"}}
	for _, c := range []struct {
		name   string
		vol    *corev1.Volume
		env    []corev1.EnvVar
		hf     string // HF_HOME the engine runs with
		nim    string // NIM_CACHE_PATH
		hfSets int    // HF_HOME entries in the spec
	}{
		{"HF_HOME on the chart's claim", &pvc, []corev1.EnvVar{{Name: "HF_HOME", Value: "/opt/models"}},
			"/opt/models", "/opt/nvsnap/model", 1},
		{"HF_HOME inside the claim", &pvc, []corev1.EnvVar{{Name: "HF_HOME", Value: "/opt/models/hf/"}},
			"/opt/models/hf/", "/opt/nvsnap/model", 1},
		{"HF_HOME on a host path", &host, []corev1.EnvVar{{Name: "HF_HOME", Value: "/opt/models"}},
			"/opt/models", "/opt/nvsnap/model", 1},
		{"NIM_CACHE_PATH on the claim, no HF_HOME", &pvc, []corev1.EnvVar{{Name: "NIM_CACHE_PATH", Value: "/opt/models/nim"}},
			"/opt/nvsnap/model", "/opt/models/nim", 1},
		{"HF_HOME on an emptyDir", &scratch, []corev1.EnvVar{{Name: "HF_HOME", Value: "/opt/models"}},
			"/opt/nvsnap/model", "/opt/nvsnap/model", 2},
		{"HF_HOME in the image's filesystem", nil, []corev1.EnvVar{{Name: "HF_HOME", Value: "/opt/models"}},
			"/opt/nvsnap/model", "/opt/nvsnap/model", 2},
		{"HF_HOME next to the claim, not in it", &pvc, []corev1.EnvVar{{Name: "HF_HOME", Value: "/opt/models2"}},
			"/opt/nvsnap/model", "/opt/nvsnap/model", 2},
		{"HF_HOME from a reference", &pvc, []corev1.EnvVar{{Name: "HF_HOME", ValueFrom: ref}},
			"/opt/nvsnap/model", "/opt/nvsnap/model", 2},
		{"a later HF_HOME off the claim wins", &pvc, []corev1.EnvVar{{Name: "HF_HOME", Value: "/opt/models"}, {Name: "HF_HOME", Value: "/tmp/hf"}},
			"/opt/nvsnap/model", "/opt/nvsnap/model", 3},
		{"a later HF_HOME on the claim wins", &pvc, []corev1.EnvVar{{Name: "HF_HOME", Value: "/tmp/hf"}, {Name: "HF_HOME", Value: "/opt/models"}},
			"/opt/models", "/opt/nvsnap/model", 2},
		{"HF_HOME with $(VAR) expansion", &pvc, []corev1.EnvVar{{Name: "SUB", Value: "../../tmp"}, {Name: "HF_HOME", Value: "/opt/models/$(SUB)"}},
			"/opt/nvsnap/model", "/opt/nvsnap/model", 2},
	} {
		m := &Mutator{Backend: newBackend(t), CacheDir: "/opt/nvsnap", Composer: &rootfsonly.HashInputComposer{CUDADriverMajor: 610}, CRIUCapture: true,
			CheckpointHostRoot: fbCheckpoints,
			CRIUFallback: func(context.Context, string, string, int, string) (CRIUFallback, bool) {
				return CRIUFallback{Reason: FallbackGPUShareFailed, Capture: id}, true
			}}
		pod := gpuRank("engine-0", metav1.OwnerReference{Kind: "StatefulSet", Name: "engine"})
		pod.Spec.Containers[0].Env = c.env
		if c.vol != nil {
			pod.Spec.Volumes = []corev1.Volume{*c.vol}
			pod.Spec.Containers[0].VolumeMounts = []corev1.VolumeMount{{Name: "models", MountPath: "/opt/models"}}
		}
		got := admit(t, m, pod)
		main := got.Spec.Containers[0]
		env, sets := fbEnv(main), 0 // the last entry of a name is the one the container gets
		for _, e := range main.Env {
			if e.Name == "HF_HOME" {
				sets++
			}
		}
		if env["HF_HOME"] != c.hf || env["NIM_CACHE_PATH"] != c.nim || sets != c.hfSets {
			t.Errorf("%s: HF_HOME %q (%d entries) NIM_CACHE_PATH %q, want %q (%d) %q", c.name, env["HF_HOME"], sets,
				env["NIM_CACHE_PATH"], c.hf, c.hfSets, c.nim)
		}
		// The compile caches go to the cachedir; HOME does not (it holds
		// credentials such as .netrc, which a capture must never carry).
		if env["TORCHINDUCTOR_CACHE_DIR"] != "/opt/nvsnap/cache/torchinductor" || env["HOME"] != "" ||
			volumeNamed(got, cacheDirVolumeName) == nil || initNamed(got, fallbackSeedInit) == nil {
			t.Errorf("%s: the compile caches left the cachedir, or HOME moved into it: %v", c.name, env)
		}
	}
}

// A cachedir root configured with a trailing slash keeps the workload's
// model path all the same.
func TestCRIUFallbackKeepsTheModelPathWithASlashedRoot(t *testing.T) {
	id := FallbackCaptureID("k", 0)
	m := &Mutator{Backend: newBackend(t), CacheDir: "/opt/nvsnap/", Composer: &rootfsonly.HashInputComposer{CUDADriverMajor: 610}, CRIUCapture: true,
		CheckpointHostRoot: fbCheckpoints,
		CRIUFallback: func(context.Context, string, string, int, string) (CRIUFallback, bool) {
			return CRIUFallback{Reason: FallbackGPUShareFailed, Capture: id}, true
		}}
	pod := gpuRank("engine-0", metav1.OwnerReference{Kind: "StatefulSet", Name: "engine"})
	pod.Spec.Volumes = []corev1.Volume{{Name: "models", VolumeSource: corev1.VolumeSource{
		PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "model-cache"}}}}
	pod.Spec.Containers[0].VolumeMounts = []corev1.VolumeMount{{Name: "models", MountPath: "/opt/models"}}
	pod.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "HF_HOME", Value: "/opt/models"}}
	got := admit(t, m, pod)
	if v := fbEnv(got.Spec.Containers[0])["HF_HOME"]; v != "/opt/models" {
		t.Errorf("HF_HOME %q with CacheDir %q, want the chart's /opt/models", v, m.CacheDir)
	}
}

// A mount below the claim, or the cachedir's own over it, decides: the
// path is not on the claim then.
func TestCRIUFallbackModelPathUnderAnotherMount(t *testing.T) {
	id := FallbackCaptureID("k", 0)
	pvc := func(name string) corev1.Volume {
		return corev1.Volume{Name: name, VolumeSource: corev1.VolumeSource{PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: name}}}
	}
	for _, c := range []struct {
		name   string
		vols   []corev1.Volume
		mounts []corev1.VolumeMount
		hf     string
		want   string
	}{
		{"an emptyDir mounted inside the claim", []corev1.Volume{pvc("models"), {Name: "scratch", VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}},
			[]corev1.VolumeMount{{Name: "models", MountPath: "/models"}, {Name: "scratch", MountPath: "/models/hf"}}, "/models/hf", "/opt/nvsnap/model"},
		{"a claim mounted inside an emptyDir", []corev1.Volume{{Name: "scratch", VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}, pvc("models")},
			[]corev1.VolumeMount{{Name: "scratch", MountPath: "/data"}, {Name: "models", MountPath: "/data/models"}}, "/data/models/hf", "/data/models/hf"},
		{"a claim over the cachedir's mount point", []corev1.Volume{pvc("opt")},
			[]corev1.VolumeMount{{Name: "opt", MountPath: "/opt"}}, "/opt/nvsnap/model/hf", "/opt/nvsnap/model"},
		// A claim mounted inside the cachedir lies over the cachedir's
		// emptyDir (a nested mount over its parent): the path is on the
		// claim, and kept.
		{"a claim mounted inside the cachedir", []corev1.Volume{pvc("persist")},
			[]corev1.VolumeMount{{Name: "persist", MountPath: "/opt/nvsnap/persist"}}, "/opt/nvsnap/persist/hf", "/opt/nvsnap/persist/hf"},
		{"a claim mounted inside the cachedir's model directory", []corev1.Volume{pvc("persist")},
			[]corev1.VolumeMount{{Name: "persist", MountPath: "/opt/nvsnap/model/hf"}}, "/opt/nvsnap/model/hf", "/opt/nvsnap/model/hf"},
	} {
		m := &Mutator{Backend: newBackend(t), CacheDir: "/opt/nvsnap", Composer: &rootfsonly.HashInputComposer{CUDADriverMajor: 610}, CRIUCapture: true,
			CheckpointHostRoot: fbCheckpoints,
			CRIUFallback: func(context.Context, string, string, int, string) (CRIUFallback, bool) {
				return CRIUFallback{Reason: FallbackGPUShareFailed, Capture: id}, true
			}}
		pod := gpuRank("engine-0", metav1.OwnerReference{Kind: "StatefulSet", Name: "engine"})
		pod.Spec.Volumes, pod.Spec.Containers[0].VolumeMounts = c.vols, c.mounts
		pod.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "HF_HOME", Value: c.hf}}
		got := admit(t, m, pod)
		if v := fbEnv(got.Spec.Containers[0])["HF_HOME"]; v != c.want {
			t.Errorf("%s: HF_HOME %q, want %q", c.name, v, c.want)
		}
	}
}

// The same pod, CRIU serving its configuration, is admitted as before: the
// model path is the fallback's decision only.
func TestCachedirCaptureStillMovesTheModel(t *testing.T) {
	m := &Mutator{Backend: newBackend(t), CacheDir: "/opt/nvsnap"}
	pod := gpuRank("engine-0", metav1.OwnerReference{Kind: "StatefulSet", Name: "engine"})
	pod.Labels = map[string]string{CaptureLabel: "true"}
	pod.Spec.Volumes = []corev1.Volume{{Name: "models", VolumeSource: corev1.VolumeSource{
		PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "model-cache"}}}}
	pod.Spec.Containers[0].VolumeMounts = []corev1.VolumeMount{{Name: "models", MountPath: "/opt/models"}}
	pod.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "HF_HOME", Value: "/opt/models"}}
	got := applyPatches(t, pod, m.cacheDirCapturePatches(pod))
	if v := fbEnv(got.Spec.Containers[0])["HF_HOME"]; v != "/opt/nvsnap/model" {
		t.Errorf("HF_HOME %q, want the cachedir's", v)
	}
}

// A rank whose group capture is usable restores from it; the fallback is
// not asked.
func TestCRIUFallbackNotForPlaceholders(t *testing.T) {
	g := CRIUGroup{Checkpoints: []string{"r0__1", "r1__1"}, Nodes: []string{"n0", "n1"}}
	m, _ := groupMutator(t, g, "")
	m.CRIUCapture, m.CacheDir = true, "/opt/nvsnap"
	m.CRIUFallback = func(context.Context, string, string, int, string) (CRIUFallback, bool) {
		t.Error("asked for a fallback")
		return CRIUFallback{Reason: "failed"}, true
	}
	pod := lwsRank("0")
	pod.Annotations[CRIUGroupAnnotation] = "set-by-a-previous-admission"
	got := admit(t, m, pod)
	if got.Annotations[FallbackReasonAnnotation] != "" {
		t.Error("a placeholder fell back")
	}
}

func TestFallbackCaptureID(t *testing.T) {
	if id := FallbackCaptureID("0123abcd", 3); id != "cachedir-0123abcd-3" || !validFallbackCapture(id) {
		t.Errorf("id %q", id)
	}
	if slices.Contains([]bool{validFallbackCapture("cachedir-a/b"), validFallbackCapture("x")}, true) {
		t.Error("an invalid capture name accepted")
	}
}

// A configuration the cluster's GPU drivers keep from CRIU goes without
// the library too (nothing is captured with it), gets the cachedir, and
// is not held for a capture.
func TestCRIUFallbackDriverReader(t *testing.T) {
	m, pod, _ := fallbackModelMutator(t, CRIUFallback{Reason: FallbackDriver}, true)
	got := admit(t, m, pod)
	main := got.Spec.Containers[0]
	if strings.Contains(fbEnv(main)["LD_PRELOAD"], GPUShareLibPath) {
		t.Error("the library was placed for a configuration the drivers keep from CRIU")
	}
	if v := volumeNamed(got, cacheDirVolumeName); v == nil || v.EmptyDir == nil {
		t.Fatalf("no cachedir: %v", got.Spec.Volumes)
	}
	if a := got.Annotations; a[CaptureMethodAnnotation] != "cachedir" || a[FallbackReasonAnnotation] != FallbackDriver {
		t.Errorf("annotations %v", a)
	}
	for _, g := range got.Spec.ReadinessGates {
		if strings.Contains(string(g.ConditionType), "capture") {
			t.Errorf("held for a capture: %v", got.Spec.ReadinessGates)
		}
	}
}
