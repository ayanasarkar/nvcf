// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"encoding/json"
	"errors"
	"io"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"

	dto "github.com/prometheus/client_model/go"
	"github.com/sirupsen/logrus"
	logtest "github.com/sirupsen/logrus/hooks/test"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
)

// fakeFS maps paths to a device; a path absent from it does not exist, and
// one mapped to an error returns it.
type fakeFS struct {
	dev  map[string]uint64
	errs map[string]error
	// bare are directories that exist but hold no runtime storage.
	bare map[string]bool
	// listErrs are directories that exist but cannot be listed.
	listErrs map[string]error
	// kids are the entries of a directory (host paths); none when absent.
	kids map[string][]string
}

func (f fakeFS) children(p string) ([]string, error) {
	if err, ok := f.listErrs[p]; ok {
		return nil, err
	}
	return f.kids[p], nil
}

func (f fakeFS) holds(p string) (bool, error) {
	if err, ok := f.listErrs[p]; ok {
		return false, err
	}
	return !f.bare[p], nil
}

func allHold(string) (bool, error) { return true, nil }

func (f fakeFS) stat(p string) (uint64, error) {
	if err, ok := f.errs[p]; ok {
		return 0, err
	}
	if d, ok := f.dev[p]; ok {
		return d, nil
	}
	return 0, &fs.PathError{Op: "stat", Path: p, Err: syscall.ENOENT}
}

const (
	devRoot    = 1 // the root disk: /var/lib/kubelet
	devImage   = 2 // a separate image volume (/var/lib/containers on GB300)
	devNVMe    = 3 // a dedicated data disk
	devOverlay = 4
)

// The GB300 layout: CRI-O's /var/lib/containers is its own 4 TB volume,
// /var/lib/kubelet is on the root disk.
func gb300(extra map[string]uint64) fakeFS {
	f := fakeFS{dev: map[string]uint64{
		"/host/var/lib/containers/storage": devImage,
		"/host/var/lib/kubelet":            devRoot,
	}}
	for k, v := range extra {
		f.dev[k] = v
	}
	return f
}

func crioCheck(f fakeFS, dirs ...DataDir) DataFSCheck {
	return DataFSCheck{
		DataDirs:     dirs,
		ImageStorage: ImageStorageCandidates("/var/lib/containers/storage"),
		KubeletRoot:  "/var/lib/kubelet",
		HostRoot:     "/host",
		Stat:         f.stat,
		Holds:        f.holds,
		Children:     f.children,
	}
}

func TestCheckDataFS(t *testing.T) {
	ckpt := DataDir{Name: "checkpoints", Path: "/var/lib/nvsnap/checkpoints"}
	cache := DataDir{Name: "cache", Path: "/var/lib/kubelet/nvsnap/cache"}
	mcache := DataDir{Name: "model-cache", Path: "/var/lib/kubelet/nvsnap/model-cache"}
	for _, tc := range []struct {
		name       string
		check      DataFSCheck
		wantResult string
		wantReady  bool
		wantOn     []string
	}{
		{
			// The incident: checkpoints under /var/lib/containers.
			name: "data on a separate image volume blocks",
			check: crioCheck(gb300(map[string]uint64{
				"/var/lib/nvsnap/checkpoints":   devImage,
				"/var/lib/kubelet/nvsnap/cache": devRoot,
			}), ckpt, cache),
			wantResult: DataFSOnImage, wantOn: []string{"checkpoints"},
		},
		{
			name: "every data dir on the kubelet volume is ok",
			check: crioCheck(gb300(map[string]uint64{
				"/var/lib/nvsnap/checkpoints":         devRoot,
				"/var/lib/kubelet/nvsnap/cache":       devRoot,
				"/var/lib/kubelet/nvsnap/model-cache": devRoot,
			}), ckpt, cache, mcache),
			wantResult: DataFSOK, wantReady: true,
		},
		{
			name: "a dedicated data disk is ok",
			check: crioCheck(gb300(map[string]uint64{
				"/var/lib/nvsnap/checkpoints": devNVMe,
			}), ckpt),
			wantResult: DataFSOK, wantReady: true,
		},
		{
			// A single-disk node: image storage and kubelet on one filesystem.
			// There is nowhere else to put the data; refusing helps nothing.
			name: "image filesystem shared with the kubelet runs",
			check: DataFSCheck{
				DataDirs:     []DataDir{ckpt},
				ImageStorage: []string{"/var/lib/containerd"},
				KubeletRoot:  "/var/lib/kubelet", HostRoot: "/host", Holds: allHold,
				Stat: fakeFS{dev: map[string]uint64{
					"/host/var/lib/containerd":    devRoot,
					"/host/var/lib/kubelet":       devRoot,
					"/var/lib/nvsnap/checkpoints": devRoot,
				}}.stat,
			},
			wantResult: DataFSShared, wantReady: true, wantOn: []string{"checkpoints"},
		},
		{
			// F7: on a CRI-O node the chart's bundle hostPath
			// (DirectoryOrCreate /var/lib/containerd/nvsnap-bundle) creates
			// /var/lib/containerd on the root disk. Only the configured
			// runtime's storage is image storage; that directory is not.
			name: "a runtime root holding no runtime storage does not count",
			check: func() DataFSCheck {
				f := gb300(map[string]uint64{
					"/host/var/lib/containerd":            devRoot,
					"/var/lib/kubelet/nvsnap/model-cache": devRoot,
				})
				f.bare = map[string]bool{"/host/var/lib/containerd": true}
				return crioCheck(f, mcache)
			}(),
			wantResult: DataFSOK, wantReady: true,
		},
		{
			// M2: a CRI-O node whose chart left containerdStorage at its
			// containerd default (a bare /var/lib/containerd on the root
			// disk, made by the bundle hostPath): the well-known CRI-O
			// storage still counts, so an explicit model cache root on the
			// image volume is caught.
			name: "default containerdStorage on CRI-O still finds the image volume",
			check: func() DataFSCheck {
				f := gb300(map[string]uint64{
					"/host/var/lib/containerd":               devRoot,
					"/var/lib/containers/nvsnap-model-cache": devImage,
				})
				f.bare = map[string]bool{"/host/var/lib/containerd": true}
				c := crioCheck(f, DataDir{Name: "model-cache", Path: "/var/lib/containers/nvsnap-model-cache"})
				c.ImageStorage = ImageStorageCandidates("/var/lib/containerd")
				return c
			}(),
			wantResult: DataFSOnImage, wantOn: []string{"model-cache"},
		},
		{
			// Nothing holding runtime storage: the check cannot clear the data.
			name: "no runtime storage anywhere blocks",
			check: func() DataFSCheck {
				f := gb300(nil)
				f.bare = map[string]bool{"/host/var/lib/containers/storage": true}
				return crioCheck(f, ckpt)
			}(),
			wantResult: DataFSUnknown,
		},
		{
			name: "escape hatch runs with data on the image volume",
			check: func() DataFSCheck {
				c := crioCheck(gb300(map[string]uint64{"/var/lib/nvsnap/checkpoints": devImage}), ckpt)
				c.Allow = true
				return c
			}(),
			wantResult: DataFSOnImageAllowed, wantReady: true, wantOn: []string{"checkpoints"},
		},
		{
			// Not created yet: judged by the filesystem it will be created on.
			name: "missing data dir is judged by its parent",
			check: crioCheck(gb300(map[string]uint64{
				"/var/lib/containers": devImage,
			}), DataDir{Name: "cache", Path: "/var/lib/containers/nvsnap-cache"}),
			wantResult: DataFSOnImage, wantOn: []string{"cache"},
		},
		{
			// Fail closed: an unreadable data dir cannot be cleared.
			name: "unreadable data dir blocks",
			check: func() DataFSCheck {
				f := gb300(nil)
				f.errs = map[string]error{"/var/lib/nvsnap/checkpoints": &fs.PathError{Op: "stat", Path: "x", Err: syscall.EACCES}}
				return crioCheck(f, ckpt)
			}(),
			wantResult: DataFSUnknown,
		},
		{
			name: "no image storage on the node blocks",
			check: DataFSCheck{
				DataDirs: []DataDir{ckpt}, ImageStorage: []string{"/var/lib/rancher/containerd"},
				KubeletRoot: "/var/lib/kubelet", HostRoot: "/host", Holds: allHold,
				Stat: fakeFS{dev: map[string]uint64{"/var/lib/nvsnap/checkpoints": devRoot, "/host/var/lib/kubelet": devRoot}}.stat,
			},
			wantResult: DataFSUnknown,
		},
		{
			name: "escape hatch runs when the check cannot tell",
			check: DataFSCheck{
				DataDirs: []DataDir{ckpt}, ImageStorage: []string{"/nope"},
				KubeletRoot: "/var/lib/kubelet", HostRoot: "/host", Allow: true,
				Stat: fakeFS{dev: map[string]uint64{"/var/lib/nvsnap/checkpoints": devRoot}}.stat,
			},
			wantResult: DataFSUnknownAllowed, wantReady: true,
		},
		{
			// Data on the image filesystem is never excused as shared when
			// the kubelet root cannot be read.
			name: "unreadable kubelet root gives no shared exemption",
			check: DataFSCheck{
				DataDirs: []DataDir{ckpt}, ImageStorage: []string{"/var/lib/containerd"},
				KubeletRoot: "/var/lib/kubelet", HostRoot: "/host", Holds: allHold,
				Stat: fakeFS{dev: map[string]uint64{
					"/host/var/lib/containerd":    devRoot,
					"/var/lib/nvsnap/checkpoints": devRoot,
				}}.stat,
			},
			wantResult: DataFSOnImage, wantOn: []string{"checkpoints"},
		},
		{
			// An on-image finding outranks an unreadable directory.
			name: "on image outranks unknown",
			check: func() DataFSCheck {
				f := gb300(map[string]uint64{"/var/lib/nvsnap/checkpoints": devImage})
				f.errs = map[string]error{"/var/lib/kubelet/nvsnap/cache": errors.New("boom")}
				return crioCheck(f, ckpt, cache)
			}(),
			wantResult: DataFSOnImage, wantOn: []string{"checkpoints"},
		},
		{
			name: "overlay root on its own fs and empty paths are fine",
			check: crioCheck(gb300(map[string]uint64{
				"/var/lib/kubelet/nvsnap/overlays": devOverlay,
			}), DataDir{Name: "overlays", Path: "/var/lib/kubelet/nvsnap/overlays"}, DataDir{Name: "unset"}),
			wantResult: DataFSOK, wantReady: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			v := CheckDataFS(tc.check)
			if v.Result != tc.wantResult || v.Ready != tc.wantReady {
				t.Fatalf("result=%s ready=%v, want %s %v (reason: %s)", v.Result, v.Ready, tc.wantResult, tc.wantReady, v.Reason)
			}
			var on []string
			for _, d := range v.OnImage {
				on = append(on, d.Name)
			}
			if strings.Join(on, ",") != strings.Join(tc.wantOn, ",") {
				t.Errorf("onImage=%v, want %v", on, tc.wantOn)
			}
			if v.Reason == "" {
				t.Error("empty reason")
			}
		})
	}
}

// The reason names the offending directory and the image storage, so the
// pod's /ready answer and the log say what to move and from where.
func TestCheckDataFSReasonNamesBothPaths(t *testing.T) {
	v := CheckDataFS(crioCheck(gb300(map[string]uint64{"/var/lib/nvsnap/checkpoints": devImage}),
		DataDir{Name: "checkpoints", Path: "/var/lib/nvsnap/checkpoints"}))
	for _, want := range []string{"checkpoints=/var/lib/nvsnap/checkpoints", "/var/lib/containers/storage", "agent.dataRoot"} {
		if !strings.Contains(v.Reason, want) {
			t.Errorf("reason %q lacks %q", v.Reason, want)
		}
	}
	if v.ImageStorage != "/var/lib/containers/storage" {
		t.Errorf("imageStorage=%q", v.ImageStorage)
	}
}

func dataFSGauge(t *testing.T, result string) float64 {
	t.Helper()
	var m dto.Metric
	if err := metrics.DataFSCheck.WithLabelValues(result).Write(&m); err != nil {
		t.Fatal(err)
	}
	return m.GetGauge().GetValue()
}

func TestReportDataFSSetsGaugeAndLogsError(t *testing.T) {
	log, hook := logtest.NewNullLogger()
	c := crioCheck(gb300(map[string]uint64{"/var/lib/nvsnap/checkpoints": devImage}),
		DataDir{Name: "checkpoints", Path: "/var/lib/nvsnap/checkpoints"})
	v := CheckDataFS(c)
	ReportDataFS(v, c, log)
	for _, r := range DataFSResults {
		want := 0.0
		if r == DataFSOnImage {
			want = 1
		}
		if got := dataFSGauge(t, r); got != want {
			t.Errorf("nvsnap_agent_data_fs_check{result=%q}=%v, want %v", r, got, want)
		}
	}
	e := hook.LastEntry()
	if e == nil || e.Level != logrus.ErrorLevel {
		t.Fatalf("want an error log, got %+v", e)
	}
	if e.Data["data_dirs"] != "checkpoints=/var/lib/nvsnap/checkpoints" || !strings.Contains(e.Data["image_storage"].(string), "/var/lib/containers/storage") {
		t.Errorf("log fields lack both paths: %v", e.Data)
	}

	// A later healthy verdict moves the 1.
	ok := CheckDataFS(crioCheck(gb300(map[string]uint64{"/var/lib/nvsnap/checkpoints": devRoot}),
		DataDir{Name: "checkpoints", Path: "/var/lib/nvsnap/checkpoints"}))
	ReportDataFS(ok, c, log)
	if dataFSGauge(t, DataFSOnImage) != 0 || dataFSGauge(t, DataFSOK) != 1 {
		t.Error("gauge did not move to ok")
	}
}

func TestDataFSBlockedHandler(t *testing.T) {
	v := DataFSVerdict{Result: DataFSOnImage, Reason: "nvsnap data checkpoints=/x is on /var/lib/containers/storage"}
	srv := httptest.NewServer(dataFSBlockedHandler(v))
	defer srv.Close()
	get := func(p string) (int, string) {
		resp, err := http.Get(srv.URL + p) //nolint:noctx // test
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = resp.Body.Close() }()
		b, _ := io.ReadAll(resp.Body)
		return resp.StatusCode, string(b)
	}
	// /health is the readiness probe (and what nvsnap-server's agent health
	// check reads): it fails. Liveness is a TCP check, so the pod is not
	// restarted in a loop.
	if code, _ := get("/health"); code != http.StatusServiceUnavailable {
		t.Errorf("/health=%d, want 503", code)
	}
	code, body := get("/ready")
	if code != http.StatusServiceUnavailable {
		t.Errorf("/ready=%d, want 503", code)
	}
	var got DataFSVerdict
	if err := json.Unmarshal([]byte(body), &got); err != nil || got.Reason != v.Reason || got.Result != DataFSOnImage {
		t.Errorf("/ready body %q, want the verdict", body)
	}
	if code, _ := get("/v1/checkpoint"); code != http.StatusServiceUnavailable {
		t.Errorf("/v1/checkpoint=%d, want 503: a blocked agent serves no API", code)
	}
	metrics.RegisterAgent()
	metrics.DataFSCheck.WithLabelValues(DataFSOnImage).Set(1)
	if code, body := get("/metrics"); code != http.StatusOK || !strings.Contains(body, `nvsnap_agent_data_fs_check{result="on_image_fs"} 1`) {
		t.Errorf("/metrics=%d lacks the gauge", code)
	}
}

func TestConfigDataDirs(t *testing.T) {
	var c Config
	c.CheckpointDir = "/var/lib/nvsnap/checkpoints"
	c.RootfsCapture.CacheDir = "/c"
	c.OverlayRoot = "/o"
	names := func() string {
		var n []string
		for _, d := range c.DataDirs() {
			n = append(n, d.Name+"="+d.Path)
		}
		return strings.Join(n, ",")
	}
	if got := names(); got != "checkpoints=/var/lib/nvsnap/checkpoints,cache=/c,overlays=/o" {
		t.Errorf("base: %s", got)
	}
	c.ModelVolume.Enabled = true
	c.NodeModelCache.Enabled = true
	c.NodeModelCache.Root = "/mc"
	if got := names(); !strings.HasSuffix(got, ",models="+defaultModelVolumeHostRoot+",model-cache=/mc") {
		t.Errorf("features on: %s", got)
	}
}

// The real stat: one filesystem gives one device, and a missing path is
// fs.ErrNotExist, which the walk to the parent relies on.
func TestStatDevReal(t *testing.T) {
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "io.containerd.content.v1.content"), 0o755); err != nil {
		t.Fatal(err)
	}
	a, errA := statDev(dir)
	b, errB := statExisting(statDev, dir+"/not/yet/created")
	if errA != nil || errB != nil || a != b {
		t.Fatalf("dev(%s)=%d,%v; dev(missing child)=%d,%v; want equal", dir, a, errA, b, errB)
	}
	if _, err := statDev(dir + "/missing"); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("missing path: %v, want fs.ErrNotExist", err)
	}
	v := CheckDataFS(DataFSCheck{
		DataDirs:     []DataDir{{Name: "checkpoints", Path: dir + "/checkpoints"}},
		ImageStorage: []string{dir},
		KubeletRoot:  "/no-such-kubelet-root",
	})
	if v.Result != DataFSOnImage || v.Ready {
		t.Fatalf("data under the image dir on the real filesystem: %+v", v)
	}
}

// F6: a runtime root that is an absolute symlink on the host
// (/var/lib/containerd -> /mnt/nvme/containerd) resolves inside the host
// root, not inside the agent container.
func TestCheckDataFSResolvesHostSymlinksUnderHostRoot(t *testing.T) {
	host := t.TempDir()
	for _, d := range []string{"mnt/nvme/containerd/io.containerd.content.v1.content", "var/lib/kubelet"} {
		if err := os.MkdirAll(filepath.Join(host, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Symlink("/mnt/nvme/containerd", filepath.Join(host, "var/lib/containerd")); err != nil {
		t.Fatal(err)
	}
	if got := hostPath(host, "/var/lib/containerd"); got != filepath.Join(host, "mnt/nvme/containerd") {
		t.Fatalf("hostPath=%q, want %q", got, filepath.Join(host, "mnt/nvme/containerd"))
	}
	// Missing: the plain join, which stat then reports as missing.
	if got := hostPath(host, "/var/lib/nope"); got != filepath.Join(host, "var/lib/nope") {
		t.Errorf("missing: %q", got)
	}
	v := CheckDataFS(DataFSCheck{
		DataDirs:     []DataDir{{Name: "checkpoints", Path: filepath.Join(host, "mnt/nvme/containerd/ckpt")}},
		ImageStorage: []string{"/var/lib/containerd"},
		KubeletRoot:  "/nowhere",
		HostRoot:     host,
	})
	if v.Result != DataFSOnImage {
		t.Fatalf("data under the symlinked runtime root: %+v", v)
	}
}

// F2: the agent reports the size of the data, image and kubelet
// filesystems, and flags data on a filesystem smaller than a separate image
// filesystem (bulk data moved off a large NVMe onto a small boot disk).
func TestReportDataFSSizes(t *testing.T) {
	log, hook := logtest.NewNullLogger()
	c := crioCheck(gb300(map[string]uint64{"/var/lib/nvsnap/checkpoints": devRoot}),
		DataDir{Name: "checkpoints", Path: "/var/lib/nvsnap/checkpoints"})
	c.Statfs = func(p string) (uint64, uint64, error) {
		switch p {
		case "/var/lib/nvsnap/checkpoints", "/host/var/lib/kubelet":
			return 200 << 30, 100 << 30, nil
		case "/host/var/lib/containers/storage":
			return 4 << 40, 3 << 40, nil
		}
		return 0, 0, errors.New("no such fs")
	}
	ReportDataFSSizes(c, log)
	get := func(fsName, kind string) float64 {
		var m dto.Metric
		if err := metrics.DataFSBytes.WithLabelValues(fsName, kind).Write(&m); err != nil {
			t.Fatal(err)
		}
		return m.GetGauge().GetValue()
	}
	if get("data", "size") != 200<<30 || get("image", "size") != 4<<40 || get("kubelet", "avail") != 100<<30 {
		t.Errorf("sizes: data=%v image=%v kubelet avail=%v", get("data", "size"), get("image", "size"), get("kubelet", "avail"))
	}
	var m dto.Metric
	_ = metrics.DataFSSmallerThanImage.Write(&m)
	if m.GetGauge().GetValue() != 1 {
		t.Error("data on a smaller filesystem than the image filesystem not flagged")
	}
	if e := hook.LastEntry(); e == nil || e.Level != logrus.WarnLevel {
		t.Errorf("want a warning, got %+v", e)
	}
	// Data on a filesystem as large as the image one: not flagged.
	c.Statfs = func(string) (uint64, uint64, error) { return 4 << 40, 1, nil }
	ReportDataFSSizes(c, log)
	m = dto.Metric{}
	_ = metrics.DataFSSmallerThanImage.Write(&m)
	if m.GetGauge().GetValue() != 0 {
		t.Error("flag not cleared")
	}
}

func TestImageStorageCandidates(t *testing.T) {
	got := strings.Join(ImageStorageCandidates("/var/lib/rancher/k3s/agent/containerd"), ",")
	if got != "/var/lib/rancher/k3s/agent/containerd,/var/lib/containerd,/var/lib/containers/storage" {
		t.Errorf("candidates: %s", got)
	}
	if got := ImageStorageCandidates("/var/lib/containerd/"); len(got) != 2 {
		t.Errorf("duplicate of a well-known root kept: %v", got)
	}
}

func TestHoldsRuntimeStorage(t *testing.T) {
	dir := t.TempDir()
	if ok, err := holdsRuntimeStorage(dir); ok || err != nil {
		t.Errorf("an empty directory: holds %v, err %v", ok, err)
	}
	if ok, err := holdsRuntimeStorage(filepath.Join(dir, "absent")); ok || err != nil {
		t.Errorf("a missing directory: holds %v, err %v", ok, err)
	}
	if err := os.MkdirAll(filepath.Join(dir, "nvsnap-bundle"), 0o755); err != nil {
		t.Fatal(err)
	}
	if ok, _ := holdsRuntimeStorage(dir); ok {
		t.Error("a directory holding only nvsnap's bundle holds runtime storage")
	}
	for _, marker := range []string{"io.containerd.snapshotter.v1.overlayfs", "overlay-images"} {
		d := t.TempDir()
		if err := os.MkdirAll(filepath.Join(d, marker), 0o755); err != nil {
			t.Fatal(err)
		}
		if ok, err := holdsRuntimeStorage(d); !ok || err != nil {
			t.Errorf("%s: not recognised as runtime storage", marker)
		}
	}
}

// An image root that exists but cannot be listed is not "no storage": data
// on its filesystem must not pass as ok because another candidate (on
// another disk) holds runtime storage.
func TestCheckDataFSImageRootUnlistableIsUnknown(t *testing.T) {
	// Containerd storage on the root disk holds markers; the CRI-O root,
	// on the image volume with the data, cannot be listed.
	f := gb300(map[string]uint64{"/host/var/lib/containerd": devRoot, "/var/lib/nvsnap/checkpoints": devImage})
	f.listErrs = map[string]error{"/host/var/lib/containers/storage": syscall.EIO}
	v := CheckDataFS(crioCheck(f, DataDir{Name: "checkpoints", Path: "/var/lib/nvsnap/checkpoints"}))
	if v.Result != DataFSUnknown || v.Ready {
		t.Fatalf("unlistable image root: got %s ready=%v (%s), want unknown, not ready", v.Result, v.Ready, v.Reason)
	}
	if !strings.Contains(v.Reason, "/var/lib/containers/storage") {
		t.Errorf("reason does not name the unlistable root: %s", v.Reason)
	}
}

// Containerd's root on the kubelet's disk, with its content store and
// snapshotter mounted from a separate disk: that disk is image storage
// too. Data on it is on the image filesystem, though the root directory's
// own device is the kubelet's.
func TestCheckDataFSRuntimeSubdirOnItsOwnDisk(t *testing.T) {
	f := fakeFS{dev: map[string]uint64{
		"/host/var/lib/containerd":                                        devRoot,
		"/host/var/lib/containerd/io.containerd.content.v1.content":       devNVMe,
		"/host/var/lib/containerd/io.containerd.snapshotter.v1.overlayfs": devNVMe,
		"/host/var/lib/containerd/nvsnap-checkpoints":                     devRoot,
		"/host/var/lib/kubelet":                                           devRoot,
		"/mnt/nvme/nvsnap/checkpoints":                                    devNVMe,
	}, kids: map[string][]string{"/host/var/lib/containerd": {
		"io.containerd.content.v1.content", "io.containerd.snapshotter.v1.overlayfs", "nvsnap-checkpoints",
	}}}
	c := DataFSCheck{
		DataDirs:     []DataDir{{Name: "checkpoints", Path: "/mnt/nvme/nvsnap/checkpoints"}},
		ImageStorage: ImageStorageCandidates("/var/lib/containerd"),
		KubeletRoot:  "/var/lib/kubelet", HostRoot: "/host",
		Stat: f.stat, Holds: f.holds, Children: f.children,
	}
	v := CheckDataFS(c)
	if v.Result != DataFSOnImage || v.Ready {
		t.Fatalf("data on the content/snapshot disk: got %s ready=%v (%s), want on_image_fs", v.Result, v.Ready, v.Reason)
	}
	// An unlistable runtime root cannot be judged.
	f.listErrs = map[string]error{"/host/var/lib/containerd": syscall.EACCES}
	c.Holds, c.Children = allHold, f.children
	if v := CheckDataFS(c); v.Result != DataFSUnknown {
		t.Errorf("unlistable runtime root: got %s, want unknown", v.Result)
	}

	// Ninth pass, item 10: the snapshotter's snapshots/ on the checkpoint
	// filesystem, its parent and the root on another device. Under the
	// default settings (no escape hatch) the guard refuses startup.
	f.listErrs = nil
	f.dev["/host/var/lib/containerd/io.containerd.content.v1.content"] = devRoot
	f.dev["/host/var/lib/containerd/io.containerd.snapshotter.v1.overlayfs"] = devRoot
	f.dev["/host/var/lib/containerd/io.containerd.snapshotter.v1.overlayfs/snapshots"] = devNVMe
	c.Holds, c.Children = f.holds, f.children
	c.Mounts = func() ([]MountDev, error) {
		return []MountDev{
			{Point: "/host", Dev: devRoot},
			{Point: "/host/var/lib/containerd/io.containerd.snapshotter.v1.overlayfs/snapshots", Dev: devNVMe},
		}, nil
	}
	if v := CheckDataFS(c); v.Result != DataFSOnImage || v.Ready {
		t.Errorf("snapshots/ on the checkpoint disk: got %s ready=%v (%s), want on_image_fs, not ready", v.Result, v.Ready, v.Reason)
	}
}

// The runtime root on the small kubelet disk with its content store on a
// large disk of its own: the image filesystem reported, and compared with
// the data, is that large disk, so data on the small disk is flagged.
func TestReportDataFSSizesRuntimeChildOnItsOwnDisk(t *testing.T) {
	log, _ := logtest.NewNullLogger()
	f := fakeFS{dev: map[string]uint64{
		"/host/var/lib/containerd":                                  devRoot,
		"/host/var/lib/containerd/io.containerd.content.v1.content": devNVMe,
		"/host/var/lib/kubelet":                                     devRoot,
		"/var/lib/kubelet/nvsnap/checkpoints":                       devRoot,
	}, kids: map[string][]string{"/host/var/lib/containerd": {"io.containerd.content.v1.content"}}}
	c := DataFSCheck{
		DataDirs:     []DataDir{{Name: "checkpoints", Path: "/var/lib/kubelet/nvsnap/checkpoints"}},
		ImageStorage: ImageStorageCandidates("/var/lib/containerd"),
		KubeletRoot:  "/var/lib/kubelet", HostRoot: "/host",
		Stat: f.stat, Holds: f.holds, Children: f.children,
		Statfs: func(p string) (uint64, uint64, error) {
			switch p {
			case "/host/var/lib/containerd/io.containerd.content.v1.content":
				return 4 << 40, 3 << 40, nil
			case "/host/var/lib/containerd", "/host/var/lib/kubelet", "/var/lib/kubelet/nvsnap/checkpoints":
				return 200 << 30, 100 << 30, nil
			}
			return 0, 0, errors.New("no such fs")
		},
	}
	ReportDataFSSizes(c, log)
	var m dto.Metric
	_ = metrics.DataFSSmallerThanImage.Write(&m)
	if m.GetGauge().GetValue() != 1 {
		t.Error("data on the small disk, image content on a large one: not flagged")
	}
	m = dto.Metric{}
	_ = metrics.DataFSBytes.WithLabelValues("image", "size").Write(&m)
	if m.GetGauge().GetValue() != 4<<40 {
		t.Errorf("image size %v, want the content store's 4 TiB", m.GetGauge().GetValue())
	}
}

// A blocked agent keeps the RED metrics of its HTTP server: each request is
// counted by method, a bounded route and status.
func TestDataFSBlockedHandlerCountsRequests(t *testing.T) {
	metrics.RegisterAgent()
	srv := httptest.NewServer(dataFSBlockedHandler(DataFSVerdict{Result: DataFSOnImage}))
	defer srv.Close()
	count := func(route, code string) float64 {
		var m dto.Metric
		_ = metrics.APIRequestsTotal.WithLabelValues("GET", route, code).Write(&m)
		return m.GetCounter().GetValue()
	}
	h0, o0 := count("/health", "503"), count("/", "503")
	for _, p := range []string{"/health", "/v1/checkpoint", "/v1/x/y/z"} {
		resp, err := http.Get(srv.URL + p) //nolint:noctx // test
		if err != nil {
			t.Fatal(err)
		}
		_ = resp.Body.Close()
	}
	if count("/health", "503")-h0 != 1 {
		t.Error("/health not counted")
	}
	if count("/", "503")-o0 != 2 {
		t.Errorf("rejected API paths not counted under the bounded route \"/\": %v", count("/", "503")-o0)
	}
}

// containerd's snapshots/ mounted from the data disk two levels down
// (io.containerd.snapshotter.v1.overlayfs/snapshots), its parent and the
// root on the root disk: the data shares the image filesystem.
func TestCheckDataFSNestedSnapshotsMount(t *testing.T) {
	f := fakeFS{dev: map[string]uint64{
		"/host/var/lib/containerd": devRoot,
		"/host/var/lib/containerd/io.containerd.snapshotter.v1.overlayfs": devRoot,
		"/host/var/lib/kubelet":        devRoot,
		"/mnt/nvme/nvsnap/checkpoints": devNVMe,
	}, kids: map[string][]string{"/host/var/lib/containerd": {"io.containerd.snapshotter.v1.overlayfs"}}}
	mounts := []MountDev{
		{Point: "/host", Dev: devRoot},
		{Point: "/host/var/lib/containerd/io.containerd.snapshotter.v1.overlayfs/snapshots", Dev: devNVMe},
		{Point: "/host/var/lib/containerdX", Dev: devNVMe + 1}, // not under the root
	}
	c := DataFSCheck{
		DataDirs:     []DataDir{{Name: "checkpoints", Path: "/mnt/nvme/nvsnap/checkpoints"}},
		ImageStorage: ImageStorageCandidates("/var/lib/containerd"),
		KubeletRoot:  "/var/lib/kubelet", HostRoot: "/host",
		Stat: f.stat, Holds: f.holds, Children: f.children,
		Mounts: func() ([]MountDev, error) { return mounts, nil },
	}
	if v := CheckDataFS(c); v.Result != DataFSOnImage || v.Ready {
		t.Fatalf("data on the snapshots disk: got %s ready=%v (%s), want on_image_fs", v.Result, v.Ready, v.Reason)
	}
	// A mount under nvsnap-* is nvsnap data, not image storage.
	mounts[1].Point = "/host/var/lib/containerd/nvsnap-checkpoints"
	if v := CheckDataFS(c); v.Result != DataFSOK {
		t.Errorf("an nvsnap-* mount counted as image storage: got %s (%s)", v.Result, v.Reason)
	}
	// Without the mount table the guard cannot tell.
	c.Mounts = func() ([]MountDev, error) { return nil, syscall.EACCES }
	if v := CheckDataFS(c); v.Result != DataFSUnknown {
		t.Errorf("unreadable mount table: got %s, want unknown", v.Result)
	}
}

func TestParseMountInfo(t *testing.T) {
	in := "22 1 259:1 / /host rw - ext4 /dev/nvme0n1p1 rw\n" +
		"901 22 259:7 / /host/var/lib/containerd/a\\040b rw - ext4 /dev/nvme1n1 rw\n" +
		"bad line\n"
	got := parseMountInfo(in)
	if len(got) != 2 || got[1].Point != "/host/var/lib/containerd/a b" {
		t.Fatalf("got %+v", got)
	}
	var st syscall.Stat_t
	if err := syscall.Stat("/", &st); err != nil {
		t.Skip(err)
	}
	// The device encoding matches stat(2): read our own root's.
	own, err := os.ReadFile("/proc/self/mountinfo")
	if err != nil {
		t.Skip(err)
	}
	for _, m := range parseMountInfo(string(own)) {
		if m.Point == "/" && m.Dev != uint64(st.Dev) { //nolint:unconvert
			t.Errorf("/ device %d from mountinfo, %d from stat", m.Dev, st.Dev)
		}
	}
}

// A runtime child that is a symlink out of the runtime root, with a
// filesystem mounted below its target: that mount is image storage too.
func TestCheckDataFSMountUnderASymlinkedRuntimeChild(t *testing.T) {
	root := t.TempDir()
	for _, d := range []string{"var/lib/containerd", "var/lib/kubelet", "mnt/snap/snapshots"} {
		if err := os.MkdirAll(filepath.Join(root, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	child := "io.containerd.snapshotter.v1.overlayfs"
	if err := os.Symlink("/mnt/snap", filepath.Join(root, "var/lib/containerd", child)); err != nil {
		t.Fatal(err)
	}
	f := fakeFS{dev: map[string]uint64{
		filepath.Join(root, "var/lib/containerd"): devRoot,
		filepath.Join(root, "mnt/snap"):           devRoot,
		filepath.Join(root, "var/lib/kubelet"):    devRoot,
		"/mnt/nvme/nvsnap/checkpoints":            devNVMe,
	}, kids: map[string][]string{filepath.Join(root, "var/lib/containerd"): {child}}}
	c := DataFSCheck{
		DataDirs:     []DataDir{{Name: "checkpoints", Path: "/mnt/nvme/nvsnap/checkpoints"}},
		ImageStorage: []string{"/var/lib/containerd"},
		KubeletRoot:  "/var/lib/kubelet", HostRoot: root,
		Stat: f.stat, Holds: f.holds, Children: f.children,
		Mounts: func() ([]MountDev, error) {
			return []MountDev{{Point: filepath.Join(root, "mnt/snap/snapshots"), Dev: devNVMe}}, nil
		},
	}
	if v := CheckDataFS(c); v.Result != DataFSOnImage || v.Ready {
		t.Errorf("snapshots under a symlinked snapshotter on the data disk: got %s ready=%v (%s), want on_image_fs", v.Result, v.Ready, v.Reason)
	}
}

// Eleventh pass: the snapshotter's snapshots/ is a symlink one level below
// its plugin directory, to the disk that holds the checkpoints. That disk
// is image storage: the guard refuses.
func TestCheckDataFSNestedSnapshotsSymlink(t *testing.T) {
	root := t.TempDir()
	plugin := "io.containerd.snapshotter.v1.overlayfs"
	for _, d := range []string{"var/lib/containerd/" + plugin, "var/lib/kubelet", "mnt/nvme/snaps"} {
		if err := os.MkdirAll(filepath.Join(root, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Symlink("/mnt/nvme/snaps", filepath.Join(root, "var/lib/containerd", plugin, "snapshots")); err != nil {
		t.Fatal(err)
	}
	f := fakeFS{dev: map[string]uint64{
		filepath.Join(root, "var/lib/containerd"):         devRoot,
		filepath.Join(root, "var/lib/containerd", plugin): devRoot,
		filepath.Join(root, "mnt/nvme/snaps"):             devNVMe,
		filepath.Join(root, "var/lib/kubelet"):            devRoot,
		"/mnt/nvme/nvsnap/checkpoints":                    devNVMe,
	}, kids: map[string][]string{
		filepath.Join(root, "var/lib/containerd"):         {plugin},
		filepath.Join(root, "var/lib/containerd", plugin): {"snapshots"},
	}}
	c := DataFSCheck{
		DataDirs:     []DataDir{{Name: "checkpoints", Path: "/mnt/nvme/nvsnap/checkpoints"}},
		ImageStorage: []string{"/var/lib/containerd"},
		KubeletRoot:  "/var/lib/kubelet", HostRoot: root,
		Stat: f.stat, Holds: f.holds, Children: f.children,
		Mounts: func() ([]MountDev, error) { return nil, nil },
	}
	if v := CheckDataFS(c); v.Result != DataFSOnImage || v.Ready {
		t.Errorf("checkpoints on the disk of a nested snapshots/ symlink: got %s ready=%v (%s), want on_image_fs", v.Result, v.Ready, v.Reason)
	}
}

// An image layer's own symlink (a CRI-O overlay/<id>/diff/models ->
// /mnt/models) is image content, not storage: the guard does not resolve
// it, so the data disk it happens to name is not image storage.
func TestCheckDataFSIgnoresSymlinksInsideImageLayers(t *testing.T) {
	root := t.TempDir()
	id := "0123abcd"
	for _, d := range []string{"var/lib/containers/storage/overlay/" + id + "/diff", "var/lib/containers/storage/overlay/l", "var/lib/kubelet", "mnt/models"} {
		if err := os.MkdirAll(filepath.Join(root, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	ov := filepath.Join(root, "var/lib/containers/storage/overlay")
	if err := os.Symlink("/mnt/models", filepath.Join(ov, id, "diff", "models")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("../"+id+"/diff", filepath.Join(ov, "l", "ALIAS")); err != nil {
		t.Fatal(err)
	}
	f := fakeFS{dev: map[string]uint64{
		filepath.Join(root, "var/lib/containers/storage"): devImage,
		ov:                                     devImage,
		filepath.Join(ov, id):                  devImage,
		filepath.Join(ov, id, "diff"):          devImage,
		filepath.Join(ov, "l"):                 devImage,
		filepath.Join(root, "mnt/models"):      devNVMe,
		filepath.Join(root, "var/lib/kubelet"): devRoot,
		"/mnt/models/nvsnap/checkpoints":       devNVMe,
	}, kids: map[string][]string{
		filepath.Join(root, "var/lib/containers/storage"): {"overlay"},
		ov:                            {id, "l"},
		filepath.Join(ov, id):         {"diff"},
		filepath.Join(ov, id, "diff"): {"models"},
		filepath.Join(ov, "l"):        {"ALIAS"},
	}}
	c := DataFSCheck{
		DataDirs:     []DataDir{{Name: "checkpoints", Path: "/mnt/models/nvsnap/checkpoints"}},
		ImageStorage: []string{"/var/lib/containers/storage"},
		KubeletRoot:  "/var/lib/kubelet", HostRoot: root,
		Stat: f.stat, Holds: f.holds, Children: f.children,
		Mounts: func() ([]MountDev, error) { return nil, nil },
	}
	if v := CheckDataFS(c); v.Result != DataFSOK || !v.Ready {
		t.Errorf("a symlink inside an image layer counted as storage: got %s ready=%v (%s), want ok", v.Result, v.Ready, v.Reason)
	}
}
