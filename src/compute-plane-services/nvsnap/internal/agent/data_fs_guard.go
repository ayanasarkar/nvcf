// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Data on the image filesystem guard. nvsnap's host data (checkpoints,
// caches, overlays, model volumes, the node model cache) must not share a
// filesystem with the container runtime's image storage when the node keeps
// that storage on a volume of its own: image pulls and nvsnap's writes then
// fill one disk, and a full image filesystem puts the node in DiskPressure,
// which evicts the agent. On a CRI-O GB300 cluster restore copies of 634 GB
// each filled the 4 TB /var/lib/containers volume of three nodes that way and
// a restore was killed. The chart keeps the data on the kubelet volume
// (agent.dataRoot); this guard catches what the chart cannot see: an
// explicit per-path override, or a node whose mounts differ.
//
// Before the agent starts anything, CheckDataFS compares the filesystem
// (st_dev) of every data directory with that of every runtime image storage
// directory present on the node. A data directory on the image filesystem
// blocks the agent, unless the image filesystem is the kubelet's too: a
// single-disk node has no other place for the data, and nothing to gain by
// refusing. A blocked agent serves /metrics, fails /health and /ready, and
// runs nothing (ServeDataFSBlocked); --allow-data-on-image-fs lets it run.
//
// st_dev names a mounted filesystem, not a disk. On btrfs every subvolume
// has its own st_dev, and on ZFS every dataset, though they share one pool's
// space: data in another subvolume or dataset of the image filesystem's pool
// passes this check while still competing for its space. The per-filesystem
// sizes (nvsnap_agent_data_fs_bytes) show such a layout (equal sizes); the
// layout check in docs/operate/INSTALL.md is the guard there.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/gorilla/mux"
	"github.com/sirupsen/logrus"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
)

// Results of the data filesystem check, the result label of
// nvsnap_agent_data_fs_check.
const (
	// DataFSOK: no data directory is on an image filesystem.
	DataFSOK = "ok"
	// DataFSShared: a data directory is on the image filesystem, which is
	// also the kubelet's (one disk for both); the agent runs.
	DataFSShared = "shared_fs"
	// DataFSOnImage: a data directory is on an image filesystem separate
	// from the kubelet's; the agent does not run.
	DataFSOnImage = "on_image_fs"
	// DataFSOnImageAllowed: as DataFSOnImage, with the escape hatch set.
	DataFSOnImageAllowed = "on_image_fs_allowed"
	// DataFSUnknown: a filesystem could not be read, so the check could not
	// clear the data directories; the agent does not run.
	DataFSUnknown = "unknown"
	// DataFSUnknownAllowed: as DataFSUnknown, with the escape hatch set.
	DataFSUnknownAllowed = "unknown_allowed"
)

// DataFSResults lists every result, so that each series exists from the
// first scrape and an alert on one does not misfire as absent.
var DataFSResults = []string{DataFSOK, DataFSShared, DataFSOnImage, DataFSOnImageAllowed, DataFSUnknown, DataFSUnknownAllowed}

// DataDir is one nvsnap data directory, as the agent sees it.
type DataDir struct {
	Name string
	Path string
}

// DataFSCheck is the input of CheckDataFS.
type DataFSCheck struct {
	// DataDirs are the data directories, by their path in the agent
	// container (the chart mounts each from the host).
	DataDirs []DataDir
	// ImageStorage are host paths that may hold runtime image storage
	// (ImageStorageCandidates). One counts only if it exists and holds
	// runtime storage (Holds): on a CRI-O node the chart's bundle hostPath
	// creates a bare /var/lib/containerd on the root disk, which is none,
	// while /var/lib/containers/storage is, whatever the chart says.
	ImageStorage []string
	// KubeletRoot is the kubelet's host root directory (/var/lib/kubelet).
	KubeletRoot string
	// HostRoot is where the host's / is mounted in the agent (/host); host
	// paths are read under it, their symlinks resolved within it.
	HostRoot string
	// Allow is --allow-data-on-image-fs.
	Allow bool
	// Stat returns the device of the filesystem holding path; nil uses
	// stat(2). Tests replace it.
	Stat func(path string) (uint64, error)
	// Statfs returns the size and the space available to an unprivileged
	// user of the filesystem holding path; nil uses statfs(2).
	Statfs func(path string) (size, avail uint64, err error)
	// Holds reports whether a directory holds runtime image storage, and
	// an error when it cannot be listed; nil uses holdsRuntimeStorage.
	Holds func(path string) (bool, error)
	// Children lists the entry names of a runtime storage root; nil reads
	// the directory. Each entry (content store, snapshotter, ...) may be a
	// filesystem of its own, and counts as image storage too.
	Children func(path string) ([]string, error)
	// Mounts lists the mounts the agent sees, from its mount table; nil
	// reads /proc/self/mountinfo. A mount anywhere under an image storage
	// root (containerd's snapshots/ inside its snapshotter directory, say)
	// is image storage too, at any depth.
	Mounts func() ([]MountDev, error)
}

// MountDev is a mount table entry: its mountpoint (as the agent sees it)
// and its device.
type MountDev struct {
	Point string
	Dev   uint64
}

// runtimeWalkDepth bounds the guard's walk of a runtime root to the
// runtime's own layout above its layers: it lists the root and each of its
// entries (containerd plugin dirs, CRI-O overlay/), and resolves, as the
// host does, and stats every entry it lists (containerd's snapshots/, a
// symlink one level down included; CRI-O's layer ids). It lists nothing
// deeper: a layer (containerd snapshots/<id>, CRI-O overlay/<id>/diff and
// its l/ alias) holds image content, whose symlinks are the image's, not
// storage. Deeper mounts are found in the mount table.
const runtimeWalkDepth = 3

// runtimeChildren lists a directory's entries; a missing directory, or a
// file, has none.
func runtimeChildren(dir string) ([]string, error) {
	ents, err := os.ReadDir(dir)
	if errors.Is(err, fs.ErrNotExist) || errors.Is(err, syscall.ENOTDIR) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	names := make([]string, 0, len(ents))
	for _, e := range ents {
		names = append(names, e.Name())
	}
	return names, nil
}

// wellKnownImageStorage are the image storage roots of containerd and
// CRI-O, checked besides the configured one.
var wellKnownImageStorage = []string{"/var/lib/containerd", "/var/lib/containers/storage"}

// ImageStorageCandidates is the configured runtime storage path and the
// well-known ones, without duplicates.
func ImageStorageCandidates(configured string) []string {
	var out []string
	seen := map[string]bool{}
	for _, p := range append([]string{configured}, wellKnownImageStorage...) {
		if c := filepath.Clean(p); p != "" && !seen[c] {
			seen[c] = true
			out = append(out, c)
		}
	}
	return out
}

// holdsRuntimeStorage reports whether dir holds a runtime's image storage:
// containerd's io.containerd.* plugin directories, or containers/storage's
// <driver>-images and <driver>-layers. A directory it cannot list is an
// error, not "no storage": the guard then cannot tell (unknown) rather
// than skip what may be the real image root.
func holdsRuntimeStorage(dir string) (bool, error) {
	ents, err := os.ReadDir(dir)
	if errors.Is(err, fs.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	for _, e := range ents {
		n := e.Name()
		if strings.HasPrefix(n, "io.containerd.") || strings.HasSuffix(n, "-images") || strings.HasSuffix(n, "-layers") {
			return true, nil
		}
	}
	return false, nil
}

// DataFSVerdict is the outcome of CheckDataFS.
type DataFSVerdict struct {
	Result string `json:"result"`
	// Ready says whether the agent may run.
	Ready  bool   `json:"ready"`
	Reason string `json:"reason"`
	// OnImage are the data directories found on an image filesystem.
	OnImage []DataDir `json:"onImage,omitempty"`
	// ImageStorage is the image storage directory they share it with.
	ImageStorage string `json:"imageStorage,omitempty"`
}

func statDev(path string) (uint64, error) {
	var st syscall.Stat_t
	if err := syscall.Stat(path, &st); err != nil {
		return 0, &fs.PathError{Op: "stat", Path: path, Err: err}
	}
	return uint64(st.Dev), nil //nolint:unconvert // Dev is not uint64 on every platform
}

// CheckDataFS compares the data directories' filesystems with the image
// storage's. See the file comment.
func CheckDataFS(c DataFSCheck) DataFSVerdict {
	stat := c.Stat
	if stat == nil {
		stat = statDev
	}
	host := func(p string) string { return hostPath(c.HostRoot, p) }
	holds := c.Holds
	if holds == nil {
		holds = holdsRuntimeStorage
	}
	children := c.Children
	if children == nil {
		children = runtimeChildren
	}

	mountsOf := c.Mounts
	if mountsOf == nil {
		mountsOf = selfMounts
	}

	imageDev := map[uint64]string{}
	seen := map[string]bool{}
	var problems []string
	mounts, merr := mountsOf()
	for _, p := range c.ImageStorage {
		if p == "" || seen[filepath.Clean(p)] {
			continue
		}
		seen[filepath.Clean(p)] = true
		dev, err := stat(host(p))
		held := false
		if err == nil {
			if held, err = holds(host(p)); err != nil {
				err = fmt.Errorf("list: %w", err)
			}
		}
		switch {
		case err == nil && !held:
			// Exists, holds no runtime storage (a bare directory).
		case err == nil:
			if _, ok := imageDev[dev]; !ok {
				imageDev[dev] = p
			}
			// Its entries too, at every depth of the runtime's own layout
			// (runtimeWalkDepth): a content store, a snapshotter, or its
			// snapshots/ mounted from another disk, or a symlink to one, is
			// image storage, whatever the root's own device. Each path is
			// resolved as the host resolves it. nvsnap-* entries of the
			// root are nvsnap's, not the runtime's.
			if merr != nil {
				problems = append(problems, fmt.Sprintf("image storage %s: mount table: %v", p, merr))
			}
			roots := []string{filepath.Clean(host(p))}
			var walk func(dir string, depth int)
			walk = func(dir string, depth int) {
				kids, kerr := children(host(dir))
				if kerr != nil && !errors.Is(kerr, fs.ErrNotExist) {
					problems = append(problems, fmt.Sprintf("image storage %s: list: %v", dir, kerr))
				}
				for _, k := range kids {
					if depth == 1 && strings.HasPrefix(k, "nvsnap-") {
						continue
					}
					kp := filepath.Join(dir, k)
					r := filepath.Clean(host(kp))
					kd, kerr := stat(r)
					switch {
					case kerr == nil:
						if _, ok := imageDev[kd]; !ok {
							imageDev[kd] = kp
						}
					case errors.Is(kerr, fs.ErrNotExist):
						continue // gone meanwhile (a snapshot removed)
					default:
						problems = append(problems, fmt.Sprintf("image storage %s: %v", kp, kerr))
						continue
					}
					// A symlink out of the root: the mounts below its
					// target are scanned too.
					if !pathWithin(r, roots[0]) && !slices.Contains(roots, r) {
						roots = append(roots, r)
					}
					if depth+1 < runtimeWalkDepth {
						walk(kp, depth+1)
					}
				}
			}
			walk(p, 1)
			// And every mount under it, at any depth (a snapshots/ two
			// levels down mounted from another disk), outside nvsnap-*.
			for i, root := range roots {
				for _, m := range mounts {
					rel, err := filepath.Rel(root, m.Point)
					if err != nil || rel == ".." || strings.HasPrefix(rel, "../") || (rel == "." && i == 0) {
						continue
					}
					if i == 0 && strings.HasPrefix(rel, "nvsnap-") {
						continue
					}
					if _, ok := imageDev[m.Dev]; !ok {
						imageDev[m.Dev] = m.Point
					}
				}
			}
		case errors.Is(err, fs.ErrNotExist):
			// Not this node's runtime.
		default:
			problems = append(problems, fmt.Sprintf("image storage %s: %v", p, err))
		}
	}
	if len(imageDev) == 0 && len(problems) == 0 {
		problems = append(problems, fmt.Sprintf("no runtime image storage found on the node (looked in %s under %s)",
			strings.Join(c.ImageStorage, ", "), c.HostRoot))
	}

	kubeletDev, kubeletErr := stat(host(c.KubeletRoot))

	var onImage, shared []DataDir
	var image string
	for _, d := range c.DataDirs {
		if d.Path == "" {
			continue
		}
		dev, err := statExisting(stat, d.Path)
		if err != nil {
			problems = append(problems, fmt.Sprintf("data directory %s (%s): %v", d.Name, d.Path, err))
			continue
		}
		img, on := imageDev[dev]
		if !on {
			continue
		}
		if kubeletErr == nil && dev == kubeletDev {
			shared = append(shared, d)
			continue
		}
		onImage = append(onImage, d)
		if image == "" {
			image = img
		}
	}

	switch {
	case len(onImage) > 0:
		v := DataFSVerdict{Result: DataFSOnImage, OnImage: onImage, ImageStorage: image}
		names := make([]string, 0, len(onImage))
		for _, d := range onImage {
			names = append(names, fmt.Sprintf("%s=%s", d.Name, d.Path))
		}
		v.Reason = fmt.Sprintf("nvsnap data %s is on the same filesystem as the container runtime's image storage %s, "+
			"a filesystem separate from the kubelet's (%s): filling it puts the node in DiskPressure. "+
			"Move the data to agent.dataRoot on the kubelet volume", strings.Join(names, ", "), image, c.KubeletRoot)
		if kubeletErr != nil {
			v.Reason += fmt.Sprintf(" (kubelet root unreadable: %v)", kubeletErr)
		}
		if c.Allow {
			v.Result, v.Ready = DataFSOnImageAllowed, true
			v.Reason += "; allowed by --allow-data-on-image-fs"
		}
		return v
	case len(problems) > 0:
		v := DataFSVerdict{Result: DataFSUnknown, Reason: "cannot tell whether nvsnap data is on the image filesystem: " + strings.Join(problems, "; ")}
		if c.Allow {
			v.Result, v.Ready = DataFSUnknownAllowed, true
			v.Reason += "; allowed by --allow-data-on-image-fs"
		}
		return v
	case len(shared) > 0:
		return DataFSVerdict{Result: DataFSShared, Ready: true, OnImage: shared,
			Reason: "nvsnap data shares the image filesystem, which is also the kubelet's: the node has one disk for both"}
	default:
		return DataFSVerdict{Result: DataFSOK, Ready: true, Reason: "no nvsnap data directory is on the image filesystem"}
	}
}

// hostPath is a host path as the agent reads it under hostRoot, its
// symlinks followed as the host would (an absolute target is the host's,
// not the agent's: /var/lib/containerd -> /mnt/nvme/containerd). A path
// that does not resolve is returned joined, for stat to report.
func hostPath(hostRoot, p string) string {
	if hostRoot == "" {
		return p
	}
	if r := resolveInRoot(hostRoot, p); r != "" {
		return r
	}
	return filepath.Join(hostRoot, p)
}

func statfsSize(path string) (size, avail uint64, err error) {
	var st syscall.Statfs_t
	if err := syscall.Statfs(path, &st); err != nil {
		return 0, 0, &fs.PathError{Op: "statfs", Path: path, Err: err}
	}
	bs := uint64(st.Bsize) //nolint:gosec // block size is positive
	return st.Blocks * bs, st.Bavail * bs, nil
}

// ReportDataFSSizes sets nvsnap_agent_data_fs_bytes for the first data
// directory's filesystem (the checkpoints, the bulk of the data), the image
// storage's and the kubelet root's, and flags, with
// nvsnap_agent_data_fs_smaller_than_image and a warning, data on a smaller
// filesystem than a separate image filesystem: moving bulk data off a large
// local NVMe onto a small boot disk trades one DiskPressure for another.
func ReportDataFSSizes(c DataFSCheck, log logrus.FieldLogger) {
	metrics.RegisterAgent()
	statfs := c.Statfs
	if statfs == nil {
		statfs = statfsSize
	}
	paths := map[string]string{"kubelet": hostPath(c.HostRoot, c.KubeletRoot)}
	for _, d := range c.DataDirs {
		if d.Path != "" {
			paths["data"] = d.Path
			break
		}
	}
	holds := c.Holds
	if holds == nil {
		holds = holdsRuntimeStorage
	}
	children := c.Children
	if children == nil {
		children = runtimeChildren
	}
	stat := c.Stat
	if stat == nil {
		stat = statDev
	}
	// The image filesystems: the first root that holds runtime storage and
	// its own entries (content store, snapshotter), each possibly a disk of
	// its own, as in CheckDataFS.
	var images []string
	for _, p := range c.ImageStorage {
		hp := hostPath(c.HostRoot, p)
		if p == "" {
			continue
		}
		if ok, _ := holds(hp); !ok {
			continue
		}
		images = append(images, hp)
		kids, _ := children(hp)
		for _, k := range kids {
			if !strings.HasPrefix(k, "nvsnap-") {
				images = append(images, filepath.Join(hp, k))
			}
		}
		break
	}
	// Reported as "image": the largest image filesystem separate from the
	// data's (the same filesystem is never smaller than itself), else the
	// root.
	dataDev, dataErr := statExisting(stat, paths["data"])
	separate := false
	var best uint64
	for _, img := range images {
		dev, err := stat(img)
		if err != nil || (dataErr == nil && paths["data"] != "" && dev == dataDev) {
			continue
		}
		if s, _, err := statfs(img); err == nil && s > best {
			best, separate, paths["image"] = s, true, img
		}
	}
	if !separate && len(images) > 0 {
		paths["image"] = images[0]
	}
	size := map[string]uint64{}
	for name, p := range paths {
		s, a, err := statfs(p)
		if err != nil {
			log.WithError(err).WithField("fs", name).Debug("data filesystem size unreadable")
			continue
		}
		size[name] = s
		metrics.DataFSBytes.WithLabelValues(name, "size").Set(float64(s))
		metrics.DataFSBytes.WithLabelValues(name, "avail").Set(float64(a))
	}
	if separate && size["data"] > 0 && size["image"] > size["data"] {
		metrics.DataFSSmallerThanImage.Set(1)
		log.WithFields(logrus.Fields{"data_dir": paths["data"], "data_fs_bytes": size["data"], "image_fs_bytes": size["image"], "image_fs": paths["image"]}).
			Warn("nvsnap data is on a smaller filesystem than the separate image filesystem: check agent.dataRoot is on the node's large local disk (docs/operate/INSTALL.md, Node data paths)")
	} else {
		metrics.DataFSSmallerThanImage.Set(0)
	}
}

// statExisting stats path, or its nearest existing parent when it does not
// exist yet: the filesystem it will be created on.
func statExisting(stat func(string) (uint64, error), path string) (uint64, error) {
	p := filepath.Clean(path)
	for {
		dev, err := stat(p)
		if err == nil || !errors.Is(err, fs.ErrNotExist) {
			return dev, err
		}
		parent := filepath.Dir(p)
		if parent == p {
			return 0, err
		}
		p = parent
	}
}

// ReportDataFS logs the verdict and sets nvsnap_agent_data_fs_check: 1 on
// its result, 0 on the others.
func ReportDataFS(v DataFSVerdict, c DataFSCheck, log logrus.FieldLogger) {
	metrics.RegisterAgent()
	for _, r := range DataFSResults {
		val := 0.0
		if r == v.Result {
			val = 1
		}
		metrics.DataFSCheck.WithLabelValues(r).Set(val)
	}
	dirs := make([]string, 0, len(c.DataDirs))
	for _, d := range c.DataDirs {
		if d.Path != "" {
			dirs = append(dirs, d.Name+"="+d.Path)
		}
	}
	entry := log.WithFields(logrus.Fields{
		"result":        v.Result,
		"data_dirs":     strings.Join(dirs, ","),
		"image_storage": strings.Join(c.ImageStorage, ","),
		"kubelet_root":  c.KubeletRoot,
	})
	switch {
	case !v.Ready:
		entry.Error("nvsnap-agent will not run: " + v.Reason)
	case v.Result == DataFSOK:
		entry.Info(v.Reason)
	default:
		entry.Warn(v.Reason)
	}
}

// readyHandler answers the readiness probe of a running agent.
func readyHandler(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]string{"status": "ready"})
}

// dataFSBlockedHandler serves a blocked agent: /metrics carries
// nvsnap_agent_data_fs_check, and everything else, /health and /ready
// included, is 503 with the verdict. /health is the readiness probe and what
// nvsnap-server's agent health check reads; liveness is a TCP check, so the
// pod stays up, not ready, instead of restarting in a loop.
func dataFSBlockedHandler(v DataFSVerdict) http.Handler {
	body, _ := json.Marshal(v)
	blocked := func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write(body)
	}
	// Routed and instrumented like the running agent (RED metrics), with
	// bounded route labels: /metrics, /health, /ready, and "/" for any
	// other path.
	r := mux.NewRouter()
	r.Use(metrics.InstrumentRoute())
	r.Handle("/metrics", metrics.Handler())
	r.HandleFunc("/health", blocked)
	r.HandleFunc("/ready", blocked)
	r.PathPrefix("/").HandlerFunc(blocked)
	return r
}

// ServeDataFSBlocked serves a blocked agent on addr until ctx ends.
func ServeDataFSBlocked(ctx context.Context, addr string, v DataFSVerdict) error {
	srv := &http.Server{Addr: addr, Handler: dataFSBlockedHandler(v), ReadHeaderTimeout: 10 * time.Second}
	errCh := make(chan error, 1)
	go func() { errCh <- srv.ListenAndServe() }()
	select {
	case err := <-errCh:
		return err
	case <-ctx.Done():
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		return srv.Shutdown(shutdownCtx)
	}
}

// DataDirs lists the data directories of a configuration: those of the
// features it enables. The staging directory is mounted but unused by the
// agent, and the bundle root is tools, not bulk data (values.yaml,
// agent.l2.hostBundleRoot), so neither is checked.
func (c Config) DataDirs() []DataDir {
	dirs := []DataDir{
		{Name: "checkpoints", Path: c.CheckpointDir},
		{Name: "cache", Path: c.RootfsCapture.CacheDir},
		{Name: "overlays", Path: c.OverlayRoot},
	}
	if c.ModelVolume.Enabled {
		root := c.ModelVolume.HostRoot
		if root == "" {
			root = defaultModelVolumeHostRoot
		}
		dirs = append(dirs, DataDir{Name: "models", Path: root})
	}
	if c.NodeModelCache.Enabled {
		dirs = append(dirs, DataDir{Name: "model-cache", Path: c.NodeModelCache.Root})
	}
	return dirs
}

// selfMounts reads the agent's mount table.
func selfMounts() ([]MountDev, error) {
	b, err := os.ReadFile("/proc/self/mountinfo")
	if err != nil {
		return nil, err
	}
	return parseMountInfo(string(b)), nil
}

// parseMountInfo reads mountinfo lines: the device (major:minor, encoded
// as stat(2) reports st_dev) and the mountpoint, octal escapes undone.
func parseMountInfo(s string) []MountDev {
	var out []MountDev
	for _, line := range strings.Split(s, "\n") {
		f := strings.Fields(line)
		if len(f) < 5 {
			continue
		}
		maj, min, ok := strings.Cut(f[2], ":")
		ma, err1 := strconv.ParseUint(maj, 10, 32)
		mi, err2 := strconv.ParseUint(min, 10, 32)
		if !ok || err1 != nil || err2 != nil {
			continue
		}
		dev := (mi & 0xff) | ((ma & 0xfff) << 8) | ((mi &^ 0xff) << 12) | ((ma &^ 0xfff) << 32)
		out = append(out, MountDev{Point: unescapeMountPath(f[4]), Dev: dev})
	}
	return out
}

// unescapeMountPath undoes mountinfo's octal escapes (\040 for a space).
func unescapeMountPath(p string) string {
	var b strings.Builder
	for i := 0; i < len(p); i++ {
		if p[i] == '\\' && i+3 < len(p) {
			if n, err := strconv.ParseUint(p[i+1:i+4], 8, 8); err == nil {
				b.WriteByte(byte(n))
				i += 3
				continue
			}
		}
		b.WriteByte(p[i])
	}
	return b.String()
}

// pathWithin reports whether p is dir or lies under it.
func pathWithin(p, dir string) bool {
	return p == dir || strings.HasPrefix(p, strings.TrimSuffix(dir, "/")+"/")
}
