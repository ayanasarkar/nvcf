// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package service_test

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend/backendtest"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/config"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/journal"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/segment"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/service"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/uploadertest"
)

const testSidePrefix = "side"

var sideExtension = service.Extension{SidePrefixes: []string{testSidePrefix}}

// writeSide publishes lines as a side file with the real writer.
func writeSide(t *testing.T, dir string, lines ...string) string {
	t.Helper()
	w, err := segment.NewSideWriter(dir, testSidePrefix)
	if err != nil {
		t.Fatal(err)
	}
	raw := make([][]byte, 0, len(lines))
	for _, line := range lines {
		raw = append(raw, []byte(line))
	}
	path, err := w.Write(raw)
	if err != nil {
		t.Fatal(err)
	}
	return path
}

// A side file is shipped and removed in the same pass as the segments, even
// as the only file of its family, while the segment the writer owns stays.
func TestALoneSideFileShipsAndIsRemoved(t *testing.T) {
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	active := filepath.Join(spool.Dir, config.DefaultSegmentPrefix+".000001.jsonl.gz")
	side := writeSide(t, spool.Dir, uploadertest.RequestEnd("side-a", 2), uploadertest.RequestEnd("side-b", 3))
	fake := backendtest.NewFake()
	fake.SetCapabilities(backend.Capabilities{
		ConcurrentDestinations: true,
		AcceptedFormats:        []backend.Format{backend.FormatGzipJSONL},
		Exports:                true,
		MaxBatchFiles:          16,
	})
	exporter := newCapture(t, fake)
	uploader := newUploader(t, spool, exporter, service.Options{Extension: sideExtension}, nil)
	if err := uploader.Pass(context.Background()); err != nil {
		t.Fatalf("Pass() error = %v", err)
	}
	if got := len(exporter.exported()); got != 3 {
		t.Errorf("exported %d records, want 3", got)
	}
	for _, path := range append(closed, side) {
		if !gone(path) {
			t.Errorf("%s kept after a confirmed export", filepath.Base(path))
		}
	}
	if gone(active) {
		t.Error("the segment the writer owns was deleted")
	}
	if err := uploader.Close(); err != nil {
		t.Fatal(err)
	}
	if state := journalStates(t, spool)[filepath.Base(side)]; state != journal.StateDone {
		t.Errorf("side file state %q, want done", state)
	}
}

// TestCrashChildRunsThePipelineWithASideFile is the crash child for a spool
// that holds a side file: it runs one pass and is killed at the point the
// parent named.
func TestCrashChildRunsThePipelineWithASideFile(t *testing.T) {
	if !uploadertest.CrashChild() {
		t.Skip("runs only as a crash child")
	}
	spool := &uploadertest.Spool{Dir: os.Getenv(envCrashSpool), Prefix: config.DefaultSegmentPrefix}
	uploader := newUploader(t, spool, dirBackend{root: os.Getenv(envCrashLanding)},
		service.Options{Point: uploadertest.CrashPoint, Extension: sideExtension}, nil)
	if err := uploader.Pass(context.Background()); err != nil {
		t.Fatalf("Pass() error = %v", err)
	}
}

// A crash at any point while a side file goes through the pipeline leaves
// it to be shipped once and removed once after the restart, as a segment
// is. The side file is the only closed file, so each crash stops it.
func TestACrashAtAnyPointWithASideFileLosesAndDoubleDeletesNothing(t *testing.T) {
	if uploadertest.CrashChild() {
		t.Skip("runs only in the parent")
	}
	for _, point := range pipelinePoints {
		t.Run(point.name, func(t *testing.T) {
			landing := t.TempDir()
			spool, _ := spoolWith(t)
			side := writeSide(t, spool.Dir, uploadertest.RequestEnd("side-a", 2))
			result := uploadertest.RunCrash(t, "TestCrashChildRunsThePipelineWithASideFile", point.name,
				envCrashSpool+"="+spool.Dir, envCrashLanding+"="+landing)
			if !result.Killed || result.Point != point.name {
				t.Fatalf("child was not killed at %s:\n%s", point.name, result.Output)
			}
			if state, ok := journalStates(t, spool)[filepath.Base(side)]; !ok || state == journal.StateDone {
				t.Fatalf("before the restart the side file's state is %q (recorded %v), want it unfinished", state, ok)
			}
			restarted := newUploader(t, spool, dirBackend{root: landing}, service.Options{Extension: sideExtension}, nil)
			for range 2 {
				if err := restarted.Pass(context.Background()); err != nil {
					t.Fatalf("Pass() after restart error = %v", err)
				}
			}
			if err := restarted.Close(); err != nil {
				t.Fatal(err)
			}
			landed := landedRequests(t, landing)
			for _, id := range []string{"side-a"} {
				switch n := landed[id]; {
				case n == 0:
					t.Errorf("request %s was lost", id)
				case n > 1 && !point.mayRepeat:
					t.Errorf("request %s landed %d times", id, n)
				}
			}
			states := journalStates(t, spool)
			if !gone(side) {
				t.Error("the side file was kept after its upload")
			}
			if state := states[filepath.Base(side)]; state != journal.StateDone {
				t.Errorf("journal state of the side file = %q, want done", state)
			}
		})
	}
}
