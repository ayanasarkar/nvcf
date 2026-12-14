// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Records that startup recovery reads: what an earlier run of the agent
// left in progress (a pod frozen for a capture, a dump that stopped a
// pod). A data root change, forward or a rollback, must never hide one,
// or a pod stays frozen or stopped. So every such record lives in
// Config.RecordDir, outside every data root, and is copied under the
// current checkpoint directory and each earlier one, the only place an
// agent rolled back to that directory reads it. Recovery reads them all.
//
// Every kind of record recovery reads is listed in recoveryRecords; a test
// (TestRecoveryRecordsOutliveARootChange) fails for any directory under
// the checkpoint directory that is not either listed here or a known
// scratch directory of a running operation.

import (
	"os"
	"path/filepath"
	"strings"

	"github.com/sirupsen/logrus"
)

// recordKind is a kind of record recovery reads: its directory under
// RecordDir, and under a checkpoint directory.
type recordKind struct{ name, legacy string }

var (
	podHoldRecords = recordKind{"pod-holds", ".pod-holds"}
	captureMarkers = recordKind{"capturing", ".capturing"}
	// restoreRecords: what the agent restored into each pod; the
	// restored-pod watch needs it to dispose of a placeholder whose
	// engine died, and the next agent retries a recorded failure's
	// disposal.
	restoreRecords = recordKind{"restored", restoreRecordsDir}
)

// recoveryRecords is every kind of record startup recovery reads.
var recoveryRecords = []recordKind{podHoldRecords, captureMarkers, restoreRecords}

// recordDirs are the directories of records of kind k: the primary first
// (under RecordDir, else under the checkpoint directory), then the copy
// under the checkpoint directory, then those under earlier ones.
func (a *Agent) recordDirs(k recordKind) []string {
	var dirs []string
	add := func(d string) {
		for _, x := range dirs {
			if filepath.Clean(x) == filepath.Clean(d) {
				return
			}
		}
		dirs = append(dirs, d)
	}
	if a.config.RecordDir != "" {
		add(filepath.Join(a.config.RecordDir, k.name))
	}
	add(filepath.Join(a.config.CheckpointDir, k.legacy))
	for _, d := range a.config.PreviousCheckpointDirs {
		add(filepath.Join(d, k.legacy))
	}
	return dirs
}

// recordPaths are the files of record name of kind k, primary first.
func (a *Agent) recordPaths(k recordKind, name string) []string {
	dirs := a.recordDirs(k)
	out := make([]string, len(dirs))
	for i, d := range dirs {
		out[i] = filepath.Join(d, name)
	}
	return out
}

// recordTempPattern names a record being written, before its rename.
const recordTempPattern = ".rec-*"

// isRecordTemp says whether name is a record being written: recovery,
// which runs beside new captures and restores, leaves it alone.
func isRecordTemp(name string) bool { return strings.HasPrefix(name, ".rec-") }

// writeRecordCopies writes b to every path and never deletes one: a copy
// it cannot rewrite keeps what it held, which still names the obligation.
// It fails only when the primary (paths[0]) cannot be written.
func writeRecordCopies(paths []string, b []byte, dirMode, mode os.FileMode) error {
	var first error
	for i, p := range paths {
		if err := writeRecordFileMode(p, b, dirMode, mode); err != nil && i == 0 {
			first = err
		}
	}
	return first
}

// writeRecordFile replaces path with b atomically: a write cut short never
// leaves an empty or partial record.
func writeRecordFile(path string, b []byte) error {
	return writeRecordFileMode(path, b, 0o755, 0o644)
}

// writeRecordFileMode is writeRecordFile with the modes of a directory it
// creates and of the file.
func writeRecordFileMode(path string, b []byte, dirMode, mode os.FileMode) error {
	if err := os.MkdirAll(filepath.Dir(path), dirMode); err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(path), recordTempPattern)
	if err != nil {
		return err
	}
	_, werr := f.Write(b)
	if cerr := f.Close(); werr == nil {
		werr = cerr
	}
	if werr == nil {
		werr = os.Chmod(f.Name(), mode)
	}
	if werr == nil {
		werr = os.Rename(f.Name(), path)
	}
	if werr != nil {
		_ = os.Remove(f.Name())
	}
	return werr
}

// RecordDirs resolves Config.RecordDir and Config.PreviousCheckpointDirs
// from the chart's settings. recordDir (NVSNAP_RECORD_DIR) is used only
// when it is an existing directory, the host mount the chart makes: a
// record written into the container's own filesystem would not outlive a
// restart, so without the mount records stay under the checkpoint
// directory. previous (NVSNAP_PREVIOUS_CHECKPOINT_DIRS) is a
// comma-separated list of the agent's read-write mounts of earlier
// checkpoint directories; one not mounted is skipped, since every record
// must be written there.
func RecordDirs(recordDir, previous string, log *logrus.Entry) (string, []string) {
	mounted := func(d string) bool {
		fi, err := os.Stat(d)
		return err == nil && fi.IsDir()
	}
	if recordDir != "" && !mounted(recordDir) {
		log.WithField("dir", recordDir).Error("recovery records: the record directory is not mounted; keeping records under the checkpoint directory")
		recordDir = ""
	}
	var prev []string
	for _, p := range strings.Split(previous, ",") {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		if !filepath.IsAbs(p) || !mounted(p) {
			log.WithField("dir", p).Error("recovery records: an earlier checkpoint directory is not mounted; an agent rolled back to it will not see new records")
			continue
		}
		prev = append(prev, filepath.Clean(p))
	}
	return recordDir, prev
}
