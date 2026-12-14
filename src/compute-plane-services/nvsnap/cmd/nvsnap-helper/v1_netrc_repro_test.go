package main

import (
	"os"
	"path/filepath"
	"testing"
)

// The fallback seed serves no capture written before captures held the
// compile caches only: such a capture was the pod's HOME.
func TestV1Seed_LegacyCaptureNotSeeded(t *testing.T) {
	from, dir, to := t.TempDir(), t.TempDir(), filepath.Join(t.TempDir(), "c")
	if err := os.MkdirAll(filepath.Join(from, "cache"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(from, "cache", ".netrc"), []byte("machine hub login u password p"), 0o600); err != nil {
		t.Fatal(err)
	}
	man := filepath.Join(dir, "nvsnap-cachedir.json")
	if err := os.WriteFile(man, []byte(`{"files":[{"path":"cache/.netrc","size":30}]}`), 0o600); err != nil {
		t.Fatal(err)
	}
	seedCmd([]string{"--from", from, "--to", to, "--links", man, "--keep-owners", "--label", "legacy"})
	if _, err := os.Lstat(filepath.Join(to, "cache", ".netrc")); err == nil {
		t.Error("a legacy capture's .netrc was seeded")
	}
}

// No seed widens a file's mode to writable by others.
func TestV1Seed_NeverWritableByOthers(t *testing.T) {
	for _, tc := range []struct {
		keep bool
		mode os.FileMode
	}{{true, 0o600}, {false, 0o600}, {false, 0o666}} {
		keep := tc.keep
		from, to := t.TempDir(), filepath.Join(t.TempDir(), "c")
		if err := os.MkdirAll(filepath.Join(from, "cache", "torchinductor"), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(from, "cache", "torchinductor", "k.py"), []byte("k"), tc.mode); err != nil {
			t.Fatal(err)
		}
		args := []string{"--from", from, "--to", to, "--label", "modes"}
		if keep {
			args = append(args, "--keep-owners")
		}
		if err := os.Chmod(filepath.Join(from, "cache", "torchinductor", "k.py"), tc.mode); err != nil {
			t.Fatal(err)
		}
		seedCmd(args)
		fi, err := os.Stat(filepath.Join(to, "cache", "torchinductor", "k.py"))
		if err != nil || fi.Mode().Perm()&0o022 != 0 || keep && fi.Mode().Perm() != 0o600 {
			t.Errorf("keep-owners %v: seeded mode %v (source %v), %v", keep, fi.Mode(), tc.mode, err)
		}
	}
}
