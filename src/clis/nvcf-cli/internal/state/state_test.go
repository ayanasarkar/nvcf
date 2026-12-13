/*
SPDX-FileCopyrightText: Copyright (c) NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

package state

import (
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"testing"
	"time"

	"nvcf-cli/internal/logging"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestStateManagerUsesRelativePathWhenHomeIsUnavailable(t *testing.T) {
	for _, key := range []string{"HOME", "USERPROFILE", "home"} {
		t.Setenv(key, "")
	}
	sm := NewStateManagerForConfig("fixture.yaml")
	require.Equal(t, ".nvcf-cli.fixture.state", sm.statePath)
	require.NotNil(t, sm.state)
	require.NotNil(t, sm.logger)
}

// newTestStateManager creates a StateManager backed by a file in a temp dir.
func newTestStateManager(t *testing.T) *StateManager {
	t.Helper()
	dir := t.TempDir()
	sm := &StateManager{
		statePath: filepath.Join(dir, "state.json"),
		state:     &State{},
		logger:    nil, // logging.NewLogger() calls os.UserHomeDir; skip for unit tests
	}
	return sm
}

func TestDefaultStateContextPersistsAcrossReload(t *testing.T) {
	original := DefaultStateManager
	t.Cleanup(func() { DefaultStateManager = original })
	DefaultStateManager = newTestStateManager(t)
	require.Same(t, DefaultStateManager, GetStateManagerForCurrentConfig())

	SetConfig("team.yaml", "team-kubeconfig", true)
	SetEndpoints("https://api.example.invalid", "https://invoke.example.invalid", "team-account")
	SetFunction("function-id", "version-id", "function-name")
	SetTask("task-id", "task-name")
	require.True(t, HasFunction())
	require.True(t, HasTask())
	require.NoError(t, Save())
	want := *GetState()
	want.LastModified = want.LastModified.UTC()

	DefaultStateManager.state = &State{}
	require.NoError(t, Load())
	assert.Equal(t, want, *GetState())
	ClearFunction()
	ClearTask()
	assert.False(t, HasFunction())
	assert.False(t, HasTask())
	assert.Empty(t, GetState().FunctionID)
	assert.Empty(t, GetState().VersionID)
	assert.Empty(t, GetState().FunctionName)
	assert.Empty(t, GetState().TaskID)
	assert.Empty(t, GetState().TaskName)
	assert.Equal(t, "team.yaml", GetState().ConfigFile)
	require.NoError(t, Save())
	DefaultStateManager.state = &State{}
	require.NoError(t, Load())
	assert.False(t, HasFunction())
	assert.False(t, HasTask())
}

func TestDefaultStateCredentialsRespectExpiryAndRevocation(t *testing.T) {
	original := DefaultStateManager
	t.Cleanup(func() { DefaultStateManager = original })
	DefaultStateManager = newTestStateManager(t)
	expires := time.Now().Add(time.Hour).UTC().Round(time.Second)
	for _, tc := range []struct {
		name  string
		exp   time.Time
		valid bool
	}{
		{name: "unexpired", exp: expires, valid: true},
		{name: "legacy without expiry", valid: true},
		{name: "expired", exp: time.Now().Add(-time.Hour).UTC()},
	} {
		t.Run(tc.name, func(t *testing.T) {
			SetTokens("fixture-admin-token", "fixture-function-key", tc.exp, tc.exp)
			assert.Equal(t, tc.valid, IsTokenValid())
			assert.Equal(t, tc.valid, IsAPIKeyValid())
		})
	}
	SetTokens("fixture-admin-token", "fixture-function-key", expires, expires)
	SetNVCTAPIKey("fixture-task-key", expires)
	SetEventLedgerAPIKey("fixture-event-key", expires)
	require.True(t, HasNVCTAPIKey())
	DefaultStateManager.SetAPIKeyBindings("function-route", "task-route", "event-route", "icms-route")
	require.NoError(t, Save())
	want := *GetState()
	want.LastModified = want.LastModified.UTC()
	DefaultStateManager.state = &State{}
	require.NoError(t, Load())
	assert.Equal(t, want, *GetState())

	ClearNVCTAPIKey()
	assert.False(t, HasNVCTAPIKey())
	assert.Empty(t, GetState().NVCTAPIKey)
	assert.Empty(t, GetState().NVCTAPIKeyBinding)
	assert.True(t, GetState().NVCTAPIKeyExpiration.IsZero())
	assert.Equal(t, "fixture-function-key", GetState().APIKey)
	assert.Equal(t, "fixture-event-key", GetState().EventLedgerAPIKey)
	ClearTokens()
	assert.False(t, IsTokenValid())
	assert.False(t, IsAPIKeyValid())
	require.NoError(t, Save())
	DefaultStateManager.state = &State{}
	require.NoError(t, Load())
	assert.Equal(t, State{LastModified: GetState().LastModified}, *GetState())
}

func TestDefaultStatePrintStatusMasksCredentials(t *testing.T) {
	original := DefaultStateManager
	t.Cleanup(func() { DefaultStateManager = original })
	DefaultStateManager = newTestStateManager(t)
	DefaultStateManager.logger = logging.NewLogger()
	SetTokens("fixture-admin-token", "fixture-function-key", time.Time{}, time.Time{})
	SetFunction("function-id", "version-id", "function-name")
	SetTask("task-id", "task-name")

	reader, writer, err := os.Pipe()
	require.NoError(t, err)
	oldStdout := os.Stdout
	t.Cleanup(func() {
		os.Stdout = oldStdout
		_ = writer.Close()
		_ = reader.Close()
	})
	os.Stdout = writer
	PrintStatus()
	os.Stdout = oldStdout
	require.NoError(t, writer.Close())
	output, err := io.ReadAll(reader)
	require.NoError(t, err)
	assert.Contains(t, string(output), "Admin Token: fixt...oken")
	assert.Contains(t, string(output), "API Key: fixt...-key")
	assert.NotContains(t, string(output), "fixture-admin-token")
	assert.NotContains(t, string(output), "fixture-function-key")
	assert.Contains(t, string(output), "Function ID: function-id")
	assert.Contains(t, string(output), "Task ID: task-id")
}

// TestState_SelfHostedAuth_RoundTrip verifies that a State containing a
// non-nil SelfHostedAuth (with token, expiry, and fingerprint) survives a
// Save+Load round-trip with all fields intact.
func TestState_SelfHostedAuth_RoundTrip(t *testing.T) {
	sm := newTestStateManager(t)

	expiry := time.Now().Add(1 * time.Hour).UTC().Round(time.Second)
	sm.state = &State{
		SelfHostedAuth: &SelfHostedAuth{
			Token:     "tok-abc123",
			ExpiresAt: expiry,
			Fingerprint: &FingerprintRef{
				IssuerURL:       "https://cp.example/",
				JWKSKid:         "key-2026",
				APIKeysEndpoint: "https://cp.example/api-keys",
			},
		},
	}

	require.NoError(t, sm.Save())

	// Load into a fresh manager pointed at the same file.
	sm2 := &StateManager{
		statePath: sm.statePath,
		state:     &State{},
	}
	require.NoError(t, sm2.Load())

	got := sm2.GetState().SelfHostedAuth
	require.NotNil(t, got)
	assert.Equal(t, "tok-abc123", got.Token)
	assert.Equal(t, expiry, got.ExpiresAt.UTC().Round(time.Second))
	require.NotNil(t, got.Fingerprint)
	assert.Equal(t, "https://cp.example/", got.Fingerprint.IssuerURL)
	assert.Equal(t, "key-2026", got.Fingerprint.JWKSKid)
	assert.Equal(t, "https://cp.example/api-keys", got.Fingerprint.APIKeysEndpoint)
}

func TestNVCTAPIKey_Methods(t *testing.T) {
	sm := newTestStateManager(t)

	assert.False(t, sm.HasNVCTAPIKey())

	exp := time.Now().Add(24 * time.Hour).UTC().Round(time.Second)
	sm.SetNVCTAPIKey("nvapi-task-key", exp)
	assert.True(t, sm.HasNVCTAPIKey())
	assert.Equal(t, "nvapi-task-key", sm.GetState().NVCTAPIKey)

	sm.ClearNVCTAPIKey()
	assert.False(t, sm.HasNVCTAPIKey())
	assert.Empty(t, sm.GetState().NVCTAPIKey)
	assert.True(t, sm.GetState().NVCTAPIKeyExpiration.IsZero())
}

func TestClearTokens_ClearsNVCTAPIKey(t *testing.T) {
	sm := newTestStateManager(t)

	exp := time.Now().Add(24 * time.Hour).UTC().Round(time.Second)
	sm.SetTokens("admin-token", "nvapi-function-key", exp, exp)
	sm.SetNVCTAPIKey("nvapi-task-key", exp)

	sm.ClearTokens()

	assert.Empty(t, sm.GetState().Token)
	assert.Empty(t, sm.GetState().APIKey)
	assert.Empty(t, sm.GetState().NVCTAPIKey, "init must clear the task API key too")
	assert.True(t, sm.GetState().NVCTAPIKeyExpiration.IsZero())
}

func TestNVCTAPIKey_RoundTrip(t *testing.T) {
	sm := newTestStateManager(t)
	exp := time.Now().Add(24 * time.Hour).UTC().Round(time.Second)
	sm.SetNVCTAPIKey("nvapi-task-key", exp)
	require.NoError(t, sm.Save())

	sm2 := &StateManager{statePath: sm.statePath, state: &State{}}
	require.NoError(t, sm2.Load())
	assert.Equal(t, "nvapi-task-key", sm2.GetState().NVCTAPIKey)
	assert.Equal(t, exp, sm2.GetState().NVCTAPIKeyExpiration.UTC().Round(time.Second))
}

// TestState_LegacyFile_NoSelfHostedAuth verifies that loading a state file
// written by an older CLI (without the selfHostedAuth field) produces
// SelfHostedAuth == nil — no panic, no parse error.
func TestState_LegacyFile_NoSelfHostedAuth(t *testing.T) {
	dir := t.TempDir()
	statePath := filepath.Join(dir, "state.json")

	// Write a minimal "old-format" state file without selfHostedAuth.
	legacy := map[string]any{
		"token":        "old-token",
		"lastModified": time.Now().UTC(),
	}
	data, err := json.MarshalIndent(legacy, "", "  ")
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(statePath, data, 0600))

	sm := &StateManager{
		statePath: statePath,
		state:     &State{},
	}
	require.NoError(t, sm.Load())

	s := sm.GetState()
	assert.Nil(t, s.SelfHostedAuth, "legacy state file should produce nil SelfHostedAuth")
	assert.Equal(t, "old-token", s.Token, "other fields should still load correctly")
}

// TestState_SelfHostedAuth_NilFingerprint verifies that SelfHostedAuth with
// a nil Fingerprint (i.e., token cached without fingerprint) also round-trips
// cleanly — omitempty on the fingerprint field means it is absent in JSON.
func TestState_SelfHostedAuth_NilFingerprint(t *testing.T) {
	sm := newTestStateManager(t)
	sm.state = &State{
		SelfHostedAuth: &SelfHostedAuth{
			Token:       "tok-no-fp",
			ExpiresAt:   time.Now().Add(30 * time.Minute).UTC().Round(time.Second),
			Fingerprint: nil,
		},
	}

	require.NoError(t, sm.Save())

	sm2 := &StateManager{
		statePath: sm.statePath,
		state:     &State{},
	}
	require.NoError(t, sm2.Load())

	got := sm2.GetState().SelfHostedAuth
	require.NotNil(t, got)
	assert.Equal(t, "tok-no-fp", got.Token)
	assert.Nil(t, got.Fingerprint)
}

// TestState_Save_CreatesDirectoryIfNeeded verifies that Save creates
// intermediate directories (mirrors the production code path for first-run).
func TestState_Save_CreatesDirectoryIfNeeded(t *testing.T) {
	dir := t.TempDir()
	nestedPath := filepath.Join(dir, "nested", "deep", "state.json")

	sm := &StateManager{
		statePath: nestedPath,
		state:     &State{Token: "tok"},
	}
	require.NoError(t, sm.Save())

	_, err := os.Stat(nestedPath)
	require.NoError(t, err, "state file should exist after Save")
}

// TestState_Load_MissingFile verifies that Load on a non-existent path
// succeeds and initialises an empty State (no error).
func TestState_Load_MissingFile(t *testing.T) {
	sm := &StateManager{
		statePath: filepath.Join(t.TempDir(), "does-not-exist.json"),
		state:     &State{},
	}
	require.NoError(t, sm.Load())
	// State is non-nil after load
	assert.NotNil(t, sm.GetState())
}

// TestNewStateManagerForConfig_StatePath verifies that NewStateManagerForConfig
// maps config names to the correct state file paths.
func TestNewStateManagerForConfig_StatePath(t *testing.T) {
	home, err := os.UserHomeDir()
	require.NoError(t, err)

	tests := []struct {
		configName   string
		wantStatPath string
	}{
		// Default cases — empty or "default" → ~/.nvcf-cli.state
		{"", filepath.Join(home, ".nvcf-cli.state")},
		{"default", filepath.Join(home, ".nvcf-cli.state")},
		// Auto-discovered default config (the regression case) → ~/.nvcf-cli.state
		{".nvcf-cli.yaml", filepath.Join(home, ".nvcf-cli.state")},
		{filepath.Join(home, ".nvcf-cli.yaml"), filepath.Join(home, ".nvcf-cli.state")},
		// Explicit named config → ~/.nvcf-cli.<name>.state
		{"dev.yaml", filepath.Join(home, ".nvcf-cli.dev.state")},
		{filepath.Join(home, "dev.yaml"), filepath.Join(home, ".nvcf-cli.dev.state")},
		// A file literally named nvcf-cli.yaml (no leading dot) is a distinct named config
		{"nvcf-cli.yaml", filepath.Join(home, ".nvcf-cli.nvcf-cli.state")},
	}

	for _, tt := range tests {
		t.Run(tt.configName, func(t *testing.T) {
			sm := NewStateManagerForConfig(tt.configName)
			assert.Equal(t, tt.wantStatPath, sm.statePath)
		})
	}
}

func TestEventLedgerAPIKey_SetAndClearTokens(t *testing.T) {
	sm := newTestStateManager(t)
	exp := time.Now().Add(24 * time.Hour).UTC().Round(time.Second)

	sm.SetEventLedgerAPIKey("nvapi-el-key", exp)
	assert.Equal(t, "nvapi-el-key", sm.GetState().EventLedgerAPIKey)
	assert.True(t, exp.Equal(sm.GetState().EventLedgerAPIKeyExpiration))

	sm.ClearTokens()
	assert.Empty(t, sm.GetState().EventLedgerAPIKey)
	assert.True(t, sm.GetState().EventLedgerAPIKeyExpiration.IsZero())
}

func TestICMSAPIKey_SetAndClear(t *testing.T) {
	sm := newTestStateManager(t)
	exp := time.Now().Add(24 * time.Hour).UTC().Round(time.Second)

	sm.SetICMSAPIKey("nvapi-icms-key", "icms-key-id", exp)
	sm.SetAPIKeyBindings("", "", "", "icms-binding")
	assert.Equal(t, "nvapi-icms-key", sm.GetState().ICMSAPIKey)
	assert.Equal(t, "icms-key-id", sm.GetState().ICMSAPIKeyID)
	assert.True(t, exp.Equal(sm.GetState().ICMSAPIKeyExpiration))
	assert.Equal(t, "icms-binding", sm.GetState().ICMSAPIKeyBinding)

	sm.ClearICMSAPIKey()
	assert.Empty(t, sm.GetState().ICMSAPIKey)
	assert.Empty(t, sm.GetState().ICMSAPIKeyID)
	assert.True(t, sm.GetState().ICMSAPIKeyExpiration.IsZero())
	assert.Empty(t, sm.GetState().ICMSAPIKeyBinding)

	sm.SetICMSAPIKey("nvapi-icms-key", "icms-key-id", exp)
	sm.SetAPIKeyBindings("", "", "", "icms-binding")
	sm.ClearTokens()
	assert.Empty(t, sm.GetState().ICMSAPIKey)
	assert.Empty(t, sm.GetState().ICMSAPIKeyID)
	assert.Empty(t, sm.GetState().ICMSAPIKeyBinding)
}

// Load must replace fields that the file no longer has, such as a key another
// command cleared, and must update the State that callers already hold.
func TestLoad_ReplacesContentsInPlace(t *testing.T) {
	sm := newTestStateManager(t)
	sm.SetTokens("admin", "function-key", time.Time{}, time.Time{})
	sm.SetAPIKeyBindings("function-binding", "", "", "")
	held := sm.GetState()

	other := &StateManager{statePath: sm.statePath, state: &State{}}
	other.SetTokens("admin-2", "", time.Time{}, time.Time{})
	require.NoError(t, other.Save())

	require.NoError(t, sm.Load())

	assert.Same(t, held, sm.GetState(), "Load must keep the State pointer callers hold")
	assert.Equal(t, "admin-2", held.Token)
	assert.Empty(t, held.APIKey, "a key absent from the file must not survive Load")
	assert.Empty(t, held.APIKeyBinding)
}

// A file that fails to parse leaves the loaded State unchanged.
func TestLoad_KeepsStateWhenFileIsInvalid(t *testing.T) {
	sm := newTestStateManager(t)
	sm.SetTokens("admin", "function-key", time.Time{}, time.Time{})
	require.NoError(t, os.WriteFile(sm.statePath, []byte("{not json"), 0o600))

	require.Error(t, sm.Load())

	assert.Equal(t, "function-key", sm.GetState().APIKey)
}

func TestPrintStatus(t *testing.T) {
	lastModified := time.Date(2025, time.January, 2, 3, 4, 5, 0, time.UTC)
	expiration := time.Date(2025, time.February, 3, 4, 5, 6, 0, time.UTC)
	tests := []struct {
		name  string
		state State
		want  []string
	}{
		{
			name:  "empty state",
			state: State{},
			want: []string{
				"Config File: (default)", "Cluster Mode: false",
				"Admin Token: (not set)", "API Key: (not set)",
				"(no function selected)", "(no task selected)",
				"Last Modified: 0001-01-01T00:00:00Z",
			},
		},
		{
			name: "populated cluster state",
			state: State{
				ConfigFile: "cli.yaml", ClusterMode: true,
				Token: "short-token", TokenExpiration: time.Time{},
				APIKey: "0123456789ABCDEFGHIJKLMN", APIKeyExpiration: expiration,
				FunctionID: "function-id", VersionID: "version-id",
				TaskID: "task-id", FunctionName: "", TaskName: "",
				LastModified: lastModified,
			},
			want: []string{
				"Config File: cli.yaml", "Cluster Mode: true", "Kubeconfig: (default)",
				"Admin Token: shor...oken (expires: (unknown))",
				"API Key: 0123456789...EFGHIJKLMN (expires: 2025-02-03 04:05:06)",
				"Function ID: function-id", "Version ID: version-id", "Name: (unknown)",
				"Task ID: task-id", "Last Modified: 2025-01-02T03:04:05Z",
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sm := newTestStateManager(t)
			sm.state = &tt.state
			sm.logger = logging.NewLogger()

			oldStdout := os.Stdout
			reader, writer, err := os.Pipe()
			require.NoError(t, err)
			os.Stdout = writer
			defer func() {
				os.Stdout = oldStdout
				_ = writer.Close()
				_ = reader.Close()
			}()

			sm.PrintStatus()
			os.Stdout = oldStdout
			require.NoError(t, writer.Close())
			captured, err := io.ReadAll(reader)
			require.NoError(t, err)
			for _, want := range tt.want {
				assert.Contains(t, string(captured), want)
			}
		})
	}
}

func TestStateSaveFilesystemFailuresRemainErrors(t *testing.T) {
	for _, mode := range []string{"marshal", "parent", "temporary path", "rename"} {
		t.Run(mode, func(t *testing.T) {
			sm := newTestStateManager(t)
			switch mode {
			case "marshal":
				sm.state.TokenExpiration = time.Date(10000, 1, 1, 0, 0, 0, 0, time.UTC)
			case "parent":
				blocker := filepath.Join(t.TempDir(), "file")
				require.NoError(t, os.WriteFile(blocker, nil, 0o600))
				sm.statePath = filepath.Join(blocker, "state")
			case "temporary path":
				require.NoError(t, os.Mkdir(sm.statePath+".tmp", 0o700))
			case "rename":
				require.NoError(t, os.Mkdir(sm.statePath, 0o700))
			}
			require.Error(t, sm.Save())
			if mode == "rename" {
				_, err := os.Stat(sm.statePath + ".tmp")
				assert.True(t, os.IsNotExist(err), "failed atomic replacement must clean up its temporary file")
			}
		})
	}
	sm := newTestStateManager(t)
	sm.SetTokens("fixture", "fixture", time.Time{}, time.Now().Add(-time.Hour))
	assert.False(t, sm.IsAPIKeyValid())
	sm.SetTokens("fixture", "fixture", time.Time{}, time.Time{})
	assert.True(t, sm.IsAPIKeyValid())
}
