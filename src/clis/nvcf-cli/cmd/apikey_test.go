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

package cmd

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"nvcf-cli/internal/apikeys"
	"nvcf-cli/internal/client"
	"nvcf-cli/internal/logging"
	"nvcf-cli/internal/state"

	"github.com/spf13/cobra"
	"github.com/spf13/viper"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestAPIKeyValidationPropagatesIssuerTransportFailures(t *testing.T) {
	for _, tc := range []struct {
		name     string
		validate func(*client.Config, string) error
	}{
		{name: "function", validate: validateAPIKey},
		{name: "task", validate: validateNVCTAPIKey},
		{name: "event ledger", validate: validateEventLedgerAPIKey},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				assert.Equal(t, http.MethodPost, r.Method)
				assert.Equal(t, "/v1/introspect", r.URL.Path)
				connection, _, err := w.(http.Hijacker).Hijack()
				if !assert.NoError(t, err) {
					return
				}
				_ = connection.Close()
			}))
			t.Cleanup(server.Close)
			t.Setenv("api_keys_service_url", server.URL)
			t.Setenv("api_keys_host", "")
			err := tc.validate(&client.Config{}, "nvapi-fixture")
			require.ErrorContains(t, err, "API key validation failed")
			assert.ErrorIs(t, err, io.EOF)
			assert.Equal(t, int32(1), calls.Load())
		})
	}
}

func TestEventLedgerAPIKeyValidationRejectsForbiddenAudience(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		assert.Equal(t, "/v1/introspect", r.URL.Path)
		w.WriteHeader(http.StatusForbidden)
	}))
	t.Cleanup(server.Close)
	t.Setenv("api_keys_service_url", server.URL)
	t.Setenv("api_keys_host", "")
	require.ErrorContains(t, validateEventLedgerAPIKey(&client.Config{}, "nvapi-fixture"), "not allowed")
	assert.Equal(t, int32(1), calls.Load())
}

func TestDeleteAllAPIKeysContinuesAfterIndividualFailure(t *testing.T) {
	var paths []string
	var mu sync.Mutex
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		paths = append(paths, r.Method+" "+r.URL.Path)
		mu.Unlock()
		if strings.HasSuffix(r.URL.Path, "/first") {
			http.Error(w, "fixture delete denied", http.StatusForbidden)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	t.Cleanup(server.Close)
	c := apikeys.NewClient(&apikeys.Config{ServiceURL: server.URL, JWTToken: "fixture-admin-token"})
	deleted := deleteAllKeys(context.Background(), c, []apikeys.APIKey{{ID: "first"}, {ID: "second"}}, "fixture")
	assert.Equal(t, map[string]bool{"second": true}, deleted)
	mu.Lock()
	actual := append([]string(nil), paths...)
	mu.Unlock()
	assert.Equal(t, []string{"DELETE /v1/keys/first", "DELETE /v1/keys/second"}, actual)
}

func TestGeneratedScopedKeysSurviveStatePersistenceProblems(t *testing.T) {
	for _, service := range []string{"task", "event-ledger"} {
		for _, mode := range []string{"corrupt existing state", "blocked save"} {
			t.Run(service+"/"+mode, func(t *testing.T) {
				var calls atomic.Int32
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					calls.Add(1)
					assert.Equal(t, http.MethodPost, r.Method)
					assert.Equal(t, "/v1/keys", r.URL.Path)
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(http.StatusCreated)
					_, _ = io.WriteString(w, `{"value":"nvapi-fixture-generated"}`)
				}))
				t.Cleanup(server.Close)
				isolateViperConfig(t)
				configureAdminTest(t, "http://control.example.invalid")
				resetApikeyFlags(t)
				oldJSON := jsonOutput
				jsonOutput = false
				t.Cleanup(func() { jsonOutput = oldJSON })
				t.Setenv("api_keys_service_url", server.URL)
				t.Setenv("api_keys_host", "")
				t.Setenv("API_KEYS_OWNER_ID", "fixture-owner")
				apikeyFor, apikeyExpiresIn, apikeyValidate, apikeyScopes = service, "1h", false, nil
				require.NoError(t, SaveStateForCurrentCommand())
				files, err := filepath.Glob(filepath.Join(os.Getenv("HOME"), ".nvcf-cli*.state"))
				require.NoError(t, err)
				require.Len(t, files, 1)
				if mode == "blocked save" {
					require.NoError(t, os.Mkdir(files[0]+".tmp", 0o700))
				} else {
					require.NoError(t, os.WriteFile(files[0], []byte("{"), 0o600))
				}
				var runErr error
				output := captureStdout(t, func() { runErr = runAPIKeyGenerate(nil, nil) })
				require.NoError(t, runErr)
				assert.Contains(t, output, "nvapi-fixture-generated")
				if service == "task" {
					assert.Equal(t, "nvapi-fixture-generated", GetCurrentState().NVCTAPIKey)
				} else {
					assert.Equal(t, "nvapi-fixture-generated", GetCurrentState().EventLedgerAPIKey)
				}
				assert.Equal(t, int32(1), calls.Load())
			})
		}
	}
}

// --- parseExtendedDuration ---------------------------------------------------

func TestParseExtendedDuration(t *testing.T) {
	cases := []struct {
		input   string
		want    time.Duration
		wantErr bool
	}{
		{"24h", 24 * time.Hour, false},
		{"90m", 90 * time.Minute, false},
		{"7d", 7 * 24 * time.Hour, false},
		{"2w", 14 * 24 * time.Hour, false},
		{"1d", 24 * time.Hour, false},
		{"", 0, true},
		{"5x", 0, true},
		{"d", 0, true},
		{"w", 0, true},
	}
	for _, tc := range cases {
		t.Run(tc.input, func(t *testing.T) {
			got, err := parseExtendedDuration(tc.input)
			if tc.wantErr {
				require.Error(t, err)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tc.want, got)
		})
	}
}

func TestParseExtendedDurationInvalidDayAndWeekNumbers(t *testing.T) {
	cases := []struct {
		input       string
		wantContext string
	}{
		{input: "xd", wantContext: "invalid number of days"},
		{input: "xw", wantContext: "invalid number of weeks"},
	}

	for _, tc := range cases {
		t.Run(tc.input, func(t *testing.T) {
			_, err := parseExtendedDuration(tc.input)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.wantContext)
		})
	}
}

// --- runAPIKeyGenerate flag validation ----------------------------------------

// resetApikeyFlags resets the package-level flag vars to their defaults so
// tests do not bleed into one another.
func resetApikeyFlags(t *testing.T) {
	t.Helper()
	t.Cleanup(func() {
		apikeyFor = ""
		apikeyValidate = false
		apikeyScopes = nil
		apikeyExpiresIn = "24h"
		apikeyDescription = "Generated by nvcf-cli"
		// A generated Event Ledger key would otherwise leak through the saved
		// state into later tests that resolve their own API key.
		GetStateManagerForCurrentCommand().SetEventLedgerAPIKey("", time.Time{})
		GetStateManagerForCurrentCommand().ClearICMSAPIKey()
		_ = SaveStateForCurrentCommand()
	})
}

// fakeAPIKeysServer returns a test server that handles both key generation
// (/v1/keys) and introspection (/v1/introspect). It records which issuer
// services and introspect audiences were used so callers can assert on them.
func fakeAPIKeysServer(t *testing.T) (srv *httptest.Server, issuers *[]string, audiences *[]string) {
	srv, issuers, audiences, _ = fakeAPIKeysServerWithKeyIssuerIDs(t)
	return srv, issuers, audiences
}

// fakeAPIKeysServerWithKeyIssuerIDs is fakeAPIKeysServer plus the
// Key-Issuer-Id header captured on each /v1/keys generation call, so tests
// can assert on the audience/ServiceID actually sent to mint a key.
func fakeAPIKeysServerWithKeyIssuerIDs(t *testing.T) (srv *httptest.Server, issuers *[]string, audiences *[]string, keyIssuerIDs *[]string) {
	t.Helper()
	var capturedIssuers []string
	var capturedAudiences []string
	var capturedKeyIssuerIDs []string
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		switch r.URL.Path {
		case "/v1/keys":
			issuer := r.Header.Get("Key-Issuer-Service")
			capturedIssuers = append(capturedIssuers, issuer)
			capturedKeyIssuerIDs = append(capturedKeyIssuerIDs, r.Header.Get("Key-Issuer-Id"))
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusCreated)
			_, _ = w.Write([]byte(`{"value":"nvapi-fake-key"}`))
		case "/v1/introspect":
			var payload map[string]string
			_ = json.Unmarshal(body, &payload)
			capturedAudiences = append(capturedAudiences, payload["audience_service_id"])
			w.WriteHeader(http.StatusOK)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)
	return srv, &capturedIssuers, &capturedAudiences, &capturedKeyIssuerIDs
}

// configureApikeyTest points the API keys config at srv and installs a fake
// token so client.LoadConfig succeeds. Resets viper on cleanup.
func configureApikeyTest(t *testing.T, srvURL string) {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)

	viper.Reset()
	viper.Set("token", "test-token")
	viper.Set("base_http_url", "http://localhost:9999")
	viper.Set("base_grpc_url", "localhost:50051")
	t.Cleanup(func() { viper.Reset() })

	t.Setenv("api_keys_service_url", srvURL)
	t.Setenv("API_KEYS_SERVICE_ID", "nvcf-test-service-id")
	t.Setenv("api_keys_nvct_service_id", "nvct-test-service-id")
	t.Setenv("api_keys_event_ledger_service_id", "event-ledger-test-service-id")
	t.Setenv("api_keys_icms_service_id", "icms-test-service-id")
	t.Setenv("API_KEYS_ISSUER_SERVICE", "nvcf-api")
	t.Setenv("api_keys_nvct_issuer_service", "nvct-api")
}

func TestApikeyGenerate_ScopesRequiresFor(t *testing.T) {
	resetApikeyFlags(t)
	srv, _, _ := fakeAPIKeysServer(t)
	configureApikeyTest(t, srv.URL)

	apikeyFor = ""
	apikeyScopes = []string{"invoke_function"}
	apikeyExpiresIn = "1h"

	err := runAPIKeyGenerate(nil, nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "--scopes requires --for")
}

func TestApikeyGenerate_UnknownForValue(t *testing.T) {
	resetApikeyFlags(t)
	srv, _, _ := fakeAPIKeysServer(t)
	configureApikeyTest(t, srv.URL)

	apikeyFor = "bogus"
	apikeyExpiresIn = "1h"

	err := runAPIKeyGenerate(nil, nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "bogus")
}

func TestApikeyGenerate_FunctionOnly(t *testing.T) {
	resetApikeyFlags(t)
	srv, issuers, _ := fakeAPIKeysServer(t)
	configureApikeyTest(t, srv.URL)

	apikeyFor = "function"
	apikeyExpiresIn = "1h"

	require.NoError(t, runAPIKeyGenerate(nil, nil))

	require.Len(t, *issuers, 1, "expected exactly one key generation call")
	assert.Equal(t, "nvcf-api", (*issuers)[0], "function key should use NVCF issuer")
}

func TestApikeyGenerate_TaskOnly(t *testing.T) {
	resetApikeyFlags(t)
	srv, issuers, _ := fakeAPIKeysServer(t)
	configureApikeyTest(t, srv.URL)

	apikeyFor = "task"
	apikeyExpiresIn = "1h"

	require.NoError(t, runAPIKeyGenerate(nil, nil))

	require.Len(t, *issuers, 1, "expected exactly one key generation call")
	assert.Equal(t, "nvct-api", (*issuers)[0], "task key should use NVCT issuer")
}

func TestApikeyGenerate_EventLedgerOnly(t *testing.T) {
	resetApikeyFlags(t)
	srv, issuers, _ := fakeAPIKeysServer(t)
	configureApikeyTest(t, srv.URL)

	apikeyFor = "event-ledger"
	apikeyExpiresIn = "1h"

	out := captureGenerateJSON(t)

	require.Len(t, *issuers, 1, "expected exactly one key generation call")
	assert.Equal(t, "nvcf-api", (*issuers)[0], "Event Ledger key should use the NVCF issuer")
	keys := out["keys"].([]interface{})
	require.Len(t, keys, 1)
	entry := keys[0].(map[string]interface{})
	assert.Equal(t, "event-ledger", entry["service"])
	assert.Equal(t, []interface{}{"fnds:getEvents"}, entry["scopes"])
	assert.NotEmpty(t, GetCurrentState().EventLedgerAPIKey)
}

// The Event Ledger key must be minted against Event Ledger's own audience,
// not the general NVCF function-key audience, or the real service rejects
// it with 403.
func TestApikeyGenerate_EventLedgerUsesEventLedgerAudience(t *testing.T) {
	resetApikeyFlags(t)
	srv, _, _, keyIssuerIDs := fakeAPIKeysServerWithKeyIssuerIDs(t)
	configureApikeyTest(t, srv.URL)

	apikeyFor = "event-ledger"
	apikeyExpiresIn = "1h"

	require.NoError(t, runAPIKeyGenerate(nil, nil))

	require.Len(t, *keyIssuerIDs, 1, "expected exactly one key generation call")
	assert.Equal(t, "event-ledger-test-service-id", (*keyIssuerIDs)[0],
		"Event Ledger key must be minted with the Event Ledger service ID, not the NVCF function-key ID")
}

func TestApikeyGenerate_BothKeys(t *testing.T) {
	resetApikeyFlags(t)
	srv, issuers, _ := fakeAPIKeysServer(t)
	configureApikeyTest(t, srv.URL)

	apikeyFor = ""
	apikeyExpiresIn = "1h"

	require.NoError(t, runAPIKeyGenerate(nil, nil))

	require.Len(t, *issuers, 3, "expected three key generation calls (function + task + event-ledger)")
	assert.Contains(t, *issuers, "nvcf-api", "should generate function key via NVCF issuer")
	assert.Contains(t, *issuers, "nvct-api", "should generate task key via NVCT issuer")
}

func TestApikeyGenerate_IssuerErrors(t *testing.T) {
	cases := []struct {
		name          string
		service       string
		issuer        string
		wrapper       string
	}{
		{name: "function", service: "function", issuer: "nvcf-api", wrapper: "failed to generate function API key"},
		{name: "task", service: "task", issuer: "nvct-api", wrapper: "failed to generate task API key"},
		{name: "event ledger", service: "event-ledger", issuer: "nvcf-api", wrapper: "failed to generate Event Ledger API key"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			resetApikeyFlags(t)
			var issuers []string
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method == http.MethodPost && r.URL.Path == "/v1/keys" {
					issuers = append(issuers, r.Header.Get("Key-Issuer-Service"))
					w.WriteHeader(http.StatusInternalServerError)
					return
				}
				w.WriteHeader(http.StatusNotFound)
			}))
			t.Cleanup(srv.Close)
			configureApikeyTest(t, srv.URL)

			apikeyFor = tc.service
			apikeyExpiresIn = "1h"

			err := runAPIKeyGenerate(nil, nil)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.wrapper)
			require.Len(t, issuers, 1, "expected exactly one key generation request")
			assert.Equal(t, tc.issuer, issuers[0])
		})
	}
}

// --- list / delete / clear-all cover NVCT task keys (NVBug 6417533) -----------

type apiKeysRecorder struct {
	listIssuers    []string
	listServiceIDs []string
	deleteIssuers  []string
	deletedIDs     []string
}

func sliceContains(s []string, v string) bool {
	for _, item := range s {
		if item == v {
			return true
		}
	}
	return false
}

// fakeAPIKeysListServer serves GET /v1/keys and DELETE /v1/keys/{id}, routed
// by Key-Issuer-Id.
func fakeAPIKeysListServer(t *testing.T, functionKeys, taskKeys, eventLedgerKeys []string) (*httptest.Server, *apiKeysRecorder) {
	t.Helper()
	return fakeAPIKeysListServerWithICMS(t, functionKeys, taskKeys, eventLedgerKeys, nil)
}

// fakeAPIKeysListServerWithICMS is fakeAPIKeysListServer with keys under the
// ICMS issuer as well.
func fakeAPIKeysListServerWithICMS(t *testing.T, functionKeys, taskKeys, eventLedgerKeys, icmsKeys []string) (*httptest.Server, *apiKeysRecorder) {
	t.Helper()
	rec := &apiKeysRecorder{}
	keysByServiceID := map[string][]string{
		"nvcf-test-service-id":         functionKeys,
		"nvct-test-service-id":         taskKeys,
		"event-ledger-test-service-id": eventLedgerKeys,
		"icms-test-service-id":         icmsKeys,
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		issuer := r.Header.Get("Key-Issuer-Service")
		serviceID := r.Header.Get("Key-Issuer-Id")
		switch {
		case r.URL.Path == "/v1/keys" && r.Method == http.MethodGet:
			rec.listIssuers = append(rec.listIssuers, issuer)
			rec.listServiceIDs = append(rec.listServiceIDs, serviceID)
			ids := keysByServiceID[serviceID]
			keys := make([]map[string]any, 0, len(ids))
			for _, id := range ids {
				keys = append(keys, map[string]any{"id": id, "description": issuer, "status": "active"})
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_ = json.NewEncoder(w).Encode(map[string]any{"keys": keys})
		case strings.HasPrefix(r.URL.Path, "/v1/keys/") && r.Method == http.MethodDelete:
			id := strings.TrimPrefix(r.URL.Path, "/v1/keys/")
			owned := sliceContains(keysByServiceID[serviceID], id)
			if !owned {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			rec.deleteIssuers = append(rec.deleteIssuers, issuer)
			rec.deletedIDs = append(rec.deletedIDs, id)
			w.WriteHeader(http.StatusNoContent)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)
	return srv, rec
}

func TestApikeyList_CoversFunctionAndTaskKeys(t *testing.T) {
	srv, rec := fakeAPIKeysListServer(t, []string{"fn-1"}, []string{"task-1"}, nil)
	configureApikeyTest(t, srv.URL)

	require.NoError(t, runListAPIKeys(nil, nil))

	assert.Contains(t, rec.listIssuers, "nvcf-api", "list should query the function issuer")
	assert.Contains(t, rec.listIssuers, "nvct-api", "list should query the task issuer")
}

// A list that only switches on Key-Issuer-Service would merge Event Ledger
// keys into function keys instead of listing them separately.
func TestApikeyList_CoversEventLedgerKeys(t *testing.T) {
	srv, rec := fakeAPIKeysListServer(t, []string{"fn-1"}, nil, []string{"el-1"})
	configureApikeyTest(t, srv.URL)

	out := captureListJSON(t)

	assert.Contains(t, rec.listServiceIDs, "event-ledger-test-service-id", "list should query the Event Ledger ServiceID")
	keys := out["keys"].([]interface{})
	var services []string
	for _, k := range keys {
		entry := k.(map[string]interface{})
		services = append(services, entry["service"].(string))
		if entry["id"] == "el-1" {
			assert.Equal(t, "event-ledger", entry["service"], "the Event Ledger key must be labeled event-ledger, not function")
		}
	}
	assert.Contains(t, services, "event-ledger")
}

func TestApikeyRevoke_TriesEachIssuer(t *testing.T) {
	for _, tc := range []struct {
		name     string
		service  string
		attempts []string
	}{
		{"function", "nvcf-test-service-id", []string{"nvcf-test-service-id"}},
		{"task", "nvct-test-service-id", []string{"nvcf-test-service-id", "nvct-test-service-id"}},
		{"event-ledger", "event-ledger-test-service-id", []string{"nvcf-test-service-id", "nvct-test-service-id", "event-ledger-test-service-id"}},
		{"icms", "icms-test-service-id", []string{"nvcf-test-service-id", "nvct-test-service-id", "event-ledger-test-service-id", "icms-test-service-id"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var attempts []string
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				assert.Equal(t, http.MethodDelete, r.Method)
				assert.Equal(t, "/v1/keys/test-key", r.URL.Path)
				service := r.Header.Get("Key-Issuer-Id")
				attempts = append(attempts, service)
				if service != tc.service {
					w.WriteHeader(http.StatusNotFound)
					return
				}
				w.WriteHeader(http.StatusNoContent)
			}))
			t.Cleanup(srv.Close)
			configureApikeyTest(t, srv.URL)
			deleteForce = true
			jsonOutput = true
			logging.SetJSONOutput(true)
			t.Cleanup(func() {
				deleteForce, jsonOutput = false, false
				logging.SetJSONOutput(false)
			})
			stdout := captureStdout(t, func() {
				require.NoError(t, runRevokeAPIKey(nil, []string{"test-key"}))
			})
			assert.JSONEq(t, `{"status":"revoked","keyId":"test-key"}`, stdout)
			assert.Equal(t, tc.attempts, attempts)
		})
	}
}

func TestApikeyRevoke_StopsOnNon404(t *testing.T) {
	for _, status := range []int{http.StatusUnauthorized, http.StatusForbidden, http.StatusInternalServerError} {
		for stopAt := 1; stopAt <= 4; stopAt++ {
			t.Run(fmt.Sprintf("status=%d/issuer=%d", status, stopAt), func(t *testing.T) {
				var attempts int
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					attempts++
					if attempts < stopAt {
						w.WriteHeader(http.StatusNotFound)
						return
					}
					w.WriteHeader(status)
				}))
				t.Cleanup(srv.Close)
				configureApikeyTest(t, srv.URL)
				deleteForce = true
				t.Cleanup(func() { deleteForce = false })
				err := runRevokeAPIKey(nil, []string{"test-key"})
				require.ErrorContains(t, err, fmt.Sprintf("API error %d", status))
				assert.Equal(t, stopAt, attempts)
			})
		}
	}
}

func TestApikeyRevoke_NotFoundUnderAllIssuers(t *testing.T) {
	srv, _ := fakeAPIKeysListServer(t, nil, nil, nil)
	configureApikeyTest(t, srv.URL)
	deleteForce = true
	t.Cleanup(func() { deleteForce = false })
	err := runRevokeAPIKey(nil, []string{"missing"})
	require.Error(t, err)
	assert.True(t, errors.Is(err, apikeys.ErrKeyNotFound))
	assert.Contains(t, err.Error(), "function, task, event-ledger or icms")
}

func TestApikeyList_EmptyJSONIsArray(t *testing.T) {
	srv, _ := fakeAPIKeysListServer(t, nil, nil, nil)
	configureApikeyTest(t, srv.URL)
	out := captureListJSON(t)
	keys, ok := out["keys"].([]interface{})
	require.True(t, ok, "empty keys must be an array, not null")
	assert.Empty(t, keys)
}

func TestApikeyClearAll_DeletesFunctionAndTaskKeys(t *testing.T) {
	srv, rec := fakeAPIKeysListServer(t, []string{"fn-1"}, []string{"task-1", "task-2"}, nil)
	configureApikeyTest(t, srv.URL)

	clearForce = true
	t.Cleanup(func() { clearForce = false })

	require.NoError(t, runClearAllAPIKeys(nil, nil))

	assert.Contains(t, rec.deleteIssuers, "nvcf-api", "clear-all should delete via the function issuer")
	assert.Contains(t, rec.deleteIssuers, "nvct-api", "clear-all should delete via the task issuer")
	assert.ElementsMatch(t, []string{"fn-1", "task-1", "task-2"}, rec.deletedIDs)
}

func TestApikeyClearAll_DeletesEventLedgerKeys(t *testing.T) {
	srv, rec := fakeAPIKeysListServer(t, nil, nil, []string{"el-1"})
	configureApikeyTest(t, srv.URL)

	clearForce = true
	t.Cleanup(func() { clearForce = false })

	require.NoError(t, runClearAllAPIKeys(nil, nil))

	assert.Contains(t, rec.listServiceIDs, "event-ledger-test-service-id", "clear-all should list the Event Ledger key")
	assert.Equal(t, []string{"el-1"}, rec.deletedIDs)
}

func TestApikeyDelete_FallsBackToTaskIssuer(t *testing.T) {
	// The id belongs to the task issuer only, so delete must fall back to it
	// after the function-issuer attempt 404s.
	srv, rec := fakeAPIKeysListServer(t, nil, []string{"task-1"}, nil)
	configureApikeyTest(t, srv.URL)

	deleteForce = true
	t.Cleanup(func() { deleteForce = false })

	require.NoError(t, runDeleteAPIKey(nil, []string{"task-1"}))

	assert.Equal(t, []string{"task-1"}, rec.deletedIDs, "task key should be deleted via the task issuer")
	assert.Equal(t, []string{"nvct-api"}, rec.deleteIssuers)
}

func TestApikeyDelete_FallsBackToEventLedgerIssuer(t *testing.T) {
	// The id belongs to the Event Ledger key only, so delete must fall back to
	// it after both the function- and task-issuer attempts 404.
	srv, rec := fakeAPIKeysListServer(t, nil, nil, []string{"el-1"})
	configureApikeyTest(t, srv.URL)

	deleteForce = true
	t.Cleanup(func() { deleteForce = false })

	require.NoError(t, runDeleteAPIKey(nil, []string{"el-1"}))

	assert.Equal(t, []string{"el-1"}, rec.deletedIDs, "event-ledger key should be deleted via the Event Ledger issuer")
}

// A non-404 error from the function issuer (e.g. 5xx/auth) must surface directly
// and must NOT trigger a spurious delete against the task issuer.
func TestApikeyDelete_DoesNotFallBackOnNon404(t *testing.T) {
	var deleteIssuers []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodDelete && strings.HasPrefix(r.URL.Path, "/v1/keys/") {
			deleteIssuers = append(deleteIssuers, r.Header.Get("Key-Issuer-Service"))
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	t.Cleanup(srv.Close)
	configureApikeyTest(t, srv.URL)

	deleteForce = true
	t.Cleanup(func() { deleteForce = false })

	err := runDeleteAPIKey(nil, []string{"some-id"})
	require.Error(t, err)
	assert.Equal(t, []string{"nvcf-api"}, deleteIssuers, "must not attempt the task issuer on a non-404 error")
}

// --- validateAPIKey / validateNVCTAPIKey audience routing ---------------------

// These tests confirm that the validate functions send the correct
// audience_service_id to /v1/introspect. The original bug was that both paths
// used the NVCF service ID, causing NVCT key validation to always fail.

func TestValidateAPIKey_UsesNVCFAudience(t *testing.T) {
	var capturedAudience string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var payload map[string]string
		_ = json.Unmarshal(body, &payload)
		capturedAudience = payload["audience_service_id"]
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	t.Setenv("api_keys_service_url", srv.URL)
	t.Setenv("API_KEYS_SERVICE_ID", "nvcf-test-service-id")

	err := validateAPIKey(&client.Config{Token: "fake-token"}, "nvapi-fake-function-key")
	require.NoError(t, err)
	assert.Equal(t, "nvcf-test-service-id", capturedAudience)
}

func TestValidateNVCTAPIKey_UsesNVCTAudience(t *testing.T) {
	var capturedAudience string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var payload map[string]string
		_ = json.Unmarshal(body, &payload)
		capturedAudience = payload["audience_service_id"]
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	t.Setenv("api_keys_service_url", srv.URL)
	t.Setenv("api_keys_nvct_service_id", "nvct-test-service-id")

	err := validateNVCTAPIKey(&client.Config{Token: "fake-token"}, "nvapi-fake-task-key")
	require.NoError(t, err)
	assert.Equal(t, "nvct-test-service-id", capturedAudience)
}

func TestValidateAPIKey_AudienceMismatchReturnsError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusForbidden)
	}))
	defer srv.Close()

	t.Setenv("api_keys_service_url", srv.URL)

	err := validateAPIKey(&client.Config{Token: "fake-token"}, "nvapi-wrong-audience-key")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not allowed")
}

func TestValidateNVCTAPIKey_AudienceMismatchReturnsError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusForbidden)
	}))
	defer srv.Close()

	t.Setenv("api_keys_service_url", srv.URL)

	err := validateNVCTAPIKey(&client.Config{Token: "fake-token"}, "nvapi-wrong-audience-key")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not allowed")
}

func TestApikeyGenerate_ValidateTaskKeyUsesNVCTAudience(t *testing.T) {
	resetApikeyFlags(t)
	srv, _, audiences := fakeAPIKeysServer(t)
	configureApikeyTest(t, srv.URL)

	apikeyFor = "task"
	apikeyValidate = true
	apikeyExpiresIn = "1h"

	require.NoError(t, runAPIKeyGenerate(nil, nil))

	require.Len(t, *audiences, 1, "expected one introspect call")
	assert.Equal(t, "nvct-test-service-id", (*audiences)[0],
		"task key validation must use NVCT audience, not NVCF")
}

func TestApikeyGenerate_ValidateFunctionKeyUsesNVCFAudience(t *testing.T) {
	resetApikeyFlags(t)
	srv, _, audiences := fakeAPIKeysServer(t)
	configureApikeyTest(t, srv.URL)

	apikeyFor = "function"
	apikeyValidate = true
	apikeyExpiresIn = "1h"

	require.NoError(t, runAPIKeyGenerate(nil, nil))

	require.Len(t, *audiences, 1, "expected one introspect call")
	assert.Equal(t, "nvcf-test-service-id", (*audiences)[0],
		"function key validation must use NVCF audience")
}

// The Event Ledger key must be validated against Event Ledger's own audience,
// not the general NVCF function-key audience, or the real service rejects
// the introspect call with "audience_service_id invalid" even though the key
// works.
func TestApikeyGenerate_ValidateEventLedgerKeyUsesEventLedgerAudience(t *testing.T) {
	resetApikeyFlags(t)
	srv, _, audiences := fakeAPIKeysServer(t)
	configureApikeyTest(t, srv.URL)

	apikeyFor = "event-ledger"
	apikeyValidate = true
	apikeyExpiresIn = "1h"

	require.NoError(t, runAPIKeyGenerate(nil, nil))

	require.Len(t, *audiences, 1, "expected one introspect call")
	assert.Equal(t, "event-ledger-test-service-id", (*audiences)[0],
		"Event Ledger key validation must use the Event Ledger audience, not NVCF")
}

func TestApikeyGenerate_ValidateBothKeysUsesCorrectAudiences(t *testing.T) {
	resetApikeyFlags(t)
	srv, _, audiences := fakeAPIKeysServer(t)
	configureApikeyTest(t, srv.URL)

	apikeyFor = ""
	apikeyValidate = true
	apikeyExpiresIn = "1h"

	require.NoError(t, runAPIKeyGenerate(nil, nil))

	require.Len(t, *audiences, 3, "expected three introspect calls (function + task + event-ledger)")
	assert.Contains(t, *audiences, "nvcf-test-service-id", "function key must use NVCF audience")
	assert.Contains(t, *audiences, "nvct-test-service-id", "task key must use NVCT audience")
	assert.Contains(t, *audiences, "event-ledger-test-service-id", "event-ledger key must use the Event Ledger audience")
}

func TestApikeyGenerate_FunctionKeyPersistedWhenTaskKeyFails(t *testing.T) {
	// Generating both keys: the function mint succeeds but the task mint fails.
	// The function key must already be persisted to state so it is not lost.
	resetApikeyFlags(t)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/keys" {
			// The task key is minted with the NVCT issuer; fail only that one.
			if r.Header.Get("Key-Issuer-Service") == "nvct-api" {
				w.WriteHeader(http.StatusInternalServerError)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusCreated)
			_, _ = w.Write([]byte(`{"value":"nvapi-fn-key"}`))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	configureApikeyTest(t, srv.URL)

	// Re-root state at the temp HOME so the save targets a temp file we can read
	// instead of the developer's real ~/.nvcf-cli.state.
	home := os.Getenv("HOME")
	origStateManager := state.DefaultStateManager
	state.DefaultStateManager = state.NewStateManager()
	t.Cleanup(func() { state.DefaultStateManager = origStateManager })

	apikeyFor = ""
	apikeyExpiresIn = "1h"

	err := runAPIKeyGenerate(nil, nil)
	require.Error(t, err, "operation must fail when the task key cannot be minted")
	assert.Contains(t, err.Error(), "task")

	raw, readErr := os.ReadFile(filepath.Join(home, ".nvcf-cli.state"))
	require.NoError(t, readErr, "state file must exist after the function key is minted")
	var saved struct {
		APIKey     string `json:"apiKey"`
		NVCTAPIKey string `json:"nvctApiKey"`
	}
	require.NoError(t, json.Unmarshal(raw, &saved))
	assert.Equal(t, "nvapi-fn-key", saved.APIKey, "function key must be persisted before the task failure")
	assert.Empty(t, saved.NVCTAPIKey, "task key must not be persisted")
}

func TestApikeyGenerate_ValidateRecordsPerKeyResults(t *testing.T) {
	// function key validation fails (403), task key validation passes (200).
	// Each key in the output must carry its own validated/validationError.
	resetApikeyFlags(t)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		switch r.URL.Path {
		case "/v1/keys":
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusCreated)
			_, _ = w.Write([]byte(`{"value":"nvapi-fake-key"}`))
		case "/v1/introspect":
			var payload map[string]string
			_ = json.Unmarshal(body, &payload)
			if payload["audience_service_id"] == "nvcf-test-service-id" {
				w.WriteHeader(http.StatusForbidden)
			} else {
				w.WriteHeader(http.StatusOK)
			}
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	configureApikeyTest(t, srv.URL)
	apikeyFor = ""
	apikeyValidate = true
	apikeyExpiresIn = "1h"

	out := captureGenerateJSON(t)

	keys, ok := out["keys"].([]interface{})
	require.True(t, ok, "output must contain a keys list")
	require.Len(t, keys, 3, "function, task and event-ledger keys must be present")

	byService := map[string]map[string]interface{}{}
	for _, k := range keys {
		entry := k.(map[string]interface{})
		byService[entry["service"].(string)] = entry
	}

	fn := byService["function"]
	require.NotNil(t, fn, "function key must be present")
	assert.Equal(t, false, fn["validated"], "function key validation must fail")
	assert.NotEmpty(t, fn["validationError"], "failed key must carry a validationError")

	task := byService["task"]
	require.NotNil(t, task, "task key must be present")
	assert.Equal(t, true, task["validated"], "task key validation must pass")
}

func TestApikeyGenerate_OutputIncludesPerKeyScopes(t *testing.T) {
	// Without --scopes, each key reports its service default scopes.
	resetApikeyFlags(t)
	srv, _, _ := fakeAPIKeysServer(t)
	configureApikeyTest(t, srv.URL)

	apikeyFor = ""
	apikeyExpiresIn = "1h"

	out := captureGenerateJSON(t)

	keys, ok := out["keys"].([]interface{})
	require.True(t, ok, "output must contain a keys list")
	require.Len(t, keys, 3)

	byService := map[string][]string{}
	for _, k := range keys {
		entry := k.(map[string]interface{})
		var scopes []string
		for _, s := range entry["scopes"].([]interface{}) {
			scopes = append(scopes, s.(string))
		}
		byService[entry["service"].(string)] = scopes
	}

	assert.Equal(t, apikeys.DefaultScopes(), byService["function"], "function key must report function default scopes")
	assert.Equal(t, apikeys.DefaultNVCTScopes(), byService["task"], "task key must report task default scopes")
	assert.Equal(t, apikeys.DefaultEventLedgerScopes(), byService["event-ledger"], "event-ledger key must report its default scopes")
}

// captureGenerateJSON runs runAPIKeyGenerate in JSON mode and returns the
// parsed stdout object.
func captureGenerateJSON(t *testing.T) map[string]interface{} {
	t.Helper()
	jsonOutput = true
	t.Cleanup(func() { jsonOutput = false })

	oldStdout := os.Stdout
	r, w, err := os.Pipe()
	require.NoError(t, err)
	os.Stdout = w

	require.NoError(t, runAPIKeyGenerate(nil, nil))

	require.NoError(t, w.Close())
	os.Stdout = oldStdout

	var buf bytes.Buffer
	_, err = io.Copy(&buf, r)
	require.NoError(t, err)

	var out map[string]interface{}
	require.NoError(t, json.Unmarshal(buf.Bytes(), &out))
	return out
}

func TestApikeyGenerate_EmptyKeyAndValidationFailure(t *testing.T) {
	for _, tc := range []struct {
		service string
		wantErr string
	}{
		{service: "function", wantErr: "API key value not found in response"},
		{service: "task", wantErr: "API key value not found in response"},
		{service: "event-ledger", wantErr: "API key value not found in response"},
	} {
		t.Run("empty_"+tc.service, func(t *testing.T) {
			resetApikeyFlags(t)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/v1/keys" {
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(http.StatusCreated)
					_, _ = w.Write([]byte(`{"value":""}`))
					return
				}
				w.WriteHeader(http.StatusNotFound)
			}))
			t.Cleanup(srv.Close)
			configureApikeyTest(t, srv.URL)
			apikeyFor = tc.service
			apikeyExpiresIn = "1h"

			err := runAPIKeyGenerate(nil, nil)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.wantErr)
		})
	}

	t.Run("validation_failure_is_reported_in_json", func(t *testing.T) {
		resetApikeyFlags(t)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/v1/keys":
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusCreated)
				_, _ = w.Write([]byte(`{"value":"nvapi-generated-key"}`))
			case "/v1/introspect":
				w.WriteHeader(http.StatusForbidden)
			default:
				w.WriteHeader(http.StatusNotFound)
			}
		}))
		t.Cleanup(srv.Close)
		configureApikeyTest(t, srv.URL)
		apikeyFor = "function"
		apikeyExpiresIn = "1h"
		apikeyValidate = true

		oldJSONOutput := jsonOutput
		oldStdout := os.Stdout
		jsonOutput = true
		logging.SetJSONOutput(true)
		t.Cleanup(func() {
			jsonOutput = oldJSONOutput
			logging.SetJSONOutput(false)
			os.Stdout = oldStdout
		})
		r, w, err := os.Pipe()
		require.NoError(t, err)
		os.Stdout = w
		require.NoError(t, runAPIKeyGenerate(nil, nil))
		require.NoError(t, w.Close())
		os.Stdout = oldStdout
		var output bytes.Buffer
		_, err = io.Copy(&output, r)
		require.NoError(t, err)

		var result map[string]interface{}
		require.NoError(t, json.Unmarshal(output.Bytes(), &result))
		keys := result["keys"].([]interface{})
		require.Len(t, keys, 1)
		key := keys[0].(map[string]interface{})
		assert.Equal(t, false, key["validated"])
		assert.Contains(t, key["validationError"], "not allowed")
	})
}

// captureListJSON runs runListAPIKeys in JSON mode and returns the parsed
// stdout object.
func captureListJSON(t *testing.T) map[string]interface{} {
	t.Helper()
	jsonOutput = true
	t.Cleanup(func() { jsonOutput = false })

	oldStdout := os.Stdout
	r, w, err := os.Pipe()
	require.NoError(t, err)
	os.Stdout = w

	require.NoError(t, runListAPIKeys(nil, nil))

	require.NoError(t, w.Close())
	os.Stdout = oldStdout

	var buf bytes.Buffer
	_, err = io.Copy(&buf, r)
	require.NoError(t, err)

	var out map[string]interface{}
	require.NoError(t, json.Unmarshal(buf.Bytes(), &out))
	return out
}

func seedSavedAPIKeys(t *testing.T) {
	t.Helper()
	exp := time.Now().Add(time.Hour)
	sm := GetStateManagerForCurrentCommand()
	sm.SetTokens("admin-token", "nvapi-fn", exp, exp)
	sm.SetNVCTAPIKey("nvapi-task", exp)
	sm.SetEventLedgerAPIKey("nvapi-el", exp)
	sm.SetICMSAPIKey("nvapi-icms", "icms-1", exp)
	require.NoError(t, SaveStateForCurrentCommand())
}

func assertSavedAPIKeysCleared(t *testing.T) {
	t.Helper()
	st := GetCurrentState()
	assert.Equal(t, "admin-token", st.Token, "the admin token must be kept")
	assert.Empty(t, st.APIKey)
	assert.Empty(t, st.NVCTAPIKey)
	assert.Empty(t, st.EventLedgerAPIKey)
	assert.Empty(t, st.ICMSAPIKey)
}

func TestApikeyClear_ClearsAllSavedKeys(t *testing.T) {
	resetApikeyFlags(t)
	srv, _, _ := fakeAPIKeysServer(t)
	configureApikeyTest(t, srv.URL)
	seedSavedAPIKeys(t)

	clearForce = true
	t.Cleanup(func() { clearForce = false })

	require.NoError(t, runClearAPIKey(nil, nil))
	assertSavedAPIKeysCleared(t)
}

func TestApikeyClearAll_ClearsAllSavedKeys(t *testing.T) {
	resetApikeyFlags(t)
	srv, _ := fakeAPIKeysListServerWithICMS(t, []string{"fn-1"}, []string{"task-1"}, nil, []string{"icms-1"})
	configureApikeyTest(t, srv.URL)
	seedSavedAPIKeys(t)

	clearForce = true
	t.Cleanup(func() { clearForce = false })

	require.NoError(t, runClearAllAPIKeys(nil, nil))
	assertSavedAPIKeysCleared(t)
}

func TestApikeyClearAll_JSONClearsAllSavedKeys(t *testing.T) {
	resetApikeyFlags(t)
	srv, _ := fakeAPIKeysListServerWithICMS(t, []string{"fn-1"}, []string{"task-1"}, nil, []string{"icms-1"})
	configureApikeyTest(t, srv.URL)
	seedSavedAPIKeys(t)

	clearForce = true
	jsonOutput = true
	t.Cleanup(func() { clearForce = false; jsonOutput = false })

	oldStdout := os.Stdout
	r, w, err := os.Pipe()
	require.NoError(t, err)
	os.Stdout = w
	runErr := runClearAllAPIKeys(nil, nil)
	require.NoError(t, w.Close())
	os.Stdout = oldStdout
	require.NoError(t, runErr)

	var buf bytes.Buffer
	_, err = io.Copy(&buf, r)
	require.NoError(t, err)
	var out struct {
		Deleted int `json:"deleted"`
	}
	start := bytes.Index(buf.Bytes(), []byte("\n{"))
	require.GreaterOrEqual(t, start, 0, "no JSON object in output: %q", buf.String())
	require.NoError(t, json.Unmarshal(buf.Bytes()[start:], &out))
	assert.Equal(t, 3, out.Deleted)
	assertSavedAPIKeysCleared(t)
}

func TestApikeyShow_ListsAllSavedKeys(t *testing.T) {
	resetApikeyFlags(t)
	srv, _, _ := fakeAPIKeysServer(t)
	configureApikeyTest(t, srv.URL)
	seedSavedAPIKeys(t)

	jsonOutput = true
	t.Cleanup(func() { jsonOutput = false })

	oldStdout := os.Stdout
	r, w, err := os.Pipe()
	require.NoError(t, err)
	os.Stdout = w
	require.NoError(t, runShowAPIKey(nil, nil))
	require.NoError(t, w.Close())
	os.Stdout = oldStdout

	var buf bytes.Buffer
	_, err = io.Copy(&buf, r)
	require.NoError(t, err)
	var out struct {
		HasKey bool   `json:"hasKey"`
		APIKey string `json:"apiKey"`
		Keys   []struct {
			Service string `json:"service"`
			APIKey  string `json:"apiKey"`
		} `json:"keys"`
	}
	require.NoError(t, json.Unmarshal(buf.Bytes(), &out))

	assert.True(t, out.HasKey)
	assert.Equal(t, "nvapi-fn", out.APIKey, "top-level apiKey stays the function key")
	got := map[string]string{}
	for _, k := range out.Keys {
		got[k.Service] = k.APIKey
	}
	assert.Equal(t, map[string]string{"function": "nvapi-fn", "task": "nvapi-task", "event-ledger": "nvapi-el", "icms": "nvapi-icms"}, got)
}

func TestApikeyShowAndClearBranches(t *testing.T) {
	resetApikeyFlags(t)
	srv, _, _ := fakeAPIKeysServer(t)
	configureApikeyTest(t, srv.URL)

	oldJSONOutput, oldStdout := jsonOutput, os.Stdout
	t.Cleanup(func() {
		jsonOutput = oldJSONOutput
		os.Stdout = oldStdout
		clearForce = false
	})

	cases := []struct {
		name string
		run  func(*testing.T)
	}{
		{name: "display expiration states", run: func(t *testing.T) {
		jsonOutput = false
		past := time.Now().Add(-time.Hour).Truncate(time.Second)
		future := time.Now().Add(time.Hour).Truncate(time.Second)
		sm := GetStateManagerForCurrentCommand()
		sm.SetTokens("admin-token", "function-key", time.Time{}, time.Time{})
		sm.SetNVCTAPIKey("task-key", past)
		sm.SetEventLedgerAPIKey("event-ledger-key", future)
		require.NoError(t, SaveStateForCurrentCommand())

		reader, writer, err := os.Pipe()
		require.NoError(t, err)
		os.Stdout = writer
		runErr := runShowAPIKey(nil, nil)
		require.NoError(t, writer.Close())
		os.Stdout = oldStdout
		require.NoError(t, runErr)
		var output bytes.Buffer
		_, err = io.Copy(&output, reader)
		require.NoError(t, err)
		text := output.String()
		assert.Contains(t, text, "function key: function-key")
		assert.Contains(t, text, "task key: task-key")
		assert.Contains(t, text, "event-ledger key: event-ledger-key")
		assert.Contains(t, text, "(EXPIRED)")
		assert.Contains(t, text, future.Format("2006-01-02 15:04:05 MST"))
		assert.NotContains(t, text, "function-key\n  Expires:")
		}},

		{name: "empty state JSON", run: func(t *testing.T) {
		jsonOutput = true
		sm := GetStateManagerForCurrentCommand()
		sm.SetTokens("admin-token", "", time.Time{}, time.Time{})
		sm.ClearNVCTAPIKey()
		sm.ClearEventLedgerAPIKey()
		require.NoError(t, SaveStateForCurrentCommand())

		reader, writer, err := os.Pipe()
		require.NoError(t, err)
		os.Stdout = writer
		runErr := runShowAPIKey(nil, nil)
		require.NoError(t, writer.Close())
		os.Stdout = oldStdout
		require.NoError(t, runErr)
		var output bytes.Buffer
		_, err = io.Copy(&output, reader)
		require.NoError(t, err)
		var result map[string]interface{}
		require.NoError(t, json.Unmarshal(output.Bytes(), &result))
		assert.Equal(t, false, result["hasKey"])
		}},

		{name: "cancel clear", run: func(t *testing.T) {
		jsonOutput = false
		clearForce = false
		seedSavedAPIKeys(t)
		oldStdin := os.Stdin
		input, err := os.CreateTemp(t.TempDir(), "confirmation")
		require.NoError(t, err)
		_, err = input.WriteString("n\n")
		require.NoError(t, err)
		_, err = input.Seek(0, 0)
		require.NoError(t, err)
		os.Stdin = input
		t.Cleanup(func() {
			os.Stdin = oldStdin
			_ = input.Close()
		})

		require.NoError(t, runClearAPIKey(nil, nil))
		st := GetCurrentState()
		assert.Equal(t, "nvapi-fn", st.APIKey)
		assert.Equal(t, "nvapi-task", st.NVCTAPIKey)
		assert.Equal(t, "nvapi-el", st.EventLedgerAPIKey)
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, tc.run)
	}
}

// --- ICMS keys ----------------------------------------------------------------

// ICMS accepts only keys issued for its own audience, so the key must name the
// ICMS service ID and carry an account-clusters policy with cluster_listing.
func TestApikeyGenerate_ICMSUsesICMSAudienceAndPolicy(t *testing.T) {
	resetApikeyFlags(t)
	var issuer, issuerID string
	var payload map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "/v1/keys", r.URL.Path)
		issuer = r.Header.Get("Key-Issuer-Service")
		issuerID = r.Header.Get("Key-Issuer-Id")
		assert.NoError(t, json.NewDecoder(r.Body).Decode(&payload))
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusCreated)
		_, _ = w.Write([]byte(`{"id":"icms-key-id","value":"nvapi-icms-key"}`))
	}))
	t.Cleanup(srv.Close)
	configureApikeyTest(t, srv.URL)
	exp := time.Now().Add(time.Hour)
	GetStateManagerForCurrentCommand().SetTokens("admin-token", "nvapi-existing-function-key", exp, exp)
	require.NoError(t, SaveStateForCurrentCommand())

	apikeyFor = "icms"
	apikeyExpiresIn = "1h"

	out := captureGenerateJSON(t)

	assert.Equal(t, "nvcf-api", issuer)
	assert.Equal(t, "icms-test-service-id", issuerID)
	assert.Equal(t, []interface{}{"icms-test-service-id"}, payload["audience_service_ids"])
	policies := payload["authorizations"].(map[string]interface{})["policies"].([]interface{})
	require.Len(t, policies, 1)
	policy := policies[0].(map[string]interface{})
	assert.Equal(t, "icms-test-service-id", policy["aud"])
	assert.Equal(t, []interface{}{"cluster_listing"}, policy["scopes"])
	assert.Equal(t, []interface{}{map[string]interface{}{"id": "*", "type": "account-clusters"}}, policy["resources"])

	keys := out["keys"].([]interface{})
	require.Len(t, keys, 1)
	assert.Equal(t, "icms", keys[0].(map[string]interface{})["service"])
	st := GetCurrentState()
	assert.Equal(t, "nvapi-icms-key", st.ICMSAPIKey)
	assert.Equal(t, "icms-key-id", st.ICMSAPIKeyID, "the key ID lets delete and revoke forget the saved key")
	assert.NotEmpty(t, st.ICMSAPIKeyBinding)
	assert.Equal(t, "nvapi-existing-function-key", st.APIKey, "an ICMS key must not replace the function key")
}

// Deleting or revoking the saved ICMS key also removes it from state, so
// cluster list falls back to the admin token instead of sending a revoked key.
func TestApikeyDeleteAndRevoke_ForgetSavedICMSKey(t *testing.T) {
	for _, tc := range []struct {
		name     string
		run      func(*cobra.Command, []string) error
		issuerID string
		keyID    string
		wantKept bool
	}{
		{"delete the saved ICMS key", runDeleteAPIKey, "icms-test-service-id", "icms-1", false},
		{"revoke the saved ICMS key", runRevokeAPIKey, "icms-test-service-id", "icms-1", false},
		{"delete another ICMS key", runDeleteAPIKey, "icms-test-service-id", "icms-2", true},
		{"delete a key of another issuer with the same ID", runDeleteAPIKey, "nvcf-test-service-id", "icms-1", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodDelete || r.Header.Get("Key-Issuer-Id") != tc.issuerID {
					w.WriteHeader(http.StatusNotFound)
					return
				}
				w.WriteHeader(http.StatusNoContent)
			}))
			t.Cleanup(srv.Close)
			configureApikeyTest(t, srv.URL)
			seedSavedAPIKeys(t)
			deleteForce = true
			t.Cleanup(func() { deleteForce = false })

			require.NoError(t, tc.run(nil, []string{tc.keyID}))

			require.NoError(t, LoadStateForCurrentCommand())
			st := GetCurrentState()
			if tc.wantKept {
				assert.Equal(t, "nvapi-icms", st.ICMSAPIKey)
				assert.Equal(t, "icms-1", st.ICMSAPIKeyID)
			} else {
				assert.Empty(t, st.ICMSAPIKey)
				assert.Empty(t, st.ICMSAPIKeyID)
			}
			assert.Equal(t, "admin-token", st.Token)
			assert.Equal(t, "nvapi-fn", st.APIKey, "other saved keys are kept")
		})
	}
}

func TestApikeyGenerate_ValidateICMSKeyUsesICMSAudience(t *testing.T) {
	resetApikeyFlags(t)
	srv, _, audiences := fakeAPIKeysServer(t)
	configureApikeyTest(t, srv.URL)

	apikeyFor = "icms"
	apikeyValidate = true
	apikeyExpiresIn = "1h"

	require.NoError(t, runAPIKeyGenerate(nil, nil))

	require.Len(t, *audiences, 1, "expected one introspect call")
	assert.Equal(t, "icms-test-service-id", (*audiences)[0])
}

func TestApikeyList_CoversICMSKeys(t *testing.T) {
	srv, rec := fakeAPIKeysListServerWithICMS(t, []string{"fn-1"}, nil, nil, []string{"icms-1"})
	configureApikeyTest(t, srv.URL)

	out := captureListJSON(t)

	assert.Contains(t, rec.listServiceIDs, "icms-test-service-id", "list should query the ICMS ServiceID")
	services := map[string]string{}
	for _, k := range out["keys"].([]interface{}) {
		entry := k.(map[string]interface{})
		services[entry["id"].(string)] = entry["service"].(string)
	}
	assert.Equal(t, map[string]string{"fn-1": "function", "icms-1": "icms"}, services)
}

// A stack that predates ICMS API keys may reject the ICMS issuer. list must
// still show the other keys rather than fail.
func TestApikeyList_SkipsICMSIssuerErrors(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Key-Issuer-Id") == "icms-test-service-id" {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"detail":"Caller service not registered","status":400}`))
			return
		}
		keys := []map[string]string{}
		if r.Header.Get("Key-Issuer-Id") == "nvcf-test-service-id" {
			keys = append(keys, map[string]string{"id": "fn-1", "status": "active"})
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]interface{}{"keys": keys})
	}))
	t.Cleanup(srv.Close)
	configureApikeyTest(t, srv.URL)
	// As the root command does for --json, so the skip warning goes nowhere
	// near the JSON on stdout.
	logging.SetJSONOutput(true)
	t.Cleanup(func() { logging.SetJSONOutput(false) })

	out := captureListJSON(t)

	keys := out["keys"].([]interface{})
	require.Len(t, keys, 1)
	assert.Equal(t, "fn-1", keys[0].(map[string]interface{})["id"])
}

func TestApikeyClearAll_DeletesICMSKeys(t *testing.T) {
	srv, rec := fakeAPIKeysListServerWithICMS(t, nil, nil, nil, []string{"icms-1"})
	configureApikeyTest(t, srv.URL)

	clearForce = true
	t.Cleanup(func() { clearForce = false })

	require.NoError(t, runClearAllAPIKeys(nil, nil))

	assert.Contains(t, rec.listServiceIDs, "icms-test-service-id", "clear-all should list ICMS keys")
	assert.Equal(t, []string{"icms-1"}, rec.deletedIDs)
}

func TestApikeyDelete_FallsBackToICMSIssuer(t *testing.T) {
	srv, rec := fakeAPIKeysListServerWithICMS(t, nil, nil, nil, []string{"icms-1"})
	configureApikeyTest(t, srv.URL)

	deleteForce = true
	t.Cleanup(func() { deleteForce = false })

	require.NoError(t, runDeleteAPIKey(nil, []string{"icms-1"}))

	assert.Equal(t, []string{"icms-1"}, rec.deletedIDs, "ICMS key should be deleted via the ICMS issuer")
}

// fakeAPIKeysServerFailingICMSList serves list and delete for the function
// issuer and answers the ICMS issuer's list with the given status and body.
func fakeAPIKeysServerFailingICMSList(t *testing.T, status int, body string) (*httptest.Server, *[]string) {
	t.Helper()
	var deleted []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		issuerID := r.Header.Get("Key-Issuer-Id")
		switch {
		case r.Method == http.MethodGet && issuerID == "icms-test-service-id":
			w.WriteHeader(status)
			_, _ = w.Write([]byte(body))
		case r.Method == http.MethodGet:
			keys := []map[string]string{}
			if issuerID == "nvcf-test-service-id" {
				keys = append(keys, map[string]string{"id": "fn-1", "status": "active"})
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]interface{}{"keys": keys})
		case r.Method == http.MethodDelete:
			deleted = append(deleted, strings.TrimPrefix(r.URL.Path, "/v1/keys/"))
			w.WriteHeader(http.StatusNoContent)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)
	return srv, &deleted
}

// A stack that predates ICMS API keys rejects the ICMS issuer as unregistered.
// clear-all skips it and still deletes the other keys.
func TestApikeyClearAll_SkipsUnregisteredICMSIssuer(t *testing.T) {
	resetApikeyFlags(t)
	srv, deleted := fakeAPIKeysServerFailingICMSList(t, http.StatusBadRequest, `{"detail":"Caller service not registered","status":400}`)
	configureApikeyTest(t, srv.URL)
	seedSavedAPIKeys(t)
	clearForce = true
	t.Cleanup(func() { clearForce = false })

	require.NoError(t, runClearAllAPIKeys(nil, nil))

	assert.Equal(t, []string{"fn-1"}, *deleted)
	st := GetCurrentState()
	assert.Empty(t, st.APIKey, "the function issuer was emptied, so its saved key is cleared")
	assert.Equal(t, "nvapi-icms", st.ICMSAPIKey, "a skipped issuer confirmed nothing, so its saved key is kept")
}

// Any other ICMS listing failure must stop clear-all before it deletes keys or
// clears saved ones, or a live ICMS key would be dropped from state while it
// still works on the server.
func TestApikeyClearAll_StopsOnICMSListError(t *testing.T) {
	resetApikeyFlags(t)
	srv, deleted := fakeAPIKeysServerFailingICMSList(t, http.StatusInternalServerError, "upstream unavailable")
	configureApikeyTest(t, srv.URL)
	seedSavedAPIKeys(t)
	clearForce = true
	t.Cleanup(func() { clearForce = false })

	err := runClearAllAPIKeys(nil, nil)

	require.Error(t, err)
	assert.Contains(t, err.Error(), "failed to list ICMS API keys")
	assert.Empty(t, *deleted, "no key may be deleted after the ICMS listing failed")
	assert.Equal(t, "nvapi-icms", GetCurrentState().ICMSAPIKey, "saved keys must be kept")
}

// When an ICMS key's deletion fails, clear-all must keep the saved ICMS key,
// which may still be valid, while clearing the keys whose issuer was emptied.
func TestApikeyClearAll_KeepsSavedKeyWhoseDeletionFailed(t *testing.T) {
	resetApikeyFlags(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		issuerID := r.Header.Get("Key-Issuer-Id")
		switch r.Method {
		case http.MethodGet:
			keys := []map[string]string{}
			switch issuerID {
			case "nvcf-test-service-id":
				keys = append(keys, map[string]string{"id": "fn-1", "status": "active"})
			case "icms-test-service-id":
				keys = append(keys, map[string]string{"id": "icms-1", "status": "active"})
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]interface{}{"keys": keys})
		case http.MethodDelete:
			if issuerID == "icms-test-service-id" {
				w.WriteHeader(http.StatusInternalServerError)
				return
			}
			w.WriteHeader(http.StatusNoContent)
		}
	}))
	t.Cleanup(srv.Close)
	configureApikeyTest(t, srv.URL)
	seedSavedAPIKeys(t)
	clearForce = true
	t.Cleanup(func() { clearForce = false })

	require.NoError(t, runClearAllAPIKeys(nil, nil))

	st := GetCurrentState()
	assert.Equal(t, "admin-token", st.Token)
	assert.Empty(t, st.APIKey, "the function key was deleted, so its saved copy is cleared")
	assert.Empty(t, st.NVCTAPIKey)
	assert.Equal(t, "nvapi-icms", st.ICMSAPIKey, "the ICMS key deletion failed, so its saved copy is kept")
}

// clear-all reloads state after deleting. A new ICMS key that another command
// saved after the listing was never deleted, so it must be kept.
func TestApikeyClearAll_KeepsICMSKeySavedAfterTheListing(t *testing.T) {
	resetApikeyFlags(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		issuerID := r.Header.Get("Key-Issuer-Id")
		switch r.Method {
		case http.MethodGet:
			keys := []map[string]string{}
			switch issuerID {
			case "nvcf-test-service-id":
				keys = append(keys, map[string]string{"id": "fn-1", "status": "active"})
			case "icms-test-service-id":
				keys = append(keys, map[string]string{"id": "icms-1", "status": "active"})
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]interface{}{"keys": keys})
		case http.MethodDelete:
			if issuerID == "icms-test-service-id" {
				// Another command saves a new ICMS key to the state file while
				// clear-all runs. It uses its own state manager, as a separate
				// CLI process would, so only a reload lets clear-all see it.
				other := state.NewStateManager()
				assert.NoError(t, other.Load())
				other.SetICMSAPIKey("nvapi-icms-new", "icms-2", time.Now().Add(time.Hour))
				assert.NoError(t, other.Save())
			}
			w.WriteHeader(http.StatusNoContent)
		}
	}))
	t.Cleanup(srv.Close)
	configureApikeyTest(t, srv.URL)
	// Point the default state manager at this test's HOME so the other
	// manager above writes the same state file clear-all reads.
	orig := state.DefaultStateManager
	state.ResetDefaultStateManager()
	t.Cleanup(func() { state.DefaultStateManager = orig })
	seedSavedAPIKeys(t)
	clearForce = true
	t.Cleanup(func() { clearForce = false })

	require.NoError(t, runClearAllAPIKeys(nil, nil))

	st := GetCurrentState()
	assert.Empty(t, st.APIKey, "the function key was deleted, so its saved copy is cleared")
	assert.Equal(t, "nvapi-icms-new", st.ICMSAPIKey, "a key saved after the listing was not deleted")
	assert.Equal(t, "icms-2", st.ICMSAPIKeyID)

	persisted := state.NewStateManager()
	require.NoError(t, persisted.Load())
	assert.Equal(t, "nvapi-icms-new", persisted.GetState().ICMSAPIKey, "clear-all must not save stale state over the new key")
}

// A saved ICMS key from before key IDs were saved has no ID, so clear-all
// clears it when every listed ICMS key was deleted.
func TestApikeyClearAll_ClearsSavedICMSKeyWithoutID(t *testing.T) {
	resetApikeyFlags(t)
	srv, _ := fakeAPIKeysListServerWithICMS(t, []string{"fn-1"}, nil, nil, []string{"icms-1"})
	configureApikeyTest(t, srv.URL)
	seedSavedAPIKeys(t)
	sm := GetStateManagerForCurrentCommand()
	sm.SetICMSAPIKey("nvapi-icms", "", time.Now().Add(time.Hour))
	require.NoError(t, SaveStateForCurrentCommand())
	clearForce = true
	t.Cleanup(func() { clearForce = false })

	require.NoError(t, runClearAllAPIKeys(nil, nil))

	assert.Empty(t, GetCurrentState().ICMSAPIKey)
}

func TestGetConfigValueWithDefaultPriority(t *testing.T) {
	const key = "NVCF_CLI_TEST_CONFIG_PRIORITY"

	t.Cleanup(func() { viper.Reset() })

	cases := []struct {
		name         string
		envValue     string
		viperValue   string
		setViper     bool
		defaultValue string
		want         string
	}{
		{
			name:         "environment wins",
			envValue:     "environment-value",
			viperValue:   "viper-value",
			setViper:     true,
			defaultValue: "default-value",
			want:         "environment-value",
		},
		{
			name:         "empty environment uses Viper",
			envValue:     "",
			viperValue:   "viper-value",
			setViper:     true,
			defaultValue: "default-value",
			want:         "viper-value",
		},
		{
			name:         "default when unset",
			envValue:     "",
			defaultValue: "default-value",
			want:         "default-value",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			viper.Reset()
			t.Setenv(key, tc.envValue)
			if tc.setViper {
				viper.Set(key, tc.viperValue)
			}

			assert.Equal(t, tc.want, getConfigValueWithDefault(key, tc.defaultValue))
		})
	}
}

func TestApikeyList_IssuerErrors(t *testing.T) {
	cases := []struct {
		name        string
		serviceID   string
		wantError   string
		wantLookups []string
	}{
		{
			name:        "function",
			serviceID:   "nvcf-test-service-id",
			wantError:   "failed to list function API keys",
			wantLookups: []string{"nvcf-test-service-id"},
		},
		{
			name:        "task",
			serviceID:   "nvct-test-service-id",
			wantError:   "failed to list task API keys",
			wantLookups: []string{"nvcf-test-service-id", "nvct-test-service-id"},
		},
		{
			name:        "event ledger",
			serviceID:   "event-ledger-test-service-id",
			wantError:   "failed to list Event Ledger API keys",
			wantLookups: []string{"nvcf-test-service-id", "nvct-test-service-id", "event-ledger-test-service-id"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var lookups []string
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				serviceID := r.Header.Get("Key-Issuer-Id")
				lookups = append(lookups, serviceID)
				if serviceID == tc.serviceID {
					w.WriteHeader(http.StatusInternalServerError)
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"keys":[]}`))
			}))
			t.Cleanup(srv.Close)
			configureApikeyTest(t, srv.URL)

			err := runListAPIKeys(nil, nil)

			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.wantError)
			assert.Equal(t, tc.wantLookups, lookups)
		})
	}
}

func TestApikeyList_HumanOutputBoundaries(t *testing.T) {
	t.Run("truncates long descriptions", func(t *testing.T) {
		srv, _ := fakeAPIKeysListServer(t, []string{"fn-1"}, nil, nil)
		configureApikeyTest(t, srv.URL)
		t.Setenv("API_KEYS_ISSUER_SERVICE", "a-description-that-is-longer-than-twenty-eight-characters")

		oldJSONOutput, oldStdout := jsonOutput, os.Stdout
		jsonOutput = false
		r, w, err := os.Pipe()
		require.NoError(t, err)
		os.Stdout = w
		t.Cleanup(func() {
			jsonOutput = oldJSONOutput
			os.Stdout = oldStdout
			_ = r.Close()
			_ = w.Close()
		})

		require.NoError(t, runListAPIKeys(nil, nil))
		require.NoError(t, w.Close())
		os.Stdout = oldStdout
		var output bytes.Buffer
		_, err = io.Copy(&output, r)
		require.NoError(t, err)
		assert.Contains(t, output.String(), "a-description-that-is-lon...")
	})

	t.Run("empty list succeeds", func(t *testing.T) {
		srv, _ := fakeAPIKeysListServer(t, nil, nil, nil)
		configureApikeyTest(t, srv.URL)
		oldJSONOutput := jsonOutput
		jsonOutput = false
		t.Cleanup(func() { jsonOutput = oldJSONOutput })
		require.NoError(t, runListAPIKeys(nil, nil))
	})
}

func TestPromptForConfirmationBoundaries(t *testing.T) {
	cases := []struct {
		name  string
		input string
		want  bool
	}{
		{name: "lowercase yes", input: "y\n", want: true},
		{name: "trimmed case insensitive yes", input: " YES \n", want: true},
		{name: "no", input: "n\n", want: false},
		{name: "EOF", input: "", want: false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			oldStdin := os.Stdin
			input, writer, err := os.Pipe()
			require.NoError(t, err)
			_, err = io.WriteString(writer, tc.input)
			require.NoError(t, err)
			require.NoError(t, writer.Close())
			os.Stdin = input
			t.Cleanup(func() {
				os.Stdin = oldStdin
				_ = input.Close()
			})

			assert.Equal(t, tc.want, promptForConfirmation("Continue?"))
		})
	}
}

func TestApikeyClearAll_CancelWithAllIssuers(t *testing.T) {
	srv, rec := fakeAPIKeysListServer(t, []string{"fn-1"}, []string{"task-1"}, []string{"el-1"})
	configureApikeyTest(t, srv.URL)

	oldClearForce := clearForce
	clearForce = false
	t.Cleanup(func() { clearForce = oldClearForce })

	oldStdin := os.Stdin
	input, writer, err := os.Pipe()
	require.NoError(t, err)
	_, err = io.WriteString(writer, "n\n")
	require.NoError(t, err)
	require.NoError(t, writer.Close())
	os.Stdin = input
	t.Cleanup(func() {
		os.Stdin = oldStdin
		_ = input.Close()
	})

	require.NoError(t, runClearAllAPIKeys(nil, nil))
	assert.Empty(t, rec.deletedIDs)
}

func TestAPIKeyMutationConfirmationsAndLocalFailures(t *testing.T) {
	for _, action := range []string{"delete", "revoke", "clear saved", "clear all"} {
		for _, mode := range []string{"confirm", "decline", "server failure", "json"} {
			t.Run(action+"/"+mode, func(t *testing.T) {
				resetApikeyFlags(t)
				var deletes atomic.Int32
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, request *http.Request) {
					if request.Method == http.MethodDelete {
						deletes.Add(1)
					}
					if mode == "server failure" {
						w.WriteHeader(http.StatusForbidden)
						return
					}
					if request.Method == "DELETE" {
						w.WriteHeader(http.StatusNoContent)
						return
					}
					_, _ = io.WriteString(w, `{"keys":[{"id":"fixture-key","description":"fixture","status":"ACTIVE"}]}`)
				}))
				defer server.Close()
				configureAdminTest(t, server.URL)
				configureApikeyTest(t, server.URL)
				previousJSON, previousClear, previousDelete := jsonOutput, clearForce, deleteForce
				t.Cleanup(func() { jsonOutput, clearForce, deleteForce = previousJSON, previousClear, previousDelete })
				jsonOutput, clearForce, deleteForce = mode == "json", mode == "json", mode == "json"
				logging.SetJSONOutput(jsonOutput)
				t.Cleanup(func() { logging.SetJSONOutput(previousJSON) })
				sm := GetStateManagerForCurrentCommand()
				sm.GetState().APIKey = "fixture-saved-key"
				require.NoError(t, SaveStateForCurrentCommand())
				oldInput := os.Stdin
				reader, writer, err := os.Pipe()
				require.NoError(t, err)
				answer := "yes\n"
				if mode == "decline" {
					answer = "no\n"
				}
				_, err = writer.WriteString(answer)
				require.NoError(t, err)
				require.NoError(t, writer.Close())
				os.Stdin = reader
				t.Cleanup(func() { os.Stdin = oldInput; _ = reader.Close() })
				var runErr error
				output := captureStdout(t, func() {
					switch action {
					case "delete":
						runErr = runDeleteAPIKey(nil, []string{"fixture-key"})
					case "revoke":
						runErr = runRevokeAPIKey(nil, []string{"fixture-key"})
					case "clear saved":
						runErr = runClearAPIKey(nil, nil)
					case "clear all":
						runErr = runClearAllAPIKeys(nil, nil)
					}
				})
				if mode == "server failure" && action != "clear saved" {
					require.Error(t, runErr)
				} else {
					require.NoError(t, runErr)
				}
				wantDeletes := int32(0)
				if action == "delete" || action == "revoke" {
					if mode != "decline" {
						wantDeletes = 1
					}
				} else if action == "clear all" && mode != "decline" && mode != "server failure" {
					// One listed key for each issuer: function, task, Event Ledger, and ICMS.
					wantDeletes = 4
				}
				assert.Equal(t, wantDeletes, deletes.Load(), "confirmation must control actual DELETE requests")
				if mode == "json" {
					require.True(t, json.Valid([]byte(output)), output)
				}
				if action == "clear saved" || (action == "clear all" && mode != "server failure") {
					require.NoError(t, LoadStateForCurrentCommand())
					assert.Equal(t, mode == "decline", GetCurrentState().APIKey != "")
				}
			})
		}
	}
}
