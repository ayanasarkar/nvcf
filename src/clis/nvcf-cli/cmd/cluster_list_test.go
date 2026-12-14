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
	"encoding/json"
	"log"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"nvcf-cli/internal/client"
	"nvcf-cli/internal/logging"
	"nvcf-cli/internal/state"

	"github.com/spf13/cobra"
	"github.com/spf13/viper"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const clusterGroupsBody = `{"clusterGroups":[{"id":"cg-1","name":"ncp-local","ncaId":"nvcf-default","gpus":[{"name":"H100"}],"clusters":[{"id":"cl-1","name":"ncp-local"}]}]}`

// setupClusterListTest isolates HOME, Viper and the CLI state, sets the given
// credentials, and returns the list command with its flags restored on cleanup.
func setupClusterListTest(t *testing.T, creds map[string]string) *cobra.Command {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	for _, env := range []string{"NVCF_TOKEN", "NVCF_API_KEY", "NVCF_ICMS_API_KEY", "NVCF_ICMS_URL"} {
		t.Setenv(env, "")
	}
	viper.Reset()
	t.Cleanup(viper.Reset)
	viper.Set("base_http_url", "http://api.test.local:9999")
	for k, v := range creds {
		viper.Set(k, v)
	}

	orig := state.DefaultStateManager
	state.DefaultStateManager = state.NewStateManager()
	t.Cleanup(func() { state.DefaultStateManager = orig })

	cmd, _, err := clusterCmd.Find([]string{"list"})
	require.NoError(t, err)
	require.Equal(t, "list", cmd.Name())
	for _, name := range []string{clusterFlagNcaID, clusterFlagICMSURL} {
		flag := cmd.Flags().Lookup(name)
		require.NotNil(t, flag, name)
		value, changed := flag.Value.String(), flag.Changed
		t.Cleanup(func() {
			require.NoError(t, flag.Value.Set(value))
			flag.Changed = changed
		})
	}
	jsonOutput = false
	t.Cleanup(func() { jsonOutput = false })
	return cmd
}

// fakeClusterGroupsServer serves the ICMS cluster-groups endpoint and records
// the credential and path of each request.
func fakeClusterGroupsServer(t *testing.T, status int, body string) (*httptest.Server, *[]string, *[]string) {
	t.Helper()
	var auths, paths []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auths = append(auths, r.Header.Get("Authorization"))
		paths = append(paths, r.URL.Path)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(srv.Close)
	return srv, &auths, &paths
}

func runClusterListCmd(t *testing.T, cmd *cobra.Command, icmsURL string) (string, error) {
	t.Helper()
	require.NoError(t, cmd.Flags().Set(clusterFlagICMSURL, icmsURL))
	var out bytes.Buffer
	cmd.SetOut(&out)
	t.Cleanup(func() { cmd.SetOut(nil) })
	err := cmd.RunE(cmd, nil)
	return out.String(), err
}

func TestClusterListCredentialOrder(t *testing.T) {
	for _, tc := range []struct {
		name     string
		creds    map[string]string
		wantAuth string
	}{
		{
			name:     "ICMS key is preferred over the admin token and function key",
			creds:    map[string]string{"icms_api_key": "icms-key", "token": "admin-token", "api_key": "function-key"},
			wantAuth: "Bearer icms-key",
		},
		{
			name:     "admin token is used without an ICMS key, never the function key",
			creds:    map[string]string{"token": "admin-token", "api_key": "function-key"},
			wantAuth: "Bearer admin-token",
		},
		{
			name:     "ICMS key works without any NVCF credential",
			creds:    map[string]string{"icms_api_key": "icms-key"},
			wantAuth: "Bearer icms-key",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cmd := setupClusterListTest(t, tc.creds)
			srv, auths, paths := fakeClusterGroupsServer(t, http.StatusOK, clusterGroupsBody)

			out, err := runClusterListCmd(t, cmd, srv.URL)

			require.NoError(t, err)
			assert.Equal(t, []string{tc.wantAuth}, *auths)
			assert.Equal(t, []string{"/v1/si/accounts/nvcf-default/clusterGroups"}, *paths)
			assert.Contains(t, out, "Found 1 cluster groups")
			assert.Contains(t, out, "Name: ncp-local")
			assert.Contains(t, out, "Available GPUs: H100")
			assert.Contains(t, out, "Clusters: 1")
		})
	}
}

// A function API key alone must not reach ICMS: ICMS rejects keys issued for
// another audience, so the command fails before sending a request.
func TestClusterListRequiresICMSKeyOrAdminToken(t *testing.T) {
	cmd := setupClusterListTest(t, map[string]string{"api_key": "function-key"})
	srv, auths, _ := fakeClusterGroupsServer(t, http.StatusOK, clusterGroupsBody)

	_, err := runClusterListCmd(t, cmd, srv.URL)

	require.Error(t, err)
	assert.Contains(t, err.Error(), "api-key generate --for icms")
	assert.Contains(t, err.Error(), "nvcf-cli init")
	assert.Empty(t, *auths, "no request may be sent without an ICMS credential")
}

func TestClusterListUsesNcaIDFlag(t *testing.T) {
	cmd := setupClusterListTest(t, map[string]string{"token": "admin-token"})
	srv, _, paths := fakeClusterGroupsServer(t, http.StatusOK, clusterGroupsBody)
	require.NoError(t, cmd.Flags().Set(clusterFlagNcaID, "other-account"))

	_, err := runClusterListCmd(t, cmd, srv.URL)

	require.NoError(t, err)
	assert.Equal(t, []string{"/v1/si/accounts/other-account/clusterGroups"}, *paths)
}

func TestClusterListReportsCredentialOnICMSError(t *testing.T) {
	cmd := setupClusterListTest(t, map[string]string{"token": "admin-token"})
	srv, _, _ := fakeClusterGroupsServer(t, http.StatusForbidden, `{"error":"Access Denied"}`)

	_, err := runClusterListCmd(t, cmd, srv.URL)

	require.Error(t, err)
	assert.Contains(t, err.Error(), "admin token")
	assert.Contains(t, err.Error(), "ICMS API error 403")
}

func TestClusterListJSONOutput(t *testing.T) {
	cmd := setupClusterListTest(t, map[string]string{"token": "admin-token"})
	srv, _, _ := fakeClusterGroupsServer(t, http.StatusOK, clusterGroupsBody)
	jsonOutput = true

	out, err := runClusterListCmd(t, cmd, srv.URL)

	require.NoError(t, err)
	var got struct {
		ClusterGroups []struct {
			ID   string `json:"id"`
			Name string `json:"name"`
		} `json:"clusterGroups"`
	}
	require.NoError(t, json.Unmarshal([]byte(out), &got))
	require.Len(t, got.ClusterGroups, 1)
	assert.Equal(t, "cg-1", got.ClusterGroups[0].ID)
	assert.Equal(t, "ncp-local", got.ClusterGroups[0].Name)
}

func TestClusterListNoGroups(t *testing.T) {
	cmd := setupClusterListTest(t, map[string]string{"token": "admin-token"})
	srv, _, _ := fakeClusterGroupsServer(t, http.StatusOK, `{"clusterGroups":[]}`)

	out, err := runClusterListCmd(t, cmd, srv.URL)

	require.NoError(t, err)
	assert.Contains(t, out, "No cluster groups found.")
}

// seedSavedICMSKey saves an ICMS key bound to icmsURL, as api-key generate
// --for icms does for the route it was generated for.
func seedSavedICMSKey(t *testing.T, icmsURL string) {
	t.Helper()
	seedSavedICMSKeyExpiring(t, icmsURL, time.Now().Add(time.Hour))
}

func seedSavedICMSKeyExpiring(t *testing.T, icmsURL string, expiration time.Time) {
	t.Helper()
	cfg, err := client.LoadConfigWithoutAuth()
	require.NoError(t, err)
	sm := state.DefaultStateManager
	sm.SetICMSAPIKey("saved-icms-key", "icms-key-id", expiration)
	sm.SetAPIKeyBindings("", "", "", icmsKeyBindingFor(cfg, icmsURL))
	require.NoError(t, sm.Save())
}

func TestClusterListUsesSavedICMSKeyForItsRoute(t *testing.T) {
	cmd := setupClusterListTest(t, map[string]string{"token": "admin-token"})
	srv, auths, _ := fakeClusterGroupsServer(t, http.StatusOK, clusterGroupsBody)
	seedSavedICMSKey(t, srv.URL)

	_, err := runClusterListCmd(t, cmd, srv.URL)

	require.NoError(t, err)
	assert.Equal(t, []string{"Bearer saved-icms-key"}, *auths)
}

// A saved key is bound to the ICMS route it was generated for, so --icms-url
// pointing elsewhere must not receive it.
func TestClusterListDoesNotSendSavedICMSKeyToAnotherRoute(t *testing.T) {
	cmd := setupClusterListTest(t, map[string]string{"token": "admin-token"})
	srv, auths, _ := fakeClusterGroupsServer(t, http.StatusOK, clusterGroupsBody)
	seedSavedICMSKey(t, "http://sis.other.test:8080")

	_, err := runClusterListCmd(t, cmd, srv.URL)

	require.NoError(t, err)
	assert.Equal(t, []string{"Bearer admin-token"}, *auths)
}

func TestClusterListFailsForSavedICMSKeyOfAnotherRouteWithoutAdminToken(t *testing.T) {
	cmd := setupClusterListTest(t, nil)
	srv, auths, _ := fakeClusterGroupsServer(t, http.StatusOK, clusterGroupsBody)
	seedSavedICMSKey(t, "http://sis.other.test:8080")

	_, err := runClusterListCmd(t, cmd, srv.URL)

	require.Error(t, err)
	assert.Contains(t, err.Error(), "different ICMS endpoint")
	assert.Empty(t, *auths, "no request may be sent")
}

// An expired saved key is never sent, even to the route it was generated for.
func TestClusterListSkipsExpiredSavedICMSKey(t *testing.T) {
	t.Run("falls back to the admin token", func(t *testing.T) {
		cmd := setupClusterListTest(t, map[string]string{"token": "admin-token"})
		srv, auths, _ := fakeClusterGroupsServer(t, http.StatusOK, clusterGroupsBody)
		seedSavedICMSKeyExpiring(t, srv.URL, time.Now().Add(-time.Minute))

		_, err := runClusterListCmd(t, cmd, srv.URL)

		require.NoError(t, err)
		assert.Equal(t, []string{"Bearer admin-token"}, *auths)
	})
	t.Run("fails without an admin token", func(t *testing.T) {
		cmd := setupClusterListTest(t, nil)
		srv, auths, _ := fakeClusterGroupsServer(t, http.StatusOK, clusterGroupsBody)
		seedSavedICMSKeyExpiring(t, srv.URL, time.Now().Add(-time.Minute))

		_, err := runClusterListCmd(t, cmd, srv.URL)

		require.Error(t, err)
		assert.Contains(t, err.Error(), "no credential for ICMS cluster listing")
		assert.Empty(t, *auths, "no request may be sent")
	})
}

// An ICMS key set in NVCF_ICMS_API_KEY or the config file is used as given,
// whatever route a saved key is bound to.
func TestClusterListExplicitICMSKeyOverridesSavedKey(t *testing.T) {
	cmd := setupClusterListTest(t, map[string]string{"icms_api_key": "explicit-icms-key"})
	srv, auths, _ := fakeClusterGroupsServer(t, http.StatusOK, clusterGroupsBody)
	seedSavedICMSKey(t, srv.URL)

	_, err := runClusterListCmd(t, cmd, srv.URL)

	require.NoError(t, err)
	assert.Equal(t, []string{"Bearer explicit-icms-key"}, *auths)
}

// The live cluster-groups BDD scenario reads this --debug line to prove which
// credential each listing sent, so its wording is part of that contract.
// Neither the debug line nor the HTTP debug log may print the credential.
func TestClusterListDebugNamesTheCredential(t *testing.T) {
	for _, tc := range []struct {
		name       string
		creds      map[string]string
		wantSource string
		secret     string
	}{
		{"ICMS API key", map[string]string{"icms_api_key": "nvapi-icms-secret", "token": "admin-secret", "debug": "true"}, "using the ICMS API key", "nvapi-icms-secret"},
		{"admin token", map[string]string{"token": "admin-secret", "debug": "true"}, "using the admin token", "admin-secret"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cmd := setupClusterListTest(t, tc.creds)
			srv, auths, _ := fakeClusterGroupsServer(t, http.StatusOK, clusterGroupsBody)
			// JSON mode silences debug output, and another test may leave it on.
			logging.SetJSONOutput(false)
			var httpLog bytes.Buffer
			originalLog := log.Writer()
			log.SetOutput(&httpLog)
			t.Cleanup(func() { log.SetOutput(originalLog) })

			var err error
			stdout := captureStdout(t, func() { _, err = runClusterListCmd(t, cmd, srv.URL) })

			require.NoError(t, err)
			assert.Equal(t, []string{"Bearer " + tc.secret}, *auths)
			assert.Contains(t, stdout, "for account nvcf-default "+tc.wantSource)
			assert.NotContains(t, stdout, tc.secret)
			assert.Contains(t, httpLog.String(), "Authorization: [REDACTED]", "the HTTP debug log must cover the ICMS request")
			assert.NotContains(t, httpLog.String(), tc.secret)
		})
	}
}

// With OAuth2 client credentials configured, the OAuth2 transport would
// replace the request's credential. cluster list must still send the ICMS key
// and never fetch an OAuth2 token.
func TestClusterListKeepsICMSKeyWhenOAuth2IsConfigured(t *testing.T) {
	var tokenRequests int
	tokenSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		tokenRequests++
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"access_token":"oauth2-token","token_type":"Bearer","expires_in":3600}`))
	}))
	t.Cleanup(tokenSrv.Close)
	cmd := setupClusterListTest(t, map[string]string{
		"icms_api_key":          "icms-key",
		"oauth2_client_id":      "client",
		"oauth2_client_secret":  "secret",
		"oauth2_token_endpoint": tokenSrv.URL,
	})
	srv, auths, _ := fakeClusterGroupsServer(t, http.StatusOK, clusterGroupsBody)

	_, err := runClusterListCmd(t, cmd, srv.URL)

	require.NoError(t, err)
	assert.Equal(t, []string{"Bearer icms-key"}, *auths)
	assert.Zero(t, tokenRequests)
}
