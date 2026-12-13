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
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/spf13/cobra"
	"github.com/spf13/viper"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvcf-cli/internal/client"
	"nvcf-cli/internal/clusteragent"
	"nvcf-cli/internal/selfhosted"
	"nvcf-cli/internal/selfhosted/controlplaneprofile"
	"nvcf-cli/internal/state"
)

func TestFunctionUpdateAndInvokeRejectInvalidInputs(t *testing.T) {
	isolateViperConfig(t)
	configureAdminTest(t, "http://api.example.invalid")
	previousUpdate, previousInvoke := updateFlags, invokeFlags
	t.Cleanup(func() { updateFlags, invokeFlags = previousUpdate, previousInvoke })
	input := filepath.Join(t.TempDir(), "empty.json")
	require.NoError(t, os.WriteFile(input, []byte("{}"), 0o600))
	updateFlags.inputFile, invokeFlags.inputFile = input, input
	require.ErrorContains(t, runUpdate(&cobra.Command{}, nil), "function ID is required")
	require.ErrorContains(t, runInvoke(&cobra.Command{}, nil), "function ID is required")
	updateFlags.inputFile = ""
	command := &cobra.Command{}
	command.Flags().String(llmDefaultPriorityFlag, "", "")
	require.NoError(t, command.Flags().Set(llmDefaultPriorityFlag, "7"))
	_, err := loadUpdateConfig(command)
	require.ErrorContains(t, err, "uint32")
}

func TestDirectGRPCInvocationRejectsMalformedTarget(t *testing.T) {
	err := invokeViaGRPCDirect(&client.Config{BaseGRPCURL: "%"}, &state.State{APIKey: "fixture-key"}, &InvokeConfig{})
	require.ErrorContains(t, err, "failed to connect to gRPC endpoint")
	assert.ErrorContains(t, err, "invalid URL escape")
}

func TestVanityRESTInvocationUsesExplicitHostAndPath(t *testing.T) {
	var host, path string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		host, path = r.Host, r.URL.Path
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"result":"fixture"}`)
	}))
	t.Cleanup(server.Close)
	c, err := client.NewClient(&client.Config{AuthType: client.AuthTypeBearer, Token: "fixture-token", BaseHTTPURL: server.URL, BaseInvokeURL: server.URL, BaseGRPCURL: "127.0.0.1:1"})
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, c.Close()) })
	require.NoError(t, invokeViaREST(context.Background(), c, &InvokeConfig{VanityHost: "gateway.example.invalid", Path: "/infer", RequestBody: map[string]interface{}{"fixture": true}}))
	assert.Equal(t, "gateway.example.invalid", host)
	assert.Equal(t, "/infer", path)
}

// Keep production constructors available after TestMain installs its safe defaults.
var originalInotifyFactoryForUT = newInotifyProberForSelfHosted
var originalValidatorFactoryForUT = newClusterValidatorForSelfHosted
var originalStaleNamespaceFactoryForUT = newStaleNamespaceProberForSelfHosted
var originalRegistryFactoryForUT = newRegistryCredentialCheckerForSelfHosted
var originalUpPreflightForUT = runUpPreflight

func TestAdminCommandsRejectMissingTokenAndSecretFile(t *testing.T) {
	isolateViperConfig(t)
	configureAdminTest(t, "http://api.example.invalid")
	previousAccounts, previousSecret := accountUpdateFlags, secretUpdateFlags
	t.Cleanup(func() { accountUpdateFlags, secretUpdateFlags = previousAccounts, previousSecret })
	command := newAccountsUpdateTestCmd(t)
	require.NoError(t, command.Flags().Set("name", "fixture"))
	viper.Set("token", "")
	viper.Set("api_key", "fixture-key")
	require.ErrorContains(t, runAccountsUpdate(command, nil), "admin commands require NVCF_TOKEN")
	viper.Set("token", "fixture-token")
	secretUpdateFlags.inputFile = filepath.Join(t.TempDir(), "absent.json")
	secretUpdateFlags.secretsJSON = ""
	for _, run := range []func(*cobra.Command, []string) error{runSecretsUpdateFunction, runSecretsUpdateTelemetry} {
		require.ErrorIs(t, run(&cobra.Command{}, nil), os.ErrNotExist)
	}
}

func TestOIDCParsingAndICMSDerivationRejectInvalidURLs(t *testing.T) {
	require.False(t, supportsDirectOIDCDiscovery("%"))
	require.False(t, supportsDirectOIDCDiscovery("https:///fixture"))
	_, err := resolveOIDCJWKSURL("%", "/keys")
	require.ErrorContains(t, err, "invalid URL escape")
	_, _, _, err = fetchClusterJWKS(&client.Config{}, "%")
	require.ErrorContains(t, err, "manual OIDC issuer fetch failed")
	base := "https://api.fixture.invalid"
	want, ok := deriveICMSFromAPI(base)
	require.True(t, ok)
	require.Equal(t, want, getICMSURL(&cobra.Command{}, &client.Config{BaseHTTPURL: base}))
}

type adminTokenReadFailure struct{ closed bool }

func (*adminTokenReadFailure) Read([]byte) (int, error) { return 0, io.ErrUnexpectedEOF }
func (b *adminTokenReadFailure) Close() error           { b.closed = true; return nil }

func TestAdminTokenGenerationPreservesTransportAndReadFailures(t *testing.T) {
	for _, readFailure := range []bool{false, true} {
		t.Run(fmt.Sprint(readFailure), func(t *testing.T) {
			isolateViperConfig(t)
			configureAdminTest(t, "http://api.example.invalid")
			t.Setenv("api_keys_admin_service_url", "http://keys.example.invalid")
			viper.Set("api_keys_admin_service_url", "http://keys.example.invalid")
			previous := http.DefaultTransport
			t.Cleanup(func() { http.DefaultTransport = previous })
			cause := errors.New("fixture admin-token transport failure")
			bodies := []*adminTokenReadFailure{}
			calls := 0
			http.DefaultTransport = getHTTPStringRoundTripper(func(r *http.Request) (*http.Response, error) {
				calls++
				assert.Equal(t, "/v1/admin/keys", r.URL.Path)
				if !readFailure {
					return nil, cause
				}
				body := &adminTokenReadFailure{}
				bodies = append(bodies, body)
				return &http.Response{StatusCode: http.StatusCreated, Header: make(http.Header), Body: body, Request: r}, nil
			})
			_, _, err := generateAdminTokenViaAPI(&client.Config{})
			if readFailure {
				require.ErrorIs(t, err, io.ErrUnexpectedEOF)
			} else {
				require.ErrorIs(t, err, cause)
			}
			err = runInit(&cobra.Command{}, nil)
			require.ErrorContains(t, err, "failed to generate admin token")
			assert.Equal(t, 2, calls)
			for _, body := range bodies {
				assert.True(t, body.closed)
			}
		})
	}
}

func TestInitRetainsAdminTokenExpiration(t *testing.T) {
	isolateViperConfig(t)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusCreated)
		_, _ = io.WriteString(w, `{"value":"fixture-token","expires_at":"2030-01-02T03:04:05Z"}`)
	}))
	t.Cleanup(server.Close)
	configureAdminTest(t, server.URL)
	t.Setenv("api_keys_admin_service_url", server.URL)
	viper.Set("api_keys_admin_service_url", server.URL)
	require.NoError(t, runInit(&cobra.Command{}, nil))
	require.Equal(t, "fixture-token", GetCurrentState().Token)
	require.Equal(t, time.Date(2030, 1, 2, 3, 4, 5, 0, time.UTC), GetCurrentState().TokenExpiration)
}

func TestInitConfigReportsFixtureReadResults(t *testing.T) {
	for _, valid := range []bool{false, true} {
		t.Run(fmt.Sprint(valid), func(t *testing.T) {
			isolateViperConfig(t)
			previousConfig, previousStderr := cfgFile, os.Stderr
			output, err := os.CreateTemp(t.TempDir(), "stderr")
			require.NoError(t, err)
			t.Cleanup(func() { cfgFile, os.Stderr = previousConfig, previousStderr; require.NoError(t, output.Close()) })
			os.Stderr = output
			cfgFile = filepath.Join(t.TempDir(), "config.yaml")
			body := "["
			if valid {
				body = "debug: true\n"
			}
			require.NoError(t, os.WriteFile(cfgFile, []byte(body), 0o600))
			initConfig()
			_, err = output.Seek(0, io.SeekStart)
			require.NoError(t, err)
			text, err := io.ReadAll(output)
			require.NoError(t, err)
			if valid {
				assert.Contains(t, string(text), "Using config file:")
			} else {
				assert.Contains(t, string(text), "Error reading config file:")
			}
		})
	}
}

func TestCommandsRejectMissingAuthenticationBeforeOtherInputs(t *testing.T) {
	for name, run := range map[string]func(*cobra.Command, []string) error{
		"cluster groups": runClusterList, "cluster register": runClusterRegister, "cluster rotate": runClusterRotate, "cluster delete": runClusterDelete,
		"deployment get": runDeployGet, "deployment remove": runDeployRemove, "registry list": runListRegistryCredentials, "registry add": runAddRegistryCredential,
		"registry get": runGetRegistryCredential, "recognized registries": runListRecognizedRegistries, "API key generation": runAPIKeyGenerate,
	} {
		t.Run(name, func(t *testing.T) {
			isolateViperConfig(t)
			configureAdminTest(t, "http://api.example.invalid")
			for _, key := range []string{"token", "api_key", "oauth2_client_id", "oauth2_client_secret", "oauth2_token_endpoint"} {
				viper.Set(key, "")
				t.Setenv("NVCF_"+strings.ToUpper(key), "")
			}
			want := "missing authentication credentials"
			if name == "cluster groups" {
				// cluster list also accepts an ICMS API key, so its error names both credentials.
				want = "no credential for ICMS cluster listing"
			}
			require.ErrorContains(t, run(&cobra.Command{}, []string{"fixture"}), want)
		})
	}
}

func TestSelfHostedFactoriesReportInvalidLocalTrust(t *testing.T) {
	file := filepath.Join(t.TempDir(), "kubeconfig")
	body := "apiVersion: v1\nkind: Config\nclusters:\n- name: fixture\n  cluster:\n    server: https://127.0.0.1:1\n    certificate-authority-data: " + base64.StdEncoding.EncodeToString([]byte("invalid PEM")) + "\ncontexts:\n- name: fixture\n  context:\n    cluster: fixture\n    user: fixture\ncurrent-context: fixture\nusers:\n- name: fixture\n  user: {}\n"
	require.NoError(t, os.WriteFile(file, []byte(body), 0o600))
	t.Setenv("KUBECONFIG", file)
	_, err := originalInotifyFactoryForUT("fixture-image")(context.Background(), "fixture")
	require.ErrorContains(t, err, "building kubernetes client")
	result := originalValidatorFactoryForUT()(context.Background(), selfhosted.ClusterValidatorParams{KubeContext: "fixture"})
	require.ErrorContains(t, result.Err, "building kubernetes client")
	_, err = originalStaleNamespaceFactoryForUT()(context.Background(), "fixture", []string{"fixture"})
	require.ErrorContains(t, err, "client")
	checker := originalRegistryFactoryForUT()
	require.NotNil(t, checker)
	err = checker(context.Background(), "123456789012.dkr.ecr.us-west-2.amazonaws.com", "fixture", false, false)
	require.ErrorContains(t, err, "ECR")
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	require.Empty(t, originalUpPreflightForUT(ctx, selfhosted.PreflightConfig{LocalOnly: true}))
}

func TestSelfHostedCommandsRejectConflictingOutputFlags(t *testing.T) {
	oldJSON, oldPlain := selfHostedJSON, selfHostedPlain
	t.Cleanup(func() { selfHostedJSON, selfHostedPlain = oldJSON, oldPlain })
	selfHostedJSON, selfHostedPlain = true, true
	command := &cobra.Command{}
	command.SetContext(context.Background())
	require.ErrorContains(t, runSelfHostedUp(command, nil), "mutually exclusive")
	command.SetContext(nil)
	require.ErrorContains(t, runDown(command), "mutually exclusive")
}

func TestSelfHostedPathAndConfigurationFallbacks(t *testing.T) {
	isolateViperConfig(t)
	previousEnv, previousStack := selfHostedEnv, selfHostedComputePlaneStack
	t.Cleanup(func() { selfHostedEnv, selfHostedComputePlaneStack = previousEnv, previousStack })
	t.Setenv("NVCF_STACK_ENV", "")
	t.Setenv("stack_env", "")
	selfHostedEnv = ""
	require.Equal(t, "local", resolveStackEnv())
	require.Empty(t, localStackDir(filepath.Join(t.TempDir(), "absent")))
	root := filepath.Join(t.TempDir(), "fixture-stack")
	require.NoError(t, os.Mkdir(root, 0o700))
	t.Chdir(root)
	require.Contains(t, checkoutStackDirs("fixture-stack"), root)
	t.Setenv("cluster_validator_tolerations", "")
	viper.Set("cluster_validator_tolerations", []string{" ", ",fixture:NoSchedule,"})
	tolerations, err := configuredValidatorTolerations()
	require.NoError(t, err)
	require.Len(t, tolerations, 1)
	require.Equal(t, "fixture", tolerations[0].Key)
	viper.Set("fixture_key", " value ")
	require.Equal(t, "value", configValue("fixture_key"))
	require.False(t, onNVIDIAHostedNVCF("%"))
	var output bytes.Buffer
	printInterruptCleanup(&output, nil)
	require.Empty(t, output.String())
}

func TestFunctionAndDeploymentCommandsRejectClientConfigurationBeforeHTTP(t *testing.T) {
	for name, run := range map[string]func(*cobra.Command, []string) error{
		"function create": runCreate, "function delete": runDelete, "function invoke": runInvoke, "function update": runUpdate,
		"deployment create": runDeployCreate, "deployment update": runDeployUpdate,
	} {
		for _, badGRPC := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/bad-grpc=%t", name, badGRPC), func(t *testing.T) {
				isolateViperConfig(t)
				calls := 0
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { calls++; w.WriteHeader(http.StatusInternalServerError) }))
				t.Cleanup(server.Close)
				configureAdminTest(t, server.URL)
				oldCreate, oldDelete, oldInvoke, oldUpdate, oldDeploy, oldDeployUpdate := createFlags, deleteFlags, invokeFlags, updateFlags, deployFlags, deployUpdateFlags
				t.Cleanup(func() {
					createFlags, deleteFlags, invokeFlags, updateFlags, deployFlags, deployUpdateFlags = oldCreate, oldDelete, oldInvoke, oldUpdate, oldDeploy, oldDeployUpdate
				})
				input := filepath.Join(t.TempDir(), "request.json")
				require.NoError(t, os.WriteFile(input, []byte(`{"name":"fixture","inferenceUrl":"/infer","inferencePort":8080,"functionId":"function","versionId":"version","requestBody":{},"tags":["fixture"],"gpu":"H100","instanceType":"fixture","minInstances":1,"deploymentSpecifications":[{"gpu":"H100","instanceType":"fixture","minInstances":1,"maxInstances":1}]}`), 0o600))
				createFlags.inputFile, deleteFlags.inputFile, invokeFlags.inputFile, updateFlags.inputFile, deployFlags.inputFile, deployUpdateFlags.inputFile = input, input, input, input, input, input
				invokeFlags.useGRPC = false
				want := "missing authentication credentials"
				if badGRPC {
					viper.Set("grpc_url", "%")
					t.Setenv("NVCF_GRPC_URL", "%")
					want = "invalid URL escape"
				} else {
					for _, key := range []string{"token", "api_key", "oauth2_client_id", "oauth2_client_secret", "oauth2_token_endpoint"} {
						viper.Set(key, "")
						t.Setenv("NVCF_"+strings.ToUpper(key), "")
					}
				}
				err := run(&cobra.Command{}, nil)
				require.ErrorContains(t, err, want)
				assert.Zero(t, calls)
			})
		}
	}
}

func TestCommandsRejectMalformedGRPCTargetBeforeHTTP(t *testing.T) {
	for name, run := range map[string]func(*cobra.Command, []string) error{
		"function secrets":      runSecretsUpdateFunction,
		"telemetry secrets":     runSecretsUpdateTelemetry,
		"function queues":       runQueuesFunction,
		"version queues":        runQueuesVersion,
		"cluster groups":        runClusterList,
		"registry list":         runListRegistryCredentials,
		"registry add":          runAddRegistryCredential,
		"recognized registries": runListRecognizedRegistries,
		"deployment get":        runDeployGet,
		"deployment remove":     runDeployRemove,
	} {
		t.Run(name, func(t *testing.T) {
			isolateViperConfig(t)
			calls := 0
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { calls++; w.WriteHeader(http.StatusInternalServerError) }))
			t.Cleanup(server.Close)
			configureAdminTest(t, server.URL)
			t.Setenv("NVCF_GRPC_URL", "%")
			viper.Set("grpc_url", "%")
			oldGet, oldFunction, oldVersion := deployGetFlags, deployRemoveFunctionID, deployRemoveVersionID
			t.Cleanup(func() {
				deployGetFlags, deployRemoveFunctionID, deployRemoveVersionID = oldGet, oldFunction, oldVersion
			})
			deployGetFlags.functionID, deployGetFlags.versionID = "function", "version"
			deployRemoveFunctionID, deployRemoveVersionID = "function", "version"
			err := run(&cobra.Command{}, nil)
			require.ErrorContains(t, err, "failed to create")
			assert.ErrorContains(t, err, "invalid URL escape")
			assert.Zero(t, calls, "invalid gRPC configuration must fail before HTTP")
		})
	}
}

func TestQueueCommandsPreserveHTTPFailuresAndJSONResponse(t *testing.T) {
	for _, version := range []bool{false, true} {
		for _, status := range []int{http.StatusOK, http.StatusServiceUnavailable} {
			t.Run(fmt.Sprintf("version=%t/status=%d", version, status), func(t *testing.T) {
				isolateViperConfig(t)
				oldFlags, oldJSON := queueFlags, jsonOutput
				t.Cleanup(func() { queueFlags, jsonOutput = oldFlags, oldJSON })
				queueFlags.ncaId, queueFlags.functionId, queueFlags.versionId = "account", "function", "version"
				jsonOutput = true
				calls := 0
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					calls++
					assert.Equal(t, http.MethodGet, r.Method)
					assert.Contains(t, r.URL.Path, "function")
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(status)
					_, _ = io.WriteString(w, `{"functionId":"function","queues":[]}`)
				}))
				t.Cleanup(server.Close)
				configureAdminTest(t, server.URL)
				var runErr error
				output := captureStdout(t, func() {
					if version {
						runErr = runQueuesVersion(&cobra.Command{}, nil)
					} else {
						runErr = runQueuesFunction(&cobra.Command{}, nil)
					}
				})
				if status == http.StatusOK {
					require.NoError(t, runErr)
					assert.True(t, json.Valid([]byte(output)), output)
					assert.Contains(t, output, `"functionId": "function"`)
				} else {
					require.ErrorContains(t, runErr, "failed to get queue details")
					assert.ErrorContains(t, runErr, "503")
				}
				assert.Equal(t, 1, calls)
			})
		}
	}
}

// isolateViperConfig preserves defaults and environment bindings as well as values.
// These tests mutate the package singleton and must not run in parallel.
func isolateViperConfig(t *testing.T) {
	t.Helper()
	original := viper.GetViper()
	viper.Reset()
	t.Cleanup(func() { *viper.GetViper() = *original })
}

func TestControlPlaneProfileCommandRejectsInvalidModeAndMissingFile(t *testing.T) {
	oldRequire, oldFile := controlPlaneProfileValidateRequire, controlPlaneProfileValidateFile
	t.Cleanup(func() { controlPlaneProfileValidateRequire, controlPlaneProfileValidateFile = oldRequire, oldFile })
	controlPlaneProfileValidateRequire = "unsupported"
	cmd := &cobra.Command{}
	cmd.SetOut(io.Discard)
	require.ErrorContains(t, runControlPlaneProfileValidate(cmd, nil), "--require must be")
	controlPlaneProfileValidateRequire = ""
	controlPlaneProfileValidateFile = filepath.Join(t.TempDir(), "missing.yaml")
	err := runControlPlaneProfileValidate(cmd, nil)
	require.ErrorIs(t, err, os.ErrNotExist)
	assert.ErrorContains(t, err, "read control-plane profile")
	got, err := parseControlPlaneProfileRequireMode("")
	require.NoError(t, err)
	assert.Equal(t, controlplaneprofile.RequireAny, got)
}

func TestControlPlaneProfileExportReportsStackAndWriteFailures(t *testing.T) {
	for _, mode := range []string{"stack missing", "values malformed"} {
		t.Run(mode, func(t *testing.T) {
			r := newIsolatedUpRun(t)
			if mode == "stack missing" {
				selfHostedControlPlaneStack = filepath.Join(t.TempDir(), "missing")
			} else {
				require.NoError(t, os.WriteFile(filepath.Join(selfHostedControlPlaneStack, "environments", "base.yaml"), []byte("["), 0o600))
			}
			err := runControlPlaneProfileExport(r.c, nil)
			require.Error(t, err)
			if mode == "stack missing" {
				assert.ErrorContains(t, err, "missing helmfile.d")
			} else {
				assert.ErrorContains(t, err, "writing control-plane profile")
			}
		})
	}
}

func TestDeleteClientRequiresCredentialsOutsideClusterMode(t *testing.T) {
	isolateViperConfig(t)
	configureAdminTest(t, "http://api.example.invalid")
	viper.Set("token", "")
	viper.Set("api_key", "")
	viper.Set("oauth2_client_id", "fixture-client")
	viper.Set("oauth2_client_secret", "fixture-secret")
	viper.Set("oauth2_token_endpoint", "https://oauth.example.invalid/token")
	got, err := loadDeleteClientConfig()
	require.Nil(t, got)
	require.ErrorContains(t, err, "NVCF_TOKEN or NVCF_API_KEY")
}

func TestJSONOutputPreservesEncodingFailure(t *testing.T) {
	err := OutputJSON(make(chan int))
	var unsupported *json.UnsupportedTypeError
	require.ErrorAs(t, err, &unsupported)
	assert.ErrorContains(t, err, "failed to marshal JSON output")
}

func TestClusterUtilityDecodingAndNamespaceErrors(t *testing.T) {
	got, err := decodeBase64("Zml4dHVyZQ==")
	require.NoError(t, err)
	require.Equal(t, "fixture", got)
	_, err = decodeBase64("!")
	require.ErrorContains(t, err, "failed to decode")
	bin := t.TempDir()
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	for _, fail := range []bool{false, true} {
		script := "#!/bin/sh\nexit 0\n"
		if fail {
			script = "#!/bin/sh\nexit 1\n"
		}
		require.NoError(t, os.WriteFile(filepath.Join(bin, "kubectl"), []byte(script), 0700))
		err = checkNamespaceExists(&client.Config{Debug: true}, "fixture")
		if fail {
			require.ErrorContains(t, err, "namespace 'fixture' does not exist")
		} else {
			require.NoError(t, err)
		}
	}
}

func TestTelemetryRequestRejectsInvalidInputsBeforeConnecting(t *testing.T) {
	resetTelemetryFlags(t)
	for _, field := range []string{"provider", "protocol", "types", "name", "endpoint", "secret-file"} {
		t.Run(field, func(t *testing.T) {
			telemetryCreateFlags.provider = "GRAFANA_CLOUD"
			telemetryCreateFlags.protocol = "HTTP"
			telemetryCreateFlags.types = []string{"LOGS"}
			telemetryCreateFlags.name = "fixture"
			telemetryCreateFlags.endpoint = "https://otlp.fixture.invalid"
			telemetryCreateFlags.secret = `{"instanceId":"1","apiKey":"dummy"}`
			telemetryCreateFlags.secretFile = ""
			switch field {
			case "provider":
				telemetryCreateFlags.provider = "bad"
			case "protocol":
				telemetryCreateFlags.protocol = "bad"
			case "types":
				telemetryCreateFlags.types = []string{"bad"}
			case "name":
				telemetryCreateFlags.name = " "
			case "endpoint":
				telemetryCreateFlags.endpoint = " "
			case "secret-file":
				telemetryCreateFlags.secret = ""
				telemetryCreateFlags.secretFile = filepath.Join(t.TempDir(), "missing")
			}
			_, err := buildTelemetryRequest()
			require.Error(t, err)
		})
	}
}

func TestTelemetryCommandHTTPFailureBranches(t *testing.T) {
	const collection = "/v2/nvcf/telemetries"
	const details = collection + "/tel-1"
	for _, tc := range []struct {
		action       string
		wantRequests []string
		wantError    string
		httpFailure  bool
	}{
		{action: "create", wantRequests: []string{"POST " + collection}, wantError: "failed to create telemetry", httpFailure: true},
		{action: "list", wantRequests: []string{"GET " + collection}, wantError: "failed to list telemetries", httpFailure: true},
		{action: "get", wantRequests: []string{"GET " + details}, wantError: "failed to get telemetry", httpFailure: true},
		{action: "delete lookup", wantRequests: []string{"GET " + details}, wantError: "failed to get telemetry for confirmation", httpFailure: true},
		{action: "delete", wantRequests: []string{"DELETE " + details}, wantError: "failed to delete telemetry", httpFailure: true},
		{action: "update lookup", wantRequests: []string{"GET " + details}, wantError: "failed to get telemetry", httpFailure: true},
		{action: "update", wantRequests: []string{"GET " + details, "PUT /v2/nvcf/secrets/telemetries/tel-1"}, wantError: "failed to update telemetry secret", httpFailure: true},
		{action: "empty list", wantRequests: []string{"GET " + collection}},
		{action: "get json", wantRequests: []string{"GET " + details}},
		{action: "delete eof", wantRequests: []string{"GET " + details}, wantError: "failed to read confirmation"},
		{action: "secret read", wantError: "failed to read secret from file"},
	} {
		t.Run(tc.action, func(t *testing.T) {
			resetTelemetryFlags(t)
			requests := make(chan string, 8)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				requests <- r.Method + " " + r.URL.Path
				w.Header().Set("Content-Type", "application/json")
				if tc.action == "empty list" {
					_, _ = w.Write([]byte(`{"telemetries":[]}`))
					return
				}
				if tc.action == "get json" || tc.action == "delete eof" || (tc.action == "update" && r.Method == http.MethodGet) {
					_, _ = w.Write([]byte(`{"telemetry":` + telemetryFixture + `}`))
					return
				}
				w.WriteHeader(http.StatusForbidden)
				_, _ = w.Write([]byte(`{"error":"fixture denied"}`))
			}))
			t.Cleanup(srv.Close)
			configureAdminTest(t, srv.URL)
			telemetryCreateFlags.provider = "GRAFANA_CLOUD"
			telemetryCreateFlags.protocol = "HTTP"
			telemetryCreateFlags.types = []string{"LOGS"}
			telemetryCreateFlags.name = "fixture"
			telemetryCreateFlags.endpoint = "https://otlp.fixture.invalid"
			telemetryCreateFlags.secret = `{"instanceId":"1","apiKey":"dummy"}`
			telemetryCreateFlags.secretFile = ""
			telemetrySecretFlags.secret = telemetryCreateFlags.secret
			telemetrySecretFlags.secretFile = ""
			telemetryDeleteFlags.force = tc.action == "delete"
			telemetryStdin = strings.NewReader("")
			var err error
			switch tc.action {
			case "create":
				err = runTelemetryCreate(&cobra.Command{}, nil)
			case "list", "empty list":
				err = runTelemetryList(&cobra.Command{}, nil)
			case "get", "get json":
				if tc.action == "get json" {
					withTelemetryJSONOutput(t)
				}
				err = runTelemetryGet(&cobra.Command{}, []string{"tel-1"})
			case "delete lookup", "delete", "delete eof":
				err = runTelemetryDelete(&cobra.Command{}, []string{"tel-1"})
			default:
				if tc.action == "secret read" {
					telemetrySecretFlags.secret = ""
					telemetrySecretFlags.secretFile = filepath.Join(t.TempDir(), "missing")
				}
				err = runTelemetryUpdateSecret(&cobra.Command{}, []string{"tel-1"})
			}
			var observed []string
			for len(requests) > 0 {
				observed = append(observed, <-requests)
			}
			assert.Equal(t, tc.wantRequests, observed)
			if tc.wantError == "" {
				require.NoError(t, err)
			} else {
				require.ErrorContains(t, err, tc.wantError)
			}
			if tc.httpFailure {
				require.ErrorContains(t, err, "API error 403")
				require.ErrorContains(t, err, "fixture denied")
			} else if tc.action == "secret read" {
				require.ErrorIs(t, err, os.ErrNotExist)
			} else if tc.action == "delete eof" {
				require.ErrorIs(t, err, io.EOF)
			}
		})
	}
}

func TestClusterIdentityConfigurationErrorAndContext(t *testing.T) {
	old := loadClusterIdentityConfig
	t.Cleanup(func() { loadClusterIdentityConfig = old })
	sentinel := errors.New("fixture config failure")
	loadClusterIdentityConfig = func() (*client.Config, error) { return nil, sentinel }
	_, err := clusterIdentityConfig("fixture")
	require.ErrorIs(t, err, sentinel)
	_, _, _, err = fetchClusterIdentity(context.Background(), "fixture")
	require.ErrorIs(t, err, sentinel)
	loadClusterIdentityConfig = func() (*client.Config, error) { return &client.Config{}, nil }
	cfg, err := clusterIdentityConfig("fixture")
	require.NoError(t, err)
	require.Equal(t, "fixture", cfg.KubeContext)
}

func TestControlPlaneProfileInputFailures(t *testing.T) {
	configureAdminTest(t, "http://127.0.0.1:1")
	ok, err := shouldSourceControlPlaneRootCA("", "local")
	require.NoError(t, err)
	require.True(t, ok)
	domain, err := loadControlPlaneStackDomain("", "local")
	require.NoError(t, err)
	require.Empty(t, domain)
	for _, content := range []string{"[", "directory"} {
		stack := t.TempDir()
		env := filepath.Join(stack, "environments")
		require.NoError(t, os.MkdirAll(env, 0700))
		p := filepath.Join(env, "base.yaml")
		if content == "directory" {
			require.NoError(t, os.Mkdir(p, 0700))
		} else {
			require.NoError(t, os.WriteFile(p, []byte(content), 0600))
		}
		_, err = loadControlPlaneStackDomain(stack, "local")
		require.Error(t, err)
		_, err = shouldSourceControlPlaneRootCA(stack, "local")
		require.Error(t, err)
		_, err = writeControlPlaneProfile(controlPlaneProfileWriteRequest{StackPath: stack, Env: "local"})
		require.Error(t, err)
		_, err = writeControlPlaneProfile(controlPlaneProfileWriteRequest{StackPath: stack, StackDomain: "fixture", Env: "local", SourceRootCA: true})
		require.Error(t, err)
	}
	old := fetchControlPlaneRootCAPEM
	t.Cleanup(func() { fetchControlPlaneRootCAPEM = old })
	fetchControlPlaneRootCAPEM = func(context.Context, string) (string, error) { return "", errors.New("fixture root CA") }
	_, err = writeControlPlaneProfile(controlPlaneProfileWriteRequest{StackDomain: "fixture", SourceRootCA: true})
	require.ErrorContains(t, err, "fixture root CA")
	_, err = writeControlPlaneProfile(controlPlaneProfileWriteRequest{StackDomain: "fixture", RootCAPEM: "bad certificate"})
	require.ErrorContains(t, err, "fingerprinting")
	require.Empty(t, hostnameFromURL("%"))
	require.Equal(t, "localhost", domainFromHost(""))
	require.Equal(t, "fixture", domainFromHost("fixture"))
	for _, pair := range [][2]string{{"NVCF_ICMS_URL", "http://sis.fixture"}, {"NVCF_SIS_URL", "http://sis.fixture"}} {
		t.Run(pair[0], func(t *testing.T) {
			t.Setenv("NVCF_ICMS_URL", "")
			t.Setenv("NVCF_SIS_URL", "")
			t.Setenv(pair[0], pair[1])
			require.Equal(t, pair[1], resolveProfileICMSURL("", "local", ""))
		})
	}
	for _, key := range []string{"NVCF_BASE_GRPC_URL", "NVCF_GRPC_URL"} {
		t.Run(key, func(t *testing.T) {
			t.Setenv("NVCF_BASE_GRPC_URL", "")
			t.Setenv(key, "grpc.fixture:443")
			require.Equal(t, "grpc.fixture:443", resolveProfileGatewayGRPCURL("local", ""))
		})
	}
	viper.Set("base_http_url", "http://api.fixture:8080")
	viper.Set("icms_url", "")
	require.NotEmpty(t, resolveProfileICMSURL("", "local", ""))
	require.NotEmpty(t, controlPlaneRootPKIPath())
	require.Equal(t, "fixture", controlPlaneRootCAOpenBaoConfig("fixture").KubeContext)
}

type fixtureBrokenReader struct{}

func (fixtureBrokenReader) Read([]byte) (int, error) { return 0, errors.New("fixture input failure") }

func TestMaintenanceCommandConstructionAndConfirmationFailures(t *testing.T) {
	old := newAgentMaintainer
	t.Cleanup(func() { newAgentMaintainer = old })
	resetMaintenanceFlags(t)
	for _, action := range []string{"drain", "kill", "kill all"} {
		for _, mode := range []string{"factory", "resolve", "read", "mismatch"} {
			t.Run(action+"/"+mode, func(t *testing.T) {
				fake := &fakeMaintainer{killResult: &clusteragent.KillResult{Affected: []clusteragent.KilledRequest{{Name: "fixture"}}}}
				if mode == "resolve" {
					fake.resolveErr = errors.New("fixture resolution")
				}
				newAgentMaintainer = func(*cobra.Command) (clusteragent.AgentMaintainer, error) {
					if mode == "factory" {
						return nil, errors.New("fixture factory")
					}
					return fake, nil
				}
				cmd := &cobra.Command{}
				cmd.SetIn(fixtureBrokenReader{})
				cmd.SetOut(io.Discard)
				cmd.SetErr(io.Discard)
				cmd.Flags().String(flagExpectClusterID, "", "")
				if mode == "mismatch" {
					require.NoError(t, cmd.Flags().Set(flagExpectClusterID, "different"))
				}
				var err error
				switch action {
				case "drain":
					err = runDrainCommon(cmd, true)
				case "kill":
					err = runClusterAgentKillFunction(cmd, []string{"f", "v"})
				case "kill all":
					err = runClusterAgentKillAll(cmd, nil)
				}
				require.Error(t, err)
			})
		}
	}
	cmd := &cobra.Command{}
	cmd.SetIn(fixtureBrokenReader{})
	cmd.SetOut(io.Discard)
	_, err := confirmSimple(cmd, "fixture", false)
	require.Error(t, err)
	_, err = confirmTypeIn(cmd, "fixture", "cluster", "", false)
	require.Error(t, err)
	sentinel := errors.New("fixture failure")
	require.ErrorIs(t, finishDrain(cmd, nil, true, sentinel), sentinel)
	require.ErrorIs(t, finishKill(cmd, nil, sentinel), sentinel)
	var output bytes.Buffer
	cmd.SetOut(&output)
	printDrainResult(cmd, &clusteragent.DrainResult{ConfigChanged: false}, true)
	require.Contains(t, output.String(), "no change")
	printDrainResult(cmd, &clusteragent.DrainResult{ConfigChanged: true, RolloutComplete: true}, true)
	require.Contains(t, output.String(), "rollout complete")
	printKillResult(cmd, &clusteragent.KillResult{Reason: "fixture reason"})
	require.Contains(t, output.String(), "fixture reason")
}

func TestFunctionConfigValidationAndConversionErrors(t *testing.T) {
	oldCreate, oldUpdate := createFlags, updateFlags
	t.Cleanup(func() { createFlags, updateFlags = oldCreate, oldUpdate })
	for _, cfg := range []*CreateConfig{{}, {Name: "fixture"}, {Name: "fixture", InferenceURL: "/infer"}} {
		require.Error(t, validateCreateConfig(cfg))
	}
	for _, cfg := range []*UpdateConfig{{}, {FunctionID: "f"}} {
		require.Error(t, validateUpdateConfig(cfg))
	}
	_, err := parsePerAccountPriorities(make([]string, 65))
	require.Error(t, err)
	_, err = parseLLMModelStrings([]string{"bad"})
	require.Error(t, err)
	for _, field := range []string{"llm-model", "resources"} {
		cmd := &cobra.Command{}
		cmd.Flags().StringArray(field, nil, "")
		require.NoError(t, cmd.Flags().Set(field, "bad"))
		createFlags.inputFile = ""
		createFlags.llmModels = []string{"bad"}
		createFlags.resources = []string{"bad"}
		_, err = loadCreateConfig(cmd)
		require.Error(t, err)
	}
	cmd := &cobra.Command{}
	cmd.Flags().String("function-id", "", "")
	cmd.Flags().String("version-id", "", "")
	cmd.Flags().StringSlice("tags", nil, "")
	require.NoError(t, cmd.Flags().Set("function-id", "f"))
	require.NoError(t, cmd.Flags().Set("version-id", "v"))
	require.NoError(t, cmd.Flags().Set("tags", "fixture"))
	updateFlags.inputFile = ""
	updateFlags.functionID = "f"
	updateFlags.versionID = "v"
	updateFlags.tags = []string{"fixture"}
	cfg, err := loadUpdateConfig(cmd)
	require.NoError(t, err)
	require.Equal(t, "f", cfg.FunctionID)
	require.Equal(t, "v", cfg.VersionID)
	require.Equal(t, []string{"fixture"}, cfg.Tags)
	cmd.Flags().StringArray("llm-model-update", nil, "")
	require.NoError(t, cmd.Flags().Set("llm-model-update", "bad"))
	updateFlags.llmModelUpdates = []string{"bad"}
	_, err = loadUpdateConfig(cmd)
	require.Error(t, err)
	for _, field := range []string{"Models", "Resources", "Secrets", "Priority"} {
		input := &CreateConfig{}
		switch field {
		case "Models":
			input.Models = []ArtifactConfig{{Name: "fixture", LLMConfig: &LLMConfigInput{}}}
		case "Resources":
			input.Resources = []ArtifactConfig{{Name: "fixture", LLMConfig: &LLMConfigInput{}}}
		case "Secrets":
			input.Secrets = []interface{}{"bad"}
		case "Priority":
			input.LLMInvocationConfig = &LLMInvocationConfigInput{Priority: &PriorityInput{PerAccountPriority: map[string]uint32{"account": 1}}}
		}
		_, _, err = buildCreateFunctionRequest(input)
		require.Error(t, err, field)
	}
	require.NotNil(t, rateLimitToClient(&CreateConfig{RateLimit: "10"}))
	require.NotNil(t, telemetriesToClient(&CreateConfig{LogsTelemetryId: "logs"}))
	require.Equal(t, "OPENAI", createAPIBodyFormat("OPENAI"))
	require.Error(t, writeJSONFile(filepath.Join(t.TempDir(), "bad.json"), make(chan int)))
	require.Error(t, validateInvokeConfig(&InvokeConfig{FunctionID: "f", VersionID: "v"}, false))
}

func TestComputePlaneLocalInputAndHandoffFailures(t *testing.T) {
	resetComputePlaneFlags(t)
	cmd := &cobra.Command{}
	cmd.SetOut(io.Discard)
	cmd.SetErr(io.Discard)
	computePlaneRegisterProfile = ""
	computePlaneRegisterClusterName = ""
	require.Error(t, runSelfHostedComputePlaneRegister(cmd, nil))
	computePlaneRegisterProfile = "fixture"
	require.Error(t, validateComputePlaneRegisterFlags())
	for _, body := range []string{"missing", "[", "{}"} {
		path := filepath.Join(t.TempDir(), "values")
		if body != "missing" {
			require.NoError(t, os.WriteFile(path, []byte(body), 0600))
		}
		computePlaneInstallValues = path
		computePlaneInstallClusterName = ""
		require.Error(t, runSelfHostedComputePlaneInstall(cmd, nil))
	}
	_, _, err := registrationValuesDir(filepath.Join(t.TempDir(), "missing"), "fixture")
	require.ErrorContains(t, err, "reading values file")
	values := filepath.Join(t.TempDir(), "values.yaml")
	require.NoError(t, os.WriteFile(values, []byte("clusterName: fixture\n"), 0600))
	t.Run("temp directory failure", func(t *testing.T) {
		t.Setenv("TMPDIR", filepath.Join(t.TempDir(), "missing"))
		_, _, err = registrationValuesDir(values, "fixture")
		require.ErrorContains(t, err, "staging values file")
	})
	computePlaneInstallValues = values
	selfHostedComputePlaneStack = filepath.Join(t.TempDir(), "missing")
	require.Error(t, runSelfHostedComputePlaneInstall(cmd, nil))
	stack := writeComputePlaneStackAt(t, t.TempDir())
	selfHostedComputePlaneStack = stack
	resolveSelfHostedHelmRuntimeMode = func(context.Context) (selfhosted.HelmRuntimeMode, error) { return "", errors.New("fixture runtime") }
	require.ErrorContains(t, runSelfHostedComputePlaneInstall(cmd, nil), "fixture runtime")
	computePlaneRegisterOutput = filepath.Join(t.TempDir(), "values.yaml")
	handoff, err := prepareComputePlaneRegisterHandoff(cmd, "fixture")
	require.NoError(t, err)
	require.Equal(t, computePlaneRegisterOutput, handoff.ValuesPath)
	selfHostedComputePlaneStack = t.TempDir()
	_, err = prepareComputePlaneRegisterHandoff(cmd, "fixture")
	require.Error(t, err)
	selfHostedComputePlaneStack = filepath.Join(t.TempDir(), "missing")
	_, err = prepareComputePlaneRegisterHandoff(cmd, "fixture")
	require.Error(t, err)
	_, _, err = loadControlPlaneProfileForComputeRegister(filepath.Join(t.TempDir(), "missing"), "fixture")
	require.Error(t, err)
	require.Empty(t, inferClusterNameFromValuesPath("README"))
	require.Equal(t, "''", shellQuote(""))
	for _, key := range []string{"NVCF_ICMS_URL", "NVCF_SIS_URL"} {
		t.Run(key, func(t *testing.T) {
			t.Setenv("NVCF_ICMS_URL", "")
			t.Setenv("NVCF_SIS_URL", " ")
			t.Setenv(key, "http://sis.fixture")
			require.Equal(t, "http://sis.fixture", computePlaneRegisterICMSURL(controlplaneprofile.ControlPlaneProfile{}, selfhosted.ControlPlaneProfileEndpointScopeSelection{}))
		})
	}
	require.Equal(t, selfhosted.HelmRuntimeHelm3Legacy, helmRuntimeModeFromPreflightResults(nil))
	require.Equal(t, selfhosted.HelmRuntimeHelm3Legacy, helmRuntimeModeFromPreflightResults([]selfhosted.CheckResult{{ID: "local-host-tools-helm-runtime", Passed: true, Detail: "unknown"}}))
}

func TestAPIKeyCommandsEmptyStateAndLocalStorageFailures(t *testing.T) {
	for _, mode := range []string{"show empty", "show corrupt", "clear empty", "clear empty json", "clear corrupt", "clear save failure", "generate invalid duration", "generate save failure", "refresh save failure", "refresh denied", "refresh corrupt"} {
		t.Run(mode, func(t *testing.T) {
			resetApikeyFlags(t)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if mode == "refresh denied" {
					w.WriteHeader(403)
					return
				}
				if r.URL.Path == "/v1/admin/keys" {
					_, _ = w.Write([]byte(`{"value":"fixture-token","expires_at":"` + time.Now().Add(time.Hour).UTC().Format(time.RFC3339) + `"}`))
					return
				}
				_, _ = w.Write([]byte(`{"value":"fixture-key"}`))
			}))
			defer srv.Close()
			configureApikeyTest(t, srv.URL)
			configureAdminTest(t, srv.URL)
			t.Setenv("api_keys_admin_service_url", srv.URL)
			path := filepath.Join(os.Getenv("HOME"), ".nvcf-cli.admin-test.state")
			clearForceBefore := clearForce
			t.Cleanup(func() { clearForce = clearForceBefore })
			clearForce = true
			if strings.Contains(mode, "corrupt") {
				require.NoError(t, os.WriteFile(path, []byte("{"), 0600))
			}
			if strings.Contains(mode, "save failure") {
				GetStateManagerForCurrentCommand().GetState().APIKey = "dummy-key"
				require.NoError(t, SaveStateForCurrentCommand())
				require.NoError(t, os.Mkdir(path+".tmp", 0700))
			}
			if mode == "clear empty json" {
				withTelemetryJSONOutput(t)
			}
			var err error
			switch {
			case strings.HasPrefix(mode, "show"):
				err = runShowAPIKey(nil, nil)
			case strings.HasPrefix(mode, "clear"):
				err = runClearAPIKey(nil, nil)
			case strings.HasPrefix(mode, "generate"):
				apikeyFor = "function"
				apikeyScopes = nil
				apikeyValidate = false
				apikeyExpiresIn = "24h"
				if mode == "generate invalid duration" {
					apikeyExpiresIn = "invalid"
				}
				err = runAPIKeyGenerate(nil, nil)
			default:
				err = runRefresh(nil, nil)
			}
			if mode == "clear save failure" || mode == "generate invalid duration" || mode == "refresh denied" || mode == "refresh corrupt" {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
			}
		})
	}
}

func TestAPIKeyClearAllEmptyAndLaterIssuerFailures(t *testing.T) {
	for _, mode := range []string{"empty", "empty json", "task list denied", "event list denied"} {
		t.Run(mode, func(t *testing.T) {
			calls := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls++
				if (mode == "task list denied" && calls == 2) || (mode == "event list denied" && calls == 3) {
					w.WriteHeader(403)
					return
				}
				_, _ = w.Write([]byte(`{"keys":[]}`))
			}))
			defer srv.Close()
			configureApikeyTest(t, srv.URL)
			configureAdminTest(t, srv.URL)
			if mode == "empty json" {
				withTelemetryJSONOutput(t)
			}
			err := runClearAllAPIKeys(nil, []string{"fixture-owner"})
			if strings.Contains(mode, "denied") {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
			}
		})
	}
}

func TestRegisteredClusterListRenderingAndConfigurationErrors(t *testing.T) {
	for _, mode := range []string{"human", "empty", "denied", "json writer", "no auth", "invalid client"} {
		t.Run(mode, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if mode == "denied" {
					w.WriteHeader(403)
					return
				}
				if mode == "empty" {
					_, _ = w.Write([]byte(`[]`))
					return
				}
				_, _ = w.Write([]byte(`[{"clusterId":"id","clusterName":"name","clusterStatus":"Ready","nvcaVersion":"1.0"}]`))
			}))
			defer server.Close()
			configureAdminTest(t, server.URL)
			cmd := &cobra.Command{}
			cmd.Flags().String(clusterFlagNcaID, "fixture", "")
			cmd.Flags().String("icms-url", server.URL, "")
			cmd.SetOut(io.Discard)
			if mode == "no auth" {
				viper.Set("token", "")
				viper.Set("api_key", "")
				viper.Set("oauth2_client_id", "")
				viper.Set("oauth2_client_secret", "")
			}
			if mode == "invalid client" {
				viper.Set("grpc_url", "passthrough:///")
				viper.Set("base_grpc_url", "passthrough:///")
			}
			if mode == "json writer" {
				withTelemetryJSONOutput(t)
				cmd.SetOut(fixtureBrokenWriter{})
			}
			err := runClusterListRegistered(cmd, nil)
			if mode == "human" || mode == "empty" {
				require.NoError(t, err)
			} else {
				require.Error(t, err)
			}
		})
	}
}

type fixtureBrokenWriter struct{}

func (fixtureBrokenWriter) Write([]byte) (int, error) { return 0, errors.New("fixture writer failure") }

func TestDumpOutputFailuresRemainVisible(t *testing.T) {
	resetDumpFlags(t)
	for _, mode := range []string{"archive open", "directory", "output open"} {
		t.Run(mode, func(t *testing.T) {
			dumpBundle = ""
			dumpOutputFile = ""
			cmd := &cobra.Command{}
			cmd.SetOut(io.Discard)
			switch mode {
			case "archive open":
				dumpBundle = filepath.Join(t.TempDir(), "missing", "bundle.tar.gz")
			case "directory":
				dumpBundle = filepath.Join(t.TempDir(), "file")
				require.NoError(t, os.WriteFile(dumpBundle, []byte("fixture"), 0600))
			case "output open":
				dumpOutputFile = filepath.Join(t.TempDir(), "missing", "output")
			}
			require.Error(t, writeDump(cmd, sampleDump(true)))
		})
	}
}

func TestClusterValidatorCommandFailures(t *testing.T) {
	old := newAgentValidator
	t.Cleanup(func() { newAgentValidator = old })
	for _, mode := range []string{"factory", "validate", "deployment", "failed deployment"} {
		t.Run(mode, func(t *testing.T) {
			fake := &fakeValidator{}
			switch mode {
			case "validate":
				fake.err = errors.New("fixture validate")
			case "deployment":
				fake.deployErr = errors.New("fixture deploy")
			case "failed deployment":
				fake.deployResult = &clusteragent.DeploymentValidation{Checks: []clusteragent.CheckResult{{Name: "fixture", Status: clusteragent.CheckFailed}}}
			}
			newAgentValidator = func(*cobra.Command) (clusteragent.AgentValidator, error) {
				if mode == "factory" {
					return nil, errors.New("fixture factory")
				}
				return fake, nil
			}
			cmd := &cobra.Command{}
			cmd.SetOut(io.Discard)
			if mode == "factory" || mode == "validate" {
				require.Error(t, runClusterAgentValidate(cmd, nil))
			}
			if mode != "validate" {
				require.Error(t, runClusterAgentValidateDeployment(cmd, []string{"f", "v"}))
			}
		})
	}
}

func TestRelativePathResolutionWhenWorkingDirectoryWasRemoved(t *testing.T) {
	resetComputePlaneFlags(t)
	cwd, err := os.Getwd()
	require.NoError(t, err)
	dir := t.TempDir()
	require.NoError(t, os.Chdir(dir))
	t.Cleanup(func() { require.NoError(t, os.Chdir(cwd)) })
	require.NoError(t, os.Remove(dir))
	require.Empty(t, localStackBinDir("relative"))
	require.Equal(t, "relative", resolveConfigFilePath("relative"))
	computePlaneInstallValues = "values"
	require.ErrorContains(t, runSelfHostedComputePlaneInstall(&cobra.Command{}, nil), "resolving values path")
	// An absolute stack remains readable; only the requested relative output fails.
	selfHostedComputePlaneStack = writeComputePlaneStackAt(t, t.TempDir())
	computePlaneRegisterOutput = "relative.yaml"
	_, err = prepareComputePlaneRegisterHandoff(&cobra.Command{}, "fixture")
	require.ErrorContains(t, err, "resolving output path")
}

func TestControlPlaneRootCALoaderUsesFixtureKubectl(t *testing.T) {
	original := fetchControlPlaneRootCAPEM
	bin := t.TempDir()
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	for _, mode := range []string{"certificate", "missing", "failure"} {
		body := "{\"data\":{\"certificate\":\"-----BEGIN CERTIFICATE-----\\nMIIB\\n-----END CERTIFICATE-----\\n\"}}"
		status := "200"
		if mode == "missing" {
			body = `{"errors":["no handler for route"]}`
			status = "404"
		}
		script := "#!/bin/sh\nprintf '%s\\n' '" + body + "' '__NVCF_HTTP_STATUS__:" + status + "' '__NVCF_HTTP_CONTENT_TYPE__:application/json'\n"
		if mode == "failure" {
			script = "#!/bin/sh\nexit 7\n"
		}
		require.NoError(t, os.WriteFile(filepath.Join(bin, "kubectl"), []byte(script), 0700))
		pem, err := original(context.Background(), "fixture")
		switch mode {
		case "certificate":
			require.NoError(t, err)
			require.Contains(t, pem, "BEGIN CERTIFICATE")
		case "missing":
			require.NoError(t, err)
			require.Empty(t, pem)
		default:
			require.Error(t, err)
		}
	}
}

func TestAPIKeyCommandsRejectMissingAuthBeforeNetwork(t *testing.T) {
	for _, action := range []string{"generate", "list", "delete", "revoke", "clear all"} {
		t.Run(action, func(t *testing.T) {
			requests := 0
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				requests++
				w.WriteHeader(http.StatusInternalServerError)
			}))
			t.Cleanup(server.Close)
			configureAdminTest(t, server.URL)
			resetApikeyFlags(t)
			apikeyExpiresIn = "1h"
			apikeyFor = "function"
			viper.Set("token", "")
			viper.Set("api_key", "")
			var err error
			switch action {
			case "generate":
				err = runAPIKeyGenerate(nil, nil)
			case "list":
				err = runListAPIKeys(nil, nil)
			case "delete":
				err = runDeleteAPIKey(nil, []string{"fixture"})
			case "revoke":
				err = runRevokeAPIKey(nil, []string{"fixture"})
			case "clear all":
				err = runClearAllAPIKeys(nil, nil)
			}
			require.ErrorContains(t, err, "missing authentication credentials")
			assert.Zero(t, requests, "missing credentials must be rejected before any request")
		})
	}
}

func TestDeleteCommandPositionalIDsAndCorruptStateFailures(t *testing.T) {
	old := deleteFlags
	t.Cleanup(func() { deleteFlags = old })
	for _, mode := range []string{"corrupt state", "missing input", "positional no auth", "positional bad client"} {
		t.Run(mode, func(t *testing.T) {
			configureAdminTest(t, "http://127.0.0.1:1")
			deleteFlags.inputFile = ""
			deleteFlags.functionID = ""
			deleteFlags.versionID = ""
			var args []string
			switch mode {
			case "corrupt state":
				require.NoError(t, os.WriteFile(filepath.Join(os.Getenv("HOME"), ".nvcf-cli.admin-test.state"), []byte("{"), 0600))
			case "missing input":
				deleteFlags.inputFile = filepath.Join(t.TempDir(), "missing")
			case "positional no auth":
				args = []string{"f", "v"}
				viper.Set("token", "")
				viper.Set("api_key", "")
			case "positional bad client":
				args = []string{"f", "v"}
				viper.Set("grpc_url", "passthrough:///")
				viper.Set("base_grpc_url", "passthrough:///")
			}
			require.Error(t, runDelete(&cobra.Command{}, args))
		})
	}
	env := containerEnvironmentToClient([]ContainerEnvironmentEntry{{Key: "FIXTURE", Value: "value"}})
	require.Len(t, env, 1)
	require.Equal(t, "FIXTURE", env[0].Key)
}

func TestViperFixtureCleanupPreservesFlagAndEnvironmentBindings(t *testing.T) {
	isolateViperConfig(t)
	command := &cobra.Command{}
	command.Flags().String("fixture-image", "", "")
	require.NoError(t, viper.BindPFlag("fixture_image", command.Flags().Lookup("fixture-image")))
	require.NoError(t, viper.BindEnv("fixture_region", "NVCF_UT_FIXTURE_REGION"))
	viper.SetDefault("fixture_default", "default-value")
	t.Setenv("NVCF_UT_FIXTURE_REGION", "before")

	t.Run("isolated configuration", func(t *testing.T) {
		isolateViperConfig(t)
		viper.Set("fixture_image", "isolated-value")
		viper.Set("fixture_region", "isolated-region")
		require.Equal(t, "isolated-value", viper.GetString("fixture_image"))
	})

	require.NoError(t, command.Flags().Set("fixture-image", "new-image"))
	t.Setenv("NVCF_UT_FIXTURE_REGION", "after")
	require.Equal(t, "new-image", viper.GetString("fixture_image"), "cleanup must retain flag bindings without installing old defaults as overrides")
	require.Equal(t, "after", viper.GetString("fixture_region"), "cleanup must retain live environment bindings")
	require.Equal(t, "default-value", viper.GetString("fixture_default"))
}
