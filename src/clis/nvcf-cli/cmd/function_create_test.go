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
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"nvcf-cli/internal/client"
	"nvcf-cli/internal/logging"

	"github.com/spf13/cobra"
	"github.com/spf13/viper"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestFunctionCreatePreservesPayloadHTTPAndStateFailures(t *testing.T) {
	for _, mode := range []string{"invalid secret", "HTTP failure", "corrupt state", "blocked state save"} {
		t.Run(mode, func(t *testing.T) {
			isolateViperConfig(t)
			calls := 0
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls++
				assert.Equal(t, http.MethodPost, r.Method)
				assert.Equal(t, "/v2/nvcf/functions", r.URL.Path)
				w.Header().Set("Content-Type", "application/json")
				if mode == "HTTP failure" {
					w.WriteHeader(http.StatusServiceUnavailable)
					return
				}
				_, _ = w.Write([]byte(`{"function":{"id":"function","versionId":"version","name":"fixture"}}`))
			}))
			t.Cleanup(server.Close)
			configureAdminTest(t, server.URL)
			previous := createFlags
			t.Cleanup(func() { createFlags = previous })
			createFlags.inputFile = filepath.Join(t.TempDir(), "create.json")
			createFlags.secrets = nil
			require.NoError(t, os.WriteFile(createFlags.inputFile, []byte(`{"name":"fixture","inferenceUrl":"/infer","inferencePort":8080}`), 0o600))
			statePath := filepath.Join(os.Getenv("HOME"), ".nvcf-cli.admin-test.state")
			switch mode {
			case "invalid secret":
				createFlags.secrets = []string{"invalid-secret"}
			case "corrupt state":
				require.NoError(t, os.WriteFile(statePath, []byte("{"), 0o600))
			case "blocked state save":
				require.NoError(t, os.Mkdir(statePath, 0o700))
			}
			err := runCreate(&cobra.Command{}, nil)
			switch mode {
			case "invalid secret":
				require.ErrorContains(t, err, "must be name=value")
				assert.Zero(t, calls)
			case "HTTP failure":
				require.ErrorContains(t, err, "failed to create function")
				assert.ErrorContains(t, err, "503")
				assert.Equal(t, 1, calls)
			default:
				require.NoError(t, err)
				assert.Equal(t, 1, calls)
			}
		})
	}
}

func TestRequestPriorityPrintsDefaultWithoutAccountOverrides(t *testing.T) {
	priority := uint32(7)
	var output bytes.Buffer
	printRequestPriority(&output, &client.LLMInvocationConfigDto{Priority: &client.PriorityDto{DefaultPriority: &priority}})
	assert.Contains(t, output.String(), "Default Priority: 7")
	assert.NotContains(t, output.String(), "Per-account")
}

func TestPriorityFlagOverridesRejectMismatchedFlagTypes(t *testing.T) {
	for _, tc := range []struct{ flag, want string }{
		{flag: llmDefaultPriorityFlag, want: "uint32"},
		{flag: llmPerAccountPriorityFlag, want: "stringArray"},
	} {
		t.Run(tc.flag, func(t *testing.T) {
			cmd := &cobra.Command{}
			cmd.Flags().String(tc.flag, "", "fixture with mismatched type")
			require.NoError(t, cmd.Flags().Set(tc.flag, "fixture"))
			got, err := mergeRequestPriorityFlagOverrides(cmd, nil)
			require.Nil(t, got)
			require.ErrorContains(t, err, tc.want)
			err = applyCreateFlagOverrides(cmd, &CreateConfig{})
			require.ErrorContains(t, err, tc.want)
		})
	}
}

func TestPriorityFlagOverridesRejectInvalidMergedAccountConfiguration(t *testing.T) {
	defaultPriority := uint32(1)
	current := &LLMInvocationConfigInput{Priority: &PriorityInput{DefaultPriority: &defaultPriority, PerAccountPriority: map[string]uint32{" ": 2}}}
	cmd := &cobra.Command{}
	cmd.Flags().Uint32(llmDefaultPriorityFlag, 0, "fixture")
	require.NoError(t, cmd.Flags().Set(llmDefaultPriorityFlag, "3"))
	got, err := mergeRequestPriorityFlagOverrides(cmd, current)
	require.Nil(t, got)
	require.ErrorContains(t, err, "NCA ID must not be empty")
	assert.Equal(t, uint32(1), *current.Priority.DefaultPriority, "a rejected override must leave the input untouched")
}

func TestFunctionCreateRejectsInvalidConfigBeforeConnecting(t *testing.T) {
	oldFlags := createFlags
	t.Cleanup(func() { createFlags = oldFlags })
	createFlags.inputFile = filepath.Join(t.TempDir(), "function.json")
	require.NoError(t, os.WriteFile(createFlags.inputFile, []byte(`{"name":"missing-image"}`), 0o600))
	err := runCreate(&cobra.Command{}, nil)
	require.Error(t, err)
	assert.ErrorContains(t, err, "required")
}

func TestFunctionCreateReportsHumanResultWhenDemoDirectoryIsBlocked(t *testing.T) {
	t.Chdir(t.TempDir())
	oldJSON := jsonOutput
	jsonOutput = false
	t.Cleanup(func() { jsonOutput = oldJSON })
	require.NoError(t, os.WriteFile("fixture-version_demo", []byte("keep"), 0o600))
	response := &client.CreateFunctionResponse{}
	require.NoError(t, json.Unmarshal([]byte(`{"function":{"id":"fixture-function","versionId":"fixture-version","name":"fixture-name","status":"ACTIVE"}}`), response))
	var err error
	output := captureStdout(t, func() { err = outputCreateResult(response, &CreateConfig{Name: "fixture-name"}, nil, true) })
	require.NoError(t, err)
	assert.Contains(t, output, "fixture-function")
	assert.Contains(t, output, "fixture-version")
	data, err := os.ReadFile("fixture-version_demo")
	require.NoError(t, err)
	assert.Equal(t, "keep", string(data))
}

func runFunctionCreateWithResponse(t *testing.T, response string, demo bool) (string, error, string) {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, http.MethodPost, r.Method)
		assert.Equal(t, "/v2/nvcf/functions", r.URL.Path)
		w.Header().Set("Content-Type", "application/json")
		_, err := w.Write([]byte(response))
		assert.NoError(t, err)
	}))
	t.Cleanup(server.Close)

	testDir := t.TempDir()
	t.Setenv("HOME", testDir)
	t.Chdir(testDir)
	inputFile := filepath.Join(testDir, "create-function.json")
	require.NoError(t, os.WriteFile(inputFile, []byte(`{
		"name": "function-task-test",
		"containerImage": "registry.example/function:test",
		"inferenceUrl": "/echo",
		"inferencePort": 8000,
		"healthProtocol": "HTTP",
		"healthUri": "/health",
		"healthPort": 8000,
		"healthTimeout": "PT30S",
		"healthExpectedStatus": 200
	}`), 0600))

	oldCreateFlags := createFlags
	oldCfgFile := cfgFile
	oldStateManager := configStateManager
	oldStateManagerKey := configStateManagerKey
	t.Cleanup(func() {
		createFlags = oldCreateFlags
		cfgFile = oldCfgFile
		configStateManager = oldStateManager
		configStateManagerKey = oldStateManagerKey
		jsonOutput = false
		logging.SetJSONOutput(false)
		viper.Reset()
	})

	viper.Reset()
	viper.Set("base_http_url", server.URL)
	viper.Set("base_grpc_url", "localhost:50051")
	viper.Set("token", "test-admin-token")
	viper.Set("demo", demo)
	cfgFile = filepath.Join(testDir, "workflow.yaml")
	configStateManager = nil
	configStateManagerKey = ""
	createFlags.inputFile = inputFile
	jsonOutput = true
	logging.SetJSONOutput(true)

	var runErr error
	output := captureStdout(t, func() {
		runErr = runCreate(createCmd, nil)
	})
	return output, runErr, testDir
}

func TestLoadDeleteConfig(t *testing.T) {
	oldDeleteFlags := deleteFlags
	t.Cleanup(func() { deleteFlags = oldDeleteFlags })

	testDir := t.TempDir()
	validPath := filepath.Join(testDir, "delete.json")
	malformedPath := filepath.Join(testDir, "malformed.json")
	require.NoError(t, os.WriteFile(validPath, []byte(`{"functionId":"json-function","versionId":"json-version","graceful":false,"deleteDeploymentOnly":true}`), 0600))
	require.NoError(t, os.WriteFile(malformedPath, []byte(`{"functionId":`), 0600))

	tests := []struct {
		name      string
		inputFile string
		setFlags  map[string]string
		want      *DeleteConfig
		wantErr   bool
	}{
		{
			name:      "JSON values are retained when flags are unchanged",
			inputFile: validPath,
			want:      &DeleteConfig{FunctionID: "json-function", VersionID: "json-version", DeleteDeploymentOnly: true},
		},
		{
			name:      "changed CLI flags override corresponding JSON values",
			inputFile: validPath,
			setFlags: map[string]string{
				"function-id":     "cli-function",
				"version-id":      "cli-version",
				"graceful":        "true",
				"deployment-only": "false",
			},
			want: &DeleteConfig{FunctionID: "cli-function", VersionID: "cli-version", Graceful: true},
		},
		{name: "unreadable file", inputFile: filepath.Join(testDir, "missing.json"), wantErr: true},
		{name: "malformed JSON", inputFile: malformedPath, wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			deleteFlags = struct {
				inputFile            string
				functionID           string
				versionID            string
				graceful             bool
				deleteDeploymentOnly bool
			}{}
			deleteFlags.inputFile = tt.inputFile
			cmd := &cobra.Command{Use: "delete"}
			cmd.Flags().StringVar(&deleteFlags.functionID, "function-id", "", "")
			cmd.Flags().StringVar(&deleteFlags.versionID, "version-id", "", "")
			cmd.Flags().BoolVar(&deleteFlags.graceful, "graceful", false, "")
			cmd.Flags().BoolVar(&deleteFlags.deleteDeploymentOnly, "deployment-only", false, "")
			for name, value := range tt.setFlags {
				require.NoError(t, cmd.Flags().Set(name, value))
			}

			config, err := loadDeleteConfig(cmd)
			if tt.wantErr {
				require.Error(t, err)
				assert.Contains(t, err.Error(), tt.inputFile)
				assert.Nil(t, config)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tt.want, config)
		})
	}
}

func TestLoadCreateConfigAppliesAllFlagOverrides(t *testing.T) {
	originalFlags := createFlags
	t.Cleanup(func() { createFlags = originalFlags })
	createFlags = struct {
		inputFile            string
		name                 string
		containerImage       string
		inferenceURL         string
		inferencePort        int
		description          string
		tags                 []string
		healthURI            string
		healthProtocol       string
		healthPort           int
		healthTimeout        string
		healthExpectedStatus int
		functionType         string
		apiBodyFormat        string
		containerArgs        string
		containerEnvironment []string
		helmChart            string
		helmChartServiceName string
		secrets              []string
		models               []string
		llmModels            []string
		resources            []string
		rateLimit            string
		rateLimitExempted    []string
		rateLimitSync        bool
		logsTelemetryId      string
		metricsTelemetryId   string
		tracesTelemetryId    string
	}{}
	inputFile := filepath.Join(t.TempDir(), "create.json")
	require.NoError(t, os.WriteFile(inputFile, []byte(`{"name":"file-name","containerImage":"file-image","description":"file description","llmInvocationConfig":{"priority":{"defaultPriority":3,"perAccountPriority":{"nca-file":4}}}}`), 0600))
	createFlags.inputFile = inputFile

	cmd := &cobra.Command{Use: "create"}
	flags := cmd.Flags()
	flags.StringVar(&createFlags.name, "name", "", "")
	flags.StringVar(&createFlags.containerImage, "image", "", "")
	flags.StringVar(&createFlags.inferenceURL, "inference-url", "", "")
	flags.IntVar(&createFlags.inferencePort, "inference-port", 0, "")
	flags.StringVar(&createFlags.description, "description", "", "")
	flags.StringSliceVar(&createFlags.tags, "tags", nil, "")
	flags.StringVar(&createFlags.healthURI, "health-uri", "", "")
	flags.StringVar(&createFlags.healthProtocol, "health-protocol", "", "")
	flags.IntVar(&createFlags.healthPort, "health-port", 0, "")
	flags.StringVar(&createFlags.healthTimeout, "health-timeout", "", "")
	flags.IntVar(&createFlags.healthExpectedStatus, "health-expected-status", 200, "")
	flags.StringVar(&createFlags.functionType, "function-type", "", "")
	flags.StringVar(&createFlags.apiBodyFormat, "api-body-format", "", "")
	flags.StringVar(&createFlags.containerArgs, "container-args", "", "")
	flags.StringSliceVar(&createFlags.containerEnvironment, "container-env", nil, "")
	flags.StringVar(&createFlags.helmChart, "helm-chart", "", "")
	flags.StringVar(&createFlags.helmChartServiceName, "helm-chart-service", "", "")
	flags.StringSliceVar(&createFlags.secrets, "secrets", nil, "")
	flags.StringSliceVar(&createFlags.models, "models", nil, "")
	flags.StringArrayVar(&createFlags.llmModels, "llm-model", nil, "")
	flags.Uint32(llmDefaultPriorityFlag, 0, "")
	flags.StringArray(llmPerAccountPriorityFlag, nil, "")
	flags.StringSliceVar(&createFlags.resources, "resources", nil, "")
	flags.StringVar(&createFlags.rateLimit, "rate-limit", "", "")
	flags.StringSliceVar(&createFlags.rateLimitExempted, "rate-limit-exempted", nil, "")
	flags.BoolVar(&createFlags.rateLimitSync, "rate-limit-sync", false, "")
	flags.StringVar(&createFlags.logsTelemetryId, "logs-telemetry-id", "", "")
	flags.StringVar(&createFlags.metricsTelemetryId, "metrics-telemetry-id", "", "")
	flags.StringVar(&createFlags.tracesTelemetryId, "traces-telemetry-id", "", "")

	values := map[string]string{
		"name": "flag-name", "image": "registry.example/flag:1", "inference-url": "/flag", "inference-port": "8100",
		"description": "flag description", "tags": "alpha,beta", "health-uri": "/ready", "health-protocol": "HTTP",
		"health-port": "8101", "health-timeout": "PT9S", "health-expected-status": "204",
		"function-type": "STREAMING", "api-body-format": "CUSTOM", "container-args": "--flag",
		"container-env": "MODE=flag", "helm-chart": "chart:flag", "helm-chart-service": "flag-service",
		"secrets": "TOKEN=flag", "models": "model:v2:ngc://models/flag", "llm-model": "name=llm,uris=ngc://models/llm,routingMethod=priority",
		llmDefaultPriorityFlag: "11", llmPerAccountPriorityFlag: "nca-flag:17", "resources": "resource:v3:ngc://resources/flag",
		"rate-limit": "12-M", "rate-limit-exempted": "nca-exempt", "rate-limit-sync": "true",
		"logs-telemetry-id": "logs-flag", "metrics-telemetry-id": "metrics-flag", "traces-telemetry-id": "traces-flag",
	}
	for name, value := range values {
		require.NoError(t, flags.Set(name, value), "set %s", name)
		assert.True(t, flags.Changed(name), "%s should be marked changed", name)
	}

	config, err := loadCreateConfig(cmd)
	require.NoError(t, err)
	assert.Equal(t, "flag-name", config.Name)
	assert.Equal(t, "registry.example/flag:1", config.ContainerImage)
	assert.Equal(t, "/flag", config.InferenceURL)
	assert.Equal(t, 8100, config.InferencePort)
	assert.Equal(t, "flag description", config.Description)
	assert.Equal(t, []string{"alpha", "beta"}, config.Tags)
	assert.Equal(t, "/ready", config.HealthURI)
	assert.Equal(t, "HTTP", config.HealthProtocol)
	assert.Equal(t, 8101, config.HealthPort)
	assert.Equal(t, "PT9S", config.HealthTimeout)
	assert.Equal(t, 204, config.HealthExpectedStatus)
	assert.Equal(t, "STREAMING", config.FunctionType)
	assert.Equal(t, "CUSTOM", config.APIBodyFormat)
	assert.Equal(t, "--flag", config.ContainerArgs)
	assert.Equal(t, []ContainerEnvironmentEntry{{Key: "MODE", Value: "flag"}}, config.ContainerEnvironment)
	assert.Equal(t, "chart:flag", config.HelmChart)
	assert.Equal(t, "flag-service", config.HelmChartServiceName)
	assert.Equal(t, []string{"TOKEN=flag"}, config.Secrets)
	routingMethod := "priority"
	assert.Equal(t, []ArtifactConfig{{Name: "model", Version: "v2", URI: "ngc://models/flag"}, {Name: "llm", LLMConfig: &LLMConfigInput{URIs: []string{"ngc://models/llm"}, RoutingMethod: &routingMethod}}}, config.Models)
	assert.Equal(t, []ArtifactConfig{{Name: "resource", Version: "v3", URI: "ngc://resources/flag"}}, config.Resources)
	assert.Equal(t, "12-M", config.RateLimit)
	assert.Equal(t, []string{"nca-exempt"}, config.RateLimitExempted)
	assert.True(t, config.RateLimitSync)
	assert.Equal(t, "logs-flag", config.LogsTelemetryId)
	assert.Equal(t, "metrics-flag", config.MetricsTelemetryId)
	assert.Equal(t, "traces-flag", config.TracesTelemetryId)
	assertPriorityConfig(t, config.LLMInvocationConfig, 11, map[string]uint32{"nca-flag": 17})
}

func TestBuildCreateFunctionRequestConvertsSecrets(t *testing.T) {
	originalSecrets := createFlags.secrets
	t.Cleanup(func() { createFlags.secrets = originalSecrets })

	tests := []struct {
		name        string
		cliSecrets  []string
		jsonSecrets interface{}
		want        []client.SecretDto
		wantErr     bool
	}{
		{
			name:       "combines CLI and JSON secrets and skips unsupported values",
			cliSecrets: []string{"CLI_TOKEN=cli-value"},
			jsonSecrets: []interface{}{
				"JSON_TOKEN=json-value",
				map[string]interface{}{"name": "OBJECT_TOKEN", "value": "object-value"},
				42,
			},
			want: []client.SecretDto{
				{Name: "CLI_TOKEN", Value: "cli-value"},
				{Name: "JSON_TOKEN", Value: "json-value"},
				{Name: "OBJECT_TOKEN", Value: "object-value"},
			},
		},
		{
			name:        "malformed CLI pair returns no request",
			cliSecrets:  []string{"MALFORMED"},
			jsonSecrets: []interface{}{"JSON_TOKEN=json-value"},
			wantErr:     true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			createFlags.secrets = tt.cliSecrets
			req, _, err := buildCreateFunctionRequest(&CreateConfig{Secrets: tt.jsonSecrets})
			if tt.wantErr {
				require.Error(t, err)
				assert.Nil(t, req)
				return
			}

			require.NoError(t, err)
			require.NotNil(t, req)
			assert.Equal(t, tt.want, req.Secrets)
		})
	}
}

func runTaskCreateWithResponse(t *testing.T, response string) (string, error) {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, http.MethodPost, r.Method)
		assert.Equal(t, "/v1/nvct/tasks", r.URL.Path)
		assert.Equal(t, "Bearer test-task-api-key", r.Header.Get("Authorization"))
		var request client.CreateTaskRequest
		require.NoError(t, json.NewDecoder(r.Body).Decode(&request))
		assert.Equal(t, "task-test", request.Name)
		require.NotNil(t, request.GpuSpecification)
		assert.Equal(t, "H100", request.GpuSpecification.GPU)
		assert.Equal(t, "NCP.GPU.H100_8x", request.GpuSpecification.InstanceType)
		assert.Equal(t, "ncp-local", request.GpuSpecification.Backend)
		assert.Equal(t, "registry.example/task:test", request.ContainerImage)
		assert.Equal(t, []client.ContainerEnvironmentEntry{{
			Key:   "WORKFLOW_REQUEST_BASE64",
			Value: "encoded-request",
		}, {
			Key:   "RESULTS_LOCATION",
			Value: "test-org/test-model",
		}}, request.ContainerEnvironment)
		assert.Equal(t, []client.ArtifactDto{{
			Name:    "model",
			Version: "test",
			URI:     "ngc://models/test",
		}}, request.Models)
		assert.Equal(t, []client.ArtifactDto{{
			Name:    "dataset",
			Version: "test",
			URI:     "ngc://datasets/test",
		}}, request.Resources)
		assert.Equal(t, "UPLOAD", request.ResultHandlingStrategy)
		assert.Equal(t, "test-org/test-model", request.ResultsLocation)
		assert.Equal(t, "Inventory model and dataset artifacts", request.Description)
		assert.Equal(t, "PT15M", request.MaxRuntimeDuration)
		assert.Equal(t, "PT15M", request.MaxQueuedDuration)
		assert.Equal(t, "PT1M", request.TerminationGracePeriodDuration)
		assert.Equal(t, []client.SecretDto{{
			Name:  "NGC_API_KEY",
			Value: "nvapi-test",
		}}, request.Secrets)
		w.Header().Set("Content-Type", "application/json")
		_, err := w.Write([]byte(response))
		assert.NoError(t, err)
	}))
	t.Cleanup(server.Close)

	testDir := t.TempDir()
	t.Setenv("HOME", testDir)
	inputFile := filepath.Join(testDir, "create-task.json")
	require.NoError(t, os.WriteFile(inputFile, []byte(`{
		"secrets": [{"name": "NGC_API_KEY", "value": "nvapi-test"}]
	}`), 0600))

	oldTaskCreateFlags := taskCreateFlags
	flagNames := []string{
		"name",
		"gpu",
		"instance-type",
		"backend",
		"image",
		"container-env",
		"models",
		"resources",
		"description",
		"max-runtime",
		"max-queued",
		"termination-grace",
		"result-strategy",
		"results-location",
	}
	oldChanged := make(map[string]bool, len(flagNames))
	for _, name := range flagNames {
		oldChanged[name] = taskCreateCmd.Flags().Lookup(name).Changed
	}
	oldCfgFile := cfgFile
	oldStateManager := configStateManager
	oldStateManagerKey := configStateManagerKey
	t.Cleanup(func() {
		taskCreateFlags = oldTaskCreateFlags
		cfgFile = oldCfgFile
		configStateManager = oldStateManager
		configStateManagerKey = oldStateManagerKey
		for name, changed := range oldChanged {
			taskCreateCmd.Flags().Lookup(name).Changed = changed
		}
		jsonOutput = false
		logging.SetJSONOutput(false)
		viper.Reset()
	})

	viper.Reset()
	viper.Set("base_nvct_url", server.URL)
	viper.Set("base_grpc_url", "localhost:50051")
	viper.Set("api_key", "test-function-api-key")
	viper.Set("nvct_api_key", "test-task-api-key")
	cfgFile = filepath.Join(testDir, "workflow.yaml")
	configStateManager = nil
	configStateManagerKey = ""
	taskCreateFlags.inputFile = inputFile
	taskCreateFlags.name = "task-test"
	taskCreateFlags.gpu = "H100"
	taskCreateFlags.instanceType = "NCP.GPU.H100_8x"
	taskCreateFlags.backend = "ncp-local"
	taskCreateFlags.containerImage = "registry.example/task:test"
	taskCreateFlags.containerEnvironment = []string{
		"WORKFLOW_REQUEST_BASE64=encoded-request",
		"RESULTS_LOCATION=test-org/test-model",
	}
	taskCreateFlags.description = "Inventory model and dataset artifacts"
	taskCreateFlags.maxRuntimeDuration = "PT15M"
	taskCreateFlags.maxQueuedDuration = "PT15M"
	taskCreateFlags.terminationGracePeriodDuration = "PT1M"
	taskCreateFlags.resultHandlingStrategy = "UPLOAD"
	taskCreateFlags.resultsLocation = "test-org/test-model"
	taskCreateFlags.models = []string{"model:test:ngc://models/test"}
	taskCreateFlags.resources = []string{"dataset:test:ngc://datasets/test"}
	for _, name := range flagNames {
		taskCreateCmd.Flags().Lookup(name).Changed = true
	}
	jsonOutput = true
	logging.SetJSONOutput(true)

	var runErr error
	output := captureStdout(t, func() {
		runErr = runTaskCreate(taskCreateCmd, nil)
	})
	return output, runErr
}

func TestGenerateDemoFolderWritesOperationFiles(t *testing.T) {
	t.Chdir(t.TempDir())

	const functionID = "function-test-id"
	const versionID = "version-test-id"
	const functionName = "demo-function"
	require.NoError(t, generateDemoFolder(functionID, versionID, &CreateConfig{Name: functionName}))

	demoDir := versionID + "_demo"
	readJSON := func(filename string) map[string]interface{} {
		t.Helper()
		data, err := os.ReadFile(filepath.Join(demoDir, filename))
		require.NoError(t, err)
		var decoded map[string]interface{}
		require.NoError(t, json.Unmarshal(data, &decoded))
		return decoded
	}

	deploy := readJSON("deploy.json")
	assert.Equal(t, functionID, deploy["functionId"])
	assert.Equal(t, versionID, deploy["versionId"])
	specifications, ok := deploy["deploymentSpecifications"].([]interface{})
	require.True(t, ok)
	require.Len(t, specifications, 1)
	specification, ok := specifications[0].(map[string]interface{})
	require.True(t, ok)
	assert.Equal(t, "H100", specification["gpu"])
	assert.Equal(t, float64(1), specification["maxInstances"])
	assert.Equal(t, float64(1), specification["minInstances"])
	assert.Equal(t, "NCP.GPU.H100_1x", specification["instanceType"])

	invoke := readJSON("invoke.json")
	assert.Equal(t, functionID, invoke["functionId"])
	assert.Equal(t, versionID, invoke["versionId"])
	assert.Equal(t, float64(120), invoke["timeout"])
	assert.Equal(t, float64(10), invoke["pollDurationSeconds"])
	requestBody, ok := invoke["requestBody"].(map[string]interface{})
	require.True(t, ok)
	assert.Equal(t, "Hello, World! This is a test request.", requestBody["input"])
	parameters, ok := requestBody["parameters"].(map[string]interface{})
	require.True(t, ok)
	assert.Equal(t, 0.7, parameters["temperature"])
	assert.Equal(t, float64(100), parameters["max_tokens"])
	assert.Equal(t, 0.9, parameters["top_p"])
	modelConfig, ok := requestBody["model_config"].(map[string]interface{})
	require.True(t, ok)
	assert.Equal(t, float64(1), modelConfig["batch_size"])
	assert.Equal(t, false, modelConfig["return_logprobs"])

	for _, tc := range []struct {
		filename             string
		deleteDeploymentOnly bool
	}{
		{filename: "delete-function.json", deleteDeploymentOnly: false},
		{filename: "delete-deployment.json", deleteDeploymentOnly: true},
	} {
		deletion := readJSON(tc.filename)
		assert.Equal(t, functionID, deletion["functionId"])
		assert.Equal(t, versionID, deletion["versionId"])
		assert.Equal(t, true, deletion["graceful"])
		assert.Equal(t, tc.deleteDeploymentOnly, deletion["deleteDeploymentOnly"])
	}

	readme, err := os.ReadFile(filepath.Join(demoDir, "README.md"))
	require.NoError(t, err)
	assert.Contains(t, string(readme), functionName)
	for _, filename := range []string{"deploy.json", "invoke.json", "delete-deployment.json", "delete-function.json"} {
		assert.Contains(t, string(readme), filename)
	}
}

func TestGenerateDemoFolderFilesystemErrors(t *testing.T) {
	t.Run("mkdir", func(t *testing.T) {
		t.Chdir(t.TempDir())
		const versionID = "version-test-id"
		demoDir := versionID + "_demo"
		require.NoError(t, os.WriteFile(demoDir, []byte("file blocks directory creation"), 0644))

		err := generateDemoFolder("function-test-id", versionID, &CreateConfig{Name: "demo-function"})
		require.Error(t, err)
		assert.ErrorContains(t, err, "failed to create demo folder")
	})

	for _, tc := range []struct {
		filename string
	}{
		{filename: "deploy.json"},
		{filename: "invoke.json"},
		{filename: "delete-function.json"},
		{filename: "delete-deployment.json"},
		{filename: "README.md"},
	} {
		t.Run(tc.filename, func(t *testing.T) {
			t.Chdir(t.TempDir())
			const versionID = "version-test-id"
			demoDir := versionID + "_demo"
			require.NoError(t, os.Mkdir(demoDir, 0755))
			target := filepath.Join(demoDir, tc.filename)
			require.NoError(t, os.Mkdir(target, 0755))

			err := generateDemoFolder("function-test-id", versionID, &CreateConfig{Name: "demo-function"})
			require.Error(t, err)
			wantError := "failed to write file " + target
			if tc.filename == "README.md" {
				wantError = "failed to write README.md"
			}
			assert.ErrorContains(t, err, wantError)
			assert.ErrorContains(t, err, target)
		})
	}
}

func TestFunctionCreateJSONOutputFromInputFile(t *testing.T) {
	output, err, testDir := runFunctionCreateWithResponse(t, `{
		"function": {
			"id": "function-test",
			"versionId": "version-test",
			"name": "function-task-test",
			"status": "INACTIVE"
		}
	}`, true)
	require.NoError(t, err)

	var parsed client.CreateFunctionResponse
	require.NoError(t, json.Unmarshal([]byte(output), &parsed))
	assert.Equal(t, "function-test", parsed.Function.ID)
	assert.Equal(t, "version-test", parsed.Function.VersionID)
	assert.Equal(t, "function-task-test", parsed.Function.Name)
	assert.DirExists(t, filepath.Join(testDir, "version-test_demo"))
	assert.FileExists(t, filepath.Join(testDir, "version-test_demo", "deploy.json"))
}

func TestFunctionCreateRejectsEmptyIDs(t *testing.T) {
	tests := []struct {
		name       string
		functionID string
		versionID  string
	}{
		{name: "empty function ID", functionID: "", versionID: "version-test"},
		{name: "empty version ID", functionID: "function-test", versionID: ""},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			response, err := json.Marshal(client.CreateFunctionResponse{
				Function: client.FunctionData{
					ID:        test.functionID,
					VersionID: test.versionID,
					Name:      "function-task-test",
				},
			})
			require.NoError(t, err)

			output, runErr, _ := runFunctionCreateWithResponse(t, string(response), false)
			require.Error(t, runErr)
			assert.Contains(t, runErr.Error(), "did not include a function ID and version ID")
			assert.Empty(t, output)
			assert.False(t, HasCurrentFunction())
		})
	}
}

func TestTaskCreateRejectsEmptyID(t *testing.T) {
	output, err := runTaskCreateWithResponse(t, `{
		"task": {
			"id": "",
			"name": "task-test",
			"status": "QUEUED"
		}
	}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "did not include a task ID")
	assert.Empty(t, output)
	assert.False(t, HasCurrentTask())
}

func TestTaskCreatePreservesWorkflowPayload(t *testing.T) {
	output, err := runTaskCreateWithResponse(t, `{
		"task": {
			"id": "task-test",
			"name": "task-test",
			"status": "QUEUED"
		}
	}`)
	require.NoError(t, err)

	var parsed client.TaskResponse
	require.NoError(t, json.Unmarshal([]byte(output), &parsed))
	assert.Equal(t, "task-test", parsed.Task.ID)
}

func TestParseContainerEnvironment(t *testing.T) {
	tests := []struct {
		name        string
		input       string
		wantKey     string
		wantValue   string
		wantErrText string
	}{
		{name: "key and value", input: "MODE=production", wantKey: "MODE", wantValue: "production"},
		{name: "value contains equals signs", input: "TOKEN=a=b=c", wantKey: "TOKEN", wantValue: "a=b=c"},
		{name: "missing equals sign", input: "INVALID", wantErrText: "INVALID"},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			entries, err := parseContainerEnvironment([]string{test.input})
			if test.wantErrText != "" {
				require.Error(t, err)
				assert.Contains(t, err.Error(), test.wantErrText)
				assert.Empty(t, entries)
				return
			}

			require.NoError(t, err)
			require.Len(t, entries, 1)
			assert.Equal(t, test.wantKey, entries[0].Key)
			assert.Equal(t, test.wantValue, entries[0].Value)
		})
	}
}

func TestHealthToClient(t *testing.T) {
	tests := []struct {
		name   string
		config *CreateConfig
		want   *client.HealthDto
	}{
		{
			name: "explicit health takes precedence",
			config: &CreateConfig{
				Health:               &HealthConfigInput{Protocol: "GRPC", URI: "/explicit", Port: 9000, Timeout: "PT5S", ExpectedStatusCode: 201},
				HealthProtocol:       "HTTP",
				HealthURI:            "/flat",
				HealthPort:           8000,
				HealthTimeout:        "PT30S",
				HealthExpectedStatus: 204,
			},
			want: &client.HealthDto{Protocol: "GRPC", URI: "/explicit", Port: 9000, Timeout: "PT5S", ExpectedStatusCode: 201},
		},
		{
			name:   "detailed health with optional fields",
			config: &CreateConfig{HealthProtocol: "HTTP", HealthURI: "/ready", HealthPort: 8081, HealthTimeout: "PT9S", HealthExpectedStatus: 202},
			want:   &client.HealthDto{Protocol: "HTTP", URI: "/ready", Port: 8081, Timeout: "PT9S", ExpectedStatusCode: 202},
		},
		{
			name:   "simple URI uses inference port and optional fields",
			config: &CreateConfig{HealthURI: "/health", InferencePort: 8080, HealthTimeout: "PT3S", HealthExpectedStatus: 200},
			want:   &client.HealthDto{Protocol: "HTTP", URI: "/health", Port: 8080, Timeout: "PT3S", ExpectedStatusCode: 200},
		},
		{name: "no health settings", config: &CreateConfig{}, want: nil},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			assert.Equal(t, test.want, healthToClient(test.config))
		})
	}
}

// runLocalCoverageHTTPCommand isolates CLI configuration and serves only local responses.
func runLocalCoverageHTTPCommand(t *testing.T, status int, body string, jsonMode bool, run func(*cobra.Command, []string) error, args []string) (string, error) {
	t.Helper()
	requests := make(chan struct{}, 8)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Contains(t, r.URL.Path, "/v2/nvcf/")
		assert.Equal(t, "Bearer coverage-test-token", r.Header.Get("Authorization"))
		requests <- struct{}{}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(server.Close)
	previousSettings := viper.AllSettings()
	previousFile, previousManager, previousKey := cfgFile, configStateManager, configStateManagerKey
	previousJSON := jsonOutput
	t.Cleanup(func() {
		cfgFile, configStateManager, configStateManagerKey = previousFile, previousManager, previousKey
		jsonOutput = previousJSON
		logging.SetJSONOutput(previousJSON)
		viper.Reset()
		for key, value := range previousSettings {
			viper.Set(key, value)
		}
	})
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Chdir(home)
	cfgFile, configStateManager, configStateManagerKey = filepath.Join(home, "config.yaml"), nil, ""
	viper.Reset()
	viper.Set("base_http_url", server.URL)
	viper.Set("token", "coverage-test-token")
	viper.Set("api_key", "coverage-test-token")
	jsonOutput = jsonMode
	logging.SetJSONOutput(jsonMode)
	command := &cobra.Command{}
	command.Flags().String("function-id", "function-1", "")
	command.Flags().String("version-id", "version-1", "")
	var runErr error
	output := captureStdout(t, func() { runErr = run(command, args) })
	select {
	case <-requests:
	default:
		t.Fatal("the command did not reach its local HTTP fixture")
	}
	return output, runErr
}

func TestFunctionReadCommandsLocalResponses(t *testing.T) {
	functions := `{"functions":[{"id":"function-1","versionId":"version-1","name":"sample","status":"ACTIVE","description":"test description","createdAt":"2026-01-01T00:00:00Z","containerImage":"example/image:test","tags":["tag-a"]}]}`
	cases := []struct {
		name     string
		run      func(*cobra.Command, []string) error
		args     []string
		body     string
		want     string
		jsonMode bool
		status   int
		wantErr  string
	}{
		{name: "functions formatted", run: runListFunctions, body: functions, want: "Description: test description"},
		{name: "functions json", run: runListFunctions, body: functions, jsonMode: true, want: `"functions"`},
		{name: "functions empty", run: runListFunctions, body: `{"functions":[]}`, want: "No functions found."},
		{name: "functions empty json", run: runListFunctions, body: `{"functions":[]}`, jsonMode: true, want: "{"},
		{name: "functions rejected", run: runListFunctions, body: `{"message":"denied"}`, status: http.StatusForbidden, wantErr: "failed to list functions"},
		{name: "ids formatted", run: runListFunctionIDs, body: `{"functionIds":["function-1","function-2"]}`, want: "function-2"},
		{name: "ids json", run: runListFunctionIDs, body: `{"functionIds":["function-1"]}`, jsonMode: true, want: `"functionIds"`},
		{name: "ids empty", run: runListFunctionIDs, body: `{"functionIds":[]}`, want: "No functions found."},
		{name: "ids empty json", run: runListFunctionIDs, body: `{"functionIds":[]}`, jsonMode: true, want: "{"},
		{name: "ids invalid response", run: runListFunctionIDs, body: `{`, wantErr: "failed to list function IDs"},
		{name: "versions formatted", run: runListVersions, args: []string{"function-1"}, body: functions, want: "Version ID: version-1"},
		{name: "versions json", run: runListVersions, args: []string{"function-1"}, body: functions, jsonMode: true, want: `"functions"`},
		{name: "versions empty", run: runListVersions, args: []string{"function-1"}, body: `{"functions":[]}`, want: "No versions found."},
		{name: "versions empty json", run: runListVersions, args: []string{"function-1"}, body: `{"functions":[]}`, jsonMode: true, want: "{"},
		{name: "versions rejected", run: runListVersions, args: []string{"function-1"}, body: `{}`, status: http.StatusNotFound, wantErr: "failed to list function versions"},
		{name: "queues by function", run: runQueueStatus, args: []string{"function-1"}, body: `{"queues":[{"functionId":"function-1","functionVersionId":"version-1","size":3,"estimatedWaitTime":2}]}`, want: "Queue Size: 3"},
		{name: "queues by version", run: runQueueStatus, args: []string{"function-1", "version-1"}, body: `{"queues":[{"size":0}]}`, want: "Queue Size: 0"},
		{name: "queues empty", run: runQueueStatus, args: []string{"function-1"}, body: `{"queues":[]}`, want: "No queue information"},
		{name: "queues rejected", run: runQueueStatus, args: []string{"function-1", "version-1"}, body: `{}`, status: http.StatusServiceUnavailable, wantErr: "failed to get queue details"},
		{name: "position short", run: runQueuePosition, args: []string{"request-1"}, body: `{"position":7}`, want: "position 7 in the queue"},
		{name: "position long", run: runQueuePosition, args: []string{"request-1"}, body: `{"position":1001}`, want: "1001+"},
		{name: "position complete", run: runQueuePosition, args: []string{"request-1"}, body: `{"position":0}`, want: "not currently in the queue"},
		{name: "position rejected", run: runQueuePosition, args: []string{"request-1"}, body: `{}`, status: http.StatusNotFound, wantErr: "failed to get queue position"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			status := tc.status
			if status == 0 {
				status = http.StatusOK
			}
			out, err := runLocalCoverageHTTPCommand(t, status, tc.body, tc.jsonMode, tc.run, tc.args)
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
				return
			}
			require.NoError(t, err)
			assert.Contains(t, out, tc.want)
		})
	}
}

func TestGetFunctionLocalDetailVariants(t *testing.T) {
	rich := `{"function":{"id":"function-1","versionId":"version-1","name":"sample","ncaId":"account-1","status":"ACTIVE","functionType":"DEFAULT","createdAt":"2026-01-01T00:00:00Z","description":"test description","ownedByDifferentAccount":true,"containerImage":"example/image:test","inferenceUrl":"/invoke","inferencePort":8000,"containerArgs":"--serve","apiBodyFormat":"CUSTOM","containerEnvironment":[{"key":"MODE","value":"test"}],"health":{"protocol":"HTTP","port":8001,"uri":"/health","timeout":"PT1S","expectedStatusCode":200},"helmChart":"example/chart:1","helmChartServiceName":"service-1","models":[{"name":"model-1","llmConfig":{"uris":["s3://bucket/model"],"tokenRateLimit":"10","routingMethod":"ROUND_ROBIN"}}],"secrets":["secret-name"],"tags":["tag-a"],"rateLimit":{"rateLimit":"10","exemptedNcaIds":["account-2"],"syncCheck":true},"telemetries":{"logsTelemetryId":"logs-1","metricsTelemetryId":"metrics-1","tracesTelemetryId":"traces-1"}}}`
	for _, tc := range []struct {
		name, body, want string
		jsonMode         bool
		status           int
		wantErr          string
	}{
		{name: "rich formatted", body: rich, want: "Sync Check: enabled"},
		{name: "rich json", body: rich, jsonMode: true, want: `"containerEnvironment"`},
		{name: "legacy health", body: `{"function":{"healthUri":"/legacy-health"}}`, want: "URI: /legacy-health"},
		{name: "empty optional values", body: `{"function":{"health":{},"models":[{"name":"without-config"},{"name":"empty-config","llmConfig":{}}],"rateLimit":{}}}`, want: "empty-config"},
		{name: "not found", body: `{}`, status: http.StatusNotFound, wantErr: "failed to get function"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			status := tc.status
			if status == 0 {
				status = http.StatusOK
			}
			out, err := runLocalCoverageHTTPCommand(t, status, tc.body, tc.jsonMode, runGetFunction, nil)
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
				return
			}
			require.NoError(t, err)
			assert.Contains(t, out, tc.want)
		})
	}
}

func TestFunctionMutationCommandsLocalResponses(t *testing.T) {
	for _, tc := range []struct {
		name, operation                        string
		deployment, graceful, explicit, failed bool
	}{
		{name: "delete current function", operation: "delete"},
		{name: "delete explicit function", operation: "delete", explicit: true},
		{name: "delete deployment", operation: "delete", deployment: true},
		{name: "delete graceful deployment", operation: "delete", deployment: true, graceful: true},
		{name: "delete function rejected", operation: "delete", failed: true},
		{name: "delete deployment rejected", operation: "delete", deployment: true, failed: true},
		{name: "update tags and model", operation: "update"},
		{name: "update rejected", operation: "update", failed: true},
		{name: "undeploy saved function", operation: "undeploy"},
		{name: "undeploy explicit function", operation: "undeploy", explicit: true},
		{name: "undeploy rejected", operation: "undeploy", failed: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			oldDelete, oldUpdate := deleteFlags, updateFlags
			oldFunction, oldVersion := undeployFunctionID, undeployVersionID
			t.Cleanup(func() {
				deleteFlags, updateFlags = oldDelete, oldUpdate
				undeployFunctionID, undeployVersionID = oldFunction, oldVersion
			})
			deleteFlags.inputFile = ""
			undeployFunctionID, undeployVersionID = "", ""
			status := http.StatusOK
			if tc.operation == "delete" && !tc.deployment {
				status = http.StatusNoContent
			}
			if tc.failed {
				status = http.StatusForbidden
			}
			run := func(command *cobra.Command, _ []string) error {
				manager := GetStateManagerForCurrentCommand()
				manager.SetFunction("function-1", "version-1", "sample")
				manager.GetState().Token = "coverage-test-token"
				require.NoError(t, SaveStateForCurrentCommand())
				switch tc.operation {
				case "update":
					file := filepath.Join(t.TempDir(), "update.json")
					require.NoError(t, os.WriteFile(file, []byte(`{"functionId":"function-1","versionId":"version-1","tags":["tag-a"],"modelUpdates":[{"modelName":"model-1","llmConfig":{"tokenRateLimit":"10-S"}}]}`), 0600))
					updateFlags.inputFile = file
					return runUpdate(command, nil)
				case "undeploy":
					if tc.explicit {
						undeployFunctionID, undeployVersionID = "function-1", "version-1"
					}
					return runUndeploy(command, nil)
				default:
					input := map[string]any{"deleteDeploymentOnly": tc.deployment, "graceful": tc.graceful}
					if tc.explicit {
						input["functionId"], input["versionId"] = "function-1", "version-1"
					}
					body, err := json.Marshal(input)
					require.NoError(t, err)
					file := filepath.Join(t.TempDir(), "delete.json")
					require.NoError(t, os.WriteFile(file, body, 0600))
					deleteFlags.inputFile = file
					err = runDelete(command, nil)
					if err == nil && !tc.deployment {
						assert.False(t, manager.HasFunction(), "deleted current function must be cleared")
					}
					return err
				}
			}
			out, err := runLocalCoverageHTTPCommand(t, status, `{}`, false, run, nil)
			if tc.failed {
				require.Error(t, err)
				assert.Contains(t, err.Error(), "403")
				return
			}
			require.NoError(t, err)
			if tc.operation == "update" {
				assert.Contains(t, out, "Function updated successfully")
				assert.Contains(t, out, "Model updates: model-1")
			}
		})
	}
}

func TestClusterGroupListLocalResponses(t *testing.T) {
	for _, tc := range []struct {
		name, body, want string
		status           int
		wantErr          bool
	}{
		{name: "empty", body: `{"clusterGroups":[]}`, want: "No cluster groups found."},
		{name: "populated", body: `{"clusterGroups":[{"id":"group-1","name":"local-group","ncaId":"account-1","gpus":[{"name":"A100"},{"name":"H100"}],"clusters":[{"id":"cluster-1"}]}]}`, want: "A100, H100"},
		{name: "minimal", body: `{"clusterGroups":[{"id":"group-1"}]}`, want: "ID: group-1"},
		{name: "denied", body: `{}`, status: http.StatusForbidden, wantErr: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			status := tc.status
			if status == 0 {
				status = http.StatusOK
			}
			cmd := setupClusterListTest(t, map[string]string{"token": "coverage-test-token"})
			srv, auths, _ := fakeClusterGroupsServer(t, status, tc.body)
			out, err := runClusterListCmd(t, cmd, srv.URL)
			assert.Equal(t, []string{"Bearer coverage-test-token"}, *auths)
			if tc.wantErr {
				require.ErrorContains(t, err, "failed to list cluster groups")
				return
			}
			require.NoError(t, err)
			assert.Contains(t, out, tc.want)
		})
	}
}

func TestCreatedFunctionHealthOutputVariants(t *testing.T) {
	response := &client.CreateFunctionResponse{}
	response.Function.ID, response.Function.VersionID, response.Function.Name = "function-1", "version-1", "fixture"
	output := captureStdout(t, func() {
		printCreateResult(response, &CreateConfig{}, &client.HealthDto{Protocol: "HTTP", URI: "/health", Port: 8080, Timeout: "PT10S", ExpectedStatusCode: 200})
		printCreateResult(response, &CreateConfig{HealthURI: "/legacy"}, nil)
	})
	for _, value := range []string{"/health", "8080", "PT10S", "200", "/legacy"} {
		require.Contains(t, output, value)
	}
}

func TestClusterUndeployUsesOnlyFixtureKubectl(t *testing.T) {
	for _, fail := range []bool{false, true} {
		bin := t.TempDir()
		script := "#!/bin/sh\nprintf '%s\\n' \"$*\"\n"
		if fail {
			script += "exit 1\n"
		}
		require.NoError(t, os.WriteFile(filepath.Join(bin, "kubectl"), []byte(script), 0o755))
		t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
		cfg := &client.Config{ClusterConfig: &client.ClusterConfig{APIService: "api.fixture:8080", UtilityImage: "fixture-image"}, Debug: true}
		err := undeployFunctionCluster(cfg, "fixture-token", "function-1", "version-1")
		if fail {
			require.ErrorContains(t, err, "kubectl undeploy request failed")
		} else {
			require.NoError(t, err)
		}
	}
	require.Error(t, undeployFunctionCluster(&client.Config{}, "", "f", "v"))
}

func TestMutationCommandsRejectMissingOrExpiredContext(t *testing.T) {
	for _, mode := range []string{"delete without function", "undeploy without function", "undeploy expired token", "undeploy incomplete function"} {
		t.Run(mode, func(t *testing.T) {
			configureAdminTest(t, "http://127.0.0.1:1")
			previousDelete, previousFunction, previousVersion := deleteFlags, undeployFunctionID, undeployVersionID
			t.Cleanup(func() {
				deleteFlags, undeployFunctionID, undeployVersionID = previousDelete, previousFunction, previousVersion
			})
			deleteFlags.inputFile, deleteFlags.functionID, deleteFlags.versionID = "", "", ""
			undeployFunctionID, undeployVersionID = "", ""
			sm := GetStateManagerForCurrentCommand()
			sm.GetState().Token = "fixture-admin-token"
			sm.GetState().TokenExpiration = time.Now().Add(time.Hour)
			sm.GetState().FunctionID, sm.GetState().VersionID = "", ""
			if mode == "undeploy expired token" {
				sm.GetState().TokenExpiration = time.Now().Add(-time.Hour)
			}
			if mode == "undeploy incomplete function" {
				sm.GetState().FunctionID = "function-1"
			}
			require.NoError(t, SaveStateForCurrentCommand())
			command := &cobra.Command{}
			command.Flags().String("function-id", "", "")
			command.Flags().String("version-id", "", "")
			var err error
			if mode == "delete without function" {
				err = runDelete(command, nil)
			} else {
				err = runUndeploy(command, nil)
			}
			require.Error(t, err)
			if mode == "undeploy expired token" {
				require.ErrorContains(t, err, "admin token required")
			} else {
				require.Contains(t, err.Error(), "function")
			}
		})
	}
}
