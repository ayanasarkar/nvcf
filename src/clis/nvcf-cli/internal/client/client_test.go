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

package client

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"nvcf-cli/internal/state"

	"github.com/spf13/viper"
	"golang.org/x/oauth2"
)

func ptrInt(v int) *int { return &v }

func ptrUint32(v uint32) *uint32 { return &v }

func TestFunctionManagementHTTPResponses(t *testing.T) {
	type requestCapture struct {
		method string
		path   string
		query  string
	}
	tests := []struct {
		name       string
		method     string
		path       string
		query      string
		statusCode int
		body       string
		call       func(*Client) error
		wantError  string
		wantID     string
	}{
		{
			name:   "create function",
			method: http.MethodPost, path: "/v2/nvcf/functions", statusCode: http.StatusOK,
			body: `{"function":{"id":"function-id","versionId":"version-id","name":"test"}}`,
			call: func(c *Client) error {
				result, err := c.CreateFunction(context.Background(), &CreateFunctionRequest{Name: "test", InferenceURL: "http://inference", InferencePort: 8000})
				if err == nil && result.Function.ID != "function-id" {
					return errors.New("decoded function ID did not match")
				}
				return err
			}, wantID: "function-id",
		},
		{
			name: "create function malformed JSON", method: http.MethodPost, path: "/v2/nvcf/functions", statusCode: http.StatusOK, body: `{`,
			call: func(c *Client) error {
				_, err := c.CreateFunction(context.Background(), &CreateFunctionRequest{Name: "test", InferenceURL: "http://inference"})
				return err
			}, wantError: "failed to decode response",
		},
		{
			name: "delete function", method: http.MethodDelete, path: "/v2/nvcf/functions/function%2Fid/versions/version%3Fid", statusCode: http.StatusNoContent,
			call: func(c *Client) error { return c.DeleteFunction(context.Background(), "function/id", "version?id") },
		},
		{
			name: "delete function API error", method: http.MethodDelete, path: "/v2/nvcf/functions/function%2Fid/versions/version%3Fid", statusCode: http.StatusBadRequest, body: `delete failed`,
			call: func(c *Client) error { return c.DeleteFunction(context.Background(), "function/id", "version?id") }, wantError: "delete failed",
		},
	}
	for _, status := range []int{http.StatusOK, http.StatusAccepted} {
		tests = append(tests, struct {
			name       string
			method     string
			path       string
			query      string
			statusCode int
			body       string
			call       func(*Client) error
			wantError  string
			wantID     string
		}{name: http.StatusText(status) + " deploy", method: http.MethodPost, path: "/v2/nvcf/deployments/functions/function%2Fid/versions/version%3Fid", statusCode: status,
			call: func(c *Client) error {
				return c.DeployFunction(context.Background(), "function/id", "version?id", &FunctionDeploymentRequest{DeploymentSpecifications: []GPUSpecificationDto{{GPU: "A100", InstanceType: "gpu", MinInstances: 0, MaxInstances: 1}}})
			}})
	}
	tests = append(tests,
		struct {
			name       string
			method     string
			path       string
			query      string
			statusCode int
			body       string
			call       func(*Client) error
			wantError  string
			wantID     string
		}{
			name: "deploy API error", method: http.MethodPost, path: "/v2/nvcf/deployments/functions/function%2Fid/versions/version%3Fid", statusCode: http.StatusBadRequest, body: "deploy failed",
			call: func(c *Client) error {
				return c.DeployFunction(context.Background(), "function/id", "version?id", &FunctionDeploymentRequest{DeploymentSpecifications: []GPUSpecificationDto{{GPU: "A100", InstanceType: "gpu", MaxInstances: 1}}})
			}, wantError: "deploy failed",
		},
		struct {
			name       string
			method     string
			path       string
			query      string
			statusCode int
			body       string
			call       func(*Client) error
			wantError  string
			wantID     string
		}{
			name: "update metadata", method: http.MethodPut, path: "/v2/nvcf/functions/function%2Fid/versions/version%3Fid", statusCode: http.StatusOK,
			call: func(c *Client) error {
				return c.UpdateFunctionMetadata(context.Background(), "function/id", "version?id", &UpdateFunctionMetadataRequest{Description: "updated"})
			},
		},
		struct {
			name       string
			method     string
			path       string
			query      string
			statusCode int
			body       string
			call       func(*Client) error
			wantError  string
			wantID     string
		}{
			name: "update metadata API error", method: http.MethodPut, path: "/v2/nvcf/functions/function%2Fid/versions/version%3Fid", statusCode: http.StatusBadRequest, body: "update failed",
			call: func(c *Client) error {
				return c.UpdateFunctionMetadata(context.Background(), "function/id", "version?id", &UpdateFunctionMetadataRequest{})
			}, wantError: "update failed",
		},
		struct {
			name       string
			method     string
			path       string
			query      string
			statusCode int
			body       string
			call       func(*Client) error
			wantError  string
			wantID     string
		}{
			name: "delete deployment", method: http.MethodDelete, path: "/v2/nvcf/deployments/functions/function%2Fid/versions/version%3Fid", query: "graceful=true", statusCode: http.StatusOK,
			call: func(c *Client) error {
				return c.DeleteDeployment(context.Background(), "function/id", "version?id", true)
			},
		},
		struct {
			name       string
			method     string
			path       string
			query      string
			statusCode int
			body       string
			call       func(*Client) error
			wantError  string
			wantID     string
		}{
			name: "delete deployment API error", method: http.MethodDelete, path: "/v2/nvcf/deployments/functions/function%2Fid/versions/version%3Fid", statusCode: http.StatusBadRequest, body: "deployment delete failed",
			call: func(c *Client) error {
				return c.DeleteDeployment(context.Background(), "function/id", "version?id", false)
			}, wantError: "deployment delete failed",
		},
	)

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var got requestCapture
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				got = requestCapture{method: r.Method, path: r.URL.EscapedPath(), query: r.URL.RawQuery}
				w.WriteHeader(tt.statusCode)
				_, _ = io.WriteString(w, tt.body)
			}))
			defer server.Close()
			c := &Client{httpClient: server.Client(), baseURL: server.URL, config: &Config{Token: "test-token", BaseHTTPURL: server.URL}}
			err := tt.call(c)
			if tt.wantError == "" && err != nil {
				t.Fatalf("call returned error: %v", err)
			}
			if tt.wantError != "" && (err == nil || !strings.Contains(err.Error(), tt.wantError)) {
				t.Fatalf("call error = %v, want it to contain %q", err, tt.wantError)
			}
			if got.method != tt.method || got.path != tt.path || got.query != tt.query {
				t.Errorf("request = %s %s?%s, want %s %s?%s", got.method, got.path, got.query, tt.method, tt.path, tt.query)
			}
		})
	}
}

func TestWaitForFunctionDeployment(t *testing.T) {
	tests := []struct {
		name       string
		statusCode int
		body       string
		wantError  []string
	}{
		{
			name:       "active",
			statusCode: http.StatusOK,
			body:       `{"function":{"status":"ACTIVE"}}`,
		},
		{
			name:       "failed",
			statusCode: http.StatusOK,
			body:       `{"function":{"status":"FAILED"}}`,
			wantError:  []string{"FAILED"},
		},
		{
			name:       "http error",
			statusCode: http.StatusBadGateway,
			body:       `upstream unavailable`,
			wantError:  []string{`502`, `upstream unavailable`},
		},
		{
			name:       "malformed json",
			statusCode: http.StatusOK,
			body:       `{`,
			wantError:  []string{"failed to decode response"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(tt.statusCode)
				_, _ = io.WriteString(w, tt.body)
			}))
			defer server.Close()

			client := &Client{
				httpClient: server.Client(),
				baseURL:    server.URL,
				config:    &Config{BaseHTTPURL: server.URL},
			}
			err := client.WaitForFunctionDeployment(context.Background(), "function-id", "version-id", 1)
			if len(tt.wantError) == 0 {
				if err != nil {
					t.Fatalf("WaitForFunctionDeployment returned error: %v", err)
				}
				return
			}
			if err == nil {
				t.Fatal("WaitForFunctionDeployment returned nil error")
			}
			for _, want := range tt.wantError {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not contain %q", err, want)
				}
			}
		})
	}

	t.Run("canceled context", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
			t.Fatal("handler called for canceled context")
		}))
		defer server.Close()

		client := &Client{
			httpClient: server.Client(),
			baseURL:    server.URL,
			config:    &Config{BaseHTTPURL: server.URL},
		}
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		err := client.WaitForFunctionDeployment(ctx, "function-id", "version-id", 1)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("WaitForFunctionDeployment error = %v, want context.Canceled", err)
		}
	})
}

func TestGetNamespaceFromKubeconfig(t *testing.T) {
	tests := []struct {
		name   string
		path   bool
		script string
		want   string
	}{
		{name: "empty path", want: ""},
		{name: "trims output", path: true, script: "#!/bin/sh\nprintf '  team-nvcf\\n'\n", want: "team-nvcf"},
		{name: "empty output", path: true, script: "#!/bin/sh\nexit 0\n", want: ""},
		{name: "command failure", path: true, script: "#!/bin/sh\nexit 1\n", want: ""},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if !tt.path {
				if got := getNamespaceFromKubeconfig(""); got != tt.want {
					t.Errorf("getNamespaceFromKubeconfig(\"\") = %q, want %q", got, tt.want)
				}
				return
			}

			binDir := t.TempDir()
			kubectlPath := filepath.Join(binDir, "kubectl")
			if err := os.WriteFile(kubectlPath, []byte(tt.script), 0755); err != nil {
				t.Fatalf("write fake kubectl: %v", err)
			}
			t.Setenv("PATH", binDir+string(os.PathListSeparator)+os.Getenv("PATH"))

			kubeconfigPath := filepath.Join(t.TempDir(), "config")
			if got := getNamespaceFromKubeconfig(kubeconfigPath); got != tt.want {
				t.Errorf("getNamespaceFromKubeconfig(%q) = %q, want %q", kubeconfigPath, got, tt.want)
			}
		})
	}
}

type invokeRequestCaptureTransport struct {
	req *http.Request
}

func (t *invokeRequestCaptureTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	t.req = req
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     make(http.Header),
		Body:       io.NopCloser(strings.NewReader(`{"ok":true}`)),
		Request:    req,
	}, nil
}

type updateRequestCaptureTransport struct {
	req          *http.Request
	body         []byte
	statusCode   int
	responseBody string
}

func (t *updateRequestCaptureTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	t.req = req
	if req.Body != nil {
		body, err := io.ReadAll(req.Body)
		if err != nil {
			return nil, err
		}
		t.body = body
	}
	responseBody := t.responseBody
	if responseBody == "" {
		responseBody = `{"ok":true}`
	}
	statusCode := t.statusCode
	if statusCode == 0 {
		statusCode = http.StatusOK
	}
	return &http.Response{
		StatusCode: statusCode,
		Header:     make(http.Header),
		Body:       io.NopCloser(strings.NewReader(responseBody)),
		Request:    req,
	}, nil
}

type invokeFunctionDetailsTransport struct {
	t              *testing.T
	functionType   string
	inferenceURL   string
	detailsStatus  int
	invocationReq  *http.Request
	invocationBody []byte
	functionDetail *http.Request
}

func (t *invokeFunctionDetailsTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	switch {
	case req.Method == http.MethodGet && strings.Contains(req.URL.Path, "/v2/nvcf/functions/"):
		t.functionDetail = req
		status := t.detailsStatus
		if status == 0 {
			status = http.StatusOK
		}
		if status != http.StatusOK {
			return &http.Response{
				StatusCode: status,
				Header:     make(http.Header),
				Body:       io.NopCloser(strings.NewReader(`{"message":"details failed"}`)),
				Request:    req,
			}, nil
		}
		body, err := json.Marshal(struct {
			Function FunctionDto `json:"function"`
		}{
			Function: FunctionDto{
				ID:           "func-123",
				VersionID:    "ver-456",
				FunctionType: t.functionType,
				InferenceURL: t.inferenceURL,
			},
		})
		if err != nil {
			t.t.Fatalf("marshal function details: %v", err)
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       io.NopCloser(bytes.NewReader(body)),
			Request:    req,
		}, nil
	case req.Method == http.MethodPost:
		t.invocationReq = req
		body, err := io.ReadAll(req.Body)
		if err != nil {
			t.t.Fatalf("read invocation body: %v", err)
		}
		t.invocationBody = body
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       io.NopCloser(strings.NewReader(`{"ok":true}`)),
			Request:    req,
		}, nil
	default:
		t.t.Fatalf("unexpected request: %s %s", req.Method, req.URL.String())
		return nil, nil
	}
}

func TestBaseHTTPURLHost(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want string
	}{
		{"empty", "", ""},
		{"simple http", "http://elb.example.com", "elb.example.com"},
		{"https with path", "https://api.nvcf.nvidia.com/v2", "api.nvcf.nvidia.com"},
		{"with port", "http://elb.example.com:8080", "elb.example.com:8080"},
		{"with port and path", "http://elb.example.com:8080/foo", "elb.example.com:8080"},
		{"malformed returns empty", "://broken", ""},
		{"no scheme returns empty host", "elb.example.com", ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := baseHTTPURLHost(tt.in); got != tt.want {
				t.Errorf("baseHTTPURLHost(%q) = %q, want %q", tt.in, got, tt.want)
			}
		})
	}
}

func TestNewClientOAuth2UsesConfiguredTLSConfig(t *testing.T) {
	tlsConfig := &tls.Config{ServerName: "private-ca.example.test"}
	client, err := NewClient(&Config{
		AuthType:            AuthTypeOAuth2,
		OAuth2ClientID:      "client-id",
		OAuth2ClientSecret:  "client-secret",
		OAuth2TokenEndpoint: "https://auth.example.test/token",
		BaseHTTPURL:         "https://api.example.test",
		BaseGRPCURL:         "127.0.0.1:0",
		DefaultTimeout:      time.Second,
		TLSConfig:           tlsConfig,
	})
	if err != nil {
		t.Fatalf("NewClient returned error: %v", err)
	}
	defer client.Close()

	oauthTransport, ok := client.httpClient.Transport.(*oauth2.Transport)
	if !ok {
		t.Fatalf("HTTP transport = %T, want *oauth2.Transport", client.httpClient.Transport)
	}
	baseTransport, ok := oauthTransport.Base.(*http.Transport)
	if !ok {
		t.Fatalf("OAuth2 base transport = %T, want *http.Transport", oauthTransport.Base)
	}
	if baseTransport.TLSClientConfig != tlsConfig {
		t.Fatalf("TLSClientConfig = %p, want configured TLS config %p", baseTransport.TLSClientConfig, tlsConfig)
	}
}

func TestInvokeFunctionWithOptionsUsesFunctionHostnameRouting(t *testing.T) {
	tests := []struct {
		name          string
		baseInvokeURL string
		inferenceURL  string
		invokeHost    string
		wantURL       string
		wantHost      string
	}{
		{
			name:          "invocation host gets function prefix",
			baseInvokeURL: "https://invocation.example.com",
			inferenceURL:  "/echo",
			wantURL:       "https://func-123.invocation.example.com/echo",
			wantHost:      "func-123.invocation.example.com",
		},
		{
			name:          "api host gets function invocation domain",
			baseInvokeURL: "https://api.example.com",
			inferenceURL:  "/echo",
			wantURL:       "https://func-123.invocation.example.com/echo",
			wantHost:      "func-123.invocation.example.com",
		},
		{
			name:          "preserves port and base path",
			baseInvokeURL: "http://invocation.example.com:8080/base",
			inferenceURL:  "echo",
			wantURL:       "http://func-123.invocation.example.com:8080/base/echo",
			wantHost:      "func-123.invocation.example.com:8080",
		},
		{
			name:          "self hosted host header keeps gateway transport host",
			baseInvokeURL: "http://127.0.0.1:8080",
			inferenceURL:  "/echo",
			invokeHost:    "invocation.localhost",
			wantURL:       "http://127.0.0.1:8080/echo",
			wantHost:      "func-123.invocation.localhost",
		},
		{
			name:          "self hosted elb host header keeps elb transport host",
			baseInvokeURL: "http://elb.example.com",
			inferenceURL:  "/echo",
			invokeHost:    "invocation.elb.example.com",
			wantURL:       "http://elb.example.com/echo",
			wantHost:      "func-123.invocation.elb.example.com",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			capture := &invokeRequestCaptureTransport{}
			client := &Client{
				config: &Config{
					BaseInvokeURL: tt.baseInvokeURL,
					InvokeHost:    tt.invokeHost,
				},
				httpClient: &http.Client{Transport: capture},
			}

			_, err := client.InvokeFunctionWithOptions(context.Background(), "func-123", "ver-456", map[string]interface{}{"message": "hello"}, 0, &InvokeFunctionOptions{
				InferenceURL:        tt.inferenceURL,
				PollDurationSeconds: 10,
			})
			if err != nil {
				t.Fatalf("InvokeFunctionWithOptions returned error: %v", err)
			}
			if capture.req == nil {
				t.Fatal("expected invocation request to be captured")
			}
			if got := capture.req.URL.String(); got != tt.wantURL {
				t.Fatalf("request URL = %q, want %q", got, tt.wantURL)
			}
			if got := capture.req.Host; got != tt.wantHost {
				t.Fatalf("request Host = %q, want %q", got, tt.wantHost)
			}
			if got := capture.req.Header.Get("function-id"); got != "" {
				t.Fatalf("function-id header = %q, want empty", got)
			}
			if got := capture.req.Header.Get("function-version-id"); got != "" {
				t.Fatalf("function-version-id header = %q, want empty", got)
			}
			if got := capture.req.Header.Get("NVCF-POLL-SECONDS"); got != "10" {
				t.Fatalf("NVCF-POLL-SECONDS = %q, want 10", got)
			}
		})
	}
}

// TestInvokeFunctionWithOptionsVanityGateway verifies that Vanity Gateway invocations
// preserve the exact configured host without prepending the function ID.
func TestInvokeFunctionWithOptionsVanityGateway(t *testing.T) {
	tests := []struct {
		name          string
		baseInvokeURL string
		path          string
		inferenceURL  string
		vanityHost    string
		wantURL       string
		wantHost      string
	}{
		{
			name:          "vanity host with path preserves exact host and routes to path",
			baseInvokeURL: "http://127.0.0.1:8080",
			path:          "/bdd/echo",
			vanityHost:    "vanity.localhost",
			wantURL:       "http://127.0.0.1:8080/bdd/echo",
			wantHost:      "vanity.localhost",
		},
		{
			name:          "vanity host with inference-url fallback preserves exact host",
			baseInvokeURL: "https://invocation.example.com",
			inferenceURL:  "/v1/models",
			vanityHost:    "llama.api.myorg.com",
			wantURL:       "https://invocation.example.com/v1/models",
			wantHost:      "llama.api.myorg.com",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			capture := &invokeRequestCaptureTransport{}
			client := &Client{
				config: &Config{
					BaseInvokeURL: tt.baseInvokeURL,
					InvokeHost:    "invocation.localhost", // ensure normal invokeHost is overridden by VanityHost
				},
				httpClient: &http.Client{Transport: capture},
			}

			_, err := client.InvokeFunctionWithOptions(context.Background(), "func-123", "ver-456", map[string]interface{}{"message": "hello"}, 0, &InvokeFunctionOptions{
				Path:         tt.path,
				InferenceURL: tt.inferenceURL,
				VanityHost:   tt.vanityHost,
			})
			if err != nil {
				t.Fatalf("InvokeFunctionWithOptions returned error: %v", err)
			}
			if capture.req == nil {
				t.Fatal("expected invocation request to be captured")
			}
			if got := capture.req.URL.String(); got != tt.wantURL {
				t.Fatalf("request URL = %q, want %q", got, tt.wantURL)
			}
			if got := capture.req.Host; got != tt.wantHost {
				t.Fatalf("request Host = %q, want %q (must not prefix function ID)", got, tt.wantHost)
			}
		})
	}
}

func TestInvokeFunctionRoutesLLMFunctionsThroughLLMGateway(t *testing.T) {
	capture := &invokeFunctionDetailsTransport{
		t:            t,
		functionType: "LLM",
		inferenceURL: "/health",
	}
	client := &Client{
		config: &Config{
			BaseHTTPURL:   "http://api.localhost:8080",
			BaseInvokeURL: "http://127.0.0.1:8080",
			InvokeHost:    "invocation.localhost",
		},
		baseURL:    "http://api.localhost:8080",
		httpClient: &http.Client{Transport: capture},
	}

	_, err := client.InvokeFunctionWithOptions(
		context.Background(),
		"func-123",
		"ver-456",
		map[string]interface{}{"stream": true},
		0,
		&InvokeFunctionOptions{InferenceURL: "/v1/chat/completions", ModelName: "dummy-model"},
	)
	if err != nil {
		t.Fatalf("InvokeFunctionWithOptions returned error: %v", err)
	}
	if capture.functionDetail == nil {
		t.Fatal("expected function details request")
	}
	if capture.invocationReq == nil {
		t.Fatal("expected invocation request")
	}
	if got, want := capture.invocationReq.URL.String(), "http://127.0.0.1:8080/v1/chat/completions"; got != want {
		t.Fatalf("request URL = %q, want %q", got, want)
	}
	if got, want := capture.invocationReq.Host, "llm.localhost"; got != want {
		t.Fatalf("request Host = %q, want %q", got, want)
	}
	assertInvocationBodyField(t, capture.invocationBody, "model", "func-123/dummy-model")
}

func TestInvokeFunctionRoutesLLMFunctionsWithExplicitOpenAIPath(t *testing.T) {
	capture := &invokeFunctionDetailsTransport{
		t:            t,
		functionType: "LLM",
		inferenceURL: "/health",
	}
	client := &Client{
		config: &Config{
			BaseHTTPURL:   "http://api.localhost:8080",
			BaseInvokeURL: "http://127.0.0.1:8080",
			InvokeHost:    "invocation.localhost",
		},
		baseURL:    "http://api.localhost:8080",
		httpClient: &http.Client{Transport: capture},
	}

	_, err := client.InvokeFunctionWithOptions(
		context.Background(),
		"func-123",
		"ver-456",
		map[string]interface{}{"input": "hello"},
		0,
		&InvokeFunctionOptions{InferenceURL: "/v1/embeddings", ModelName: "dummy-model"},
	)
	if err != nil {
		t.Fatalf("InvokeFunctionWithOptions returned error: %v", err)
	}
	if capture.functionDetail == nil {
		t.Fatal("expected function details request")
	}
	if capture.invocationReq == nil {
		t.Fatal("expected invocation request")
	}
	if got, want := capture.invocationReq.URL.String(), "http://127.0.0.1:8080/v1/embeddings"; got != want {
		t.Fatalf("request URL = %q, want %q", got, want)
	}
	if got, want := capture.invocationReq.Host, "llm.localhost"; got != want {
		t.Fatalf("request Host = %q, want %q", got, want)
	}
	assertInvocationBodyField(t, capture.invocationBody, "model", "func-123/dummy-model")
}

func TestInvokeFunctionOverridesRequestBodyModelForLLMFunctions(t *testing.T) {
	capture := &invokeFunctionDetailsTransport{
		t:            t,
		functionType: "LLM",
		inferenceURL: "/health",
	}
	client := &Client{
		config: &Config{
			BaseHTTPURL:   "http://api.localhost:8080",
			BaseInvokeURL: "http://127.0.0.1:8080",
			InvokeHost:    "invocation.localhost",
		},
		baseURL:    "http://api.localhost:8080",
		httpClient: &http.Client{Transport: capture},
	}
	var logOutput bytes.Buffer
	oldOutput := log.Writer()
	log.SetOutput(&logOutput)
	t.Cleanup(func() {
		log.SetOutput(oldOutput)
	})

	_, err := client.InvokeFunctionWithOptions(
		context.Background(),
		"func-123",
		"ver-456",
		map[string]interface{}{"model": "user-supplied-model", "input": "hello"},
		0,
		&InvokeFunctionOptions{InferenceURL: "/v1/embeddings", ModelName: "dummy-model"},
	)
	if err != nil {
		t.Fatalf("InvokeFunctionWithOptions returned error: %v", err)
	}

	assertInvocationBodyField(t, capture.invocationBody, "model", "func-123/dummy-model")
	if got := logOutput.String(); !strings.Contains(got, "WARNING: request body model") {
		t.Fatalf("log output = %q, want request body model warning", got)
	}
}

func TestInvokeFunctionRequiresModelNameForLLMFunctions(t *testing.T) {
	capture := &invokeFunctionDetailsTransport{
		t:            t,
		functionType: "LLM",
		inferenceURL: "/health",
	}
	client := &Client{
		config: &Config{
			BaseHTTPURL:   "http://api.localhost:8080",
			BaseInvokeURL: "http://127.0.0.1:8080",
			InvokeHost:    "invocation.localhost",
		},
		baseURL:    "http://api.localhost:8080",
		httpClient: &http.Client{Transport: capture},
	}

	_, err := client.InvokeFunctionWithOptions(
		context.Background(),
		"func-123",
		"ver-456",
		map[string]interface{}{"stream": true},
		0,
		&InvokeFunctionOptions{InferenceURL: "/v1/chat/completions"},
	)
	if err == nil {
		t.Fatal("expected model-name required error")
	}
	if !strings.Contains(err.Error(), "model-name is required") {
		t.Fatalf("error = %q, want model-name required", err.Error())
	}
	if capture.invocationReq != nil {
		t.Fatal("unexpected invocation request")
	}
}

func TestInvokeFunctionRequiresInferenceURLForLLMFunctions(t *testing.T) {
	capture := &invokeFunctionDetailsTransport{
		t:            t,
		functionType: "LLM",
		inferenceURL: "/health",
	}
	client := &Client{
		config: &Config{
			BaseHTTPURL:   "http://api.localhost:8080",
			BaseInvokeURL: "http://127.0.0.1:8080",
			InvokeHost:    "invocation.localhost",
		},
		baseURL:    "http://api.localhost:8080",
		httpClient: &http.Client{Transport: capture},
	}

	_, err := client.InvokeFunctionWithOptions(
		context.Background(),
		"func-123",
		"ver-456",
		map[string]interface{}{"stream": true},
		0,
		&InvokeFunctionOptions{ModelName: "dummy-model"},
	)
	if err == nil {
		t.Fatal("expected inference-url required error")
	}
	if !strings.Contains(err.Error(), "inference-url is required") {
		t.Fatalf("error = %q, want inference-url required", err.Error())
	}
	if capture.invocationReq != nil {
		t.Fatal("unexpected invocation request")
	}
}

func TestInvokeFunctionFallsBackToExplicitPathWhenDetailsLookupFails(t *testing.T) {
	capture := &invokeFunctionDetailsTransport{
		t:             t,
		detailsStatus: http.StatusInternalServerError,
	}
	client := &Client{
		config: &Config{
			BaseInvokeURL: "https://invocation.example.com",
		},
		httpClient: &http.Client{Transport: capture},
	}
	var logOutput bytes.Buffer
	oldOutput := log.Writer()
	log.SetOutput(&logOutput)
	t.Cleanup(func() {
		log.SetOutput(oldOutput)
	})

	_, err := client.InvokeFunctionWithOptions(
		context.Background(),
		"func-123",
		"ver-456",
		map[string]interface{}{"message": "hello"},
		0,
		&InvokeFunctionOptions{InferenceURL: "/echo", ModelName: "dummy-model"},
	)
	if err != nil {
		t.Fatalf("InvokeFunctionWithOptions returned error: %v", err)
	}
	if capture.functionDetail == nil {
		t.Fatal("expected function details request")
	}
	if capture.invocationReq == nil {
		t.Fatal("expected invocation request")
	}
	if got, want := capture.invocationReq.URL.String(), "https://func-123.invocation.example.com/echo"; got != want {
		t.Fatalf("request URL = %q, want %q", got, want)
	}
	assertInvocationBodyFieldAbsent(t, capture.invocationBody, "model")
	if got := logOutput.String(); !strings.Contains(got, "WARNING: model-name ignored") {
		t.Fatalf("log output = %q, want model-name ignored warning", got)
	}
}

func TestFunctionWritesSurfaceRoutingMethodRejectionUnchanged(t *testing.T) {
	routingMethod := "pulsar;seed=x,y"
	rejection := `{"detail":"Model 'dummy-model': routingMethod must not contain commas"}`
	newClient := func() *Client {
		return &Client{
			config:  &Config{Token: "token"},
			baseURL: "https://api.example.com",
			httpClient: &http.Client{Transport: &updateRequestCaptureTransport{
				statusCode:   http.StatusBadRequest,
				responseBody: rejection,
			}},
		}
	}
	llmConfig := &LLMConfigDto{URIs: []string{"/v1/chat/completions"}, RoutingMethod: &routingMethod}
	want := "API error 400: " + rejection

	_, err := newClient().CreateFunction(context.Background(), &CreateFunctionRequest{
		Name:         "verbatim-test",
		InferenceURL: "/v1/chat/completions",
		Models:       []ArtifactDto{{Name: "dummy-model", LLMConfig: llmConfig}},
	})
	if err == nil || err.Error() != want {
		t.Fatalf("create error = %v, want %q", err, want)
	}

	err = newClient().UpdateFunctionMetadata(context.Background(), "func-123", "ver-456", &UpdateFunctionMetadataRequest{
		ModelUpdates: []ModelUpdateDto{{
			ModelName: "dummy-model",
			LLMConfig: &LLMConfigUpdateDto{RoutingMethod: &routingMethod},
		}},
	})
	if err == nil || err.Error() != want {
		t.Fatalf("update error = %v, want %q", err, want)
	}
}

func TestUpdateFunctionMetadataSendsModelUpdatesToFunctionEndpoint(t *testing.T) {
	routingMethod := "round_robin"
	tokenRateLimit := "1000-M"
	capture := &updateRequestCaptureTransport{}
	client := &Client{
		config:     &Config{Token: "token"},
		baseURL:    "https://api.example.com",
		httpClient: &http.Client{Transport: capture},
	}

	err := client.UpdateFunctionMetadata(context.Background(), "func-123", "ver-456", &UpdateFunctionMetadataRequest{
		Tags: []string{"production"},
		ModelUpdates: []ModelUpdateDto{
			{
				ModelName: "dummy-model",
				LLMConfig: &LLMConfigUpdateDto{
					RoutingMethod:  &routingMethod,
					TokenRateLimit: &tokenRateLimit,
				},
			},
		},
	})
	if err != nil {
		t.Fatalf("UpdateFunctionMetadata returned error: %v", err)
	}
	if capture.req == nil {
		t.Fatal("expected update request")
	}
	if got, want := capture.req.Method, http.MethodPut; got != want {
		t.Fatalf("method = %q, want %q", got, want)
	}
	if got, want := capture.req.URL.Path, "/v2/nvcf/functions/func-123/versions/ver-456"; got != want {
		t.Fatalf("path = %q, want %q", got, want)
	}

	var payload map[string]interface{}
	if err := json.Unmarshal(capture.body, &payload); err != nil {
		t.Fatalf("unmarshal request body: %v", err)
	}
	modelUpdates, ok := payload["modelUpdates"].([]interface{})
	if !ok || len(modelUpdates) != 1 {
		t.Fatalf("modelUpdates = %#v, want one update", payload["modelUpdates"])
	}
	modelUpdate := modelUpdates[0].(map[string]interface{})
	if got, want := modelUpdate["modelName"], "dummy-model"; got != want {
		t.Fatalf("modelName = %#v, want %q", got, want)
	}
	llmConfig := modelUpdate["llmConfig"].(map[string]interface{})
	if got, want := llmConfig["routingMethod"], "round_robin"; got != want {
		t.Fatalf("routingMethod = %#v, want %q", got, want)
	}
	if got, want := llmConfig["tokenRateLimit"], "1000-M"; got != want {
		t.Fatalf("tokenRateLimit = %#v, want %q", got, want)
	}
}

func TestCreateFunctionSendsLLMInvocationConfig(t *testing.T) {
	capture := &updateRequestCaptureTransport{
		responseBody: `{
			"function": {
				"id": "func-123",
				"versionId": "ver-456",
				"llmInvocationConfig": {
					"priority": {
						"defaultPriority": 0,
						"perAccountPriority": {"account-1": 3}
					}
				}
			}
		}`,
	}
	client := &Client{
		config:     &Config{Token: "token"},
		baseURL:    "https://api.example.com",
		httpClient: &http.Client{Transport: capture},
	}

	result, err := client.CreateFunction(context.Background(), &CreateFunctionRequest{
		Name:          "llm-function",
		InferenceURL:  "/v1/chat/completions",
		InferencePort: 8000,
		FunctionType:  "LLM",
		LLMInvocationConfig: &LLMInvocationConfigDto{
			Priority: &PriorityDto{
				DefaultPriority: ptrUint32(0),
				PerAccountPriority: map[string]uint32{
					"account-1": 3,
				},
			},
		},
	})
	if err != nil {
		t.Fatalf("CreateFunction returned error: %v", err)
	}
	if capture.req == nil {
		t.Fatal("expected create request")
	}
	if got, want := capture.req.Method, http.MethodPost; got != want {
		t.Fatalf("method = %q, want %q", got, want)
	}
	if got, want := capture.req.URL.Path, "/v2/nvcf/functions"; got != want {
		t.Fatalf("path = %q, want %q", got, want)
	}

	var payload map[string]interface{}
	if err := json.Unmarshal(capture.body, &payload); err != nil {
		t.Fatalf("unmarshal request body: %v", err)
	}
	invocationConfig, ok := payload["llmInvocationConfig"].(map[string]interface{})
	if !ok {
		t.Fatalf("llmInvocationConfig = %#v, want object", payload["llmInvocationConfig"])
	}
	priority, ok := invocationConfig["priority"].(map[string]interface{})
	if !ok {
		t.Fatalf("priority = %#v, want object", invocationConfig["priority"])
	}
	if got, want := priority["defaultPriority"], float64(0); got != want {
		t.Fatalf("defaultPriority = %#v, want %#v", got, want)
	}
	perAccountPriority, ok := priority["perAccountPriority"].(map[string]interface{})
	if !ok {
		t.Fatalf("perAccountPriority = %#v, want object", priority["perAccountPriority"])
	}
	if got, want := perAccountPriority["account-1"], float64(3); got != want {
		t.Fatalf("perAccountPriority[account-1] = %#v, want %#v", got, want)
	}
	assertLLMInvocationConfig(t, result.Function.LLMInvocationConfig, 0, map[string]uint32{"account-1": 3})
}

func TestUpdateFunctionMetadataSendsAndClearsLLMInvocationConfig(t *testing.T) {
	tests := []struct {
		name   string
		config *LLMInvocationConfigDto
		assert func(*testing.T, map[string]interface{})
	}{
		{
			name: "configured priority",
			config: &LLMInvocationConfigDto{
				Priority: &PriorityDto{
					DefaultPriority: ptrUint32(7),
				},
			},
			assert: func(t *testing.T, invocationConfig map[string]interface{}) {
				t.Helper()
				priority, ok := invocationConfig["priority"].(map[string]interface{})
				if !ok {
					t.Fatalf("priority = %#v, want object", invocationConfig["priority"])
				}
				if got, want := priority["defaultPriority"], float64(7); got != want {
					t.Fatalf("defaultPriority = %#v, want %#v", got, want)
				}
			},
		},
		{
			name:   "cleared configuration",
			config: &LLMInvocationConfigDto{},
			assert: func(t *testing.T, invocationConfig map[string]interface{}) {
				t.Helper()
				if len(invocationConfig) != 0 {
					t.Fatalf("llmInvocationConfig = %#v, want empty object", invocationConfig)
				}
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			capture := &updateRequestCaptureTransport{}
			client := &Client{
				config:     &Config{Token: "token"},
				baseURL:    "https://api.example.com",
				httpClient: &http.Client{Transport: capture},
			}

			err := client.UpdateFunctionMetadata(context.Background(), "func-123", "ver-456", &UpdateFunctionMetadataRequest{
				LLMInvocationConfig: tt.config,
			})
			if err != nil {
				t.Fatalf("UpdateFunctionMetadata returned error: %v", err)
			}
			if capture.req == nil {
				t.Fatal("expected update request")
			}
			if got, want := capture.req.Method, http.MethodPut; got != want {
				t.Fatalf("method = %q, want %q", got, want)
			}
			if got, want := capture.req.URL.Path, "/v2/nvcf/functions/func-123/versions/ver-456"; got != want {
				t.Fatalf("path = %q, want %q", got, want)
			}

			var payload map[string]interface{}
			if err := json.Unmarshal(capture.body, &payload); err != nil {
				t.Fatalf("unmarshal request body: %v", err)
			}
			invocationConfig, ok := payload["llmInvocationConfig"].(map[string]interface{})
			if !ok {
				t.Fatalf("llmInvocationConfig = %#v, want object", payload["llmInvocationConfig"])
			}
			tt.assert(t, invocationConfig)
		})
	}
}

func TestGetFunctionDecodesLLMInvocationConfig(t *testing.T) {
	capture := &updateRequestCaptureTransport{
		responseBody: functionResponseWithPriorityJSON,
	}
	client := &Client{
		config:     &Config{Token: "token"},
		baseURL:    "https://api.example.com",
		httpClient: &http.Client{Transport: capture},
	}

	result, err := client.GetFunction(context.Background(), "func-123", "ver-456")
	if err != nil {
		t.Fatalf("GetFunction returned error: %v", err)
	}
	assertLLMInvocationConfig(t, result.Function.LLMInvocationConfig, 0, map[string]uint32{"account-1": 3})
}

func TestGetFunctionDetailsDecodesLLMInvocationConfig(t *testing.T) {
	capture := &updateRequestCaptureTransport{
		responseBody: functionResponseWithPriorityJSON,
	}
	client := &Client{
		config:     &Config{Token: "token"},
		baseURL:    "https://api.example.com",
		httpClient: &http.Client{Transport: capture},
	}

	result, err := client.GetFunctionDetails(context.Background(), "func-123", "ver-456")
	if err != nil {
		t.Fatalf("GetFunctionDetails returned error: %v", err)
	}
	assertLLMInvocationConfig(t, result.LLMInvocationConfig, 0, map[string]uint32{"account-1": 3})

	encoded, err := json.Marshal(result)
	if err != nil {
		t.Fatalf("marshal function details: %v", err)
	}
	if !strings.Contains(string(encoded), `"defaultPriority":0`) {
		t.Fatalf("JSON output %s does not preserve explicit defaultPriority 0", encoded)
	}
}

func TestListFunctionsDecodesLLMInvocationConfig(t *testing.T) {
	capture := &updateRequestCaptureTransport{
		responseBody: `{"functions":[` + functionWithPriorityJSON + `]}`,
	}
	client := &Client{
		config:     &Config{Token: "token"},
		baseURL:    "https://api.example.com",
		httpClient: &http.Client{Transport: capture},
	}

	result, err := client.ListFunctions(context.Background())
	if err != nil {
		t.Fatalf("ListFunctions returned error: %v", err)
	}
	if len(result.Functions) != 1 {
		t.Fatalf("functions length = %d, want 1", len(result.Functions))
	}
	assertLLMInvocationConfig(t, result.Functions[0].LLMInvocationConfig, 0, map[string]uint32{"account-1": 3})
}

const functionWithPriorityJSON = `{
	"id": "func-123",
	"versionId": "ver-456",
	"llmInvocationConfig": {
		"priority": {
			"defaultPriority": 0,
			"perAccountPriority": {"account-1": 3}
		}
	}
}`

const functionResponseWithPriorityJSON = `{"function":` + functionWithPriorityJSON + `}`

func assertLLMInvocationConfig(t *testing.T, config *LLMInvocationConfigDto, defaultPriority uint32, perAccountPriority map[string]uint32) {
	t.Helper()
	if config == nil {
		t.Fatal("llmInvocationConfig is nil")
	}
	if config.Priority == nil {
		t.Fatal("priority is nil")
	}
	if config.Priority.DefaultPriority == nil {
		t.Fatal("defaultPriority is nil")
	}
	if got := *config.Priority.DefaultPriority; got != defaultPriority {
		t.Fatalf("defaultPriority = %d, want %d", got, defaultPriority)
	}
	if len(config.Priority.PerAccountPriority) != len(perAccountPriority) {
		t.Fatalf("perAccountPriority = %#v, want %#v", config.Priority.PerAccountPriority, perAccountPriority)
	}
	for account, want := range perAccountPriority {
		if got := config.Priority.PerAccountPriority[account]; got != want {
			t.Fatalf("perAccountPriority[%s] = %d, want %d", account, got, want)
		}
	}
}

func TestLLMInvocationURLDerivesHostFromInvocationURL(t *testing.T) {
	tests := []struct {
		name          string
		baseInvokeURL string
		want          string
	}{
		{
			name:          "invocation domain",
			baseInvokeURL: "https://invocation.example.com",
			want:          "https://llm.invocation.example.com/v1/chat/completions",
		},
		{
			name:          "invocation domain with port",
			baseInvokeURL: "https://invocation.example.com:8443",
			want:          "https://llm.invocation.example.com:8443/v1/chat/completions",
		},
		{
			name:          "api domain",
			baseInvokeURL: "https://api.example.com",
			want:          "https://llm.invocation.example.com/v1/chat/completions",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := llmInvocationURL(tt.baseInvokeURL, "/v1/chat/completions")
			if err != nil {
				t.Fatalf("llmInvocationURL returned error: %v", err)
			}
			if got != tt.want {
				t.Fatalf("llmInvocationURL = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestLLMInvocationHostPreservesPort(t *testing.T) {
	if got, want := llmInvocationHost("invocation.localhost:8080"), "llm.localhost:8080"; got != want {
		t.Fatalf("llmInvocationHost = %q, want %q", got, want)
	}
}

func TestDirectInvocationURLValidationAndPathHandling(t *testing.T) {
	tests := []struct {
		name          string
		baseInvokeURL string
		functionID    string
		inferenceURL  string
		want          string
		wantErr       string
	}{
		{
			name:          "malformed URL",
			baseInvokeURL: "http://%",
			functionID:    "fn",
			wantErr:       "failed to parse invoke URL \"http://%\": parse \"http://%\": invalid URL escape \"%\"",
		},
		{
			name:          "URL without scheme and host",
			baseInvokeURL: "invocation.example.com",
			functionID:    "fn",
			wantErr:       "invoke URL must include scheme and host: \"invocation.example.com\"",
		},
		{
			name:          "fallback function-specific invocation domain",
			baseInvokeURL: "https://custom.example.com",
			functionID:    "fn",
			inferenceURL:  "/predict",
			want:          "https://fn.invocation.custom.example.com/predict",
		},
		{
			name:          "preserve trailing inference slash",
			baseInvokeURL: "https://invocation.example.com",
			functionID:    "fn",
			inferenceURL:  "/v1/",
			want:          "https://fn.invocation.example.com/v1/",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := directInvocationURL(tt.baseInvokeURL, tt.functionID, tt.inferenceURL)
			if tt.wantErr != "" {
				if err == nil {
					t.Fatal("directInvocationURL returned no error")
				}
				if err.Error() != tt.wantErr {
					t.Fatalf("directInvocationURL error = %q, want %q", err.Error(), tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("directInvocationURL returned error: %v", err)
			}
			if got != tt.want {
				t.Fatalf("directInvocationURL = %q, want %q", got, tt.want)
			}
		})
	}
}

func assertInvocationBodyField(t *testing.T, body []byte, key, want string) {
	t.Helper()

	var got map[string]interface{}
	if err := json.Unmarshal(body, &got); err != nil {
		t.Fatalf("unmarshal invocation body: %v", err)
	}
	if got[key] != want {
		t.Fatalf("request body %s = %v, want %q", key, got[key], want)
	}
}

func assertInvocationBodyFieldAbsent(t *testing.T, body []byte, key string) {
	t.Helper()

	var got map[string]interface{}
	if err := json.Unmarshal(body, &got); err != nil {
		t.Fatalf("unmarshal invocation body: %v", err)
	}
	if _, ok := got[key]; ok {
		t.Fatalf("request body unexpectedly has %s = %v", key, got[key])
	}
}

// TestJWTRequirementForWriteOperations tests that all write operations require JWT token
func TestJWTRequirementForWriteOperations(t *testing.T) {
	tests := []struct {
		name          string
		operation     func(*Client) error
		expectedError string
	}{
		{
			name: "CreateFunction requires JWT",
			operation: func(c *Client) error {
				_, err := c.CreateFunction(context.Background(), &CreateFunctionRequest{
					Name:           "test",
					InferenceURL:   "/test",
					ContainerImage: "test:latest",
					InferencePort:  8080,
				})
				return err
			},
			expectedError: "function creation requires NVCF_TOKEN or NVCF_API_KEY with 'register_function' scope",
		},
		{
			name: "DeployFunction requires JWT",
			operation: func(c *Client) error {
				return c.DeployFunction(context.Background(), "func-id", "ver-id", &FunctionDeploymentRequest{
					DeploymentSpecifications: []GPUSpecificationDto{
						{
							GPU:          "L40S",
							InstanceType: "test",
							MinInstances: 0,
							MaxInstances: 1,
						},
					},
				})
			},
			expectedError: "function deployment requires NVCF_TOKEN or NVCF_API_KEY with 'deploy_function' scope",
		},
		{
			name: "UpdateFunctionMetadata requires JWT",
			operation: func(c *Client) error {
				return c.UpdateFunctionMetadata(context.Background(), "func-id", "ver-id", &UpdateFunctionMetadataRequest{
					Tags: []string{"test"},
				})
			},
			expectedError: "function update requires NVCF_TOKEN or NVCF_API_KEY with 'update_function' scope",
		},
		{
			name: "DeleteFunction requires JWT",
			operation: func(c *Client) error {
				return c.DeleteFunction(context.Background(), "func-id", "ver-id")
			},
			expectedError: "function deletion requires NVCF_TOKEN or NVCF_API_KEY with 'delete_function' scope",
		},
		{
			name: "UpdateGpuSpecification requires JWT",
			operation: func(c *Client) error {
				_, err := c.UpdateGpuSpecification(context.Background(), "dep-id", "spec-id", &UpdateGpuSpecificationRequest{
					MaxInstances: ptrInt(2),
				})
				return err
			},
			expectedError: "deployment update requires NVCF_TOKEN or NVCF_API_KEY with 'deploy_function' scope",
		},
		{
			name: "DeleteDeployment requires JWT",
			operation: func(c *Client) error {
				return c.DeleteDeployment(context.Background(), "func-id", "ver-id", false)
			},
			expectedError: "deployment deletion requires NVCF_TOKEN or NVCF_API_KEY with 'deploy_function' scope",
		},
	}

	// Create client without JWT token and without API key
	client := &Client{
		config: &Config{
			APIKey: "", // No API key
			Token:  "", // No JWT token
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.operation(client)
			if err == nil {
				t.Errorf("Expected error but got nil")
				return
			}
			if err.Error() != tt.expectedError {
				t.Errorf("Expected error %q, got %q", tt.expectedError, err.Error())
			}
		})
	}
}

func TestDeployFunctionValidation(t *testing.T) {
	tests := []struct {
		name           string
		specifications []GPUSpecificationDto
		wantError      string
	}{
		{
			name:      "empty deployment specifications",
			wantError: "deploymentSpecifications is required (at least 1 specification must be provided)",
		},
		{
			name: "missing GPU",
			specifications: []GPUSpecificationDto{{
				InstanceType: "test",
				MaxInstances: 1,
			}},
			wantError: "deploymentSpecifications[0].gpu is required",
		},
		{
			name: "missing instance type",
			specifications: []GPUSpecificationDto{{
				GPU:          "L40S",
				MaxInstances: 1,
			}},
			wantError: "deploymentSpecifications[0].instanceType is required",
		},
		{
			name: "negative minimum instances",
			specifications: []GPUSpecificationDto{{
				GPU:          "L40S",
				InstanceType: "test",
				MinInstances: -1,
				MaxInstances: 1,
			}},
			wantError: "deploymentSpecifications[0].minInstances must be >= 0",
		},
		{
			name: "nonpositive maximum instances",
			specifications: []GPUSpecificationDto{{
				GPU:          "L40S",
				InstanceType: "test",
				MaxInstances: 0,
			}},
			wantError: "deploymentSpecifications[0].maxInstances must be > 0",
		},
		{
			name: "minimum exceeds maximum instances",
			specifications: []GPUSpecificationDto{{
				GPU:          "L40S",
				InstanceType: "test",
				MinInstances: 2,
				MaxInstances: 1,
			}},
			wantError: "deploymentSpecifications[0].minInstances (2) cannot be greater than maxInstances (1)",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := &Client{config: &Config{}}
			err := c.DeployFunction(context.Background(), "func-id", "ver-id", &FunctionDeploymentRequest{
				DeploymentSpecifications: tt.specifications,
			})
			if err == nil {
				t.Fatal("expected validation error, got nil")
			}
			if err.Error() != tt.wantError {
				t.Fatalf("error = %q, want %q", err.Error(), tt.wantError)
			}
		})
	}
}

// TestIsAdminOperation tests the isAdminOperation function
func TestIsAdminOperation(t *testing.T) {
	tests := []struct {
		name     string
		method   string
		path     string
		expected bool
		reason   string
	}{
		// ADMIN OPERATIONS - Should return TRUE (use JWT)
		{
			name:     "Function creation",
			method:   "POST",
			path:     "/v2/nvcf/functions",
			expected: true,
			reason:   "Function creation requires register_function",
		},
		{
			name:     "Function deployment",
			method:   "POST",
			path:     "/v2/nvcf/deployments/functions/id/versions/vid",
			expected: true,
			reason:   "Deployment requires admin:deploy_function",
		},
		{
			name:     "Function deletion",
			method:   "DELETE",
			path:     "/v2/nvcf/functions/id/versions/vid",
			expected: true,
			reason:   "Deletion requires admin:delete_function",
		},
		{
			name:     "Deployment deletion",
			method:   "DELETE",
			path:     "/v2/nvcf/deployments/functions/id/versions/vid",
			expected: true,
			reason:   "Deployment deletion requires admin:deploy_function",
		},
		{
			name:     "Function update",
			method:   "PUT",
			path:     "/v2/nvcf/functions/id/versions/vid",
			expected: true,
			reason:   "Function update requires admin:update_function",
		},
		{
			name:     "Deployment update (GPU spec PATCH)",
			method:   "PATCH",
			path:     "/v2/nvcf/deployments/dep-id/gpu-specifications/spec-id",
			expected: true,
			reason:   "Deployment update requires admin:deploy_function",
		},
		{
			name:     "Registry credentials",
			method:   "POST",
			path:     "/v2/nvcf/registry-credentials",
			expected: true,
			reason:   "Registry management requires admin scope",
		},
		{
			name:     "Recognized registries",
			method:   "GET",
			path:     "/v2/nvcf/recognized-registries",
			expected: true,
			reason:   "Registry management requires admin scope",
		},
		{
			name:     "Secret management",
			method:   "PUT",
			path:     "/v2/nvcf/accounts/test/secrets/functions/id/versions/vid",
			expected: true,
			reason:   "Secret management requires admin:update_secrets",
		},
		{
			name:     "List functions admin",
			method:   "GET",
			path:     "/v2/nvcf/functions",
			expected: true,
			reason:   "List all functions requires admin:list_functions",
		},
		{
			name:     "Account management",
			method:   "GET",
			path:     "/v2/nvcf/accounts",
			expected: true,
			reason:   "Account management requires account_setup scope",
		},

		// USER OPERATIONS - Should return FALSE (allow API key)
		{
			name:     "Get function details",
			method:   "GET",
			path:     "/v2/nvcf/functions/id/versions/vid",
			expected: false,
			reason:   "Get function details is a read operation",
		},
		{
			name:     "List function versions",
			method:   "GET",
			path:     "/v2/nvcf/functions/id/versions",
			expected: false,
			reason:   "List versions is a read operation",
		},
		{
			name:     "Direct invocation path",
			method:   "POST",
			path:     "/echo",
			expected: false,
			reason:   "Direct invocation is a user operation",
		},
		{
			name:     "Queue position",
			method:   "GET",
			path:     "/v2/nvcf/queues/request-id/position",
			expected: false,
			reason:   "Queue position is a user operation",
		},
		{
			name:     "Queue details for function",
			method:   "GET",
			path:     "/v2/nvcf/queues/functions/id",
			expected: false,
			reason:   "Queue details is a user operation with queue_details scope",
		},
		{
			name:     "Queue details for function version",
			method:   "GET",
			path:     "/v2/nvcf/queues/functions/id/versions/vid",
			expected: false,
			reason:   "Queue details is a user operation with queue_details scope",
		},
		{
			name:     "List cluster groups",
			method:   "GET",
			path:     "/v2/nvcf/clusterGroups",
			expected: false,
			reason:   "Cluster groups listing is a user operation",
		},
	}

	client := &Client{
		config: &Config{},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := client.isAdminOperation(tt.method, tt.path)
			if result != tt.expected {
				t.Errorf("isAdminOperation(%s, %s) = %v, expected %v\nReason: %s",
					tt.method, tt.path, result, tt.expected, tt.reason)
			}
		})
	}
}

// TestUpdateGpuSpecificationHappyPath verifies the CLI sends PATCH to the
// per-GPU-spec endpoint with the narrowed body.
func TestUpdateGpuSpecificationHappyPath(t *testing.T) {
	var gotMethod, gotPath string
	var gotBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotMethod = r.Method
		gotPath = r.URL.Path
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &gotBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"gpuSpecification":{"gpuSpecificationId":"spec-id","gpu":"H100","instanceType":"NCP.GPU.H100_1x","minInstances":0,"maxInstances":3}}`))
	}))
	defer srv.Close()

	c := &Client{
		config:     &Config{Token: "jwt", BaseHTTPURL: srv.URL},
		httpClient: srv.Client(),
		baseURL:    srv.URL,
	}

	resp, err := c.UpdateGpuSpecification(context.Background(), "dep-id", "spec-id",
		&UpdateGpuSpecificationRequest{MaxInstances: ptrInt(3)})
	if err != nil {
		t.Fatalf("UpdateGpuSpecification returned error: %v", err)
	}

	if gotMethod != "PATCH" {
		t.Errorf("expected PATCH, got %s", gotMethod)
	}
	wantPath := "/v2/nvcf/deployments/dep-id/gpu-specifications/spec-id"
	if gotPath != wantPath {
		t.Errorf("expected path %s, got %s", wantPath, gotPath)
	}
	if v, ok := gotBody["maxInstances"].(float64); !ok || int(v) != 3 {
		t.Errorf("expected body maxInstances=3, got %v", gotBody["maxInstances"])
	}
	for _, forbidden := range []string{"gpu", "instanceType", "deploymentSpecifications", "backend", "clusters", "availabilityZones", "maxRequestConcurrency", "preferredOrder"} {
		if _, present := gotBody[forbidden]; present {
			t.Errorf("body should not contain %q (PATCH rejects it); got body keys: %v", forbidden, keys(gotBody))
		}
	}
	if resp.GpuSpecification.MaxInstances != 3 {
		t.Errorf("expected response maxInstances=3, got %d", resp.GpuSpecification.MaxInstances)
	}
}

func keys(m map[string]any) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	return out
}

// Silence unused-import warning when the file has no other strings usage.
var _ = strings.Join

// TestGetAccountID tests the getAccountID function
func TestGetAccountID(t *testing.T) {
	tests := []struct {
		name     string
		config   *Config
		expected string
	}{
		{
			name: "Use cluster config account",
			config: &Config{
				ClusterConfig: &ClusterConfig{
					NVCFAccount: "test-cluster-account",
				},
				ClientID: "test-client",
			},
			expected: "test-cluster-account",
		},
		{
			name: "Use client ID when no cluster config",
			config: &Config{
				ClientID: "test-client-id",
			},
			expected: "test-client-id",
		},
		{
			name:     "Default to nvcf-default",
			config:   &Config{},
			expected: "nvcf-default",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			client := &Client{
				config: tt.config,
			}
			result := client.getAccountID()
			if result != tt.expected {
				t.Errorf("getAccountID() = %q, expected %q", result, tt.expected)
			}
		})
	}
}

// TestAPIKeyScopeRestrictions tests that API keys are limited to read-only operations
func TestAPIKeyScopeRestrictions(t *testing.T) {
	// This test documents which operations should work with API key only
	readOnlyOperations := []string{
		"invoke_function",
		"list_functions",
		"queue_details",
		"list_functions_details",
	}

	writeOperations := []string{
		"register_function",
		"deploy_function",
		"update_function",
		"delete_function",
		"manage_registry_credentials",
		"manage_telemetries",
		"authorize_clients",
	}

	t.Run("Read-only operations allowed with API key", func(t *testing.T) {
		for _, op := range readOnlyOperations {
			t.Logf("API key should support: %s", op)
		}
	})

	t.Run("Write operations NOT allowed with API key", func(t *testing.T) {
		for _, op := range writeOperations {
			t.Logf("API key should NOT support: %s (requires JWT)", op)
		}
	})
}

// TestCrossAccountEndpointSelection tests that JWT operations use cross-account endpoints
func TestCrossAccountEndpointSelection(t *testing.T) {
	tests := []struct {
		name            string
		config          *Config
		operation       string
		expectedAccount string
	}{
		{
			name: "Function creation with JWT and cluster config",
			config: &Config{
				Token: "jwt-token",
				ClusterConfig: &ClusterConfig{
					NVCFAccount: "test-account",
				},
			},
			operation:       "create",
			expectedAccount: "test-account",
		},
		{
			name: "Function creation with JWT and client ID",
			config: &Config{
				Token:    "jwt-token",
				ClientID: "client-123",
			},
			operation:       "create",
			expectedAccount: "client-123",
		},
		{
			name: "Function creation with JWT and no account info",
			config: &Config{
				Token: "jwt-token",
			},
			operation:       "create",
			expectedAccount: "nvcf-default",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			client := &Client{
				config: tt.config,
			}

			account := client.getAccountID()
			if account != tt.expectedAccount {
				t.Errorf("getAccountID() = %q, expected %q", account, tt.expectedAccount)
			}

			// Verify the account ID is correctly determined (for logging/debugging purposes)
			// Note: We now use regular endpoints (/v2/nvcf/functions) instead of cross-account endpoints
			switch tt.operation {
			case "create":
				expectedEndpoint := "/v2/nvcf/functions"
				t.Logf("Create function would use endpoint: %s (account: %s)", expectedEndpoint, account)
			case "deploy":
				expectedEndpoint := "/v2/nvcf/deployments/functions/{id}/versions/{vid}"
				t.Logf("Deploy function would use endpoint: %s (account: %s)", expectedEndpoint, account)
			case "update":
				expectedEndpoint := "/v2/nvcf/functions/{id}/versions/{vid}"
				t.Logf("Update function would use endpoint: %s (account: %s)", expectedEndpoint, account)
			case "delete":
				expectedEndpoint := "/v2/nvcf/functions/{id}/versions/{vid}"
				t.Logf("Delete function would use endpoint: %s (account: %s)", expectedEndpoint, account)
			}
		})
	}
}

// TestGetTokenWithFallback tests token loading priority: env > config > state
func TestGetTokenWithFallback(t *testing.T) {
	// Helper to create temp config file
	createTempConfig := func(t *testing.T, content string) string {
		tmpFile, err := os.CreateTemp("", "nvcf-test-*.yaml")
		if err != nil {
			t.Fatal(err)
		}
		tmpFile.WriteString(content)
		tmpFile.Close()
		return tmpFile.Name()
	}

	tests := []struct {
		name           string
		envToken       string
		configContent  string
		stateToken     string
		stateExpired   bool
		expectedToken  string
		expectedSource string
	}{
		{
			name:           "Env takes priority over config and state",
			envToken:       "env-token",
			configContent:  "token: config-token",
			stateToken:     "state-token",
			stateExpired:   false,
			expectedToken:  "env-token",
			expectedSource: "environment",
		},
		{
			name:           "Config takes priority over state",
			envToken:       "",
			configContent:  "token: config-token",
			stateToken:     "state-token",
			stateExpired:   false,
			expectedToken:  "config-token",
			expectedSource: "config_file",
		},
		{
			name:           "State used as fallback",
			envToken:       "",
			configContent:  "",
			stateToken:     "state-token",
			stateExpired:   false,
			expectedToken:  "state-token",
			expectedSource: "state",
		},
		{
			name:           "Expired state token ignored",
			envToken:       "",
			configContent:  "",
			stateToken:     "expired-state-token",
			stateExpired:   true,
			expectedToken:  "",
			expectedSource: "none",
		},
		{
			name:           "No token available",
			envToken:       "",
			configContent:  "",
			stateToken:     "",
			stateExpired:   false,
			expectedToken:  "",
			expectedSource: "none",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Reset viper
			viper.Reset()
			viper.SetEnvPrefix("NVCF")
			viper.AutomaticEnv()

			// Setup config file if needed
			if tt.configContent != "" {
				configPath := createTempConfig(t, tt.configContent)
				defer os.Remove(configPath)
				viper.SetConfigFile(configPath)
				viper.ReadInConfig()
			}

			// Setup env
			os.Unsetenv("NVCF_TOKEN")
			if tt.envToken != "" {
				os.Setenv("NVCF_TOKEN", tt.envToken)
			}

			// Setup state expiration
			var expiration time.Time
			if tt.stateExpired {
				expiration = time.Now().Add(-1 * time.Hour)
			} else if tt.stateToken != "" {
				expiration = time.Now().Add(1 * time.Hour)
			}

			token := getTokenWithFallback("token", tt.stateToken, expiration)
			source := getTokenSource("token", tt.stateToken, expiration)

			if token != tt.expectedToken {
				t.Errorf("token: expected %q, got %q", tt.expectedToken, token)
			}
			if source != tt.expectedSource {
				t.Errorf("source: expected %q, got %q", tt.expectedSource, source)
			}
			t.Logf("token=%q source=%q", token, source)
		})
	}
}

func TestLoadConfigUsesStateForActiveConfigFile(t *testing.T) {
	viper.Reset()
	viper.SetEnvPrefix("NVCF")
	viper.AutomaticEnv()
	t.Cleanup(func() { viper.Reset() })
	t.Setenv("NVCF_TOKEN", "")
	t.Setenv("NVCF_API_KEY", "")
	t.Setenv("HOME", t.TempDir())
	// Rebuild the state manager so it points at the temp HOME above;
	// it is otherwise built at package init and reads the real one.
	state.ResetDefaultStateManager()

	configPath := filepath.Join(t.TempDir(), "nvcf-cli-local.yaml")
	configBody := []byte(`
base_http_url: "http://api.localhost:8080"
invoke_url: "http://invocation.localhost:8080"
client_id: "nvcf-default"
`)
	if err := os.WriteFile(configPath, configBody, 0o644); err != nil {
		t.Fatalf("write config: %v", err)
	}

	defaultState := state.NewStateManager()
	if err := defaultState.Load(); err != nil {
		t.Fatalf("load default state: %v", err)
	}
	defaultState.SetTokens("default-token", "", time.Now().Add(time.Hour), time.Time{})
	if err := defaultState.Save(); err != nil {
		t.Fatalf("save default state: %v", err)
	}

	configState := state.GetStateManagerForConfig(configPath)
	if err := configState.Load(); err != nil {
		t.Fatalf("load config state: %v", err)
	}
	configState.SetTokens("config-token", "", time.Now().Add(time.Hour), time.Time{})
	if err := configState.Save(); err != nil {
		t.Fatalf("save config state: %v", err)
	}

	viper.SetConfigFile(configPath)
	if err := viper.ReadInConfig(); err != nil {
		t.Fatalf("read config: %v", err)
	}

	config, err := LoadConfig()
	if err != nil {
		t.Fatalf("load config: %v", err)
	}
	if config.Token != "config-token" {
		t.Fatalf("Token = %q, want config-token", config.Token)
	}
	if config.BaseHTTPURL != "http://api.localhost:8080" {
		t.Fatalf("BaseHTTPURL = %q, want http://api.localhost:8080", config.BaseHTTPURL)
	}
}

func TestLoadConfigAuthCredentials(t *testing.T) {
	tests := []struct {
		name string
		env  map[string]string
		// wantAuth is empty when LoadConfig must fail.
		wantAuth AuthType
		want     []string
		omit     []string
	}{
		{
			name: "nothing set",
			want: []string{"NVCF_API_KEY or NVCF_TOKEN", "NVCF_OAUTH2_CLIENT_ID", "NVCF_OAUTH2_CLIENT_SECRET", "NVCF_OAUTH2_TOKEN_ENDPOINT"},
		},
		{
			name: "partial oauth2 setup",
			env: map[string]string{
				"NVCF_OAUTH2_CLIENT_ID":     "client-id",
				"NVCF_OAUTH2_CLIENT_SECRET": "client-secret",
			},
			want: []string{"NVCF_OAUTH2_TOKEN_ENDPOINT"},
			omit: []string{"NVCF_OAUTH2_CLIENT_ID", "NVCF_OAUTH2_CLIENT_SECRET"},
		},
		{
			name:     "api key set",
			env:      map[string]string{"NVCF_API_KEY": "api-key"},
			wantAuth: AuthTypeBearer,
		},
		{
			name:     "token set",
			env:      map[string]string{"NVCF_TOKEN": "token"},
			wantAuth: AuthTypeBearer,
		},
		{
			name: "complete oauth2 setup",
			env: map[string]string{
				"NVCF_OAUTH2_CLIENT_ID":      "client-id",
				"NVCF_OAUTH2_CLIENT_SECRET":  "client-secret",
				"NVCF_OAUTH2_TOKEN_ENDPOINT": "https://oauth2.localhost/token",
			},
			wantAuth: AuthTypeOAuth2,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			viper.Reset()
			viper.SetEnvPrefix("NVCF")
			viper.AutomaticEnv()
			t.Cleanup(func() { viper.Reset() })
			t.Setenv("HOME", t.TempDir())
			// Rebuild the state manager so it points at the temp HOME above;
			// it is otherwise built at package init and reads the real one.
			state.ResetDefaultStateManager()
			for _, key := range []string{"NVCF_API_KEY", "NVCF_TOKEN", "NVCF_OAUTH2_CLIENT_ID", "NVCF_OAUTH2_CLIENT_SECRET", "NVCF_OAUTH2_TOKEN_ENDPOINT"} {
				t.Setenv(key, "")
			}
			for key, value := range tc.env {
				t.Setenv(key, value)
			}

			config, err := LoadConfig()
			if tc.wantAuth != "" {
				if err != nil {
					t.Fatalf("LoadConfig() error = %v, want success", err)
				}
				if config.AuthType != tc.wantAuth {
					t.Fatalf("AuthType = %q, want %q", config.AuthType, tc.wantAuth)
				}
				return
			}
			if err == nil {
				t.Fatal("LoadConfig() = nil error, want missing credentials error")
			}
			for _, want := range tc.want {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not name missing %s", err, want)
				}
			}
			for _, omit := range tc.omit {
				if strings.Contains(err.Error(), omit) {
					t.Errorf("error %q names %s, which is set", err, omit)
				}
			}
		})
	}
}

func TestLoadConfigWithoutAuthAuthSelection(t *testing.T) {
	tests := []struct {
		name    string
		env     map[string]string
		debug   bool
		wantAuth AuthType
	}{
		{
			name: "complete oauth2 configuration with debug",
			env: map[string]string{
				"NVCF_OAUTH2_CLIENT_ID":      "client-id",
				"NVCF_OAUTH2_CLIENT_SECRET":  "client-secret",
				"NVCF_OAUTH2_TOKEN_ENDPOINT": "https://oauth2.localhost/token",
			},
			debug:    true,
			wantAuth: AuthTypeOAuth2,
		},
		{name: "api key credentials", env: map[string]string{"NVCF_API_KEY": "api-key"}, wantAuth: AuthTypeBearer},
		{name: "token credentials", env: map[string]string{"NVCF_TOKEN": "token"}, wantAuth: AuthTypeBearer},
		{name: "no credentials", wantAuth: ""},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			viper.Reset()
			viper.SetEnvPrefix("NVCF")
			viper.AutomaticEnv()
			t.Cleanup(func() { viper.Reset() })
			t.Setenv("HOME", t.TempDir())
			state.ResetDefaultStateManager()
			for _, key := range []string{
				"NVCF_API_KEY", "NVCF_TOKEN", "NVCF_OAUTH2_CLIENT_ID",
				"NVCF_OAUTH2_CLIENT_SECRET", "NVCF_OAUTH2_TOKEN_ENDPOINT", "NVCF_DEBUG",
			} {
				t.Setenv(key, "")
			}
			for key, value := range tc.env {
				t.Setenv(key, value)
			}
			if tc.debug {
				t.Setenv("NVCF_DEBUG", "true")
			}

			config, err := LoadConfigWithoutAuth()
			if err != nil {
				t.Fatalf("LoadConfigWithoutAuth() error = %v, want success", err)
			}
			if config.AuthType != tc.wantAuth {
				t.Errorf("AuthType = %q, want %q", config.AuthType, tc.wantAuth)
			}
			if config.Debug != tc.debug {
				t.Errorf("Debug = %t, want %t", config.Debug, tc.debug)
			}
		})
	}
}

func TestCreateFunctionValidationPaths(t *testing.T) {
	validHealth := func() *HealthDto {
		return &HealthDto{
			Protocol:           "HTTP",
			URI:                "/health",
			Port:               8080,
			Timeout:            "PT10S",
			ExpectedStatusCode: http.StatusOK,
		}
	}
	validRequest := func() *CreateFunctionRequest {
		return &CreateFunctionRequest{Name: "valid-name", InferenceURL: "/infer"}
	}

	tests := []struct {
		name    string
		request *CreateFunctionRequest
		wantErr string
	}{
		{
			name:    "missing name",
			request: &CreateFunctionRequest{InferenceURL: "/infer"},
			wantErr: "name is required (1-128 chars, pattern: ^[a-z0-9A-Z][a-z0-9A-Z\\-_]*$)",
		},
		{
			name:    "missing inference URL",
			request: &CreateFunctionRequest{Name: "valid-name"},
			wantErr: "inferenceUrl is required",
		},
		{
			name: "missing health protocol",
			request: func() *CreateFunctionRequest {
				req := validRequest()
				req.Health = validHealth()
				req.Health.Protocol = ""
				return req
			}(),
			wantErr: "health.protocol is required when health is specified (must be 'HTTP' or 'gRPC')",
		},
		{
			name: "missing health URI",
			request: func() *CreateFunctionRequest {
				req := validRequest()
				req.Health = validHealth()
				req.Health.URI = ""
				return req
			}(),
			wantErr: "health.uri is required when health is specified",
		},
		{
			name: "invalid health port",
			request: func() *CreateFunctionRequest {
				req := validRequest()
				req.Health = validHealth()
				req.Health.Port = 0
				return req
			}(),
			wantErr: "health.port is required when health is specified (must be a positive number)",
		},
		{
			name: "missing health timeout",
			request: func() *CreateFunctionRequest {
				req := validRequest()
				req.Health = validHealth()
				req.Health.Timeout = ""
				return req
			}(),
			wantErr: "health.timeout is required when health is specified (ISO 8601 duration format, e.g., 'PT10S')",
		},
		{
			name: "invalid health expected status code",
			request: func() *CreateFunctionRequest {
				req := validRequest()
				req.Health = validHealth()
				req.Health.ExpectedStatusCode = 0
				return req
			}(),
			wantErr: "health.expectedStatusCode is required when health is specified (must be a positive number)",
		},
		{
			name: "helm chart without service name",
			request: func() *CreateFunctionRequest {
				req := validRequest()
				req.HelmChart = "chart"
				return req
			}(),
			wantErr: "helmChartServiceName is required when helmChart is specified",
		},
		{
			name: "secret with empty name",
			request: func() *CreateFunctionRequest {
				req := validRequest()
				req.Secrets = []SecretDto{{Value: "secret-value"}}
				return req
			}(),
			wantErr: "secrets[0].name is required (1-48 chars, pattern: ^[a-z0-9A-Z][a-z0-9A-Z\\_\\.\\-]*$)",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			capture := &updateRequestCaptureTransport{}
			client := &Client{
				config:     &Config{Token: "token"},
				baseURL:    "https://api.example.com",
				httpClient: &http.Client{Transport: capture},
			}

			_, err := client.CreateFunction(context.Background(), tt.request)
			if err == nil || err.Error() != tt.wantErr {
				t.Fatalf("CreateFunction error = %v, want %q", err, tt.wantErr)
			}
			if capture.req != nil {
				t.Fatalf("transport received unexpected request: %s %s", capture.req.Method, capture.req.URL)
			}
		})
	}
}

func TestTokenExpirationAndTildePathHelpers(t *testing.T) {
	now := time.Now()
	expirationCases := []struct {
		name       string
		expiration time.Time
		want       bool
	}{
		{name: "zero expiration", expiration: time.Time{}, want: false},
		{name: "future expiration", expiration: now.Add(time.Hour), want: false},
		{name: "past expiration", expiration: now.Add(-time.Hour), want: true},
	}
	for _, tt := range expirationCases {
		t.Run("expiration/"+tt.name, func(t *testing.T) {
			if got := isTokenExpired(tt.expiration); got != tt.want {
				t.Errorf("isTokenExpired(%v) = %t, want %t", tt.expiration, got, tt.want)
			}
		})
	}

	home := t.TempDir()
	t.Setenv("HOME", home)
	pathCases := []struct {
		name string
		path string
		want string
	}{
		{name: "empty", path: "", want: ""},
		{name: "without tilde prefix", path: "relative/path", want: "relative/path"},
		{name: "tilde prefix", path: "~/suffix/path", want: filepath.Join(home, "suffix/path")},
	}
	for _, tt := range pathCases {
		t.Run("path/"+tt.name, func(t *testing.T) {
			if got := expandTildePath(tt.path); got != tt.want {
				t.Errorf("expandTildePath(%q) = %q, want %q", tt.path, got, tt.want)
			}
		})
	}
}

func TestDeploymentReadAndDeleteResponsePaths(t *testing.T) {
	const deploymentPath = "/v2/nvcf/deployments/functions/func-123/versions/ver-456"
	tests := []struct {
		name         string
		method       string
		responseCode int
		responseBody string
		graceful     bool
		wantQuery    string
		wantID       string
		wantError    string
	}{
		{name: "get success", method: http.MethodGet, responseCode: http.StatusOK, responseBody: `{"deployment":{"deploymentId":"deployment-789"}}`, wantID: "deployment-789"},
		{name: "get api error", method: http.MethodGet, responseCode: http.StatusBadRequest, responseBody: `{"message":"bad request"}`, wantError: `API error 400: {"message":"bad request"}`},
		{name: "get malformed json", method: http.MethodGet, responseCode: http.StatusOK, responseBody: `{`, wantError: "failed to decode response:"},
		{name: "delete immediate", method: http.MethodDelete, responseCode: http.StatusOK},
		{name: "delete graceful", method: http.MethodDelete, responseCode: http.StatusOK, graceful: true, wantQuery: "graceful=true"},
		{name: "delete api error", method: http.MethodDelete, responseCode: http.StatusBadRequest, responseBody: `{"message":"cannot delete"}`, wantError: `API error 400: {"message":"cannot delete"}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			capture := &updateRequestCaptureTransport{statusCode: tt.responseCode, responseBody: tt.responseBody}
			client := &Client{
				config:     &Config{Token: "token"},
				baseURL:    "https://api.example.com",
				httpClient: &http.Client{Transport: capture},
			}

			if tt.method == http.MethodGet {
				result, err := client.GetDeployment(context.Background(), "func-123", "ver-456")
				if tt.wantError != "" {
					if err == nil || !strings.HasPrefix(err.Error(), tt.wantError) {
						t.Fatalf("GetDeployment error = %v, want prefix %q", err, tt.wantError)
					}
				} else if err != nil {
					t.Fatalf("GetDeployment returned error: %v", err)
				} else if result.Deployment.DeploymentID != tt.wantID {
					t.Fatalf("deployment ID = %q, want %q", result.Deployment.DeploymentID, tt.wantID)
				}
			} else {
				err := client.DeleteDeployment(context.Background(), "func-123", "ver-456", tt.graceful)
				if tt.wantError != "" {
					if err == nil || err.Error() != tt.wantError {
						t.Fatalf("DeleteDeployment error = %v, want %q", err, tt.wantError)
					}
				} else if err != nil {
					t.Fatalf("DeleteDeployment returned error: %v", err)
				}
			}
			if capture.req == nil {
				t.Fatal("expected deployment request")
			}
			if got := capture.req.Method; got != tt.method {
				t.Errorf("method = %q, want %q", got, tt.method)
			}
			if got := capture.req.URL.Path; got != deploymentPath {
				t.Errorf("path = %q, want %q", got, deploymentPath)
			}
			if got := capture.req.URL.RawQuery; got != tt.wantQuery {
				t.Errorf("query = %q, want %q", got, tt.wantQuery)
			}
		})
	}
}

func TestDecodeInvokeFunctionResponseCases(t *testing.T) {
	tests := []struct {
		name         string
		status       int
		body         string
		wantField    string
		wantValue    interface{}
		wantError    string
		wantResponse bool
	}{
		{name: "successful object", status: http.StatusOK, body: `{"answer":42}`, wantResponse: true, wantField: "answer", wantValue: float64(42)},
		{name: "successful scalar", status: http.StatusOK, body: `"ready"`, wantResponse: true, wantField: "result", wantValue: "ready"},
		{name: "malformed successful payload", status: http.StatusOK, body: `not-json`, wantResponse: true, wantField: "rawResponse", wantValue: "not-json"},
		{name: "redirect", status: http.StatusFound, wantResponse: true},
		{name: "intermediate response", status: http.StatusAccepted, body: `{"queued":true}`, wantField: "queued", wantValue: true},
		{name: "client error", status: http.StatusBadRequest, body: `invalid request`, wantError: "400"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			resp := &http.Response{
				StatusCode: tt.status,
				Header: http.Header{
					"Nvcf-Reqid":            {"req-123"},
					"Nvcf-Percent-Complete": {"50"},
					"Nvcf-Status":           {"PENDING"},
					"Location":              {"https://example.test/result"},
					"Content-Type":          {"application/json"},
				},
			}
			got, err := decodeInvokeFunctionResponse(resp, []byte(tt.body))
			if tt.wantError != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantError) {
					t.Fatalf("decode error = %v, want it to contain %q", err, tt.wantError)
				}
				return
			}
			if err != nil {
				t.Fatalf("decodeInvokeFunctionResponse returned error: %v", err)
			}
			if got == nil {
				t.Fatal("decodeInvokeFunctionResponse returned nil response")
			}
			if got.RequestID != "req-123" || got.PercentComplete != "50" || got.Status != "PENDING" || got.LocationURL != "https://example.test/result" {
				t.Errorf("response metadata = %+v", got)
			}
			payload := got.Response
			if tt.status != http.StatusOK {
				payload = got.ResponseBody
			}
			if tt.wantResponse && tt.status == http.StatusFound {
				if len(got.Response) != 0 || len(got.ResponseBody) != 0 {
					t.Errorf("redirect unexpectedly has payloads: response=%v responseBody=%v", got.Response, got.ResponseBody)
				}
			} else if tt.wantField != "" && payload[tt.wantField] != tt.wantValue {
				t.Errorf("payload[%q] = %v, want %v", tt.wantField, payload[tt.wantField], tt.wantValue)
			}
		})
	}
}

type collectionResponseTransport struct {
	status int
	body   string
	req    *http.Request
}

func (t *collectionResponseTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	t.req = req
	return &http.Response{
		StatusCode: t.status,
		Header:     make(http.Header),
		Body:       io.NopCloser(strings.NewReader(t.body)),
		Request:    req,
	}, nil
}

func TestCollectionAndQueueReadResponses(t *testing.T) {
	tests := []struct {
		name     string
		endpoint string
		payload  string
		invoke   func(*Client) (interface{}, error)
		check    func(*testing.T, interface{})
	}{
		{
			name: "function IDs", endpoint: "/v2/nvcf/functions/ids", payload: `{"functionIds":["fn-1"]}`,
			invoke: func(c *Client) (interface{}, error) { return c.ListFunctionIDs(context.Background()) },
			check: func(t *testing.T, v interface{}) {
				if got := v.(*ListFunctionIdsResponse).FunctionIDs; len(got) != 1 || got[0] != "fn-1" {
					t.Fatalf("FunctionIDs = %v", got)
				}
			},
		},
		{
			name: "functions", endpoint: "/v2/nvcf/functions", payload: `{"functions":[{"id":"fn-1","name":"sample"}]}`,
			invoke: func(c *Client) (interface{}, error) { return c.ListFunctions(context.Background()) },
			check: func(t *testing.T, v interface{}) {
				got := v.(*ListFunctionsResponse).Functions
				if len(got) != 1 || got[0].ID != "fn-1" || got[0].Name != "sample" {
					t.Fatalf("Functions = %+v", got)
				}
			},
		},
		{
			name: "function versions", endpoint: "/v2/nvcf/functions/fn%2Fone/versions", payload: `{"functions":[{"versionId":"ver-1"}]}`,
			invoke: func(c *Client) (interface{}, error) { return c.ListFunctionVersions(context.Background(), "fn/one") },
			check: func(t *testing.T, v interface{}) {
				got := v.(*ListFunctionsResponse).Functions
				if len(got) != 1 || got[0].VersionID != "ver-1" {
					t.Fatalf("Functions = %+v", got)
				}
			},
		},
		{
			name: "queue position", endpoint: "/v2/nvcf/queues/req%2Fone/position", payload: `{"position":3}`,
			invoke: func(c *Client) (interface{}, error) { return c.GetQueuePosition(context.Background(), "req/one") },
			check: func(t *testing.T, v interface{}) {
				if got := v.(*GetPositionInQueueResponse).Position; got != 3 {
					t.Fatalf("Position = %d, want 3", got)
				}
			},
		},
		{
			name: "queue details", endpoint: "/v2/nvcf/queues/functions/fn%2Fone", payload: `{"queues":[{"functionId":"fn-1","size":4}]}`,
			invoke: func(c *Client) (interface{}, error) { return c.GetQueueDetails(context.Background(), "fn/one") },
			check: func(t *testing.T, v interface{}) {
				got := v.(*GetQueuesResponse).Queues
				if len(got) != 1 || got[0].FunctionID != "fn-1" || got[0].Size != 4 {
					t.Fatalf("Queues = %+v", got)
				}
			},
		},
		{
			name: "version queue details", endpoint: "/v2/nvcf/queues/functions/fn%2Fone/versions/ver%2Fone", payload: `{"queues":[{"functionVersionId":"ver-1","estimatedWaitTime":9}]}`,
			invoke: func(c *Client) (interface{}, error) {
				return c.GetQueueDetailsForVersion(context.Background(), "fn/one", "ver/one")
			},
			check: func(t *testing.T, v interface{}) {
				got := v.(*GetQueuesResponse).Queues
				if len(got) != 1 || got[0].FunctionVersionID != "ver-1" || got[0].EstimatedWaitTime != 9 {
					t.Fatalf("Queues = %+v", got)
				}
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			for _, responseCase := range []struct {
				name, body string
				status     int
			}{
				{name: "success", status: http.StatusOK, body: tt.payload},
				{name: "API error", status: http.StatusBadRequest, body: `{"message":"request rejected"}`},
				{name: "malformed JSON", status: http.StatusOK, body: `not-json`},
			} {
				t.Run(responseCase.name, func(t *testing.T) {
					transport := &collectionResponseTransport{status: responseCase.status, body: responseCase.body}
					c := &Client{
						httpClient: &http.Client{Transport: transport},
						baseURL:    "https://api.example.test",
						config:     &Config{},
					}
					got, err := tt.invoke(c)
					switch responseCase.name {
					case "success":
						if err != nil {
							t.Fatalf("request returned error: %v", err)
						}
						tt.check(t, got)
						if transport.req == nil || transport.req.Method != http.MethodGet || transport.req.URL.EscapedPath() != tt.endpoint {
							t.Fatalf("request = %v, want GET %s", transport.req, tt.endpoint)
						}
					case "API error":
						if err == nil || !strings.Contains(err.Error(), `API error 400: {"message":"request rejected"}`) {
							t.Fatalf("error = %v, want API response body", err)
						}
					case "malformed JSON":
						if err == nil || !strings.Contains(err.Error(), "failed to decode response") {
							t.Fatalf("error = %v, want decode error", err)
						}
					}
				})
			}
		})
	}
}

func TestInvocationURLValidationAndTrailingSlash(t *testing.T) {
	tests := []struct {
		name        string
		baseURL     string
		inference   string
		wantLLM     string
		wantGateway string
		wantError   string
	}{
		{
			name:      "malformed base URL",
			baseURL:   "http://%",
			inference: "/v1/infer",
			wantError: `failed to parse invoke URL "http://%": parse "http://%": invalid URL escape "%"`,
		},
		{
			name:      "missing scheme and host",
			baseURL:   "invocation.example.test",
			inference: "/v1/infer",
			wantError: `invoke URL must include scheme and host: "invocation.example.test"`,
		},
		{
			name:        "preserve inference path trailing slash",
			baseURL:     "https://api.example.test/base",
			inference:   "/v1/infer/",
			wantLLM:     "https://llm.invocation.example.test/base/v1/infer/",
			wantGateway: "https://api.example.test/base/v1/infer/",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotLLM, errLLM := llmInvocationURL(tt.baseURL, tt.inference)
			gotGateway, errGateway := gatewayInvocationURL(tt.baseURL, tt.inference)
			if tt.wantError != "" {
				if errLLM == nil || errLLM.Error() != tt.wantError {
					t.Errorf("llmInvocationURL error = %v, want %q", errLLM, tt.wantError)
				}
				if errGateway == nil || errGateway.Error() != tt.wantError {
					t.Errorf("gatewayInvocationURL error = %v, want %q", errGateway, tt.wantError)
				}
				return
			}
			if errLLM != nil {
				t.Fatalf("llmInvocationURL returned error: %v", errLLM)
			}
			if gotLLM != tt.wantLLM {
				t.Errorf("llmInvocationURL = %q, want %q", gotLLM, tt.wantLLM)
			}
			if errGateway != nil {
				t.Fatalf("gatewayInvocationURL returned error: %v", errGateway)
			}
			if gotGateway != tt.wantGateway {
				t.Errorf("gatewayInvocationURL = %q, want %q", gotGateway, tt.wantGateway)
			}
		})
	}
}

func TestAccountAndSecretWriteHTTPContracts(t *testing.T) {
	calls := []struct {
		name, method, path string
		success            int
		call               func(context.Context, *Client) error
	}{
		{"create account", "POST", "/v2/nvcf/accounts/client-id", 200, func(ctx context.Context, c *Client) error {
			got, err := c.CreateAccount(ctx, &CreateAccountRequest{Name: "fixture", AdminClientId: "client-id"})
			if err == nil && got.Account.NcaId != "account-id" {
				return errors.New("incorrect created account")
			}
			return err
		}},
		{"delete account", "DELETE", "/v2/nvcf/accounts/account-id", 204, func(ctx context.Context, c *Client) error { return c.DeleteAccount(ctx, "account-id") }},
		{"function secrets", "PUT", "/v2/nvcf/secrets/functions/fid/versions/vid", 200, func(ctx context.Context, c *Client) error {
			return c.UpdateFunctionSecrets(ctx, "fid", "vid", map[string]string{"key": "fixture"})
		}},
		{"telemetry secrets", "PUT", "/v2/nvcf/secrets/telemetries/tid", 204, func(ctx context.Context, c *Client) error {
			return c.UpdateTelemetrySecrets(ctx, "tid", map[string]string{"key": "fixture"})
		}},
		{"admin function secrets", "PUT", "/v2/nvcf/accounts/aid/secrets/functions/fid/versions/vid", 204, func(ctx context.Context, c *Client) error {
			return c.UpdateFunctionSecretsAdmin(ctx, "aid", "fid", "vid", map[string]string{"key": "fixture"})
		}},
		{"admin telemetry secrets", "PUT", "/v2/nvcf/accounts/aid/secrets/telemetries/tid", 200, func(ctx context.Context, c *Client) error {
			return c.UpdateTelemetrySecretsAdmin(ctx, "aid", "tid", map[string]string{"key": "fixture"})
		}},
	}
	for _, entry := range calls {
		for _, mode := range []string{"success", "rejected", "cancelled"} {
			t.Run(entry.name+"/"+mode, func(t *testing.T) {
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.Method != entry.method || r.URL.Path != entry.path {
						t.Errorf("request %s %s, want %s %s", r.Method, r.URL.Path, entry.method, entry.path)
					}
					if mode == "rejected" {
						w.WriteHeader(403)
						_, _ = io.WriteString(w, "fixture denied")
						return
					}
					w.WriteHeader(entry.success)
					if entry.success != 204 {
						_, _ = io.WriteString(w, `{"account":{"ncaId":"account-id"}}`)
					}
				}))
				defer server.Close()
				c, err := NewClient(&Config{AuthType: AuthTypeBearer, Token: "fixture-admin-token", APIKey: "fixture-api-key", BaseHTTPURL: server.URL, BaseGRPCURL: server.Listener.Addr().String(), DefaultTimeout: time.Second})
				if err != nil {
					t.Fatal(err)
				}
				defer c.Close()
				ctx, cancel := context.WithCancel(context.Background())
				defer cancel()
				if mode == "cancelled" {
					cancel()
				}
				err = entry.call(ctx, c)
				if mode == "success" {
					if err != nil {
						t.Fatal(err)
					}
				} else if err == nil {
					t.Fatal("expected write error")
				}
			})
		}
	}
	t.Run("invalid create response", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { _, _ = io.WriteString(w, "{") }))
		defer server.Close()
		c, err := NewClient(&Config{AuthType: AuthTypeBearer, Token: "fixture-admin-token", BaseHTTPURL: server.URL, BaseGRPCURL: server.Listener.Addr().String(), DefaultTimeout: time.Second})
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		_, err = c.CreateAccount(context.Background(), &CreateAccountRequest{AdminClientId: "fixture"})
		if err == nil || !strings.Contains(err.Error(), "decode") {
			t.Fatalf("expected decode failure, got %v", err)
		}
	})
}

func TestSingleAPIKeyDebugTransportUsesLocalHostOverride(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, request *http.Request) {
		if request.Host != "fixture.example.test" {
			t.Errorf("Host = %q", request.Host)
		}
		if request.Header.Get("Authorization") != "Bearer fixture-api-key" {
			t.Error("API key was not applied")
		}
		_, _ = io.WriteString(w, `{"functions":[]}`)
	}))
	defer server.Close()
	c, err := NewClient(&Config{AuthType: AuthTypeBearer, APIKey: "fixture-api-key", Debug: true, APIHost: "fixture.example.test", BaseHTTPURL: server.URL, BaseGRPCURL: server.Listener.Addr().String(), DefaultTimeout: time.Second})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	got, err := c.ListFunctions(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Functions) != 0 {
		t.Fatalf("unexpected functions: %+v", got)
	}
}

func TestManagementClientsRejectCancelledAndMalformedResponses(t *testing.T) {
	cases := []struct {
		name string
		call func(context.Context, *Client) error
	}{
		{"accounts", func(ctx context.Context, c *Client) error { _, err := c.ListAccounts(ctx); return err }},
		{"account update", func(ctx context.Context, c *Client) error {
			_, err := c.UpdateAccount(ctx, "fixture", &AccountUpdateRequest{Name: "fixture"})
			return err
		}},
		{"function queues", func(ctx context.Context, c *Client) error {
			_, err := c.GetFunctionQueueDetails(ctx, "account", "function")
			return err
		}},
		{"version queues", func(ctx context.Context, c *Client) error {
			_, err := c.GetFunctionVersionQueueDetails(ctx, "account", "function", "version")
			return err
		}},
		{"registry list", func(ctx context.Context, c *Client) error {
			_, err := c.ListRegistryCredentials(ctx, nil, nil)
			return err
		}},
		{"registry create", func(ctx context.Context, c *Client) error {
			_, err := c.AddRegistryCredential(ctx, &AddRegistryCredentialRequest{})
			return err
		}},
		{"registry get", func(ctx context.Context, c *Client) error {
			_, err := c.GetRegistryCredential(ctx, "fixture")
			return err
		}},
		{"registry update", func(ctx context.Context, c *Client) error {
			_, err := c.UpdateRegistryCredential(ctx, "fixture", &UpdateRegistryCredentialRequest{})
			return err
		}},
		{"recognized registries", func(ctx context.Context, c *Client) error { _, err := c.ListRecognizedRegistries(ctx); return err }},
		{"telemetry list", func(ctx context.Context, c *Client) error { _, err := c.ListTelemetries(ctx); return err }},
		{"telemetry create", func(ctx context.Context, c *Client) error {
			_, err := c.CreateTelemetry(ctx, &TelemetryRequest{})
			return err
		}},
		{"telemetry get", func(ctx context.Context, c *Client) error { _, err := c.GetTelemetry(ctx, "fixture"); return err }},
		{"function get", func(ctx context.Context, c *Client) error {
			_, err := c.GetFunction(ctx, "function", "version")
			return err
		}},
		{"function list", func(ctx context.Context, c *Client) error { _, err := c.ListFunctions(ctx); return err }},
		{"function versions", func(ctx context.Context, c *Client) error {
			_, err := c.ListFunctionVersions(ctx, "fixture")
			return err
		}},
		{"deployment get", func(ctx context.Context, c *Client) error {
			_, err := c.GetDeployment(ctx, "function", "version")
			return err
		}},
	}
	for _, row := range cases {
		for _, mode := range []string{"cancelled", "forbidden", "invalid JSON"} {
			t.Run(row.name+"/"+mode, func(t *testing.T) {
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if mode == "cancelled" {
						t.Error("cancelled request reached the server")
					}
					if mode == "forbidden" {
						w.WriteHeader(http.StatusForbidden)
					}
					_, _ = io.WriteString(w, "{")
				}))
				defer server.Close()
				c, err := NewClient(&Config{AuthType: AuthTypeBearer, APIKey: "fixture-key", Token: "fixture-admin", BaseHTTPURL: server.URL, BaseGRPCURL: server.Listener.Addr().String(), DefaultTimeout: time.Second})
				if err != nil {
					t.Fatal(err)
				}
				defer c.Close()
				ctx, cancel := context.WithCancel(context.Background())
				defer cancel()
				if mode == "cancelled" {
					cancel()
				}
				err = row.call(ctx, c)
				if err == nil {
					t.Fatal("malformed or cancelled response was accepted")
				}
				if mode == "forbidden" && !strings.Contains(err.Error(), "403") {
					t.Fatalf("missing HTTP status: %v", err)
				}
				if mode == "cancelled" && !errors.Is(err, context.Canceled) {
					t.Fatalf("cancellation lost: %v", err)
				}
			})
		}
	}
}

func TestDeploymentPollingUsesBoundedTimeoutAndCancellation(t *testing.T) {
	for _, status := range []string{"ACTIVE", "FAILED", "DEPLOYING", "UNKNOWN"} {
		t.Run(status, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				transport := &collectionResponseTransport{status: 200, body: `{"function":{"status":"` + status + `"}}`}
				c := &Client{config: &Config{Debug: true}, baseURL: "http://fixture.example.test", httpClient: &http.Client{Transport: transport}}
				err := c.WaitForFunctionDeployment(context.Background(), "function", "version", 1)
				if status == "ACTIVE" {
					if err != nil {
						t.Fatal(err)
					}
				} else if err == nil {
					t.Fatal("non-active deployment unexpectedly succeeded")
				}
				if status == "DEPLOYING" || status == "UNKNOWN" {
					if !strings.Contains(err.Error(), "timed out") {
						t.Fatalf("expected bounded timeout, got %v", err)
					}
				}
			})
		})
	}
	c := &Client{config: &Config{}, baseURL: "http://fixture.example.test", httpClient: &http.Client{Transport: &collectionResponseTransport{status: 403, body: "denied"}}}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := c.WaitForFunctionDeployment(ctx, "function", "version", 1); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancellation lost: %v", err)
	}
	if err := c.WaitForFunctionDeployment(context.Background(), "function", "version", 1); err == nil {
		t.Fatal("lookup failure unexpectedly succeeded")
	}
}

func TestClientConfigurationDebugStateFallbackAndCorruptState(t *testing.T) {
	settings, previousState := viper.AllSettings(), state.DefaultStateManager
	viper.Reset()
	t.Cleanup(func() {
		viper.Reset()
		for key, value := range settings {
			viper.Set(key, value)
		}
		state.DefaultStateManager = previousState
	})
	t.Setenv("HOME", t.TempDir())
	state.DefaultStateManager = state.NewStateManager()
	state.DefaultStateManager.SetTokens("fixture-admin-token", "fixture-api-key", time.Now().Add(time.Hour), time.Now().Add(time.Hour))
	if err := state.DefaultStateManager.Save(); err != nil {
		t.Fatal(err)
	}
	viper.Set("debug", true)
	cfg, err := LoadConfig()
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Token != "fixture-admin-token" || cfg.APIKey != "fixture-api-key" {
		t.Fatalf("state fallback lost: %+v", cfg)
	}
	if err := os.WriteFile(filepath.Join(os.Getenv("HOME"), ".nvcf-cli.state"), []byte("{"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadConfig(); err != nil {
		t.Fatalf("corrupt state must not discard configured fallback: %v", err)
	}
	if _, err := LoadConfigWithoutAuth(); err != nil {
		t.Fatal(err)
	}
}

func TestClientRequestConstructionErrorsAndAccessors(t *testing.T) {
	c := &Client{baseURL: "://invalid", config: &Config{}, httpClient: &http.Client{}}
	if _, err := c.makeRequest(context.Background(), "GET", "/fixture", nil); err == nil {
		t.Fatal("invalid URL accepted")
	}
	if _, err := c.makeRequest(context.Background(), "POST", "/fixture", make(chan int)); err == nil {
		t.Fatal("unsupported JSON body accepted")
	}
	if _, err := c.makeICMSRequest(context.Background(), "POST", "http://fixture.example.test", "/fixture", make(chan int)); err == nil {
		t.Fatal("unsupported ICMS body accepted")
	}
	if _, err := c.makeICMSRequest(context.Background(), "GET", "://invalid", "/fixture", nil); err == nil {
		t.Fatal("invalid ICMS URL accepted")
	}
	c.config.BaseNVCTURL = "://invalid"
	if _, err := c.makeNVCTRequest(context.Background(), "GET", "/fixture", nil); err == nil {
		t.Fatal("invalid task URL accepted")
	}
	if _, err := c.makeNVCTRequest(context.Background(), "POST", "/fixture", make(chan int)); err == nil {
		t.Fatal("unsupported task body accepted")
	}
	if c.GetHTTPClient() != c.httpClient || c.GetGRPCConn() != nil {
		t.Error("client accessors returned incorrect connections")
	}
	if err := c.Close(); err != nil {
		t.Fatal(err)
	}
	if got := llmInvocationHostname("invocation.example.test"); got != "llm.invocation.example.test" {
		t.Fatalf("LLM hostname = %s", got)
	}
	if got := llmInvocationHostname("llm.example.test"); got != "llm.example.test" {
		t.Fatalf("LLM hostname = %s", got)
	}
	if _, err := NewClient(&Config{AuthType: AuthType("unsupported")}); err == nil {
		t.Fatal("unsupported authentication accepted")
	}
	oauthClient, err := NewClient(&Config{AuthType: AuthTypeOAuth2, OAuth2ClientID: "fixture", OAuth2ClientSecret: "fixture", OAuth2TokenEndpoint: "http://127.0.0.1:1", APIHost: "fixture.example.test", BaseHTTPURL: "http://127.0.0.1:1", BaseGRPCURL: "127.0.0.1:1", Debug: true})
	if err != nil {
		t.Fatal(err)
	}
	defer oauthClient.Close()
}
