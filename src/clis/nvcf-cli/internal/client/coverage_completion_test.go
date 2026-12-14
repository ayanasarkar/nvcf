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
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestICMSClientsRejectMalformedSuccessBodies(t *testing.T) {
	for name, call := range map[string]func(*Client) error{
		"register": func(c *Client) error {
			_, err := c.RegisterCluster(context.Background(), "http://sis.example.invalid", "account", &RegisterClusterRequest{})
			return err
		},
		"list": func(c *Client) error {
			_, err := c.ListClusters(context.Background(), "http://sis.example.invalid", "account")
			return err
		},
	} {
		t.Run(name, func(t *testing.T) {
			calls := 0
			c := &Client{config: &Config{}, httpClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				calls++
				return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader("{")), Request: r}, nil
			})}}
			err := call(c)
			var syntax *json.SyntaxError
			require.ErrorAs(t, err, &syntax)
			require.ErrorContains(t, err, "failed to decode response")
			require.Equal(t, 1, calls)
		})
	}
}

func TestICMSMutationsReportUnreadableErrorResponses(t *testing.T) {
	for name, call := range map[string]func(*Client) error{
		"update JWKS": func(c *Client) error {
			return c.UpdateClusterJWKS(context.Background(), "http://sis.example.invalid", "cluster", &UpdateClusterJWKSRequest{})
		},
		"delete": func(c *Client) error {
			return c.DeleteCluster(context.Background(), "http://sis.example.invalid", "account", "cluster")
		},
	} {
		t.Run(name, func(t *testing.T) {
			calls := 0
			c := &Client{config: &Config{}, httpClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				calls++
				return &http.Response{StatusCode: 503, Header: make(http.Header), Body: fixtureBrokenResponseBody{}, Request: r}, nil
			})}}
			err := call(c)
			require.ErrorContains(t, err, "ICMS API error 503")
			require.ErrorContains(t, err, "unexpected EOF")
			require.Equal(t, 1, calls)
		})
	}
}

func TestUpdateGPUSpecificationRejectsUnreadableAndMalformedResponses(t *testing.T) {
	for _, readFailure := range []bool{false, true} {
		t.Run(fmt.Sprint(readFailure), func(t *testing.T) {
			c := &Client{baseURL: "http://api.example.invalid", config: &Config{Token: "fixture-token"}, httpClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				var body io.ReadCloser = io.NopCloser(strings.NewReader("{"))
				if readFailure {
					body = fixtureBrokenResponseBody{}
				}
				return &http.Response{StatusCode: 200, Header: make(http.Header), Body: body, Request: r}, nil
			})}}
			_, err := c.UpdateGpuSpecification(context.Background(), "deployment", "gpu", &UpdateGpuSpecificationRequest{})
			if readFailure {
				require.ErrorIs(t, err, io.ErrUnexpectedEOF)
			} else {
				var syntax *json.SyntaxError
				require.ErrorAs(t, err, &syntax)
			}
		})
	}
}

func TestInvokeURLNormalizationAndTildeWithoutHome(t *testing.T) {
	got, err := directInvocationURL("http://api.example.invalid", "function", "infer")
	require.NoError(t, err)
	require.Equal(t, "http://function.invocation.example.invalid/infer", got)
	got, err = gatewayInvocationURL("http://gateway.example.invalid", "infer")
	require.NoError(t, err)
	require.Equal(t, "http://gateway.example.invalid/infer", got)
	c := &Client{config: &Config{BaseInvokeURL: "http://api.example.invalid", Debug: true, InvokeHost: ""}}
	got, err = c.llmInvokeURL("infer")
	require.NoError(t, err)
	require.Equal(t, "http://llm.invocation.example.invalid/infer", got)
	require.Equal(t, "llm.", llmInvocationHost(""))
	c.config.InvokeHost = "invocation.example.invalid"
	req, err := http.NewRequest(http.MethodPost, "http://127.0.0.1/infer", nil)
	require.NoError(t, err)
	c.applyInvokeRouting(req, "function", false, nil)
	require.Equal(t, "function.invocation.example.invalid", req.Host)
	t.Setenv("HOME", "")
	require.Equal(t, "~/config", expandTildePath("~/config"))
}

func TestNestedArrayCredentialsAreRedactedAndNilHeadersInitialized(t *testing.T) {
	value := []any{map[string]any{"secret": "fixture-secret"}}
	redacted, changed := redactSecretFields(value)
	require.True(t, changed)
	require.NotContains(t, fmt.Sprint(redacted), "fixture-secret")
	called := false
	transport := newMultiTokenTransport("fixture-key", "fixture-token", roundTripFunc(func(r *http.Request) (*http.Response, error) {
		called = true
		require.Equal(t, "Bearer fixture-key", r.Header.Get("Authorization"))
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: http.NoBody, Request: r}, nil
	}))
	req, err := http.NewRequest(http.MethodGet, "http://api.example.invalid/v2/nvcf/functions", nil)
	require.NoError(t, err)
	req.Header = nil
	response, err := transport.RoundTrip(req)
	require.NoError(t, err)
	require.NoError(t, response.Body.Close())
	require.True(t, called)
}

func TestAdminOperationClassificationKeepsUserRoutesSeparate(t *testing.T) {
	for _, tc := range []struct {
		method, path string
		want         bool
	}{
		{method: "GET", path: "/v2/nvcf/functions", want: true},
		{method: "GET", path: "/v2/nvcf/accounts/fixture/functions/function", want: true},
		{method: "GET", path: "/v2/nvcf/functions/function", want: true},
		{method: "GET", path: "/v2/nvcf/functions/function/versions/version"},
		{method: "POST", path: "/v2/nvcf/functions", want: true},
		{method: "PATCH", path: "/v2/nvcf/deployments/function", want: true},
		{method: "DELETE", path: "/v2/nvcf/functions/function", want: true},
		{method: "PUT", path: "/v2/nvcf/functions/function", want: true},
		{method: "GET", path: "/v2/nvcf/recognized-registries", want: true},
		{method: "GET", path: "/v2/nvcf/accounts/fixture", want: true},
		{method: "PUT", path: "/v2/nvcf/secrets/fixture", want: true},
		{method: "GET", path: "/v2/nvcf/accounts/fixture/queues/functions/function"},
	} {
		t.Run(tc.method+tc.path, func(t *testing.T) { require.Equal(t, tc.want, (&Client{}).isAdminOperation(tc.method, tc.path)) })
	}
}

func TestTransportConstructorsDefaultToStandardTransport(t *testing.T) {
	debug, ok := newDebugTransport(nil).(*debugTransport)
	require.True(t, ok)
	require.Same(t, http.DefaultTransport, debug.transport)
	tokens, ok := newMultiTokenTransport("fixture-key", "fixture-token", nil).(*multiTokenTransport)
	require.True(t, ok)
	require.Same(t, http.DefaultTransport, tokens.base)
	require.Equal(t, "fixture-key", tokens.apiKey)
	require.Equal(t, "fixture-token", tokens.functionToken)
}

type fixtureBrokenResponseBody struct{}

func (fixtureBrokenResponseBody) Read([]byte) (int, error) { return 0, io.ErrUnexpectedEOF }
func (fixtureBrokenResponseBody) Close() error             { return nil }

func TestReadAndMutationClientsPropagateTransportFailures(t *testing.T) {
	ctx := context.Background()
	for _, tc := range []struct {
		name string
		run  func(*Client) error
	}{
		{"get function", func(c *Client) error { _, err := c.GetFunctionDetails(ctx, "f", "v"); return err }},
		{"list function IDs", func(c *Client) error { _, err := c.ListFunctionIDs(ctx); return err }},
		{"list cluster groups", func(c *Client) error {
			_, err := c.ListClusterGroups(ctx, "http://fixture.invalid", "fixture-account", "fixture-token")
			return err
		}},
		{"queue position", func(c *Client) error { _, err := c.GetQueuePosition(ctx, "r"); return err }},
		{"function queue", func(c *Client) error { _, err := c.GetQueueDetails(ctx, "f"); return err }},
		{"version queue", func(c *Client) error { _, err := c.GetQueueDetailsForVersion(ctx, "f", "v"); return err }},
		{"delete deployment", func(c *Client) error { return c.DeleteDeployment(ctx, "f", "v", true) }},
		{"invoke function lookup", func(c *Client) error { _, err := c.InvokeFunction(ctx, "f", "v", nil, 1); return err }},
		{"invoke gateway", func(c *Client) error {
			_, err := c.InvokeFunctionWithOptions(ctx, "f", "v", nil, 1, &InvokeFunctionOptions{VanityHost: "fixture", Path: "/infer"})
			return err
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assertSingleTransportFailure(t, tc.run)
		})
	}

	t.Run("invalid request URL", func(t *testing.T) {
		_, err := (&Client{}).newInvokeRequest(ctx, "%", "f", false, nil, nil)
		require.ErrorContains(t, err, "failed to create request")
	})
	t.Run("request body cannot be encoded", func(t *testing.T) {
		body := map[string]interface{}{"bad": make(chan int)}
		_, err := (&Client{}).newInvokeRequest(ctx, "http://fixture.invalid", "f", false, body, nil)
		var unsupported *json.UnsupportedTypeError
		require.ErrorAs(t, err, &unsupported)
	})
	t.Run("gateway path is required", func(t *testing.T) {
		_, _, err := (&Client{}).invokeURL(ctx, "f", "v", &InvokeFunctionOptions{VanityHost: "fixture"})
		require.ErrorContains(t, err, "path (or inference-url) is required")
	})
	t.Run("gateway rejects an unencodable body", func(t *testing.T) {
		c := &Client{baseURL: "http://fixture.invalid", config: &Config{}}
		_, err := c.InvokeFunctionWithOptions(ctx, "f", "v", map[string]interface{}{"bad": make(chan int)}, 1, &InvokeFunctionOptions{VanityHost: "fixture", Path: "/infer"})
		var unsupported *json.UnsupportedTypeError
		require.ErrorAs(t, err, &unsupported)
	})
}

func TestInvocationAndICMSBodyReadFailures(t *testing.T) {
	ctx := context.Background()
	c := &Client{baseURL: "http://fixture.invalid", config: &Config{Debug: true}, httpClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, Body: fixtureBrokenResponseBody{}, Header: make(http.Header)}, nil
	})}}
	_, err := c.RegisterCluster(ctx, "http://fixture.invalid", "a", &RegisterClusterRequest{})
	require.ErrorContains(t, err, "read response body")
	_, err = c.ListClusters(ctx, "http://fixture.invalid", "a")
	require.ErrorContains(t, err, "read response body")
	_, err = c.InvokeFunctionWithOptions(ctx, "f", "v", nil, 1, &InvokeFunctionOptions{VanityHost: "fixture", Path: "/infer"})
	require.ErrorContains(t, err, "read response body")
	c.httpClient.Transport = &collectionResponseTransport{status: 200, body: `{"function":{"id":"f"}}`}
	_, _, err = c.invokeURL(ctx, "f", "v", nil)
	require.ErrorContains(t, err, "no inferenceUrl")
	c.httpClient.Transport = &collectionResponseTransport{status: 200, body: "{"}
	_, err = c.GetFunctionDetails(ctx, "f", "v")
	require.ErrorContains(t, err, "decode")
	req, err := http.NewRequest(http.MethodPost, "http://fixture.invalid", nil)
	require.NoError(t, err)
	c.applyInvokeRouting(req, "f", false, &InvokeFunctionOptions{VanityHost: "vanity.fixture"})
	require.Equal(t, "vanity.fixture", req.Host)
	applyInvokeOptions(req, nil)
	require.Equal(t, "http://fixture.invalid", c.invokeBaseURL())
	require.Equal(t, "llm.fixture.invalid", llmInvocationHostname("fixture.invalid"))
}

func TestMutationClientsPropagateTransportFailures(t *testing.T) {
	ctx := context.Background()
	for _, tc := range []struct {
		name string
		run  func(*Client) error
	}{
		{"create function", func(c *Client) error {
			_, err := c.CreateFunction(ctx, &CreateFunctionRequest{Name: "fixture", InferenceURL: "/infer"})
			return err
		}},
		{"delete function", func(c *Client) error { return c.DeleteFunction(ctx, "f", "v") }},
		{"update GPU specification", func(c *Client) error {
			_, err := c.UpdateGpuSpecification(ctx, "deployment", "gpu-spec", &UpdateGpuSpecificationRequest{})
			return err
		}},
		{"update function metadata", func(c *Client) error {
			return c.UpdateFunctionMetadata(ctx, "f", "v", &UpdateFunctionMetadataRequest{})
		}},
		{"register cluster", func(c *Client) error {
			_, err := c.RegisterCluster(ctx, "http://fixture.invalid", "account", &RegisterClusterRequest{})
			return err
		}},
		{"update cluster keys", func(c *Client) error {
			return c.UpdateClusterJWKS(ctx, "http://fixture.invalid", "cluster", &UpdateClusterJWKSRequest{})
		}},
		{"list clusters", func(c *Client) error { _, err := c.ListClusters(ctx, "http://fixture.invalid", "account"); return err }},
		{"delete cluster", func(c *Client) error { return c.DeleteCluster(ctx, "http://fixture.invalid", "account", "cluster") }},
		{"list basic task details", func(c *Client) error { _, err := c.ListBasicTaskDetails(ctx, []string{"task"}); return err }},
		{"delete task", func(c *Client) error { return c.DeleteTask(ctx, "task") }},
		{"cancel task", func(c *Client) error { _, err := c.CancelTask(ctx, "task"); return err }},
		{"update task secrets", func(c *Client) error {
			return c.UpdateTaskSecrets(ctx, "task", []SecretDto{{Name: "fixture", Value: "value"}})
		}},
		{"task GPU usage", func(c *Client) error { _, err := c.GetTaskGpuUsage(ctx, "account"); return err }},
		{"delete registry credential", func(c *Client) error { return c.DeleteRegistryCredential(ctx, "credential") }},
		{"delete telemetry", func(c *Client) error { return c.DeleteTelemetry(ctx, "telemetry") }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assertSingleTransportFailure(t, tc.run)
		})
	}
}

func assertSingleTransportFailure(t *testing.T, run func(*Client) error) {
	t.Helper()
	requests := 0
	c := &Client{
		baseURL: "http://fixture.invalid",
		config:  &Config{Debug: true, APIKey: "fixture-key", Token: "fixture-token", NVCTAPIKey: "fixture-task-key", BaseNVCTURL: "http://fixture.invalid"},
		httpClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
			requests++
			return nil, io.ErrClosedPipe
		})},
	}
	c.nvctHTTPClient = c.httpClient
	require.ErrorIs(t, run(c), io.ErrClosedPipe)
	require.Equal(t, 1, requests, "the failure must come from the transport, not input validation")
}
