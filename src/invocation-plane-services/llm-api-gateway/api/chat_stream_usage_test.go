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

package api

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"

	echo "github.com/labstack/echo/v4"
	"github.com/stretchr/testify/require"

	"github.com/dsx-ai-factory/nvcf/src/invocation-plane-services/llm-gateway/config"
	"github.com/dsx-ai-factory/nvcf/src/invocation-plane-services/llm-gateway/internal/ptr"
	"github.com/dsx-ai-factory/nvcf/src/invocation-plane-services/llm-gateway/models"
	"github.com/dsx-ai-factory/nvcf/src/invocation-plane-services/llm-gateway/provider"
	"github.com/dsx-ai-factory/nvcf/src/invocation-plane-services/llm-gateway/ratelimit"
	"github.com/dsx-ai-factory/nvcf/src/invocation-plane-services/llm-gateway/requestctx"
)

type usageStreamFixture struct {
	streamOptions *models.ChatCompletionStreamOptions
	provider      provider.InferenceProvider
}

// run sends one streaming chat request with 4 input and 6 output tokens committed,
// and returns the client's SSE body and the net limiter charge.
func (f usageStreamFixture) run(t *testing.T) (string, int64) {
	t.Helper()

	limiter := &recordingRateLimiter{}
	plan := ratelimit.NewAdmissionPlan(limiter, ratelimit.ResourceLimit{
		SubjectKey:      rateLimitSubjectKey("nca-456", "", "fn-chat"),
		SubjectRepr:     "org `nca-456` function `fn-chat`",
		Level:           ratelimit.LevelOrg,
		TokensPerMinute: 100,
	}, "req-stream")
	_, err := plan.Commit(context.Background(), ratelimit.ResourceRequest{InputTokens: 4, OutputTokens: 6})
	require.NoError(t, err)

	handlers := NewHandlers(nil, f.provider, limiter, nil)
	gc, rec := newRateLimitGatewayContext()
	gc.store.Set(contextKeyRequestContext, &requestctx.RequestContext{
		RequestID:  "req-stream",
		RoutingKey: "fn-chat",
		Model:      "company-name/model-name",
	})
	request := &provider.NormalizedRequest{
		ChatRequest: &models.ChatCompletionRequest{
			Model: "m",
			Messages: &[]models.ChatMessage{
				{Role: models.ChatCompletionRoleUser, Content: models.SingleTextContent("hello")},
			},
			Stream:        ptr.To(true),
			StreamOptions: f.streamOptions,
		},
		InputTokens:     4,
		MaxOutputTokens: 6,
		AdmissionPlan:   plan,
	}
	require.NoError(t, handlers.AsOpenAIChatHandlers().streamChatCompletion(gc, request))

	var net int64
	for _, call := range limiter.Calls() {
		net += call.tokensRequested
	}
	return rec.Body.String(), net
}

// clientDataLines returns the JSON payloads of the client's SSE data lines, without [DONE].
func clientDataLines(body string) []string {
	var lines []string
	for _, line := range strings.Split(body, "\n") {
		payload, ok := strings.CutPrefix(line, "data: ")
		if ok && payload != "[DONE]" {
			lines = append(lines, payload)
		}
	}
	return lines
}

// chunkJSON returns an OpenAI chat chunk with the fixed envelope and the given members.
func chunkJSON(members string) string {
	return `{"id":"c","object":"chat.completion.chunk","created":1,"model":"m",` + members + `}`
}

func usageJSON(completion int) string {
	return `"usage":{"prompt_tokens":4,"completion_tokens":` + strconv.Itoa(completion) +
		`,"total_tokens":` + strconv.Itoa(4+completion) + `}`
}

const contentChoicesJSON = `"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]`

func rawChunkEvents(t *testing.T, raws ...string) []provider.StreamEvent {
	t.Helper()

	events := make([]provider.StreamEvent, 0, len(raws))
	for _, raw := range raws {
		var chunk models.ChatCompletionChunk
		require.NoError(t, json.Unmarshal([]byte(raw), &chunk))
		events = append(events, provider.StreamEvent{Chunk: &chunk, Raw: json.RawMessage(raw)})
	}
	return events
}

// newOpenAIUsageProvider returns a Stargate provider whose fake backend follows the
// OpenAI contract: it adds "usage": null to each chunk and a final usage chunk
// with 4 prompt and 3 completion tokens only when the request sets include_usage.
func newOpenAIUsageProvider(t *testing.T) provider.InferenceProvider {
	t.Helper()

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			StreamOptions *models.ChatCompletionStreamOptions `json:"stream_options"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode upstream request: %v", err)
		}
		isUsageRequested := body.StreamOptions != nil && ptr.Deref(body.StreamOptions.IncludeUsage)
		content := `"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"length"}]`
		if isUsageRequested {
			content += `,"usage":null`
		}
		w.Header().Set(echo.HeaderContentType, "text/event-stream")
		_, _ = io.WriteString(w, "data: "+chunkJSON(content)+"\n\n")
		if isUsageRequested {
			_, _ = io.WriteString(w, "data: "+chunkJSON(`"choices":[],`+usageJSON(3))+"\n\n")
		}
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	t.Cleanup(upstream.Close)
	stargate, err := provider.NewStargateProvider(config.StargateConfig{URL: upstream.URL})
	require.NoError(t, err)
	return stargate
}

func TestStreamChatCompletion_AnyUsageOptIn_ChargesBackendUsage(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name            string
		streamOptions   *models.ChatCompletionStreamOptions
		wantClientUsage bool
	}{
		{"stream_options omitted", nil, false},
		{"include_usage false", &models.ChatCompletionStreamOptions{IncludeUsage: ptr.To(false)}, false},
		{"include_usage true", &models.ChatCompletionStreamOptions{IncludeUsage: ptr.To(true)}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			body, net := usageStreamFixture{streamOptions: tc.streamOptions, provider: newOpenAIUsageProvider(t)}.run(t)

			require.Equal(t, int64(7), net, "4 input + 3 reported output tokens")
			require.Equal(t, tc.wantClientUsage, strings.Contains(body, `"usage"`), body)
			require.Contains(t, body, `"content":"hi"`)
			require.Contains(t, body, "data: [DONE]")
		})
	}
}

// This test replaces the global meter provider, so it does not run in parallel.
func TestStreamChatCompletion_WithoutUsageOptIn_RecordsBackendUsage(t *testing.T) {
	reader := installDecisionMetricReader(t)

	body, _ := usageStreamFixture{provider: newOpenAIUsageProvider(t)}.run(t)

	require.NotContains(t, body, `"usage"`)
	streamLabel := map[string]string{"stream": "true"}
	tokens := counterSeries(t, reader, "llm_api_gateway_llm_tokens_total", streamLabel, "token_type")
	require.EqualValues(t, 4, tokens["prompt"], "prompt tokens")
	require.EqualValues(t, 3, tokens["completion"], "completion tokens")
}

func TestStreamChatCompletion_UsageOptIn_DecidesClientUsage(t *testing.T) {
	t.Parallel()

	var (
		content        = chunkJSON(contentChoicesJSON + `,"usage":null`)
		contentNoUsage = chunkJSON(contentChoicesJSON)
		running        = chunkJSON(contentChoicesJSON + "," + usageJSON(1))
		usageOnly      = chunkJSON(`"choices":[],` + usageJSON(3))
		usageExtension = chunkJSON(`"choices":[],` + usageJSON(3) + `,"nvext":{"worker_id":"w-1"}`)
		extensionOnly  = chunkJSON(`"choices":[],"nvext":{"worker_id":"w-1"}`)
		nullUsage      = chunkJSON(`"choices":[],"usage":null`)
		emptyChoices   = chunkJSON(`"choices":[]`)
	)
	optIn := &models.ChatCompletionStreamOptions{IncludeUsage: ptr.To(true)}

	for _, tc := range []struct {
		name          string
		streamOptions *models.ChatCompletionStreamOptions
		chunks        []string
		want          []string
	}{
		{"usage chunk dropped", nil, []string{content, usageOnly}, []string{contentNoUsage}},
		{"running usage removed", nil, []string{running, usageOnly}, []string{contentNoUsage}},
		{"usage chunk with extension members dropped", nil, []string{content, usageExtension}, []string{contentNoUsage}},
		{"extension chunk without usage kept", nil,
			[]string{content, extensionOnly, usageOnly}, []string{contentNoUsage, extensionOnly}},
		{"null usage chunk kept", nil, []string{content, nullUsage, usageOnly}, []string{contentNoUsage, emptyChoices}},
		{"include_usage false", &models.ChatCompletionStreamOptions{IncludeUsage: ptr.To(false)},
			[]string{content, usageOnly}, []string{contentNoUsage}},
		{"opt-in client gets usage", optIn, []string{content, usageOnly}, []string{content, usageOnly}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			body, net := usageStreamFixture{
				streamOptions: tc.streamOptions,
				provider:      &stubStreamProvider{events: rawChunkEvents(t, tc.chunks...)},
			}.run(t)

			got := clientDataLines(body)
			require.Len(t, got, len(tc.want), body)
			for i := range tc.want {
				require.JSONEq(t, tc.want[i], got[i], "data line %d", i)
			}
			require.Equal(t, int64(7), net, "4 input + 3 reported output tokens")
		})
	}
}

func TestStreamChatCompletion_TypedChunks_HideUsageWithoutOptIn(t *testing.T) {
	t.Parallel()

	content := provider.StreamEvent{Chunk: &models.ChatCompletionChunk{
		Model:   "m",
		Choices: []models.ChatCompletionChunkChoice{{Delta: models.ChatCompletionChunkDelta{Content: ptr.To("hi")}}},
		Usage:   &models.ChatCompletionUsage{PromptTokens: 4, CompletionTokens: 1, TotalTokens: 5},
	}}
	usageOnly := provider.StreamEvent{Chunk: &models.ChatCompletionChunk{
		Model: "m",
		Usage: &models.ChatCompletionUsage{PromptTokens: 4, CompletionTokens: 3, TotalTokens: 7},
	}}

	body, net := usageStreamFixture{
		provider: &stubStreamProvider{events: []provider.StreamEvent{content, usageOnly}},
	}.run(t)

	got := clientDataLines(body)
	require.Len(t, got, 1, body)
	require.NotContains(t, got[0], `"usage"`)
	require.Contains(t, got[0], `"content":"hi"`)
	require.Equal(t, int64(7), net, "4 input + 3 reported output tokens")
}

// Running usage (continuous_usage_stats) grows with each chunk, so the last one
// counts; a stream that does not complete keeps the release.
func TestStreamChatCompletion_RunningUsage_ChargesLastUsage(t *testing.T) {
	t.Parallel()

	running := func(completion int) string { return chunkJSON(contentChoicesJSON + "," + usageJSON(completion)) }
	final := chunkJSON(`"choices":[],` + usageJSON(3))

	for _, tc := range []struct {
		name     string
		events   []provider.StreamEvent
		canceled bool
		wantNet  int64
	}{
		{"final usage chunk", rawChunkEvents(t, running(1), running(2), running(3), final), false, 7},
		{"no final usage chunk", rawChunkEvents(t, running(1), running(2)), false, 6},
		{"canceled after running usage", rawChunkEvents(t, running(1), running(2)), true, 4},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			events := tc.events
			if tc.canceled {
				events = append(events, provider.StreamEvent{Err: context.Canceled})
			}
			_, net := usageStreamFixture{
				streamOptions: &models.ChatCompletionStreamOptions{IncludeUsage: ptr.To(true)},
				provider:      &stubStreamProvider{events: events},
			}.run(t)

			require.Equal(t, tc.wantNet, net)
		})
	}
}
