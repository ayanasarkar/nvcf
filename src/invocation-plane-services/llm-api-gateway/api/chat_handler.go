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
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"sync"
	"time"

	echo "github.com/labstack/echo/v4"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"

	"github.com/dsx-ai-factory/nvcf/src/invocation-plane-services/llm-gateway/internal/must"
	"github.com/dsx-ai-factory/nvcf/src/invocation-plane-services/llm-gateway/internal/ptr"
	"github.com/dsx-ai-factory/nvcf/src/invocation-plane-services/llm-gateway/models"
	"github.com/dsx-ai-factory/nvcf/src/invocation-plane-services/llm-gateway/provider"
	"github.com/dsx-ai-factory/nvcf/src/invocation-plane-services/llm-gateway/telemetry"
)

const (
	msgUpstreamStreamIncomplete        = "upstream stream ended before completion"
	defaultChatStreamHeartbeatInterval = 15 * time.Second
	chatStreamHeartbeatComment         = ": ping\n\n"
)

type UnaryResponseSender func(
	c *GatewayContext,
	response *models.ChatCompletionResponse,
	normalized *provider.NormalizedRequest,
) error

type StreamResponseSender func(
	c *GatewayContext,
	stream <-chan provider.StreamEvent,
	normalized *provider.NormalizedRequest,
) error

func (h *OpenAIChatHandlers) RegisterRoutes(group *echo.Group) {
	group.POST("/v1/chat/completions", h.CreateChatCompletion)
}

func (h *OpenAIChatHandlers) CreateChatCompletion(ec echo.Context) error {
	c := must.As[*GatewayContext](ec)

	rawBody, err := captureRequestBody(c.Request())
	if err != nil {
		return err
	}
	if err := requireJSONBody(c.Request(), rawBody); err != nil {
		return err
	}
	if err := rejectAmbiguousMembers(rawBody, models.ChatCompletionRequest{}); err != nil {
		return err
	}

	var request models.ChatCompletionRequest
	if err := c.Bind(&request); err != nil {
		return requestDecodeError(err)
	}

	return h.handleChatCompletionRequest(c, &request, rawBody, nil, nil)
}

func (h *OpenAIChatHandlers) handleChatCompletionRequest(
	c *GatewayContext,
	request *models.ChatCompletionRequest,
	rawBody []byte,
	overrideUnaryResponseSender UnaryResponseSender,
	overrideStreamResponseSender StreamResponseSender,
) error {
	responseModel := request.Model
	if err := applyChatSessionAffinity(c, request); err != nil {
		return err
	}
	h.handlers.setChatLastClusterKeys(c.RequestContext(), rawBody)
	normalized, err := h.handlers.normalizeChatRequest(c, request, rawBody)
	if err != nil {
		return err
	}

	if ptr.Deref(request.Stream) {
		return h.streamChatCompletionWithSender(c, normalized, responseModel, overrideStreamResponseSender)
	}

	finalizeCtx := context.WithoutCancel(c.UserContext())
	var finalUsage *models.ChatCompletionUsage
	defer func() {
		h.handlers.finalizeTokenConsumption(finalizeCtx, normalized, finalUsage)
	}()

	response, err := h.handlers.provider.Complete(
		c.UserContext(),
		c.RequestContext(),
		normalized,
	)
	if err != nil {
		return providerHTTPError(err)
	}

	if usageHasTokenCounts(&response.Usage) {
		finalUsage = &response.Usage
		h.handlers.observability.recordLLMUsage(
			c.UserContext(),
			endpointLabel(c),
			requestFunctionID(c),
			finalUsage,
			false,
		)
	}
	if responseModel != "" {
		response.Model = responseModel
	}
	setMultiTurnSessionResponseHeader(c)

	if overrideUnaryResponseSender != nil {
		return overrideUnaryResponseSender(c, response, normalized)
	}

	return c.JSON(http.StatusOK, response)
}

func (h *OpenAIChatHandlers) streamChatCompletion(
	c *GatewayContext,
	request *provider.NormalizedRequest,
) error {
	responseModel := ""
	if request != nil && request.ChatRequest != nil {
		responseModel = request.ChatRequest.Model
	}
	return h.streamChatCompletionWithSender(c, request, responseModel, nil)
}

func (h *OpenAIChatHandlers) streamChatCompletionWithSender(
	c *GatewayContext,
	request *provider.NormalizedRequest,
	responseModel string,
	overrideStreamResponseSender StreamResponseSender,
) error {
	finalizeCtx := context.WithoutCancel(c.UserContext())
	finalization := &streamFinalizationState{}
	defer func() {
		// The drain below can still deliver a usage chunk, so claim the state:
		// a release followed by a finalize charges the input tokens twice.
		if !finalization.MarkFinalized() {
			return
		}
		h.handlers.releaseReservedTokenConsumption(finalizeCtx, request)
	}()

	stream, err := h.handlers.provider.Stream(
		c.UserContext(),
		c.RequestContext(),
		request,
	)
	if err != nil {
		return providerHTTPError(err)
	}
	setMultiTurnSessionResponseHeader(c)

	wrappedStream := h.wrapStreamForFinalization(
		finalizeCtx,
		c.UserContext(),
		endpointLabel(c),
		requestFunctionID(c),
		request,
		responseModel,
		stream,
		finalization,
	)
	if wrappedStream != nil {
		// A handler that stops reading early, for example after a failed client write,
		// must not strand the stream goroutines: drain until the provider closes the stream.
		defer func() {
			go func() {
				for range wrappedStream {
				}
			}()
		}()
	}
	if overrideStreamResponseSender != nil {
		return overrideStreamResponseSender(c, wrappedStream, request)
	}

	header := c.Response().Header()
	header.Set(echo.HeaderContentType, "text/event-stream")
	header.Set(echo.HeaderCacheControl, "no-cache")
	header.Set(echo.HeaderConnection, "keep-alive")
	c.Response().WriteHeader(http.StatusOK)
	c.Response().Flush()

	if wrappedStream == nil {
		_, err = c.Response().Write([]byte("data: [DONE]\n\n"))
		if err == nil {
			c.Response().Flush()
		}
		return err
	}

	shouldHideUsage := !hasClientUsageOptIn(request)
	interval := h.streamHeartbeatInterval()
	var heartbeat *time.Ticker
	var heartbeatCh <-chan time.Time
	if interval > 0 {
		heartbeat = time.NewTicker(interval)
		defer heartbeat.Stop()
		heartbeatCh = heartbeat.C
	}

	for {
		var (
			event provider.StreamEvent
			ok    bool
		)
		select {
		case event, ok = <-wrappedStream:
			if !ok {
				_, err = c.Response().Write([]byte("data: [DONE]\n\n"))
				if err == nil {
					c.Response().Flush()
				}
				return err
			}
		case <-heartbeatCh:
			if _, err := c.Response().Write([]byte(chatStreamHeartbeatComment)); err != nil {
				return err
			}
			c.Response().Flush()
			continue
		}

		if event.Err != nil {
			if errors.Is(event.Err, context.Canceled) {
				return nil
			}
			return failChatCompletionStream(c, event.Err)
		}

		if event.Chunk == nil {
			continue
		}

		payload, err := clientChatChunkPayload(event, responseModel, shouldHideUsage)
		if err != nil {
			return err
		}
		if payload == nil {
			continue
		}

		if _, err := c.Response().Write([]byte("data: ")); err != nil {
			return err
		}
		if _, err := c.Response().Write(payload); err != nil {
			return err
		}
		if _, err := c.Response().Write([]byte("\n\n")); err != nil {
			return err
		}
		c.Response().Flush()
		if heartbeat != nil {
			heartbeat.Reset(interval)
		}
	}
}

// failChatCompletionStream ends a stream whose upstream failed after the 200: an error
// event instead of [DONE] makes OpenAI SDKs raise, and the returned status marks the
// request failed: the 4xx of an upstream event that rejects the request, else 502.
// An upstream error event keeps its fields but takes the gateway's error shape.
func failChatCompletionStream(c *GatewayContext, cause error) error {
	status := http.StatusBadGateway
	event := openAIError{Message: msgUpstreamStreamIncomplete, Type: openAIErrorType(status)}
	var upstreamErr *provider.UpstreamStreamError
	if errors.As(cause, &upstreamErr) {
		if isUpstreamClientError(upstreamErr.Status) {
			status = upstreamErr.Status
		}
		event = openAIError{
			Message: cmp.Or(upstreamErr.Message, msgUpstreamStreamIncomplete),
			Type:    cmp.Or(ptr.Deref(upstreamErr.Type), openAIErrorType(status)),
			Param:   upstreamErr.Param,
			Code:    upstreamErr.Code,
		}
	}
	failure := echo.NewHTTPError(status, msgUpstreamStreamIncomplete)
	payload, err := json.Marshal(openAIErrorResponse{Error: event})
	if err != nil {
		return failure.SetInternal(errors.Join(cause, err))
	}
	_, writeErr := fmt.Fprintf(c.Response(), "data: %s\n\n", payload)
	if writeErr == nil {
		c.Response().Flush()
	}
	return failure.SetInternal(errors.Join(cause, writeErr))
}

type streamFinalizationState struct {
	mu        sync.Mutex
	finalized bool
}

func (s *streamFinalizationState) MarkFinalized() bool {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.finalized {
		return false
	}

	s.finalized = true
	return true
}

func (h *OpenAIChatHandlers) wrapStreamForFinalization(
	finalizeCtx context.Context,
	streamCtx context.Context,
	endpoint string,
	functionID string,
	request *provider.NormalizedRequest,
	responseModel string,
	stream <-chan provider.StreamEvent,
	state *streamFinalizationState,
) <-chan provider.StreamEvent {
	if stream == nil {
		return nil
	}

	wrapped := make(chan provider.StreamEvent)
	go func() {
		defer close(wrapped)
		ctx, span := telemetry.Tracer().Start(streamCtx, "llm-api-gateway.stream")
		defer span.End()
		span.SetAttributes(attribute.String("endpoint", endpoint))
		if functionID != "" {
			span.SetAttributes(attribute.String("nvcf.function.id", functionID))
		}

		streamStart := time.Now()
		firstTokenRecorded := false
		streamStatus := "completed"
		observation := streamObservation{
			ctx:                context.WithoutCancel(ctx),
			finalizeCtx:        finalizeCtx,
			endpoint:           endpoint,
			functionID:         functionID,
			metrics:            h.handlers.observability,
			request:            request,
			firstTokenRecorded: &firstTokenRecorded,
			streamStart:        streamStart,
			state:              state,
			span:               span,
		}
		defer func() {
			telemetry.RecordWithContext(
				context.WithoutCancel(ctx),
				observation.metrics.streamDuration,
				time.Since(streamStart).Seconds(),
				attribute.String("endpoint", endpoint),
				attribute.String("status", streamStatus),
				telemetry.FunctionIDAttribute(functionID),
			)
		}()

		var lastUsage *models.ChatCompletionUsage
		for event := range stream {
			setChunkResponseModel(event.Chunk, responseModel)
			if status, ok := h.observeStreamEvent(observation, event); ok {
				streamStatus = status
			}
			if chunk := event.Chunk; chunk != nil && usageHasTokenCounts(chunk.Usage) {
				usage := *chunk.Usage
				lastUsage = &usage
				// Running usage (continuous_usage_stats) rides on content chunks and grows,
				// so only the final usage chunk or a completed stream settles it.
				if isUsageOnlyChunk(chunk) {
					h.finalizeStreamUsage(observation, lastUsage)
				}
			}

			wrapped <- event
		}
		if streamStatus != "completed" {
			return
		}
		switch {
		case lastUsage != nil:
			h.finalizeStreamUsage(observation, lastUsage)
		case firstTokenRecorded:
			telemetry.Logger(observation.ctx).Warn().
				Str("function_id", functionID).
				Msg("Chat stream completed without usage; releasing output reservation")
		}
	}()

	return wrapped
}

type streamObservation struct {
	ctx                context.Context
	finalizeCtx        context.Context
	endpoint           string
	functionID         string
	metrics            observabilityMetrics
	request            *provider.NormalizedRequest
	firstTokenRecorded *bool
	streamStart        time.Time
	state              *streamFinalizationState
	span               trace.Span
}

func (h *OpenAIChatHandlers) observeStreamEvent(obs streamObservation, event provider.StreamEvent) (string, bool) {
	streamStatus, hasStatus := streamEventStatus(event.Err, obs.span)
	recordFirstTokenIfNeeded(
		obs.ctx,
		obs.endpoint,
		obs.functionID,
		obs.metrics,
		event.Chunk,
		obs.firstTokenRecorded,
		obs.streamStart,
	)
	return streamStatus, hasStatus
}

// hasClientUsageOptIn reports whether the client asked for usage chunks; the
// gateway requests them upstream for every stream.
func hasClientUsageOptIn(request *provider.NormalizedRequest) bool {
	return request != nil && request.ChatRequest != nil && request.ChatRequest.StreamOptions != nil &&
		ptr.Deref(request.ChatRequest.StreamOptions.IncludeUsage)
}

// isUsageOnlyChunk reports the final usage chunk of an OpenAI stream.
func isUsageOnlyChunk(chunk *models.ChatCompletionChunk) bool {
	return chunk.Usage != nil && len(chunk.Choices) == 0
}

// clientChatChunkPayload relays the upstream chunk bytes so fields the gateway
// does not model reach the client. Model is rewritten, matching
// setChunkResponseModel. With shouldHideUsage, usage is removed, and a nil
// payload means a usage-only chunk that is not relayed: a client that did not
// opt in never received it, whatever other members the backend puts on it.
func clientChatChunkPayload(event provider.StreamEvent, responseModel string, shouldHideUsage bool) ([]byte, error) {
	if shouldHideUsage && isUsageOnlyChunk(event.Chunk) {
		return nil, nil
	}
	if len(event.Raw) == 0 {
		chunk := *event.Chunk
		if shouldHideUsage {
			chunk.Usage = nil
		}
		payload, err := json.Marshal(chunk)
		if err != nil {
			return nil, fmt.Errorf("marshal chat chunk: %w", err)
		}
		return payload, nil
	}
	if responseModel == "" && !shouldHideUsage {
		return event.Raw, nil
	}

	var chunk map[string]json.RawMessage
	if err := json.Unmarshal(event.Raw, &chunk); err != nil {
		return nil, fmt.Errorf("decode chat chunk: %w", err)
	}
	if shouldHideUsage {
		delete(chunk, "usage")
	}
	if responseModel != "" {
		model, err := json.Marshal(responseModel)
		if err != nil {
			return nil, fmt.Errorf("marshal chat chunk model: %w", err)
		}
		chunk["model"] = model
	}

	payload, err := json.Marshal(chunk)
	if err != nil {
		return nil, fmt.Errorf("marshal chat chunk: %w", err)
	}
	return payload, nil
}

func setChunkResponseModel(chunk *models.ChatCompletionChunk, responseModel string) {
	if chunk != nil && responseModel != "" {
		chunk.Model = responseModel
	}
}

func streamEventStatus(err error, span trace.Span) (string, bool) {
	if err == nil {
		return "", false
	}
	if errors.Is(err, context.Canceled) {
		return "canceled", true
	}
	span.RecordError(err)
	span.SetStatus(codes.Error, "stream failed")
	return "error", true
}

func recordFirstTokenIfNeeded(
	ctx context.Context,
	endpoint string,
	functionID string,
	metrics observabilityMetrics,
	chunk *models.ChatCompletionChunk,
	firstTokenRecorded *bool,
	streamStart time.Time,
) {
	if chunk == nil || *firstTokenRecorded || !chunkHasContent(chunk) {
		return
	}
	*firstTokenRecorded = true
	telemetry.RecordWithContext(
		ctx,
		metrics.streamFirstToken,
		time.Since(streamStart).Seconds(),
		attribute.String("endpoint", endpoint),
		telemetry.FunctionIDAttribute(functionID),
	)
}

func (h *OpenAIChatHandlers) finalizeStreamUsage(obs streamObservation, usage *models.ChatCompletionUsage) {
	if !obs.state.MarkFinalized() {
		return
	}
	h.handlers.observability.recordLLMUsage(obs.ctx, obs.endpoint, obs.functionID, usage, true)
	h.handlers.finalizeTokenConsumption(obs.finalizeCtx, obs.request, usage)
}

func chunkHasContent(chunk *models.ChatCompletionChunk) bool {
	if chunk == nil {
		return false
	}
	for _, choice := range chunk.Choices {
		if choice.Delta.Content != nil && *choice.Delta.Content != "" {
			return true
		}
	}
	return false
}

func (h *OpenAIChatHandlers) streamHeartbeatInterval() time.Duration {
	if h == nil || h.handlers == nil {
		return defaultChatStreamHeartbeatInterval
	}
	return h.handlers.chatStreamHeartbeatInterval
}
