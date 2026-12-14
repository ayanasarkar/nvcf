/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.nvidia.icms.service.internal;

import static com.nvidia.icms.inbound.rest.model.SpotRequestStatusCode.PENDING_FULFILLMENT;
import static com.nvidia.icms.inbound.rest.model.SpotRequestStatusCode.PENDING_EVALUATION;
import static com.nvidia.icms.util.TestUtil.DUMMY_NON_BYOC_INSTANCE_TYPE;
import static com.nvidia.icms.util.TestUtil.DUMMY_NON_BYOC_NCA_ID;
import static com.nvidia.icms.util.TestUtil.DUMMY_REQUEST_ID;
import static com.nvidia.icms.util.TestUtil.getDummyClientRequestDataModel;
import static com.nvidia.icms.util.TestUtil.getDummyInstancePlacementValidationResponse;
import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.argThat;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.inOrder;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.nvidia.icms.configuration.bean.IcmsConfigurationProperties;
import com.nvidia.icms.errors.IcmsInternalServerException;
import com.nvidia.icms.errors.IcmsNotFoundException;
import com.nvidia.icms.errors.PreConditionFailedException;
import com.nvidia.icms.inbound.rest.model.CloudProvider;
import com.nvidia.icms.inbound.rest.model.ResourceProvider;
import com.nvidia.icms.inbound.rest.model.SpotInstanceRequestState;
import com.nvidia.icms.inbound.rest.model.SpotInstanceRequestStatusUpdateRequest;
import com.nvidia.icms.inbound.rest.model.SpotInstanceStatusUpdateRequest.InstancePlacement;
import com.nvidia.icms.inbound.rest.model.SpotRequestStatusCode;
import com.nvidia.icms.outbound.cassandra.request.InstanceRequestV2Repository;
import com.nvidia.icms.outbound.cassandra.request.entity.InstanceRequestV2Entity;
import com.nvidia.icms.outbound.cassandra.reservation.entity.ReservationEntity;
import com.nvidia.icms.outbound.cassandra.sqsmessage.SqsMessageRepository;
import com.nvidia.icms.outbound.cassandra.sqsmessage.entity.SqsMessageEntity;
import com.nvidia.icms.outbound.cassandra.sqsmessage.entity.SqsMessageKey;
import com.nvidia.icms.outbound.sqs.model.CapacityType;
import com.nvidia.icms.service.AppAuditService;
import com.nvidia.icms.service.ByocService;
import com.nvidia.icms.service.InstanceServiceHelper;
import com.nvidia.icms.service.platform.ComputePlatformTestFixtures;
import com.nvidia.icms.service.telemetry.TelemetryEventClient;
import com.nvidia.icms.service.telemetry.model.Events;
import com.nvidia.icms.util.TimeUtils;
import java.time.Instant;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;

class InternalInstanceServiceConcurrencyTest {

    private final InstanceRequestV2Repository requestRepository =
            mock(InstanceRequestV2Repository.class);
    private final SqsMessageRepository messageRepository = mock(SqsMessageRepository.class);
    private final ReservationCapacityValidationHelper reservationValidation =
            mock(ReservationCapacityValidationHelper.class);
    private final TelemetryEventClient telemetryEventClient = mock(TelemetryEventClient.class);
    private final AppAuditService auditService = mock(AppAuditService.class);
    private final Map<String, SqsMessageEntity> claimedBatches = new ConcurrentHashMap<>();
    private final InternalInstanceServiceHelper placementHelper =
            mock(InternalInstanceServiceHelper.class);
    private InternalInstanceService firstService;
    private InternalInstanceService secondService;

    @BeforeEach
    void setUp() {
        var configuration = mock(IcmsConfigurationProperties.class);
        when(configuration.getRequestCancelDurationInMin()).thenReturn(30);
        when(configuration.isRequestStateTransitionToActiveEnabled()).thenReturn(true);
        when(placementHelper.validateInstancePlacement(any(), anyString(), eq(DUMMY_REQUEST_ID)))
                .thenAnswer(invocation -> getDummyInstancePlacementValidationResponse(
                        invocation.getArgument(0), CloudProvider.GFN, ResourceProvider.GFN));
        var instanceHelper = mock(InstanceServiceHelper.class);
        when(instanceHelper.getLaunchSpecificationForTelemetry(anyString()))
                .thenReturn(getDummyClientRequestDataModel(DUMMY_NON_BYOC_INSTANCE_TYPE,
                        DUMMY_NON_BYOC_NCA_ID, DUMMY_REQUEST_ID, CloudProvider.GFN.toString())
                        .getLaunchSpecification());
        when(requestRepository.findRequestById(DUMMY_REQUEST_ID)).thenAnswer(invocation ->
                Optional.of(requestEntity(PENDING_FULFILLMENT, true)));
        when(requestRepository.updateStatusIfPendingEvaluation(any())).thenReturn(true);
        when(messageRepository.findByRequestId(DUMMY_REQUEST_ID))
                .thenAnswer(invocation -> List.copyOf(claimedBatches.values()));
        when(messageRepository.findByRequestIdAndMessageBatchId(eq(DUMMY_REQUEST_ID), anyString()))
                .thenAnswer(invocation -> Optional.ofNullable(
                        claimedBatches.get(invocation.getArgument(1))));
        doAnswer(invocation -> {
            SqsMessageEntity entity = invocation.getArgument(0);
            claimedBatches.put(entity.getKey().getMessageBatchId(), entity.toBuilder().build());
            return null;
        }).when(messageRepository).update(any());

        firstService = newService(configuration, placementHelper, instanceHelper);
        secondService = newService(configuration, placementHelper, instanceHelper);
    }

    @AfterEach
    void batchAcknowledgmentsDoNotUseConditionalInserts() {
        verify(messageRepository, never()).insert(any());
    }

    @Test
    void concurrentZones_withIndependentBatchIds_preserveBothAcknowledgments() throws Exception {
        // Both pods read before either writes. These independent batches total the requested five;
        // this does not assert an atomic aggregate-capacity limit across concurrent batches.
        assertThat(claimConcurrently("batch-a", 2, "zone-a", "batch-b", 3, "zone-b"))
                .isEqualTo(2);

        assertThat(claimedBatches).containsOnlyKeys("batch-a", "batch-b");
        assertThat(claimedBatches.get("batch-a").getZone()).isEqualTo("zone-a");
        assertThat(claimedBatches.get("batch-b").getZone()).isEqualTo("zone-b");
        assertThat(claimedBatches.values().stream()
                .mapToInt(SqsMessageEntity::getAcknowledgedInstances).sum()).isEqualTo(5);
        verify(messageRepository, times(2)).update(any());
    }

    @Test
    void concurrentRetriesFromWinningZone_areIdempotent() throws Exception {
        assertThat(claimConcurrently("batch-1", 2, "zone-a", "zone-a")).isEqualTo(2);

        assertThat(claimedBatches).hasSize(1);
        assertThat(claimedBatches.get("batch-1").getAcknowledgedInstances()).isEqualTo(2);
        verify(messageRepository, times(2)).update(any());
    }

    @Test
    void concurrentFirstAcknowledgments_preserveBothBatchesAndPendingRequest() throws Exception {
        var storedRequest = new AtomicReference<>(requestEntity(PENDING_EVALUATION, false));
        when(requestRepository.findRequestById(DUMMY_REQUEST_ID)).thenAnswer(invocation ->
                Optional.of(storedRequest.get().toBuilder().build()));
        when(requestRepository.updateStatusIfPendingEvaluation(any()))
                .thenAnswer(invocation -> {
                    InstanceRequestV2Entity update = invocation.getArgument(0);
                    storedRequest.set(update.toBuilder().build());
                    return true;
                });

        assertThat(claimConcurrently("batch-a", 2, "zone-a", "batch-b", 3, "zone-b"))
                .isEqualTo(2);

        verify(requestRepository, times(2)).updateStatusIfPendingEvaluation(any());
        verify(requestRepository, never()).update(any());
        assertThat(claimedBatches).containsOnlyKeys("batch-a", "batch-b");
        assertThat(claimedBatches.values().stream()
                .mapToInt(SqsMessageEntity::getAcknowledgedInstances).sum()).isEqualTo(5);
        assertThat(storedRequest.get().getState()).isEqualTo(SpotInstanceRequestState.OPEN);
        assertThat(storedRequest.get().getStatusCode()).isEqualTo(PENDING_FULFILLMENT.toString());
        assertThat(storedRequest.get().getCheckBatchwiseInfo()).isTrue();
    }

    @ParameterizedTest
    @CsvSource({"GFN,GFN,SPOT", "GFN,GFN,RESERVED", "GFN,GFN,RESERVED_BACKUP",
            "BYOC,ONPREM,SPOT", "OCI,OCI,SPOT"})
    void independentZoneBatches_preserveProviderAndCapacityMetadata(
            ResourceProvider resourceProvider, CloudProvider cloudProvider,
            CapacityType capacityType) {
        var request = requestEntity(PENDING_FULFILLMENT, true);
        request.setResourceProvider(resourceProvider);
        when(requestRepository.findRequestById(DUMMY_REQUEST_ID)).thenReturn(Optional.of(request));
        when(placementHelper.validateInstancePlacement(any(), anyString(), eq(DUMMY_REQUEST_ID)))
                .thenAnswer(invocation -> getDummyInstancePlacementValidationResponse(
                        invocation.getArgument(0), cloudProvider, resourceProvider));
        for (String zone : List.of("zone-a", "zone-b")) {
            UUID reservationId = capacityType == CapacityType.SPOT ? null : UUID.randomUUID();
            if (reservationId != null) {
                when(reservationValidation.validateAndGetReservationEntity(reservationId))
                        .thenReturn(Optional.of(ReservationEntity.builder()
                                .reservationId(reservationId)
                                .ncaId(DUMMY_NON_BYOC_NCA_ID)
                                .clusterId(zone)
                                .reservedGpuCount(3)
                                .availableGpuCount(3.0)
                                .build()));
            }
            int count = zone.equals("zone-a") ? 2 : 3;
            var update = new SpotInstanceRequestStatusUpdateRequest(PENDING_FULFILLMENT,
                    zone + "-batch", count, new InstancePlacement(zone),
                    reservationId, capacityType);
            firstService.updateInstanceRequestStatus(zone, DUMMY_REQUEST_ID,
                    update, new HashMap<>());

            var stored = claimedBatches.get(zone + "-batch");
            assertThat(stored.getZone()).isEqualTo(zone);
            assertThat(stored.getAcknowledgedInstances()).isEqualTo(count);
            assertThat(stored.getCloudProvider()).isEqualTo(cloudProvider.toString());
            assertThat(stored.getCapacityType()).isEqualTo(capacityType);
            assertThat(stored.getReservationId()).isEqualTo(reservationId);
        }
        assertThat(claimedBatches).containsOnlyKeys("zone-a-batch", "zone-b-batch");
        verify(messageRepository, times(2)).update(any());
    }

    @Test
    void independentBatches_afterCapacityIsAcknowledged_rejectFurtherAcknowledgments() {
        assertThat(tryClaim(firstService, "batch-a", 2, "zone-a")).isEqualTo(1);
        assertThat(tryClaim(secondService, "batch-b", 3, "zone-b")).isEqualTo(1);

        assertThat(tryClaim(firstService, "batch-c", 1, "zone-a")).isZero();

        assertThat(claimedBatches).containsOnlyKeys("batch-a", "batch-b");
        verify(messageRepository, times(2)).update(any());
    }

    @ParameterizedTest
    @EnumSource(value = SpotRequestStatusCode.class,
            names = {"CANNOT_FULFILL", "SCHEDULE_EXPIRED"})
    void failedBatch_allowsIndependentBatchFromAnotherZoneToUseReleasedCapacity(
            SpotRequestStatusCode failureStatus) {
        assertThat(tryClaim(firstService, "batch-a", 2, "zone-a")).isEqualTo(1);
        firstService.updateInstanceRequestStatus("zone-a", DUMMY_REQUEST_ID,
                new SpotInstanceRequestStatusUpdateRequest(failureStatus,
                        "batch-a", 2, new InstancePlacement("zone-a"), null, CapacityType.SPOT),
                new HashMap<>());

        assertThat(tryClaim(secondService, "batch-b", 5, "zone-b")).isEqualTo(1);

        assertThat(claimedBatches).containsOnlyKeys("batch-a", "batch-b");
        assertThat(claimedBatches.get("batch-a").getStatus()).isEqualTo(failureStatus);
        assertThat(claimedBatches.get("batch-b").getAcknowledgedInstances()).isEqualTo(5);
        assertThat(claimedBatches.get("batch-b").getZone()).isEqualTo("zone-b");
        verify(messageRepository, times(3)).update(any());
    }

    @Test
    void batchUpsertFailure_preservesOriginalErrorWithoutAcceptingRequest() {
        when(requestRepository.findRequestById(DUMMY_REQUEST_ID)).thenAnswer(invocation ->
                Optional.of(requestEntity(PENDING_EVALUATION, false)));
        var cause = new IllegalStateException("Database unavailable");
        var failure = new IcmsInternalServerException("Batch upsert failed", cause);
        doAnswer(invocation -> {
            throw failure;
        }).when(messageRepository).update(any());

        var actual = assertThrows(IcmsInternalServerException.class, () ->
                tryClaim(firstService, "batch-1", 2, "zone-a"));

        assertThat(actual).isSameAs(failure);
        assertThat(actual.getCause()).isSameAs(cause);
        assertThat(actual.getStatusCode().value()).isEqualTo(500);
        assertThat(claimedBatches).isEmpty();
        verify(messageRepository, never()).findByRequestIdAndMessageBatchId(any(), any());
        verify(requestRepository, never()).updateStatusIfPendingEvaluation(any());
        verify(telemetryEventClient, never()).triggerEvent(any());
        assertNoRequestLifecycleEvents();
    }

    @Test
    void requestStatusWriteFailure_retryByWinningZoneRepairsRequestStatus() {
        when(requestRepository.findRequestById(DUMMY_REQUEST_ID)).thenAnswer(invocation ->
                Optional.of(requestEntity(PENDING_EVALUATION, false)));
        when(messageRepository.findByRequestId(DUMMY_REQUEST_ID))
                .thenAnswer(invocation -> List.copyOf(claimedBatches.values()));
        when(requestRepository.updateStatusIfPendingEvaluation(any()))
                .thenThrow(new IcmsInternalServerException("Request status write failed"))
                .thenReturn(true);

        assertThrows(IcmsInternalServerException.class, () ->
                tryClaim(firstService, "batch-1", 2, "zone-a"));
        assertThat(tryClaim(firstService, "batch-1", 2, "zone-a")).isEqualTo(1);

        verify(requestRepository, times(2)).updateStatusIfPendingEvaluation(any());
        verify(requestRepository, never()).update(any());
        assertThat(claimedBatches).hasSize(1);
        verify(messageRepository).update(any());
    }

    @ParameterizedTest
    @CsvSource(value = {
            "NULL,false", "false,false", "true,false",
            "NULL,true", "false,true", "true,true"
    }, nullValues = "NULL")
    void pendingFulfillmentAcknowledgment_preservesStatusWhileEnablingBatchTracking(
            Boolean initialFlag, boolean duplicate) {
        var request = requestEntity(PENDING_FULFILLMENT, false);
        request.setCheckBatchwiseInfo(initialFlag);
        request.setStatusMessage("Existing acknowledgment");
        Instant originalStatusTime = Instant.parse("2026-11-01T00:00:00Z");
        request.setStatusUpdateTime(originalStatusTime);
        when(requestRepository.findRequestById(DUMMY_REQUEST_ID)).thenReturn(Optional.of(request));
        when(requestRepository.enableBatchwiseInfoIfOpenOrActive(DUMMY_REQUEST_ID))
                .thenReturn(true);
        var winner = terminalBatch(PENDING_FULFILLMENT);
        if (duplicate) {
            claimedBatches.put("batch-1", winner);
        }
        when(messageRepository.findByRequestId(DUMMY_REQUEST_ID))
                .thenReturn(duplicate ? List.of(winner) : List.of());

        assertThat(tryClaim(firstService, "batch-1", 2, "zone-a")).isEqualTo(1);

        assertThat(request.getCheckBatchwiseInfo()).isTrue();
        assertThat(request.getState()).isEqualTo(SpotInstanceRequestState.OPEN);
        assertThat(request.getStatusCode()).isEqualTo(PENDING_FULFILLMENT.toString());
        assertThat(request.getStatusMessage()).isEqualTo("Existing acknowledgment");
        assertThat(request.getStatusUpdateTime()).isEqualTo(originalStatusTime);
        assertThat(claimedBatches).containsOnlyKeys("batch-1");
        if (Boolean.TRUE.equals(initialFlag)) {
            verify(requestRepository, never())
                    .enableBatchwiseInfoIfOpenOrActive(anyString());
        } else {
            verify(requestRepository).enableBatchwiseInfoIfOpenOrActive(DUMMY_REQUEST_ID);
            if (!duplicate) {
                var order = inOrder(requestRepository, messageRepository);
                order.verify(requestRepository)
                        .enableBatchwiseInfoIfOpenOrActive(DUMMY_REQUEST_ID);
                order.verify(messageRepository).update(any());
            }
        }
        if (duplicate) {
            verify(messageRepository, never()).update(any());
            assertThat(claimedBatches.get("batch-1")).isSameAs(winner);
        }
        verify(requestRepository, never()).updateStatusIfPendingEvaluation(any());
        verify(requestRepository, never()).update(any());
        assertNoRequestLifecycleEvents();
    }

    @ParameterizedTest
    @CsvSource(value = {
            "NULL,false", "false,false", "NULL,true", "false,true"
    }, nullValues = "NULL")
    void enablingBatchTrackingRacingWithTermination_doesNotPersistNewBatchOrReopenRequest(
            Boolean initialFlag, boolean duplicate) {
        var snapshot = requestEntity(PENDING_FULFILLMENT, false);
        snapshot.setCheckBatchwiseInfo(initialFlag);
        var closed = requestEntity(SpotRequestStatusCode.FULFILLED, false);
        closed.setState(SpotInstanceRequestState.CLOSED);
        when(requestRepository.findRequestById(DUMMY_REQUEST_ID))
                .thenReturn(Optional.of(snapshot), Optional.of(closed));
        when(requestRepository.enableBatchwiseInfoIfOpenOrActive(DUMMY_REQUEST_ID))
                .thenReturn(false);
        var winner = terminalBatch(PENDING_FULFILLMENT);
        if (duplicate) {
            claimedBatches.put("batch-1", winner);
        }
        when(messageRepository.findByRequestId(DUMMY_REQUEST_ID))
                .thenReturn(duplicate ? List.of(winner) : List.of());

        assertThat(tryClaim(firstService, "batch-1", 2, "zone-a")).isZero();

        assertThat(closed.getState()).isEqualTo(SpotInstanceRequestState.CLOSED);
        assertThat(closed.getStatusCode()).isEqualTo(SpotRequestStatusCode.FULFILLED.toString());
        assertThat(closed.getCheckBatchwiseInfo()).isFalse();
        assertThat(snapshot.getCheckBatchwiseInfo()).isEqualTo(initialFlag);
        verify(requestRepository, times(2)).findRequestById(DUMMY_REQUEST_ID);
        verify(requestRepository).enableBatchwiseInfoIfOpenOrActive(DUMMY_REQUEST_ID);
        verify(requestRepository, never()).updateStatusIfPendingEvaluation(any());
        verify(requestRepository, never()).update(any());
        verify(messageRepository, never()).update(any());
        assertNoRequestLifecycleEvents();
    }

    @Test
    void enablingBatchTrackingAfterRequestRemoval_reportsNotFoundWithoutPersistingBatch() {
        var snapshot = requestEntity(PENDING_FULFILLMENT, false);
        when(requestRepository.findRequestById(DUMMY_REQUEST_ID))
                .thenReturn(Optional.of(snapshot), Optional.empty());
        when(requestRepository.enableBatchwiseInfoIfOpenOrActive(DUMMY_REQUEST_ID))
                .thenReturn(false);

        assertThrows(IcmsNotFoundException.class,
                () -> tryClaim(firstService, "batch-1", 2, "zone-a"));

        assertThat(claimedBatches).isEmpty();
        verify(messageRepository, never()).update(any());
        verify(requestRepository, never()).update(any());
        assertNoRequestLifecycleEvents();
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void initialStatusRepairLosingToPendingFulfillment_enablesMissingBatchFlag(boolean duplicate) {
        var snapshot = requestEntity(PENDING_EVALUATION, false);
        var advanced = requestEntity(PENDING_FULFILLMENT, false);
        advanced.setCheckBatchwiseInfo(null);
        advanced.setStatusMessage("Concurrent acknowledgment");
        Instant originalStatusTime = Instant.parse("2026-11-01T00:00:00Z");
        advanced.setStatusUpdateTime(originalStatusTime);
        prepareRequestAdvancementDuringAcknowledgment(snapshot, advanced, duplicate);
        when(requestRepository.enableBatchwiseInfoIfOpenOrActive(DUMMY_REQUEST_ID))
                .thenReturn(true);

        assertThat(tryClaim(firstService, "batch-1", 2, "zone-a")).isEqualTo(1);

        assertThat(advanced.getCheckBatchwiseInfo()).isTrue();
        assertThat(advanced.getState()).isEqualTo(SpotInstanceRequestState.OPEN);
        assertThat(advanced.getStatusCode()).isEqualTo(PENDING_FULFILLMENT.toString());
        assertThat(advanced.getStatusMessage()).isEqualTo("Concurrent acknowledgment");
        assertThat(advanced.getStatusUpdateTime()).isEqualTo(originalStatusTime);
        assertThat(snapshot.getStatusCode()).isEqualTo(PENDING_EVALUATION.toString());
        assertThat(snapshot.getCheckBatchwiseInfo()).isFalse();
        var order = inOrder(requestRepository);
        order.verify(requestRepository).updateStatusIfPendingEvaluation(any());
        order.verify(requestRepository).enableBatchwiseInfoIfOpenOrActive(DUMMY_REQUEST_ID);
        verify(requestRepository, never()).update(any());
        assertNoRequestLifecycleEvents();
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void activeFulfilledAcknowledgment_enablesBatchFlagWithoutChangingStatus(boolean duplicate) {
        var request = requestEntity(SpotRequestStatusCode.FULFILLED, false);
        request.setState(SpotInstanceRequestState.ACTIVE);
        request.setStatusMessage("Completed request");
        Instant originalStatusTime = Instant.parse("2026-11-01T00:00:00Z");
        request.setStatusUpdateTime(originalStatusTime);
        when(requestRepository.findRequestById(DUMMY_REQUEST_ID)).thenReturn(Optional.of(request));
        when(requestRepository.enableBatchwiseInfoIfOpenOrActive(DUMMY_REQUEST_ID))
                .thenReturn(true);
        var winner = terminalBatch(PENDING_FULFILLMENT);
        if (duplicate) {
            claimedBatches.put("batch-1", winner);
        }
        when(messageRepository.findByRequestId(DUMMY_REQUEST_ID))
                .thenReturn(duplicate ? List.of(winner) : List.of());

        assertThat(tryClaim(firstService, "batch-1", 2, "zone-a")).isEqualTo(1);

        assertThat(request.getCheckBatchwiseInfo()).isTrue();
        assertThat(request.getState()).isEqualTo(SpotInstanceRequestState.ACTIVE);
        assertThat(request.getStatusCode()).isEqualTo(SpotRequestStatusCode.FULFILLED.toString());
        assertThat(request.getStatusMessage()).isEqualTo("Completed request");
        assertThat(request.getStatusUpdateTime()).isEqualTo(originalStatusTime);
        verify(requestRepository).enableBatchwiseInfoIfOpenOrActive(DUMMY_REQUEST_ID);
        verify(requestRepository, never()).updateStatusIfPendingEvaluation(any());
        verify(requestRepository, never()).update(any());
        assertNoRequestLifecycleEvents();
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void acknowledgmentRacingWithTermination_doesNotReopenRequest(boolean duplicate) {
        var snapshot = requestEntity(PENDING_EVALUATION, false);
        var closed = requestEntity(SpotRequestStatusCode.FULFILLED, true);
        closed.setState(SpotInstanceRequestState.CLOSED);
        prepareRequestAdvancementDuringAcknowledgment(snapshot, closed, duplicate);

        assertThat(tryClaim(firstService, "batch-1", 2, "zone-a")).isZero();

        assertThat(closed.getState()).isEqualTo(SpotInstanceRequestState.CLOSED);
        assertThat(closed.getStatusCode()).isEqualTo(SpotRequestStatusCode.FULFILLED.toString());
        assertSkippedRequestRepair(snapshot);
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void acknowledgmentRacingWithFulfillment_preservesAdvancedRequest(boolean duplicate) {
        var snapshot = requestEntity(PENDING_EVALUATION, false);
        var fulfilled = requestEntity(SpotRequestStatusCode.FULFILLED, true);
        fulfilled.setState(SpotInstanceRequestState.ACTIVE);
        prepareRequestAdvancementDuringAcknowledgment(snapshot, fulfilled, duplicate);

        assertThat(tryClaim(firstService, "batch-1", 2, "zone-a")).isEqualTo(1);

        assertThat(fulfilled.getState()).isEqualTo(SpotInstanceRequestState.ACTIVE);
        assertThat(fulfilled.getStatusCode()).isEqualTo(SpotRequestStatusCode.FULFILLED.toString());
        assertSkippedRequestRepair(snapshot);
    }

    @ParameterizedTest
    @EnumSource(value = SpotRequestStatusCode.class,
            names = {"PENDING_FULFILLMENT", "CANNOT_FULFILL", "SCHEDULE_EXPIRED"})
    void delayedDuplicateAcknowledgment_preservesFulfilledRequestStatus(
            SpotRequestStatusCode batchStatus) {
        var request = requestEntity(SpotRequestStatusCode.FULFILLED, true);
        request.setState(SpotInstanceRequestState.ACTIVE);
        when(requestRepository.findRequestById(DUMMY_REQUEST_ID)).thenReturn(Optional.of(request));
        var winner = terminalBatch(batchStatus);
        claimedBatches.put("batch-1", winner);
        when(messageRepository.findByRequestId(DUMMY_REQUEST_ID)).thenReturn(List.of(winner));

        assertThat(tryClaim(firstService, "batch-1", 2, "zone-a")).isEqualTo(1);

        assertThat(request.getStatusCode()).isEqualTo(SpotRequestStatusCode.FULFILLED.toString());
        assertThat(request.getState()).isEqualTo(SpotInstanceRequestState.ACTIVE);
        verify(requestRepository, never()).update(any());
    }

    @Test
    void concurrentRetriesWithDifferentCounts_preserveLegacySameZoneAcceptance() throws Exception {
        assertThat(claimConcurrently("batch-1", 2, 3, "zone-a", "zone-a")).isEqualTo(2);

        assertThat(claimedBatches).hasSize(1);
        assertThat(claimedBatches.get("batch-1").getAcknowledgedInstances()).isIn(2, 3);
        verify(messageRepository, times(2)).update(any());
    }

    @Test
    void repeatedAcknowledgmentWithDifferentCount_preservesOriginalClaim() {
        var winner = SqsMessageEntity.builder()
                .key(new SqsMessageKey(DUMMY_REQUEST_ID, "batch-1"))
                .acknowledgedInstances(2)
                .zone("zone-a")
                .status(PENDING_FULFILLMENT)
                .build();
        claimedBatches.put("batch-1", winner);
        when(messageRepository.findByRequestId(DUMMY_REQUEST_ID)).thenReturn(List.of(winner));

        assertThat(tryClaim(firstService, "batch-1", 3, "zone-a")).isEqualTo(1);

        assertThat(winner.getAcknowledgedInstances()).isEqualTo(2);
        verify(messageRepository, never()).update(any());
    }

    @ParameterizedTest
    @EnumSource(value = SpotRequestStatusCode.class,
            names = {"CANNOT_FULFILL", "SCHEDULE_EXPIRED"})
    void terminalLogicalBatch_preservesLegacyCountsOnlyForWinningZone(
            SpotRequestStatusCode status) {
        var failed = terminalBatch(status);
        claimedBatches.put("batch-1", failed);
        when(messageRepository.findByRequestId(DUMMY_REQUEST_ID)).thenReturn(List.of(failed));

        assertThat(tryClaim(firstService, "batch-1", 2, "zone-a")).isEqualTo(1);
        assertThat(tryClaim(firstService, "batch-1", 2, "zone-a")).isEqualTo(1);
        assertThat(tryClaim(secondService, "batch-1", 2, "zone-b")).isZero();
        assertThat(tryClaim(firstService, "batch-1", 3, "zone-a")).isEqualTo(1);

        assertThat(claimedBatches.get("batch-1")).isEqualTo(failed);
        assertThat(failed.getStatus()).isEqualTo(status);
        verify(messageRepository, never()).update(any());
    }

    @ParameterizedTest
    @EnumSource(value = SpotRequestStatusCode.class,
            names = {"CANNOT_FULFILL", "SCHEDULE_EXPIRED"})
    void failedCreationCallback_allowsWinningZoneToRetryTheSameQueuedBatch(
            SpotRequestStatusCode failureStatus) {
        when(messageRepository.findByRequestId(DUMMY_REQUEST_ID))
                .thenAnswer(invocation -> List.copyOf(claimedBatches.values()));

        assertThat(tryClaim(firstService, "batch-1", 2, "zone-a")).isEqualTo(1);
        firstService.updateInstanceRequestStatus("zone-a", DUMMY_REQUEST_ID,
                new SpotInstanceRequestStatusUpdateRequest(failureStatus,
                        "batch-1", 2, new InstancePlacement("zone-a"), null, CapacityType.SPOT),
                new HashMap<>());

        // Grapes leaves a failed creation message queued and retries its original batch ID.
        assertThat(tryClaim(firstService, "batch-1", 2, "zone-a")).isEqualTo(1);
        assertThat(tryClaim(secondService, "batch-1", 2, "zone-b")).isZero();

        assertThat(claimedBatches).containsOnlyKeys("batch-1");
        assertThat(claimedBatches.get("batch-1").getZone()).isEqualTo("zone-a");
        assertThat(claimedBatches.get("batch-1").getAcknowledgedInstances()).isEqualTo(2);
        verify(messageRepository, times(2)).update(any());
        verify(messageRepository).update(argThat(entity -> entity.getStatus() == failureStatus));
    }

    @ParameterizedTest
    @EnumSource(value = CapacityType.class, names = {"RESERVED", "RESERVED_BACKUP"})
    void failedReservationCreation_canRetryWithRefreshedQuotaWithoutChangingClaim(
            CapacityType capacityType) {
        var reservationId = UUID.randomUUID();
        var reservation = ReservationEntity.builder()
                .reservationId(reservationId)
                .ncaId(DUMMY_NON_BYOC_NCA_ID)
                .clusterId("zone-a")
                .gpuType("L40S")
                .reservedGpuCount(2)
                .availableGpuCount(2.0)
                .build();
        when(reservationValidation.validateAndGetReservationEntity(reservationId))
                .thenReturn(Optional.of(reservation));
        when(messageRepository.findByRequestId(DUMMY_REQUEST_ID))
                .thenAnswer(invocation -> List.copyOf(claimedBatches.values()));
        var pending = new SpotInstanceRequestStatusUpdateRequest(PENDING_FULFILLMENT,
                "batch-1", 2, new InstancePlacement("zone-a"), reservationId, capacityType);

        firstService.updateInstanceRequestStatus("zone-a", DUMMY_REQUEST_ID,
                pending, new HashMap<>());
        firstService.updateInstanceRequestStatus("zone-a", DUMMY_REQUEST_ID,
                new SpotInstanceRequestStatusUpdateRequest(SpotRequestStatusCode.CANNOT_FULFILL,
                        "batch-1", 2, new InstancePlacement("zone-a"), reservationId, capacityType),
                new HashMap<>());

        // Grapes recomputes the servable count from current quota when retrying this message.
        pending.setInstanceCount(1);
        firstService.updateInstanceRequestStatus("zone-a", DUMMY_REQUEST_ID,
                pending, new HashMap<>());
        firstService.updateInstanceRequestStatus("zone-a", DUMMY_REQUEST_ID,
                pending, new HashMap<>());
        assertThrows(PreConditionFailedException.class, () -> secondService
                .updateInstanceRequestStatus("zone-b", DUMMY_REQUEST_ID,
                        new SpotInstanceRequestStatusUpdateRequest(PENDING_FULFILLMENT,
                                "batch-1", 1, new InstancePlacement("zone-b"), reservationId,
                                capacityType), new HashMap<>()));

        var claim = claimedBatches.get("batch-1");
        assertThat(claimedBatches).containsOnlyKeys("batch-1");
        assertThat(claim.getZone()).isEqualTo("zone-a");
        assertThat(claim.getAcknowledgedInstances()).isEqualTo(2);
        assertThat(claim.getReservationId()).isEqualTo(reservationId);
        assertThat(claim.getCapacityType()).isEqualTo(capacityType);
        verify(messageRepository, times(2)).update(any());
        verify(messageRepository).update(argThat(
                entity -> entity.getStatus() == SpotRequestStatusCode.CANNOT_FULFILL));
    }

    @ParameterizedTest
    @EnumSource(value = SpotRequestStatusCode.class,
            names = {"CANNOT_FULFILL", "SCHEDULE_EXPIRED"})
    void terminalUpdateFromLosingZone_doesNotReleaseWinningClaim(SpotRequestStatusCode status) {
        var winner = SqsMessageEntity.builder()
                .key(new SqsMessageKey(DUMMY_REQUEST_ID, "batch-1"))
                .acknowledgedInstances(2)
                .zone("zone-a")
                .status(PENDING_FULFILLMENT)
                .build();
        claimedBatches.put("batch-1", winner);
        var losingUpdate = new SpotInstanceRequestStatusUpdateRequest(status,
                "batch-1", 2, new InstancePlacement("zone-b"), null, CapacityType.SPOT);

        assertThrows(PreConditionFailedException.class, () -> firstService
                .updateInstanceRequestStatus("zone-b", DUMMY_REQUEST_ID,
                        losingUpdate, new HashMap<>()));

        assertThat(winner.getStatus()).isEqualTo(PENDING_FULFILLMENT);
        assertThat(winner.getZone()).isEqualTo("zone-a");
        assertThat(winner.getAcknowledgedInstances()).isEqualTo(2);
        verify(messageRepository, never()).update(any());
    }

    private int claimConcurrently(String batchId, int count, String firstZone, String secondZone)
            throws Exception {
        return claimConcurrently(batchId, count, firstZone, batchId, count, secondZone);
    }

    private int claimConcurrently(String batchId, int firstCount, int secondCount,
            String firstZone, String secondZone) throws Exception {
        return claimConcurrently(batchId, firstCount, firstZone,
                batchId, secondCount, secondZone);
    }

    private int claimConcurrently(String firstBatchId, int firstCount, String firstZone,
            String secondBatchId, int secondCount, String secondZone) throws Exception {
        var reads = new CyclicBarrier(2);
        doAnswer(invocation -> {
            reads.await(5, TimeUnit.SECONDS);
            return List.of();
        }).when(messageRepository).findByRequestId(DUMMY_REQUEST_ID);
        try (var executor = Executors.newFixedThreadPool(2)) {
            var first = executor.submit(() ->
                    tryClaim(firstService, firstBatchId, firstCount, firstZone));
            var second = executor.submit(() ->
                    tryClaim(secondService, secondBatchId, secondCount, secondZone));
            return first.get(10, TimeUnit.SECONDS) + second.get(10, TimeUnit.SECONDS);
        }
    }

    private int tryClaim(InternalInstanceService service, String batchId, int count, String zone) {
        var update = new SpotInstanceRequestStatusUpdateRequest(PENDING_FULFILLMENT,
                batchId, count, new InstancePlacement(zone), null, CapacityType.SPOT);
        try {
            service.updateInstanceRequestStatus(zone, DUMMY_REQUEST_ID, update, new HashMap<>());
            return 1;
        } catch (PreConditionFailedException expected) {
            return 0;
        }
    }

    private void prepareRequestAdvancementDuringAcknowledgment(
            InstanceRequestV2Entity snapshot, InstanceRequestV2Entity advanced,
            boolean duplicate) {
        when(requestRepository.findRequestById(DUMMY_REQUEST_ID))
                .thenReturn(Optional.of(snapshot), Optional.of(advanced));
        // The repository's refreshed parent check observes the request's advancement.
        when(requestRepository.updateStatusIfPendingEvaluation(any())).thenReturn(false);
        var winner = terminalBatch(PENDING_FULFILLMENT);
        if (duplicate) {
            claimedBatches.put("batch-1", winner);
        }
        when(messageRepository.findByRequestId(DUMMY_REQUEST_ID))
                .thenReturn(duplicate ? List.of(winner) : List.of());
    }

    private void assertSkippedRequestRepair(InstanceRequestV2Entity snapshot) {
        verify(requestRepository, times(2)).findRequestById(DUMMY_REQUEST_ID);
        verify(requestRepository).updateStatusIfPendingEvaluation(argThat(desired ->
                desired != snapshot
                        && PENDING_FULFILLMENT.toString().equals(desired.getStatusCode())
                        && Boolean.TRUE.equals(desired.getCheckBatchwiseInfo())));
        verify(requestRepository, never()).update(any());
        assertThat(snapshot.getStatusCode()).isEqualTo(PENDING_EVALUATION.toString());
        assertThat(snapshot.getCheckBatchwiseInfo()).isFalse();
        verify(auditService, never()).sendAuditEventForInstanceRequest(any(), any(), any());
        verify(telemetryEventClient, never()).triggerEvent(argThat(metrics -> metrics.stream()
                .anyMatch(metric -> Events.STARTED_PROCESSING_INSTANCE_REQUEST.toString()
                        .equals(metric.getEventName()))));
    }

    private void assertNoRequestLifecycleEvents() {
        verify(auditService, never()).sendAuditEventForInstanceRequest(any(), any(), any());
        verify(telemetryEventClient, never()).triggerEvent(argThat(metrics -> metrics.stream()
                .anyMatch(metric -> Events.STARTED_PROCESSING_INSTANCE_REQUEST.toString()
                        .equals(metric.getEventName()))));
    }

    private InternalInstanceService newService(IcmsConfigurationProperties configuration,
            InternalInstanceServiceHelper placementHelper, InstanceServiceHelper instanceHelper) {
        return new InternalInstanceService(requestRepository, telemetryEventClient,
                auditService, configuration, mock(InstanceUpdateService.class),
                mock(ByocService.class), messageRepository, placementHelper, instanceHelper,
                reservationValidation,
                ComputePlatformTestFixtures.nonByocComputePlatformService());
    }

    private InstanceRequestV2Entity requestEntity(SpotRequestStatusCode status, boolean trackBatches) {
        return InstanceRequestV2Entity.builder()
                .requestId(DUMMY_REQUEST_ID)
                .request("{}")
                .createTimeuuid(TimeUtils.getUuidFromTimeStamp(Instant.now()))
                .state(SpotInstanceRequestState.OPEN)
                .statusCode(status.toString())
                .checkBatchwiseInfo(trackBatches)
                .instanceCount(5)
                .resourceProvider(ResourceProvider.GFN)
                .build();
    }

    private SqsMessageEntity terminalBatch(SpotRequestStatusCode status) {
        return SqsMessageEntity.builder()
                .key(new SqsMessageKey(DUMMY_REQUEST_ID, "batch-1"))
                .acknowledgedInstances(2)
                .zone("zone-a")
                .status(status)
                .creationTime(Instant.now())
                .build();
    }
}
