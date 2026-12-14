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
package com.nvidia.icms.outbound.cassandra.request;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.nvidia.icms.configuration.bean.IcmsConfigurationProperties;
import com.nvidia.icms.errors.IcmsInternalServerException;
import com.nvidia.icms.factory.InstanceRequestEntityFactory;
import com.nvidia.icms.inbound.rest.model.SpotInstanceRequestState;
import com.nvidia.icms.inbound.rest.model.SpotRequestStatusCode;
import com.nvidia.icms.service.telemetry.TelemetryEventClient;
import java.time.Instant;
import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;
import org.mockito.AdditionalAnswers;
import org.mockito.Mockito;
import org.springframework.beans.factory.annotation.Autowired;

class InstanceRequestBatchwiseFlagRepositoryTest extends InstanceRequestTestBase {

    @Autowired
    private InstanceRequestV2Repository repository;

    @Autowired
    private InstanceRequestV2Repo requests;

    @ParameterizedTest
    @CsvSource(value = {
            "OPEN,NULL", "OPEN,false", "OPEN,true",
            "ACTIVE,NULL", "ACTIVE,false", "ACTIVE,true"
    }, nullValues = "NULL")
    void enableBatchwiseInfo_preservesLifecycleFields(
            SpotInstanceRequestState state, Boolean initialFlag) {
        var request = InstanceRequestEntityFactory.createDefaultInstanceRequestV2(
                null, null, null, row -> {
                    row.setState(state);
                    row.setStatusCode(state == SpotInstanceRequestState.OPEN
                            ? SpotRequestStatusCode.PENDING_FULFILLMENT.toString()
                            : SpotRequestStatusCode.FULFILLED.toString());
                    row.setStatusMessage("Existing request status");
                    row.setStatusUpdateTime(Instant.parse("2026-11-01T00:00:00Z"));
                    row.setCheckBatchwiseInfo(initialFlag);
                    row.setInstanceCount(7);
                });
        repository.insert(request);
        var expected = requests.findById(request.getRequestId()).orElseThrow();
        expected.setCheckBatchwiseInfo(true);

        assertTrue(repository.enableBatchwiseInfoIfOpenOrActive(request.getRequestId()));

        assertInstanceRequestV2EntityEquals(expected,
                requests.findById(request.getRequestId()).orElseThrow());
    }

    @ParameterizedTest
    @EnumSource(value = SpotInstanceRequestState.class,
            names = {"CLOSED", "CANCELED", "FAILED"})
    void enableBatchwiseInfo_doesNotModifyTerminatedRequests(SpotInstanceRequestState state) {
        var request = InstanceRequestEntityFactory.createDefaultInstanceRequestV2(
                null, null, null, row -> {
                    row.setStatusCode(SpotRequestStatusCode.PENDING_FULFILLMENT.toString());
                    row.setCheckBatchwiseInfo(false);
                });
        repository.insert(request);
        // The parent is already terminated when the flag update validates its current state.
        request.setState(state);
        request.setStatusCode(SpotRequestStatusCode.REQUEST_TERMINATED_BY_USER.toString());
        repository.update(request);
        var before = requests.findById(request.getRequestId()).orElseThrow();

        assertFalse(repository.enableBatchwiseInfoIfOpenOrActive(request.getRequestId()));

        assertInstanceRequestV2EntityEquals(before,
                requests.findById(request.getRequestId()).orElseThrow());
    }

    @Test
    void enableBatchwiseInfo_skipsMissingRequests() {
        String requestId = UUID.randomUUID().toString();

        assertFalse(repository.enableBatchwiseInfoIfOpenOrActive(requestId));

        assertTrue(requests.findById(requestId).isEmpty());
    }

    @ParameterizedTest
    @EnumSource(value = SpotInstanceRequestState.class,
            names = {"CLOSED", "CANCELED", "FAILED"})
    void enableBatchwiseInfoAfterTermination_preservesLifecycleFields(
            SpotInstanceRequestState terminalState) {
        var request = InstanceRequestEntityFactory.createDefaultInstanceRequestV2(
                null, null, null, row -> {
                    row.setState(SpotInstanceRequestState.OPEN);
                    row.setStatusCode(SpotRequestStatusCode.PENDING_FULFILLMENT.toString());
                    row.setCheckBatchwiseInfo(false);
                });
        repository.insert(request);
        var observedRequests = Mockito.mock(InstanceRequestV2Repo.class,
                AdditionalAnswers.delegatesTo(requests));
        var observedRepository = new InstanceRequestV2Repository(observedRequests,
                Mockito.mock(InstanceRequestV2ByDayRepo.class),
                Mockito.mock(TelemetryEventClient.class),
                Mockito.mock(IcmsConfigurationProperties.class));
        Mockito.doAnswer(invocation -> {
            request.setState(terminalState);
            request.setStatusCode(SpotRequestStatusCode.REQUEST_TERMINATED_BY_USER.toString());
            request.setStatusMessage("Request terminated during acknowledgment");
            request.setStatusUpdateTime(Instant.parse("2026-11-02T00:00:00Z"));
            request.setInstanceCount(9);
            repository.update(request);
            return invocation.getMethod().invoke(requests, invocation.getArguments());
        }).when(observedRequests).enableBatchwiseInfo(request.getRequestId());

        assertFalse(observedRepository.enableBatchwiseInfoIfOpenOrActive(request.getRequestId()));

        var stored = requests.findById(request.getRequestId()).orElseThrow();
        assertEquals(terminalState, stored.getState());
        assertEquals(SpotRequestStatusCode.REQUEST_TERMINATED_BY_USER.toString(),
                stored.getStatusCode());
        assertEquals("Request terminated during acknowledgment", stored.getStatusMessage());
        assertEquals(Instant.parse("2026-11-02T00:00:00Z"), stored.getStatusUpdateTime());
        assertEquals(9, stored.getInstanceCount());
        // The marker may change during this accepted legacy race; lifecycle fields may not.
        assertEquals(true, stored.getCheckBatchwiseInfo());
        Mockito.verify(observedRequests).enableBatchwiseInfo(request.getRequestId());
        Mockito.verify(observedRequests, Mockito.never()).update(Mockito.any());
    }

    @Test
    void enableBatchwiseInfo_propagatesOrdinaryWriteFailure() {
        var request = InstanceRequestEntityFactory.createDefaultInstanceRequestV2(
                null, null, null, row -> {
                    row.setState(SpotInstanceRequestState.OPEN);
                    row.setStatusCode(SpotRequestStatusCode.PENDING_FULFILLMENT.toString());
                    row.setCheckBatchwiseInfo(false);
                });
        repository.insert(request);
        var before = requests.findById(request.getRequestId()).orElseThrow();
        var observedRequests = Mockito.mock(InstanceRequestV2Repo.class,
                AdditionalAnswers.delegatesTo(requests));
        var observedRepository = new InstanceRequestV2Repository(observedRequests,
                Mockito.mock(InstanceRequestV2ByDayRepo.class),
                Mockito.mock(TelemetryEventClient.class),
                Mockito.mock(IcmsConfigurationProperties.class));
        var cause = new IllegalStateException("Batch accounting update unavailable");
        Mockito.doThrow(cause).when(observedRequests).enableBatchwiseInfo(request.getRequestId());

        var failure = assertThrows(IcmsInternalServerException.class,
                () -> observedRepository.enableBatchwiseInfoIfOpenOrActive(request.getRequestId()));

        assertEquals(cause, failure.getCause());
        assertEquals(500, failure.getStatusCode().value());
        assertInstanceRequestV2EntityEquals(before,
                requests.findById(request.getRequestId()).orElseThrow());
    }
}
