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
package com.nvidia.icms.outbound.cassandra.sqsmessage;


import static com.nvidia.icms.util.TestUtil.DUMMY_MESSAGE_BATCH_ID;
import static com.nvidia.icms.util.TestUtil.DUMMY_REQUEST_ID;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.nvidia.icms.errors.IcmsConflictException;
import com.nvidia.icms.inbound.rest.model.SpotRequestStatusCode;
import com.nvidia.icms.integration.IntegrationTest;
import com.nvidia.icms.outbound.cassandra.sqsmessage.entity.SqsMessageEntity;
import com.nvidia.icms.outbound.cassandra.sqsmessage.entity.SqsMessageKey;
import com.nvidia.icms.outbound.sqs.model.CapacityType;
import java.time.Instant;
import java.util.List;
import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.springframework.beans.factory.annotation.Autowired;

class SqsMessageRepositoryTest extends IntegrationTest {

    @Autowired
    private SqsMessageRepository sqsMessageRepository;

    @Test
    void insert() {
        SqsMessageEntity sqsMessageEntity =
                SqsMessageEntity.builder()
                        .key(SqsMessageKey.builder()
                                     .messageBatchId(DUMMY_MESSAGE_BATCH_ID)
                                     .requestId(DUMMY_REQUEST_ID)
                                     .build())
                        .acknowledgedInstances(2)
                        .build();

        SqsMessageEntity sqsMessageEntity1 =
                SqsMessageEntity.builder()
                        .key(SqsMessageKey.builder()
                                     .messageBatchId(DUMMY_MESSAGE_BATCH_ID + "_1")
                                     .requestId(DUMMY_REQUEST_ID)
                                     .build())
                        .acknowledgedInstances(2)
                        .build();

        sqsMessageRepository.insert(sqsMessageEntity);
        sqsMessageRepository.insert(sqsMessageEntity1);

        // Find by request-id and message-batch-id
        Optional<SqsMessageEntity>
                optionalSqsMessageByRequestAndMessageId =
                sqsMessageRepository.findByRequestIdAndMessageBatchId(DUMMY_REQUEST_ID,
                                                                      DUMMY_MESSAGE_BATCH_ID);

        // Assert
        assertTrue(optionalSqsMessageByRequestAndMessageId.isPresent());
        SqsMessageEntity response1 =
                optionalSqsMessageByRequestAndMessageId.get();
        assertEquals(DUMMY_REQUEST_ID, response1.getKey().getRequestId());
        assertEquals(DUMMY_MESSAGE_BATCH_ID, response1.getKey().getMessageBatchId());
        assertEquals(2, response1.getAcknowledgedInstances());
    }

    @Test
    void findByRequestIdAndMessageBatchId_requestIdNotFound() {

        Optional<SqsMessageEntity> response =
                sqsMessageRepository.findByRequestIdAndMessageBatchId("req1", "messageId1");

        // Assert
        assertFalse(response.isPresent());
    }

    @ParameterizedTest
    @EnumSource(CapacityType.class)
    void update_independentZoneBatches_preservesBothRows(CapacityType capacityType)
            throws Exception {
        var first = SqsMessageEntity.builder()
                .key(new SqsMessageKey(DUMMY_REQUEST_ID, DUMMY_MESSAGE_BATCH_ID))
                .acknowledgedInstances(2)
                .zone("zone-a")
                .status(SpotRequestStatusCode.PENDING_FULFILLMENT)
                .creationTime(Instant.parse("2026-12-13T00:00:00Z"))
                .cloudProvider("GFN")
                .capacityType(capacityType)
                .reservationId(capacityType == CapacityType.SPOT ? null : UUID.randomUUID())
                .build();
        var second = first.toBuilder()
                .key(new SqsMessageKey(DUMMY_REQUEST_ID, DUMMY_MESSAGE_BATCH_ID + "-b"))
                .acknowledgedInstances(3)
                .zone("zone-b")
                .reservationId(capacityType == CapacityType.SPOT ? null : UUID.randomUUID())
                .build();
        var ready = new CountDownLatch(2);
        var start = new CountDownLatch(1);

        try (var executor = Executors.newFixedThreadPool(2)) {
            var firstWrite = executor.submit(() -> updateWhenReady(first, ready, start));
            var secondWrite = executor.submit(() -> updateWhenReady(second, ready, start));
            try {
                assertTrue(ready.await(5, TimeUnit.SECONDS));
            } finally {
                start.countDown();
            }
            firstWrite.get(30, TimeUnit.SECONDS);
            secondWrite.get(30, TimeUnit.SECONDS);
        }

        var batches = sqsMessageRepository.findByRequestId(DUMMY_REQUEST_ID);
        assertEquals(2, batches.size());
        assertEquals(5, batches.stream()
                .mapToInt(SqsMessageEntity::getAcknowledgedInstances).sum());
        for (var expected : List.of(first, second)) {
            var persisted = sqsMessageRepository.findByRequestIdAndMessageBatchId(
                    DUMMY_REQUEST_ID, expected.getKey().getMessageBatchId()).orElseThrow();
            assertEquals(expected, persisted);
        }
    }

    @Test
    void update_existingBatch_preservesLegacyUpsertBehavior() {
        var original = SqsMessageEntity.builder()
                .key(new SqsMessageKey(DUMMY_REQUEST_ID, DUMMY_MESSAGE_BATCH_ID))
                .zone("zone-a")
                .acknowledgedInstances(2)
                .status(SpotRequestStatusCode.PENDING_FULFILLMENT)
                .capacityType(CapacityType.RESERVED)
                .reservationId(UUID.randomUUID())
                .build();
        sqsMessageRepository.update(original);
        var updated = original.toBuilder()
                .status(SpotRequestStatusCode.CANNOT_FULFILL)
                .build();
        sqsMessageRepository.update(updated);

        assertEquals(updated, sqsMessageRepository.findByRequestIdAndMessageBatchId(
                DUMMY_REQUEST_ID, DUMMY_MESSAGE_BATCH_ID).orElseThrow());
        assertEquals(1, sqsMessageRepository.findByRequestId(DUMMY_REQUEST_ID).size());
    }

    private Void updateWhenReady(
            SqsMessageEntity entity, CountDownLatch ready, CountDownLatch start)
            throws InterruptedException {
        ready.countDown();
        assertTrue(start.await(5, TimeUnit.SECONDS));
        sqsMessageRepository.update(entity);
        return null;
    }

    @Test
    void insert_sameRequestAndMessageId_throwsException() {
        SqsMessageEntity sqsMessageEntity =
                SqsMessageEntity.builder()
                        .key(SqsMessageKey.builder()
                                     .messageBatchId(DUMMY_MESSAGE_BATCH_ID)
                                     .requestId(DUMMY_REQUEST_ID)
                                     .build())
                        .acknowledgedInstances(2)
                        .build();

        sqsMessageRepository.insert(sqsMessageEntity);

        // Find by request-id
        Optional<SqsMessageEntity> response =
                sqsMessageRepository.findByRequestIdAndMessageBatchId(DUMMY_REQUEST_ID,
                                                                      DUMMY_MESSAGE_BATCH_ID);

        // Assert
        assertTrue(response.isPresent());
        SqsMessageEntity entity = response.get();
        assertEquals(DUMMY_REQUEST_ID, entity.getKey().getRequestId());
        assertEquals(DUMMY_MESSAGE_BATCH_ID, entity.getKey().getMessageBatchId());
        assertEquals(2, entity.getAcknowledgedInstances());

        IcmsConflictException icmsConflictException =
                Assertions.assertThrows(IcmsConflictException.class, () -> {
                    sqsMessageRepository.insert(sqsMessageEntity);
                });

        assertEquals(
                "MessageBatch with dummy_request_id request-id and dummy_message_batch_id messageBatchId already exists",
                icmsConflictException.getBody().getDetail());
    }

    @Test
    void concurrentInsertsForSameLogicalBatch_persistExactlyOneZoneClaim() throws Exception {
        var first = SqsMessageEntity.builder()
                .key(new SqsMessageKey(DUMMY_REQUEST_ID, DUMMY_MESSAGE_BATCH_ID))
                .acknowledgedInstances(2)
                .zone("zone-a")
                .status(SpotRequestStatusCode.PENDING_FULFILLMENT)
                .build();
        var second = first.toBuilder().zone("zone-b").build();
        var ready = new CountDownLatch(2);
        var start = new CountDownLatch(1);

        try (var executor = Executors.newFixedThreadPool(2)) {
            var firstClaim = executor.submit(() -> insertWhenReady(first, ready, start));
            var secondClaim = executor.submit(() -> insertWhenReady(second, ready, start));
            try {
                assertTrue(ready.await(5, TimeUnit.SECONDS));
            } finally {
                start.countDown();
            }
            int accepted = firstClaim.get(30, TimeUnit.SECONDS)
                    + secondClaim.get(30, TimeUnit.SECONDS);
            assertEquals(1, accepted);
        }

        var claims = sqsMessageRepository.findByRequestId(DUMMY_REQUEST_ID);
        assertEquals(1, claims.size());
        assertTrue(claims.getFirst().getZone().equals("zone-a")
                || claims.getFirst().getZone().equals("zone-b"));
        assertEquals(2, claims.getFirst().getAcknowledgedInstances());
    }

    private int insertWhenReady(SqsMessageEntity entity, CountDownLatch ready, CountDownLatch start)
            throws InterruptedException {
        ready.countDown();
        assertTrue(start.await(5, TimeUnit.SECONDS));
        try {
            sqsMessageRepository.insert(entity);
            return 1;
        } catch (IcmsConflictException expected) {
            return 0;
        }
    }
}
