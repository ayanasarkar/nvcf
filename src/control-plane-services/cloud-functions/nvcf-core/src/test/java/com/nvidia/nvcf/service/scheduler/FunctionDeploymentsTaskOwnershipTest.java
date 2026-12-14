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
package com.nvidia.nvcf.service.scheduler;

import static com.nvidia.nvcf.persistence.function.entity.FunctionStatus.ACTIVE;
import static com.nvidia.nvcf.persistence.function.entity.FunctionStatus.ERROR;
import static com.nvidia.nvcf.persistence.function.entity.FunctionStatus.INACTIVE;
import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.nvidia.nvcf.configuration.scheduler.FunctionDeploymentsTaskProperties;
import com.nvidia.nvcf.persistence.function.FunctionsDeploymentRepository;
import com.nvidia.nvcf.persistence.function.entity.FunctionDeploymentEntity;
import com.nvidia.nvcf.persistence.function.entity.FunctionDeploymentKey;
import com.nvidia.nvcf.persistence.function.entity.FunctionEntity;
import com.nvidia.nvcf.service.function.FunctionDeploymentContext;
import com.nvidia.nvcf.service.function.FunctionDeploymentLookupService;
import com.nvidia.nvcf.service.function.FunctionDeploymentReconciliationService;
import com.nvidia.nvcf.service.function.FunctionDeploymentService;
import com.nvidia.nvcf.service.function.FunctionLookupService;
import com.nvidia.nvcf.service.function.GracefulDeploymentCleanupService;
import io.micrometer.tracing.Span;
import io.micrometer.tracing.Tracer;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.ArgumentCaptor;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.test.util.ReflectionTestUtils;

@ExtendWith(MockitoExtension.class)
class FunctionDeploymentsTaskOwnershipTest {

    private static final List<String> REGIONS =
            List.of("us-east-1", "us-west-2", "eu-west-1");
    private static final UUID DEPLOYMENT_ID =
            UUID.fromString("10000000-0000-0000-0000-000000000000");
    private static final UUID FUNCTION_ID =
            UUID.fromString("20000000-0000-0000-0000-000000000000");

    @Mock
    private FunctionLookupService functionLookupService;

    @Mock
    private GracefulDeploymentCleanupService gracefulDeploymentCleanupService;

    @Mock
    private FunctionDeploymentReconciliationService functionDeploymentReconciliationService;

    @Mock
    private FunctionDeploymentLookupService functionDeploymentLookupService;

    @Mock
    private Tracer tracer;

    @Mock
    private FunctionDeploymentService functionDeploymentService;

    @Mock
    private FunctionsDeploymentRepository deploymentRepository;

    private final List<FunctionDeploymentsTask> tasks = new ArrayList<>();

    @AfterEach
    void closeTasks() {
        tasks.forEach(FunctionDeploymentsTask::close);
    }

    @Test
    void shouldAssignDeploymentsUsingUuidHash() {
        var expectedOwners = Map.of(
                UUID.fromString("00000000-0000-0000-0000-000000000000"), "us-east-1",
                UUID.fromString("00000000-0000-0000-0000-000000000001"), "us-west-2",
                UUID.fromString("00000000-0000-0000-0000-000000000002"), "eu-west-1",
                UUID.fromString("00000000-0000-0000-0000-0000e0000000"), "us-west-2");
        var regionalTasks = REGIONS.stream()
                .map(region -> Map.entry(region, task(region)))
                .toList();

        expectedOwners.forEach((functionVersionId, expectedOwner) -> {
            var deployment = deployment(functionVersionId);

            assertThat(regionalTasks.stream()
                               .filter(entry -> entry.getValue().owns(deployment))
                               .map(Map.Entry::getKey))
                    .containsExactly(expectedOwner);
        });
    }

    @Test
    void shouldPassCurrentRegionToReconciliation() {
        var currentRegion = "us-west-2";
        var function = mock(FunctionEntity.class);
        var deployment = deployment(UUID.randomUUID());
        deployment.setShardId(42);
        var deploymentContext = new FunctionDeploymentContext(deployment, List.of());
        var span = mock(Span.class);
        when(function.getFunctionStatus()).thenReturn(ACTIVE);

        task(currentRegion).handleFunctionDeployment(function, deploymentContext, span);

        verify(functionDeploymentReconciliationService)
                .reconcile(function, deploymentContext, currentRegion);
        verify(deploymentRepository, never()).save(any(FunctionDeploymentEntity.class));
    }

    @Test
    void shouldPopulateMissingShardBeforeReconciliation() {
        var deployment = deployment(UUID.randomUUID());
        var context = new FunctionDeploymentContext(deployment, List.of());
        var function = mock(FunctionEntity.class);
        var span = mock(Span.class);
        var versionId = deployment.getKey().getFunctionVersionId();
        when(function.getFunctionStatus()).thenReturn(ACTIVE);
        when(deploymentRepository.save(any(FunctionDeploymentEntity.class)))
                .thenAnswer(invocation -> invocation.getArgument(0));

        var task = task("us-east-1");
        task.handleFunctionDeployment(function, context, span);

        var updated = ArgumentCaptor.forClass(FunctionDeploymentContext.class);
        verify(functionDeploymentReconciliationService)
                .reconcile(eq(function), updated.capture(), eq("us-east-1"));
        assertThat(updated.getValue().deployment().getShardId())
                .isEqualTo(FunctionDeploymentEntity.shardId(versionId));
        assertThat(updated.getValue().deployment()).isNotSameAs(deployment);
        assertThat(deployment.getShardId()).isNull();
        assertThat(updated.getValue().gpuSpecs()).isSameAs(context.gpuSpecs());
        var saved = ArgumentCaptor.forClass(FunctionDeploymentEntity.class);
        verify(deploymentRepository).save(saved.capture());
        assertThat(saved.getValue()).isEqualTo(updated.getValue().deployment());
        assertThat(saved.getValue().getKey()).isEqualTo(deployment.getKey());
        assertThat(saved.getValue().getDeploymentId()).isEqualTo(deployment.getDeploymentId());
        assertThat(saved.getValue().getFunctionId()).isEqualTo(deployment.getFunctionId());
        assertThat(saved.getValue().getNcaId()).isEqualTo(deployment.getNcaId());
    }

    @Test
    void shouldSkipShardPopulationWhenDisabled() {
        var context = new FunctionDeploymentContext(deployment(UUID.randomUUID()), List.of());
        var function = mock(FunctionEntity.class);
        when(function.getFunctionStatus()).thenReturn(ACTIVE);
        var task = task("us-east-1");
        ReflectionTestUtils.setField(task, "deploymentShardBackfillEnabled", false);

        task.handleFunctionDeployment(function, context, mock(Span.class));

        verify(deploymentRepository, never()).save(any(FunctionDeploymentEntity.class));
        verify(functionDeploymentReconciliationService)
                .reconcile(function, context, "us-east-1");
        assertThat(context.deployment().getShardId()).isNull();
    }

    @Test
    void shouldPassUpdatedDeploymentToErroredCleanup() {
        var deployment = deployment(UUID.randomUUID());
        var function = mock(FunctionEntity.class);
        when(function.getFunctionStatus()).thenReturn(ERROR);
        when(deploymentRepository.save(any(FunctionDeploymentEntity.class)))
                .thenAnswer(invocation -> invocation.getArgument(0));

        task("us-east-1").handleFunctionDeployment(
                function, new FunctionDeploymentContext(deployment, List.of()), mock(Span.class));

        var updated = ArgumentCaptor.forClass(FunctionDeploymentEntity.class);
        verify(functionDeploymentService).cleanupErroredDeployment(eq(function), updated.capture());
        assertThat(updated.getValue().getShardId()).isEqualTo(
                FunctionDeploymentEntity.shardId(deployment.getKey().getFunctionVersionId()));
        verify(deploymentRepository).save(updated.getValue());
    }

    @Test
    void shouldPassUpdatedContextToInactiveCleanup() {
        var deployment = deployment(UUID.randomUUID());
        var function = mock(FunctionEntity.class);
        when(function.getFunctionStatus()).thenReturn(INACTIVE);
        when(deploymentRepository.save(any(FunctionDeploymentEntity.class)))
                .thenAnswer(invocation -> invocation.getArgument(0));

        task("us-east-1").handleFunctionDeployment(
                function, new FunctionDeploymentContext(deployment, List.of()), mock(Span.class));

        var updated = ArgumentCaptor.forClass(FunctionDeploymentContext.class);
        verify(gracefulDeploymentCleanupService).cleanup(eq(function), updated.capture());
        assertThat(updated.getValue().deployment().getShardId()).isEqualTo(
                FunctionDeploymentEntity.shardId(deployment.getKey().getFunctionVersionId()));
        verify(deploymentRepository).save(updated.getValue().deployment());
    }

    @Test
    void shouldContinueWithOriginalContextAfterFailedWriteAndRetryNextRun() {
        var deployment = deployment(UUID.randomUUID());
        var context = new FunctionDeploymentContext(deployment, List.of());
        var function = mock(FunctionEntity.class);
        var versionId = deployment.getKey().getFunctionVersionId();
        when(function.getFunctionStatus()).thenReturn(ACTIVE);
        when(deploymentRepository.save(any(FunctionDeploymentEntity.class)))
                .thenThrow(new IllegalStateException("temporary failure"))
                .thenAnswer(invocation -> invocation.getArgument(0));

        var task = task("us-east-1");
        task.handleFunctionDeployment(function, context, mock(Span.class));
        task.handleFunctionDeployment(function, context, mock(Span.class));

        var contexts = ArgumentCaptor.forClass(FunctionDeploymentContext.class);
        verify(functionDeploymentReconciliationService, times(2))
                .reconcile(eq(function), contexts.capture(), eq("us-east-1"));
        assertThat(contexts.getAllValues().get(0)).isSameAs(context);
        assertThat(contexts.getAllValues().get(1).deployment().getShardId())
                .isEqualTo(FunctionDeploymentEntity.shardId(versionId));
        assertThat(deployment.getShardId()).isNull();
        verify(deploymentRepository, times(2)).save(any(FunctionDeploymentEntity.class));
    }

    private FunctionDeploymentsTask task(String currentRegion) {
        var taskProperties = new FunctionDeploymentsTaskProperties();
        taskProperties.setCurrentRegion(currentRegion);
        taskProperties.setRegions(REGIONS);
        taskProperties.setMaxConcurrency(1);
        var task = new FunctionDeploymentsTask(
                functionLookupService,
                gracefulDeploymentCleanupService,
                taskProperties,
                functionDeploymentReconciliationService,
                functionDeploymentLookupService,
                tracer,
                functionDeploymentService,
                deploymentRepository);
        tasks.add(task);
        return task;
    }

    private static FunctionDeploymentEntity deployment(UUID functionVersionId) {
        return FunctionDeploymentEntity.builder()
                .key(FunctionDeploymentKey.builder()
                             .functionVersionId(functionVersionId)
                             .build())
                .deploymentId(DEPLOYMENT_ID)
                .functionId(FUNCTION_ID)
                .ncaId("test-nca")
                .build();
    }
}
