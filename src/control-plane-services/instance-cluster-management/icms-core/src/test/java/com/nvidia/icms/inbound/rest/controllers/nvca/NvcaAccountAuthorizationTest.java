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
package com.nvidia.icms.inbound.rest.controllers.nvca;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;

import com.nvidia.boot.exceptions.ForbiddenException;
import com.nvidia.boot.exceptions.UnprocessableEntityException;
import com.nvidia.icms.outbound.apikeys.model.ApiKeyValidationResult;
import com.nvidia.icms.service.ClusterManagementService;
import jakarta.servlet.http.HttpServletRequest;
import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.springframework.security.core.Authentication;
import org.springframework.security.oauth2.jwt.Jwt;
import org.springframework.security.oauth2.server.resource.authentication.JwtAuthenticationToken;
import org.springframework.test.util.ReflectionTestUtils;

class NvcaAccountAuthorizationTest {

    private static final String KEY_ACCOUNT = "account-a";
    private static final String OTHER_ACCOUNT = "account-b";
    private static final String CLUSTER_ID = "cluster-id";

    private final NvcaAccountController controller = new NvcaAccountController();
    private final ClusterManagementService service = mock(ClusterManagementService.class);
    private final HttpServletRequest request = mock(HttpServletRequest.class);

    @BeforeEach
    void setUp() {
        ReflectionTestUtils.setField(controller, "clusterManagementService", service);
    }

    @ParameterizedTest
    @MethodSource("accountOperations")
    void apiKeyCannotOperateOnAnotherAccount(AccountOperation operation) {
        var authentication = apiKeyAuthentication(KEY_ACCOUNT);

        assertThrows(ForbiddenException.class,
                () -> operation.run(controller, request, authentication, OTHER_ACCOUNT));
        verifyNoInteractions(service);
    }

    @Test
    void apiKeyCanListClustersForItsAccount() {
        var authentication = apiKeyAuthentication(KEY_ACCOUNT);

        controller.getClusters(request, authentication, KEY_ACCOUNT, null, null, null);

        verify(service).getClusters(KEY_ACCOUNT, null, null);
    }

    @Test
    void jwtAccountManagementBehaviorIsUnchanged() {
        var jwt = new Jwt("token", Instant.now(), Instant.now().plusSeconds(60),
                Map.of("alg", "RS256"), Map.of("sub", "jwt-principal"));
        var authentication = new JwtAuthenticationToken(jwt);

        controller.getClusters(request, authentication, OTHER_ACCOUNT, null, null, null);

        verify(service).getClusters(OTHER_ACCOUNT, null, null);
    }

    @Test
    void unsupportedAuthenticationIsRejected() {
        var authentication = mock(Authentication.class);
        when(authentication.getPrincipal()).thenReturn("unsupported-principal");

        assertThrows(UnprocessableEntityException.class,
                () -> controller.getClusters(request, authentication, KEY_ACCOUNT,
                        null, null, null));
        verifyNoInteractions(service);
    }

    private static Authentication apiKeyAuthentication(String ncaId) {
        var result = ApiKeyValidationResult.builder()
                .allowed(true)
                .ncaId(ncaId)
                .ownerId("owner")
                .policy(ApiKeyValidationResult.Policy.builder()
                        .resources(List.of())
                        .scopes(List.of("cluster-management"))
                        .build())
                .build();
        var authentication = mock(Authentication.class);
        when(authentication.getPrincipal()).thenReturn(result.getOAuth2Principal());
        return authentication;
    }

    private static Stream<AccountOperation> accountOperations() {
        return Stream.<AccountOperation>of(
                (controller, request, authentication, ncaId) ->
                        controller.createCluster(request, authentication, ncaId, null),
                (controller, request, authentication, ncaId) ->
                        controller.getClusterForNcaIdAndClusterId(
                                request, authentication, ncaId, CLUSTER_ID),
                (controller, request, authentication, ncaId) ->
                        controller.getClusterVersion(request, authentication, ncaId),
                (controller, request, authentication, ncaId) ->
                        controller.getClusters(request, authentication, ncaId, null, null, null),
                (controller, request, authentication, ncaId) ->
                        controller.deleteClusterForNcaIdAndClusterId(
                                request, authentication, ncaId, CLUSTER_ID),
                (controller, request, authentication, ncaId) ->
                        controller.updateClusterForNcaIdAndClusterId(
                                request, authentication, ncaId, CLUSTER_ID, null));
    }

    @FunctionalInterface
    private interface AccountOperation {
        void run(NvcaAccountController controller, HttpServletRequest request,
                 Authentication authentication, String ncaId);
    }
}
