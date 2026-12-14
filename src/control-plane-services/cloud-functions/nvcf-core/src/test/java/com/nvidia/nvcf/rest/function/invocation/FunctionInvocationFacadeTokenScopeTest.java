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

package com.nvidia.nvcf.rest.function.invocation;

import static com.nvidia.nvcf.service.apikeys.ApiKeyValidationResult.FUNCTION_ACCESS_ATTRIBUTE;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.ArgumentMatchers.isNull;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;

import com.nvidia.boot.exceptions.ForbiddenException;
import com.nvidia.boot.exceptions.NotFoundException;
import com.nvidia.nvcf.configuration.notary.NotaryServiceAuthenticationToken;
import com.nvidia.nvcf.persistence.function.entity.ApiBodyFormat;
import com.nvidia.nvcf.persistence.function.entity.FunctionEntity;
import com.nvidia.nvcf.persistence.function.entity.FunctionStatus;
import com.nvidia.nvcf.rest.function.invocation.dto.InvocationTokenRequest;
import com.nvidia.nvcf.rest.function.invocation.dto.MultiFunctionsInvocationTokenRequest;
import com.nvidia.nvcf.rest.function.management.dto.BasicFunctionDto;
import com.nvidia.nvcf.service.apikeys.ApiKeyValidationResult.ApiKeyFunctionAccess;
import com.nvidia.nvcf.service.apikeys.ApiKeyValidationResult.ApiKeyFunctionVersionSpecifier;
import com.nvidia.nvcf.service.function.FunctionManagementService;
import com.nvidia.nvcf.service.function.invocation.FunctionInvocationValidationService;
import com.nvidia.nvcf.service.function.invocation.FunctionInvocationValidationService.FunctionContext;
import com.nvidia.nvcf.service.token.client.NotaryClient;
import com.nvidia.nvcf.service.token.client.NotaryService.InvocationAssertion;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import org.springframework.security.authentication.TestingAuthenticationToken;
import org.springframework.security.core.Authentication;
import org.springframework.security.oauth2.core.DefaultOAuth2AuthenticatedPrincipal;
import org.springframework.security.oauth2.jwt.Jwt;

class FunctionInvocationFacadeTokenScopeTest {

    private static final String NCA_ID = "nca-id";
    private static final UUID FUNCTION_A = UUID.randomUUID();
    private static final UUID FUNCTION_B = UUID.randomUUID();
    private static final UUID VERSION_A1 = UUID.randomUUID();

    private NotaryClient notaryClient;
    private FunctionInvocationValidationService validationService;
    private FunctionInvocationFacade facade;

    @BeforeEach
    void setUp() {
        notaryClient = mock(NotaryClient.class);
        validationService = mock(FunctionInvocationValidationService.class);
        facade = new FunctionInvocationFacade(notaryClient, validationService,
                                              mock(FunctionManagementService.class));
        when(notaryClient.issueFunctionInvocationAssertionToken(any(), eq(NCA_ID)))
                .thenReturn("token");
    }

    @Test
    void nonApiKeyCallerIsSignedAsRequested() {
        var request = request(new BasicFunctionDto(FUNCTION_B, null));

        facade.issueMultiFunctionsInvocationToken(request, NCA_ID,
                                                  new TestingAuthenticationToken("user", null));

        assertThat(signedFunctions()).containsExactly(new BasicFunctionDto(FUNCTION_B, null));
        verifyNoInteractions(validationService);
    }

    @Test
    void accountWideApiKeyIsSignedAsRequested() {
        var request = request(new BasicFunctionDto(FUNCTION_B, null));

        facade.issueMultiFunctionsInvocationToken(request, NCA_ID,
                                                  apiKey(Map.of(), true, true));

        assertThat(signedFunctions()).containsExactly(new BasicFunctionDto(FUNCTION_B, null));
        verifyNoInteractions(validationService);
    }

    @Test
    void functionInKeyScopeIsSignedWithoutLookup() {
        var request = request(new BasicFunctionDto(FUNCTION_A, null));

        facade.issueMultiFunctionsInvocationToken(request, NCA_ID,
                                                  apiKey(Map.of(FUNCTION_A, "*"), false, false));

        assertThat(signedFunctions()).containsExactly(new BasicFunctionDto(FUNCTION_A, null));
        verifyNoInteractions(validationService);
    }

    @Test
    void functionOutsideKeyScopeIsRejected() {
        var request = request(new BasicFunctionDto(FUNCTION_B, null));
        var auth = apiKey(Map.of(FUNCTION_A, "*"), false, false);
        when(validationService.lookupAndValidateAccess(auth, NCA_ID, FUNCTION_B, null))
                .thenThrow(new ForbiddenException("missing resource entry"));

        assertThatThrownBy(() -> facade.issueMultiFunctionsInvocationToken(request, NCA_ID, auth))
                .isInstanceOf(ForbiddenException.class);
        verify(notaryClient, never()).issueFunctionInvocationAssertionToken(any(), any());
    }

    @Test
    void versionScopedKeyIsPinnedToAllowedVersions() {
        var request = request(new BasicFunctionDto(FUNCTION_A, null));
        var auth = apiKey(Map.of(FUNCTION_A, VERSION_A1.toString()), false, false);

        facade.issueMultiFunctionsInvocationToken(request, NCA_ID, auth);

        assertThat(signedFunctions()).containsExactly(new BasicFunctionDto(FUNCTION_A, VERSION_A1));
    }

    @Test
    void versionScopedKeyKeepsItsVersionsWhenLookupReturnsOtherVersions() {
        var request = request(new BasicFunctionDto(FUNCTION_A, null));
        var auth = apiKey(Map.of(FUNCTION_A, VERSION_A1.toString()), false, false);
        var publicVersion = UUID.randomUUID();
        when(validationService.lookupInvocableVersions(NCA_ID, FUNCTION_A, auth))
                .thenReturn(List.of(function(FUNCTION_A, publicVersion, "public-owner")));

        facade.issueMultiFunctionsInvocationToken(request, NCA_ID, auth);

        assertThat(signedFunctions()).containsExactlyInAnyOrder(
                new BasicFunctionDto(FUNCTION_A, VERSION_A1),
                new BasicFunctionDto(FUNCTION_A, publicVersion));
    }

    @Test
    void ownFunctionAllowedByAccountWildcardIsSignedAsRequested() {
        var request = request(new BasicFunctionDto(FUNCTION_B, null));
        var auth = apiKey(Map.of(FUNCTION_A, "*"), true, false);
        var version = UUID.randomUUID();
        when(validationService.lookupInvocableVersions(NCA_ID, FUNCTION_B, auth))
                .thenReturn(List.of(function(FUNCTION_B, version, NCA_ID)));

        facade.issueMultiFunctionsInvocationToken(request, NCA_ID, auth);

        assertThat(signedFunctions()).containsExactly(new BasicFunctionDto(FUNCTION_B, null));
    }

    @Test
    void versionlessRequestOutsideKeyIsPinnedToInvocableVersions() {
        var request = request(new BasicFunctionDto(FUNCTION_B, null));
        var auth = apiKey(Map.of(FUNCTION_A, "*"), false, false);
        var publicVersion = UUID.randomUUID();
        when(validationService.lookupInvocableVersions(NCA_ID, FUNCTION_B, auth))
                .thenReturn(List.of(function(FUNCTION_B, publicVersion, NCA_ID)));

        facade.issueMultiFunctionsInvocationToken(request, NCA_ID, auth);

        assertThat(signedFunctions())
                .containsExactly(new BasicFunctionDto(FUNCTION_B, publicVersion));
    }

    @Test
    void accountWildcardKeyIsPinnedForSharedFunction() {
        var request = request(new BasicFunctionDto(FUNCTION_B, null));
        var auth = apiKey(Map.of(), true, false);
        var publicVersion = UUID.randomUUID();
        when(validationService.lookupInvocableVersions(NCA_ID, FUNCTION_B, auth))
                .thenReturn(List.of(function(FUNCTION_B, publicVersion, "other-nca")));

        facade.issueMultiFunctionsInvocationToken(request, NCA_ID, auth);

        assertThat(signedFunctions())
                .containsExactly(new BasicFunctionDto(FUNCTION_B, publicVersion));
    }

    @Test
    void versionlessRequestIsNotRejectedWhenFirstLookupTierIsNotInvocable() {
        var request = request(new BasicFunctionDto(FUNCTION_A, null));
        var auth = apiKey(Map.of(FUNCTION_A, VERSION_A1.toString()), false, false);
        var inactivePublicVersion = UUID.randomUUID();
        when(validationService.lookupAndValidateAccess(eq(auth), eq(NCA_ID), eq(FUNCTION_A),
                                                       isNull()))
                .thenThrow(new NotFoundException("not found"));
        when(validationService.lookupInvocableVersions(NCA_ID, FUNCTION_A, auth))
                .thenReturn(List.of(function(FUNCTION_A, inactivePublicVersion, "public-owner")));

        facade.issueMultiFunctionsInvocationToken(request, NCA_ID, auth);

        assertThat(signedFunctions()).containsExactlyInAnyOrder(
                new BasicFunctionDto(FUNCTION_A, VERSION_A1),
                new BasicFunctionDto(FUNCTION_A, inactivePublicVersion));
    }

    @Test
    void sharedFunctionAllowedByAuthorizedWildcardIsSignedAsRequested() {
        var request = request(new BasicFunctionDto(FUNCTION_B, null));
        var auth = apiKey(Map.of(), false, true);
        when(validationService.lookupInvocableVersions(NCA_ID, FUNCTION_B, auth))
                .thenReturn(List.of(function(FUNCTION_B, UUID.randomUUID(), "other-nca")));

        facade.issueMultiFunctionsInvocationToken(request, NCA_ID, auth);

        assertThat(signedFunctions()).containsExactly(new BasicFunctionDto(FUNCTION_B, null));
    }

    @Test
    void authorizedWildcardKeyIsPinnedForOwnFunction() {
        var request = request(new BasicFunctionDto(FUNCTION_B, null));
        var auth = apiKey(Map.of(), false, true);
        var publicVersion = UUID.randomUUID();
        when(validationService.lookupInvocableVersions(NCA_ID, FUNCTION_B, auth))
                .thenReturn(List.of(function(FUNCTION_B, publicVersion, NCA_ID)));

        facade.issueMultiFunctionsInvocationToken(request, NCA_ID, auth);

        assertThat(signedFunctions())
                .containsExactly(new BasicFunctionDto(FUNCTION_B, publicVersion));
    }

    @Test
    void assertionTokenCannotIssueTokenForAnotherFunction() {
        var request = request(new BasicFunctionDto(FUNCTION_B, null));

        assertThatThrownBy(() -> facade.issueMultiFunctionsInvocationToken(
                request, NCA_ID, notaryToken(new BasicFunctionDto(FUNCTION_A, null))))
                .isInstanceOf(ForbiddenException.class);
        verify(notaryClient, never()).issueFunctionInvocationAssertionToken(any(), any());
    }

    @Test
    void assertionTokenCannotWidenVersions() {
        var request = request(new BasicFunctionDto(FUNCTION_A, null));

        assertThatThrownBy(() -> facade.issueMultiFunctionsInvocationToken(
                request, NCA_ID, notaryToken(new BasicFunctionDto(FUNCTION_A, VERSION_A1))))
                .isInstanceOf(ForbiddenException.class);
        verify(notaryClient, never()).issueFunctionInvocationAssertionToken(any(), any());
    }

    @Test
    void assertionTokenCanIssueTokenWithinItsFunctions() {
        var request = request(new BasicFunctionDto(FUNCTION_A, VERSION_A1));

        facade.issueMultiFunctionsInvocationToken(
                request, NCA_ID, notaryToken(new BasicFunctionDto(FUNCTION_A, null)));

        assertThat(signedFunctions()).containsExactly(new BasicFunctionDto(FUNCTION_A, VERSION_A1));
    }

    @Test
    void assertionTokenCannotWidenVersionsOnSingleFunctionEndpoint() {
        var auth = notaryToken(new BasicFunctionDto(FUNCTION_A, VERSION_A1));
        when(validationService.lookupAndValidateAccess(eq(auth), eq(NCA_ID), eq(FUNCTION_A),
                                                       isNull()))
                .thenReturn(List.of(context(FUNCTION_A, VERSION_A1)));

        assertThatThrownBy(() -> facade.issueFunctionInvocationToken(
                new InvocationTokenRequest("client"), NCA_ID, FUNCTION_A, null, auth))
                .isInstanceOf(ForbiddenException.class);
        verify(notaryClient, never()).issueFunctionInvocationAssertionToken(any(), any());
    }

    @Test
    void singleFunctionTokenForVersionScopedKeyIsPinnedToAllowedVersions() {
        var auth = apiKey(Map.of(FUNCTION_A, VERSION_A1.toString()), false, false);
        when(validationService.lookupAndValidateAccess(eq(auth), eq(NCA_ID), eq(FUNCTION_A),
                                                       isNull()))
                .thenReturn(List.of(context(FUNCTION_A, VERSION_A1)));

        facade.issueFunctionInvocationToken(new InvocationTokenRequest("client"), NCA_ID,
                                            FUNCTION_A, null, auth);

        assertThat(signedFunctions()).containsExactly(new BasicFunctionDto(FUNCTION_A, VERSION_A1));
    }

    private static NotaryServiceAuthenticationToken notaryToken(BasicFunctionDto... functions) {
        var jwt = Jwt.withTokenValue("token")
                .header("alg", "none")
                .subject("client")
                .build();
        var assertion = new InvocationAssertion(NCA_ID, null, null, List.of(functions), "client");
        return new NotaryServiceAuthenticationToken(jwt, List.of(), assertion);
    }

    private List<BasicFunctionDto> signedFunctions() {
        var captor = ArgumentCaptor.forClass(MultiFunctionsInvocationTokenRequest.class);
        verify(notaryClient).issueFunctionInvocationAssertionToken(captor.capture(), eq(NCA_ID));
        assertThat(captor.getValue().clientId()).isEqualTo("client");
        return captor.getValue().functions();
    }

    private static MultiFunctionsInvocationTokenRequest request(BasicFunctionDto... functions) {
        return MultiFunctionsInvocationTokenRequest.builder()
                .functions(List.of(functions))
                .clientId("client")
                .build();
    }

    private static FunctionContext context(UUID functionId, UUID versionId) {
        return new FunctionContext("subject", NCA_ID, function(functionId, versionId, NCA_ID));
    }

    private static FunctionEntity function(UUID functionId, UUID versionId, String ownerNcaId) {
        return FunctionEntity.builder()
                .functionId(functionId)
                .functionName("function")
                .functionStatus(FunctionStatus.ACTIVE)
                .inferenceUrl("/")
                .apiBodyFormat(ApiBodyFormat.CUSTOM)
                .functionVersionId(versionId)
                .ncaId(ownerNcaId)
                .build();
    }

    private static Authentication apiKey(Map<UUID, String> scopedFunctions,
                                         boolean privateFunctionsAllowed,
                                         boolean azpFunctionsAllowed) {
        var allowedVersions = new HashMap<UUID, ApiKeyFunctionVersionSpecifier>();
        scopedFunctions.forEach((functionId, version) -> {
            var specifier = new ApiKeyFunctionVersionSpecifier();
            specifier.add(version);
            allowedVersions.put(functionId, specifier);
        });
        var access = new ApiKeyFunctionAccess(allowedVersions, privateFunctionsAllowed,
                                              azpFunctionsAllowed);
        var principal = new DefaultOAuth2AuthenticatedPrincipal(
                "owner", Map.of(FUNCTION_ACCESS_ATTRIBUTE, access), List.of());
        return new TestingAuthenticationToken(principal, null);
    }
}
