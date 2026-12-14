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

import static com.nvidia.nvcf.configuration.notary.NotaryAuthManagerConfiguration.VALIDITY;
import static com.nvidia.nvcf.service.apikeys.ApiKeysService.isApiKeyAuth;
import static com.nvidia.nvcf.service.function.FunctionPredicateUtils.authorizedFunctionMatch;
import static com.nvidia.nvcf.service.function.FunctionPredicateUtils.privateFunctionMatch;
import static java.lang.String.format;

import com.nvidia.boot.exceptions.ForbiddenException;
import com.nvidia.boot.exceptions.NotFoundException;
import com.nvidia.nvcf.configuration.notary.NotaryServiceAuthenticationToken;
import com.nvidia.nvcf.configuration.notary.NotaryServiceAuthenticationToken.AllowedVersions;
import com.nvidia.nvcf.configuration.notary.NotaryServiceAuthenticationToken.WildcardVersions;
import com.nvidia.nvcf.rest.function.invocation.dto.InvocableFunctionDto;
import com.nvidia.nvcf.rest.function.invocation.dto.InvocationTokenRequest;
import com.nvidia.nvcf.rest.function.invocation.dto.InvocationTokenResponse;
import com.nvidia.nvcf.rest.function.invocation.dto.ListInvocableFunctionsResponse;
import com.nvidia.nvcf.rest.function.invocation.dto.MultiFunctionsInvocationTokenRequest;
import com.nvidia.nvcf.rest.function.management.dto.BasicFunctionDto;
import com.nvidia.nvcf.rest.function.management.dto.FunctionStatusEnum;
import com.nvidia.nvcf.rest.function.management.dto.VisibilityEnum;
import com.nvidia.nvcf.service.apikeys.ApiKeyValidationResult.ApiKeyFunctionAccess;
import com.nvidia.nvcf.service.function.FunctionManagementService;
import com.nvidia.nvcf.service.function.invocation.FunctionInvocationValidationService;
import com.nvidia.nvcf.service.token.client.NotaryClient;
import jakarta.annotation.Nullable;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.security.core.Authentication;
import org.springframework.stereotype.Service;

@Slf4j
@Service
@RequiredArgsConstructor
public class FunctionInvocationFacade {

    private static final String MESG_VALIDATED_FUNCTION_ID_ON_RESPONSE_LOOKUP =
            "Function invocation request id '{}': Validated function id '{}' belongs to account '{}'";
    private static final String MESG_INVALID_REQUEST_ID =
            "Function invocation request id '%s': Invalid invocation request id specified";
    private static final String MESG_FUNCTION_NOT_IN_ASSERTION =
            "Function id '%s', version '%s': Not allowed by the invocation token";

    private final NotaryClient notaryClient;
    private final FunctionInvocationValidationService functionInvocationValidationService;
    private final FunctionManagementService functionManagementService;

    /**
     * Lists the function and version ids of the invocable functions for the bearer token: the
     * function versions that the function listing returns for the same bearer token, in ACTIVE
     * or DEGRADING status.
     */
    public ListInvocableFunctionsResponse listInvocableFunctions(
            String ncaId,
            Authentication authentication,
            Set<VisibilityEnum> visibilities) {
        var functions = functionManagementService
                .getFunctions(ncaId,
                              function -> privateFunctionMatch(ncaId, authentication, function),
                              function -> authorizedFunctionMatch(ncaId, authentication, function),
                              visibilities)
                .stream()
                .filter(function -> function.status() == FunctionStatusEnum.ACTIVE
                        || function.status() == FunctionStatusEnum.DEGRADING)
                .map(function -> new InvocableFunctionDto(function.id(), function.versionId()))
                .toList();
        return new ListInvocableFunctionsResponse(functions);
    }

    public InvocationTokenResponse issueFunctionInvocationToken(
            InvocationTokenRequest request,
            String ncaId,
            UUID functionId,
            @Nullable UUID versionId,
            Authentication authentication) {
        validateAccess(functionId, versionId, UUID.randomUUID(), ncaId, authentication);
        var function = BasicFunctionDto.builder()
                .functionId(functionId)
                .functionVersionId(versionId)
                .build();
        return issueToken(ncaId, request.clientId(), List.of(function), authentication);
    }

    public InvocationTokenResponse issueMultiFunctionsInvocationToken(
            MultiFunctionsInvocationTokenRequest invocationTokenRequest,
            String ncaId,
            Authentication authentication) {
        return issueToken(ncaId, invocationTokenRequest.clientId(),
                          invocationTokenRequest.functions(), authentication);
    }

    private InvocationTokenResponse issueToken(
            String ncaId,
            String clientId,
            List<BasicFunctionDto> functions,
            Authentication authentication) {
        var request = MultiFunctionsInvocationTokenRequest.builder()
                .functions(scopeToCaller(ncaId, functions, authentication))
                .clientId(clientId)
                .build();
        var token = notaryClient.issueFunctionInvocationAssertionToken(request, ncaId);
        return new InvocationTokenResponse(token, (int) VALIDITY.toSeconds());
    }

    private List<BasicFunctionDto> scopeToCaller(
            String ncaId,
            List<BasicFunctionDto> functions,
            Authentication authentication) {
        if (authentication instanceof NotaryServiceAuthenticationToken notaryToken) {
            requireInAssertion(functions, notaryToken.getFunctionIdToFunctionVersions());
            return functions;
        }
        return isApiKeyAuth(authentication)
                .map(access -> scopeToApiKey(ncaId, functions, access, authentication))
                .orElse(functions);
    }

    private static void requireInAssertion(
            List<BasicFunctionDto> functions,
            Map<UUID, AllowedVersions> allowedFunctions) {
        for (var function : functions) {
            var allowedVersions = allowedFunctions.get(function.functionId());
            var versionId = function.functionVersionId();
            var allowed = allowedVersions != null && (versionId == null
                    ? allowedVersions instanceof WildcardVersions
                    : allowedVersions.isAllowed(versionId));
            if (!allowed) {
                var mesg = MESG_FUNCTION_NOT_IN_ASSERTION.formatted(function.functionId(),
                                                                    versionId);
                log.error(mesg);
                throw new ForbiddenException(mesg);
            }
        }
    }

    // Functions in the key's resource list are checked in memory; only the rest need a lookup.
    private List<BasicFunctionDto> scopeToApiKey(
            String ncaId,
            List<BasicFunctionDto> functions,
            ApiKeyFunctionAccess access,
            Authentication authentication) {
        if (access.privateFunctionsAllowed() && access.azpFunctionsAllowed()) {
            return functions;
        }
        var scoped = new ArrayList<BasicFunctionDto>();
        for (var function : functions) {
            var functionId = function.functionId();
            var versionId = function.functionVersionId();
            if (access.hasResourcesScopedForFunction(functionId, versionId)) {
                scoped.add(function);
                continue;
            }
            if (versionId != null) {
                functionInvocationValidationService.lookupAndValidateAccess(
                        authentication, ncaId, functionId, versionId);
                scoped.add(function);
                continue;
            }
            var invocable = functionInvocationValidationService.lookupInvocableVersions(
                    ncaId, functionId, authentication);
            var owned = invocable.stream().anyMatch(entity -> ncaId.equals(entity.getNcaId()));
            if (!invocable.isEmpty()
                    && (owned ? access.privateFunctionsAllowed() : access.azpFunctionsAllowed())) {
                scoped.add(function);
                continue;
            }
            var versions = new LinkedHashSet<UUID>();
            var keyVersions = access.allowedVersions().get(functionId);
            if (keyVersions != null) {
                versions.addAll(keyVersions.getAllowedVersions());
            }
            invocable.forEach(entity -> versions.add(entity.getFunctionVersionId()));
            if (versions.isEmpty()) {
                // Throws the not-found or forbidden error for the function.
                functionInvocationValidationService.lookupAndValidateAccess(
                        authentication, ncaId, functionId, null);
            }
            versions.forEach(version -> scoped.add(
                    function.toBuilder().functionVersionId(version).build()));
        }
        return scoped;
    }

    public void validateAccess(
            UUID functionId, @Nullable UUID functionVersionId, UUID requestId, String ncaId,
            Authentication authentication) {
        // check for nca id match before waiting for polling and response handling
        // the wrong account owner should not be able to trigger any response
        // consumption or metrics or know if or when the function invocation completed
        var candidateFunction = functionInvocationValidationService.lookupAndValidateAccess(
                authentication, ncaId, functionId, functionVersionId).getFirst();
        if (candidateFunction == null) {
            var mesg = format(MESG_INVALID_REQUEST_ID, requestId);
            log.error(mesg);
            throw new NotFoundException(mesg);
        }
        log.debug(MESG_VALIDATED_FUNCTION_ID_ON_RESPONSE_LOOKUP, requestId,
                  candidateFunction.targetFunction().getFunctionId(),
                  candidateFunction.targetFunction().getNcaId());
    }
}
