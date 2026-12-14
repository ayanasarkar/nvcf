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

package com.nvidia.nvcf.service.function;

import static org.assertj.core.api.Assertions.assertThat;

import com.nvidia.nvcf.configuration.notary.NotaryServiceAuthenticationToken;
import com.nvidia.nvcf.persistence.function.entity.ApiBodyFormat;
import com.nvidia.nvcf.persistence.function.entity.FunctionEntity;
import com.nvidia.nvcf.persistence.function.entity.FunctionStatus;
import com.nvidia.nvcf.rest.function.management.dto.BasicFunctionDto;
import com.nvidia.nvcf.service.token.client.NotaryService.InvocationAssertion;
import java.util.List;
import java.util.Set;
import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.springframework.security.oauth2.jwt.Jwt;

class FunctionPredicateUtilsNotaryTokenTest {

    private static final String CALLER_NCA_ID = "caller-nca";
    private static final String OWNER_NCA_ID = "owner-nca";
    private static final UUID FUNCTION_A = UUID.randomUUID();
    private static final UUID SHARED_FUNCTION = UUID.randomUUID();
    private static final UUID SHARED_VERSION_1 = UUID.randomUUID();
    private static final UUID SHARED_VERSION_2 = UUID.randomUUID();

    @Test
    void sharedFunctionInAssertionIsAuthorized() {
        var token = notaryToken(new BasicFunctionDto(SHARED_FUNCTION, null));

        assertThat(FunctionPredicateUtils.authorizedFunctionMatch(
                CALLER_NCA_ID, token, sharedFunction(SHARED_VERSION_1))).isTrue();
    }

    @Test
    void sharedFunctionMissingFromAssertionIsNotAuthorized() {
        var token = notaryToken(new BasicFunctionDto(FUNCTION_A, null));

        assertThat(FunctionPredicateUtils.authorizedFunctionMatch(
                CALLER_NCA_ID, token, sharedFunction(SHARED_VERSION_1))).isFalse();
    }

    @Test
    void sharedFunctionVersionMissingFromAssertionIsNotAuthorized() {
        var token = notaryToken(new BasicFunctionDto(SHARED_FUNCTION, SHARED_VERSION_1));

        assertThat(FunctionPredicateUtils.authorizedFunctionMatch(
                CALLER_NCA_ID, token, sharedFunction(SHARED_VERSION_2))).isFalse();
    }

    @Test
    void functionNotSharedWithCallerIsNotAuthorizedEvenIfInAssertion() {
        var token = notaryToken(new BasicFunctionDto(SHARED_FUNCTION, null));
        var notShared = sharedFunction(SHARED_VERSION_1).toBuilder()
                .functionLevelAuthorizedAccounts(Set.of("someone-else"))
                .build();

        assertThat(FunctionPredicateUtils.authorizedFunctionMatch(
                CALLER_NCA_ID, token, notShared)).isFalse();
    }

    private static FunctionEntity sharedFunction(UUID versionId) {
        return FunctionEntity.builder()
                .functionId(SHARED_FUNCTION)
                .functionName("shared")
                .functionStatus(FunctionStatus.ACTIVE)
                .inferenceUrl("/")
                .apiBodyFormat(ApiBodyFormat.CUSTOM)
                .functionVersionId(versionId)
                .ncaId(OWNER_NCA_ID)
                .functionLevelAuthorizedAccounts(Set.of(CALLER_NCA_ID))
                .build();
    }

    private static NotaryServiceAuthenticationToken notaryToken(BasicFunctionDto... functions) {
        var jwt = Jwt.withTokenValue("token")
                .header("alg", "none")
                .subject("client")
                .build();
        var assertion = new InvocationAssertion(CALLER_NCA_ID, null, null, List.of(functions),
                                                "client");
        return new NotaryServiceAuthenticationToken(jwt, List.of(), assertion);
    }
}
