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

import static com.nvidia.nvcf.IntegrationTestConfiguration.MOCK_OAUTH2_TOKEN_SERVER;
import static com.nvidia.nvcf.configuration.notary.NotaryAuthManagerConfiguration.VALIDITY;
import static com.nvidia.nvcf.service.azp.AuthorizedPartiesService.AUTHORIZED_WILDCARD_ACCOUNT;
import static com.nvidia.nvcf.util.TestConstants.SCOPE_INVOKE_FUNCTION;
import static com.nvidia.nvcf.util.TestConstants.TEST_AUTHORIZED_NCA_ID_1;
import static com.nvidia.nvcf.util.TestConstants.TEST_CLIENT_SUBJECT;
import static com.nvidia.nvcf.util.TestConstants.TEST_CLIENT_SUBJECT_2;
import static com.nvidia.nvcf.util.TestConstants.TEST_FUNCTION_ID;
import static com.nvidia.nvcf.util.TestConstants.TEST_FUNCTION_ID_2;
import static com.nvidia.nvcf.util.TestConstants.TEST_NCA_ID;
import static com.nvidia.nvcf.util.TestConstants.TEST_OWNER_ID;
import static com.nvidia.nvcf.util.TestConstants.TEST_VERSION_ID_1;
import static com.nvidia.nvcf.util.TestConstants.TEST_VERSION_ID_2;
import static com.nvidia.nvcf.util.TestConstants.TEST_VERSION_ID_3;
import static com.nvidia.nvcf.util.TestConstants.TEST_VERSION_ID_4;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.nimbusds.jwt.JWTParser;
import com.nvidia.nvcf.proto.ClientInvokeResponse;
import com.nvidia.nvcf.rest.function.invocation.dto.InvocationTokenRequest;
import com.nvidia.nvcf.rest.function.invocation.dto.InvocationTokenResponse;
import com.nvidia.nvcf.rest.function.invocation.dto.MultiFunctionsInvocationTokenRequest;
import com.nvidia.nvcf.rest.function.management.dto.BasicFunctionDto;
import com.nvidia.nvcf.service.apikeys.ApiKeyValidationResult.Resource;
import com.nvidia.nvcf.service.azp.AuthorizedPartiesService;
import com.nvidia.nvcf.service.token.client.NotaryService.InvocationAssertion;
import com.nvidia.nvcf.util.MockApiKeysServer;
import com.nvidia.nvcf.util.MockNotaryServer;
import com.nvidia.nvcf.util.NotaryTokenUtils;
import io.grpc.Status.Code;
import io.grpc.StatusRuntimeException;
import java.net.URI;
import java.util.Date;
import java.util.List;
import java.util.UUID;
import java.util.stream.Stream;
import lombok.SneakyThrows;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.http.RequestEntity;
import org.springframework.http.ResponseEntity;

class InvocationAssertionTokenControllerTest extends BaseFunctionInvocationTest {

    private static final String API_KEY = "nvapi-stg-some-key";
    private static final UUID OTHER_FUNCTION_ID = UUID.randomUUID();
    private static final UUID OTHER_VERSION_ID = UUID.randomUUID();
    private static final UUID PUBLIC_VERSION_ID = UUID.randomUUID();

    @Autowired
    private AuthorizedPartiesService authPartiesService;

    @Value("${nvcf.notary.base-url}")
    private String notaryBaseUrl;

    @Value("${nvcf.notary.audiences.nvcf}")
    private String nvcfAudience;

    @BeforeAll
    void setupMocks() {
        MockNotaryServer.start(notaryBaseUrl, nvcfAudience, nvcfAudience);
    }

    @AfterAll
    void cleanupMocks() {
        MockNotaryServer.stop();
    }


    Stream<Arguments> multiFunctionsInvocationTokenArgs() {
        return Stream.of(
                // Single function
                Arguments.of(MOCK_OAUTH2_TOKEN_SERVER.getJwt(TEST_CLIENT_SUBJECT,
                                                             List.of(SCOPE_INVOKE_FUNCTION),
                                                             100),
                             MultiFunctionsInvocationTokenRequest.builder()
                                     .functions(List.of(BasicFunctionDto
                                                                        .builder()
                                                                        .functionId(TEST_FUNCTION_ID)
                                                                        .functionVersionId(TEST_VERSION_ID_1)
                                                                        .build()))
                                     .clientId("test_client_id")
                                     .build(),
                             HttpStatus.OK),
                // Multiple functions
                Arguments.of(MOCK_OAUTH2_TOKEN_SERVER.getJwt(TEST_CLIENT_SUBJECT,
                                                             List.of(SCOPE_INVOKE_FUNCTION),
                                                             100),
                             MultiFunctionsInvocationTokenRequest.builder()
                                     .functions(List.of(BasicFunctionDto
                                                                        .builder()
                                                                        .functionId(TEST_FUNCTION_ID)
                                                                        .functionVersionId(TEST_VERSION_ID_1)
                                                                        .build(),
                                                                BasicFunctionDto
                                                                        .builder()
                                                                        .functionId(TEST_FUNCTION_ID_2)
                                                                        .functionVersionId(TEST_VERSION_ID_2)
                                                                        .build())
                                                       )
                                     .clientId("test_client_id")
                                     .build(),
                             HttpStatus.OK),
                // multiple functions with and without version id
                Arguments.of(MOCK_OAUTH2_TOKEN_SERVER.getJwt(TEST_CLIENT_SUBJECT,
                                                             List.of(SCOPE_INVOKE_FUNCTION),
                                                             100),
                             MultiFunctionsInvocationTokenRequest.builder()
                                     .functions(List.of(BasicFunctionDto
                                                                        .builder()
                                                                        .functionId(TEST_FUNCTION_ID)
                                                                        .functionVersionId(TEST_VERSION_ID_1)
                                                                        .build(),
                                                                BasicFunctionDto
                                                                        .builder()
                                                                        .functionVersionId(TEST_FUNCTION_ID_2)
                                                                        .build())
                                                       )
                                     .clientId("test_client_id")
                                     .build(),
                             HttpStatus.OK),
                // No function version id
                Arguments.of(MOCK_OAUTH2_TOKEN_SERVER.getJwt(TEST_CLIENT_SUBJECT,
                                                             List.of(SCOPE_INVOKE_FUNCTION),
                                                             100),
                             MultiFunctionsInvocationTokenRequest.builder()
                                     .functions(List.of(BasicFunctionDto
                                                                        .builder()
                                                                        .functionId(TEST_FUNCTION_ID)
                                                                        .build()))
                                     .clientId("test_client_id")
                                     .build(),
                             HttpStatus.OK),
                // more than 4 functions
                Arguments.of(MOCK_OAUTH2_TOKEN_SERVER.getJwt(TEST_CLIENT_SUBJECT,
                                                             List.of(SCOPE_INVOKE_FUNCTION),
                                                             100),
                             MultiFunctionsInvocationTokenRequest.builder()
                                     .functions(List.of(BasicFunctionDto
                                                                        .builder()
                                                                        .functionId(TEST_FUNCTION_ID)
                                                                        .functionVersionId(TEST_VERSION_ID_1)
                                                                        .build(),
                                                                BasicFunctionDto
                                                                        .builder()
                                                                        .functionId(TEST_FUNCTION_ID)
                                                                        .functionVersionId(TEST_VERSION_ID_2)
                                                                        .build(),
                                                                BasicFunctionDto
                                                                        .builder()
                                                                        .functionId(TEST_FUNCTION_ID)
                                                                        .functionVersionId(TEST_VERSION_ID_3)
                                                                        .build(),
                                                                BasicFunctionDto
                                                                        .builder()
                                                                        .functionId(TEST_FUNCTION_ID)
                                                                        .functionVersionId(TEST_VERSION_ID_4)
                                                                        .build(),
                                                                BasicFunctionDto
                                                                        .builder()
                                                                        .functionId(TEST_FUNCTION_ID_2)
                                                                        .functionVersionId(TEST_VERSION_ID_2)
                                                                        .build())
                                                       )
                                     .clientId("test_client_id")
                                     .build(),
                             HttpStatus.BAD_REQUEST),
                // No function info
                Arguments.of(MOCK_OAUTH2_TOKEN_SERVER.getJwt(TEST_CLIENT_SUBJECT,
                                                             List.of(SCOPE_INVOKE_FUNCTION),
                                                             100),
                             MultiFunctionsInvocationTokenRequest.builder()
                                     .clientId("test_client_id")
                                     .build(),
                             HttpStatus.BAD_REQUEST),
                // No scope
                Arguments.of(MOCK_OAUTH2_TOKEN_SERVER.getJwt(TEST_CLIENT_SUBJECT,
                                                             List.of(),
                                                             100),
                             MultiFunctionsInvocationTokenRequest.builder()
                                     .functions(List.of(BasicFunctionDto
                                                                        .builder()
                                                                        .functionId(TEST_FUNCTION_ID)
                                                                        .build()))
                                     .clientId("test_client_id")
                                     .build(),
                             HttpStatus.FORBIDDEN),
                // No JWT
                Arguments.of(null,
                             MultiFunctionsInvocationTokenRequest.builder()
                                     .clientId("test_client_id")
                                     .build(),
                             HttpStatus.UNAUTHORIZED),
                // No assertionTokenRequest
                Arguments.of(MOCK_OAUTH2_TOKEN_SERVER.getJwt(TEST_CLIENT_SUBJECT,
                                                             List.of(SCOPE_INVOKE_FUNCTION),
                                                             100),
                             null,
                             HttpStatus.UNSUPPORTED_MEDIA_TYPE),
                // Someone else's auth
                Arguments.of(MOCK_OAUTH2_TOKEN_SERVER.getJwt(TEST_CLIENT_SUBJECT_2,
                                                             List.of(),
                                                             100),
                             MultiFunctionsInvocationTokenRequest.builder()
                                     .functions(List.of(BasicFunctionDto
                                                                        .builder()
                                                                        .functionId(TEST_FUNCTION_ID)
                                                                        .build()))
                                     .clientId("test_client_id")
                                     .build(),
                             HttpStatus.FORBIDDEN)
                        );
    }

    @SneakyThrows
    @ParameterizedTest
    @MethodSource("multiFunctionsInvocationTokenArgs")
    void getMultiFunctionsAssertionToken(String token,
                                         MultiFunctionsInvocationTokenRequest assertionTokenRequest,
                                         HttpStatus expectedStatus) {
        setFunctionActive(TEST_FUNCTION_ID, TEST_VERSION_ID_1);
        var requestEntity = RequestEntity.post("/v2/nvcf/tokens/functions")
                .header("Authorization", "Bearer " + token)
                .body(assertionTokenRequest);
        var responseEntity = testRestTemplate.exchange(requestEntity, InvocationTokenResponse.class);
        assertThat(responseEntity.getStatusCode()).isEqualTo(expectedStatus);
        if (expectedStatus.isError()) {
            return;
        }

        assertThat(responseEntity.getBody()).isNotNull();
        var assertionToken = responseEntity.getBody().accessToken();
        assertThat(assertionToken).isNotNull();
        assertThat(responseEntity.getBody().expiresIn()).isEqualTo(VALIDITY.toSeconds());
        var parsedJwt = JWTParser.parse(assertionToken);
        var claims = parsedJwt.getJWTClaimsSet();
        assertThat(claims.getAudience().getFirst()).isEqualTo(nvcfAudience);
        assertThat(claims.getIssuer()).isEqualTo(notaryBaseUrl);
        var assertions = jsonMapper.convertValue(claims.getClaim("assertion"),
                                                 InvocationAssertion.class);
        assertThat(assertions.ncaId()).isEqualTo(TEST_NCA_ID);
        assertThat(assertions.clientId()).isEqualTo("test_client_id");
        assertThat(assertions.intendedFunctions().size()).isEqualTo(assertionTokenRequest.functions().size());
        var functions = assertions.intendedFunctions();
        var requestFunctions = assertionTokenRequest.functions();
        assertThat(requestFunctions).hasSameSizeAs(functions);
        for (var requestFunction : requestFunctions) {
            assertThat(functions).anySatisfy(f -> {
                assertThat(f.functionId()).isEqualTo(requestFunction.functionId());
                assertThat(f.functionVersionId()).isEqualTo(requestFunction.functionVersionId());
            });
        }
    }

    Stream<Arguments> invocationTokenArgs() {
        return Stream.of(
                // Single function
                Arguments.of(MOCK_OAUTH2_TOKEN_SERVER.getJwt(TEST_CLIENT_SUBJECT,
                                                             List.of(SCOPE_INVOKE_FUNCTION),
                                                             100),
                             InvocationTokenRequest.builder()
                                     .clientId("test_client_id")
                                     .build(),
                             HttpStatus.OK),
                // No scope
                Arguments.of(MOCK_OAUTH2_TOKEN_SERVER.getJwt(TEST_CLIENT_SUBJECT,
                                                             List.of(),
                                                             100),
                             InvocationTokenRequest.builder()
                                     .clientId("test_client_id")
                                     .build(),
                             HttpStatus.FORBIDDEN),
                // No JWT
                Arguments.of(null,
                             InvocationTokenRequest.builder()
                                     .clientId("test_client_id")
                                     .build(),
                             HttpStatus.UNAUTHORIZED),
                // No assertionTokenRequest
                Arguments.of(MOCK_OAUTH2_TOKEN_SERVER.getJwt(TEST_CLIENT_SUBJECT,
                                                             List.of(SCOPE_INVOKE_FUNCTION),
                                                             100),
                             null,
                             HttpStatus.UNSUPPORTED_MEDIA_TYPE),
                // Someone else's auth
                Arguments.of(MOCK_OAUTH2_TOKEN_SERVER.getJwt(TEST_CLIENT_SUBJECT_2,
                                                             List.of(),
                                                             100),
                             InvocationTokenRequest.builder()
                                     .clientId("test_client_id")
                                     .build(),
                             HttpStatus.FORBIDDEN)
                        );
    }

    @SneakyThrows
    @ParameterizedTest
    @MethodSource("invocationTokenArgs")
    void getAssertionToken(String token, InvocationTokenRequest assertionTokenRequest,
                           HttpStatus expectedStatus) {
        setFunctionActive(TEST_FUNCTION_ID, TEST_VERSION_ID_1);
        var requestEntity = RequestEntity.post("/v2/nvcf/tokens/functions/" + TEST_FUNCTION_ID +
                                                       "/versions/" + TEST_VERSION_ID_1)
                .header("Authorization", "Bearer " + token)
                .body(assertionTokenRequest);
        var responseEntity = testRestTemplate.exchange(requestEntity, InvocationTokenResponse.class);
        assertThat(responseEntity.getStatusCode()).isEqualTo(expectedStatus);
        if (expectedStatus.isError()) {
            return;
        }

        assertThat(responseEntity.getBody()).isNotNull();
        var assertionToken = responseEntity.getBody().accessToken();
        assertThat(assertionToken).isNotNull();
        assertThat(responseEntity.getBody().expiresIn()).isEqualTo(VALIDITY.toSeconds());
        var parsedJwt = JWTParser.parse(assertionToken);
        var claims = parsedJwt.getJWTClaimsSet();
        assertThat(claims.getAudience().getFirst()).isEqualTo(nvcfAudience);
        assertThat(claims.getIssuer()).isEqualTo(notaryBaseUrl);
        var assertions = jsonMapper.convertValue(claims.getClaim("assertion"),
                                                 InvocationAssertion.class);
        assertThat(assertions.ncaId()).isEqualTo(TEST_NCA_ID);
        assertThat(assertions.clientId()).isEqualTo("test_client_id");
        assertThat(assertions.intendedFunctions().size()).isEqualTo(1);
        var function = assertions.intendedFunctions().getFirst();
        assertThat(function.functionId()).isEqualTo(TEST_FUNCTION_ID);
        assertThat(function.functionVersionId()).isEqualTo(TEST_VERSION_ID_1);
        assertThat(assertions.ncaId()).isEqualTo(TEST_NCA_ID);
        assertThat(assertions.clientId()).isEqualTo("test_client_id");
    }

    @SneakyThrows
    @ParameterizedTest
    @MethodSource("invocationTokenArgs")
    void getAssertionTokenWithoutFunctionVersionId(String token,
                                                   InvocationTokenRequest assertionTokenRequest,
                                                   HttpStatus expectedStatus) {
        setFunctionActive(TEST_FUNCTION_ID, TEST_VERSION_ID_1);
        var requestEntity = RequestEntity.post("/v2/nvcf/tokens/functions/" + TEST_FUNCTION_ID)
                .header("Authorization", "Bearer " + token)
                .body(assertionTokenRequest);
        var responseEntity = testRestTemplate.exchange(requestEntity, InvocationTokenResponse.class);
        assertThat(responseEntity.getStatusCode()).isEqualTo(expectedStatus);
        if (expectedStatus.isError()) {
            return;
        }

        assertThat(responseEntity.getBody()).isNotNull();
        var notaryServiceToken = responseEntity.getBody().accessToken();
        assertThat(notaryServiceToken).isNotNull();
        assertThat(responseEntity.getBody().expiresIn()).isEqualTo(VALIDITY.toSeconds());
        var parsedJwt = JWTParser.parse(notaryServiceToken);
        var claims = parsedJwt.getJWTClaimsSet();
        assertThat(claims.getAudience().getFirst()).isEqualTo(nvcfAudience);
        assertThat(claims.getIssuer()).isEqualTo(notaryBaseUrl);
        var assertions = jsonMapper.convertValue(claims.getClaim("assertion"),
                                                 InvocationAssertion.class);
        assertThat(assertions.intendedFunctions().size()).isEqualTo(1);
        var function = assertions.intendedFunctions().getFirst();
        assertThat(function.functionId()).isEqualTo(TEST_FUNCTION_ID);
        assertThat(function.functionVersionId()).isNull();
        assertThat(assertions.ncaId()).isEqualTo(TEST_NCA_ID);
        assertThat(assertions.clientId()).isEqualTo("test_client_id");
    }

    @Test
    void apiKeyCannotIssueBulkTokenForFunctionOutsideItsResources() {
        createFunctionVersion(OTHER_FUNCTION_ID, OTHER_VERSION_ID);
        setFunctionActive(OTHER_FUNCTION_ID, OTHER_VERSION_ID);
        setApiKeyResources(new Resource("function", TEST_FUNCTION_ID + "/*"));

        var response = issueBulkToken(API_KEY, new BasicFunctionDto(OTHER_FUNCTION_ID, null));

        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.FORBIDDEN);
    }

    @Test
    void apiKeyIssuesBulkTokenForFunctionInItsResources() {
        setFunctionActive(TEST_FUNCTION_ID, TEST_VERSION_ID_1);
        setApiKeyResources(new Resource("function", TEST_FUNCTION_ID + "/*"));

        var response = issueBulkToken(API_KEY, new BasicFunctionDto(TEST_FUNCTION_ID, null));

        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.OK);
        assertThat(intendedFunctions(response))
                .containsExactly(new BasicFunctionDto(TEST_FUNCTION_ID, null));
    }

    @Test
    void versionScopedApiKeyBulkTokenIsPinnedToAllowedVersions() {
        createFunctionVersion(TEST_FUNCTION_ID, OTHER_VERSION_ID);
        setFunctionActive(TEST_FUNCTION_ID, OTHER_VERSION_ID);
        setFunctionActive(TEST_FUNCTION_ID, TEST_VERSION_ID_1);
        setApiKeyResources(new Resource("function", TEST_FUNCTION_ID + "/" + TEST_VERSION_ID_1));

        var response = issueBulkToken(API_KEY, new BasicFunctionDto(TEST_FUNCTION_ID, null));

        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.OK);
        assertThat(intendedFunctions(response))
                .containsExactly(new BasicFunctionDto(TEST_FUNCTION_ID, TEST_VERSION_ID_1));
    }

    @Test
    void versionScopedApiKeyKeepsPrivateVersionWhenAnotherVersionIsPublic() {
        createFunctionVersion(TEST_FUNCTION_ID, OTHER_VERSION_ID);
        setFunctionActive(TEST_FUNCTION_ID, OTHER_VERSION_ID);
        setFunctionActive(TEST_FUNCTION_ID, TEST_VERSION_ID_1);
        shareFunctionVersion(TEST_FUNCTION_ID, OTHER_VERSION_ID, AUTHORIZED_WILDCARD_ACCOUNT);
        setApiKeyResources(new Resource("function", TEST_FUNCTION_ID + "/" + TEST_VERSION_ID_1));

        var response = issueBulkToken(API_KEY, new BasicFunctionDto(TEST_FUNCTION_ID, null));

        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.OK);
        assertThat(intendedFunctions(response)).contains(
                new BasicFunctionDto(TEST_FUNCTION_ID, TEST_VERSION_ID_1));
    }

    @Test
    void versionScopedApiKeyGetsBulkTokenWhenPublicVersionIsNotActive() {
        createFunctionVersion(TEST_FUNCTION_ID, PUBLIC_VERSION_ID);
        setFunctionActive(TEST_FUNCTION_ID, TEST_VERSION_ID_1);
        shareFunctionVersion(TEST_FUNCTION_ID, PUBLIC_VERSION_ID, AUTHORIZED_WILDCARD_ACCOUNT);
        setApiKeyResources(new Resource("function", TEST_FUNCTION_ID + "/" + TEST_VERSION_ID_1));

        var response = issueBulkToken(API_KEY, new BasicFunctionDto(TEST_FUNCTION_ID, null));

        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.OK);
        assertThat(intendedFunctions(response)).containsExactlyInAnyOrder(
                new BasicFunctionDto(TEST_FUNCTION_ID, TEST_VERSION_ID_1),
                new BasicFunctionDto(TEST_FUNCTION_ID, PUBLIC_VERSION_ID));
    }

    @Test
    void authorizedFunctionsKeyKeepsSharedFunctionVersionless() {
        setFunctionActive(TEST_FUNCTION_ID, TEST_VERSION_ID_1);
        MockApiKeysServer.setResponse(TEST_AUTHORIZED_NCA_ID_1, TEST_OWNER_ID,
                                      List.of(new Resource("authorized-functions", "*")),
                                      List.of(SCOPE_INVOKE_FUNCTION));

        var response = issueBulkToken(API_KEY, new BasicFunctionDto(TEST_FUNCTION_ID, null));

        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.OK);
        assertThat(intendedFunctions(response))
                .containsExactly(new BasicFunctionDto(TEST_FUNCTION_ID, null));
    }

    @Test
    void versionlessTokenOutsideKeyCannotInvokePrivateVersion() {
        createFunctionVersion(OTHER_FUNCTION_ID, OTHER_VERSION_ID);
        setFunctionActive(OTHER_FUNCTION_ID, OTHER_VERSION_ID);
        createFunctionVersion(TEST_FUNCTION_ID, PUBLIC_VERSION_ID);
        setFunctionActive(TEST_FUNCTION_ID, PUBLIC_VERSION_ID);
        setFunctionActive(TEST_FUNCTION_ID, TEST_VERSION_ID_1);
        shareFunctionVersion(TEST_FUNCTION_ID, PUBLIC_VERSION_ID, AUTHORIZED_WILDCARD_ACCOUNT);
        setApiKeyResources(new Resource("function", OTHER_FUNCTION_ID + "/*"));

        var response = issueBulkToken(API_KEY, new BasicFunctionDto(TEST_FUNCTION_ID, null));

        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.OK);
        assertThat(intendedFunctions(response))
                .containsExactly(new BasicFunctionDto(TEST_FUNCTION_ID, PUBLIC_VERSION_ID));
        assertInvocationDenied(API_KEY, TEST_FUNCTION_ID, TEST_VERSION_ID_1);
        assertInvocationDenied(response.getBody().accessToken(), TEST_FUNCTION_ID,
                               TEST_VERSION_ID_1);
    }

    @Test
    void pinnedTokenInvokesPublicVersionCreatedAfterIssue() {
        createFunctionVersion(OTHER_FUNCTION_ID, OTHER_VERSION_ID);
        createFunctionVersion(TEST_FUNCTION_ID, PUBLIC_VERSION_ID);
        setFunctionActive(TEST_FUNCTION_ID, PUBLIC_VERSION_ID);
        shareFunctionVersion(TEST_FUNCTION_ID, PUBLIC_VERSION_ID, AUTHORIZED_WILDCARD_ACCOUNT);
        setApiKeyResources(new Resource("function", OTHER_FUNCTION_ID + "/*"));
        var response = issueBulkToken(API_KEY, new BasicFunctionDto(TEST_FUNCTION_ID, null));
        assertThat(intendedFunctions(response))
                .containsExactly(new BasicFunctionDto(TEST_FUNCTION_ID, PUBLIC_VERSION_ID));
        var laterVersion = UUID.randomUUID();
        createFunctionVersion(TEST_FUNCTION_ID, laterVersion);
        setFunctionActive(TEST_FUNCTION_ID, laterVersion);
        shareFunctionVersion(TEST_FUNCTION_ID, laterVersion, AUTHORIZED_WILDCARD_ACCOUNT);
        authPartiesService.clearPublicFunctionCache();

        var invoked = functionAuth(response.getBody().accessToken(), TEST_FUNCTION_ID.toString(),
                                   laterVersion.toString());

        assertThat(invoked.getFunctionVersionsList())
                .extracting(ClientInvokeResponse.FunctionVersion::getFunctionVersionId)
                .containsExactly(laterVersion.toString());
    }

    @Test
    void assertionTokenCannotIssueTokenForAnotherFunction() {
        createFunctionVersion(OTHER_FUNCTION_ID, OTHER_VERSION_ID);
        setFunctionActive(OTHER_FUNCTION_ID, OTHER_VERSION_ID);
        var token = assertionToken(new BasicFunctionDto(TEST_FUNCTION_ID, null));

        var response = issueBulkToken(token, new BasicFunctionDto(OTHER_FUNCTION_ID, null));

        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.FORBIDDEN);
    }

    @Test
    void assertionTokenCannotIssueSingleFunctionTokenForAnotherFunction() {
        createFunctionVersion(OTHER_FUNCTION_ID, OTHER_VERSION_ID);
        setFunctionActive(OTHER_FUNCTION_ID, OTHER_VERSION_ID);
        var token = assertionToken(new BasicFunctionDto(TEST_FUNCTION_ID, null));

        var response = issueSingleFunctionToken(token, OTHER_FUNCTION_ID);

        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.FORBIDDEN);
    }

    @Test
    void assertionTokenCannotWidenVersionsOnSingleFunctionEndpoint() {
        setFunctionActive(TEST_FUNCTION_ID, TEST_VERSION_ID_1);
        var token = assertionToken(new BasicFunctionDto(TEST_FUNCTION_ID, TEST_VERSION_ID_1));

        var response = issueSingleFunctionToken(token, TEST_FUNCTION_ID);

        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.FORBIDDEN);
    }

    @Test
    void assertionTokenCanIssueTokenWithinItsFunctions() {
        setFunctionActive(TEST_FUNCTION_ID, TEST_VERSION_ID_1);
        var token = assertionToken(new BasicFunctionDto(TEST_FUNCTION_ID, null));

        var response = issueBulkToken(token,
                                      new BasicFunctionDto(TEST_FUNCTION_ID, TEST_VERSION_ID_1));

        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.OK);
        assertThat(intendedFunctions(response))
                .containsExactly(new BasicFunctionDto(TEST_FUNCTION_ID, TEST_VERSION_ID_1));
    }

    @Test
    void tokenIssuedToScopedApiKeyInvokesOnlyItsFunctions() {
        createFunctionVersion(OTHER_FUNCTION_ID, OTHER_VERSION_ID);
        setFunctionActive(OTHER_FUNCTION_ID, OTHER_VERSION_ID);
        setFunctionActive(TEST_FUNCTION_ID, TEST_VERSION_ID_1);
        setApiKeyResources(new Resource("function", TEST_FUNCTION_ID + "/*"));
        var response = issueBulkToken(API_KEY, new BasicFunctionDto(TEST_FUNCTION_ID, null));
        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.OK);
        var token = response.getBody().accessToken();

        var allowed = functionAuth(token, TEST_FUNCTION_ID.toString(),
                                   TEST_VERSION_ID_1.toString());

        assertThat(allowed.getFunctionId()).isEqualTo(TEST_FUNCTION_ID.toString());
        assertInvocationDenied(token, OTHER_FUNCTION_ID, OTHER_VERSION_ID);
    }

    @Test
    void versionScopedApiKeySingleFunctionTokenIsPinnedToAllowedVersions() {
        createFunctionVersion(TEST_FUNCTION_ID, OTHER_VERSION_ID);
        setFunctionActive(TEST_FUNCTION_ID, OTHER_VERSION_ID);
        setFunctionActive(TEST_FUNCTION_ID, TEST_VERSION_ID_1);
        setApiKeyResources(new Resource("function", TEST_FUNCTION_ID + "/" + TEST_VERSION_ID_1));

        var response = issueSingleFunctionToken(API_KEY, TEST_FUNCTION_ID);

        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.OK);
        assertThat(intendedFunctions(response))
                .containsExactly(new BasicFunctionDto(TEST_FUNCTION_ID, TEST_VERSION_ID_1));
    }

    private void assertInvocationDenied(String bearer, UUID functionId, UUID versionId) {
        assertThatThrownBy(() -> functionAuth(bearer, functionId.toString(), versionId.toString()))
                .isInstanceOfSatisfying(StatusRuntimeException.class, e ->
                        assertThat(e.getStatus().getCode()).isEqualTo(Code.PERMISSION_DENIED));
    }

    private static void setApiKeyResources(Resource... resources) {
        MockApiKeysServer.setResponse(TEST_NCA_ID, TEST_OWNER_ID, List.of(resources),
                                      List.of(SCOPE_INVOKE_FUNCTION));
    }

    @SneakyThrows
    private String assertionToken(BasicFunctionDto... functions) {
        var assertion = new InvocationAssertion(TEST_NCA_ID, null, null, List.of(functions),
                                                "test_client_id");
        return NotaryTokenUtils.getJwt(TEST_CLIENT_SUBJECT,
                                       jsonMapper.writeValueAsString(assertion),
                                       URI.create(notaryBaseUrl).toURL(),
                                       nvcfAudience,
                                       new Date());
    }

    private ResponseEntity<InvocationTokenResponse> issueSingleFunctionToken(String bearer,
                                                                             UUID functionId) {
        var requestEntity = RequestEntity.post("/v2/nvcf/tokens/functions/" + functionId)
                .header("Authorization", "Bearer " + bearer)
                .body(new InvocationTokenRequest("test_client_id"));
        return testRestTemplate.exchange(requestEntity, InvocationTokenResponse.class);
    }

    private ResponseEntity<InvocationTokenResponse> issueBulkToken(String bearer,
                                                                   BasicFunctionDto... functions) {
        var requestEntity = RequestEntity.post("/v2/nvcf/tokens/functions")
                .header("Authorization", "Bearer " + bearer)
                .body(MultiFunctionsInvocationTokenRequest.builder()
                              .functions(List.of(functions))
                              .clientId("test_client_id")
                              .build());
        return testRestTemplate.exchange(requestEntity, InvocationTokenResponse.class);
    }

    @SneakyThrows
    private List<BasicFunctionDto> intendedFunctions(
            ResponseEntity<InvocationTokenResponse> response) {
        assertThat(response.getBody()).isNotNull();
        var claims = JWTParser.parse(response.getBody().accessToken()).getJWTClaimsSet();
        return jsonMapper.convertValue(claims.getClaim("assertion"), InvocationAssertion.class)
                .intendedFunctions();
    }

}
