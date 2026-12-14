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
package com.nvidia.nvcf.rest.function.management;

import static com.nvidia.nvcf.IntegrationTestConfiguration.MOCK_OAUTH2_TOKEN_SERVER;
import static com.nvidia.nvcf.util.MockApiKeysServer.resetToDefault;
import static com.nvidia.nvcf.util.TestConstants.SCOPE_LIST_FUNCTIONS;
import static com.nvidia.nvcf.util.TestConstants.SCOPE_REGISTER_FUNCTION;
import static com.nvidia.nvcf.util.TestConstants.SCOPE_UPDATE_FUNCTION;
import static com.nvidia.nvcf.util.TestConstants.TEST_CLIENT_SUBJECT;
import static com.nvidia.nvcf.util.TestConstants.TEST_FUNCTION_NAME;
import static com.nvidia.nvcf.util.TestConstants.TEST_INFERENCE_PORT;
import static com.nvidia.nvcf.util.TestConstants.TEST_INFERENCE_URL;
import static com.nvidia.nvcf.util.TestConstants.TEST_MODEL_URL_1;
import static com.nvidia.nvcf.util.TestConstants.TEST_NGC_CONTAINER_IMAGE;
import static org.assertj.core.api.Assertions.assertThat;

import com.nvidia.boot.mock.ngc.MockCasServer;
import com.nvidia.boot.mock.ngc.MockNgcContainerRegistryServer;
import com.nvidia.nvcf.IntegrationTestConfiguration;
import com.nvidia.nvcf.NvcfTestApp;
import com.nvidia.nvcf.rest.account.TestAccountService;
import com.nvidia.nvcf.rest.function.management.dto.CreateFunctionRequest;
import com.nvidia.nvcf.rest.function.management.dto.CreateFunctionResponse;
import com.nvidia.nvcf.rest.function.management.dto.FunctionDto;
import com.nvidia.nvcf.rest.function.management.dto.FunctionModelDto;
import com.nvidia.nvcf.rest.function.management.dto.FunctionResponse;
import com.nvidia.nvcf.rest.function.management.dto.FunctionTypeEnum;
import com.nvidia.nvcf.rest.function.management.dto.InputRateCalibrationDto;
import com.nvidia.nvcf.rest.function.management.dto.LlmInvocationConfigDto;
import com.nvidia.nvcf.rest.function.management.dto.PriorityDto;
import com.nvidia.nvcf.rest.function.management.dto.UpdateFunctionRequest;
import com.nvidia.nvcf.rest.queue.TestQueueService;
import com.nvidia.nvcf.service.common.TestCommonService;
import com.nvidia.nvcf.service.function.FunctionLookupService;
import com.nvidia.nvcf.service.function.FunctionMapperService;
import com.nvidia.nvcf.util.MockApiKeysServer;
import com.nvidia.nvcf.util.MockEssServer;
import com.nvidia.nvcf.util.MockIcmsServer;
import com.nvidia.nvcf.util.MockRevalServer;
import java.net.URI;
import java.time.Instant;
import java.util.List;
import java.util.UUID;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.resttestclient.TestRestTemplate;
import org.springframework.boot.resttestclient.autoconfigure.AutoConfigureTestRestTemplate;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.RequestEntity;
import org.springframework.http.ResponseEntity;
import org.springframework.test.context.ContextConfiguration;
import tools.jackson.databind.json.JsonMapper;

@TestInstance(TestInstance.Lifecycle.PER_CLASS)
@AutoConfigureTestRestTemplate
@SpringBootTest(
        classes = {NvcfTestApp.class, IntegrationTestConfiguration.class},
        webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT,
        properties = "spring.profiles.active=test")
@ContextConfiguration(initializers = IntegrationTestConfiguration.Initializer.class)
class FunctionWithLlmInvocationConfigCalibrationTest {

    private static final String TEST_LLM_MODEL_NAME = "meta/llama-3.1-8b-instruct";

    @Autowired
    private TestRestTemplate testRestTemplate;
    @Autowired
    private TestCommonService testCommonService;
    @Autowired
    private TestAccountService testAccountService;
    @Autowired
    private TestQueueService testQueueService;
    @Autowired
    private FunctionLookupService functionLookupService;
    @Autowired
    private FunctionMapperService functionMapperService;
    @Autowired
    private JsonMapper jsonMapper;

    @Value("${nvcf.api-keys.base-url}")
    private String apiKeysBaseUrl;
    @Value("${nvcf.ess.base-url}")
    private String essBaseUrl;
    @Value("${nvcf.reval.base-url}")
    private URI revalBaseUrl;
    @Value("${nvcf.registries.recognized.helm.ngc.oauth2.base-url}")
    private String authnBaseUrl;
    @Value("${nvcf.registries.recognized.helm.ngc.hostname}")
    private String casBaseUrl;
    @Value("${nvcf.registries.recognized.container.ngc.hostname}")
    private String ngcContainerRegistryUrl;

    private MockRevalServer mockRevalServer;

    @BeforeAll
    void beforeAll() {
        mockRevalServer = new MockRevalServer(revalBaseUrl);
        mockRevalServer.start();
        MockApiKeysServer.start(apiKeysBaseUrl);
        MockIcmsServer.start(9096, jsonMapper);
        MockCasServer.start(authnBaseUrl, casBaseUrl);
        MockNgcContainerRegistryServer.start(ngcContainerRegistryUrl);
        MockEssServer.start(essBaseUrl);
        testAccountService.createDefaultAccountsClientsAndRegistries();
    }

    @AfterAll
    void cleanup() {
        testAccountService.cleanupAccountsClientsAndRegistries();
        mockRevalServer.stop();
        MockApiKeysServer.stop();
        MockIcmsServer.stop();
        MockCasServer.stop();
        MockNgcContainerRegistryServer.stop();
        MockEssServer.stop();
    }

    @AfterEach
    void reset() {
        testCommonService.reset();
        testQueueService.clearQueues();
        resetToDefault();
    }

    @Test
    void createStoresTheChoiceAndGetReturnsIt() {
        var created = createLlmFunction(uniqueName("create"), calibration(true));
        assertThat(created.llmInvocationConfig().inputRateCalibration().enabled()).isTrue();
        assertThat(storedEnabled(created.versionId())).isTrue();

        var token = MOCK_OAUTH2_TOKEN_SERVER.getJwt(TEST_CLIENT_SUBJECT,
                                                    List.of(SCOPE_LIST_FUNCTIONS), 100);
        var entity = RequestEntity.get(URI.create("/v2/nvcf/functions/" + created.id()
                                                  + "/versions/" + created.versionId()))
                .header("Authorization", "Bearer " + token)
                .build();
        var response = testRestTemplate.exchange(entity, FunctionResponse.class);
        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.OK);
        assertThat(response.getBody().function().llmInvocationConfig().inputRateCalibration())
                .isEqualTo(new InputRateCalibrationDto(true));
    }

    @Test
    void updateAppliesToAllVersionsAndAConfigWithoutTheFieldClearsIt() {
        var name = uniqueName("update");
        var created = createLlmFunction(name, calibration(true));
        var inherited = addLlmVersion(created.id(), name, null);
        assertThat(storedEnabled(inherited.versionId())).isTrue();

        var off = updateLlmInvocationConfig(created.id(), created.versionId(), calibration(false));
        assertThat(off.getStatusCode()).isEqualTo(HttpStatus.OK);
        assertThat(storedEnabled(created.versionId())).isFalse();
        assertThat(storedEnabled(inherited.versionId())).isFalse();

        // llmInvocationConfig is replaced as a whole, so a priority-only update clears the choice.
        var priorityOnly = new LlmInvocationConfigDto(new PriorityDto(7L, null));
        var cleared = updateLlmInvocationConfig(created.id(), created.versionId(), priorityOnly);
        assertThat(cleared.getStatusCode()).isEqualTo(HttpStatus.OK);
        assertThat(storedEnabled(created.versionId())).isNull();
        assertThat(storedEnabled(inherited.versionId())).isNull();
    }

    @Test
    void versionCreateWithAConfigWithoutTheFieldClearsAllVersions() {
        var name = uniqueName("version-clear");
        var created = createLlmFunction(name, calibration(true));

        var added = addLlmVersion(created.id(), name,
                                  new LlmInvocationConfigDto(new PriorityDto(7L, null)));

        assertThat(storedEnabled(added.versionId())).isNull();
        assertThat(storedEnabled(created.versionId())).isNull();
    }

    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {
            "{}", "{\"enabled\":null}", "{\"enabled\":\"\"}", "{\"enabled\":\"yes\"}", "true"})
    void invalidValueIsRejectedAndKeepsTheStoredChoice(String value) {
        var created = createLlmFunction(uniqueName("invalid"), calibration(true));

        var response = putRawLlmInvocationConfig(
                created.id(), created.versionId(), "{\"inputRateCalibration\":" + value + "}");

        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.BAD_REQUEST);
        assertThat(storedEnabled(created.versionId())).isTrue();
    }

    private ResponseEntity<String> putRawLlmInvocationConfig(
            UUID functionId, UUID versionId, String llmInvocationConfigJson) {
        var token = MOCK_OAUTH2_TOKEN_SERVER.getJwt(TEST_CLIENT_SUBJECT,
                                                    List.of(SCOPE_UPDATE_FUNCTION), 100);
        var entity = RequestEntity.put(URI.create("/v2/nvcf/functions/" + functionId
                                                  + "/versions/" + versionId))
                .contentType(MediaType.APPLICATION_JSON)
                .header("Authorization", "Bearer " + token)
                .body("{\"llmInvocationConfig\":" + llmInvocationConfigJson + "}");
        return testRestTemplate.exchange(entity, String.class);
    }

    private FunctionDto createLlmFunction(String name, LlmInvocationConfigDto llmConfig) {
        var token = MOCK_OAUTH2_TOKEN_SERVER.getJwt(TEST_CLIENT_SUBJECT,
                                                    List.of(SCOPE_REGISTER_FUNCTION), 100);
        var entity = RequestEntity.post(URI.create("/v2/nvcf/functions"))
                .contentType(MediaType.APPLICATION_JSON)
                .header("Authorization", "Bearer " + token)
                .body(llmFunctionRequest(name, llmConfig));
        var response = testRestTemplate.exchange(entity, CreateFunctionResponse.class);
        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.OK);
        return response.getBody().function();
    }

    private FunctionDto addLlmVersion(UUID functionId, String name, LlmInvocationConfigDto llmConfig) {
        var token = MOCK_OAUTH2_TOKEN_SERVER.getJwt(TEST_CLIENT_SUBJECT,
                                                    List.of(SCOPE_REGISTER_FUNCTION), 100);
        var entity = RequestEntity.post(URI.create(
                        "/v2/nvcf/functions/" + functionId + "/versions"))
                .contentType(MediaType.APPLICATION_JSON)
                .header("Authorization", "Bearer " + token)
                .body(llmFunctionRequest(name, llmConfig));
        var response = testRestTemplate.exchange(entity, CreateFunctionResponse.class);
        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.OK);
        return response.getBody().function();
    }

    private ResponseEntity<FunctionResponse> updateLlmInvocationConfig(
            UUID functionId, UUID versionId, LlmInvocationConfigDto llmConfig) {
        var token = MOCK_OAUTH2_TOKEN_SERVER.getJwt(TEST_CLIENT_SUBJECT,
                                                    List.of(SCOPE_UPDATE_FUNCTION), 100);
        var request = UpdateFunctionRequest.builder().llmInvocationConfig(llmConfig).build();
        var entity = RequestEntity.put(URI.create("/v2/nvcf/functions/" + functionId
                                                  + "/versions/" + versionId))
                .contentType(MediaType.APPLICATION_JSON)
                .header("Authorization", "Bearer " + token)
                .body(request);
        return testRestTemplate.exchange(entity, FunctionResponse.class);
    }

    private LlmInvocationConfigDto stored(UUID versionId) {
        var entity = functionLookupService.lookupUsingVersionIdOrThrow(versionId);
        return functionMapperService.toLlmInvocationConfigDto(entity.getLlmConfig());
    }

    private Boolean storedEnabled(UUID versionId) {
        var calibration = stored(versionId).inputRateCalibration();
        return calibration == null ? null : calibration.enabled();
    }

    private static CreateFunctionRequest llmFunctionRequest(
            String name, LlmInvocationConfigDto llmConfig) {
        return CreateFunctionRequest.builder()
                .name(name)
                .containerImage(TEST_NGC_CONTAINER_IMAGE)
                .inferenceUrl(TEST_INFERENCE_URL)
                .inferencePort(TEST_INFERENCE_PORT)
                .functionType(FunctionTypeEnum.LLM)
                .models(List.of(llmModel()))
                .llmInvocationConfig(llmConfig)
                .build();
    }

    private static LlmInvocationConfigDto calibration(boolean enabled) {
        return new LlmInvocationConfigDto(null, null, new InputRateCalibrationDto(enabled));
    }

    private static String uniqueName(String suffix) {
        return TEST_FUNCTION_NAME + "-calibration-" + suffix + "-" + Instant.now().toEpochMilli();
    }

    private static FunctionModelDto llmModel() {
        return FunctionModelDto.builder()
                .name(TEST_LLM_MODEL_NAME)
                .version("1.0")
                .uri(URI.create(TEST_MODEL_URL_1))
                .llmConfig(FunctionModelDto.LlmConfigDto.builder()
                                   .uris(List.of("/v1/chat/completions"))
                                   .tokenizer("meta-llama-tokenizer")
                                   .routingMethod("round-robin")
                                   .build())
                .build();
    }
}
