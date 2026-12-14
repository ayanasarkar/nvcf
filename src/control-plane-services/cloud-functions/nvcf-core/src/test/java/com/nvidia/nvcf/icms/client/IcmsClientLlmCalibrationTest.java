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
package com.nvidia.nvcf.icms.client;

import static com.nvidia.nvcf.util.TestConstants.T10;
import static com.nvidia.nvcf.util.TestConstants.T10_INSTANCE_TYPE;
import static com.nvidia.nvcf.util.TestConstants.TEST_DEPLOYMENT_ID;
import static com.nvidia.nvcf.util.TestConstants.TEST_FUNCTION_ID;
import static com.nvidia.nvcf.util.TestConstants.TEST_FUNCTION_NAME;
import static com.nvidia.nvcf.util.TestConstants.TEST_GPU_SPEC_ID;
import static com.nvidia.nvcf.util.TestConstants.TEST_NCA_ID;
import static com.nvidia.nvcf.util.TestConstants.TEST_VERSION_ID_1;
import static org.assertj.core.api.Assertions.assertThat;

import com.nvidia.boot.mock.ngc.MockCasServer;
import com.nvidia.boot.mock.ngc.MockNgcContainerRegistryServer;
import com.nvidia.nvcf.IntegrationTestConfiguration;
import com.nvidia.nvcf.NvcfTestApp;
import com.nvidia.nvcf.icms.allocator.IcmsAllocatorService;
import com.nvidia.nvcf.persistence.function.entity.FunctionType;
import com.nvidia.nvcf.persistence.function.entity.GpuSpecificationEntity;
import com.nvidia.nvcf.persistence.function.entity.GpuSpecificationKey;
import com.nvidia.nvcf.rest.account.TestAccountService;
import com.nvidia.nvcf.rest.function.deployment.TestDeploymentService;
import com.nvidia.nvcf.rest.function.management.dto.InputRateCalibrationDto;
import com.nvidia.nvcf.rest.function.management.dto.LlmInvocationConfigDto;
import com.nvidia.nvcf.rest.queue.TestQueueService;
import com.nvidia.nvcf.service.common.TestCommonService;
import com.nvidia.nvcf.service.function.FunctionMapperService;
import com.nvidia.nvcf.util.MockEssServer;
import com.nvidia.nvcf.util.MockIcmsServer;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Base64;
import java.util.List;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.TestInstance;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.test.context.ContextConfiguration;
import tools.jackson.databind.json.JsonMapper;

@TestInstance(TestInstance.Lifecycle.PER_CLASS)
@SpringBootTest(classes = {NvcfTestApp.class,
        IntegrationTestConfiguration.class},
        webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT,
        properties = {
                "spring.profiles.active=test",
                "nvcf.global-fqdn-grpc=http://localhost:9090"
        })
@ContextConfiguration(initializers = IntegrationTestConfiguration.Initializer.class)
class IcmsClientLlmCalibrationTest {

    private static final String CALIBRATION_ENV = "PYLON_DO_CALIBRATION";

    @Autowired
    private JsonMapper jsonMapper;
    @Autowired
    private FunctionMapperService functionMapperService;
    @Autowired
    private IcmsAllocatorService icmsAllocatorService;
    @Autowired
    private TestDeploymentService testService;
    @Autowired
    private TestAccountService testAccountService;
    @Autowired
    private TestCommonService testCommonService;
    @Autowired
    private TestQueueService testQueueService;

    @Value("${nvcf.registries.recognized.helm.ngc.hostname}")
    private String casBaseUrl;
    @Value("${nvcf.registries.recognized.helm.ngc.oauth2.base-url}")
    private String authnBaseUrl;
    @Value("${nvcf.registries.recognized.container.ngc.hostname}")
    private String ngcContainerRegistryUrl;
    @Value("${nvcf.ess.base-url}")
    private String essBaseUrl;

    @BeforeAll
    void beforeAll() {
        MockCasServer.start(authnBaseUrl, casBaseUrl);
        MockNgcContainerRegistryServer.start(ngcContainerRegistryUrl);
        MockEssServer.start(essBaseUrl);
        testAccountService.createDefaultAccountsClientsAndRegistries();
    }

    @BeforeEach
    void beforeEach() {
        MockIcmsServer.start(9096, jsonMapper);
    }

    @AfterEach
    void reset() {
        MockIcmsServer.stop();
        testCommonService.reset();
    }

    @AfterAll
    void cleanup() {
        testAccountService.cleanupAccountsClientsAndRegistries();
        MockCasServer.stop();
        MockNgcContainerRegistryServer.stop();
        MockEssServer.stop();
        testQueueService.clearQueues();
    }

    private static LlmInvocationConfigDto calibration(boolean enabled) {
        return new LlmInvocationConfigDto(null, null, new InputRateCalibrationDto(enabled));
    }

    Stream<Arguments> calibrationCases() {
        return Stream.of(
                Arguments.of("on", FunctionType.LLM,
                             calibration(true),
                             List.of("PYLON_DO_CALIBRATION=true")),
                Arguments.of("off", FunctionType.LLM,
                             calibration(false),
                             List.of("PYLON_DO_CALIBRATION=false")),
                Arguments.of("unset in a stored config", FunctionType.LLM,
                             new LlmInvocationConfigDto(null), List.of()),
                Arguments.of("no stored config", FunctionType.LLM, null, List.of()),
                // The API rejects llmInvocationConfig on other types; a stored value is ignored.
                Arguments.of("not an LLM function", FunctionType.DEFAULT,
                             calibration(true), List.of()));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("calibrationCases")
    void launchEnvCarriesTheFunctionCalibrationChoice(
            String label,
            FunctionType functionType,
            LlmInvocationConfigDto config,
            List<String> expectedLines) {
        var function = testService.createTestFunctionEntity(TEST_FUNCTION_ID, TEST_VERSION_ID_1,
                                                            TEST_NCA_ID, TEST_FUNCTION_NAME);
        function.setFunctionType(functionType);
        function.setLlmConfig(functionMapperService.toLlmInvocationConfigJson(config));
        var deployment = testService.createDeploymentEntity(
                TEST_FUNCTION_ID, TEST_VERSION_ID_1, TEST_DEPLOYMENT_ID, TEST_NCA_ID);
        var gpuSpec = GpuSpecificationEntity.builder()
                .key(GpuSpecificationKey.builder().ncaId(TEST_NCA_ID)
                        .deploymentId(TEST_DEPLOYMENT_ID).gpuSpecificationId(TEST_GPU_SPEC_ID)
                        .build())
                .gpu(T10).instanceType(T10_INSTANCE_TYPE).maxInstances(40).minInstances(1)
                .build();

        icmsAllocatorService.scheduleNewInstance(function, deployment.getDeploymentId(), gpuSpec, 1);

        var body = MockIcmsServer.getMockIcmsServer().getAllServeEvents()
                .getFirst().getRequest().getBodyAsString();
        var encodedEnv = Arrays.stream(body.split("&"))
                .filter(param -> param.startsWith("LaunchSpecification.Environment="))
                .map(param -> param.substring(param.indexOf('=') + 1))
                .findFirst()
                .orElseThrow();
        var env = new String(Base64.getDecoder().decode(
                URLDecoder.decode(encodedEnv, StandardCharsets.UTF_8)), StandardCharsets.UTF_8);
        var calibrationLines = Arrays.stream(env.split("\n"))
                .filter(line -> line.startsWith(CALIBRATION_ENV + "="))
                .collect(Collectors.toList());
        assertThat(calibrationLines).as(label).isEqualTo(expectedLines);
    }
}
