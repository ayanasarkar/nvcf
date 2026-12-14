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

import com.nvidia.nvcf.configuration.JacksonConfiguration;
import com.nvidia.nvcf.rest.function.management.dto.InputRateCalibrationDto;
import com.nvidia.nvcf.rest.function.management.dto.LlmInvocationConfigDto;
import com.nvidia.nvcf.rest.function.management.dto.PriorityDto;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.NullSource;
import org.junit.jupiter.params.provider.ValueSource;

class FunctionMapperServiceLlmCalibrationTest {

    private final FunctionMapperService mapper =
            new FunctionMapperService(new JacksonConfiguration().jsonMapper(), null);

    @Test
    void storedFieldUnknownToThisVersionIsIgnored() {
        // A row written by a newer release must stay readable after a rollback.
        var stored = "{\"version\":1,\"futureSetting\":true,\"priority\":{\"defaultPriority\":5}}";
        assertThat(mapper.toLlmInvocationConfigDto(stored))
                .isEqualTo(new LlmInvocationConfigDto(new PriorityDto(5L, null)));
    }

    @ParameterizedTest(name = "enabled={0}")
    @NullSource
    @ValueSource(booleans = {true, false})
    void calibrationChoiceIsStoredAndReadBack(Boolean enabled) {
        // A null enabled stands for an absent inputRateCalibration object.
        var calibration = enabled == null ? null : new InputRateCalibrationDto(enabled);
        var json = mapper.toLlmInvocationConfigJson(
                new LlmInvocationConfigDto(null, null, calibration));

        assertThat(json.contains("inputRateCalibration")).isEqualTo(enabled != null);
        assertThat(mapper.toLlmInvocationConfigDto(json).inputRateCalibration())
                .isEqualTo(calibration);
    }
}
