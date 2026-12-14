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
package com.nvidia.boot.observability.metrics;

import static org.assertj.core.api.Assertions.assertThat;

import ch.qos.logback.classic.LoggerContext;
import ch.qos.logback.classic.util.ContextInitializer;
import ch.qos.logback.core.joran.spi.JoranException;
import io.micrometer.core.instrument.MeterRegistry;
import io.micrometer.core.instrument.binder.logging.LogbackMetrics;
import io.micrometer.core.instrument.simple.SimpleMeterRegistry;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.logging.LoggingInitializationContext;
import org.springframework.boot.logging.LoggingSystem;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.cloud.context.scope.refresh.RefreshScopeRefreshedEvent;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.core.env.ConfigurableEnvironment;

class LogbackMetricsRefreshConfigurationTest {

    private static final Logger log =
            LoggerFactory.getLogger(LogbackMetricsRefreshConfigurationTest.class);

    private final ApplicationContextRunner runner = new ApplicationContextRunner()
            .withUserConfiguration(BoundLogbackMetrics.class,
                                   LogbackMetricsRefreshConfiguration.class);

    // Returns the JVM-wide Logback context to its own default configuration for sibling tests.
    @AfterEach
    void restoreDefaultLogging() throws JoranException {
        LoggingSystem.get(LoggingSystem.class.getClassLoader()).cleanUp();
        var loggerContext = (LoggerContext) LoggerFactory.getILoggerFactory();
        loggerContext.reset();
        new ContextInitializer(loggerContext).autoConfig();
    }

    @Test
    void keepsCountingAcrossRefreshesThatReinitializeLogging() {
        runner.run(context -> {
            var registry = context.getBean(MeterRegistry.class);
            log.error("counted");
            assertThat(errorCount(registry)).isEqualTo(1);

            for (int refresh = 1; refresh <= 2; refresh++) {
                reinitializeLogging(context.getEnvironment());
                log.error("lost");
                assertThat(errorCount(registry)).isEqualTo(refresh);

                context.publishEvent(new RefreshScopeRefreshedEvent());
                log.error("counted again");
                assertThat(errorCount(registry)).isEqualTo(refresh + 1);
            }
        });
    }

    @Test
    void doesNotDoubleCountWhenTheTurboFilterSurvivedTheRefresh() {
        runner.run(context -> {
            var registry = context.getBean(MeterRegistry.class);
            context.publishEvent(new RefreshScopeRefreshedEvent());
            log.error("counted once");
            assertThat(errorCount(registry)).isEqualTo(1);
        });
    }

    // The steps a context refresh runs before it publishes RefreshScopeRefreshedEvent, when a
    // bootstrap property source carries logging.* keys.
    private static void reinitializeLogging(ConfigurableEnvironment environment) {
        var loggingSystem = LoggingSystem.get(LoggingSystem.class.getClassLoader());
        loggingSystem.cleanUp();
        loggingSystem.beforeInitialize();
        loggingSystem.initialize(new LoggingInitializationContext(environment), null, null);
    }

    private static double errorCount(MeterRegistry registry) {
        return registry.get("logback.events").tag("level", "error").meter()
                .measure().iterator().next().getValue();
    }

    @Configuration(proxyBeanMethods = false)
    static class BoundLogbackMetrics {

        @Bean
        MeterRegistry meterRegistry() {
            return new SimpleMeterRegistry();
        }

        @Bean
        LogbackMetrics logbackMetrics(MeterRegistry meterRegistry) {
            var logbackMetrics = new LogbackMetrics();
            logbackMetrics.bindTo(meterRegistry);
            return logbackMetrics;
        }
    }
}
