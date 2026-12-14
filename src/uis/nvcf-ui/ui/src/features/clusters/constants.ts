/**
 * SPDX-FileCopyrightText: Copyright (c) NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import { GetClusterResponseStatus } from "~/generated/model/getClusterResponseStatus";

/**
 * Statuses SIS and ICMS emit, least to most severe. The order sets the Status
 * filter options and the topology's severity (region color, section order),
 * so place a new status by severity. `PAUSED`, `DELETED`, and `FAILED` are in
 * the spec but never sent.
 */
export const clusterStatuses = [
	GetClusterResponseStatus.READY,
	GetClusterResponseStatus.CORDON,
	GetClusterResponseStatus.CORDON_AND_DRAIN,
	GetClusterResponseStatus.NOT_READY,
	GetClusterResponseStatus.UNHEALTHY,
	GetClusterResponseStatus.ABANDONED,
];

export const clusterIssueStatuses = [
	GetClusterResponseStatus.UNHEALTHY,
	GetClusterResponseStatus.ABANDONED,
];
