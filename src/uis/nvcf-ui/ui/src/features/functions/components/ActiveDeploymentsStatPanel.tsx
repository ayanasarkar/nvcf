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

import { Link } from "@tanstack/react-router";
import { StatPanel } from "~/components/StatPanel/StatPanel";
import { StatPanelBoundary } from "~/components/StatPanel/StatPanelBoundary";
import { useGetAllFunctionsSuspense } from "~/generated/api/function-management/function-management";
import { FunctionDtoStatus } from "~/generated/model/functionDtoStatus";
import type { ListFunctionsResponse } from "~/generated/model/listFunctionsResponse";

const activeDeployments = (data: ListFunctionsResponse) =>
	(data.functions ?? []).filter((f) => f.status === FunctionDtoStatus.ACTIVE)
		.length;

function ActiveDeploymentsStatPanelContent({ ncaId }: { ncaId: string }) {
	const { data: count } = useGetAllFunctionsSuspense(ncaId, undefined, {
		query: { select: activeDeployments },
	});

	return (
		<StatPanel
			attributes={{ Value: { className: "text-brand" } }}
			value={count}
		>
			<Link
				search={{
					filters: [{ id: "status", value: [FunctionDtoStatus.ACTIVE] }],
				}}
				to="/functions"
				viewTransition
			>
				Active deployments
			</Link>
		</StatPanel>
	);
}

export function ActiveDeploymentsStatPanel({ ncaId }: { ncaId: string }) {
	return (
		<StatPanelBoundary>
			<ActiveDeploymentsStatPanelContent ncaId={ncaId} />
		</StatPanelBoundary>
	);
}
