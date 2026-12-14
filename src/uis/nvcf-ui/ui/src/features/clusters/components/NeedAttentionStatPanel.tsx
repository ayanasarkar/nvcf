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
import { clusterIssueStatuses } from "~/features/clusters/constants";
import { useGetClustersSuspense } from "~/generated/api/clusters/clusters";
import type { GetClusterResponse } from "~/generated/model/getClusterResponse";

const needsAttention = (clusters: GetClusterResponse[]) => ({
	total: clusters.length,
	count: clusters.filter((c) =>
		clusterIssueStatuses.some((s) => s === c.status),
	).length,
});

function NeedAttentionStatPanelContent({ ncaId }: { ncaId: string }) {
	const {
		data: { total, count },
	} = useGetClustersSuspense(ncaId, undefined, {
		query: { select: needsAttention },
	});

	return (
		<StatPanel
			attributes={{
				Value: {
					className: count > 0 ? "text-feedback-warning" : undefined,
				},
			}}
			total={total}
			value={count}
		>
			<Link
				search={{ filters: [{ id: "status", value: { group: "issues" } }] }}
				to="/clusters"
				viewTransition
			>
				Clusters need attention
			</Link>
		</StatPanel>
	);
}

export function NeedAttentionStatPanel({ ncaId }: { ncaId: string }) {
	return (
		<StatPanelBoundary>
			<NeedAttentionStatPanelContent ncaId={ncaId} />
		</StatPanelBoundary>
	);
}
