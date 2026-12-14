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

import { Badge, type BadgeProps } from "@nvidia/foundations-react-core";
import {
	ChevronsDown,
	ChevronsUp,
	CircleCheck,
	CircleDashed,
	CircleMinus,
	CirclePause,
	CircleX,
	type LucideIcon,
	OctagonX,
	Trash2,
} from "lucide-react";
import type { GetClusterResponse } from "~/generated/model/getClusterResponse";
import { GetClusterResponseStatus } from "~/generated/model/getClusterResponseStatus";
import { toTitleCase } from "~/utils/formatters";

type StatusConfig = {
	color: BadgeProps["color"];
	icon: LucideIcon;
	label?: string;
};

const statusConfig: Record<
	NonNullable<GetClusterResponse["status"]>,
	StatusConfig
> = {
	[GetClusterResponseStatus.READY]: { color: "green", icon: CircleCheck },
	[GetClusterResponseStatus.CORDON]: {
		color: "blue",
		icon: ChevronsUp,
		label: "Maintenance",
	},
	[GetClusterResponseStatus.CORDON_AND_DRAIN]: {
		color: "blue",
		icon: ChevronsUp,
		label: "Maintenance",
	},
	[GetClusterResponseStatus.NOT_READY]: {
		color: "gray",
		icon: CircleDashed,
		label: "Pending",
	},
	[GetClusterResponseStatus.UNHEALTHY]: {
		color: "purple",
		icon: ChevronsDown,
		label: "No Contact",
	},
	[GetClusterResponseStatus.ABANDONED]: {
		color: "red",
		icon: OctagonX,
		label: "Unavailable",
	},
	// Not emitted by SIS or ICMS; kept so an unexpected value still renders.
	[GetClusterResponseStatus.PAUSED]: { color: "blue", icon: CirclePause },
	[GetClusterResponseStatus.FAILED]: { color: "red", icon: CircleX },
	[GetClusterResponseStatus.DELETED]: { color: "gray", icon: Trash2 },
};

const fallbackConfig: StatusConfig = { color: "gray", icon: CircleMinus };

export function getStatusDisplay(
	status: NonNullable<GetClusterResponse["status"]>,
) {
	const config = Object.hasOwn(statusConfig, status)
		? statusConfig[status]
		: fallbackConfig;
	return { ...config, label: config.label ?? toTitleCase(status) };
}

export function getStatusLabel(
	status: NonNullable<GetClusterResponse["status"]>,
) {
	return getStatusDisplay(status).label;
}

export function StatusBadge({
	status = GetClusterResponseStatus.NOT_READY,
}: {
	status?: GetClusterResponse["status"];
}) {
	const { color, icon: Icon, label } = getStatusDisplay(status);
	return (
		<Badge color={color} kind="outline">
			<Icon size={12} />
			{label}
		</Badge>
	);
}
