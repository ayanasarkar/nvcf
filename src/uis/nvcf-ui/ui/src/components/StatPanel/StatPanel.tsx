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

import {
	Anchor,
	Flex,
	Panel,
	Skeleton,
	Stack,
	Text,
	type TextProps,
} from "@nvidia/foundations-react-core";
import type { ReactElement } from "react";
import { formatNumberCompact } from "~/utils/formatters";

export function StatPanel({
	value,
	total,
	attributes,
	children,
}: {
	value: number;
	total?: number;
	attributes?: { Value?: TextProps; Total?: TextProps };
	/** The label: one link element, such as a router `Link`. */
	children: ReactElement;
}) {
	return (
		<Panel>
			<Stack gap="density-md">
				<Flex align="baseline" gap="density-md">
					<Text kind="display/md" {...attributes?.Value}>
						{formatNumberCompact(value)}
					</Text>
					{total !== undefined && (
						<Text kind="label/regular/2xl" {...attributes?.Total}>
							of {formatNumberCompact(total)}
						</Text>
					)}
				</Flex>
				<Anchor asChild textKind="body/regular/lg">
					{children}
				</Anchor>
			</Stack>
		</Panel>
	);
}

export function StatPanelSkeleton() {
	return (
		<Panel aria-busy="true">
			<Stack gap="density-md">
				<Text kind="display/md">
					<Skeleton className="w-16" />
				</Text>
				<Text kind="body/regular/lg">
					<Skeleton className="w-44" />
				</Text>
			</Stack>
		</Panel>
	);
}
