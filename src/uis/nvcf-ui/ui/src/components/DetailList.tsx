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
	Button,
	KeyValueGroup,
	Popover,
	Stack,
} from "@nvidia/foundations-react-core";
import clsx from "clsx";
import { Info } from "lucide-react";
import type { ReactNode } from "react";
import { NotProvided } from "~/components/NotProvided";

export type DetailListItem = {
	label: string;
	value?: ReactNode;
	tooltip?: ReactNode;
};

type DetailListProps = {
	className?: string;
	items: DetailListItem[];
};

function renderValue(value: ReactNode) {
	if (value === null || value === undefined || value === "") {
		return <NotProvided />;
	}
	if (Array.isArray(value)) {
		const items = value.filter(
			(v): v is string | number =>
				typeof v === "string" || typeof v === "number",
		);
		if (items.length === 0) return <NotProvided />;
		return (
			<Stack gap="1.5">
				{items.map((item) => (
					<span key={item}>{item}</span>
				))}
			</Stack>
		);
	}
	return value;
}

function renderLabel({ label, tooltip }: DetailListItem) {
	if (!tooltip) return label;
	return (
		<>
			{label}
			<Popover slotContent={tooltip}>
				<Button
					aria-label={`More information about ${label}`}
					kind="tertiary"
					size="tiny"
				>
					<Info size="1em" />
				</Button>
			</Popover>
		</>
	);
}

export function DetailList({ className, items }: DetailListProps) {
	return (
		<KeyValueGroup
			className={clsx(
				"[&>.nv-key-value-group-item--orientation-horizontal]:gap-x-4",
				className,
			)}
			items={items.map((item) => ({
				id: item.label,
				slotLabel: renderLabel(item),
				slotValue: renderValue(item.value),
			}))}
		/>
	);
}
