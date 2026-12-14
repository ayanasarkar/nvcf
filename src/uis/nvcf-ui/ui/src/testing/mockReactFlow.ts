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

import { vi } from "vitest";

class ResizeObserver {
	callback: ResizeObserverCallback;

	constructor(callback: ResizeObserverCallback) {
		this.callback = callback;
	}

	observe(target: Element) {
		setTimeout(() => {
			this.callback([{ target } as ResizeObserverEntry], this);
		}, 0);
	}

	unobserve() {}

	disconnect() {}
}

class DOMMatrixReadOnly {
	m22: number;

	constructor(transform: string) {
		const scale = transform?.match(/scale\(([1-9.])\)/)?.[1];
		this.m22 = scale !== undefined ? +scale : 1;
	}
}

let init = false;

export function mockReactFlow() {
	if (init) return;
	init = true;

	vi.stubGlobal("ResizeObserver", ResizeObserver);
	vi.stubGlobal("DOMMatrixReadOnly", DOMMatrixReadOnly);

	Object.defineProperties(HTMLElement.prototype, {
		offsetHeight: {
			get() {
				return Number.parseFloat(this.style.height) || 1;
			},
		},
		offsetWidth: {
			get() {
				return Number.parseFloat(this.style.width) || 1;
			},
		},
	});

	Object.defineProperty(SVGElement.prototype, "getBBox", {
		value: () => ({ x: 0, y: 0, width: 0, height: 0 }),
	});
}
