/* Part of audio-insight
 *
 * SPDX-FileCopyrightText: 2026 Jamie Bullock
 * SPDX-License-Identifier: Zlib
 */

import "./style.css";

const app = document.querySelector<HTMLElement>("#app")!;
app.innerHTML = `
  <h1>audio-insight</h1>
  <p>How much new open-source audio software appears on GitHub, how much attention it gets, and how long it stays active.</p>
  <p>Work in progress: no data is published yet.</p>
`;
