// The update rule of src/model.py, written in plain JavaScript.
// State layout: a flat array of SIZE x SIZE cells with CH numbers each.

const SIZE = 72, CH = 16, HIDDEN = 128, IN = 3 * CH;

function decodeWeights(base64) {
  const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
  const all = new Float32Array(bytes.buffer);
  let at = 0;
  const take = (n) => all.subarray(at, (at += n));
  return { w1: take(HIDDEN * IN), b1: take(HIDDEN), w2: take(CH * HIDDEN), b2: take(CH) };
}

function makeSeed() {
  const x = new Float32Array(SIZE * SIZE * CH);
  const middle = (SIZE / 2) * SIZE + SIZE / 2;
  x.fill(1, middle * CH + 3, (middle + 1) * CH); // alpha and hidden on, RGB off
  return x;
}

// 1 where the cell or one of its 8 neighbours has alpha > 0.1.
function livingMask(x) {
  const mask = new Uint8Array(SIZE * SIZE);
  for (let r = 0; r < SIZE; r++) {
    for (let c = 0; c < SIZE; c++) {
      if (!(x[(r * SIZE + c) * CH + 3] > 0.1)) continue;
      for (let i = Math.max(r - 1, 0); i <= Math.min(r + 1, SIZE - 1); i++) {
        for (let j = Math.max(c - 1, 0); j <= Math.min(c + 1, SIZE - 1); j++) mask[i * SIZE + j] = 1;
      }
    }
  }
  return mask;
}

// Each cell sees, per channel: its value, the x slope and the y slope (Sobel / 8).
function perceive(x, r, c, seen) {
  seen.fill(0);
  let empty = true;
  for (let di = -1; di <= 1; di++) {
    const i = r + di;
    if (i < 0 || i >= SIZE) continue;
    for (let dj = -1; dj <= 1; dj++) {
      const j = c + dj;
      if (j < 0 || j >= SIZE) continue;
      const sx = (dj * (di === 0 ? 2 : 1)) / 8;
      const sy = (di * (dj === 0 ? 2 : 1)) / 8;
      const at = (i * SIZE + j) * CH;
      for (let k = 0; k < CH; k++) {
        const v = x[at + k];
        if (v === 0) continue;
        empty = false;
        if (di === 0 && dj === 0) seen[3 * k] += v;
        seen[3 * k + 1] += sx * v;
        seen[3 * k + 2] += sy * v;
      }
    }
  }
  return empty;
}

// The small network: 48 numbers in, 16 changes out.
function network(w, seen, hidden, delta) {
  for (let h = 0; h < HIDDEN; h++) {
    let sum = w.b1[h];
    for (let k = 0; k < IN; k++) sum += w.w1[h * IN + k] * seen[k];
    hidden[h] = sum > 0 ? sum : 0;
  }
  for (let k = 0; k < CH; k++) {
    let sum = w.b2[k];
    for (let h = 0; h < HIDDEN; h++) sum += w.w2[k * HIDDEN + h] * hidden[h];
    delta[k] = sum;
  }
}

// One step. fires(cell) says whether that cell updates this time.
function step(x, w, fires = () => Math.random() < 0.5) {
  const before = livingMask(x);
  const next = x.slice();
  const seen = new Float32Array(IN), hidden = new Float32Array(HIDDEN), delta = new Float32Array(CH);
  // A cell with nothing around it always gets the same change, so work it out once.
  const emptyDelta = new Float32Array(CH);
  network(w, new Float32Array(IN), hidden, emptyDelta);

  for (let r = 0; r < SIZE; r++) {
    for (let c = 0; c < SIZE; c++) {
      const cell = r * SIZE + c;
      if (!fires(cell)) continue;
      const empty = perceive(x, r, c, seen);
      if (!empty) network(w, seen, hidden, delta);
      const change = empty ? emptyDelta : delta;
      for (let k = 0; k < CH; k++) next[cell * CH + k] += change[k];
    }
  }

  // A cell survives only if it was alive both before and after the update.
  const after = livingMask(next);
  for (let cell = 0; cell < SIZE * SIZE; cell++) {
    if (!(before[cell] && after[cell])) next.fill(0, cell * CH, (cell + 1) * CH);
  }
  return next;
}

// Set every channel to zero wherever inside(column, row) is true.
function erase(x, inside) {
  for (let r = 0; r < SIZE; r++) {
    for (let c = 0; c < SIZE; c++) {
      if (inside(c, r)) x.fill(0, (r * SIZE + c) * CH, (r * SIZE + c + 1) * CH);
    }
  }
}

if (typeof module !== "undefined") module.exports = { SIZE, CH, decodeWeights, makeSeed, step, erase };
