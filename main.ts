// Nonogram solver for make.fun nonogram-solver-01 (program/v1, Node 22).
// Exact DP line solver + dirty-queue propagation + full DFS backtracking.
// Deterministic: work budgets by counters only, fixed iteration orders.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell states.
const UNK = 0, FIL = 1, EMP = 2;

// Work budgets (counted in line-solve calls), calibrated on practice.
let LINE_CAP = 0; // per puzzle, set from area
let GLOBAL_CAP = 0; // across all puzzles
const PROBE_DEPTH = 4; // probe inside DFS down to this depth
const PROBE_NODE_BUDGET = 6000; // line solves per in-search probe round

// ---------------------------------------------------------------- line DP
// Automaton states at position i: (b, r) where b = block index in progress
// (b == k means all blocks done) and r = run length of block b so far
// (0 = in the gap before block b). We flatten states: for block b, runs
// 0..len_b; plus one final state (k, 0). State id = offset[b] + r.

function buildAutomaton(clue) {
  const k = clue.length;
  const offset = new Array(k + 1);
  let n = 0;
  for (let b = 0; b < k; b++) { offset[b] = n; n += clue[b] + 1; }
  offset[k] = n; n += 1; // final state (k,0)
  // transitions: trans0[s], trans1[s] = next state or -1
  const t0 = new Int32Array(n).fill(-1);
  const t1 = new Int32Array(n).fill(-1);
  for (let b = 0; b < k; b++) {
    const len = clue[b];
    for (let r = 0; r <= len; r++) {
      const s = offset[b] + r;
      if (r === 0) t0[s] = offset[b]; // stay in gap
      else if (r === len) t0[s] = offset[b + 1]; // gap after block
      if (r < len) t1[s] = offset[b] + r + 1;
    }
  }
  t0[offset[k]] = offset[k]; // trailing empties
  const accept = new Uint8Array(n);
  accept[offset[k]] = 1;
  if (k > 0) accept[offset[k - 1] + clue[k - 1]] = 1; // last block ends at line end
  return { nStates: n, t0, t1, accept, start: offset[0] };
}

// Solve one line exactly. line: Int8Array of cell states (length n).
// Returns null on contradiction, else { forced: Int8Array (new states, UNK
// = unchanged), placements: capped count of valid placements }.
// Uses module-level scratch buffers (flat (n+1) x S tables) sized once.
const CAP_COUNT = 1000000000;
const MAXN = 256; // max line length handled by scratch (puzzles <= 70)
const MAXS = 320; // max automaton states (sum(len+1)+1 <= ~72 at n=70)
const scrFwd = new Uint8Array((MAXN + 1) * MAXS);
const scrBwd = new Uint8Array((MAXN + 1) * MAXS);
const scrCntA = new Float64Array(MAXS);
const scrCntB = new Float64Array(MAXS);
const scrFwdC = new Float64Array((MAXN + 1) * MAXS);
const scrBwdC = new Float64Array((MAXN + 1) * MAXS);
const scrForced = new Int8Array(MAXN);
const scrFilled = new Float64Array(MAXN);

function solveLine(line, auto) {
  const n = line.length;
  const S = auto.nStates;
  const { t0, t1, accept, start } = auto;
  const fwd = scrFwd, bwd = scrBwd;
  fwd.fill(0, 0, (n + 1) * S);
  bwd.fill(0, 0, (n + 1) * S);
  fwd[start] = 1;
  for (let i = 0; i < n; i++) {
    const c = line[i];
    const cur = i * S, nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!fwd[cur + s]) continue;
      if (c !== FIL && t0[s] >= 0) fwd[nxt + t0[s]] = 1;
      if (c !== EMP && t1[s] >= 0) fwd[nxt + t1[s]] = 1;
    }
  }
  let anyAccept = 0;
  const lastRow = n * S;
  for (let s = 0; s < S; s++) if (accept[s] && fwd[lastRow + s]) { bwd[lastRow + s] = 1; anyAccept = 1; }
  if (!anyAccept) return null;
  for (let i = n - 1; i >= 0; i--) {
    const c = line[i];
    const cur = i * S, nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      if (c !== FIL && t0[s] >= 0 && bwd[nxt + t0[s]]) { bwd[cur + s] = 1; continue; }
      if (c !== EMP && t1[s] >= 0 && bwd[nxt + t1[s]]) bwd[cur + s] = 1;
    }
  }
  if (!bwd[start]) return null;
  const forced = scrForced;
  forced.fill(0, 0, n);
  for (let i = 0; i < n; i++) {
    if (line[i] !== UNK) continue;
    let can0 = 0, can1 = 0;
    const cur = i * S, nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!fwd[cur + s] || !bwd[cur + s]) continue;
      if (t0[s] >= 0 && bwd[nxt + t0[s]]) can0 = 1;
      if (t1[s] >= 0 && bwd[nxt + t1[s]]) can1 = 1;
      if (can0 && can1) break;
    }
    if (!can0 && !can1) return null;
    if (can1 && !can0) forced[i] = FIL;
    else if (can0 && !can1) forced[i] = EMP;
  }
  // placement count via forward counting DP (capped)
  const cnt = scrCntA, cntNext = scrCntB;
  cnt.fill(0, 0, S);
  cnt[start] = 1;
  for (let i = 0; i < n; i++) {
    cntNext.fill(0, 0, S);
    const c = line[i];
    for (let s = 0; s < S; s++) {
      const v = cnt[s];
      if (!v) continue;
      if (c !== FIL && t0[s] >= 0) cntNext[t0[s]] = Math.min(CAP_COUNT, cntNext[t0[s]] + v);
      if (c !== EMP && t1[s] >= 0) cntNext[t1[s]] = Math.min(CAP_COUNT, cntNext[t1[s]] + v);
    }
    cnt.set(cntNext.subarray(0, S));
  }
  let placements = 0;
  for (let s = 0; s < S; s++) if (accept[s]) placements = Math.min(CAP_COUNT, placements + cnt[s]);
  if (placements === 0) return null;
  return { forced, placements };
}

// Per-cell filled-placement counts for the chosen branch line: returns
// Float64Array where entry i = number of valid placements with cell i
// filled (capped). Only called for fully consistent lines.
function filledCounts(line, auto) {
  const n = line.length;
  const S = auto.nStates;
  const { t0, t1, accept, start } = auto;
  const fwdC = scrFwdC, bwdC = scrBwdC;
  fwdC.fill(0, 0, (n + 1) * S);
  bwdC.fill(0, 0, (n + 1) * S);
  fwdC[start] = 1;
  for (let i = 0; i < n; i++) {
    const c = line[i];
    const cur = i * S, nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const v = fwdC[cur + s];
      if (!v) continue;
      if (c !== FIL && t0[s] >= 0) fwdC[nxt + t0[s]] = Math.min(CAP_COUNT, fwdC[nxt + t0[s]] + v);
      if (c !== EMP && t1[s] >= 0) fwdC[nxt + t1[s]] = Math.min(CAP_COUNT, fwdC[nxt + t1[s]] + v);
    }
  }
  const lastRow = n * S;
  for (let s = 0; s < S; s++) if (accept[s]) bwdC[lastRow + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const c = line[i];
    const cur = i * S, nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let v = 0;
      if (c !== FIL && t0[s] >= 0) v += bwdC[nxt + t0[s]];
      if (c !== EMP && t1[s] >= 0) v += bwdC[nxt + t1[s]];
      bwdC[cur + s] = Math.min(CAP_COUNT, v);
    }
  }
  const out = scrFilled;
  for (let i = 0; i < n; i++) {
    let tot = 0;
    const cur = i * S, nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      if (t1[s] >= 0) tot += fwdC[cur + s] * bwdC[nxt + t1[s]];
    }
    out[i] = Math.min(CAP_COUNT, tot);
  }
  return out;
}

// ---------------------------------------------------------------- puzzle
function parsePuzzle(text) {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const [w, h] = lines[0].split(/\s+/).map(Number);
  const rowClues = [];
  const colClues = [];
  for (let r = 0; r < h; r++) {
    const nums = lines[1 + r].split(/\s+/).map(Number);
    rowClues.push(nums.length === 1 && nums[0] === 0 ? [] : nums);
  }
  for (let c = 0; c < w; c++) {
    const nums = lines[1 + h + c].split(/\s+/).map(Number);
    colClues.push(nums.length === 1 && nums[0] === 0 ? [] : nums);
  }
  return { w, h, rowClues, colClues };
}

function verify(grid, P) {
  const { w, h, rowClues, colClues } = P;
  const check = (cells, clue) => {
    const runs = [];
    let run = 0;
    for (const v of cells) {
      if (v === FIL) run++;
      else if (run > 0) { runs.push(run); run = 0; }
    }
    if (run > 0) runs.push(run);
    if (runs.length !== clue.length) return false;
    for (let i = 0; i < runs.length; i++) if (runs[i] !== clue[i]) return false;
    return true;
  };
  for (let r = 0; r < h; r++) {
    const cells = [];
    for (let c = 0; c < w; c++) cells.push(grid[r * w + c]);
    if (!check(cells, rowClues[r])) return false;
  }
  for (let c = 0; c < w; c++) {
    const cells = [];
    for (let r = 0; r < h; r++) cells.push(grid[r * w + c]);
    if (!check(cells, colClues[c])) return false;
  }
  return true;
}

// Propagate grid in place to a fixed point. Returns false on contradiction.
// stats.lineSolves incremented per line solve; lineCounts updated per line.
// initRow/initCol: index of the single initially-dirty row/column, or -1
// for "all lines dirty" (root). Incremental: only affected lines re-solve.
function propagate(grid, P, rowAutos, colAutos, stats, rowCounts, colCounts, initRow, initCol) {
  const { w, h } = P;
  const rowQ = new Uint8Array(h);
  const colQ = new Uint8Array(w);
  let pending = 0;
  if (initRow === -1) { rowQ.fill(1); pending += h; } else if (initRow >= 0) { rowQ[initRow] = 1; pending += 1; }
  if (initCol === -1) { colQ.fill(1); pending += w; } else if (initCol >= 0) { colQ[initCol] = 1; pending += 1; }
  const lineBuf = new Int8Array(Math.max(w, h));
  while (pending > 0) {
    // rows first, then columns, fixed order
    for (let r = 0; r < h; r++) {
      if (!rowQ[r]) continue;
      rowQ[r] = 0; pending--;
      for (let c = 0; c < w; c++) lineBuf[c] = grid[r * w + c];
      const res = solveLine(lineBuf.subarray(0, w), rowAutos[r]);
      stats.lineSolves++;
      if (res === null) return false;
      rowCounts[r] = res.placements;
      for (let c = 0; c < w; c++) {
        const f = res.forced[c];
        if (f !== UNK && grid[r * w + c] === UNK) {
          grid[r * w + c] = f;
          if (!colQ[c]) { colQ[c] = 1; pending++; }
        }
      }
    }
    for (let c = 0; c < w; c++) {
      if (!colQ[c]) continue;
      colQ[c] = 0; pending--;
      for (let r = 0; r < h; r++) lineBuf[r] = grid[r * w + c];
      const res = solveLine(lineBuf.subarray(0, h), colAutos[c]);
      stats.lineSolves++;
      if (res === null) return false;
      colCounts[c] = res.placements;
      for (let r = 0; r < h; r++) {
        const f = res.forced[r];
        if (f !== UNK && grid[r * w + c] === UNK) {
          grid[r * w + c] = f;
          if (!rowQ[r]) { rowQ[r] = 1; pending++; }
        }
      }
    }
  }
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) n++;
  return n;
}

// One probing round: for candidate unknown cells (ordered by fewest
// placements in their row/column, tie-break by cell index), test both
// values with propagation on copies. If one value contradicts, the other
// is forced on the real grid. If both survive, cells set identically in
// both copies are forced on the real grid. Stops when stats.lineSolves
// reaches budget. Returns { ok, progress } — ok=false means the real
// grid itself is contradictory.
function probeRound(grid, P, rowAutos, colAutos, stats, rowCounts, colCounts, budget) {
  const { w, h } = P;
  const cands = [];
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      if (grid[r * w + c] !== UNK) continue;
      cands.push({ idx: r * w + c, r, c, key: Math.min(rowCounts[r], colCounts[c]) });
    }
  }
  cands.sort((a, b) => a.key - b.key || a.idx - b.idx);
  let progress = false;
  for (const cand of cands) {
    if (stats.lineSolves >= budget) break;
    if (grid[cand.idx] !== UNK) continue;
    const gF = grid.slice(); gF[cand.idx] = FIL;
    const okF = propagate(gF, P, rowAutos, colAutos, stats, rowCounts.slice(), colCounts.slice(), cand.r, cand.c);
    const gE = grid.slice(); gE[cand.idx] = EMP;
    const okE = propagate(gE, P, rowAutos, colAutos, stats, rowCounts.slice(), colCounts.slice(), cand.r, cand.c);
    if (!okF && !okE) return { ok: false, progress };
    if (!okF || !okE) {
      grid[cand.idx] = okF ? FIL : EMP;
      if (!propagate(grid, P, rowAutos, colAutos, stats, rowCounts, colCounts, cand.r, cand.c)) return { ok: false, progress };
      progress = true;
      continue;
    }
    // both survive: keep the intersection of forced cells
    let changed = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNK && gF[i] !== UNK && gF[i] === gE[i]) { grid[i] = gF[i]; changed = true; }
    }
    if (changed) {
      if (!propagate(grid, P, rowAutos, colAutos, stats, rowCounts, colCounts, -1, -1)) return { ok: false, progress };
      progress = true;
    }
  }
  return { ok: true, progress };
}

// DFS search. Returns solved grid or null. Mutates nothing outside copies.
// rowCounts/colCounts carry placement counts from the parent's fixed point;
// only the branch cell's row and column start dirty.
function search(grid, P, rowAutos, colAutos, stats, rowCounts, colCounts, dirtyRow, dirtyCol, depth) {
  const { w, h } = P;
  if (!propagate(grid, P, rowAutos, colAutos, stats, rowCounts, colCounts, dirtyRow, dirtyCol)) return null;
  stats.nodes++;
  if (countUnknown(grid) === 0) return verify(grid, P) ? grid : null;
  // shallow probing: collapse the subtree before branching
  if (depth <= PROBE_DEPTH) {
    const res = probeRound(grid, P, rowAutos, colAutos, stats, rowCounts, colCounts, stats.lineSolves + PROBE_NODE_BUDGET);
    if (!res.ok) return null;
    if (countUnknown(grid) === 0) return verify(grid, P) ? grid : null;
  }
  if (stats.lineSolves > LINE_CAP || stats.globalSolves + stats.lineSolves > GLOBAL_CAP) {
    stats.capped = true;
    return null;
  }
  // choose branch line: fewest placements > 1; tie-break rows before cols, lowest index
  let bestIsRow = true, bestIdx = -1, bestCount = Infinity;
  for (let r = 0; r < h; r++) {
    if (rowCounts[r] > 1 && rowCounts[r] < bestCount) { bestCount = rowCounts[r]; bestIdx = r; bestIsRow = true; }
  }
  for (let c = 0; c < w; c++) {
    if (colCounts[c] > 1 && colCounts[c] < bestCount) { bestCount = colCounts[c]; bestIdx = c; bestIsRow = false; }
  }
  if (bestIdx < 0) return null; // all lines unique but unknowns remain: inconsistent state guard
  // extract line, pick cell maximizing min(filled, total-filled), tie-break lowest position
  const len = bestIsRow ? w : h;
  const line = new Int8Array(len);
  for (let i = 0; i < len; i++) line[i] = bestIsRow ? grid[bestIdx * w + i] : grid[i * w + bestIdx];
  const auto = bestIsRow ? rowAutos[bestIdx] : colAutos[bestIdx];
  const fc = filledCounts(line, auto);
  const total = bestCount;
  let cellPos = -1, cellScore = -1, cellFilled = 0;
  for (let i = 0; i < len; i++) {
    if (line[i] !== UNK) continue;
    const f = fc[i];
    const score = Math.min(f, total - f);
    if (score > cellScore) { cellScore = score; cellPos = i; cellFilled = f; }
  }
  if (cellPos < 0) return null;
  const cellIdx = bestIsRow ? bestIdx * w + cellPos : cellPos * w + bestIdx;
  const branchRow = bestIsRow ? bestIdx : cellPos;
  const branchCol = bestIsRow ? cellPos : bestIdx;
  const first = cellFilled * 2 >= total ? FIL : EMP; // majority value first
  const second = first === FIL ? EMP : FIL;
  for (const val of [first, second]) {
    const copy = grid.slice();
    copy[cellIdx] = val;
    const solved = search(copy, P, rowAutos, colAutos, stats, rowCounts.slice(), colCounts.slice(), branchRow, branchCol, depth + 1);
    if (solved) return solved;
    if (stats.capped) return null;
  }
  return null;
}

function solvePuzzle(P, stats) {
  const { w, h, rowClues, colClues } = P;
  const rowAutos = rowClues.map(buildAutomaton);
  const colAutos = colClues.map(buildAutomaton);
  const grid = new Int8Array(w * h); // all UNK
  // root propagation for the fallback partial grid
  const rootGrid = grid.slice();
  const rc = new Float64Array(h).fill(1);
  const cc = new Float64Array(w).fill(1);
  const rootStats = { lineSolves: 0, nodes: 0, capped: false, globalSolves: stats.globalSolves };
  const rootOk = propagate(rootGrid, P, rowAutos, colAutos, rootStats, rc, cc, -1, -1);
  stats.lineSolves += rootStats.lineSolves;
  if (!rootOk) return grid; // no solution exists under clues; emit blanks
  if (countUnknown(rootGrid) === 0) return rootGrid;
  // root probing rounds: spend up to 60% of the per-puzzle budget collapsing
  // the search space before DFS
  const probeBudget = Math.floor(LINE_CAP * 0.6);
  for (let round = 0; round < 10; round++) {
    if (stats.lineSolves >= probeBudget) break;
    const res = probeRound(rootGrid, P, rowAutos, colAutos, stats, rc, cc, probeBudget);
    if (!res.ok) return grid;
    if (countUnknown(rootGrid) === 0) return rootGrid;
    if (!res.progress) break;
  }
  const solved = search(rootGrid, P, rowAutos, colAutos, stats, rc, cc, -2, -2, 0);
  return solved ?? rootGrid;
}

function gridToText(grid, P) {
  const { w, h } = P;
  const rows = [];
  for (let r = 0; r < h; r++) {
    let s = '';
    for (let c = 0; c < w; c++) s += grid[r * w + c] === FIL ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// ---------------------------------------------------------------- main
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => {
  const P = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  return { id, P, area: P.w * P.h };
});
// smallest first so cheap puzzles are banked; fixed tie-break by id
puzzles.sort((a, b) => a.area - b.area || (a.id < b.id ? -1 : 1));

GLOBAL_CAP = 280000; // total line solves across all puzzles (~20s local)
const stats = { lineSolves: 0, nodes: 0, capped: false, globalSolves: 0 };

for (let pi = 0; pi < puzzles.length; pi++) {
  const { id, P, area } = puzzles[pi];
  // per-puzzle cap scaled by area, bounded by the remaining global budget
  // minus a small reserve per later puzzle (root propagation + token effort)
  const remaining = Math.max(0, GLOBAL_CAP - stats.globalSolves);
  const reserve = 1500 * (puzzles.length - pi - 1);
  LINE_CAP = Math.min(120 * area + 30000, Math.max(remaining - reserve, 2000));
  stats.lineSolves = 0;
  stats.nodes = 0;
  stats.capped = false;
  let grid;
  try {
    grid = solvePuzzle(P, stats);
  } catch (e) {
    // never lose the whole entry to one puzzle: emit a valid-format grid
    grid = new Int8Array(P.w * P.h);
    process.stderr.write(`${id} error fallback: ${e && e.message}\n`);
  }
  stats.globalSolves += stats.lineSolves;
  const ok = countUnknown(grid) === 0 && verify(grid, P);
  process.stderr.write(`${id} ${P.w}x${P.h} solved=${ok} nodes=${stats.nodes} lineSolves=${stats.lineSolves} capped=${stats.capped}\n`);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridToText(grid, P));
}
