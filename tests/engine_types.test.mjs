// engine.d.ts and the packages/three typings vs the JavaScript they describe: every solver member,
// step option and mesh field engine.js uses is declared (and nothing else), and the declared value
// exports are the runtime exports. tests/types/ type-checks the declarations themselves.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const read = (rel) => readFileSync(root + rel, "utf8");
const sorted = (iter) => [...new Set(iter)].sort();

const engineJs = read("engine.js");
const engineDts = read("engine.d.ts");

/** The body of `declare class|interface name { ... }` (members only, no nested braces). */
function declBody(dts, kind, name) {
  const start = dts.search(new RegExp(`(?:declare\\s+)?${kind}\\s+${name}\\s*\\{`));
  assert.ok(start >= 0, `${kind} ${name} not found`);
  let depth = 0;
  for (let i = dts.indexOf("{", start); i < dts.length; i++) {
    if (dts[i] === "{") depth++;
    else if (dts[i] === "}" && --depth === 0) return dts.slice(dts.indexOf("{", start) + 1, i);
  }
  throw new Error(`${name}: unbalanced braces`);
}

/** Member names declared at the top level of a class or interface body. */
function declaredMembers(body) {
  const noComments = body.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
  const names = [];
  let depth = 0;
  for (const line of noComments.split("\n")) {
    const m = depth === 0 && line.match(/^\s*(?:static\s+|readonly\s+|private\s+)*([A-Za-z_$][\w$]*)\s*[?:;(]/);
    if (m) names.push(m[1]);
    for (const ch of line) depth += ch === "(" || ch === "{" ? 1 : ch === ")" || ch === "}" ? -1 : 0;
  }
  return names;
}

const solverBody = declBody(engineDts, "class", "TinyNedoWebGPUSolver");

test("engine.d.ts declares exactly the members of TinyNedoWebGPUSolver in engine.js", () => {
  const fields = [...engineJs.matchAll(/\bthis\.([A-Za-z_$][\w$]*)\s*=(?!=)/g)].map((m) => m[1]);
  const methods = [...engineJs.matchAll(/^ {2}(?:static\s+)?(?:async\s+)?([A-Za-z_$][\w$]*)\s*\(/gm)]
    .map((m) => m[1])
    .filter((name) => name !== "constructor");
  assert.ok(fields.includes("facesBuf") && methods.includes("encodeStep") && methods.includes("load"));
  assert.deepEqual(sorted(declaredMembers(solverBody).filter((n) => n !== "constructor")), sorted([...fields, ...methods]));
});

test("TinyNedoStepOptions has exactly the step options engine.js reads", () => {
  // The constructor and load() options are declared inline with them.
  const ctorOpts = ["hasF16", "hasSubgroups", "pairsPerElement"];
  const loadOpts = ["preferF16", "preferSubgroups", "pairsPerElement"];
  const read = [...engineJs.matchAll(/\bopts\.([A-Za-z_$][\w$]*)/g)].map((m) => m[1]);
  const stepOpts = read.filter((name) => !ctorOpts.includes(name) && !loadOpts.includes(name));
  assert.ok(stepOpts.includes("capsules") && stepOpts.includes("boxRot2"));
  assert.deepEqual(sorted(declaredMembers(declBody(engineDts, "interface", "TinyNedoStepOptions"))), sorted(stepOpts));
  const ctorDecl = solverBody.match(/constructor\(([\s\S]*?)\);/)[1];
  const loadDecl = solverBody.match(/static load\(([\s\S]*?)\):/)[1];
  for (const name of ctorOpts) assert.match(ctorDecl, new RegExp(`\\b${name}\\?:`), `constructor option ${name}`);
  for (const name of loadOpts) assert.match(loadDecl, new RegExp(`\\b${name}\\?:`), `load() option ${name}`);
});

test("TinyNedoMeshData declares exactly the mesh fields engine.js reads, plus numSupers and avgEdge", () => {
  // Produced by the mesh.js builders for other readers; the solver does not read them.
  const notReadBySolver = ["numSupers", "avgEdge"];
  const read = sorted([...engineJs.matchAll(/\bmesh\.([A-Za-z_$][\w$]*)/g)].map((m) => m[1]));
  assert.ok(read.includes("faces") && read.includes("superNeighbors"));
  assert.deepEqual(sorted(declaredMembers(declBody(engineDts, "interface", "TinyNedoMeshData"))), sorted([...read, ...notReadBySolver]));
});

/** Value (not type-only) exports declared in a .d.ts. */
function declaredValueExports(dts) {
  const names = [...dts.matchAll(/^export\s+declare\s+(?:const|let|function|class)\s+([A-Za-z_$][\w$]*)/gm)].map((m) => m[1]);
  for (const m of dts.matchAll(/^export\s+\{([^}]*)\}\s+from/gm)) {
    names.push(...m[1].split(",").map((s) => s.trim()).filter(Boolean));
  }
  return sorted(names);
}

test("packages/three typings declare exactly the runtime exports (src/index.js and dist/index.js)", async () => {
  const src = await import(new URL("../packages/three/src/index.js", import.meta.url));
  const dist = await import(new URL("../packages/three/dist/index.js", import.meta.url));
  assert.deepEqual(declaredValueExports(read("packages/three/src/index.d.ts")), sorted(Object.keys(src)));
  assert.deepEqual(declaredValueExports(read("packages/three/dist/index.d.ts")), sorted(Object.keys(dist)));
});

test("engine.d.ts, step_sequence.d.ts and uniforms.d.ts declare exactly the runtime exports", async () => {
  for (const name of ["engine", "step_sequence", "uniforms"]) {
    const mod = await import(new URL(`../${name}.js`, import.meta.url));
    assert.deepEqual(declaredValueExports(read(`${name}.d.ts`)), sorted(Object.keys(mod)), name);
  }
});
