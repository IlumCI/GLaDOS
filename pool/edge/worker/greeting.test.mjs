import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";

// Load the real message listener without Cloudflare bindings or a WASM build.
const hooks = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === "cloudflare:sockets") {
      return { url: "data:text/javascript,export const connect = undefined", shortCircuit: true };
    }
    if (specifier.endsWith("/glados_edge.wasm")) {
      return { url: "data:text/javascript,export default null", shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
});
const { Pool } = await import("./worker.js");
hooks.deregister();

const hello = JSON.stringify({ method: "glados.hello", id: 7 });
const maxBytes = 128 * 1024;

async function socket(t, gateMin = 1n) {
  const listeners = new Map();
  const frames = [], closes = [], fed = [], dropped = [];
  const server = {
    accept() {},
    addEventListener: (type, callback) => listeners.set(type, callback),
    send: (frame) => frames.push(frame),
    close: (code) => closes.push(code),
  };
  globalThis.WebSocketPair = function () { return [{}, server]; };
  t.after(() => { delete globalThis.WebSocketPair; });
  t.mock.method(globalThis, "Response", function (_body, options) { return options; });
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const answer = Promise.withResolvers();
  const pool = Object.assign(Object.create(Pool.prototype), {
    core: {
      open: () => 1,
      line: (_id, line) => { fed.push(line); return { log: [], send: [] }; },
      close: (id) => dropped.push(id),
    },
    ctx: { waitUntil() {} }, gateMin, conns: new Map(), connAddr: new Map(), ups: [],
    gate: t.mock.fn(() => answer.promise), refreshRates() {}, arm() {}, save() {},
    noteReward() {}, noteConn() {}, tickUps() {}, log() {},
  });
  const request = new Request("https://example.test/mine", { headers: { Upgrade: "websocket" } });
  assert.equal((await pool.fetch(request)).status, 101);
  return {
    feed: (data) => listeners.get("message")({ data }), peerClose: listeners.get("close"),
    frames, closes, fed, dropped, answer, gate: pool.gate,
  };
}

test("pending input uses a cumulative UTF-8 and binary byte budget", async (t) => {
  const s = await socket(t);
  await s.feed("é".repeat(maxBytes / 2 - 1));
  await s.feed(new Uint8Array([32, 10]).buffer); // Blank bytes still count.
  assert.deepEqual(s.closes, []);
  await s.feed(" ");
  assert.deepEqual(s.closes, [1009]);
  assert.deepEqual(s.fed, []);
  assert.deepEqual(s.dropped, [1]);
});

test("the line limit still applies while the wallet check is pending", async (t) => {
  const s = await socket(t);
  const pending = s.feed(hello);
  await s.feed("x\n".repeat(255));
  assert.deepEqual(s.closes, []);
  await s.feed("extra");
  s.answer.resolve(null);
  await pending;
  assert.deepEqual(s.closes, [1009]);
  assert.deepEqual(s.fed, []);
});

test("a gated batch is replayed in order after one check", async (t) => {
  const s = await socket(t);
  await s.feed("before");
  const pending = s.feed(hello + "\nafter");
  await s.feed("during");
  assert.deepEqual(s.fed, []);
  assert.equal(s.gate.mock.callCount(), 1);
  s.answer.resolve(null);
  await pending;
  t.mock.timers.tick(30_000);
  await s.feed("admitted");
  assert.deepEqual(s.closes, []);
  assert.deepEqual(s.fed, ["before", hello, "after", "during", "admitted"]);
});

test("idle gated sockets expire", async (t) => {
  const idle = await socket(t);
  t.mock.timers.tick(30_000);
  assert.deepEqual(idle.closes, [1008]);
  assert.deepEqual(idle.dropped, [1]);
});

test("an expired wallet check cannot send a late refusal", async (t) => {
  const s = await socket(t);
  const pending = s.feed(hello);
  t.mock.timers.tick(30_000);
  s.answer.resolve("not a wallet");
  await pending;
  assert.deepEqual(s.closes, [1008]);
  assert.deepEqual(s.frames, []);
  assert.deepEqual(s.fed, []);
});

test("disconnect clears the deadline while a check is in flight", async (t) => {
  const s = await socket(t);
  const pending = s.feed(hello);
  s.peerClose();
  t.mock.timers.tick(30_000);
  s.answer.resolve(null);
  await pending;
  assert.deepEqual(s.dropped, [1]);
  assert.deepEqual(s.closes, []);
  assert.deepEqual(s.fed, []);
});

test("a disabled gate does not impose pending limits or a deadline", async (t) => {
  const s = await socket(t, 0n);
  t.mock.timers.tick(30_000);
  await s.feed("x\n".repeat(257));
  assert.deepEqual(s.closes, []);
  assert.equal(s.fed.length, 257);
  assert.equal(s.gate.mock.callCount(), 0);
});
