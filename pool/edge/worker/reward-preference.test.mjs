import assert from "node:assert/strict";
import { sign, etc } from "@noble/secp256k1";
import { keccak_256 } from "@noble/hashes/sha3";
import { evmAddress } from "./treasury.js";
import { rewardChoices, rewardPreference } from "./reward-preference.js";

const key = "01".padStart(64, "0");
const address = evmAddress(key).toLowerCase();
const other = evmAddress("02".padStart(64, "0")).toLowerCase();
const data = new Map([["reward." + address, "chips"]]); // pre-fix data has no authorization
let tail = Promise.resolve();
const storage = {
  get: async (k) => Array.isArray(k)
    ? new Map(k.filter((x) => data.has(x)).map((x) => [x, data.get(x)]))
    : data.get(k),
  put: async (k, v) => { data.set(k, v); },
  transaction: (run) => {
    const next = tail.then(() => run(storage));
    tail = next.catch(() => {});
    return next;
  },
};

const base = "https://pool.test/reward";
const handle = (request, scope = "test-pool") => rewardPreference(request, storage, scope);
async function challenge(asset) {
  const r = await handle(new Request(base + "?" + new URLSearchParams({ address, asset })));
  assert.equal(r.status, 200);
  return r.json();
}
function walletSign(text) {
  const bytes = new TextEncoder().encode(text);
  const digest = keccak_256(new TextEncoder().encode("\x19Ethereum Signed Message:\n" + bytes.length + text));
  const sig = sign(digest, key);
  return "0x" + sig.toCompactHex() + etc.bytesToHex(Uint8Array.of(sig.recovery + 27));
}
const submit = (body, scope) => handle(new Request(base, {
  method: "POST", body: JSON.stringify(body),
}), scope);

assert.deepEqual(await rewardChoices(storage, [address]), new Map());
const set = await challenge("nvda");
assert.equal(data.size, 1, "issuing a challenge does not change storage");
const update = { address, asset: "nvda", revision: set.revision, expires: set.expires, signature: walletSign(set.message) };
assert.equal((await submit({ ...update, signature: undefined })).status, 403);
assert.equal((await submit({ ...update, asset: "glados" })).status, 403);
assert.equal((await submit({ ...update, asset: "unknown" })).status, 400);
assert.equal((await submit({ ...update, address: other })).status, 403);
assert.equal((await submit({ ...update, expires: Date.now() - 1 })).status, 400);
assert.equal((await submit(update, "another-pool")).status, 403);
assert.deepEqual(await rewardChoices(storage, [address, other]), new Map());

const results = await Promise.all([submit(update), submit(update)]);
assert.deepEqual(results.map((r) => r.status).sort(), [200, 409]);
assert.deepEqual(await rewardChoices(storage, [address, other]), new Map([[address, "nvda"]]));

const back = await challenge("glados");
assert.equal((await submit({
  address, asset: "glados", revision: back.revision, expires: back.expires, signature: walletSign(back.message),
})).status, 200);
assert.equal((await submit(update)).status, 409, "resetting cannot revive a prior signature");
assert.deepEqual(await rewardChoices(storage, [address]), new Map([[address, "glados"]]));
console.log("Signed reward preferences: authorization, scope, expiration, replay and reset passed");
