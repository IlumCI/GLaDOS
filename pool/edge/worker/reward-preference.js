import { Signature, etc } from "@noble/secp256k1";
import { keccak_256 } from "@noble/hashes/sha3";
import { MENU } from "./rewards.js";

const PREFIX = "signed-reward.";
const TTL_MS = 5 * 60_000;
const headers = {
  "access-control-allow-origin": "*",
  "access-control-allow-methods": "GET, POST, OPTIONS",
  "access-control-allow-headers": "content-type",
  "cache-control": "no-store",
};
const reply = (status, body) => Response.json(body, { status, headers });

function message(scope, address, asset, revision, expires) {
  return [
    "GLaDOS Pool: change mining payout asset",
    `Wallet: ${address}`,
    `Asset: ${asset}`,
    `Pool: ${scope}`,
    `Revision: ${revision}`,
    `Expires: ${new Date(expires).toISOString()}`,
  ].join("\n");
}

function signer(text, sig) {
  if (typeof sig !== "string" || !/^0x[0-9a-fA-F]{130}$/.test(sig)) return null;
  try {
    const bytes = etc.hexToBytes(sig.slice(2));
    const v = bytes[64] >= 27 ? bytes[64] - 27 : bytes[64];
    if (v !== 0 && v !== 1) return null;
    const enc = new TextEncoder();
    const body = enc.encode(text);
    const digest = keccak_256(etc.concatBytes(enc.encode(`\x19Ethereum Signed Message:\n${body.length}`), body));
    const pub = Signature.fromCompact(bytes.slice(0, 64)).addRecoveryBit(v).recoverPublicKey(digest).toRawBytes(false);
    return "0x" + etc.bytesToHex(keccak_256(pub.slice(1)).slice(-20));
  } catch {
    return null;
  }
}

export async function rewardPreference(request, storage, scope) {
  if (request.method === "OPTIONS") return new Response(null, { status: 204, headers });
  const query = new URL(request.url).searchParams;
  let input;
  if (request.method === "GET") input = { address: query.get("address"), asset: query.get("asset") };
  else if (request.method === "POST") {
    try { input = await request.json(); } catch {}
  } else return reply(405, { error: "Use GET or POST." });

  const { address: raw, asset } = input ?? {};
  if (typeof raw !== "string" || !/^0x[0-9a-fA-F]{40}$/.test(raw) ||
      typeof asset !== "string" || !Object.hasOwn(MENU, asset)) {
    return reply(400, { error: "Expected a wallet address and an asset from the reward menu." });
  }
  const address = raw.toLowerCase();
  const key = PREFIX + address;
  if (request.method === "GET") {
    const revision = (await storage.get(key))?.revision ?? 0;
    const expires = Date.now() + TTL_MS;
    return reply(200, { revision, expires, message: message(scope, address, asset, revision, expires) });
  }

  const { revision, expires, signature } = input;
  const fresh = () => expires > Date.now() && expires <= Date.now() + TTL_MS;
  if (!Number.isSafeInteger(revision) || revision < 0 || revision >= Number.MAX_SAFE_INTEGER ||
      !Number.isSafeInteger(expires) || !fresh()) {
    return reply(400, { error: "Request a fresh message to sign." });
  }
  if (signer(message(scope, address, asset, revision, expires), signature) !== address) {
    return reply(403, { error: "The signature does not authorize this wallet and asset." });
  }

  // Keep the revision even for GLADOS so setting the default cannot revive
  // an earlier signature. Checking and advancing it must be one storage operation.
  const saved = await storage.transaction(async (tx) => {
    if (((await tx.get(key))?.revision ?? 0) !== revision || !fresh()) return false;
    await tx.put(key, { asset, revision: revision + 1 });
    return true;
  });
  return saved ? reply(200, { asset }) : reply(409, { error: "Preference changed or expired. Request a fresh message to sign." });
}

export async function rewardChoices(storage, addresses) {
  const keys = [...new Set(addresses)].map((a) => PREFIX + a);
  const choices = new Map();
  for (let i = 0; i < keys.length; i += 128) {
    for (const [key, value] of await storage.get(keys.slice(i, i + 128))) {
      choices.set(key.slice(PREFIX.length), value.asset);
    }
  }
  return choices;
}
