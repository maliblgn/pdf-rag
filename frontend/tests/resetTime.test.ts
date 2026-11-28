import assert from "node:assert/strict";
import { test } from "node:test";
import { nextReset, resetClock, resetPhrase } from "../src/resetTime.ts";

test("limits reset at the next UTC midnight, shown on a Turkish clock", () => {
  const evening = new Date("2026-10-19T18:30:00Z"); // 21:30 in Turkey
  assert.equal(nextReset(evening).toISOString(), "2026-10-20T00:00:00.000Z");
  assert.equal(resetClock(evening), "03:00");
  assert.equal(resetPhrase(evening), "yarın sabah 03:00'te");
});

test("after midnight in Turkey but before the UTC reset it is still today", () => {
  const night = new Date("2026-10-19T22:30:00Z"); // 01:30 on the 20th in Turkey
  assert.equal(resetPhrase(night), "bugün 03:00'te");
});

test("the reset message never mentions UTC", () => {
  assert.ok(!resetPhrase(new Date("2026-10-19T10:00:00Z")).includes("UTC"));
});
