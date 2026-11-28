// Daily limits reset at midnight UTC; visitors are told the time in Turkey (Europe/Istanbul).

const TURKEY = "Europe/Istanbul";

// Next UTC midnight as an instant.
export function nextReset(now: Date = new Date()): Date {
  return new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() + 1));
}

// "03:00": the reset time on a Turkish clock.
export function resetClock(now: Date = new Date()): string {
  return new Intl.DateTimeFormat("tr-TR", { hour: "2-digit", minute: "2-digit", timeZone: TURKEY }).format(
    nextReset(now),
  );
}

// "yarın sabah 03:00'te" in Turkey, or "bugün 03:00'te" when it is still before 03:00 there.
export function resetPhrase(now: Date = new Date()): string {
  const day = (d: Date) => new Intl.DateTimeFormat("en-CA", { timeZone: TURKEY }).format(d);
  const reset = nextReset(now);
  const clock = resetClock(now);
  const when = day(reset) === day(now) ? "bugün" : "yarın sabah";
  return `${when} ${clock}'te`;
}
