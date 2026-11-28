import { useLayoutEffect, useRef, useState, type FormEvent, type KeyboardEvent, type ReactNode } from "react";
import { useVoice } from "../voice.ts";
import Icon from "./Icon.tsx";

const MAX_QUESTION_CHARS = 2000;
const MAX_ROWS = 6;

interface Props {
  streaming: boolean;
  onSend: (question: string) => void;
  onStop: () => void;
  scope?: ReactNode;
}

export default function Composer({ streaming, onSend, onStop, scope }: Props) {
  const [text, setText] = useState("");
  const { pick } = useVoice();
  const area = useRef<HTMLTextAreaElement>(null);
  const question = text.trim();

  // Grow with the question up to a few lines, then scroll inside the box.
  useLayoutEffect(() => {
    const el = area.current;
    if (!el) return;
    el.style.height = "auto";
    const line = parseFloat(getComputedStyle(el).lineHeight) || 24;
    el.style.height = `${Math.min(el.scrollHeight, line * MAX_ROWS + 8)}px`;
  }, [text]);

  function submit(event?: FormEvent) {
    event?.preventDefault();
    if (!question || streaming) return;
    onSend(question);
    setText("");
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) submit(event);
  }

  return (
    <form
      onSubmit={submit}
      className="rounded-3xl border border-rule bg-raised px-3 py-2"
    >
      <div className="flex items-end gap-2">
        <label htmlFor="question" className="sr-only">Soru</label>
        <textarea
          id="question"
          ref={area}
          rows={1}
          value={text}
          maxLength={MAX_QUESTION_CHARS}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={onKeyDown}
          onFocus={(e) => {
            // iOS keeps the layout size when the keyboard opens; bring the box back into view.
            const el = e.currentTarget;
            if (window.matchMedia("(max-width: 767.98px)").matches) {
              setTimeout(() => el.scrollIntoView({ block: "end", behavior: "smooth" }), 300);
            }
          }}
          placeholder={pick("Belgelere bir soru sorun", "Belgelerine bir soru sor")}
          // The caret already shows where typing goes; the field draws no focus frame.
          className="min-h-10 flex-1 resize-none bg-transparent px-1.5 py-2 outline-none placeholder:text-muted focus-visible:outline-none"
        />
        {scope}
        {streaming ? (
          <button
            type="button"
            onClick={onStop}
            className="mb-0.5 flex h-9 items-center gap-1.5 rounded-full border border-rule bg-sheet px-3.5 text-sm font-medium hover:border-ink/40 max-md:h-11"
          >
            <Icon name="stop" className="size-3.5" />
            Durdur
          </button>
        ) : (
          <button
            type="submit"
            disabled={!question}
            aria-label="Sor"
            title="Sor (Enter)"
            className="mb-0.5 grid size-9 shrink-0 place-items-center rounded-full bg-accent text-on-accent hover:opacity-90 disabled:bg-rule disabled:text-muted max-md:size-11"
          >
            <Icon name="send" className="size-4.5" />
          </button>
        )}
      </div>
    </form>
  );
}
