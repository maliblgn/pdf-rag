import { useEffect, useRef, type ReactNode } from "react";
import type { AssistantMessage, ChatMessage } from "../messages.ts";
import AnswerBlock from "./AnswerBlock.tsx";
import type { OpenSource } from "./SourceCards.tsx";

interface Props {
  messages: ChatMessage[];
  empty: ReactNode;
  renderSources: (message: AssistantMessage) => ReactNode;
  onOpenSource?: (source: OpenSource) => void;
}

// Stay pinned to the bottom while an answer streams, unless the reader scrolled up.
const PIN_THRESHOLD_PX = 120;

export default function ChatView({ messages, empty, renderSources, onOpenSource }: Props) {
  const scroller = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);

  useEffect(() => {
    const el = scroller.current;
    if (el && pinned.current) el.scrollTop = el.scrollHeight;
  }, [messages]);

  return (
    <div
      ref={scroller}
      onScroll={(e) => {
        const el = e.currentTarget;
        pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < PIN_THRESHOLD_PX;
      }}
      // `relative` keeps absolutely placed children (screen-reader text) inside the scroll area;
      // otherwise they stretch the whole page and it scrolls.
      className="relative min-h-0 flex-1 overflow-y-auto"
    >
      {messages.length === 0 ? (
        <div className="flex min-h-full items-center justify-center px-6 py-8">{empty}</div>
      ) : (
        <ol className="mx-auto w-full max-w-3xl space-y-7 px-4 py-6 sm:px-6 sm:py-8" data-testid="messages" aria-live="polite">
          {messages.map((m) =>
            m.role === "user" ? (
              <li key={m.key} className="flex justify-end">
                <p
                  data-testid="question"
                  className="max-w-[min(60ch,85%)] whitespace-pre-wrap rounded-2xl rounded-br-md bg-raised px-4 py-2.5"
                >
                  {m.content}
                </p>
              </li>
            ) : (
              <li key={m.key}>
                <AnswerBlock message={m} onOpenSource={onOpenSource}>{renderSources(m)}</AnswerBlock>
              </li>
            ),
          )}
        </ol>
      )}
    </div>
  );
}
