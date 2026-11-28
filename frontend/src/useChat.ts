import { useCallback, useEffect, useRef, useState } from "react";
import { deleteConversation, getConversation, listConversations, type Conversation } from "./api.ts";
import { fromResult, fromStored, newKey, type AssistantMessage, type ChatMessage } from "./messages.ts";
import { streamChat } from "./sse.ts";

// The open conversation lives in the URL hash (#k=12) so a page reload reopens it.
function hashConversation(): number | null {
  const match = /^#k=(\d+)$/.exec(window.location.hash);
  return match ? Number(match[1]) : null;
}

function writeHash(id: number | null) {
  const hash = id === null ? "" : `#k=${id}`;
  if (window.location.hash !== hash) {
    history.replaceState(null, "", hash || window.location.pathname);
  }
}

export function useChat(scope: () => number[] | null) {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState<number | null>(hashConversation);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const controller = useRef<AbortController | null>(null);

  const refreshConversations = useCallback(async () => {
    try {
      setConversations(await listConversations());
    } catch {
      // The health banner already reports an unreachable server.
    }
  }, []);

  const open = useCallback(async (id: number | null) => {
    setActiveId(id);
    writeHash(id);
    setLoadError(null);
    if (id === null) {
      setMessages([]);
      return;
    }
    try {
      const conversation = await getConversation(id);
      setMessages(conversation.mesajlar.map(fromStored));
    } catch (err) {
      setMessages([]);
      setLoadError(err instanceof Error ? err.message : "Konuşma açılamadı.");
      setActiveId(null);
      writeHash(null);
    }
  }, []);

  useEffect(() => {
    refreshConversations();
    const initial = hashConversation();
    if (initial !== null) open(initial);
  }, [refreshConversations, open]);

  const update = (key: string, patch: Partial<AssistantMessage>) =>
    setMessages((list) =>
      list.map((m) => (m.key === key && m.role === "assistant" ? { ...m, ...patch } : m)),
    );

  const ask = useCallback(
    async (question: string) => {
      const key = newKey();
      const abort = new AbortController();
      controller.current = abort;
      setStreaming(true);
      setMessages((list) => [
        ...list,
        { key: newKey(), role: "user", content: question },
        { key, role: "assistant", content: "", status: null, sources: [], sourceless: false, note: null, streaming: true },
      ]);

      let finished = false;
      try {
        await streamChat({ soru: question, konusma_id: activeId, belge_idleri: scope() }, abort.signal, (event) => {
          switch (event.tip) {
            case "baslangic":
              setActiveId(event.konusma_id);
              writeHash(event.konusma_id);
              refreshConversations();
              break;
            case "durum":
              update(key, { status: event.durum });
              break;
            case "parca":
              setMessages((list) =>
                list.map((m) => (m.key === key && m.role === "assistant" ? { ...m, content: m.content + event.metin } : m)),
              );
              break;
            case "son":
              finished = true;
              setMessages((list) => list.map((m) => (m.key === key ? fromResult(key, event.sonuc) : m)));
              break;
          }
        });
        if (!finished) {
          update(key, { status: "baglanti", content: "Cevap yarıda kesildi. Sunucu kayıtlarına bakın.", streaming: false });
        }
      } catch (err) {
        if (abort.signal.aborted) {
          update(key, { status: "durduruldu", content: "", sources: [], streaming: false });
        } else {
          update(key, {
            status: "baglanti",
            content: err instanceof Error ? err.message : "Soru gönderilemedi.",
            streaming: false,
          });
        }
      } finally {
        controller.current = null;
        setStreaming(false);
        refreshConversations();
      }
    },
    [activeId, scope, refreshConversations],
  );

  const stop = useCallback(() => controller.current?.abort(), []);

  const remove = useCallback(
    async (id: number) => {
      try {
        await deleteConversation(id);
      } catch {
        // Already gone or server down; the refreshed list shows the truth.
      }
      if (id === activeId) open(null);
      refreshConversations();
    },
    [activeId, open, refreshConversations],
  );

  return { conversations, activeId, messages, streaming, loadError, open, ask, stop, remove, refresh: refreshConversations };
}
