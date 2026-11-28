import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { deleteSession, getHealth, getSession, listDocuments, type DocumentInfo, type Health, type SessionInfo } from "./api.ts";
import ChatView from "./components/ChatView.tsx";
import Composer from "./components/Composer.tsx";
import ConversationList from "./components/ConversationList.tsx";
import DocumentPanel from "./components/DocumentPanel.tsx";
import HealthBanner from "./components/HealthBanner.tsx";
import Icon from "./components/Icon.tsx";
import Logo from "./components/Logo.tsx";
import LibraryDrawer from "./components/LibraryDrawer.tsx";
import LibraryRail, { readLibraryOpen, rememberLibraryOpen, startsNarrow } from "./components/LibraryRail.tsx";
import { PrivacyDialog, PrivacyNotice } from "./components/Privacy.tsx";
import { SessionBar, SessionFooter } from "./components/SessionBar.tsx";
import ScopeLine from "./components/ScopeLine.tsx";
import SourceCards, { type OpenSource } from "./components/SourceCards.tsx";
import { isPending } from "./documents.ts";
import { useTheme } from "./theme.ts";
import { usePhone } from "./usePhone.ts";
import { InformalVoice } from "./voice.ts";

// PDF.js is most of the bundle; load it only when a source is first opened.
const PdfPanel = lazy(() => import("./components/PdfPanel.tsx"));
const forgetPdf = (id: number) => import("./pdf.ts").then((m) => m.forgetPdf(id));
import { useChat } from "./useChat.ts";

const DOCUMENT_POLL_MS = 2000;
// A limit reached mid-question changes the counter at once, before the answer finishes.
const LIMIT_STATUSES = new Set(["soru_siniri", "kota_doldu", "yogun"]);
const HEALTH_POLL_MS = 10000;

export default function App() {
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [health, setHealth] = useState<Health | null>(null);
  const [unreachable, setUnreachable] = useState(false);
  const [selected, setSelected] = useState<Set<number>>(new Set());

  const selectedRef = useRef(selected);
  selectedRef.current = selected;
  const scope = useCallback(() => (selectedRef.current.size ? [...selectedRef.current] : null), []);
  const chat = useChat(scope);

  const refreshDocuments = useCallback(async () => {
    try {
      setDocuments(await listDocuments());
      setUnreachable(false);
    } catch {
      setUnreachable(true);
    }
  }, []);

  // Multi-user (public) mode shows limits, privacy notes and "delete now"; a local install never does.
  const [session, setSession] = useState<SessionInfo | null>(null);
  const refreshSession = useCallback(async () => {
    try {
      setSession(await getSession());
    } catch {
      // The health banner reports an unreachable server.
    }
  }, []);
  const multi = session?.mod === "multi" ? session : null;

  const refreshHealth = useCallback(async () => {
    try {
      setHealth(await getHealth());
      setUnreachable(false);
    } catch {
      setUnreachable(true);
    }
  }, []);

  useEffect(() => {
    refreshDocuments();
    refreshHealth();
    refreshSession();
    const timer = setInterval(refreshHealth, HEALTH_POLL_MS);
    return () => clearInterval(timer);
  }, [refreshDocuments, refreshHealth, refreshSession]);

  // Remaining questions change after every answer, the document count after every upload or delete.
  useEffect(() => {
    if (!chat.streaming) refreshSession();
  }, [chat.streaming, refreshSession]);
  const last = chat.messages[chat.messages.length - 1];
  const lastStatus = last?.role === "assistant" ? last.status : null;
  useEffect(() => {
    if (lastStatus && LIMIT_STATUSES.has(lastStatus)) refreshSession();
  }, [lastStatus, refreshSession]);
  const documentsChanged = useCallback(() => {
    refreshDocuments();
    refreshSession();
  }, [refreshDocuments, refreshSession]);

  // Poll only while something is being prepared; the list is otherwise static.
  const pending = documents.some(isPending);
  useEffect(() => {
    if (!pending) return;
    const timer = setInterval(refreshDocuments, DOCUMENT_POLL_MS);
    return () => clearInterval(timer);
  }, [pending, refreshDocuments]);

  // A selected document that was deleted or stopped being searchable leaves the scope.
  useEffect(() => {
    const searchable = new Set(documents.filter((d) => d.searchable).map((d) => d.id));
    setSelected((current) => {
      const kept = [...current].filter((id) => searchable.has(id));
      return kept.length === current.size ? current : new Set(kept);
    });
  }, [documents]);

  const toggle = (id: number) =>
    setSelected((current) => {
      const next = new Set(current);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });

  const ready = useMemo(() => documents.filter((d) => d.searchable), [documents]);

  const [openSource, setOpenSource] = useState<OpenSource | null>(null);
  const closeSource = useCallback(() => setOpenSource(null), []);

  // SQLite can hand a deleted document's id to the next upload, so cached PDFs of
  // documents that left the list are dropped.
  const knownIds = useRef<Set<number>>(new Set());
  useEffect(() => {
    const current = new Set(documents.map((d) => d.id));
    for (const id of knownIds.current) if (!current.has(id)) forgetPdf(id);
    knownIds.current = current;
  }, [documents]);

  const [theme, toggleTheme] = useTheme();
  const phone = usePhone();
  const [drawerOpen, setDrawerOpen] = useState(false);
  const closeDrawer = useCallback(() => setDrawerOpen(false), []);
  useEffect(() => {
    if (!phone) setDrawerOpen(false);
  }, [phone]);
  const [privacyOpen, setPrivacyOpen] = useState(false);

  const title = multi ? "PDF Soru-Cevap" : "Yerel PDF Soru-Cevap";
  useEffect(() => {
    document.title = title;
  }, [title]);

  async function deleteEverything() {
    await deleteSession();
    setOpenSource(null);
    setSelected(new Set());
    await chat.open(null);
    await Promise.all([refreshDocuments(), chat.refresh(), refreshSession()]);
  }
  // The library panel collapses to a narrow rail and widens back in place, pushing the chat
  // aside instead of covering it. A small window starts collapsed unless the reader chose otherwise.
  const [libraryOpen, setLibraryOpen] = useState(() => readLibraryOpen(!startsNarrow()));
  const railButton = useRef<HTMLButtonElement>(null);
  const collapseButton = useRef<HTMLButtonElement>(null);
  const setLibrary = useCallback((open: boolean) => {
    setLibraryOpen(open);
    rememberLibraryOpen(open);
    // Focus follows the control that replaced the one just used. Without preventScroll the
    // still-narrow box would scroll its content sideways to bring the button into view.
    requestAnimationFrame(() => (open ? collapseButton : railButton).current?.focus({ preventScroll: true }));
  }, []);

  const activeTitle = chat.conversations.find((c) => c.id === chat.activeId)?.title ?? null;

  const nextStep = multi
    ? ready.length
      ? "Sorunu aşağıya yaz; seçili belge yoksa hazır belgelerin hepsinde aranır."
      : documents.some(isPending)
        ? "Belgeler hazırlanıyor. Hazır olduklarında sorunu sorabilirsin."
        : phone
          ? "Başlamak için sol üstteki menüden bir PDF ekle."
          : "Başlamak için sol panelden bir PDF ekle."
    : ready.length
      ? "Sorunuzu aşağıya yazın; seçili belge yoksa hazır belgelerin hepsinde aranır."
      : documents.some(isPending)
        ? "Belgeler hazırlanıyor. Hazır olduklarında sorunuzu sorabilirsiniz."
        : phone
          ? "Başlamak için sol üstteki menüden bir PDF ekleyin."
          : "Başlamak için sol panelden bir PDF ekleyin.";

  const empty = (
    <div className="max-w-lg">
      <h2 className="text-center text-2xl font-semibold tracking-tight">
        {multi ? "PDF'lerine sor, cevabı kaynağıyla al" : "PDF'lerinize sorun, cevabı kaynağıyla alın"}
      </h2>
      <p className="mt-3 text-center text-muted">
        {/* One text node, so the local wording renders exactly as before. */}
        {multi
          ? "Belgelerini okuyup sorularına Türkçe cevap veren bir asistan. Her cevap, dayandığı satırları " +
            "belgenin kendisinden gösterir; böylece neye güvendiğini her zaman görürsün."
          : "Belgelerinizi okuyup sorularınıza Türkçe cevap veren yerel bir asistan. Her cevap, " +
            "dayandığı satırları belgenin kendisinden gösterir; böylece neye güvendiğinizi her zaman görürsünüz."}
      </p>
      <ul className="mx-auto mt-6 grid max-w-md gap-3 text-sm">
        {multi ? (
          <>
            <li className="flex items-start gap-3">
              <span className="mt-0.5 grid size-7 shrink-0 place-items-center rounded-full bg-accent-soft text-accent">
                <Icon name="lock" className="size-3.5" />
              </span>
              <span>
                <span className="font-medium">Yalnızca gereken kısım gider.</span>{" "}
                <span className="text-muted">
                  Sorunla ilgili bölümler cevap için Groq'a gönderilir; belgelerin {multi.silinme_saat} saat sonra silinir.
                </span>
              </span>
            </li>
            <li className="flex items-start gap-3">
              <span className="mt-0.5 grid size-7 shrink-0 place-items-center rounded-full bg-accent-soft text-accent">
                <Icon name="alert" className="size-3.5" />
              </span>
              <span>
                <span className="font-medium">Gizli belge yükleme.</span>{" "}
                <span className="text-muted">Kişisel veri ya da ticari sır içeren PDF'ler bu site için uygun değil.</span>
              </span>
            </li>
          </>
        ) : (
          <li className="flex items-start gap-3">
            <span className="mt-0.5 grid size-7 shrink-0 place-items-center rounded-full bg-accent-soft text-accent">
              <Icon name="lock" className="size-3.5" />
            </span>
            <span>
              <span className="font-medium">Bilgisayarınızda kalır.</span>{" "}
              <span className="text-muted">Belgeler, arama ve dil modeli bu makinede çalışır; internete bir şey gönderilmez.</span>
            </span>
          </li>
        )}
        <li className="flex items-start gap-3">
          <span className="mt-0.5 grid size-7 shrink-0 place-items-center rounded-full bg-accent-soft text-accent">
            <Icon name="file" className="size-3.5" />
          </span>
          <span>
            <span className="font-medium">Kaynağını gösterir.</span>{" "}
            <span className="text-muted">
              Cevaptaki numaralar belgeyi ve sayfayı işaret eder; tıklayınca PDF o sayfada açılır.
            </span>
          </span>
        </li>
        <li className="flex items-start gap-3">
          <span className="mt-0.5 grid size-7 shrink-0 place-items-center rounded-full bg-accent-soft text-accent">
            <Icon name="ban" className="size-3.5" />
          </span>
          <span>
            <span className="font-medium">Bilmediğini söyler.</span>{" "}
            <span className="text-muted">Belgelerde karşılığı olmayan soruda tahmin yürütmek yerine bunu açıkça belirtir.</span>
          </span>
        </li>
      </ul>
      <p className="mt-6 text-center text-sm text-muted">{nextStep}</p>
      {multi && (
        <p className="mt-2 text-center text-sm text-muted">
          En fazla {multi.belge_siniri} PDF, her biri {multi.max_upload_mb} MB ve {multi.max_sayfa} sayfaya kadar.
        </p>
      )}
      {chat.loadError && <p className="mt-3 text-center text-sm text-error">{chat.loadError}</p>}
    </div>
  );

  const documentPanel = (
    <DocumentPanel
      documents={documents}
      selected={selected}
      maxUploadMb={multi?.max_upload_mb ?? health?.documents.max_upload_mb ?? null}
      onToggle={toggle}
      onClear={() => setSelected(new Set())}
      onChanged={documentsChanged}
    />
  );
  const conversationList = (
    <ConversationList
      conversations={chat.conversations}
      activeId={chat.activeId}
      busy={chat.streaming}
      onOpen={(id) => {
        closeDrawer();
        chat.open(id);
      }}
      onNew={() => {
        closeDrawer();
        chat.open(null);
      }}
      onDelete={chat.remove}
    />
  );
  const sessionFooter = multi && (
    <SessionFooter session={multi} onDelete={deleteEverything} onPrivacy={() => setPrivacyOpen(true)} />
  );
  const headerButton = "rounded-lg p-2 text-muted hover:bg-sheet hover:text-ink max-md:grid max-md:size-11 max-md:place-items-center";

  return (
    <InformalVoice.Provider value={multi !== null}>
    <div className="flex h-full flex-col gap-2 p-2 max-md:gap-1.5 max-md:p-1.5">
      <header className="flex h-10 shrink-0 items-center gap-2 px-2 max-md:h-11 max-md:gap-1 max-md:px-0">
        {phone && (
          <button
            type="button"
            onClick={() => setDrawerOpen(true)}
            aria-label="Belgeler ve konuşmalar"
            aria-expanded={drawerOpen}
            aria-controls="library"
            data-testid="drawer-button"
            className={`${headerButton} relative`}
          >
            <Icon name="menu" className="size-5" />
            {documents.length > 0 && (
              <span className="absolute top-1.5 right-1 grid min-w-4 place-items-center rounded-full bg-accent px-1 text-[10px] leading-4 font-semibold text-on-accent tabular-nums">
                {documents.length}
              </span>
            )}
          </button>
        )}
        <h1 className="shrink-0 text-[15px] font-semibold tracking-tight">{title}</h1>
        {activeTitle && (
          <p className="hidden min-w-0 truncate text-sm text-muted sm:block" title={activeTitle}>
            <span aria-hidden="true" className="mx-1">/</span>
            {activeTitle}
          </p>
        )}
        {multi && (
          <button
            type="button"
            onClick={() => setPrivacyOpen(true)}
            title="Gizlilik"
            aria-label="Gizlilik"
            data-testid="privacy-button"
            className={`ml-auto ${headerButton}`}
          >
            <Icon name="info" className="size-[18px]" />
          </button>
        )}
        <button
          type="button"
          onClick={toggleTheme}
          title={theme === "dark" ? "Açık temaya geç" : "Koyu temaya geç"}
          aria-label={theme === "dark" ? "Açık temaya geç" : "Koyu temaya geç"}
          className={`${multi ? "" : "ml-auto "}${headerButton}`}
        >
          <Icon name={theme === "dark" ? "sun" : "moon"} className="size-[18px]" />
        </button>
      </header>

      <HealthBanner health={health} unreachable={unreachable} />

      <div className="flex min-h-0 flex-1 gap-2">
        {/* One box that only changes width; the panel inside keeps its full width, so widening
            reveals it without reflowing it, and the chat beside it is pushed rather than covered.
            On a phone the same content opens as a drawer instead. */}
        {!phone && (
        <div
          className={`relative shrink-0 overflow-hidden rounded-2xl bg-sheet transition-[width] duration-300 ease-out ${
            libraryOpen ? "w-[min(18rem,calc(100vw-9rem))]" : "w-14"
          }`}
        >
          <div
            inert={libraryOpen}
            className={`absolute inset-y-0 left-0 transition-opacity duration-200 ${
              libraryOpen ? "pointer-events-none opacity-0" : "opacity-100 delay-100"
            }`}
          >
            <LibraryRail
              buttonRef={railButton}
              documentCount={documents.length}
              selectedCount={selected.size}
              conversationCount={chat.conversations.length}
              busy={chat.streaming}
              onExpand={() => setLibrary(true)}
              onNew={() => chat.open(null)}
            />
          </div>
          <aside
            id="library"
            aria-label="Belgeler ve konuşmalar"
            inert={!libraryOpen}
            className={`absolute inset-y-0 left-0 flex w-[min(18rem,calc(100vw-9rem))] flex-col transition-opacity duration-200 ${
              libraryOpen ? "opacity-100 delay-75" : "pointer-events-none opacity-0"
            }`}
          >
            {/* The logo sits exactly where the rail's logo does, so it stays put while the box widens. */}
            <div className="flex shrink-0 items-center gap-2.5 py-3 pr-2 pl-3">
              <Logo />
              <span className="text-sm font-semibold tracking-tight">{multi ? "PDF Soru-Cevap" : "Yerel PDF"}</span>
              <button
                ref={collapseButton}
                type="button"
                onClick={() => setLibrary(false)}
                aria-label="Paneli daralt"
                aria-expanded={true}
                aria-controls="library"
                title="Paneli daralt"
                className="ml-auto rounded-lg p-1.5 text-muted hover:bg-raised hover:text-ink"
              >
                <Icon name="left" />
              </button>
            </div>
            {documentPanel}
            {conversationList}
            {sessionFooter}
          </aside>
        </div>
        )}

        <main className="flex min-w-0 flex-1 flex-col overflow-hidden rounded-2xl bg-sheet">
          {multi && <PrivacyNotice hours={multi.silinme_saat} onDetails={() => setPrivacyOpen(true)} />}
          <ChatView
            messages={chat.messages}
            empty={empty}
            renderSources={(m) =>
              m.streaming ? null : <SourceCards sources={m.sources} active={openSource} onOpen={setOpenSource} />
            }
            onOpenSource={setOpenSource}
          />
          <div className="mx-auto w-full max-w-3xl px-3 pt-1 pb-3 sm:px-6 sm:pb-4 max-md:px-2 max-md:pb-[max(0.5rem,env(safe-area-inset-bottom))]">
            {multi && <SessionBar session={multi} />}
            <Composer
              streaming={chat.streaming}
              onSend={chat.ask}
              onStop={chat.stop}
              scope={<ScopeLine ready={ready} selected={selected} />}
            />
          </div>
        </main>

        {openSource && (
          <Suspense fallback={null}>
            <PdfPanel source={openSource} onClose={closeSource} />
          </Suspense>
        )}
      </div>

      {phone && drawerOpen && (
        <LibraryDrawer title={title} onClose={closeDrawer}>
          {documentPanel}
          {conversationList}
          {sessionFooter}
        </LibraryDrawer>
      )}
      {privacyOpen && multi && <PrivacyDialog hours={multi.silinme_saat} onClose={() => setPrivacyOpen(false)} />}
    </div>
    </InformalVoice.Provider>
  );
}
