"""Soru-cevap: arama → kaynak bağlamı → tek akışlı Qwen çağrısı → doğrulanmış cevap ve kaynaklar.

Olaylar (akış ve tek seferlik cevap aynı yoldan geçer):
  baslangic {konusma_id}  →  durum {durum}  →  parca {metin} ...  →  son {sonuc}
"""

from __future__ import annotations

import json
import logging
import re
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator, Sequence

from backend.config import Config
from backend.rag.context import SourceItem, build_sources, render
from backend.rag.json_stream import StringFieldExtractor
from backend.rag.limits import LimitReached, Usage, UsageLimits
from backend.rag.llm import LLMClient, LLMError, LLMRateLimitError, LLMTimeoutError
from backend.rag.prompt import ANSWER_SCHEMA, MODEL_STATUSES, build_messages
from backend.rag.qwen_tokens import QwenTokenCounter
from backend.rag.search import Searcher
from backend.storage.db import Database, DocumentRow

logger = logging.getLogger(__name__)

SYSTEM_STATUSES = ("belge_yok", "belge_okunamadi", "model_hatasi", "sure_asimi", "durduruldu",
                   "soru_siniri", "kota_doldu", "yogun")
# Sistem kaynaklı başarısızlık: düşen soru hakkı geri verilir (kullanıcının durdurduğu cevapta verilmez).
REFUND_STATUSES = ("model_hatasi", "sure_asimi", "kota_doldu", "yogun")
NO_SOURCE_STATUSES = ("bilgi_yok", "aciklama_iste")
MAX_TITLE_CHARS = 80
MAX_NOTE_RANGES = 3
_STATUS_RE = re.compile(r'"durum"\s*:\s*"([a-z_]+)"')

MESSAGES = {
    "belge_yok": "Henüz soru sorulabilecek hazır bir belge yok. Önce PDF yükleyin.",
    "belge_okunamadi": "Seçilen belgeler okunamadığı için soru cevaplanamadı.",
    "bilgi_yok_arama": "Belgelerde bu soruyla ilgili bilgi bulunamadı.",
    "model_hatasi": "Model geçerli bir cevap üretemedi. Lütfen tekrar deneyin.",
    "sure_asimi": "Cevap süre sınırı içinde üretilemedi. Lütfen tekrar deneyin.",
    "durduruldu": "Cevap durduruldu.",
    # Yalnızca çok kullanıcılı (herkese açık) sitede görünür; site ziyaretçiye "sen" diye hitap eder.
    "soru_siniri": "Bugünkü soru hakkın doldu. Yarın yeniden sorabilirsin.",
    "kota_doldu": "Sitenin bugünkü model kotası doldu. Yarın yeniden dene.",
    "yogun": "Şu an çok fazla soru soruluyor; birazdan yeniden dene.",
}


class ConversationNotFound(LookupError):
    pass


@dataclass
class AnswerResult:
    konusma_id: int
    mesaj_id: int | None
    soru: str
    durum: str
    cevap: str
    kaynaklar: list[dict[str, Any]]
    kaynaksiz: bool
    not_: str | None
    hata: str | None = None
    sure_ms: dict[str, float] = field(default_factory=dict)
    tokenler: dict[str, int | float | None] = field(default_factory=dict)

    @property
    def basarili(self) -> bool:
        return self.durum in MODEL_STATUSES and not self.kaynaksiz

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["not"] = data.pop("not_")
        data["basarili"] = self.basarili
        return data


def unreadable_note(documents: Sequence[DocumentRow]) -> str | None:
    """Kapsamdaki okunamayan ve kısmen okunan belgeler için sistemin eklediği not."""
    unreadable = [d.file_name for d in documents if d.status == "okunamadi"]
    partial = [d for d in documents if d.status == "kismi"]
    parts = []
    if unreadable:
        parts.append("Okunamadığı için aramaya katılmayan belge: " + ", ".join(unreadable) + ".")
    if partial:
        # Kısmi belgeler aranır; yalnızca bu sayfaları okunamaz.
        described = [f"{d.file_name} s. {page_ranges(d.unreadable_pages)}" for d in partial]
        parts.append("Okunamayan sayfalar: " + "; ".join(described) + ".")
    return " ".join(parts) if parts else None


def page_ranges(pages: Sequence[int], max_parts: int = MAX_NOTE_RANGES) -> str:
    """Sayfaları aralıklara toplar ve ilk `max_parts` parçayı yazar: "3–7, 12, 15 (+4 sayfa daha)"."""
    groups: list[list[int]] = []
    for page in sorted(set(pages)):
        if groups and page == groups[-1][-1] + 1:
            groups[-1].append(page)
        else:
            groups.append([page])
    shown = groups[:max_parts]
    text = ", ".join(str(g[0]) if len(g) == 1 else f"{g[0]}–{g[-1]}" for g in shown)
    rest = sum(len(g) for g in groups[max_parts:])
    return f"{text} (+{rest} sayfa daha)" if rest else text


def validate_answer(raw: str, provided_keys: Sequence[str]) -> tuple[str, str, list[str]]:
    """Model çıktısını şemaya göre doğrular; (durum, cevap, geçerli kimlikler) döndürür.

    Geçersizse ValueError atar. Modele verilmemiş kaynak kimlikleri sessizce yok sayılır.
    """
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("JSON nesnesi değil")
    status, answer, keys = data.get("durum"), data.get("cevap"), data.get("kaynak_kimlikleri")
    if status not in MODEL_STATUSES:
        raise ValueError(f"geçersiz durum: {status!r}")
    if not isinstance(answer, str):
        raise ValueError("cevap metin değil")
    # Bilgi yoksa boş metin anlamca yeterli; diğer durumlarda boş cevap geçersizdir.
    if not answer.strip() and status != "bilgi_yok":
        raise ValueError("cevap boş")
    if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
        raise ValueError("kaynak_kimlikleri dize listesi değil")
    allowed = set(provided_keys)
    valid: list[str] = []
    for key in keys:
        key = key.strip()
        if key in allowed and key not in valid:
            valid.append(key)
    return status, answer.strip(), valid


def shown_status(status: str, conflict_as_answered: bool) -> str:
    """Kullanıcıya gösterilen durum. `conflict_as_answered` açıkken model `celiski` dese de durum
    `cevaplandi` olur; cevap metni ve kaynaklar değişmez. Model farklı birim, düzey ya da dönem için
    verilen ayrı değerleri çelişki sayıyordu; istemle tanımlamak hatayı başka sınıflara taşıdı
    (ILERLEME.md, 5. aşama 2. düzeltme turu, madde 3a; tek belgeli çelişki kuralı 3b'yi de kapsar)."""
    return "cevaplandi" if conflict_as_answered and status == "celiski" else status


def source_json(item: SourceItem) -> dict[str, Any]:
    return {
        "kimlik": item.key,
        "parca_id": item.chunk_id,
        "belge_id": item.document_id,
        "belge": item.file_name,
        "sayfa": item.page_number,
        "sayfa_etiketi": item.page_label,
        "metin": item.text,
        "komsu": item.neighbor,
    }


class AnswerService:
    def __init__(
        self,
        config: Config,
        db: Database,
        searcher: Searcher,
        llm: LLMClient,
        tokens: QwenTokenCounter,
        limits: UsageLimits | None = None,
    ):
        self._config = config
        self._db = db
        self._searcher = searcher
        self._llm = llm
        self._tokens = tokens
        # Yalnızca çok kullanıcılı modda: soru hakkı, token bütçesi ve model kuyruğu.
        self._limits = limits

    def ask(self, question: str, conversation_id: int | None = None,
            doc_ids: Sequence[int] | None = None, session: Any = None) -> AnswerResult:
        result = None
        for event in self.ask_events(question, conversation_id, doc_ids, session):
            if event["tip"] == "son":
                result = event["sonuc"]
        assert result is not None
        return result

    def ask_events(self, question: str, conversation_id: int | None = None,
                   doc_ids: Sequence[int] | None = None, session: Any = None) -> Iterator[dict[str, Any]]:
        """`session` (backend.app.sessions.Session) verilirse belgeler, konuşma ve arama o oturumla
        sınırlıdır; verilmezse kapsamsızdır (CLI, değerlendirme)."""
        started = time.perf_counter()
        question = question.strip()
        session_id = session.id if session is not None else None
        if conversation_id is None:
            conversation = self._db.create_conversation(question[:MAX_TITLE_CHARS], session_id or "")
        else:
            conversation = self._db.get_conversation(conversation_id, session_id)
            if conversation is None:
                raise ConversationNotFound(conversation_id)
        history_pairs, previous_question = self._history(conversation.id)
        self._db.add_message(conversation.id, "user", question)
        yield {"tip": "baslangic", "konusma_id": conversation.id}

        result = AnswerResult(conversation.id, None, question, "", "", [], False, None)
        taken: dict[str, str] = {}
        try:
            yield from self._answer(question, doc_ids, history_pairs, previous_question, result, started,
                                    session, taken)
        except GeneratorExit:
            # İstemci akışı yarıda bıraktı (Durdur ya da sayfa kapandı); yarım metin saklanmaz.
            result.durum, result.cevap = "durduruldu", MESSAGES["durduruldu"]
            result.hata = "akış istemci tarafından yarıda kesildi"
            raise
        except Exception as exc:
            logger.exception("cevap üretilemedi")
            result.durum, result.cevap, result.hata = "model_hatasi", MESSAGES["model_hatasi"], str(exc)[:500]
        finally:
            if taken and result.durum in REFUND_STATUSES:
                self._limits.refund_question(session.id, session.ip_hash, taken["day"])
            # Okunamayan belge notu yalnızca bilgi bulunamadığında anlamlı; diğer cevaplarda gösterilmez.
            if result.durum != "bilgi_yok":
                result.not_ = None
            result.sure_ms["toplam_ms"] = round((time.perf_counter() - started) * 1000)
            self._finish(result)
        yield {"tip": "son", "sonuc": result}

    def _history(self, conversation_id: int) -> tuple[list[tuple[str, str]], str | None]:
        messages = self._db.get_messages(conversation_id, last=4 * self._config.answer.max_history_turns)
        previous_question = next((m.content for m in reversed(messages) if m.role == "user"), None)
        pairs: list[tuple[str, str]] = []
        for user, assistant in zip(messages, messages[1:]):
            if user.role == "user" and assistant.role == "assistant" and assistant.status in MODEL_STATUSES:
                pairs.append((user.content, assistant.content))
        return pairs[-self._config.answer.max_history_turns:], previous_question

    def _fit_history(self, pairs: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], int]:
        """En yeni turlardan başlayarak geçmiş bütçesine sığanlar; turlar bölünmez."""
        kept: list[tuple[str, str]] = []
        used = 0
        for question, answer in reversed(pairs):
            cost = self._tokens.count(question) + self._tokens.count(answer)
            if used + cost > self._config.answer.history_budget:
                break
            kept.insert(0, (question, answer))
            used += cost
        return kept, used

    def _answer(self, question, doc_ids, history_pairs, previous_question, result: AnswerResult,
                started: float, session: Any = None, taken: dict | None = None) -> Iterator[dict[str, Any]]:
        cfg = self._config
        documents = self._db.list_documents(session.id if session is not None else None)
        if doc_ids is not None:
            wanted = set(doc_ids)
            documents = [d for d in documents if d.id in wanted]
        result.not_ = unreadable_note(documents)
        searchable = [d.id for d in documents if d.searchable]
        if not searchable:
            result.durum = "belge_okunamadi" if documents else "belge_yok"
            result.cevap = MESSAGES[result.durum]
            yield {"tip": "durum", "durum": result.durum}
            return

        if self._limits is not None and session is not None:
            ok, day = self._limits.take_question(session.id, session.ip_hash)
            if not ok:
                result.durum, result.cevap = "soru_siniri", MESSAGES["soru_siniri"]
                yield {"tip": "durum", "durum": result.durum}
                return
            taken["day"] = day

        # Çok kullanıcılı oturumda arama her zaman oturumun belgeleriyle sınırlıdır; kapsamsız (None) arama
        # bütün oturumların belgelerinde arardı.
        scoped = doc_ids is not None or (session is not None and session.id != "")
        search = self._searcher.search(question, searchable if scoped else None, previous_question)
        result.sure_ms["arama_ms"] = round(search.timings_ms["toplam_ms"])
        if not search.hits:
            result.durum, result.cevap = "bilgi_yok", MESSAGES["bilgi_yok_arama"]
            yield {"tip": "durum", "durum": result.durum}
            return

        history, history_tokens = self._fit_history(history_pairs)
        question_part = f"\n\nSoru: {question}"
        sources = build_sources(search.hits, self._tokens.count, cfg.answer.sources_budget, self._db,
                                cfg.answer.neighbor_context, extra_text=question_part,
                                header_max_tokens=cfg.answer.header_max_tokens,
                                max_per_document=cfg.search.max_chunks_per_document,
                                max_per_table=cfg.search.max_chunks_per_table)
        messages = build_messages(render(sources), question, history)
        prompt_tokens = self._tokens.count_messages(messages)
        # Şablon ek yükü bütçeyi aşırırsa son kaynak düşer (parça asla kesilmez).
        context_tokens, max_output = cfg.generation_limits
        while sources and prompt_tokens + max_output + cfg.answer.safety_margin > context_tokens:
            sources = sources[:-1]
            messages = build_messages(render(sources), question, history)
            prompt_tokens = self._tokens.count_messages(messages)
        system_tokens = self._tokens.count(messages[0]["content"])
        if system_tokens > cfg.answer.system_budget:
            logger.warning("sistem talimatı bütçeyi aşıyor: %d > %d", system_tokens, cfg.answer.system_budget)
        result.tokenler.update(
            sistem=system_tokens,
            gecmis=history_tokens,
            kaynaklar=self._tokens.count(render(sources) + question_part),
            istem=prompt_tokens,
            kaynak_sayisi=len(sources),
        )

        model_started = time.perf_counter()
        extractor = StringFieldExtractor("cevap")
        raw, status_sent, final = "", False, {}
        estimate = prompt_tokens + max_output
        gate = self._limits.model_call(estimate) if self._limits is not None else nullcontext(Usage())
        try:
            with gate as usage:
                try:
                    deadline = time.monotonic() + cfg.answer.timeout_seconds
                    for data in self._llm.chat_stream(messages, ANSWER_SCHEMA, deadline):
                        piece = (data.get("message") or {}).get("content", "")
                        raw += piece
                        if not status_sent:
                            match = _STATUS_RE.search(raw)
                            if match:
                                status_sent = True
                                yield {"tip": "durum",
                                       "durum": shown_status(match.group(1), cfg.answer.conflict_as_answered)}
                        text = extractor.feed(piece)
                        if text:
                            if "ilk_token_ms" not in result.sure_ms:
                                result.sure_ms["ilk_token_ms"] = round((time.perf_counter() - started) * 1000)
                            yield {"tip": "parca", "metin": text}
                        if data.get("done"):
                            final = data
                finally:
                    if final:
                        usage.tokens = int(final.get("prompt_eval_count") or 0) + int(final.get("eval_count") or 0)
        except LimitReached as exc:
            result.durum, result.cevap = exc.status, MESSAGES[exc.status]
            yield {"tip": "durum", "durum": result.durum}
            return
        except LLMTimeoutError as exc:
            result.durum, result.cevap, result.hata = "sure_asimi", MESSAGES["sure_asimi"], str(exc)
            return
        except LLMRateLimitError as exc:
            # Sağlayıcının kotası: kendi sayaçlarımız yeniden başlatmada sıfırlanabildiği için son koruma.
            result.durum, result.cevap, result.hata = "kota_doldu", MESSAGES["kota_doldu"], str(exc)
            return
        except LLMError as exc:
            result.durum, result.cevap, result.hata = "model_hatasi", MESSAGES["model_hatasi"], str(exc)
            return
        finally:
            result.sure_ms["model_ms"] = round((time.perf_counter() - model_started) * 1000)
            if final:
                eval_s = final.get("eval_duration", 0) / 1e9
                result.tokenler.update(
                    ollama_istem=final.get("prompt_eval_count"),
                    cevap=final.get("eval_count"),
                    token_sn=round(final.get("eval_count", 0) / eval_s, 1) if eval_s else None,
                )

        try:
            status, answer, keys = validate_answer(raw, [s.key for s in sources])
        except ValueError as exc:
            reason = "çıktı num_predict sınırında kesildi" if final.get("done_reason") == "length" else str(exc)
            result.durum, result.cevap, result.hata = "model_hatasi", MESSAGES["model_hatasi"], reason
            return
        cited = [] if status in NO_SOURCE_STATUSES else [s for s in sources if s.key in keys]
        if shown_status(status, cfg.answer.conflict_as_answered) != status:
            logger.info("çelişki cevaplandi olarak işaretlendi belge_sayisi=%d", len({s.document_id for s in cited}))
            status = "cevaplandi"
        result.durum, result.cevap = status, answer or MESSAGES["bilgi_yok_arama"]
        result.kaynaklar = [source_json(s) for s in cited]
        result.kaynaksiz = status == "cevaplandi" and not cited

    def _finish(self, result: AnswerResult) -> None:
        payload = {
            "kaynaklar": result.kaynaklar,
            "kaynaksiz": result.kaynaksiz,
            "not": result.not_,
            "hata": result.hata,
            "sure_ms": result.sure_ms,
            "tokenler": result.tokenler,
        }
        message = self._db.add_message(result.konusma_id, "assistant", result.cevap, result.durum, payload)
        result.mesaj_id = message.id
        logger.info(
            "soru konusma=%d durum=%s kaynaksiz=%s arama_ms=%s model_ms=%s ilk_token_ms=%s toplam_ms=%s "
            "istem_token=%s cevap_token=%s",
            result.konusma_id, result.durum, result.kaynaksiz, result.sure_ms.get("arama_ms"),
            result.sure_ms.get("model_ms"), result.sure_ms.get("ilk_token_ms"),
            result.sure_ms.get("toplam_ms"), result.tokenler.get("istem"), result.tokenler.get("cevap"),
        )
