import type { Health } from "../api.ts";
import Icon from "./Icon.tsx";

interface Props {
  health: Health | null;
  unreachable: boolean;
}

export default function HealthBanner({ health, unreachable }: Props) {
  const lines: string[] = [];
  if (unreachable) {
    lines.push("Uygulama sunucusuna ulaşılamıyor. run.py ile başlatıldığından emin olun.");
  } else if (health) {
    const local = (health.ollama.provider ?? "ollama") === "ollama";
    if (!health.ollama.reachable) {
      lines.push(local
        ? "Ollama kapalı. Soru sormadan önce Ollama'yı başlatın; belgeler yine yüklenebilir."
        : "Cevap modeline şu an ulaşılamıyor. Belgeler yine yüklenebilir; biraz sonra yeniden dene.");
    } else if (!health.ollama.model_available) {
      lines.push(local ? `Model kurulu değil: ollama pull ${health.ollama.model}` : "Cevap modeli şu an kullanılamıyor.");
    }
    if (!health.embedding.loaded) {
      lines.push("Arama modeli yüklenemedi. İlk kurulumda: python -m backend.rag.embedding");
    }
    if (health.index.reindex_required) {
      lines.push("İndeks ayarları değişmiş. Doğru sonuç için belgelerin yeniden indekslenmesi gerekiyor.");
    }
  }
  if (lines.length === 0) return null;
  return (
    <div
      role="status"
      data-testid="health-banner"
      className="flex shrink-0 items-start gap-2.5 rounded-2xl border border-warn/30 bg-warn-soft px-4 py-2.5 text-sm text-warn"
    >
      <Icon name="alert" className="mt-0.5 size-4" />
      <div>
        {lines.map((line) => (
          <p key={line}>{line}</p>
        ))}
      </div>
    </div>
  );
}
