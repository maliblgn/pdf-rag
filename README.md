# PDF Soru-Cevap

PDF'lerinize Türkçe soru sorun, cevabı kaynağıyla birlikte alın.

**Canlı:** https://pdf.muhammedalibilgin.com

![Masaüstü görünüm](docs/ekran-masaustu.png)

Yüklediğiniz belgeleri okuyup sorularınıza yalnızca o belgelere dayanarak cevap veren bir web uygulaması. Her cevabın altında dayandığı yerler belge adı ve sayfa numarasıyla listelenir; kaynağa tıklayınca PDF ilgili sayfada açılır ve alıntı görünür. Belgelerde karşılığı olmayan bir soruda tahmin yürütmez, bilgiyi bulamadığını söyler. Telefonda ve bilgisayarda çalışır, hesap açmak gerekmez.

## Nasıl çalışır

1. **Çıkarım.** PDF sayfa sayfa okunur (pdfplumber, pypdf). İki sütunlu sayfalarda okuma sırası düzeltilir, her sayfada tekrar eden üst ve alt bilgi satırları ayıklanır. Sayısal tablolarda sütunlar konumdan kesin çıkarılabiliyorsa her değer satır etiketi ve sütun başlığıyla eşlenir. Her parçanın hangi sayfadan geldiği saklanır.
2. **Dizinleme.** Metin, model sınırına göre parçalara bölünür. Her parça iki yoldan aranabilir hale gelir: `multilingual-e5-small` ile anlam vektörü ve SQLite FTS5 ile kelime araması. Kelime aramasında Türkçeye uygun küçük harf dönüşümü ve kök bulma (snowball) kullanılır.
3. **Arama.** Soru iki kanalda birden aranır, sonuçlar Reciprocal Rank Fusion ile birleştirilir. Takip sorularında önceki soru da hesaba katılır.
4. **Cevap.** Seçilen parçalar numaralandırılarak dil modeline verilir. Model yalnızca bu parçalara dayanarak ve numaralarla atıf yaparak cevap üretir; cevap ekrana akarak gelir. PDF içindeki metin veri olarak ele alınır, içindeki talimatlar sistemin davranışını değiştiremez.

Dil modeli ayarla seçilir. Canlı sürüm Groq üzerinden çalışır; aynı kod bilgisayarda Ollama ile tamamen yerel olarak da çalışabilir.

## Teknolojiler

| Katman | Kullanılan |
| --- | --- |
| Arka uç | Python 3.11, FastAPI, Uvicorn |
| Arama | SQLite (FTS5/BM25), numpy, sentence-transformers (`intfloat/multilingual-e5-small`) |
| PDF | pdfplumber, pypdf |
| Dil modeli | Groq (OpenAI uyumlu API) ya da Ollama |
| Arayüz | React 19, TypeScript, Vite, Tailwind CSS, PDF.js |
| Test | pytest, Playwright |
| Dağıtım | Docker Compose, Caddy (otomatik HTTPS), Oracle Cloud |

## Çok kullanıcılı sürümde güvenlik

Canlı sitede her ziyaretçi kendi imzalı oturum çereziyle ayrılır. Bir oturum başka bir oturumun belgesine, sohbetine ya da dosyasına hiçbir uçtan erişemez; her istek sunucuda oturum kimliğine göre denetlenir. Yüklemeler yalnızca PDF olabilir ve boyut, sayfa ve belge sayısı sınırlıdır. Günlük soru hakkı ve istek hızı oturum ve IP başına sınırlanır; IP adresi yalnızca geri çevrilemeyen bir özet olarak tutulur. Model sağlayıcısının kotası kodda ayrıca korunur, kota dolunca kullanıcıya anlaşılır bir mesaj gösterilir.

## Sınırlar

- En fazla 5 PDF; her biri en çok 20 MB ve 300 sayfa.
- Günde 15 soru. Haklar her gün Türkiye saatiyle 03:00'te yenilenir.
- Taranmış, yalnızca görüntüden oluşan sayfalar okunamaz; metin içeren PDF gerekir.

## Gizlilik

Soru sorduğunuzda sorunuz ve belgelerinizin yalnızca soruyla ilgili kısımları cevap üretmek için Groq'a gönderilir. Groq hesabında veri saklama kapalıdır. PDF'ler ve sohbetler sitenin sunucusunda tutulur ve son kullanımdan 24 saat sonra silinir; "Belgelerimi şimdi sil" düğmesiyle hepsi hemen silinebilir. Tarayıcıda yalnızca bir oturum çerezi tutulur. Gizli ya da kişisel veri içeren belge yüklemeyin.

## Kendi bilgisayarınızda çalıştırma

### Docker ile

[Groq](https://console.groq.com) anahtarı gerekir. Proje kökünde `.env.example` dosyasını `.env` adıyla kopyalayıp `GROQ_API_KEY` ve en az 32 karakterlik rastgele bir `SESSION_SECRET` girin.

```bash
docker build -t pdf-rag .
docker run --rm -p 7860:7860 --env-file .env pdf-rag
```

Uygulama http://localhost:7860 adresinde açılır.

### Yerel model ile (Ollama)

Python 3.11, Node 22 ve [Ollama](https://ollama.com) gerekir. Bu kipte tek kullanıcılıdır ve belgeler bilgisayardan çıkmaz.

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m backend.rag.embedding   # embedding modelini bir kez indirir
ollama pull qwen3.5:4b-q4_K_M
npm --prefix frontend install
npm --prefix frontend run build
python run.py
```

Ayarların tamamı `config.toml` dosyasındadır. Canlı sürüm aynı dosyanın üstüne `config.canli.toml` katmanını uygular (çok kullanıcılı kip, Groq).

## Testler

```bash
pytest                   # birim testleri; model sağlayıcısı sahte yanıtla sınanır
pytest -m integration    # gerçek Ollama ya da Groq gerektirir
pytest -m e2e            # Playwright ile tarayıcı testleri
```

Arama ve cevap kalitesi, `eval/` altındaki betiklerle soru setleri üzerinde ölçülür.

## Lisans

[MIT](LICENSE)
