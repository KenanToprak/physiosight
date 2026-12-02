# PhysioSight — Bilgisayarlı Görü Destekli Evde Fizik Tedavi ve Egzersiz Takip Sistemi

**Eskişehir Teknik Üniversitesi (ESTÜ) — Bilgisayar Mühendisliği Bölümü**  
**Dersler:** BİM437 (Bilgisayar Mühendisliği Tasarımı) & BİM444 (Bilgisayar Mühendisliği Uygulamaları)  
**BM Sürdürülebilir Kalkınma Amacı:** Amaç 3 — Sağlıklı ve Kaliteli Yaşam (Hedef 3.8)

---

## Proje Özeti

PhysioSight, ek donanım veya giyilebilir sensör gerektirmeden (**markerless**), yalnızca standart bir cihaz kamerasıyla hastaların ev egzersizlerini gerçek zamanlı analiz eden uçta işleme (**Edge AI**) tabanlı bir telerehabilitasyon karar destek sistemidir.

### 6 Çekirdek Mühendislik Katmanı
1. **LAB Uzayında Koşullu CLAHE:** Ortalama parlaklık eşiğin altına düştüğünde (`mean_L < 95`) yalnızca `L` kanalına `8×8` yerel kontrast eşitleme uygular.
2. **1€ Filtresi (1-Euro Filter):** Hıza duyarlı uyarlamalı alçak geçiren filtre ile yavaş harekette titremeyi (jitter), hızlı harekette gecikmeyi (lag) azaltır.
3. **Görünürlük Kapısı & 3B Gövde Normalizasyonu:** Aktif eklemlerde `visibility >= 0.70` sağlanmadan değerlendirmeyi başlatmaz; koordinatları gövde uzunluğuna (`L_torso`) göre normalize eder.
4. **4 Fazlı Histerezisli FSM + Alt-Sekans DTW:** `S0_IDLE → S1_CONCENTRIC → S2_PEAK_HOLD → S3_ECCENTRIC` faz akışıyla yarım tekrarları ayırt eder ve hızdan bağımsız 0–100 DTW yörünge skoru üretir.
5. **PO/CF Çift Katmanlı Kompansasyon Kural Motoru:** KIMORE'daki Birincil Hedef (PO) ve Kontrol Faktörleri (CF) ayrımından esinlenerek çoklu-eklem kompansasyon hatalarını 9 kare (~300 ms) debounce ile yakalar ve 3 sn cooldown ile sesli (TTS) uyarı verir.
6. **Sıfır-Video Bellek İçi İşleme (Zero-Video Retention):** Ham kamera kareleri cihaz RAM'inde işlenip anında silinir; buluta yalnızca takma adlı (pseudonymous) sayısal JSON telemetrisi gönderilir.

---

## Depo Yapısı

```text
physiosight/
├── architecture/
│   └── workspace.dsl                 # C4 Mimari Structurizr DSL kaynak kodu
├── docs/
│   ├── diagrams/                     # Structurizr C4 görselleri (Context, Container, Component)
│   └── reports/                      # BİM437 danışman görüşme ve literatür raporları (PDF)
├── src/
│   └── poc_demo.py                   # 6 katmanlı canlı Python/MediaPipe PoC uygulaması
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Sistem Mimarisi (C4 Modeli)

| Seviye | Görsel |
| :--- | :--- |
| **Level 1 — System Context** | ![System Context](docs/diagrams/SystemContext.png) |
| **Level 2 — Container View** | ![Containers](docs/diagrams/Containers.png) |
| **Level 3 — Component View (Edge AI)** | ![Components](docs/diagrams/Components.png) |

---

## Kurulum ve PoC Çalıştırma

```bash
pip install -r requirements.txt

# Kamerasız algoritma doğrulaması (CLAHE, 1-Euro, FSM, DTW, Debounce, JSON):
python src/poc_demo.py --selftest

# Canlı kamera demosu:
python src/poc_demo.py
```

### Canlı Demo Klavye Kontrolleri
- `1` : Omuz Abdüksiyonu (Yana Kol Açma)
- `2` : Dirsek Fleksiyonu (Dirsek Bükme)
- `3` : Mini/Tam Squat (Çömelme)
- `f` : 1€ Filtresi Aç/Kapa (canlı jitter karşılaştırması)
- `c` : Koşullu CLAHE Aç/Kapa
- `m` : Sesli Uyarı (TTS) Aç/Kapa
- `r` : Seansı Sıfırla
- `q` : Çık ve Seans Sonu JSON Telemetrisini Yazdır

---

## Referans Klinik Veri Setleri
- **UI-PRMD** (Vakanski et al., 2018) — 10 sağlıklı birey, 10 egzersiz (optimal & sub-optimal)
- **KIMORE** (Capecci et al., 2019) — 78 katılımcı (44 sağlıklı + 34 gerçek hasta), klinik 0–50 PO/CF skorları
- **IntelliRehabDS / IRDS** (Miron et al., 2021) — 29 katılımcı (15 hasta + 14 kontrol), 9 hareket sınıfı
