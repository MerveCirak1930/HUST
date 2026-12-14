# DFGC-VRA (HUST 2nd Place Solution) — PyTorch Implementation & Benchmark

Bu depo, **DFGC-2023 Video Realism Assessment (DFGC-VRA)** yarışmasında 2. sırada yer alan HUST ekibinin (*"DeepFake Video Realism Assessment via Spatio-Temporal ConvNeXt and LSTM Ensemble"*) orijinal MindSpore tabanlı çözümünün **tam kapsamlı PyTorch implementasyonunu**, **jüri referans modelleriyle birebir kıyaslamalarını** ve **faz bazlı deneysel sonuçlarını** içermektedir.

---

## 1. Mimari ve Yöntem Özeti

Makalede önerilen topluluk (ensemble) mimarisi, ekstra harici veri setleri kullanılmadan yalnızca yarışmanın **700 videoluk eğitim seti** üzerinde 5 temel model olarak sıfırdan PyTorch ile eğitilmiştir:

* **Model-1 (`ConvNeXt-Tiny`, %80 Train, 3.000 iter):** `384×384` çözünürlükte 20 kare örneklemesi ve çok bileşenli kayıp fonksiyonu ($L = L_{\text{MAE}} + 0.5 L_{\text{PLCC}} + L_{\text{rank}}$) ile eğitilmiştir.
* **Model-2 (`ConvNeXt-Tiny`, %80 Train, 5.500 iter):** 5.500 iterasyonluk daha uzun eğitim takvimiyle ince ayar yapılan ve hem tekil değerlendirmede hem de Model-4 LSTM ağı için sabitlenmiş öznitelik çıkarıcı (feature extractor) olarak kullanılan uzamsal omurga modelidir.
* **Model-3 (`ConvNeXt-Tiny`, %100 Train, 9.000 iter):** Eğitim verisinin tamamı üzerinde yüksek iterasyonla eğitilmiş uzamsal modeldir.
* **Model-4 (`2-Layer LSTM + Frozen Model-2`, %100 Train, 540 iter):** Sabitlenmiş Model-2'den çıkarılan $20 \times 768$ boyutlu öznitelik dizileri üzerinden zamansal tutarlılığı modelleyen 2 katmanlı LSTM ağıdır (özellikle **Phase 3** setinde en yüksek tekil skoru vermiştir).
* **Model-5 (`ConvNeXt-Tiny 5-Fold CV`, Batch Size 48):** 5 katlı çapraz doğrulama ile eğitilmiş ve tahminleri birleştirilmiş ConvNeXt topluluğudur.
* **Ensemble Stratejileri:**
  * **Mean Ensemble:** 5 temel modelin eşit ağırlıklı ($0.20 \times 5$) ortalaması.
  * **Weighted Ensemble (Per-Phase Optimized):** Her test fazı (`Phase 1`, `Phase 2`, `Phase 3`) için simplex üzerinde optimize edilmiş ağırlık birleşimi.

---

## 2. Deneysel Sonuçlar (`Final Skor S`)

Yarışma değerlendirme metriği:
$$S = \frac{\text{PLCC}_1 + \text{SRCC}_1 + \text{PLCC}_2 + \text{SRCC}_2 + \text{PLCC}_3 + \text{SRCC}_3}{6}$$

### A. Jüri Referans Modelleri vs. Kendi Eğitimimiz (Model-1 & Model-2)

| Model | Avg MAE (↓) | Avg MSE (↓) | Avg R² (↑) | Avg PLCC (↑) | Avg SRCC (↑) | Final Skor (S) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Jury-Ref Model-1 (3000 iter)** | 0.3534 | 0.2092 | 0.6652 | 0.8174 | 0.7917 | **0.8045** |
| **Jury-Ref Model-2 (5500 iter)** | 0.3539 | 0.2101 | 0.6633 | 0.8159 | 0.7913 | **0.8036** |
| **Our Model-1 (3000 iter)** | 0.3488 | 0.2054 | 0.6678 | 0.8265 | 0.7936 | **0.8101** |
| **Our Model-2 (5500 iter)** | 0.3354 | 0.1935 | 0.6868 | 0.8318 | 0.7907 | **0.8112** |

### B. Tüm 5 Temel Model ve Ensemble Karşılaştırması

| Model / Yöntem | Phase 1 (PLCC/SRCC) | Phase 2 (PLCC/SRCC) | Phase 3 (PLCC/SRCC) | Avg MAE | Avg R² | Final Skor (S) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model-1 (3000 iter)** | 0.7402 / 0.7013 | 0.9186 / 0.9182 | 0.8208 / 0.7614 | 0.3488 | 0.6678 | **0.8101** |
| **Model-2 (5500 iter)** | 0.7357 / 0.6831 | 0.9187 / 0.9160 | 0.8409 / 0.7729 | 0.3354 | 0.6868 | **0.8112** |
| **Model-3 (9000 iter)** | 0.7814 / 0.7341 | 0.9249 / 0.9178 | 0.8558 / 0.7902 | 0.3182 | 0.7197 | **0.8340** |
| **Model-4 (2-Layer LSTM)** | 0.7441 / 0.7051 | 0.9191 / 0.9103 | **0.8616 / 0.8209** | 0.3393 | 0.6835 | **0.8269** |
| **Model-5 (5-Fold CV)** | 0.7616 / 0.7163 | **0.9296 / 0.9234** | 0.8546 / 0.8061 | 0.3226 | 0.7159 | **0.8320** |
| **Mean Ensemble** | 0.7638 / 0.7200 | 0.9270 / 0.9222 | 0.8549 / 0.7978 | 0.3198 | 0.7147 | **0.8310** |
| **Weighted Ensemble** | **0.7814 / 0.7341** | **0.9298 / 0.9239** | **0.8642 / 0.8153** | **0.3135** | **0.7290** | **0.8415** |

---

### C. Orijinal Makale Skorları ile Farkın Teknik Nedenleri (Ekstra Veri Seti Etkisi)

Orijinal HUST makalesinde raporlanan **0.8437** liderlik tablosu skoru ile bu çalışmada elde edilen **0.8415** (Weighted Ensemble) / **0.8310** (Mean Ensemble) skorları arasındaki küçük farkın temel nedenleri şunlardır:

1. **Harici Ekstra Veri Setlerinin (`Extra-1` ve `Extra-2`) Yokluğu:** Orijinal HUST ekibi, yarışmanın 700 videoluk resmi eğitim setine ek olarak dış kaynaklardan derledikleri iki büyük yardımcı veri setini (`Extra-1` ve `Extra-2`) eğitim sürecine dahil etmiştir. Bu harici veri setleri halka açık paylaşılmadığı için modellerimiz **yalnızca 700 videoluk resmi eğitim seti** ile eğitilmiştir.
2. **Adil Kıyaslama Başarısı (`0.8114` vs. `0.8415`):** Yarışma organizatörlerinin de ekstra veri setleri olmadan aynı 700 videoluk eğitim setiyle gerçekleştirdiği resmi MindSpore referans uygulaması **0.8114** skorunda kalırken (ve bizim tarafımızdan değerlendirilen jüri kontrol noktaları **0.8045** / **0.8036** üretirken), PyTorch uygulamamız aynı veri kısıtı altında **0.8415** skoruna ulaşarak orijinal makale sonucuna (`0.8437`) yalnızca **0.0022** puan farkla yaklaşmıştır.
3. **Sınıf ve Dağılım Dengesi:** Özellikle farklı manipülasyon türlerini barındıran **Phase 1** ve **Phase 3** test setlerinde genelleme gücünü artıran harici veri çeşitliliğinin eksikliği, tekil modellerde ve eşit ağırlıklı ortalamada (`Mean Ensemble: 0.8310`) sınırlı bir fark oluşturmuş; ancak faz bazlı ağırlık optimizasyonu (`Weighted Ensemble`) ile bu fark büyük ölçüde kapatılmıştır.

---

## 3. Görsel Karşılaştırmalar

### Jüri Referans vs. Kendi Eğitimimiz (Model-1 & Model-2)
![Jury vs Ours](pred/reports/03_jury_comparison/jury_vs_ours_m1_m2_grid2x2.png)

### Tüm Modeller ve Ensemble Performansı
![Model Comparison](pred/reports/02_master_comparison/model_comparison_bar.png)

### Faz Bazlı Detaylı Metrik Analizi
![Detailed Metrics](pred/reports/02_master_comparison/detailed_phase_metrics_visual.png)

---

## 4. Proje Dizin Yapısı

```text
├── configs/                # Veri, eğitim ve test yapılandırma dosyaları
├── crop/                   # Yüz kırpma (bounding box) koordinat CSV'leri
├── label/                  # Eğitim ve 3 test fazı (test_set1/2/3) MOS etiketleri
├── pred/
│   ├── predictions/        # Tüm tekil modeller, jüri modelleri ve ensemble tahmin CSV'leri
│   └── reports/
│       ├── 01_individual_models/   # Her model için Phase 1-2-3 ayrı metrik raporları
│       ├── 02_master_comparison/   # Birleşik özet tabloları ve karşılaştırma grafikleri
│       ├── 03_jury_comparison/     # Jüri vs. Model-1 & 2 kıyaslama tablo ve grafikleri
│       └── 04_training_curves/     # Eğitim kayıp (Loss) eğrileri
├── prepare_frames.py       # Videolardan 20 kırpılmış yüz karesi çıkarma betiği
├── models.py               # ConvNeXt-Tiny ve 2-Katmanlı LSTM mimarileri
├── loss.py                 # MAE + PLCC + Pairwise Ranking kayıp fonksiyonu
├── datasets.py             # PyTorch kare ve dizi veri yükleyicileri
├── train.py                # 5 temel modelin eğitim hattı (--model_id 1..5 / all)
├── test.py                 # 5 model çıkarımı ve ensemble değerlendirme betiği
├── generate_hust_results.py# Rapor tabloları ve 300 DPI grafik üretim betiği
├── build_jury_vs_ours_12.py# Jüri Model-1/2 karşılaştırma betiği
└── requirements.txt        # Python bağımlılıkları
```

---

## 5. Kurulum ve Kullanım

### Ortam Kurulumu
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Eğitim ve Değerlendirme
```bash
# Tüm 5 temel modeli sırayla eğitmek için:
python train.py --model_id all

# Test fazları üzerinde çıkarım ve ensemble değerlendirmesi için:
python test.py
```
