# ConvNeXt Mimarisi: Şekiller ve Tablolar Özeti

Bu doküman, *"A ConvNet for the 2020s"* (Liu et al., CVPR 2022) makalesinde sunulan **ConvNeXt** mimarisinin temel görsellerini (Figures) ve deneysel karşılaştırma tablolarını (Tables) özetlemektedir.

---

## Görseller (Figures)

### Şekil 1 (Figure 1) – Model Başarımı ve Verimlilik Eğrileri
* **Ne Anlatıyor?:** ConvNeXt modellerinin (`ConvNeXt-T`, `S`, `B`, `L`, `XL`) ImageNet doğruluk oranı (**Top-1 Accuracy**) ile hesaplama yükü (**FLOPs**) ve çıkarım hızı (**Throughput** - Görsel/Saniye) arasındaki ilişkiyi gösterir.
* **Detaylı Açıklama:** Swin Transformer ve EfficientNet gibi güçlü modellerle kıyaslandığında; ConvNeXt modellerinin aynı hesaplama bütçesinde (`FLOPs`) daha yüksek doğruluk elde ettiğini ve karmaşık öz-dikkat (*Self-Attention*) hesaplamaları barındırmadığı için GPU üzerinde çok daha hızlı çıkarım yapabildiğini vurgular.

---

### Şekil 2 (Figure 2) – Modernizasyon Yol Haritası (Roadmap Chart)
* **Ne Anlatıyor?:** Standart bir `ResNet-50` modelinden başlanıp adım adım `ConvNeXt-T` mimarisine ulaşılırken yapılan tüm mimari değişikliklerin doğruluk oranı (`% Top-1 Acc`) ve `FLOPs` üzerindeki etkisini gösteren aşamalı çubuk grafiktir.
* **Detaylı Açıklama:**
  1. **Eğitim Teknikleri:** 300 epoch eğitim, `AdamW` optimizer ve `Mixup/CutMix` gibi modern veri artırma yöntemleriyle doğruluk **%76.1**'den **%78.8**'e yükselir.
  2. **Makro Tasarım:** Katmanlardaki blok sayıları `(3, 3, 9, 3)` olarak güncellenir (**%79.4**) ve giriş katmanı ViT tarzı `4×4 stride 4` *"patchify"* kök katmanına dönüştürülür (**%79.5**).
  3. **ResNeXt & Derinlikli Evrişim:** Derinlikli evrişim (*Depthwise Conv*) kullanımı ve kanal genişliğinin `96`'ya çıkarılmasıyla başarı **%80.5**'e ulaşır.
  4. **Ters Çevrilmiş Darboğaz (*Inverted Bottleneck*):** Blok içi gizli kanal genişlemesi (`96 → 384 → 96`) uygulanarak `FLOPs` düşürülürken başarım **%80.6**'ya çıkar.
  5. **Büyük Çekirdek Boyutu:** `3×3` evrişim çekirdekleri `7×7` çekirdeklere çekilir.
  6. **Mikro Tasarım:** `ReLU` yerine `GELU` kullanılması, aktivasyon ve normalleştirme katman sayılarının azaltılması, `BatchNorm` yerine `LayerNorm (LN)` getirilmesi ve ayrıştırılmış alt örnekleme katmanları ile `ConvNeXt-T` modeli **%82.1** doğrulukla `Swin-T`'yi (**%81.3**) geride bırakır.

---

### Şekil 3 (Figure 3) – Blok Yapısının Evrimi (Block Modifications)
* **Ne Anlatıyor?:** `ResNeXt` bloğundan `ConvNeXt` bloğuna geçişteki iç mimari katman dizilimini 3 adımda şematize eder:
  * **(a) ResNeXt Bloğu:** `1×1` daraltma (`384 → 96`), `3×3` depthwise conv (`96 → 96`) ve `1×1` genişletme (`96 → 384`) dizilimi.
  * **(b) Ters Çevrilmiş Darboğaz:** `1×1` genişletme (`96 → 384`), `3×3` depthwise conv (`384 → 384`) ve `1×1` daraltma (`384 → 96`). Bu adım residual bağlantılardaki hesaplama yükünü azaltır.
  * **(c) Derinlikli Evrişimin Yukarı Taşınması:** Mekânsal evrişim katmanının (`d3×3` veya `d7×7`) bloğun en üstüne çekilmesi (Transformer modellerinde *Self-Attention* katmanının MLP katmanlarından önce gelmesi tasarım ilkesiyle aynıdır).

---

### Şekil 4 (Figure 4) – Blok Yapılarının Karşılaştırması (`ResNet` vs. `Swin` vs. `ConvNeXt`)
* **Ne Anlatıyor?:** Üç farklı mimarinin temel yapı bloğunu yan yana kıyaslar:
  * **ResNet Bloğu:** 3 adet evrişim katmanı, her birinin ardından `BatchNorm (BN)` ve `ReLU` aktivasyonu içerir.
  * **Swin Transformer Bloğu:** Window Self-Attention (`MSA`), `LayerNorm (LN)`, `MLP` katmanları ve `GELU` barındırır.
  * **ConvNeXt Bloğu:** Bloğun başında tek bir `d7×7` evrişim, ardından tek bir `LayerNorm`, `1×1 conv (96 → 384)`, tek bir `GELU` aktivasyonu ve `1×1 conv (384 → 96)` yer alır. Mimarinin ne kadar sadeleştirildiğini net biçimde gösterir.

---

## Tablolar (Tables)

### Tablo 1 (Table 1) – ImageNet-1K ve ImageNet-22K Sınıflandırma Performansı
* **Ne Anlatıyor?:** ConvNeXt modellerinin (`T`, `S`, `B`, `L`, `XL`) ImageNet üzerindeki doğruluğunu Transformer (`DeiT`, `Swin`) ve arama tabanlı ConvNet (`RegNet`, `EfficientNet`, `EfficientNetV2`) modelleriyle karşılaştırır.
* **Detaylı Açıklama:**
  * **ImageNet-1K (Sıfırdan Eğitim):** `ConvNeXt-T` **%82.1** doğruluk ile `Swin-T` (**%81.3**) modelini geçer. Üstelik çıkarım hızı (görsel/saniye) Swin Transformer'dan daha yüksektir.
  * **ImageNet-22K (Ön Eğitimli):** 14 milyon görsel içeren büyük veri setinde ön eğitilip ince ayar yapıldığında, `ConvNeXt-XL` modeli **%87.8 Top-1** doğruluğa ulaşır. Bu durum, evrişimli ağların da devasa verilerle sorunsuz ölçeklendiğini kanıtlar.

---

### Tablo 3 (Table 3) – COCO Nesne Tespiti ve Segmentasyon (Downstream Tasks)
* **Ne Anlatıyor?:** ConvNeXt omurgasının (*backbone*) `Mask R-CNN` ve `Cascade Mask R-CNN` çatıları altında COCO veri setindeki nesne algılama ($AP^{\text{box}}$) ve örnek segmentasyonu ($AP^{\text{mask}}$) skorlarını gösterir.
* **Detaylı Açıklama:**
  * Swin Transformer ile karşılaştırıldığında ConvNeXt omurgası tüm ölçeklerde eşdeğer veya daha yüksek AP skorları elde eder (örneğin `ConvNeXt-B` ile $AP^{\text{box}}$ **54.0** vs. `Swin-B` **53.0**).
  * Ayrıca saniyedeki kare sayısı (`FPS`) açısından ConvNeXt modelleri daha hızlı çalışır ve eğitim sırasında daha az bellek (`RAM`) tüketir.

---

### Tablo 4 (Table 4) – ADE20K Anlamsal Segmentasyon (Semantic Segmentation)
* **Ne Anlatıyor?:** `UperNet` mimarisiyle entegre edilen ConvNeXt omurgalarının ADE20K veri setindeki piksel seviyesinde anlamsal segmentasyon başarısını (`mIoU` puanı) gösterir.
* **Detaylı Açıklama:**
  * `ConvNeXt-T` omurgası **46.7 mIoU** skoru alarak `Swin-T`'yi (**45.8 mIoU**) geride bırakır.
  * ImageNet-22K ön eğitimli `ConvNeXt-XL` modeli **54.0 mIoU** skoru ile en yüksek performansı sergiler.
