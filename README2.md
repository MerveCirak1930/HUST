# HUST DFGC-VRA: Hibrit Kayıp Fonksiyonu (Loss) Analizi

## 1. Genel Kayıp Fonksiyonu ($L$)

HUST ekibi, modellerini eğitirken üç farklı kayıp bileşenini birleştiren hibrit bir toplam kayıp fonksiyonu kullanmıştır:

$$L = L_{\text{MAE}} + \alpha \cdot L_{\text{PLCC}} + \beta \cdot L_{\text{rank}}$$

Burada kayıp bileşenlerinin ağırlıklarını ayarlayan hiperparametreler $\alpha = 0.5$ ve $\beta = 1$ olarak seçilmiştir.

---

## 2. Formüllerin Detaylı Analizi

### A. MAE Kaybı ($L_{\text{MAE}}$ — Ortalama Mutlak Hata / L1 Loss)

* **Tanım:** Gerçek insan değerlendirme puanları ($Q$) ile modelin tahmin ettiği kalite puanları ($\hat{Q}$) arasındaki mutlak farkların ortalamasıdır:

$$L_{\text{MAE}} = \frac{1}{N} \sum_{i=1}^{N} |Q_i - \hat{Q}_i|$$

* **Analiz:** L2 kaybına (MSE) kıyasla aykırı değerlere (outliers) karşı daha dayanıklıdır ve modelin tahmin genelindeki ortalama sapmasını kontrol altında tutar.

---

### B. PLCC Kaybı ($L_{\text{PLCC}}$ — Pearson Doğrusal Korelasyon Kaybı)

* **Formül:**

$$L_{\text{PLCC}} = 1 - |\text{PLCC}(Q, \hat{Q})|$$

* **Analiz:**
  * Pearson Doğrusal Korelasyon Katsayısı (PLCC), yarışmanın ana değerlendirme metriklerinden biridir.
  * Türevlenebilir bir fonksiyon olduğu için doğrudan eğitim kaybına dahil edilmiştir.
  * Tahmin edilen puanlar ile gerçek puanlar arasındaki doğrusal ilişki güçlendikçe ($\text{PLCC} \to 1$), $L_{\text{PLCC}}$ değeri $0$'a yaklaşır. Bu kayıp, modelin tahminlerinin gerçek MOS değerleriyle doğrusal bir uyum içinde olmasını zorunlu kılar.

---

### C. İkili Sıralama Kaybı ($L_{\text{rank}}$ — Pair-wise Ranking Loss)

* **Formül:**

$$L_{\text{rank}}^{ij} = \max\left(0,\; \text{margin} - e(Q_i, Q_j) \cdot (\hat{Q}_i - \hat{Q}_j)\right)$$

Buradaki alt bileşenler:

$$\text{margin} = |Q_i - Q_j|$$

$$e(Q_i, Q_j) = \begin{cases} 1, & Q_i \ge Q_j \\ -1, & Q_i < Q_j \end{cases}$$

* **Analiz:**
  * Görsel kalite değerlendirmesinde iki farklı video örneğinin ($i$ ve $j$) birbirine göre olan kalite sıralamasını doğru öğrenmek kritik bir öneme sahiptir.
  * $e(Q_i, Q_j)$ terimi, $i$ örneğinin $j$'den daha kaliteli olup olmadığını ($+1$ veya $-1$) işaretler.
  * Margin (marjin) değeri, iki örneğin gerçek insan puanları arasındaki mutlak fark ($|Q_i - Q_j|$) olarak belirlenir.
  * Eğer model daha kaliteli olan örneğe yeterince yüksek puan veremezse veya aralarındaki fark marjinin altında kalırsa ceza uygulanır. Tahmin edilen fark gerçek marjine ulaştığında kayıp $0$ olur.

---

## 3. Stratejik Değerlendirme

HUST ekibinin tasarladığı bu üçlü kayıp yapısı:

* **$L_{\text{MAE}}$** ile temel tahmin hatasını sınırlar.
* **$L_{\text{PLCC}}$** ile yarışma metriğini doğrudan optimize eder.
* **$L_{\text{rank}}$** ile videolar arasındaki bağıntılı kalite sıralamasını korur.
