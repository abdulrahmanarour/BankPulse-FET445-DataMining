# BankPulse — Vadeli Mevduat Aboneliği Tahmini (FET445)

**Ders:** FET445 Veri Madenciliği (Güz 2026)  
**Problem Türü:** Sınıflandırma (`Classification`)  
**Veri Seti:** Bank Marketing (`bank-additional-full.csv`) — UCI Machine Learning Repository (Lisans: CC BY 4.0) [1]  
**GitHub Deposu:** [https://github.com/abdulrahmanarour/BankPulse-FET445-DataMining](https://github.com/abdulrahmanarour/BankPulse-FET445-DataMining)  
**Sunum Videosu (YouTube):** [https://youtu.be/EakZS_uGJYo](https://youtu.be/EakZS_uGJYo) *(11:55)*

---

## 1. Proje Özeti ve Araştırma Sorusu

**Araştırma Sorusu:** Bir bankanın doğrudan telefonla pazarlama kampanyasında, arama gerçekleşmeden önce bilinen müşteri demografik bilgileri, geçmiş kampanya etkileşimleri ve makroekonomik göstergeler kullanılarak müşterinin vadeli mevduat hesabına abone olup olmayacağı (`y: yes/no`) ne kadar doğru tahmin edilebilir?

Bu çalışma, pazarlama ekiplerinin yüksek dönüşüm potansiyeline sahip müşterilere öncelik vererek çağrı maliyetlerini düşürmesine ve kampanya verimliliğini artırmasına karar desteği sunmayı amaçlamaktadır [1], [2].

### Ekip Üyeleri ve Bireysel Modelleme Yolları

| Ad Soyad | Öğrenci No | E-posta | Bireysel Öznitelik Seçim Yolu | Modeller (Kukla → Temel → Topluluk) |
| :--- | :--- | :--- | :--- | :--- |
| **Abdul Rahman AROUR** | `22040301131` | abdulrahman.arour2003@gmail.com | Filtre Yöntemi (`ANOVA F-Testi / SelectKBest, k=20`) | `DummyClassifier`, `LogisticRegression`, `GaussianNB`, `RandomForestClassifier`, `HistGradientBoostingClassifier` |
| **Ahmed Aboulila** | `22040301089` | ahmettarek2003@gmail.com | Gömülü Yöntem (`Embedded / SelectFromModel, k=20`) | `DummyClassifier`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `ExtraTreesClassifier`, `AdaBoostClassifier` |

---

## 2. Veri Seti ve Sızıntısız Deney Protokolü

- **Veri Kaynağı ve Boyutu:** Portekizli bir bankacılık kurumunun Mayıs 2008 – Kasım 2010 dönemindeki doğrudan telefonla pazarlama kampanyalarından derlenen `bank-additional-full.csv` veri seti kullanılmıştır [1]. Ham verideki `41.188` kayıttan `12` tekrarlı satır çıkarılarak **`41.176` kayıt** üzerinde çalışılmıştır (`yes`: `4.640` / `%11,27`; `no`: `36.536` / `%88,73`).
- **Veri Sızıntısı (*Data Leakage*) Önleme:** Yalnızca arama tamamlandıktan sonra bilinebilen `duration` değişkeni, gerçekçi bir arama öncesi tahmin senaryosunu korumak amacıyla modelleme öncesinde veri setinden çıkarılmıştır [1], [2]. Kategorik sütunlardaki `'unknown'` değerleri bilgi kaybını önlemek için anlamlı bir kategori olarak korunmuştur.
- **Ortak Bölme ve Tekrar Üretilebilirlik:** Tüm ekip üyeleri `RANDOM_STATE = 42` ile aynı tabakalı `%80` eğitim (`32.940` kayıt) / `%20` test (`8.236` kayıt) bölmesini kullanır. Bölme indeksleri `data/split_indices.json` dosyasında sabitlenmiştir.
- **Öznitelik Mühendisliği ve Referans Küme:** `pdays` değişkenindeki `999` (daha önce aranmadı) kodundan `pdays_contacted` (ikili) ve `pdays_clean` (sayısal) öznitelikleri türetilmiş; `StandardScaler` ve `OneHotEncoder` dönüşümleri sonrasında **`63` öznitelik** ortak referans kümesi olarak oluşturulmuştur. Tüm ön işleme ve öznitelik seçimi adımları `scikit-learn Pipeline` içinde yalnızca `5-Katlı Tabakalı Çapraz Doğrulama` eğitim katmanlarında öğrenilmiştir.

---

## 3. Öne Çıkan Deneysel Bulgular (18 Deney Özeti)

Sınıf dengesizliği (`%11,27` pozitif sınıf) nedeniyle birincil değerlendirme ölçütü olarak **PR-AUC** (`average_precision`), ikincil ölçütler olarak ise **F1-Score**, **Recall** ve **Precision** kullanılmıştır:

- **Genel Kazanan Kombinasyon (Birincil Ölçüt ÇD PR-AUC):** `Abdul Rahman AROUR` — **Random Forest + Tüm Öznitelikler (63)** (`ÇD PR-AUC = 0.4680 ± 0.0171`, Majority Class kukla modeline [`0.1127 ± 0.0001`] kıyasla `4,15` kat artış; `Test PR-AUC = 0.4853`, `Test F1 = 0.5038`, `Test Recall = 0.6358`, `Test Precision = 0.4173`, eğitim süresi `64,66 sn`).
- **Öznitelik Seçimi ile En İyi Sonuç:** `Ahmed Aboulila` — **Extra Trees + Gömülü Ağaç Önemi (20)** (`ÇD PR-AUC = 0.4658 ± 0.0154`, `Test PR-AUC = 0.4778`, `Test Recall = 0.6433`). Gömülü seçim aşırı öğrenme farkını `0.1004`'ten `0.0422`'ye düşürmüş ve mesafe tabanlı `k-NN` modelinin eğitim süresini `2,33` kat (`1290,04 sn` → `554,32 sn`) hızlandırmıştır.
- **En Yüksek Test PR-AUC ve Hızlı Topluluk Modeli:** `Abdul Rahman AROUR` — **HistGradientBoosting + Tüm Öznitelikler (63)** (`ÇD PR-AUC = 0.4657 ± 0.0193`, `Test PR-AUC = 0.4862`, `Test Recall = 0.6541`, eğitim süresi `25,65 sn`).

Detaylı sonuç tabloları `results/abdulrahman_karsilastirma_tablosu.csv` ve `results/ahmed_karsilastirma_tablosu.csv` dosyalarında yer almaktadır.

---

## 4. Çalıştırma Sırası (Execution Order)

Projeyi yerel ortamda veya Google Colab üzerinde baştan sona yeniden üretmek için aşağıdaki adımları sırasıyla uygulayın:

1. **Gerekli Kütüphanelerin Kurulumu:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Üye 1 Not Defterinin Çalıştırılması (Veri Hazırlığı, Ortak Bölme İndeksleri ve Filtre Yolu):**
   - `notebooks/AbdulRahmanAROUR_22040301131_BankPulse_FET445_1.ipynb` dosyasını baştan sona çalıştırın.
     - Bu adım `data/bank-additional-full.csv` dosyasını doğrular (yerelde yoksa UCI arşivinden otomatik indirir), ortak bölme indekslerini `data/split_indices.json` olarak kaydeder ve `results/veri_sozlugu.csv`, `results/abdulrahman_karsilastirma_tablosu.csv` ile ilk 4 analiz grafiğini üretir.
3. **Üye 2 Not Defterinin Çalıştırılması (Tamamlayıcı EDA, Gömülü Seçim Yolu ve Hata Analizi):**
   - `notebooks/AhmedAboulila_22040301089_BankPulse_FET445_1.ipynb` dosyasını baştan sona çalıştırın.
     - Bu adım `data/split_indices.json` ile aynı eğitim/test bölmesini doğrulayarak modelleri eğitir ve `results/ahmed_karsilastirma_tablosu.csv` ile hata analizi grafiklerini üretir.

---

## 5. Depo Yapısı

```text
BankPulse-FET445-DataMining/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── AbdulRahmanAROUR_22040301131_BankPulse_FET445_1.ipynb
│   └── AhmedAboulila_22040301089_BankPulse_FET445_1.ipynb
├── data/
│   ├── bank-additional-full.csv
│   └── split_indices.json
├── results/
│   ├── veri_sozlugu.csv
│   ├── abdulrahman_karsilastirma_tablosu.csv
│   └── ahmed_karsilastirma_tablosu.csv
├── figures/
│   ├── fig1_eda_overview.png
│   ├── fig2_correlation_matrix.png
│   ├── fig3_abdulrahman_test_eval.png
│   ├── fig4_abdulrahman_importance_fairness.png
│   ├── fig1_ahmed_eda_campaign.png
│   ├── fig2_ahmed_embedded_selection.png
│   ├── fig3_ahmed_test_eval.png
│   └── fig4_ahmed_error_analysis.png
├── reports/
│   ├── AbdulRahmanAROUR_22040301131_BankPulse_FET445_Presentation.mp4
│   ├── AbdulRahmanAROUR_22040301131_BankPulse_FET445_Presentation.pptx
│   ├── AbdulRahmanAROUR_22040301131_BankPulse_FET445_ProjectOutline.pdf
│   └── AbdulRahmanAROUR_22040301131_BankPulse_FET445_ProjectReport.pdf
└── src/
```

---

## Kaynakça

- [1] S. Moro, P. Rita, and P. Cortez, "Bank Marketing," UCI Machine Learning Repository, 2014. [Çevrimiçi]. Erişim: [https://archive.ics.uci.edu/dataset/222/bank+marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- [2] S. Moro, P. Cortez, and P. Rita, "A Data-Driven Approach to Predict the Success of Bank Telemarketing," *Decision Support Systems*, vol. 62, pp. 22–31, Jun. 2014.
