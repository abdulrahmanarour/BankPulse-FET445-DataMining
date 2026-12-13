# BankPulse — Vadeli Mevduat Aboneliği Tahmini (FET445)

**Ders:** FET445 Veri Madenciliği (Güz 2026)  
**Problem Türü:** Sınıflandırma (`Classification`)  
**Veri Seti:** Bank Marketing (`bank-additional-full.csv`) — UCI Machine Learning Repository (Lisans: CC BY 4.0)  
**Sunum Videosu (YouTube):** [YouTube Video Bağlantısı Buraya Eklenecek]

---

## 1. Proje Özeti
**BankPulse**, bir bankanın tele-pazarlama araması gerçekleştirilmeden **önce** mevcut olan müşteri demografik bilgileri, geçmiş kampanya etkileşimleri ve makroekonomik göstergeler kullanılarak müşterinin vadeli mevduat hesabına abone olup olmayacağını (`y = yes` veya `no`) tahmin etmeyi amaçlayan bir veri madenciliği projesidir.

Gerçek dünya dağıtım senaryosunda veri sızıntısını (*data leakage*) kesin olarak önlemek amacıyla, yalnızca arama tamamlandıktan sonra bilinebilen arama süresi (`duration`) özniteliği modelleme öncesinde veri setinden çıkarılmıştır.

---

## 2. Ekip Üyeleri ve Görev Dağılımı

| Öğrenci Adı Soyadı | Öğrenci Numarası | Proje Sorumlulukları ve Katkıları |
| :--- | :--- | :--- |
| **Abdul Rahman AROUR** | `22040301131` | Veri Ön İşleme ve Sızıntısız Pipeline Tasarımı (`§6`), Temel Model, Lojistik Regresyon ve Rastgele Orman Modellemesi (`§7`), Karar Eşiği Optimizasyonu, Nihai Test Değerlendirmesi ve Adalet Analizi (`§8–§9`). |
| **Ahmed Aboulila** | `22040301089` | Keşifsel Veri Analizi (EDA), Karşılıklı Bilgi (*Mutual Information*) ve Görselleştirmeler (`§4–§5`), k-En Yakın Komşu (k-NN) ve Karar Ağacı Modellemesi (`§7`), Hata Analizi (`§9.2`). |

---

## 3. Temel Bulgular ve Nihai Model Performansı
Tüm modeller, sınıf dengesizliği (`%88.73 Hayır` / `%11.27 Evet`) dikkate alınarak aynı tabakalı 5 katlı çapraz doğrulama (*5-Fold Stratified CV*, `random_state=42`) düzeninde değerlendirilmiştir.

* **En İyi Model:** Rastgele Orman (*Random Forest* — `class_weight='balanced'`, `max_depth=12`, `min_samples_leaf=10`, `n_estimators=200`)
* **Eğitim Katmanlarında Seçilen Optimum Karar Eşiği:** `0.5309`
* **Nihai Test Kümesi Sonuçları (`8,236` kayıt — Tek Kullanım):**
  * **PR-AUC:** `0.4841` (Temel model `0.1127`'ye kıyasla 4.3 kat artış)
  * **F1-Skoru:** `0.5152`
  * **Duyarlılık (Recall):** `0.6282` (Hedeflenen `≥ 0.60` eşiği aşılmıştır)
  * **Kesinlik (Precision):** `0.4367`

---

## 4. Depo Yapısı (Repository Structure)

```text
BankPulse-FET445-DataMining/
├── README.md
├── requirements.txt
├── AbdulRahmanAROUR_22040301131_BankPulse_FET445_Presentation.mp4
├── src/
│   └── data_loader.py
├── notebooks/
│   ├── AhmedAboulila_22040301089_BankPulse_FET445_1.ipynb
│   └── AbdulRahmanAROUR_22040301131_BankPulse_FET445_1.ipynb
├── figures/
│   ├── eda_summary_figures.png
│   ├── mutual_information_top10.png
│   ├── error_analysis_knn_dt.png
│   ├── final_test_evaluation.png
│   └── feature_importance_rf.png
└── reports/
    ├── AbdulRahmanAROUR_22040301131_BankPulse_FET445_ProjectOutline.pdf
    └── AbdulRahmanAROUR_22040301131_BankPulse_FET445_ProjectReport.pdf
```

---

## 5. Kurulum ve Tekrarlanabilirlik (Reproducibility)
Tüm deneyler sabit rastgele tohum (`RANDOM_STATE = 42`) ve sızıntısız `scikit-learn` iş hatları (`Pipeline`) kullanılarak tasarlanmıştır. Çalışmayı yerel ortamda veya Google Colab üzerinde yeniden çalıştırmak için:

1. Gerekli Python kütüphanelerini yükleyin:
   `pip install -r requirements.txt`
2. Veriyi yüklemek ve temizlemek için `src/data_loader.py` modülünü veya doğrudan `notebooks/` klasöründeki Jupyter defterlerini sırasıyla çalıştırın:
   * `notebooks/AhmedAboulila_22040301089_BankPulse_FET445_1.ipynb` (Keşifsel Veri Analizi, Temel Model, k-NN ve Karar Ağacı)
   * `notebooks/AbdulRahmanAROUR_22040301131_BankPulse_FET445_1.ipynb` (Lojistik Regresyon, Rastgele Orman, Eşik Ayarı, Nihai Test ve Adalet Analizi)
