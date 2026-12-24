# Kredi Temerrüt Tahmini: Keras ile Derin Öğrenme

Eskişehir Osmangazi Üniversitesi, Deep Learning dersi projesi (Aralık 2026).

Hazırlayanlar: Ilgıt Ekici, Kerem Rıza Özerdem

Bir kredi başvurusunun temerrüde düşme olasılığını (PD) Keras ile tahmin eden sınıflandırma modeli.

**Uygulama:** [Kredi Risk Hesaplayıcı](https://keremozerdem.github.io/kredi-temerrut-tahmini-keras/). Eğitilmiş model tarayıcıda çalışır, kurulum gerekmez.

## Projede neler yaptık?

- Functional API ile çok girdili bir Keras modeli kurduk (Normalization + 16 Embedding) ve KerasTuner ile ayarladık.
- Lojistik regresyon ve LightGBM ile karşılaştırdık.
- Dengesiz veri için class weight ve focal loss denedik.
- Kararları SHAP ile inceledik, cinsiyet değişkeninin etkisini ayrı bir deneyle ölçtük.
- Aynı mimariyi sentetik İstanbul verisinde denedik.
- Modeli TensorFlow SavedModel ve ONNX formatlarına aktardık, Matlab için tek girdili bir ONNX sürümü hazırladık.

## Sonuçlar (test seti, 46.127 başvuru)

| Model | AUC | Gini | KS | PR-AUC |
|---|---|---|---|---|
| LightGBM | 0,7761 | 0,5521 | 0,4226 | 0,2734 |
| Keras + LightGBM ortalaması | 0,7736 | 0,5472 | 0,4156 | 0,2727 |
| **Keras MLP (KerasTuner)** | **0,7634** | **0,5269** | **0,3968** | **0,2538** |

- Doğrulama setinde Keras 0,7614, lojistik regresyon 0,7574 AUC verdi.
- Cinsiyet çıkarılınca Keras AUC'si 0,7634'ten 0,7628'e indi (3 tohum ortalaması).
- Sentetik İstanbul verisinde Keras 0,9399, LightGBM 0,9444 AUC verdi. Yüksek skorun nedeni verinin açık kurallarla üretilmiş olması.

![SHAP](reports/figures/04_shap_importance.png)

## Notebook'lar

| Dosya | İçerik |
|---|---|
| `01_eda_features` | Veri analizi, temizlik, oran değişkenleri, bureau özeti, veri bölme |
| `02_baselines` | Lojistik regresyon, LightGBM |
| `03_keras_model` | Keras modeli; BCE, class weight ve focal loss deneyleri |
| `04_tuning_shap_export` | KerasTuner, test sonuçları, kalibrasyon, SHAP, kredi skoru, export |
| `05_turkiye_deneyi` | Sentetik İstanbul verisi |
| `06_matlab_export` | Matlab için tek girdili ONNX |
| `07_cinsiyet_deneyi` | Cinsiyetli ve cinsiyetsiz model karşılaştırması |
| `08_canli_demo` | Eğitilmiş modelle tahmin; eğitim yapmaz |

Model kurucu, ön işleme ve metrikler `src/hc_utils.py` içinde. Uygulamanın sayfası `docs/index.html`.

## Çalıştırma

Önce veriyi indirin: [data/README.md](data/README.md).

**Colab:** Depoyu Drive'da `MyDrive/homecredit-dl` klasörüne koyun, notebook'ları sırayla açıp çalıştırın.

**Yerel:**

```bash
conda env create -f environment.yml
conda activate homecredit-dl
cd notebooks && jupyter lab
```

Notebook 04 yeniden çalıştırılırsa hiperparametre araması tekrarlanır ve final model değişebilir.

## Kaynaklar

- Home Credit Default Risk, Kaggle.
- Denknalbant, A., Sezdi, E., Kutlu, Z. F. *Credit Risk Estimation with Non-Financial Features: Evidence from a Synthetic Istanbul Dataset*, arXiv:2512.12783.
