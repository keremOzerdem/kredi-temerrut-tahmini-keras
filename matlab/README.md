# Matlab'da çalıştırma

1. `notebooks/06_matlab_export.ipynb` çalıştırılınca bu klasöre `test_inputs.csv` ve `test_expected.csv` yazılır. Bu dosyalar Kaggle verisinden türediği için depoda yok.
2. MATLAB R2023b+ ve Deep Learning Toolbox gerekir. Add-On Explorer'dan **Deep Learning Toolbox Converter for ONNX Model Format** eklentisini kurun.
3. `credit_mlp_predict.m` dosyasını çalıştırın.

Beklenen: Matlab ile Keras tahminleri arasındaki en büyük fark 1e-4'ün altında, 1000 başvuruda AUC ≈ 0,81.
