%% Kredi Temerrut Tahmini - Keras modelini Matlab'da calistirma
% Keras'ta egitilen model ONNX formatinda Matlab'a aktarilir ve
% test setinden 1000 basvuru icin temerrut olasiligi (PD) tahmin edilir.
%
% Gerekenler:
%   - MATLAB R2023b veya yenisi (MATLAB Online da olur)
%   - Deep Learning Toolbox
%   - Deep Learning Toolbox Converter for ONNX Model Format (Add-On Explorer'dan ucretsiz)
%
% Bu klasordeki dosyalar:
%   credit_mlp_matlab.onnx : tek girdili model (183 sutun: 167 sayisal + 16 kategori kodu)
%   test_inputs.csv        : 1000 basvurunun on islenmis girdileri
%   test_expected.csv      : gercek etiket (TARGET) ve Keras'in tahmini (keras_pd)

clear; clc;

%% 1. Modeli ice aktar
net = importNetworkFromONNX("credit_mlp_matlab.onnx", InputDataFormats="BC");
disp(net)

%% 2. Test verisini oku
X = readmatrix("test_inputs.csv");          % 1000 x 183
expected = readtable("test_expected.csv");  % TARGET, keras_pd
fprintf("Girdi boyutu: %d basvuru x %d degisken\n", size(X, 1), size(X, 2));

%% 3. Tahmin
dlX = dlarray(single(X), "BC");
pd = extractdata(predict(net, dlX));
pd = double(pd(:));

%% 4. Keras ile karsilastir
fark = max(abs(pd - expected.keras_pd));
fprintf("Matlab vs Keras en buyuk fark: %.2e\n", fark);
if fark < 1e-4
    disp("Matlab tahminleri Keras ile ayni.");
end

%% 5. Basari metrikleri (AUC, Gini)
y = expected.TARGET;
[~, ~, ~, auc] = perfcurve(y, pd, 1);       % Statistics and ML Toolbox
fprintf("AUC = %.4f | Gini = %.4f\n", auc, 2*auc - 1);

%% 6. Grafik: tahmin edilen PD dagilimi
figure;
histogram(pd(y == 0), 40, Normalization="pdf"); hold on;
histogram(pd(y == 1), 40, Normalization="pdf");
legend("Odedi (0)", "Temerrut (1)");
xlabel("Tahmin edilen temerrut olasiligi (PD)"); ylabel("Yogunluk");
title("Keras modeli - Matlab'da calistirildi");

%% 7. Tek bir basvuru icin tahmin
i = 1;
fprintf("Basvuru %d: PD = %.3f | gercek TARGET = %d\n", i, pd(i), y(i));
