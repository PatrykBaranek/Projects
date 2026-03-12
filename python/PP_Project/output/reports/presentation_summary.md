
# CICMalDroid 2020 - Podsumowanie Prezentacji

## 1. Cel Projektu
- Analiza i klasyfikacja malware na platformie Android
- Porównanie różnych typów cech (statyczne, dynamiczne)
- Budowa i ewaluacja modeli uczenia maszynowego

## 2. Dane
- Zbiór danych: CICMalDroid 2020
- Typy cech: statyczne (uprawnienia, API) i dynamiczne (syscalls, binders)
- 5 klas: Benign, Adware, Banking, SMS, Riskware

## 3. Metodologia
1. Eksploracyjna analiza danych (EDA)
2. Przetwarzanie i selekcja cech
3. Budowa modeli (RF, XGBoost, LightGBM, DNN)
4. Eksperymenty z różnymi zestawami cech
5. Ewaluacja i porównanie

## 4. Najważniejsze Cechy
1. static_ANDROID
2. static_SUPPORT
3. static_OS
4. static_VIEW
5. static_num_files
6. static_CONTENT
7. static_PNG
8. static_WIDGET
9. static_UTIL
10. static_GRAPHICS

## 5. Najlepszy Model
- **LightGBM**

## 6. Kluczowe Wnioski
- Modele ensemble (XGBoost, LightGBM) osiągają najlepsze wyniki
- Cechy statyczne są najbardziej dyskryminujące
- Połączenie wszystkich typów cech daje najlepsze rezultaty
- Selekcja top 50 cech zachowuje >95% wydajności

## 7. Rekomendacje
- Użycie LightGBM dla produkcji
- Połączenie wszystkich typów cech
- Ciągła aktualizacja modelu
- Monitoring w środowisku produkcyjnym

## 8. Wizualizacje
- Rozkład klas
- PCA/t-SNE
- Macierze pomyłek
- Porównanie modeli
- Wyniki eksperymentów
