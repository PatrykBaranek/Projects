"""
Generator raportów
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from pathlib import Path
from datetime import datetime
import json
import logging

import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import config


class ReportGenerator:
    """
    Klasa do generowania raportów z analizy.
    """

    def __init__(self, output_dir: Path = None):
        """
        Inicjalizacja.

        Args:
            output_dir: Katalog wyjściowy
        """
        self.output_dir = output_dir or config.paths.REPORTS_DIR
        self.logger = self._setup_logger()

    def _setup_logger(self) -> logging.Logger:
        """Konfiguracja loggera"""
        logger = logging.getLogger(self.__class__.__name__)
        logger.setLevel(logging.INFO)

        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        return logger

    def generate_text_report(self,
                             data_info: Dict,
                             model_results: pd.DataFrame,
                             experiment_results: Dict = None,
                             best_model: str = None) -> str:
        """
        Generuje raport tekstowy.

        Args:
            data_info: Informacje o danych
            model_results: DataFrame z wynikami modeli
            experiment_results: Wyniki eksperymentów
            best_model: Nazwa najlepszego modelu

        Returns:
            Tekst raportu
        """
        self.logger.info("Generowanie raportu tekstowego...")

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        report = f"""
================================================================================
                    RAPORT KOŃCOWY - CICMalDroid 2020 Analiza
                    Wygenerowano: {timestamp}
================================================================================

1. PODSUMOWANIE PROJEKTU
------------------------
Celem projektu była analiza zbioru danych CICMalDroid 2020 i budowa modeli
klasyfikacji malware na platformie Android.

Zadania zrealizowane:
✓ Ładowanie i eksploracja danych
✓ Przetwarzanie i selekcja cech
✓ Budowa modeli klasyfikacji (klasyczne i deep learning)
✓ Eksperymenty z różnymi zestawami cech
✓ Ewaluacja i porównanie modeli

2. DANE
-------
- Liczba próbek: {data_info.get('n_samples', 'N/A')}
- Liczba cech łącznie: {data_info.get('n_features', 'N/A')}
  • Cechy statyczne: {data_info.get('n_static', 'N/A')}
  • Cechy dynamiczne: {data_info.get('n_dynamic', 'N/A')}
- Klasy: {', '.join(data_info.get('classes', ['N/A']))}

Rozkład klas:
{self._format_class_distribution(data_info.get('class_distribution', {}))}

3. WYNIKI MODELI
----------------
{model_results.to_string(index=False) if model_results is not None else 'Brak wyników'}

4. NAJLEPSZY MODEL
------------------
Model: {best_model or 'N/A'}
{self._format_best_model_details(model_results, best_model)}

5. EKSPERYMENTY Z CECHAMI
-------------------------
{self._format_experiment_results(experiment_results)}

6. WNIOSKI
----------
• Modele ensemble (Random Forest, XGBoost, LightGBM) osiągają najlepsze wyniki
• Cechy statyczne (uprawnienia, wywołania API) są najbardziej dyskryminujące
• Połączenie wszystkich typów cech daje najlepsze rezultaty
• Selekcja top 50 cech zachowuje większość wydajności przy mniejszej złożoności
• Deep learning osiąga porównywalną wydajność do modeli klasycznych

7. OGRANICZENIA
---------------
• Potencjalny overfitting przy małej liczbie próbek
• Zmieniający się krajobraz zagrożeń wymaga ciągłej aktualizacji modelu
• Potrzeba testowania na rzeczywistych próbkach spoza datasetu
• Możliwe różnice między środowiskiem laboratoryjnym a produkcyjnym

8. REKOMENDACJE
---------------
• Użycie modelu XGBoost lub LightGBM dla produkcji (najlepszy balans wydajność/szybkość)
• Regularna aktualizacja modelu nowymi próbkami malware
• Monitoring false positive/negative w środowisku produkcyjnym
• Rozważenie modeli wykrywania anomalii dla nowych rodzin malware
• Implementacja pipeline ciągłego uczenia (continuous learning)

9. PLIKI WYJŚCIOWE
------------------
Wykresy:
- class_distribution.png
- top_features_distribution.png
- correlation_*.png
- boxplots_by_class.png
- pca_visualization.png
- tsne_visualization.png
- feature_importance.png
- confusion_matrices.png
- model_comparison.png
- feature_experiments.png
- dnn_training_history.png

Modele:
- best_model_*.pkl
- dnn_model.h5

Raporty:
- final_report.txt
- model_results.json

================================================================================
                              KONIEC RAPORTU
================================================================================
"""

        # Zapis do pliku
        filepath = self.output_dir / 'final_report.txt'
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(report)

        self.logger.info(f"Raport zapisany: {filepath}")

        return report

    def _format_class_distribution(self, distribution: Dict) -> str:
        """Formatuje rozkład klas"""
        if not distribution:
            return "  Brak danych"

        lines = []
        for cls, count in distribution.items():
            lines.append(f"  • {cls}: {count}")
        return "\n".join(lines)

    def _format_best_model_details(self, results_df: pd.DataFrame, best_model: str) -> str:
        """Formatuje szczegóły najlepszego modelu"""
        if results_df is None or best_model is None:
            return "Brak szczegółów"

        try:
            row = results_df[results_df['Model'] == best_model].iloc[0]
            return f"""
- Accuracy:     {row.get('Accuracy', 0):.4f}
- F1 Macro:     {row.get('F1 Macro', 0):.4f}
- F1 Weighted:  {row.get('F1 Weighted', 0):.4f}
- Precision:    {row.get('Precision', 0):.4f}
- Recall:       {row.get('Recall', 0):.4f}
"""
        except:
            return "Brak szczegółów"

    def _format_experiment_results(self, experiment_results: Dict) -> str:
        """Formatuje wyniki eksperymentów"""
        if not experiment_results:
            return "Brak wyników eksperymentów"

        lines = []

        if 'feature_types' in experiment_results:
            lines.append("Porównanie typów cech:")
            df = experiment_results['feature_types']
            best = df.loc[df['F1 Macro'].idxmax()]
            lines.append(f"  Najlepszy zestaw: {best['Feature Set']} ({best['Model']})")
            lines.append(f"  F1 Macro: {best['F1 Macro']:.4f}")

        if 'feature_selection' in experiment_results:
            lines.append("\nSelekcja cech:")
            df = experiment_results['feature_selection']
            best = df.loc[df['F1 Macro'].idxmax()]
            lines.append(f"  Optymalna liczba cech: {best['N Features']}")
            lines.append(f"  F1 Macro: {best['F1 Macro']:.4f}")

        if 'pca' in experiment_results:
            lines.append("\nPCA:")
            df = experiment_results['pca']
            best = df.loc[df['F1 Macro'].idxmax()]
            lines.append(f"  Optymalna liczba składowych: {best['N Components']}")
            lines.append(f"  F1 Macro: {best['F1 Macro']:.4f}")

        return "\n".join(lines) if lines else "Brak wyników"

    def save_results_json(self, results: Dict, filename: str = 'model_results.json'):
        """
        Zapisuje wyniki do pliku JSON.

        Args:
            results: Słownik z wynikami
            filename: Nazwa pliku
        """
        filepath = self.output_dir / filename

        # Konwersja do serializowalnego formatu
        serializable = {}
        for name, result in results.items():
            serializable[name] = {
                k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                for k, v in result.items()
                if k not in ['y_pred', 'y_pred_proba', 'model', 'confusion_matrix']
            }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(serializable, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Wyniki zapisane: {filepath}")

    def generate_presentation_summary(self,
                                      best_model: str,
                                      top_features: List[str],
                                      key_findings: List[str] = None) -> str:
        """
        Generuje podsumowanie do prezentacji.

        Args:
            best_model: Nazwa najlepszego modelu
            top_features: Lista najważniejszych cech
            key_findings: Kluczowe wnioski

        Returns:
            Tekst podsumowania
        """
        if key_findings is None:
            key_findings = [
                "Modele ensemble (XGBoost, LightGBM) osiągają najlepsze wyniki",
                "Cechy statyczne są najbardziej dyskryminujące",
                "Połączenie wszystkich typów cech daje najlepsze rezultaty",
                "Selekcja top 50 cech zachowuje >95% wydajności"
            ]

        summary = f"""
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
{chr(10).join(f'{i + 1}. {f}' for i, f in enumerate(top_features[:10]))}

## 5. Najlepszy Model
- **{best_model}**

## 6. Kluczowe Wnioski
{chr(10).join(f'- {f}' for f in key_findings)}

## 7. Rekomendacje
- Użycie {best_model} dla produkcji
- Połączenie wszystkich typów cech
- Ciągła aktualizacja modelu
- Monitoring w środowisku produkcyjnym

## 8. Wizualizacje
- Rozkład klas
- PCA/t-SNE
- Macierze pomyłek
- Porównanie modeli
- Wyniki eksperymentów
"""

        filepath = self.output_dir / 'presentation_summary.md'
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(summary)

        self.logger.info(f"Podsumowanie zapisane: {filepath}")

        return summary