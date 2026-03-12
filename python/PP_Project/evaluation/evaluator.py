"""
Klasa do ewaluacji i porównywania modeli
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional
from pathlib import Path
import logging

from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_curve, auc, precision_recall_curve)
from sklearn.preprocessing import label_binarize

import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import config


class ModelEvaluator:
    """
    Klasa do ewaluacji i porównywania modeli klasyfikacji.

    Funkcjonalności:
    - Macierze pomyłek
    - Krzywe ROC
    - Porównanie modeli
    - Generowanie raportów
    """

    def __init__(self,
                 results: Dict,
                 class_names: List[str],
                 output_dir: Path = None):
        """
        Inicjalizacja.

        Args:
            results: Słownik z wynikami modeli
            class_names: Lista nazw klas
            output_dir: Katalog wyjściowy
        """
        self.results = results
        self.class_names = class_names
        self.output_dir = output_dir or config.paths.FIGURES_DIR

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

    def _save_figure(self, name: str):
        """Zapisuje wykres"""
        filepath = self.output_dir / f"{name}.{config.FIGURE_FORMAT}"
        plt.savefig(filepath, dpi=config.FIGURE_DPI, bbox_inches='tight')
        self.logger.info(f"Zapisano: {filepath}")

    def plot_confusion_matrices(self,
                                y_test: np.ndarray,
                                n_cols: int = 3,
                                save: bool = True):
        """
        Wyświetla macierze pomyłek dla wszystkich modeli.

        Args:
            y_test: Prawdziwe etykiety
            n_cols: Liczba kolumn
            save: Czy zapisać wykres
        """
        self.logger.info("Generowanie macierzy pomyłek...")

        n_models = len(self.results)
        n_rows = (n_models + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
        axes = axes.flatten() if n_models > 1 else [axes]

        for idx, (name, result) in enumerate(self.results.items()):
            y_pred = result.get('y_pred')
            if y_pred is None:
                continue

            cm = confusion_matrix(y_test, y_pred)

            # Normalizacja
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                        xticklabels=self.class_names,
                        yticklabels=self.class_names)

            accuracy = result.get('accuracy', 0)
            f1 = result.get('f1_macro', 0)
            axes[idx].set_title(f'{name}\n(Acc: {accuracy:.3f}, F1: {f1:.3f})',
                                fontweight='bold', fontsize=10)
            axes[idx].set_xlabel('Predicted', fontsize=9)
            axes[idx].set_ylabel('True', fontsize=9)
            axes[idx].tick_params(labelsize=8)

        # Ukrycie pustych subplotów
        for idx in range(n_models, len(axes)):
            axes[idx].set_visible(False)

        plt.suptitle('Macierze pomyłek dla wszystkich modeli', fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save:
            self._save_figure('confusion_matrices')

        plt.show()

    def plot_model_comparison(self, save: bool = True):
        """
        Wykres porównujący modele.

        Args:
            save: Czy zapisać wykres
        """
        self.logger.info("Generowanie porównania modeli...")

        # Przygotowanie danych
        models = []
        accuracies = []
        f1_macros = []
        f1_weighteds = []
        train_times = []

        for name, result in self.results.items():
            models.append(name)
            accuracies.append(result.get('accuracy', 0))
            f1_macros.append(result.get('f1_macro', 0))
            f1_weighteds.append(result.get('f1_weighted', 0))
            train_times.append(result.get('train_time', 0))

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Wykres 1: Metryki
        x = np.arange(len(models))
        width = 0.25

        bars1 = axes[0].bar(x - width, accuracies, width, label='Accuracy', color='#3498db')
        bars2 = axes[0].bar(x, f1_macros, width, label='F1 Macro', color='#2ecc71')
        bars3 = axes[0].bar(x + width, f1_weighteds, width, label='F1 Weighted', color='#e74c3c')

        axes[0].set_xlabel('Model', fontsize=11)
        axes[0].set_ylabel('Wartość metryki', fontsize=11)
        axes[0].set_title('Porównanie metryk klasyfikacji', fontsize=12, fontweight='bold')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(models, rotation=45, ha='right', fontsize=9)
        axes[0].legend(fontsize=10)
        axes[0].set_ylim([0, 1.1])
        axes[0].grid(axis='y', alpha=0.3)

        # Wykres 2: F1 vs Czas treningu
        colors = plt.cm.viridis(np.linspace(0, 1, len(models)))
        scatter = axes[1].scatter(train_times, f1_macros,
                                  s=200, c=range(len(models)), cmap='viridis', alpha=0.7)

        for i, (name, t, f1) in enumerate(zip(models, train_times, f1_macros)):
            axes[1].annotate(name, (t, f1), textcoords="offset points",
                             xytext=(5, 5), ha='left', fontsize=8)

        axes[1].set_xlabel('Czas treningu (s)', fontsize=11)
        axes[1].set_ylabel('F1 Macro', fontsize=11)
        axes[1].set_title('F1 Macro vs Czas treningu', fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save:
            self._save_figure('model_comparison')

        plt.show()

    def plot_roc_curves(self,
                        y_test: np.ndarray,
                        model_names: List[str] = None,
                        save: bool = True):
        """
        Wyświetla krzywe ROC.

        Args:
            y_test: Prawdziwe etykiety
            model_names: Lista modeli do wyświetlenia
            save: Czy zapisać wykres
        """
        self.logger.info("Generowanie krzywych ROC...")

        if model_names is None:
            model_names = list(self.results.keys())

        n_classes = len(self.class_names)

        # Binaryzacja etykiet
        y_test_bin = label_binarize(y_test, classes=range(n_classes))

        # Wykres dla każdej klasy
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()

        colors = plt.cm.tab10(np.linspace(0, 1, len(model_names)))

        for class_idx in range(min(n_classes, 5)):
            ax = axes[class_idx]

            for model_idx, model_name in enumerate(model_names):
                result = self.results.get(model_name)
                if result is None:
                    continue

                y_pred_proba = result.get('y_pred_proba')
                if y_pred_proba is None:
                    continue

                fpr, tpr, _ = roc_curve(y_test_bin[:, class_idx], y_pred_proba[:, class_idx])
                roc_auc = auc(fpr, tpr)

                ax.plot(fpr, tpr, color=colors[model_idx], linewidth=2,
                        label=f'{model_name} (AUC={roc_auc:.3f})')

            ax.plot([0, 1], [0, 1], 'k--', linewidth=1)
            ax.set_xlabel('False Positive Rate', fontsize=10)
            ax.set_ylabel('True Positive Rate', fontsize=10)
            ax.set_title(f'ROC - {self.class_names[class_idx]}', fontsize=11, fontweight='bold')
            ax.legend(loc='lower right', fontsize=8)
            ax.grid(True, alpha=0.3)

        # Ukrycie ostatniego subplotu jeśli mniej niż 6 klas
        if n_classes < 6:
            axes[5].set_visible(False)

        plt.suptitle('Krzywe ROC dla każdej klasy', fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save:
            self._save_figure('roc_curves')

        plt.show()

    def generate_summary_table(self) -> pd.DataFrame:
        """
        Generuje tabelę podsumowującą wyniki.

        Returns:
            DataFrame z podsumowaniem
        """
        summary_data = []

        for name, result in self.results.items():
            summary_data.append({
                'Model': name,
                'Accuracy': result.get('accuracy', 0),
                'F1 Macro': result.get('f1_macro', 0),
                'F1 Weighted': result.get('f1_weighted', 0),
                'Precision': result.get('precision', 0),
                'Recall': result.get('recall', 0),
                'Train Time (s)': result.get('train_time', 0)
            })

        summary_df = pd.DataFrame(summary_data)
        summary_df = summary_df.sort_values('F1 Macro', ascending=False)

        return summary_df

    def print_best_model_report(self, y_test: np.ndarray):
        """
        Wyświetla szczegółowy raport dla najlepszego modelu.

        Args:
            y_test: Prawdziwe etykiety
        """
        # Znajdź najlepszy model
        best_model = max(self.results.items(), key=lambda x: x[1].get('f1_macro', 0))
        model_name, result = best_model

        print("\n" + "=" * 70)
        print(f"SZCZEGÓŁOWY RAPORT - NAJLEPSZY MODEL: {model_name}")
        print("=" * 70)

        print(f"\n📊 Metryki:")
        print(f"   Accuracy:    {result.get('accuracy', 0):.4f}")
        print(f"   F1 Macro:    {result.get('f1_macro', 0):.4f}")
        print(f"   F1 Weighted: {result.get('f1_weighted', 0):.4f}")
        print(f"   Precision:   {result.get('precision', 0):.4f}")
        print(f"   Recall:      {result.get('recall', 0):.4f}")

        y_pred = result.get('y_pred')
        if y_pred is not None:
            print("\n📊 Raport klasyfikacji:")
            print(classification_report(y_test, y_pred, target_names=self.class_names))