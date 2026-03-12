"""
Klasa do wizualizacji wyników
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional
from pathlib import Path
import logging

import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import config


class Visualizer:
    """
    Klasa do tworzenia wizualizacji wyników.
    """

    def __init__(self, output_dir: Path = None):
        """
        Inicjalizacja.

        Args:
            output_dir: Katalog wyjściowy
        """
        self.output_dir = output_dir or config.paths.FIGURES_DIR
        self.logger = self._setup_logger()

        # Style
        plt.style.use('seaborn-v0_8-whitegrid')
        self.colors = plt.cm.tab10(np.linspace(0, 1, 10))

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

    def plot_final_comparison(self,
                              results_df: pd.DataFrame,
                              experiment_results: Dict = None,
                              save: bool = True):
        """
        Końcowy wykres porównawczy.

        Args:
            results_df: DataFrame z wynikami modeli
            experiment_results: Wyniki eksperymentów
            save: Czy zapisać wykres
        """
        self.logger.info("Generowanie końcowego porównania...")

        n_plots = 2 if experiment_results is None else 3
        fig, axes = plt.subplots(1, n_plots, figsize=(7 * n_plots, 6))

        # 1. Ranking modeli
        sorted_df = results_df.sort_values('F1 Macro', ascending=True)
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(sorted_df)))

        bars = axes[0].barh(sorted_df['Model'], sorted_df['F1 Macro'], color=colors)
        axes[0].set_xlabel('F1 Macro', fontsize=11)
        axes[0].set_title('Ranking modeli', fontsize=12, fontweight='bold')
        axes[0].set_xlim([0, 1.1])

        for bar, val in zip(bars, sorted_df['F1 Macro']):
            axes[0].text(val + 0.02, bar.get_y() + bar.get_height() / 2,
                         f'{val:.3f}', va='center', fontsize=9)

        # 2. Porównanie metryk
        metrics = ['Accuracy', 'F1 Macro', 'Precision', 'Recall']
        available_metrics = [m for m in metrics if m in results_df.columns]

        x = np.arange(len(results_df))
        width = 0.2

        for i, metric in enumerate(available_metrics):
            offset = width * (i - len(available_metrics) / 2 + 0.5)
            axes[1].bar(x + offset, results_df[metric], width, label=metric)

        axes[1].set_xticks(x)
        axes[1].set_xticklabels(results_df['Model'], rotation=45, ha='right', fontsize=9)
        axes[1].set_ylabel('Wartość', fontsize=11)
        axes[1].set_title('Porównanie metryk', fontsize=12, fontweight='bold')
        axes[1].legend(fontsize=9)
        axes[1].set_ylim([0, 1.1])

        # 3. Wyniki eksperymentów (jeśli dostępne)
        if experiment_results and n_plots > 2:
            if 'feature_types' in experiment_results:
                df = experiment_results['feature_types']
                pivot = df.pivot(index='Feature Set', columns='Model', values='F1 Macro')
                pivot.plot(kind='bar', ax=axes[2], width=0.8)
                axes[2].set_xlabel('Zestaw cech', fontsize=11)
                axes[2].set_ylabel('F1 Macro', fontsize=11)
                axes[2].set_title('F1 dla typów cech', fontsize=12, fontweight='bold')
                axes[2].legend(title='Model', fontsize=8)
                axes[2].tick_params(axis='x', rotation=45)
                axes[2].set_ylim([0, 1])

        plt.tight_layout()

        if save:
            self._save_figure('final_comparison')

        plt.show()

    def plot_radar_chart(self,
                         results_df: pd.DataFrame,
                         top_n: int = 4,
                         save: bool = True):
        """
        Wykres radarowy dla najlepszych modeli.

        Args:
            results_df: DataFrame z wynikami
            top_n: Liczba modeli do wyświetlenia
            save: Czy zapisać wykres
        """
        self.logger.info("Generowanie wykresu radarowego...")

        # Top modeli
        top_models = results_df.nlargest(top_n, 'F1 Macro')

        # Metryki do wykresu
        metrics = ['Accuracy', 'F1 Macro', 'F1 Weighted', 'Precision', 'Recall']
        available_metrics = [m for m in metrics if m in top_models.columns]

        # Kąty
        angles = np.linspace(0, 2 * np.pi, len(available_metrics), endpoint=False).tolist()
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

        colors = plt.cm.Set2(np.linspace(0, 1, len(top_models)))

        for idx, (_, row) in enumerate(top_models.iterrows()):
            values = [row[m] for m in available_metrics]
            values += values[:1]

            ax.plot(angles, values, 'o-', linewidth=2, label=row['Model'], color=colors[idx])
            ax.fill(angles, values, alpha=0.1, color=colors[idx])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(available_metrics, fontsize=10)
        ax.set_ylim([0, 1.1])
        ax.set_title(f'Porównanie top {top_n} modeli', fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

        plt.tight_layout()

        if save:
            self._save_figure('radar_chart')

        plt.show()

    def plot_learning_curves_summary(self,
                                     histories: Dict,
                                     save: bool = True):
        """
        Podsumowanie krzywych uczenia dla modeli DNN.

        Args:
            histories: Słownik z historiami treningu
            save: Czy zapisać wykres
        """
        if not histories:
            self.logger.warning("Brak historii do wyświetlenia!")
            return

        n_models = len(histories)
        fig, axes = plt.subplots(n_models, 2, figsize=(14, 4 * n_models))

        if n_models == 1:
            axes = axes.reshape(1, -1)

        for idx, (name, history) in enumerate(histories.items()):
            # Loss
            axes[idx, 0].plot(history.history['loss'], label='Train', linewidth=2)
            axes[idx, 0].plot(history.history['val_loss'], label='Val', linewidth=2)
            axes[idx, 0].set_xlabel('Epoch')
            axes[idx, 0].set_ylabel('Loss')
            axes[idx, 0].set_title(f'{name} - Loss', fontweight='bold')
            axes[idx, 0].legend()
            axes[idx, 0].grid(True, alpha=0.3)

            # Accuracy
            axes[idx, 1].plot(history.history['accuracy'], label='Train', linewidth=2)
            axes[idx, 1].plot(history.history['val_accuracy'], label='Val', linewidth=2)
            axes[idx, 1].set_xlabel('Epoch')
            axes[idx, 1].set_ylabel('Accuracy')
            axes[idx, 1].set_title(f'{name} - Accuracy', fontweight='bold')
            axes[idx, 1].legend()
            axes[idx, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save:
            self._save_figure('learning_curves_summary')

        plt.show()