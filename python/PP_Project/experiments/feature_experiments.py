"""
Eksperymenty z różnymi zestawami cech
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import logging
import time

from sklearn.metrics import f1_score, accuracy_score
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.neural_network import MLPClassifier

import matplotlib.pyplot as plt

import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import config


class FeatureExperiments:
    """
    Klasa do przeprowadzania eksperymentów z różnymi zestawami cech.

    Eksperymenty:
    - Porównanie typów cech (statyczne, dynamiczne, połączone)
    - Selekcja cech (różna liczba cech)
    - PCA (różna liczba składowych)
    """

    def __init__(self, random_state: int = None):
        """
        Inicjalizacja.

        Args:
            random_state: Ziarno dla powtarzalności
        """
        self.random_state = random_state or config.model.RANDOM_STATE
        self.logger = self._setup_logger()

        self.results: Dict[str, pd.DataFrame] = {}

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

    def _get_test_models(self) -> Dict:
        """Zwraca modele do testów"""
        return {
            'Random Forest': RandomForestClassifier(
                n_estimators=100, max_depth=15, random_state=self.random_state, n_jobs=-1
            ),
            'XGBoost': xgb.XGBClassifier(
                n_estimators=100, max_depth=8, learning_rate=0.1,
                random_state=self.random_state, n_jobs=-1,
                use_label_encoder=False, eval_metric='mlogloss'
            ),
            'MLP': MLPClassifier(
                hidden_layer_sizes=(128, 64), max_iter=200,
                random_state=self.random_state, early_stopping=True
            )
        }

    def run_feature_type_experiment(self,
                                    X_train: pd.DataFrame,
                                    X_test: pd.DataFrame,
                                    y_train: np.ndarray,
                                    y_test: np.ndarray,
                                    static_cols: List[str],
                                    dynamic_cols: List[str]) -> pd.DataFrame:
        """
        Eksperyment porównujący różne typy cech.

        Args:
            X_train: Dane treningowe
            X_test: Dane testowe
            y_train: Etykiety treningowe
            y_test: Etykiety testowe
            static_cols: Lista kolumn statycznych
            dynamic_cols: Lista kolumn dynamicznych

        Returns:
            DataFrame z wynikami
        """
        print("\n" + "=" * 70)
        print("EKSPERYMENT: PORÓWNANIE TYPÓW CECH")
        print("=" * 70)

        feature_sets = {
            'Static Only': [c for c in static_cols if c in X_train.columns],
            'Dynamic Only': [c for c in dynamic_cols if c in X_train.columns],
            'All Features': list(X_train.columns)
        }

        results = []
        models = self._get_test_models()

        for set_name, features in feature_sets.items():
            if not features:
                self.logger.warning(f"Brak cech dla zestawu: {set_name}")
                continue

            print(f"\n>>> Zestaw: {set_name} ({len(features)} cech)")

            X_train_subset = X_train[features]
            X_test_subset = X_test[features]

            for model_name, model in models.items():
                # Reset modelu
                model_fresh = models[model_name].__class__(**models[model_name].get_params())

                start_time = time.time()
                model_fresh.fit(X_train_subset, y_train)
                train_time = time.time() - start_time

                y_pred = model_fresh.predict(X_test_subset)

                accuracy = accuracy_score(y_test, y_pred)
                f1_macro = f1_score(y_test, y_pred, average='macro')

                results.append({
                    'Feature Set': set_name,
                    'N Features': len(features),
                    'Model': model_name,
                    'Accuracy': accuracy,
                    'F1 Macro': f1_macro,
                    'Train Time (s)': train_time
                })

                print(f"    {model_name}: Acc={accuracy:.4f}, F1={f1_macro:.4f}")

        results_df = pd.DataFrame(results)
        self.results['feature_types'] = results_df

        return results_df

    def run_feature_selection_experiment(self,
                                         X_train: pd.DataFrame,
                                         X_test: pd.DataFrame,
                                         y_train: np.ndarray,
                                         y_test: np.ndarray,
                                         k_values: List[int] = None) -> pd.DataFrame:
        """
        Eksperyment z różną liczbą wybranych cech.

        Args:
            X_train: Dane treningowe
            X_test: Dane testowe
            y_train: Etykiety treningowe
            y_test: Etykiety testowe
            k_values: Lista liczby cech do przetestowania

        Returns:
            DataFrame z wynikami
        """
        print("\n" + "=" * 70)
        print("EKSPERYMENT: SELEKCJA CECH (różna liczba)")
        print("=" * 70)

        if k_values is None:
            max_features = X_train.shape[1]
            k_values = [10, 25, 50, 75, 100, min(150, max_features), max_features]
            k_values = [k for k in k_values if k <= max_features]

        # Oblicz ważność cech za pomocą RF
        rf = RandomForestClassifier(n_estimators=100, random_state=self.random_state, n_jobs=-1)
        rf.fit(X_train, y_train)

        importance = pd.Series(rf.feature_importances_, index=X_train.columns)
        sorted_features = importance.sort_values(ascending=False).index.tolist()

        results = []
        models = self._get_test_models()

        for k in k_values:
            print(f"\n>>> Top {k} cech")

            top_features = sorted_features[:k]
            X_train_k = X_train[top_features]
            X_test_k = X_test[top_features]

            for model_name, model in models.items():
                model_fresh = models[model_name].__class__(**models[model_name].get_params())

                model_fresh.fit(X_train_k, y_train)
                y_pred = model_fresh.predict(X_test_k)

                accuracy = accuracy_score(y_test, y_pred)
                f1_macro = f1_score(y_test, y_pred, average='macro')

                results.append({
                    'N Features': k,
                    'Model': model_name,
                    'Accuracy': accuracy,
                    'F1 Macro': f1_macro
                })

                print(f"    {model_name}: F1={f1_macro:.4f}")

        results_df = pd.DataFrame(results)
        self.results['feature_selection'] = results_df

        return results_df

    def run_pca_experiment(self,
                           X_train: pd.DataFrame,
                           X_test: pd.DataFrame,
                           y_train: np.ndarray,
                           y_test: np.ndarray,
                           n_components_list: List[int] = None) -> pd.DataFrame:
        """
        Eksperyment z różną liczbą składowych PCA.

        Args:
            X_train: Dane treningowe
            X_test: Dane testowe
            y_train: Etykiety treningowe
            y_test: Etykiety testowe
            n_components_list: Lista liczby składowych

        Returns:
            DataFrame z wynikami
        """
        print("\n" + "=" * 70)
        print("EKSPERYMENT: PCA (różna liczba składowych)")
        print("=" * 70)

        max_components = min(X_train.shape[0], X_train.shape[1])

        if n_components_list is None:
            n_components_list = [5, 10, 25, 50, 75, 100]
            n_components_list = [n for n in n_components_list if n < max_components]

        results = []
        models = self._get_test_models()

        for n_components in n_components_list:
            print(f"\n>>> PCA: {n_components} składowych")

            pca = PCA(n_components=n_components, random_state=self.random_state)
            X_train_pca = pca.fit_transform(X_train)
            X_test_pca = pca.transform(X_test)

            variance_explained = pca.explained_variance_ratio_.sum()

            for model_name, model in models.items():
                model_fresh = models[model_name].__class__(**models[model_name].get_params())

                model_fresh.fit(X_train_pca, y_train)
                y_pred = model_fresh.predict(X_test_pca)

                f1_macro = f1_score(y_test, y_pred, average='macro')

                results.append({
                    'N Components': n_components,
                    'Variance Explained': variance_explained,
                    'Model': model_name,
                    'F1 Macro': f1_macro
                })

                print(f"    {model_name}: F1={f1_macro:.4f}, Var={variance_explained:.2%}")

        results_df = pd.DataFrame(results)
        self.results['pca'] = results_df

        return results_df

    def plot_experiment_results(self, save: bool = True):
        """
        Wizualizacja wyników eksperymentów.

        Args:
            save: Czy zapisać wykresy
        """
        self.logger.info("Generowanie wykresów eksperymentów...")

        n_plots = len(self.results)
        if n_plots == 0:
            self.logger.warning("Brak wyników do wizualizacji!")
            return

        fig, axes = plt.subplots(1, n_plots, figsize=(7 * n_plots, 6))
        if n_plots == 1:
            axes = [axes]

        plot_idx = 0

        # Feature Types
        if 'feature_types' in self.results:
            df = self.results['feature_types']
            pivot = df.pivot(index='Feature Set', columns='Model', values='F1 Macro')
            pivot.plot(kind='bar', ax=axes[plot_idx], width=0.8)
            axes[plot_idx].set_xlabel('Zestaw cech')
            axes[plot_idx].set_ylabel('F1 Macro')
            axes[plot_idx].set_title('F1 dla różnych typów cech', fontweight='bold')
            axes[plot_idx].legend(title='Model', bbox_to_anchor=(1.02, 1))
            axes[plot_idx].tick_params(axis='x', rotation=45)
            axes[plot_idx].set_ylim([0, 1])
            plot_idx += 1

        # Feature Selection
        if 'feature_selection' in self.results:
            df = self.results['feature_selection']
            for model in df['Model'].unique():
                model_df = df[df['Model'] == model]
                axes[plot_idx].plot(model_df['N Features'], model_df['F1 Macro'],
                                    marker='o', linewidth=2, label=model)
            axes[plot_idx].set_xlabel('Liczba cech')
            axes[plot_idx].set_ylabel('F1 Macro')
            axes[plot_idx].set_title('F1 vs Liczba cech', fontweight='bold')
            axes[plot_idx].legend()
            axes[plot_idx].grid(True, alpha=0.3)
            plot_idx += 1

        # PCA
        if 'pca' in self.results:
            df = self.results['pca']
            for model in df['Model'].unique():
                model_df = df[df['Model'] == model]
                axes[plot_idx].plot(model_df['N Components'], model_df['F1 Macro'],
                                    marker='o', linewidth=2, label=model)
            axes[plot_idx].set_xlabel('Liczba składowych PCA')
            axes[plot_idx].set_ylabel('F1 Macro')
            axes[plot_idx].set_title('F1 vs Składowe PCA', fontweight='bold')
            axes[plot_idx].legend()
            axes[plot_idx].grid(True, alpha=0.3)

        plt.tight_layout()

        if save:
            filepath = config.paths.FIGURES_DIR / 'feature_experiments.png'
            plt.savefig(filepath, dpi=config.FIGURE_DPI, bbox_inches='tight')
            self.logger.info(f"Zapisano: {filepath}")

        plt.show()

    def get_summary(self) -> Dict[str, pd.DataFrame]:
        """
        Zwraca podsumowanie wszystkich eksperymentów.

        Returns:
            Słownik z DataFrame'ami wyników
        """
        return self.results