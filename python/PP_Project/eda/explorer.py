"""
Klasa do eksploracyjnej analizy danych (EDA) - POPRAWIONA WERSJA
Używa backendu Agg (bez okien GUI)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Backend bez GUI
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import logging

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import config


class EDAExplorer:
    """
    Klasa do eksploracyjnej analizy danych CICMalDroid 2020.
    POPRAWIONA - zapisuje wykresy do plików zamiast wyświetlać.
    """

    def __init__(self,
                 df: pd.DataFrame,
                 label_col: str,
                 static_cols: List[str] = None,
                 dynamic_cols: List[str] = None,
                 output_dir: Path = None):
        """
        Inicjalizacja eksploratora.
        """
        self.df = df.copy()
        self.label_col = label_col
        self.static_cols = static_cols or []
        self.dynamic_cols = dynamic_cols or []
        self.output_dir = output_dir or config.paths.FIGURES_DIR

        # Wszystkie kolumny cech (tylko numeryczne)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.feature_cols = [col for col in numeric_cols if col != label_col]

        self.logger = self._setup_logger()

        # Ustawienia wizualizacji
        plt.style.use('seaborn-v0_8-whitegrid')
        self.colors = {
            'Benign': '#2ecc71',
            'Adware': '#e74c3c',
            'Banking': '#3498db',
            'SMS': '#f39c12',
            'Riskware': '#9b59b6'
        }

    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger(self.__class__.__name__)
        logger.setLevel(logging.INFO)

        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)

        return logger

    def _save_figure(self, name: str):
        """Zapisuje wykres do pliku"""
        filepath = self.output_dir / f"{name}.{config.FIGURE_FORMAT}"
        plt.savefig(filepath, dpi=config.FIGURE_DPI, bbox_inches='tight', facecolor='white')
        plt.close()  # Zamknij figurę aby zwolnić pamięć
        self.logger.info(f"Zapisano: {filepath}")

    def basic_statistics(self) -> pd.DataFrame:
        """Generuje podstawowe statystyki danych."""
        print("\n" + "="*70)
        print("PODSTAWOWE STATYSTYKI DANYCH")
        print("="*70)

        print(f"\n📊 Wymiary danych: {self.df.shape}")
        print(f"📊 Liczba próbek: {len(self.df)}")
        print(f"📊 Liczba cech numerycznych: {len(self.feature_cols)}")

        # Rozkład klas
        print(f"\n📊 Rozkład klas:")
        class_dist = self.df[self.label_col].value_counts()
        for cls, count in class_dist.items():
            pct = count / len(self.df) * 100
            print(f"   • {cls}: {count} ({pct:.1f}%)")

        # Typy danych
        print(f"\n📊 Typy danych:")
        dtype_counts = self.df.dtypes.value_counts()
        for dtype, count in dtype_counts.items():
            print(f"   • {dtype}: {count}")

        # Brakujące wartości w cechach numerycznych
        missing = self.df[self.feature_cols].isnull().sum()
        total_missing = missing.sum()
        print(f"\n📊 Brakujące wartości w cechach: {total_missing}")

        return self.df[self.feature_cols].describe()

    def plot_class_distribution(self, save: bool = True):
        """Wizualizacja rozkładu klas"""
        self.logger.info("Generowanie wykresu rozkładu klas...")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        class_counts = self.df[self.label_col].value_counts()
        colors = [self.colors.get(str(cls), '#666666') for cls in class_counts.index]

        # Wykres słupkowy
        bars = axes[0].bar(range(len(class_counts)), class_counts.values, color=colors, edgecolor='black')
        axes[0].set_xticks(range(len(class_counts)))
        axes[0].set_xticklabels(class_counts.index, rotation=45, ha='right')
        axes[0].set_xlabel('Kategoria', fontsize=12)
        axes[0].set_ylabel('Liczba próbek', fontsize=12)
        axes[0].set_title('Rozkład klas w zbiorze danych', fontsize=14, fontweight='bold')

        for bar, count in zip(bars, class_counts.values):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                        f'{count}', ha='center', va='bottom', fontsize=10, fontweight='bold')

        # Wykres kołowy
        axes[1].pie(class_counts.values, labels=class_counts.index, autopct='%1.1f%%',
                   colors=colors, explode=[0.05]*len(class_counts), shadow=True,
                   textprops={'fontsize': 11})
        axes[1].set_title('Procentowy rozkład klas', fontsize=14, fontweight='bold')

        plt.tight_layout()

        if save:
            self._save_figure('class_distribution')
        else:
            plt.close()

    def plot_feature_distributions(self, top_n: int = 12, save: bool = True) -> pd.DataFrame:
        """Rozkład najważniejszych cech według klasy."""
        self.logger.info(f"Generowanie rozkładu top {top_n} cech...")

        # Przygotuj dane numeryczne
        X = self.df[self.feature_cols].copy()
        X = X.fillna(0).replace([np.inf, -np.inf], 0)
        y = self.df[self.label_col]

        # Oblicz ważność cech
        try:
            selector = SelectKBest(score_func=f_classif, k=min(top_n, len(self.feature_cols)))
            selector.fit(X, y)

            feature_scores = pd.DataFrame({
                'Feature': self.feature_cols,
                'Score': selector.scores_
            }).sort_values('Score', ascending=False)
        except Exception as e:
            self.logger.warning(f"Błąd przy obliczaniu ważności cech: {e}")
            # Fallback - użyj wariancji
            variances = X.var()
            feature_scores = pd.DataFrame({
                'Feature': self.feature_cols,
                'Score': variances.values
            }).sort_values('Score', ascending=False)

        top_features = feature_scores.head(top_n)['Feature'].tolist()

        # Wizualizacja
        n_cols = 4
        n_rows = (top_n + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4*n_rows))
        axes = axes.flatten()

        for idx, feature in enumerate(top_features):
            for cls in self.df[self.label_col].unique():
                data = self.df[self.df[self.label_col] == cls][feature].dropna()
                color = self.colors.get(str(cls), '#666666')
                axes[idx].hist(data, alpha=0.5, label=str(cls), bins=30, color=color)

            axes[idx].set_title(f'{feature[:30]}...', fontsize=10, fontweight='bold')
            axes[idx].set_xlabel('Wartość', fontsize=9)
            axes[idx].set_ylabel('Częstość', fontsize=9)
            axes[idx].tick_params(labelsize=8)

        for idx in range(top_n, len(axes)):
            axes[idx].set_visible(False)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper right', fontsize=10)

        plt.suptitle(f'Top {top_n} najważniejszych cech według klas', fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save:
            self._save_figure('top_features_distribution')
        else:
            plt.close()

        return feature_scores

    def plot_correlation_matrix(self, feature_type: str = 'all', max_features: int = 30, save: bool = True):
        """Macierz korelacji."""
        self.logger.info(f"Generowanie macierzy korelacji dla: {feature_type}...")

        if feature_type == 'static' and self.static_cols:
            cols = [c for c in self.static_cols if c in self.feature_cols][:max_features]
            title = 'Macierz korelacji - Cechy Statyczne'
        elif feature_type == 'dynamic' and self.dynamic_cols:
            cols = [c for c in self.dynamic_cols if c in self.feature_cols][:max_features]
            title = 'Macierz korelacji - Cechy Dynamiczne'
        else:
            cols = self.feature_cols[:max_features]
            title = 'Macierz korelacji - Wszystkie cechy'

        if len(cols) < 2:
            self.logger.warning(f"Za mało kolumn dla typu {feature_type}")
            return

        corr_matrix = self.df[cols].corr()

        plt.figure(figsize=(16, 14))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

        sns.heatmap(corr_matrix, mask=mask, annot=False, cmap='RdBu_r',
                   center=0, square=True, linewidths=0.5,
                   cbar_kws={"shrink": 0.8})

        plt.title(title, fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right', fontsize=8)
        plt.yticks(fontsize=8)
        plt.tight_layout()

        if save:
            self._save_figure(f'correlation_{feature_type}')
        else:
            plt.close()

    def plot_boxplots(self, features: List[str] = None, n_features: int = 8, save: bool = True):
        """Boxploty wybranych cech według klas."""
        self.logger.info("Generowanie boxplotów...")

        if features is None:
            # Wybierz cechy o najwyższej wariancji
            variances = self.df[self.feature_cols].var().sort_values(ascending=False)
            features = variances.head(n_features).index.tolist()

        n_features = min(len(features), 8)
        features = features[:n_features]

        n_cols = 4
        n_rows = (n_features + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4*n_rows))
        axes = axes.flatten()

        for idx, feature in enumerate(features):
            data_to_plot = [self.df[self.df[self.label_col] == cls][feature].dropna()
                           for cls in sorted(self.df[self.label_col].unique())]

            bp = axes[idx].boxplot(data_to_plot, patch_artist=True,
                                   labels=sorted(self.df[self.label_col].unique()))

            for patch, cls in zip(bp['boxes'], sorted(self.df[self.label_col].unique())):
                patch.set_facecolor(self.colors.get(str(cls), '#666666'))
                patch.set_alpha(0.7)

            axes[idx].set_title(feature[:25], fontsize=11, fontweight='bold')
            axes[idx].set_xlabel('Klasa', fontsize=9)
            axes[idx].set_ylabel('Wartość', fontsize=9)
            axes[idx].tick_params(axis='x', rotation=45, labelsize=8)

        for idx in range(n_features, len(axes)):
            axes[idx].set_visible(False)

        plt.suptitle('Rozkład cech według kategorii malware', fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save:
            self._save_figure('boxplots_by_class')
        else:
            plt.close()

    def plot_pca_visualization(self, save: bool = True) -> PCA:
        """Wizualizacja PCA 2D i 3D."""
        self.logger.info("Generowanie wizualizacji PCA...")

        # Przygotowanie danych
        X = self.df[self.feature_cols].copy()
        X = X.fillna(0).replace([np.inf, -np.inf], 0)
        y = self.df[self.label_col]

        # Standaryzacja
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # PCA 2D
        pca_2d = PCA(n_components=2, random_state=config.model.RANDOM_STATE)
        X_pca_2d = pca_2d.fit_transform(X_scaled)

        # PCA 3D
        pca_3d = PCA(n_components=3, random_state=config.model.RANDOM_STATE)
        X_pca_3d = pca_3d.fit_transform(X_scaled)

        fig = plt.figure(figsize=(16, 6))

        # Wykres 2D
        ax1 = fig.add_subplot(121)
        for cls in sorted(y.unique()):
            mask = y == cls
            color = self.colors.get(str(cls), '#666666')
            ax1.scatter(X_pca_2d[mask, 0], X_pca_2d[mask, 1],
                       c=color, label=str(cls), alpha=0.6, s=30)

        ax1.set_xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}%)', fontsize=11)
        ax1.set_ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}%)', fontsize=11)
        ax1.set_title('PCA 2D - Wizualizacja klas', fontsize=12, fontweight='bold')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)

        # Wykres 3D
        ax2 = fig.add_subplot(122, projection='3d')
        for cls in sorted(y.unique()):
            mask = y == cls
            color = self.colors.get(str(cls), '#666666')
            ax2.scatter(X_pca_3d[mask, 0], X_pca_3d[mask, 1], X_pca_3d[mask, 2],
                       c=color, label=str(cls), alpha=0.6, s=20)

        ax2.set_xlabel(f'PC1 ({pca_3d.explained_variance_ratio_[0]*100:.1f}%)', fontsize=9)
        ax2.set_ylabel(f'PC2 ({pca_3d.explained_variance_ratio_[1]*100:.1f}%)', fontsize=9)
        ax2.set_zlabel(f'PC3 ({pca_3d.explained_variance_ratio_[2]*100:.1f}%)', fontsize=9)
        ax2.set_title('PCA 3D - Wizualizacja klas', fontsize=12, fontweight='bold')

        plt.tight_layout()

        if save:
            self._save_figure('pca_visualization')
        else:
            plt.close()

        # Wykres wyjaśnionej wariancji
        self._plot_explained_variance(X_scaled, save)

        return pca_2d

    def _plot_explained_variance(self, X_scaled: np.ndarray, save: bool = True):
        """Wykres wyjaśnionej wariancji PCA"""
        n_components = min(100, X_scaled.shape[1], X_scaled.shape[0])
        pca_full = PCA(n_components=n_components, random_state=config.model.RANDOM_STATE)
        pca_full.fit(X_scaled)

        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        n_show = min(30, len(pca_full.explained_variance_ratio_))
        plt.bar(range(1, n_show+1), pca_full.explained_variance_ratio_[:n_show], color='steelblue')
        plt.xlabel('Składowa główna', fontsize=11)
        plt.ylabel('Wyjaśniona wariancja', fontsize=11)
        plt.title('Wyjaśniona wariancja przez składowe PCA', fontsize=12, fontweight='bold')

        plt.subplot(1, 2, 2)
        cumsum = np.cumsum(pca_full.explained_variance_ratio_)
        plt.plot(range(1, len(cumsum)+1), cumsum, 'b-', linewidth=2)
        plt.axhline(y=0.95, color='r', linestyle='--', label='95% wariancji')
        plt.axhline(y=0.99, color='orange', linestyle='--', label='99% wariancji')
        plt.xlabel('Liczba składowych', fontsize=11)
        plt.ylabel('Skumulowana wyjaśniona wariancja', fontsize=11)
        plt.title('Skumulowana wyjaśniona wariancja', fontsize=12, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()

        if save:
            self._save_figure('pca_explained_variance')
        else:
            plt.close()

        # Informacja o liczbie składowych
        if len(cumsum) > 0:
            n_95 = np.argmax(cumsum >= 0.95) + 1 if any(cumsum >= 0.95) else len(cumsum)
            n_99 = np.argmax(cumsum >= 0.99) + 1 if any(cumsum >= 0.99) else len(cumsum)
            print(f"\n📊 Składowe PCA dla 95% wariancji: {n_95}")
            print(f"📊 Składowe PCA dla 99% wariancji: {n_99}")

    def plot_tsne_visualization(self, n_samples: int = 2000, perplexity: int = 30, save: bool = True):
        """Wizualizacja t-SNE."""
        self.logger.info(f"Generowanie wizualizacji t-SNE (n={n_samples})...")

        # Losowa próbka dla przyspieszenia
        if len(self.df) > n_samples:
            sample_idx = np.random.choice(len(self.df), n_samples, replace=False)
            df_sample = self.df.iloc[sample_idx]
        else:
            df_sample = self.df

        X = df_sample[self.feature_cols].copy()
        X = X.fillna(0).replace([np.inf, -np.inf], 0)
        y = df_sample[self.label_col]

        # Standaryzacja
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # t-SNE
        try:
            tsne = TSNE(n_components=2, perplexity=perplexity,
                       random_state=config.model.RANDOM_STATE, n_iter=1000)
            X_tsne = tsne.fit_transform(X_scaled)

            plt.figure(figsize=(12, 10))

            for cls in sorted(y.unique()):
                mask = y == cls
                color = self.colors.get(str(cls), '#666666')
                plt.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                           c=color, label=str(cls), alpha=0.6, s=40)

            plt.xlabel('t-SNE 1', fontsize=12)
            plt.ylabel('t-SNE 2', fontsize=12)
            plt.title(f't-SNE Wizualizacja (perplexity={perplexity}, n={len(df_sample)})',
                     fontsize=14, fontweight='bold')
            plt.legend(loc='best', fontsize=10)
            plt.grid(True, alpha=0.3)

            plt.tight_layout()

            if save:
                self._save_figure('tsne_visualization')
            else:
                plt.close()

        except Exception as e:
            self.logger.warning(f"Błąd przy t-SNE: {e}")

    def plot_feature_importance(self, top_n: int = 25, save: bool = True) -> pd.DataFrame:
        """Analiza i wizualizacja ważności cech."""
        self.logger.info("Obliczanie ważności cech (Random Forest)...")

        # Przygotowanie danych
        X = self.df[self.feature_cols].copy()
        X = X.fillna(0).replace([np.inf, -np.inf], 0)
        y = self.df[self.label_col]

        # Trenowanie Random Forest
        rf = RandomForestClassifier(n_estimators=100, max_depth=10,
                                   random_state=config.model.RANDOM_STATE, n_jobs=-1)
        rf.fit(X, y)

        # DataFrame z ważnością
        importance_df = pd.DataFrame({
            'Feature': self.feature_cols,
            'Importance': rf.feature_importances_
        }).sort_values('Importance', ascending=False)

        # Dodaj typ cechy
        def get_feature_type(col):
            if col in self.static_cols:
                return 'Static'
            elif col in self.dynamic_cols:
                return 'Dynamic'
            else:
                return 'Other'

        importance_df['Type'] = importance_df['Feature'].apply(get_feature_type)

        # Wizualizacja
        fig, axes = plt.subplots(1, 2, figsize=(18, 8))

        # Top N cech
        top_df = importance_df.head(top_n)
        type_colors = {'Static': '#3498db', 'Dynamic': '#e74c3c', 'Other': '#95a5a6'}
        bar_colors = [type_colors.get(t, '#666666') for t in top_df['Type']]

        bars = axes[0].barh(range(len(top_df)), top_df['Importance'], color=bar_colors)
        axes[0].set_yticks(range(len(top_df)))
        axes[0].set_yticklabels([f[:30] for f in top_df['Feature']], fontsize=9)
        axes[0].invert_yaxis()
        axes[0].set_xlabel('Ważność (Random Forest)', fontsize=11)
        axes[0].set_title(f'Top {top_n} najważniejszych cech', fontsize=12, fontweight='bold')

        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor=type_colors[t], label=t) for t in type_colors]
        axes[0].legend(handles=legend_elements, loc='lower right')

        # Średnia ważność według typu
        type_importance = importance_df.groupby('Type')['Importance'].agg(['mean', 'sum', 'count'])
        type_importance = type_importance.sort_values('mean', ascending=True)

        bar_colors = [type_colors.get(t, '#666666') for t in type_importance.index]
        bars = axes[1].barh(type_importance.index, type_importance['mean'], color=bar_colors)
        axes[1].set_xlabel('Średnia ważność cech', fontsize=11)
        axes[1].set_title('Średnia ważność według typu cech', fontsize=12, fontweight='bold')

        for bar, val in zip(bars, type_importance['mean']):
            axes[1].text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                        f'{val:.4f}', va='center', fontsize=10)

        plt.tight_layout()

        if save:
            self._save_figure('feature_importance')
        else:
            plt.close()

        return importance_df

    def run_full_eda(self, save_figures: bool = True, skip_tsne: bool = False) -> Dict:
        """
        Uruchamia pełną eksploracyjną analizę danych.
        """
        print("\n" + "="*70)
        print("ROZPOCZYNAM PEŁNĄ EKSPLORACYJNĄ ANALIZĘ DANYCH")
        print("="*70)

        results = {}

        # 1. Statystyki podstawowe
        print("\n>>> Statystyki podstawowe...")
        results['statistics'] = self.basic_statistics()

        # 2. Rozkład klas
        print("\n>>> Wizualizacja rozkładu klas...")
        self.plot_class_distribution(save=save_figures)

        # 3. Rozkład cech
        print("\n>>> Analiza rozkładu cech...")
        results['feature_scores'] = self.plot_feature_distributions(save=save_figures)

        # 4. Boxploty
        print("\n>>> Generowanie boxplotów...")
        self.plot_boxplots(save=save_figures)

        # 5. Macierze korelacji
        print("\n>>> Generowanie macierzy korelacji...")
        self.plot_correlation_matrix('all', save=save_figures)

        # 6. PCA
        print("\n>>> Analiza PCA...")
        results['pca'] = self.plot_pca_visualization(save=save_figures)

        # 7. t-SNE (opcjonalnie - czasochłonne)
        if not skip_tsne:
            print("\n>>> Obliczanie t-SNE (może potrwać kilka minut)...")
            self.plot_tsne_visualization(save=save_figures)
        else:
            print("\n>>> Pomijanie t-SNE...")

        # 8. Ważność cech
        print("\n>>> Analiza ważności cech...")
        results['importance'] = self.plot_feature_importance(save=save_figures)

        print("\n" + "="*70)
        print("ANALIZA EDA ZAKOŃCZONA!")
        print(f"Wykresy zapisane w: {self.output_dir}")
        print("="*70)

        return results