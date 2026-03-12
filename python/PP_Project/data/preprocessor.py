"""
Klasa do przetwarzania danych CICMalDroid 2020
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import logging

from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, VarianceThreshold
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTEENN

import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import config


class DataPreprocessor:
    """
    Klasa do przetwarzania i przygotowania danych do modelowania.

    Funkcjonalności:
    - Czyszczenie danych (brakujące wartości, nieskończoności)
    - Skalowanie cech
    - Kodowanie etykiet
    - Podział train/test
    - Selekcja cech
    - Redukcja wymiarów (PCA)
    - Balansowanie klas (SMOTE)
    """

    def __init__(self, random_state: int = None):
        """
        Inicjalizacja preprocessora.

        Args:
            random_state: Ziarno dla powtarzalności
        """
        self.random_state = random_state or config.model.RANDOM_STATE
        self.logger = self._setup_logger()

        # Encodery i scalery
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()

        # Dane
        self.X_train: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[np.ndarray] = None
        self.y_test: Optional[np.ndarray] = None

        # Informacje o cechach
        self.feature_cols: List[str] = []
        self.label_col: Optional[str] = None
        self.selected_features: List[str] = []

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

    def _find_label_column(self, df: pd.DataFrame) -> Optional[str]:
        """Znajduje kolumnę z etykietą"""
        for col in config.features.LABEL_COLUMNS:
            if col in df.columns:
                return col
        return None

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Czyszczenie danych.

        Args:
            df: DataFrame do wyczyszczenia

        Returns:
            Wyczyszczony DataFrame
        """
        self.logger.info("Czyszczenie danych...")
        df = df.copy()

        # Znajdź kolumny numeryczne
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        # Obsługa wartości nieskończonych
        n_inf = np.isinf(df[numeric_cols]).sum().sum()
        if n_inf > 0:
            self.logger.info(f"Zastępowanie {n_inf} wartości nieskończonych")
            df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

        # Obsługa brakujących wartości
        n_missing = df[numeric_cols].isnull().sum().sum()
        if n_missing > 0:
            self.logger.info(f"Wypełnianie {n_missing} brakujących wartości (mediana)")
            for col in numeric_cols:
                if df[col].isnull().any():
                    df[col] = df[col].fillna(df[col].median())

        # Jeśli nadal są NaN (np. cała kolumna była NaN), wypełnij zerami
        df[numeric_cols] = df[numeric_cols].fillna(0)

        self.logger.info("Dane wyczyszczone")

        return df

    def prepare_features_and_labels(self,
                                    df: pd.DataFrame,
                                    label_col: Optional[str] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Rozdziela DataFrame na cechy (X) i etykiety (y).

        Args:
            df: DataFrame z danymi
            label_col: Nazwa kolumny z etykietą

        Returns:
            Tuple (X, y)
        """
        self.logger.info("Przygotowywanie cech i etykiet...")

        # Znajdź kolumnę etykiety
        if label_col is None:
            label_col = self._find_label_column(df)

        if label_col is None:
            raise ValueError("Nie znaleziono kolumny z etykietą!")

        self.label_col = label_col

        # Rozdziel na X i y
        y = df[label_col].copy()
        X = df.drop(columns=[label_col]).copy()

        # Zachowaj tylko kolumny numeryczne
        X = X.select_dtypes(include=[np.number])

        self.feature_cols = X.columns.tolist()
        self.logger.info(f"Liczba cech: {len(self.feature_cols)}")
        self.logger.info(f"Klasy: {y.unique().tolist()}")

        return X, y

    def encode_labels(self, y: pd.Series) -> np.ndarray:
        """
        Koduje etykiety tekstowe na numeryczne.

        Args:
            y: Serie z etykietami

        Returns:
            Zakodowane etykiety
        """
        y_encoded = self.label_encoder.fit_transform(y)

        self.logger.info("Mapowanie klas:")
        for cls, idx in zip(self.label_encoder.classes_, range(len(self.label_encoder.classes_))):
            count = (y == cls).sum()
            self.logger.info(f"  {idx}: {cls} ({count} próbek)")

        return y_encoded

    def split_data(self,
                   X: pd.DataFrame,
                   y: np.ndarray,
                   test_size: float = None,
                   stratify: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
        """
        Podział na zbiór treningowy i testowy.

        Args:
            X: Cechy
            y: Etykiety
            test_size: Rozmiar zbioru testowego
            stratify: Czy zachować proporcje klas

        Returns:
            Tuple (X_train, X_test, y_train, y_test)
        """
        test_size = test_size or config.model.TEST_SIZE

        self.logger.info(f"Podział danych: {1 - test_size:.0%} train, {test_size:.0%} test")

        stratify_param = y if stratify else None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=stratify_param
        )

        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

        self.logger.info(f"Zbiór treningowy: {len(X_train)} próbek")
        self.logger.info(f"Zbiór testowy: {len(X_test)} próbek")

        return X_train, X_test, y_train, y_test

    def scale_features(self,
                       X_train: pd.DataFrame,
                       X_test: pd.DataFrame,
                       method: str = 'standard') -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Skalowanie cech.

        Args:
            X_train: Cechy treningowe
            X_test: Cechy testowe
            method: Metoda skalowania ('standard' lub 'minmax')

        Returns:
            Tuple (X_train_scaled, X_test_scaled)
        """
        self.logger.info(f"Skalowanie cech (metoda: {method})...")

        if method == 'standard':
            self.scaler = StandardScaler()
        elif method == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Nieznana metoda skalowania: {method}")

        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )

        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )

        self.X_train = X_train_scaled
        self.X_test = X_test_scaled

        return X_train_scaled, X_test_scaled

    def select_features_variance(self,
                                 X: pd.DataFrame,
                                 threshold: float = 0.01) -> List[str]:
        """
        Usuwa cechy o niskiej wariancji.

        Args:
            X: DataFrame z cechami
            threshold: Próg wariancji

        Returns:
            Lista wybranych cech
        """
        self.logger.info(f"Selekcja cech (wariancja > {threshold})...")

        selector = VarianceThreshold(threshold=threshold)
        selector.fit(X)

        selected_mask = selector.get_support()
        selected_features = X.columns[selected_mask].tolist()

        removed = len(X.columns) - len(selected_features)
        self.logger.info(f"Usunięto {removed} cech o niskiej wariancji")
        self.logger.info(f"Pozostało {len(selected_features)} cech")

        return selected_features

    def select_features_kbest(self,
                              X_train: pd.DataFrame,
                              y_train: np.ndarray,
                              k: int = 50,
                              method: str = 'f_classif') -> List[str]:
        """
        Selekcja K najlepszych cech.

        Args:
            X_train: Cechy treningowe
            y_train: Etykiety treningowe
            k: Liczba cech do wyboru
            method: Metoda oceny ('f_classif' lub 'mutual_info')

        Returns:
            Lista wybranych cech
        """
        self.logger.info(f"Selekcja top {k} cech (metoda: {method})...")

        if method == 'f_classif':
            score_func = f_classif
        elif method == 'mutual_info':
            score_func = mutual_info_classif
        else:
            raise ValueError(f"Nieznana metoda: {method}")

        k = min(k, len(X_train.columns))

        selector = SelectKBest(score_func=score_func, k=k)
        selector.fit(X_train, y_train)

        selected_mask = selector.get_support()
        selected_features = X_train.columns[selected_mask].tolist()

        # Zapisz wyniki z ocenami
        feature_scores = pd.DataFrame({
            'Feature': X_train.columns,
            'Score': selector.scores_
        }).sort_values('Score', ascending=False)

        self.feature_scores_ = feature_scores
        self.selected_features = selected_features

        self.logger.info(f"Wybrano {len(selected_features)} cech")
        self.logger.info(f"Top 5: {selected_features[:5]}")

        return selected_features

    def apply_pca(self,
                  X_train: pd.DataFrame,
                  X_test: pd.DataFrame,
                  n_components: Union[int, float] = 0.95) -> Tuple[np.ndarray, np.ndarray, PCA]:
        """
        Redukcja wymiarów za pomocą PCA.

        Args:
            X_train: Cechy treningowe
            X_test: Cechy testowe
            n_components: Liczba składowych lub procent wariancji

        Returns:
            Tuple (X_train_pca, X_test_pca, pca_model)
        """
        self.logger.info(f"Stosowanie PCA (n_components={n_components})...")

        pca = PCA(n_components=n_components, random_state=self.random_state)

        X_train_pca = pca.fit_transform(X_train)
        X_test_pca = pca.transform(X_test)

        self.logger.info(f"Zredukowano z {X_train.shape[1]} do {X_train_pca.shape[1]} wymiarów")
        self.logger.info(f"Wyjaśniona wariancja: {pca.explained_variance_ratio_.sum():.2%}")

        self.pca_model_ = pca

        return X_train_pca, X_test_pca, pca

    def balance_classes(self,
                        X_train: pd.DataFrame,
                        y_train: np.ndarray,
                        method: str = 'smote') -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Balansowanie klas.

        Args:
            X_train: Cechy treningowe
            y_train: Etykiety treningowe
            method: Metoda balansowania ('smote', 'undersample', 'smoteenn')

        Returns:
            Tuple (X_balanced, y_balanced)
        """
        self.logger.info(f"Balansowanie klas (metoda: {method})...")
        self.logger.info(f"Przed: {dict(zip(*np.unique(y_train, return_counts=True)))}")

        if method == 'smote':
            sampler = SMOTE(random_state=self.random_state)
        elif method == 'undersample':
            sampler = RandomUnderSampler(random_state=self.random_state)
        elif method == 'smoteenn':
            sampler = SMOTEENN(random_state=self.random_state)
        else:
            raise ValueError(f"Nieznana metoda: {method}")

        X_balanced, y_balanced = sampler.fit_resample(X_train, y_train)

        # Konwersja z powrotem do DataFrame
        if isinstance(X_train, pd.DataFrame):
            X_balanced = pd.DataFrame(X_balanced, columns=X_train.columns)

        self.logger.info(f"Po: {dict(zip(*np.unique(y_balanced, return_counts=True)))}")

        return X_balanced, y_balanced

    def create_feature_subsets(self,
                               static_cols: List[str],
                               dynamic_cols: List[str]) -> Dict[str, List[str]]:
        """
        Tworzy różne podzbiory cech do eksperymentów.

        Args:
            static_cols: Lista kolumn statycznych
            dynamic_cols: Lista kolumn dynamicznych

        Returns:
            Słownik z podzbiorami cech
        """
        subsets = {
            'static': static_cols,
            'dynamic': dynamic_cols,
            'all': static_cols + dynamic_cols
        }

        # Jeśli mamy wyselekcjonowane cechy
        if hasattr(self, 'selected_features') and self.selected_features:
            subsets['selected'] = self.selected_features

            # Podział wyselekcjonowanych według typu
            subsets['selected_static'] = [f for f in self.selected_features if f in static_cols]
            subsets['selected_dynamic'] = [f for f in self.selected_features if f in dynamic_cols]

        self.logger.info("Utworzone podzbiory cech:")
        for name, cols in subsets.items():
            self.logger.info(f"  {name}: {len(cols)} cech")

        return subsets

    def full_pipeline(self,
                      df: pd.DataFrame,
                      select_k_best: int = 50,
                      apply_scaling: bool = True,
                      balance: bool = False) -> Dict:
        """
        Pełny pipeline przetwarzania danych.

        Args:
            df: Surowy DataFrame
            select_k_best: Liczba cech do wyboru (0 = bez selekcji)
            apply_scaling: Czy skalować cechy
            balance: Czy balansować klasy

        Returns:
            Słownik z przetworzonymi danymi
        """
        self.logger.info("=" * 60)
        self.logger.info("URUCHOMIENIE PEŁNEGO PIPELINE PRZETWARZANIA")
        self.logger.info("=" * 60)

        # 1. Czyszczenie
        df_clean = self.clean_data(df)

        # 2. Przygotowanie X i y
        X, y = self.prepare_features_and_labels(df_clean)

        # 3. Kodowanie etykiet
        y_encoded = self.encode_labels(y)

        # 4. Podział train/test
        X_train, X_test, y_train, y_test = self.split_data(X, y_encoded)

        # 5. Skalowanie
        if apply_scaling:
            X_train, X_test = self.scale_features(X_train, X_test)

        # 6. Selekcja cech
        selected_features = None
        if select_k_best > 0:
            selected_features = self.select_features_kbest(X_train, y_train, k=select_k_best)
            X_train = X_train[selected_features]
            X_test = X_test[selected_features]

        # 7. Balansowanie
        if balance:
            X_train, y_train = self.balance_classes(X_train, y_train)

        # Zapis do atrybutów
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

        self.logger.info("=" * 60)
        self.logger.info("PIPELINE ZAKOŃCZONY")
        self.logger.info(f"  X_train: {X_train.shape}")
        self.logger.info(f"  X_test: {X_test.shape}")
        self.logger.info("=" * 60)

        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'feature_cols': self.feature_cols,
            'selected_features': selected_features,
            'label_encoder': self.label_encoder,
            'scaler': self.scaler
        }