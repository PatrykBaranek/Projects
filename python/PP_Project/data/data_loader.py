"""
Klasa do ładowania danych CICMalDroid 2020 - WERSJA FINALNA
Poprawiona obsługa gdy kolumna Class jest tylko w pliku dynamicznym
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
import warnings

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import config


class DataLoader:
    """
    Klasa odpowiedzialna za ładowanie i wstępne przetwarzanie danych CICMalDroid 2020.

    Struktura danych CICMalDroid:
    - feature_vectors_static.csv: cechy statyczne (BEZ kolumny Class)
    - feature_vectors_syscallsbinders_frequency_5_Cat.csv: cechy dynamiczne (Z kolumną Class)
    """

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = Path(data_dir) if data_dir else config.paths.DATA_DIR
        self.logger = self._setup_logger()

        self.static_features: Optional[pd.DataFrame] = None
        self.dynamic_features: Optional[pd.DataFrame] = None
        self.combined_data: Optional[pd.DataFrame] = None

        self.static_cols: List[str] = []
        self.dynamic_cols: List[str] = []
        self.label_col: str = 'Class'
        self.labels: Optional[pd.Series] = None  # Przechowuje etykiety

    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger(self.__class__.__name__)
        logger.setLevel(logging.INFO)

        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)

        return logger

    def _is_problematic_column(self, col: str) -> bool:
        """Sprawdza czy kolumna jest problematyczna"""
        col_str = str(col)

        problematic_patterns = [
            'incognito', '+', '\\x', 'ADw', 'AD4', 'AXA',
            'intent.action', 'android.intent', 'Please replace',
            "Can't find", 'More than one', 'MEDIA_BUTTON',
            'Unnamed:', 'targetActivity', 'targetApi'
        ]

        for pattern in problematic_patterns:
            if pattern.lower() in col_str.lower():
                return True

        # Kolumny z bardzo długimi nazwami
        if len(col_str) > 100:
            return True

        # Kolumny zaczynające się od specjalnych znaków
        if col_str.startswith(("'", '"', '+', '-')):
            return True

        return False

    def _standardize_labels(self, labels: pd.Series) -> pd.Series:
        """Standaryzuje etykiety klas (1-5 na nazwy)"""
        # Konwertuj do int jeśli float
        if labels.dtype == 'float64':
            labels = labels.fillna(0).astype(int)

        # Mapowanie
        labels = labels.map(
            lambda x: config.features.CLASS_MAPPING.get(x, config.features.CLASS_MAPPING.get(str(x), str(x)))
        )

        return labels

    def load_dynamic_features(self, use_binders: bool = True) -> pd.DataFrame:
        """
        Ładuje cechy dynamiczne - TEN PLIK MA KOLUMNĘ CLASS!
        Musi być załadowany jako pierwszy.
        """
        if use_binders:
            filename = config.paths.SYSCALLS_BINDERS_FILE
        else:
            filename = config.paths.SYSCALLS_FILE

        filepath = self.data_dir / filename

        self.logger.info(f"Ładowanie cech dynamicznych z: {filepath}")

        if not filepath.exists():
            raise FileNotFoundError(f"Nie znaleziono pliku: {filepath}")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = pd.read_csv(filepath, low_memory=False)

        self.logger.info(f"Załadowano {len(df)} próbek, {len(df.columns)} kolumn")

        # Znajdź kolumnę Class
        if 'Class' in df.columns:
            self.label_col = 'Class'
        elif 'class' in df.columns:
            self.label_col = 'class'
        else:
            raise ValueError("Plik dynamiczny nie zawiera kolumny 'Class'!")

        self.logger.info(f"Kolumna etykiety: {self.label_col}")
        self.logger.info(f"Unikalne wartości: {df[self.label_col].unique()}")

        # Zapisz etykiety
        self.labels = self._standardize_labels(df[self.label_col].copy())
        self.logger.info(f"Klasy po standaryzacji: {self.labels.unique()}")

        # Usuń kolumnę etykiety z cech
        feature_df = df.drop(columns=[self.label_col])

        # Usuń problematyczne kolumny
        cols_to_keep = [col for col in feature_df.columns if not self._is_problematic_column(col)]
        feature_df = feature_df[cols_to_keep]

        # Wybierz tylko numeryczne
        feature_df = feature_df.select_dtypes(include=[np.number])

        # Obsługa NaN i inf
        feature_df = feature_df.replace([np.inf, -np.inf], np.nan)
        feature_df = feature_df.fillna(0)

        self.dynamic_cols = feature_df.columns.tolist()
        self.dynamic_features = feature_df

        self.logger.info(f"Cechy dynamiczne: {len(self.dynamic_cols)} cech")

        return feature_df

    def load_static_features(self, max_features: int = None) -> pd.DataFrame:
        """
        Ładuje cechy statyczne - TEN PLIK NIE MA KOLUMNY CLASS!
        Etykiety muszą pochodzić z pliku dynamicznego.
        """
        max_features = max_features or config.features.MAX_FEATURES
        filepath = self.data_dir / config.paths.STATIC_FEATURES_FILE

        self.logger.info(f"Ładowanie cech statycznych z: {filepath}")

        if not filepath.exists():
            raise FileNotFoundError(f"Nie znaleziono pliku: {filepath}")

        # Wczytaj dane
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = pd.read_csv(filepath, low_memory=False)

        self.logger.info(f"Załadowano {len(df)} próbek, {len(df.columns)} kolumn (surowe)")

        # Usuń problematyczne kolumny
        self.logger.info("Usuwanie problematycznych kolumn...")
        cols_to_keep = []
        cols_removed = 0

        for col in df.columns:
            if self._is_problematic_column(col):
                cols_removed += 1
            else:
                cols_to_keep.append(col)

        df = df[cols_to_keep]
        self.logger.info(f"Usunięto {cols_removed} problematycznych kolumn")
        self.logger.info(f"Pozostało {len(df.columns)} kolumn")

        # Wybierz tylko numeryczne
        df = df.select_dtypes(include=[np.number])
        self.logger.info(f"Po selekcji numerycznych: {len(df.columns)} kolumn")

        # Obsługa NaN i inf
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(0)

        # Redukcja liczby cech przez wariancję
        if len(df.columns) > max_features:
            self.logger.info(f"Redukcja z {len(df.columns)} do {max_features} cech...")

            variances = df.var()
            variances = variances[variances > 0]  # Usuń zerową wariancję
            top_features = variances.nlargest(max_features).index.tolist()
            df = df[top_features]

            self.logger.info(f"Wybrano {len(df.columns)} cech o najwyższej wariancji")

        self.static_cols = df.columns.tolist()
        self.static_features = df

        self.logger.info(f"Cechy statyczne (finalne): {len(self.static_cols)} cech")

        return df

    def load_all_data(self, use_binders: bool = True, max_static_features: int = None) -> Dict[str, pd.DataFrame]:
        """
        Ładuje wszystkie dane.
        WAŻNE: Najpierw ładuje dynamiczne (gdzie jest Class), potem statyczne.
        """
        self.logger.info("="*60)
        self.logger.info("ŁADOWANIE WSZYSTKICH DANYCH")
        self.logger.info("="*60)

        data = {}

        # NAJPIERW ładuj dane dynamiczne (mają kolumnę Class!)
        try:
            data['dynamic'] = self.load_dynamic_features(use_binders=use_binders)
            self.logger.info(f"✓ Załadowano dane dynamiczne: {len(self.dynamic_cols)} cech")
            self.logger.info(f"✓ Załadowano etykiety: {len(self.labels)} próbek")
        except FileNotFoundError as e:
            self.logger.error(f"Nie można załadować cech dynamicznych: {e}")
            raise  # To jest krytyczne - potrzebujemy kolumny Class

        # POTEM ładuj dane statyczne (nie mają kolumny Class)
        try:
            data['static'] = self.load_static_features(max_features=max_static_features)
            self.logger.info(f"✓ Załadowano dane statyczne: {len(self.static_cols)} cech")
        except FileNotFoundError as e:
            self.logger.warning(f"Nie można załadować cech statycznych: {e}")
        except Exception as e:
            self.logger.warning(f"Błąd przy ładowaniu cech statycznych: {e}")

        return data

    def combine_features(self, static: bool = True, dynamic: bool = True) -> pd.DataFrame:
        """
        Łączy cechy statyczne i dynamiczne.
        Etykiety pochodzą z pliku dynamicznego.
        """
        self.logger.info("Łączenie cech...")

        # Sprawdź czy mamy etykiety
        if self.labels is None:
            raise ValueError("Brak etykiet! Najpierw załaduj dane dynamiczne.")

        have_static = static and self.static_features is not None
        have_dynamic = dynamic and self.dynamic_features is not None

        if not have_static and not have_dynamic:
            raise ValueError("Brak danych do połączenia!")

        # Przygotuj listy DataFrame do połączenia
        dfs_to_concat = []

        if have_dynamic:
            dfs_to_concat.append(self.dynamic_features.reset_index(drop=True))

        if have_static:
            # Sprawdź czy liczba wierszy się zgadza
            if have_dynamic and len(self.static_features) != len(self.dynamic_features):
                self.logger.warning(
                    f"Różna liczba wierszy: static={len(self.static_features)}, "
                    f"dynamic={len(self.dynamic_features)}"
                )
                min_rows = min(len(self.static_features), len(self.dynamic_features))
                static_df = self.static_features.head(min_rows).reset_index(drop=True)
            else:
                static_df = self.static_features.reset_index(drop=True)

            # Dodaj prefix do nazw kolumn statycznych aby uniknąć konfliktów
            static_df.columns = [f"static_{col}" for col in static_df.columns]
            self.static_cols = static_df.columns.tolist()

            dfs_to_concat.append(static_df)

        # Połącz wszystkie cechy
        combined = pd.concat(dfs_to_concat, axis=1)

        # Dodaj etykiety
        if len(self.labels) != len(combined):
            self.logger.warning(f"Dostosowuję liczbę etykiet: {len(self.labels)} -> {len(combined)}")
            labels_to_use = self.labels.head(len(combined)).reset_index(drop=True)
        else:
            labels_to_use = self.labels.reset_index(drop=True)

        combined[self.label_col] = labels_to_use.values

        self.combined_data = combined

        n_features = len(combined.columns) - 1  # -1 bo Class
        self.logger.info(f"Połączony zbiór: {len(combined)} próbek, {n_features} cech")
        self.logger.info(f"Kolumna etykiety: {self.label_col}")

        return combined

    def get_class_distribution(self, df: Optional[pd.DataFrame] = None) -> pd.Series:
        """Zwraca rozkład klas"""
        if df is None:
            if self.combined_data is not None:
                df = self.combined_data
            elif self.labels is not None:
                return self.labels.value_counts()
            else:
                raise ValueError("Brak załadowanych danych!")

        if self.label_col not in df.columns:
            raise ValueError(f"Brak kolumny '{self.label_col}' w danych!")

        return df[self.label_col].value_counts()

    def print_summary(self):
        """Wyświetla podsumowanie załadowanych danych"""
        print("\n" + "="*60)
        print("PODSUMOWANIE ZAŁADOWANYCH DANYCH")
        print("="*60)

        if self.dynamic_features is not None:
            print(f"\n📊 Cechy dynamiczne:")
            print(f"   - Próbki: {len(self.dynamic_features)}")
            print(f"   - Cechy: {len(self.dynamic_cols)}")

        if self.static_features is not None:
            print(f"\n📊 Cechy statyczne:")
            print(f"   - Próbki: {len(self.static_features)}")
            print(f"   - Cechy: {len(self.static_cols)}")

        if self.combined_data is not None:
            n_features = len(self.combined_data.columns) - 1
            print(f"\n📊 Dane połączone:")
            print(f"   - Próbki: {len(self.combined_data)}")
            print(f"   - Cechy: {n_features}")

        if self.labels is not None:
            print(f"\n📊 Rozkład klas:")
            class_dist = self.labels.value_counts()
            total = len(self.labels)
            for cls, count in class_dist.items():
                pct = count / total * 100
                print(f"     • {cls}: {count} ({pct:.1f}%)")

        print("="*60)

    def get_feature_info(self) -> Dict:
        """Zwraca informacje o cechach"""
        return {
            'static_cols': self.static_cols,
            'dynamic_cols': self.dynamic_cols,
            'label_col': self.label_col,
            'n_static': len(self.static_cols),
            'n_dynamic': len(self.dynamic_cols),
            'n_total': len(self.static_cols) + len(self.dynamic_cols)
        }