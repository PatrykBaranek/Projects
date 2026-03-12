"""
Konfiguracja projektu CICMalDroid 2020
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional

# NAPRAWIENIE PROBLEMU Z TKINTER - ustawienie backendu przed importem matplotlib
import matplotlib
matplotlib.use('Agg')  # Backend bez GUI - zapisuje do plików

@dataclass
class PathConfig:
    """Konfiguracja ścieżek"""
    PROJECT_ROOT: Path = Path(__file__).parent

    # Ścieżka do danych - TWOJA ŚCIEŻKA
    DATA_DIR: Path = Path(r"C:\Users\cien2\Downloads\CSV")

    # Pliki danych
    STATIC_FEATURES_FILE: str = "feature_vectors_static.csv"
    SYSCALL_UNIQUE_FILE: str = "syscall_unique.csv"
    SYSCALLS_BINDERS_FILE: str = "feature_vectors_syscallsbinders_frequency_5_Cat.csv"
    SYSCALLS_FILE: str = "feature_vectors_syscalls_frequency_5_Cat.csv"

    # Foldery wyjściowe
    OUTPUT_DIR: Path = field(default_factory=lambda: Path(__file__).parent / "output")
    FIGURES_DIR: Path = field(default_factory=lambda: Path(__file__).parent / "output" / "figures")
    MODELS_DIR: Path = field(default_factory=lambda: Path(__file__).parent / "output" / "models")
    REPORTS_DIR: Path = field(default_factory=lambda: Path(__file__).parent / "output" / "reports")

    def __post_init__(self):
        """Tworzenie folderów jeśli nie istnieją"""
        for dir_path in [self.OUTPUT_DIR, self.FIGURES_DIR, self.MODELS_DIR, self.REPORTS_DIR]:
            dir_path.mkdir(parents=True, exist_ok=True)

    def get_data_path(self, filename: str) -> Path:
        return self.DATA_DIR / filename


@dataclass
class ModelConfig:
    """Konfiguracja modeli"""
    RANDOM_STATE: int = 42
    TEST_SIZE: float = 0.2
    CV_FOLDS: int = 5

    # Random Forest
    RF_N_ESTIMATORS: int = 100  # Zmniejszone dla szybkości
    RF_MAX_DEPTH: int = 15
    RF_MIN_SAMPLES_SPLIT: int = 5

    # XGBoost
    XGB_N_ESTIMATORS: int = 100
    XGB_MAX_DEPTH: int = 8
    XGB_LEARNING_RATE: float = 0.1

    # LightGBM
    LGBM_N_ESTIMATORS: int = 100
    LGBM_MAX_DEPTH: int = 8
    LGBM_LEARNING_RATE: float = 0.1

    # Neural Network
    NN_EPOCHS: int = 50
    NN_BATCH_SIZE: int = 64
    NN_PATIENCE: int = 10


@dataclass
class FeatureConfig:
    """Konfiguracja cech"""
    LABEL_COLUMNS: List[str] = field(default_factory=lambda: ['Class', 'class', 'Label', 'label', 'Category'])

    IGNORE_COLUMNS: List[str] = field(default_factory=lambda: [
        'Hash', 'hash', 'SHA256', 'MD5', 'Package', 'package_name',
        'incognito.incognito.incognito.incognito.package',
        'incognito.incognito.incognito.package',
        'incognito.incognito.package',
        'incognito.package',
        'is_valid_APK',
        'incognito.is_valid_APK',
        'incognito.main_activity',
        'incognito.incognito.is_valid_APK',
        'incognito.incognito.main_activity',
        'incognito.incognito.incognito.main_activity',
        'incognito.incognito.incognito.is_valid_APK',
        'incognito.incognito.incognito.incognito.main_activity',
        'incognito.incognito.incognito.incognito.is_valid_APK'
    ])

    # Mapowanie klas NUMERYCZNYCH na nazwy
    CLASS_MAPPING: Dict = field(default_factory=lambda: {
        1: 'Adware',
        2: 'Banking',
        3: 'Benign',
        4: 'Riskware',
        5: 'SMS',
        '1': 'Adware',
        '2': 'Banking',
        '3': 'Benign',
        '4': 'Riskware',
        '5': 'SMS',
    })

    # Maksymalna liczba cech do użycia (dla wydajności)
    MAX_FEATURES: int = 1000


@dataclass
class Config:
    """Główna konfiguracja projektu"""
    paths: PathConfig = field(default_factory=PathConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)

    FIGURE_DPI: int = 150
    FIGURE_FORMAT: str = 'png'
    VERBOSE: bool = True


config = Config()