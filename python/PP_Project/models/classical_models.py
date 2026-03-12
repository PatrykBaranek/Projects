"""
Modele klasyczne do klasyfikacji malware
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import logging
import time
import joblib

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, classification_report, confusion_matrix)

import xgboost as xgb
import lightgbm as lgb

import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import config


class ClassicalModels:
    """
    Klasa do budowy, trenowania i ewaluacji klasycznych modeli ML.

    Obsługiwane modele:
    - Random Forest
    - XGBoost
    - LightGBM
    - SVM
    - KNN
    - Logistic Regression
    - MLP Neural Network
    - Gradient Boosting
    """

    def __init__(self, random_state: int = None):
        """
        Inicjalizacja.

        Args:
            random_state: Ziarno dla powtarzalności
        """
        self.random_state = random_state or config.model.RANDOM_STATE
        self.logger = self._setup_logger()

        self.models: Dict[str, Any] = {}
        self.results: Dict[str, Dict] = {}
        self.best_model_name: Optional[str] = None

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

    def define_models(self, include_slow: bool = False) -> Dict[str, Any]:
        """
        Definicja modeli do trenowania.

        Args:
            include_slow: Czy uwzględnić wolniejsze modele (SVM)

        Returns:
            Słownik z modelami
        """
        self.logger.info("Definiowanie modeli...")

        self.models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=config.model.RF_N_ESTIMATORS,
                max_depth=config.model.RF_MAX_DEPTH,
                min_samples_split=config.model.RF_MIN_SAMPLES_SPLIT,
                random_state=self.random_state,
                n_jobs=-1
            ),

            'XGBoost': xgb.XGBClassifier(
                n_estimators=config.model.XGB_N_ESTIMATORS,
                max_depth=config.model.XGB_MAX_DEPTH,
                learning_rate=config.model.XGB_LEARNING_RATE,
                random_state=self.random_state,
                n_jobs=-1,
                use_label_encoder=False,
                eval_metric='mlogloss'
            ),

            'LightGBM': lgb.LGBMClassifier(
                n_estimators=config.model.LGBM_N_ESTIMATORS,
                max_depth=config.model.LGBM_MAX_DEPTH,
                learning_rate=config.model.LGBM_LEARNING_RATE,
                random_state=self.random_state,
                n_jobs=-1,
                verbose=-1
            ),

            'KNN': KNeighborsClassifier(
                n_neighbors=5,
                weights='distance',
                n_jobs=-1
            ),

            'Logistic Regression': LogisticRegression(
                C=1.0,
                max_iter=1000,
                random_state=self.random_state,
                n_jobs=-1
            ),

            'Decision Tree': DecisionTreeClassifier(
                max_depth=20,
                min_samples_split=5,
                random_state=self.random_state
            ),

            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                max_depth=10,
                learning_rate=0.1,
                random_state=self.random_state
            ),

            'MLP Neural Network': MLPClassifier(
                hidden_layer_sizes=(256, 128, 64),
                activation='relu',
                solver='adam',
                alpha=0.001,
                batch_size=64,
                learning_rate='adaptive',
                max_iter=500,
                random_state=self.random_state,
                early_stopping=True,
                validation_fraction=0.1
            ),
        }

        if include_slow:
            self.models['SVM (RBF)'] = SVC(
                kernel='rbf',
                C=10,
                gamma='scale',
                random_state=self.random_state,
                probability=True
            )

        self.logger.info(f"Zdefiniowano {len(self.models)} modeli:")
        for name in self.models.keys():
            self.logger.info(f"  • {name}")

        return self.models

    def train_model(self,
                    model_name: str,
                    X_train: np.ndarray,
                    y_train: np.ndarray) -> Tuple[Any, float]:
        """
        Trenuje pojedynczy model.

        Args:
            model_name: Nazwa modelu
            X_train: Dane treningowe
            y_train: Etykiety treningowe

        Returns:
            Tuple (wytrenowany model, czas treningu)
        """
        if model_name not in self.models:
            raise ValueError(f"Nieznany model: {model_name}")

        model = self.models[model_name]

        self.logger.info(f"Trenowanie: {model_name}")
        start_time = time.time()

        model.fit(X_train, y_train)

        train_time = time.time() - start_time
        self.logger.info(f"  Czas treningu: {train_time:.2f}s")

        return model, train_time

    def evaluate_model(self,
                       model: Any,
                       model_name: str,
                       X_test: np.ndarray,
                       y_test: np.ndarray,
                       class_names: List[str] = None) -> Dict:
        """
        Ewaluacja modelu.

        Args:
            model: Wytrenowany model
            model_name: Nazwa modelu
            X_test: Dane testowe
            y_test: Etykiety testowe
            class_names: Nazwy klas

        Returns:
            Słownik z metrykami
        """
        self.logger.info(f"Ewaluacja: {model_name}")

        # Predykcja
        y_pred = model.predict(X_test)
        y_pred_proba = None
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test)

        # Metryki
        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average='macro')
        f1_weighted = f1_score(y_test, y_pred, average='weighted')
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')

        result = {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'precision': precision,
            'recall': recall,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }

        self.logger.info(f"  Accuracy:    {accuracy:.4f}")
        self.logger.info(f"  F1 Macro:    {f1_macro:.4f}")
        self.logger.info(f"  F1 Weighted: {f1_weighted:.4f}")

        if class_names:
            print(f"\nRaport klasyfikacji dla {model_name}:")
            print(classification_report(y_test, y_pred, target_names=class_names))

        return result

    def train_and_evaluate_all(self,
                               X_train: np.ndarray,
                               X_test: np.ndarray,
                               y_train: np.ndarray,
                               y_test: np.ndarray,
                               class_names: List[str] = None) -> pd.DataFrame:
        """
        Trenuje i ewaluuje wszystkie modele.

        Args:
            X_train: Dane treningowe
            X_test: Dane testowe
            y_train: Etykiety treningowe
            y_test: Etykiety testowe
            class_names: Nazwy klas

        Returns:
            DataFrame z wynikami
        """
        if not self.models:
            self.define_models()

        print("\n" + "=" * 70)
        print("TRENOWANIE I EWALUACJA WSZYSTKICH MODELI")
        print("=" * 70)

        results_list = []

        for model_name in self.models.keys():
            print(f"\n{'=' * 60}")
            print(f"Model: {model_name}")
            print('=' * 60)

            # Trenowanie
            model, train_time = self.train_model(model_name, X_train, y_train)

            # Ewaluacja
            eval_result = self.evaluate_model(model, model_name, X_test, y_test, class_names)

            # Zapisanie wyników
            result = {
                'Model': model_name,
                'Accuracy': eval_result['accuracy'],
                'F1 Macro': eval_result['f1_macro'],
                'F1 Weighted': eval_result['f1_weighted'],
                'Precision': eval_result['precision'],
                'Recall': eval_result['recall'],
                'Train Time (s)': train_time
            }

            results_list.append(result)
            self.results[model_name] = {**eval_result, 'train_time': train_time, 'model': model}

        # DataFrame z wynikami
        results_df = pd.DataFrame(results_list)
        results_df = results_df.sort_values('F1 Macro', ascending=False)

        # Najlepszy model
        self.best_model_name = results_df.iloc[0]['Model']

        print("\n" + "=" * 70)
        print("PODSUMOWANIE WYNIKÓW")
        print("=" * 70)
        print(results_df.to_string(index=False))
        print(f"\n🏆 Najlepszy model: {self.best_model_name}")

        return results_df

    def cross_validate(self,
                       X: np.ndarray,
                       y: np.ndarray,
                       cv: int = None,
                       models: List[str] = None) -> pd.DataFrame:
        """
        Walidacja krzyżowa modeli.

        Args:
            X: Dane
            y: Etykiety
            cv: Liczba foldów
            models: Lista modeli do walidacji

        Returns:
            DataFrame z wynikami CV
        """
        cv = cv or config.model.CV_FOLDS
        models = models or list(self.models.keys())

        print("\n" + "=" * 70)
        print(f"WALIDACJA KRZYŻOWA ({cv}-fold)")
        print("=" * 70)

        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        cv_results = []

        for model_name in models:
            if model_name not in self.models:
                continue

            self.logger.info(f"CV: {model_name}...")

            model = self.models[model_name]
            scores = cross_val_score(model, X, y, cv=skf, scoring='f1_macro', n_jobs=-1)

            cv_results.append({
                'Model': model_name,
                'CV Mean F1': scores.mean(),
                'CV Std F1': scores.std(),
                'CV Min F1': scores.min(),
                'CV Max F1': scores.max()
            })

            self.logger.info(f"  F1: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")

        cv_df = pd.DataFrame(cv_results)
        cv_df = cv_df.sort_values('CV Mean F1', ascending=False)

        print("\nWyniki walidacji krzyżowej:")
        print(cv_df.to_string(index=False))

        return cv_df

    def get_best_model(self) -> Tuple[str, Any]:
        """
        Zwraca najlepszy model.

        Returns:
            Tuple (nazwa modelu, model)
        """
        if not self.best_model_name:
            raise ValueError("Najpierw wytrenuj modele!")

        return self.best_model_name, self.results[self.best_model_name]['model']

    def save_model(self, model_name: str, filepath: Path = None):
        """
        Zapisuje model do pliku.

        Args:
            model_name: Nazwa modelu
            filepath: Ścieżka do pliku
        """
        if model_name not in self.results:
            raise ValueError(f"Model {model_name} nie został wytrenowany!")

        if filepath is None:
            filepath = config.paths.MODELS_DIR / f"{model_name.replace(' ', '_').lower()}.pkl"

        model = self.results[model_name]['model']
        joblib.dump(model, filepath)

        self.logger.info(f"Model zapisany: {filepath}")

    def load_model(self, filepath: Path) -> Any:
        """
        Ładuje model z pliku.

        Args:
            filepath: Ścieżka do pliku

        Returns:
            Załadowany model
        """
        model = joblib.load(filepath)
        self.logger.info(f"Model załadowany: {filepath}")
        return model

    def create_voting_ensemble(self,
                               model_names: List[str] = None,
                               voting: str = 'soft') -> VotingClassifier:
        """
        Tworzy ensemble voting classifier.

        Args:
            model_names: Lista nazw modeli do ensemble
            voting: Typ głosowania ('hard' lub 'soft')

        Returns:
            VotingClassifier
        """
        if model_names is None:
            # Użyj top 3 modeli
            sorted_results = sorted(self.results.items(),
                                    key=lambda x: x[1]['f1_macro'],
                                    reverse=True)
            model_names = [name for name, _ in sorted_results[:3]]

        estimators = [(name, self.results[name]['model']) for name in model_names]

        ensemble = VotingClassifier(estimators=estimators, voting=voting)

        self.logger.info(f"Utworzono ensemble z modeli: {model_names}")

        return ensemble