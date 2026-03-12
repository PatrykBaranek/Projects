"""
Modele głębokiego uczenia do klasyfikacji malware
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import logging

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

import matplotlib.pyplot as plt

import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import config


class DeepLearningModel:
    """
    Klasa do budowy i trenowania modeli głębokiego uczenia.

    Architektura:
    - DNN (Deep Neural Network)
    - Wide DNN
    - Residual DNN
    """

    def __init__(self,
                 input_dim: int,
                 num_classes: int,
                 random_state: int = None):
        """
        Inicjalizacja.

        Args:
            input_dim: Wymiar wejściowy (liczba cech)
            num_classes: Liczba klas
            random_state: Ziarno dla powtarzalności
        """
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.random_state = random_state or config.model.RANDOM_STATE

        self.logger = self._setup_logger()

        self.model: Optional[keras.Model] = None
        self.history = None

        # Ustawienie ziarna
        tf.random.set_seed(self.random_state)
        np.random.seed(self.random_state)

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

    def build_dnn(self, architecture: str = 'standard') -> keras.Model:
        """
        Buduje model DNN.

        Args:
            architecture: Typ architektury ('standard', 'deep', 'wide')

        Returns:
            Model Keras
        """
        self.logger.info(f"Budowanie modelu DNN (architektura: {architecture})")

        if architecture == 'standard':
            model = keras.Sequential([
                layers.Input(shape=(self.input_dim,)),

                layers.Dense(256, kernel_regularizer=regularizers.l2(0.001)),
                layers.BatchNormalization(),
                layers.Activation('relu'),
                layers.Dropout(0.3),

                layers.Dense(128, kernel_regularizer=regularizers.l2(0.001)),
                layers.BatchNormalization(),
                layers.Activation('relu'),
                layers.Dropout(0.3),

                layers.Dense(64, kernel_regularizer=regularizers.l2(0.001)),
                layers.BatchNormalization(),
                layers.Activation('relu'),
                layers.Dropout(0.2),

                layers.Dense(32),
                layers.Activation('relu'),

                layers.Dense(self.num_classes, activation='softmax')
            ])

        elif architecture == 'deep':
            model = keras.Sequential([
                layers.Input(shape=(self.input_dim,)),

                layers.Dense(512, kernel_regularizer=regularizers.l2(0.001)),
                layers.BatchNormalization(),
                layers.Activation('relu'),
                layers.Dropout(0.4),

                layers.Dense(256, kernel_regularizer=regularizers.l2(0.001)),
                layers.BatchNormalization(),
                layers.Activation('relu'),
                layers.Dropout(0.4),

                layers.Dense(128, kernel_regularizer=regularizers.l2(0.001)),
                layers.BatchNormalization(),
                layers.Activation('relu'),
                layers.Dropout(0.3),

                layers.Dense(64, kernel_regularizer=regularizers.l2(0.001)),
                layers.BatchNormalization(),
                layers.Activation('relu'),
                layers.Dropout(0.2),

                layers.Dense(32),
                layers.Activation('relu'),

                layers.Dense(self.num_classes, activation='softmax')
            ])

        elif architecture == 'wide':
            model = keras.Sequential([
                layers.Input(shape=(self.input_dim,)),

                layers.Dense(1024, kernel_regularizer=regularizers.l2(0.001)),
                layers.BatchNormalization(),
                layers.Activation('relu'),
                layers.Dropout(0.5),

                layers.Dense(512, kernel_regularizer=regularizers.l2(0.001)),
                layers.BatchNormalization(),
                layers.Activation('relu'),
                layers.Dropout(0.4),

                layers.Dense(128),
                layers.BatchNormalization(),
                layers.Activation('relu'),
                layers.Dropout(0.2),

                layers.Dense(self.num_classes, activation='softmax')
            ])
        else:
            raise ValueError(f"Nieznana architektura: {architecture}")

        # Kompilacja
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        self.model = model
        self.logger.info("Model zbudowany i skompilowany")

        return model

    def build_residual_dnn(self) -> keras.Model:
        """
        Buduje model DNN z połączeniami rezydualnymi.

        Returns:
            Model Keras
        """
        self.logger.info("Budowanie Residual DNN...")

        inputs = layers.Input(shape=(self.input_dim,))

        # Pierwsza warstwa
        x = layers.Dense(256, kernel_regularizer=regularizers.l2(0.001))(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Dropout(0.3)(x)

        # Blok rezydualny 1
        residual = x
        x = layers.Dense(256, kernel_regularizer=regularizers.l2(0.001))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(256)(x)
        x = layers.Add()([x, residual])
        x = layers.Activation('relu')(x)

        # Redukcja wymiaru
        x = layers.Dense(128, kernel_regularizer=regularizers.l2(0.001))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Dropout(0.2)(x)

        # Blok rezydualny 2
        residual = x
        x = layers.Dense(128, kernel_regularizer=regularizers.l2(0.001))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(128)(x)
        x = layers.Add()([x, residual])
        x = layers.Activation('relu')(x)

        # Warstwa wyjściowa
        x = layers.Dense(64)(x)
        x = layers.Activation('relu')(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)

        model = keras.Model(inputs=inputs, outputs=outputs)

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        self.model = model
        self.logger.info("Residual DNN zbudowany")

        return model

    def train(self,
              X_train: np.ndarray,
              y_train: np.ndarray,
              X_val: np.ndarray = None,
              y_val: np.ndarray = None,
              epochs: int = None,
              batch_size: int = None,
              use_tensorboard: bool = False) -> keras.callbacks.History:
        """
        Trenuje model.

        Args:
            X_train: Dane treningowe
            y_train: Etykiety treningowe
            X_val: Dane walidacyjne (opcjonalne)
            y_val: Etykiety walidacyjne (opcjonalne)
            epochs: Liczba epok
            batch_size: Rozmiar batcha
            use_tensorboard: Czy użyć TensorBoard

        Returns:
            Historia treningu
        """
        if self.model is None:
            raise ValueError("Model nie został zbudowany! Użyj build_dnn() najpierw.")

        epochs = epochs or config.model.NN_EPOCHS
        batch_size = batch_size or config.model.NN_BATCH_SIZE

        # Jeśli brak danych walidacyjnych, podziel treningowe
        if X_val is None:
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train,
                test_size=0.15,
                random_state=self.random_state,
                stratify=y_train
            )

        # Callbacki
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=config.model.NN_PATIENCE,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            ),
        ]

        if use_tensorboard:
            log_dir = config.paths.OUTPUT_DIR / 'logs'
            log_dir.mkdir(exist_ok=True)
            callbacks.append(TensorBoard(log_dir=str(log_dir)))

        print("\n" + "=" * 60)
        print("TRENOWANIE SIECI NEURONOWEJ")
        print("=" * 60)
        print(self.model.summary())

        # Trenowanie
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )

        self.logger.info(f"Trenowanie zakończone. Epoki: {len(self.history.history['loss'])}")

        return self.history

    def evaluate(self,
                 X_test: np.ndarray,
                 y_test: np.ndarray,
                 class_names: List[str] = None) -> Dict:
        """
        Ewaluacja modelu.

        Args:
            X_test: Dane testowe
            y_test: Etykiety testowe
            class_names: Nazwy klas

        Returns:
            Słownik z metrykami
        """
        if self.model is None:
            raise ValueError("Model nie został zbudowany!")

        self.logger.info("Ewaluacja modelu DNN...")

        # Predykcja
        y_pred_proba = self.model.predict(X_test)
        y_pred = np.argmax(y_pred_proba, axis=1)

        # Metryki
        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average='macro')
        f1_weighted = f1_score(y_test, y_pred, average='weighted')

        print("\n" + "=" * 60)
        print("WYNIKI SIECI NEURONOWEJ")
        print("=" * 60)
        print(f"Accuracy:    {accuracy:.4f}")
        print(f"F1 Macro:    {f1_macro:.4f}")
        print(f"F1 Weighted: {f1_weighted:.4f}")

        if class_names:
            print("\nRaport klasyfikacji:")
            print(classification_report(y_test, y_pred, target_names=class_names))

        return {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }

    def plot_training_history(self, save: bool = True):
        """
        Wizualizacja historii treningu.

        Args:
            save: Czy zapisać wykres
        """
        if self.history is None:
            self.logger.warning("Brak historii treningu!")
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Loss
        axes[0].plot(self.history.history['loss'], label='Training Loss', linewidth=2)
        axes[0].plot(self.history.history['val_loss'], label='Validation Loss', linewidth=2)
        axes[0].set_xlabel('Epoch', fontsize=11)
        axes[0].set_ylabel('Loss', fontsize=11)
        axes[0].set_title('Krzywe uczenia - Loss', fontsize=12, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)

        # Accuracy
        axes[1].plot(self.history.history['accuracy'], label='Training Accuracy', linewidth=2)
        axes[1].plot(self.history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[1].set_xlabel('Epoch', fontsize=11)
        axes[1].set_ylabel('Accuracy', fontsize=11)
        axes[1].set_title('Krzywe uczenia - Accuracy', fontsize=12, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save:
            filepath = config.paths.FIGURES_DIR / 'dnn_training_history.png'
            plt.savefig(filepath, dpi=config.FIGURE_DPI, bbox_inches='tight')
            self.logger.info(f"Zapisano: {filepath}")

        plt.show()

    def save_model(self, filepath: Path = None):
        """
        Zapisuje model.

        Args:
            filepath: Ścieżka do zapisu
        """
        if self.model is None:
            raise ValueError("Model nie został zbudowany!")

        if filepath is None:
            filepath = config.paths.MODELS_DIR / 'dnn_model.h5'

        self.model.save(filepath)
        self.logger.info(f"Model zapisany: {filepath}")

    def load_model(self, filepath: Path) -> keras.Model:
        """
        Ładuje model.

        Args:
            filepath: Ścieżka do modelu

        Returns:
            Załadowany model
        """
        self.model = keras.models.load_model(filepath)
        self.logger.info(f"Model załadowany: {filepath}")
        return self.model