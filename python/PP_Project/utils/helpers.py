"""
Funkcje pomocnicze
"""

import numpy as np
import random
import time
import pickle
from pathlib import Path
from typing import Any
from contextlib import contextmanager


def set_random_seed(seed: int = 42):
    """
    Ustawia ziarno dla powtarzalności wyników.

    Args:
        seed: Wartość ziarna
    """
    random.seed(seed)
    np.random.seed(seed)

    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass

    print(f"Ustawiono ziarno losowości: {seed}")


def print_section(title: str, char: str = "=", width: int = 70):
    """
    Drukuje nagłówek sekcji.

    Args:
        title: Tytuł sekcji
        char: Znak do ramki
        width: Szerokość ramki
    """
    print("\n" + char * width)
    print(title.center(width))
    print(char * width)


class Timer:
    """
    Kontekstowy miernik czasu.

    Użycie:
        with Timer("Operacja"):
            # kod do zmierzenia
    """

    def __init__(self, name: str = "Operacja"):
        self.name = name
        self.start_time = None
        self.elapsed = None

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, *args):
        self.elapsed = time.time() - self.start_time
        print(f"⏱ {self.name}: {self.elapsed:.2f}s")


@contextmanager
def timer(name: str = "Operacja"):
    """
    Kontekstowy miernik czasu (alternatywna wersja).

    Args:
        name: Nazwa operacji
    """
    start = time.time()
    yield
    elapsed = time.time() - start
    print(f"⏱ {name}: {elapsed:.2f}s")


def save_pickle(obj: Any, filepath: Path):
    """
    Zapisuje obiekt do pliku pickle.

    Args:
        obj: Obiekt do zapisania
        filepath: Ścieżka do pliku
    """
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)
    print(f"Zapisano: {filepath}")


def load_pickle(filepath: Path) -> Any:
    """
    Wczytuje obiekt z pliku pickle.

    Args:
        filepath: Ścieżka do pliku

    Returns:
        Wczytany obiekt
    """
    with open(filepath, 'rb') as f:
        obj = pickle.load(f)
    print(f"Wczytano: {filepath}")
    return obj


def format_number(num: float, decimals: int = 4) -> str:
    """
    Formatuje liczbę.

    Args:
        num: Liczba
        decimals: Liczba miejsc po przecinku

    Returns:
        Sformatowana liczba
    """
    return f"{num:.{decimals}f}"


def get_memory_usage() -> str:
    """
    Zwraca informację o użyciu pamięci.

    Returns:
        String z informacją o pamięci
    """
    try:
        import psutil
        process = psutil.Process()
        mem_info = process.memory_info()
        return f"RSS: {mem_info.rss / 1024 / 1024:.1f} MB"
    except ImportError:
        return "psutil nie zainstalowane"