"""
Skrypt diagnostyczny - sprawdza strukturę plików CSV
"""

import pandas as pd
from pathlib import Path

# Ścieżka do danych
DATA_DIR = Path(r"C:\Users\cien2\Downloads\CSV")


def analyze_csv(filepath: Path):
    """Analizuje plik CSV"""
    print(f"\n{'=' * 60}")
    print(f"PLIK: {filepath.name}")
    print('=' * 60)

    if not filepath.exists():
        print(f"❌ Plik nie istnieje!")
        return

    # Wczytaj pierwsze 5 wierszy
    df = pd.read_csv(filepath, nrows=5, low_memory=False)

    print(f"\n📊 Wymiary: {df.shape}")
    print(f"\n📊 Pierwsze 20 kolumn:")
    for i, col in enumerate(df.columns[:20]):
        dtype = df[col].dtype
        print(f"   {i}: {col[:50]:50s} | {dtype}")

    print(f"\n📊 Ostatnie 10 kolumn:")
    for i, col in enumerate(df.columns[-10:], start=len(df.columns) - 10):
        dtype = df[col].dtype
        sample = df[col].iloc[0] if not pd.isna(df[col].iloc[0]) else "NaN"
        print(f"   {i}: {col[:50]:50s} | {dtype} | {str(sample)[:30]}")

    # Szukaj kolumny z klasą
    print(f"\n📊 Szukam kolumny z klasą (1-5 lub nazwy):")
    for col in df.columns:
        n_unique = df[col].nunique()
        if n_unique <= 10:
            print(f"   {col}: {df[col].unique()}")


def main():
    files = [
        "feature_vectors_static.csv",
        "feature_vectors_syscallsbinders_frequency_5_Cat.csv",
        "feature_vectors_syscalls_frequency_5_Cat.csv",
        "syscall_unique.csv"
    ]

    for filename in files:
        filepath = DATA_DIR / filename
        try:
            analyze_csv(filepath)
        except Exception as e:
            print(f"\n❌ Błąd przy analizie {filename}: {e}")


if __name__ == "__main__":
    main()