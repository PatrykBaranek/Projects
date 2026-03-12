"""
Samodzielny skrypt do generowania raportu Word
Można uruchomić po zakończeniu main.py

Użycie:
    python generate_word_report.py
    python generate_word_report.py --author "Jan Kowalski" --institution "Politechnika Warszawska"
"""

import argparse
import json
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from config import config
from reports.word_report_generator import WordReportGenerator


def parse_args():
    parser = argparse.ArgumentParser(description='Generator raportu Word')
    parser.add_argument('--author', type=str, default="Student", help='Autor raportu')
    parser.add_argument('--institution', type=str, default="Uczelnia", help='Instytucja')
    parser.add_argument('--output', type=str, default="raport_maldroid_2020.docx", help='Nazwa pliku')
    return parser.parse_args()


def load_results():
    """Ładuje wyniki z plików JSON"""
    results_path = config.paths.REPORTS_DIR / "model_results.json"

    if not results_path.exists():
        print(f"❌ Nie znaleziono pliku wyników: {results_path}")
        print("   Najpierw uruchom main.py aby wygenerować wyniki.")
        return None, None

    with open(results_path, 'r') as f:
        results_dict = json.load(f)

    # Konwertuj na DataFrame
    rows = []
    for model_name, metrics in results_dict.items():
        row = {'Model': model_name}
        row.update({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        rows.append(row)

    results_df = pd.DataFrame(rows)

    # Sortuj po F1 Macro
    if 'f1_macro' in results_df.columns:
        results_df = results_df.rename(columns={
            'accuracy': 'Accuracy',
            'f1_macro': 'F1 Macro',
            'f1_weighted': 'F1 Weighted',
            'precision': 'Precision',
            'recall': 'Recall',
            'train_time': 'Train Time (s)'
        })
        results_df = results_df.sort_values('F1 Macro', ascending=False)

    return results_df, results_dict


def get_data_info():
    """Pobiera informacje o danych z pliku raportu"""
    report_path = config.paths.REPORTS_DIR / "final_report.txt"

    # Domyślne wartości
    data_info = {
        'n_samples': 11598,
        'n_features': 970,
        'n_static': 500,
        'n_dynamic': 470,
        'classes': ['Adware', 'Banking', 'Benign', 'Riskware', 'SMS'],
        'class_distribution': {
            'Benign': 3904,
            'Riskware': 2546,
            'Banking': 2100,
            'SMS': 1795,
            'Adware': 1253
        }
    }

    return data_info


def main():
    args = parse_args()

    print("=" * 60)
    print("GENERATOR RAPORTU WORD - CICMalDroid 2020")
    print("=" * 60)

    # Sprawdź czy istnieje folder z figurami
    if not config.paths.FIGURES_DIR.exists():
        print(f"⚠️ Folder z wykresami nie istnieje: {config.paths.FIGURES_DIR}")
        print("   Uruchom najpierw main.py aby wygenerować wykresy.")

    # Załaduj wyniki
    print("\n📊 Ładowanie wyników...")
    results_df, results_dict = load_results()

    if results_df is None:
        return 1

    print(f"   Znaleziono wyniki dla {len(results_df)} modeli")

    # Pobierz info o danych
    data_info = get_data_info()

    # Najlepszy model
    best_model = results_df.iloc[0]['Model'] if not results_df.empty else "XGBoost"

    print(f"\n🏆 Najlepszy model: {best_model}")

    # Generuj raport
    print("\n📝 Generowanie raportu Word...")

    try:
        word_gen = WordReportGenerator()

        report_path = word_gen.generate_full_report(
            data_info=data_info,
            model_results=results_df,
            experiment_results={},
            best_model=best_model,
            author=args.author,
            institution=args.institution,
            filename=args.output
        )

        print(f"\n✅ Raport wygenerowany pomyślnie!")
        print(f"📄 Ścieżka: {report_path}")

    except ImportError:
        print("\n❌ Brak biblioteki python-docx!")
        print("   Zainstaluj: pip install python-docx")
        return 1
    except Exception as e:
        print(f"\n❌ Błąd: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())