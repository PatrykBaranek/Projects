"""
Główny plik uruchomieniowy projektu CICMalDroid 2020 - WERSJA FINALNA
"""

import argparse
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Ustaw backend matplotlib PRZED innymi importami
import matplotlib
matplotlib.use('Agg')

# Dodanie katalogu projektu do ścieżki
sys.path.insert(0, str(Path(__file__).parent))

from config import config
from utils.helpers import set_random_seed, print_section, Timer

from data.data_loader import DataLoader
from data.preprocessor import DataPreprocessor
from eda.explorer import EDAExplorer
from models.classical_models import ClassicalModels
from models.deep_models import DeepLearningModel
from evaluation.evaluator import ModelEvaluator
from experiments.feature_experiments import FeatureExperiments
from reports.report_generator import ReportGenerator
from visualization.visualizer import Visualizer


def parse_arguments():
    """Parsowanie argumentów linii poleceń"""
    parser = argparse.ArgumentParser(
        description='Analiza CICMalDroid 2020 - Wykrywanie Malware na Android'
    )

    parser.add_argument('--data-dir', type=str, default=None, help='Ścieżka do danych')
    parser.add_argument('--skip-eda', action='store_true', help='Pomiń EDA')
    parser.add_argument('--skip-experiments', action='store_true', help='Pomiń eksperymenty')
    parser.add_argument('--skip-deep', action='store_true', help='Pomiń deep learning')
    parser.add_argument('--skip-tsne', action='store_true', help='Pomiń t-SNE')
    parser.add_argument('--quick', action='store_true', help='Szybki tryb')
    parser.add_argument('--max-features', type=int, default=500, help='Max cech statycznych')
    parser.add_argument('--seed', type=int, default=42, help='Ziarno losowości')
    parser.add_argument('--debug', action='store_true', help='Tryb debug')
    parser.add_argument('--only-dynamic', action='store_true', help='Użyj tylko cech dynamicznych')

    return parser.parse_args()


def main():
    """Główna funkcja programu"""

    args = parse_arguments()
    set_random_seed(args.seed)

    print_section("CICMalDroid 2020 - ANALIZA MALWARE NA ANDROID")
    print(f"Katalog danych: {args.data_dir or config.paths.DATA_DIR}")
    print(f"Katalog wyjściowy: {config.paths.OUTPUT_DIR}")
    print(f"Maksymalna liczba cech statycznych: {args.max_features}")
    if args.only_dynamic:
        print("Tryb: TYLKO CECHY DYNAMICZNE")

    # =========================================================================
    # KROK 1: ŁADOWANIE DANYCH
    # =========================================================================
    print_section("KROK 1: ŁADOWANIE DANYCH")

    with Timer("Ładowanie danych"):
        data_dir = Path(args.data_dir) if args.data_dir else config.paths.DATA_DIR
        loader = DataLoader(data_dir)

        # Ładowanie danych (dynamiczne muszą być pierwsze - mają Class!)
        data = loader.load_all_data(
            use_binders=True,
            max_static_features=args.max_features
        )

        # Łączenie danych
        use_static = 'static' in data and not args.only_dynamic
        use_dynamic = 'dynamic' in data

        df = loader.combine_features(static=use_static, dynamic=use_dynamic)

        static_cols = loader.static_cols
        dynamic_cols = loader.dynamic_cols
        label_col = loader.label_col

        # Debug info
        if args.debug:
            print(f"\n🔍 DEBUG:")
            print(f"   Wymiary df: {df.shape}")
            print(f"   Kolumny (pierwsze 10): {df.columns[:10].tolist()}")
            print(f"   Label column: {label_col}")
            print(f"   Label w kolumnach: {label_col in df.columns}")
            print(f"   Rozkład klas:\n{df[label_col].value_counts()}")

        # Podsumowanie
        loader.print_summary()

    print(f"\n📊 Załadowano dane:")
    print(f"   • Próbki: {len(df)}")
    print(f"   • Cechy statyczne: {len(static_cols)}")
    print(f"   • Cechy dynamiczne: {len(dynamic_cols)}")
    print(f"   • Łącznie cech: {len(static_cols) + len(dynamic_cols)}")
    print(f"   • Kolumna etykiety: {label_col}")
    print(f"\n📊 Rozkład klas:")
    print(df[label_col].value_counts())

    # =========================================================================
    # KROK 2: EKSPLORACYJNA ANALIZA DANYCH (EDA)
    # =========================================================================
    if not args.skip_eda:
        print_section("KROK 2: EKSPLORACYJNA ANALIZA DANYCH")

        with Timer("Analiza EDA"):
            eda = EDAExplorer(
                df=df,
                label_col=label_col,
                static_cols=static_cols,
                dynamic_cols=dynamic_cols
            )

            eda_results = eda.run_full_eda(
                save_figures=True,
                skip_tsne=args.skip_tsne or args.quick
            )

    # =========================================================================
    # KROK 3: PRZETWARZANIE DANYCH
    # =========================================================================
    print_section("KROK 3: PRZETWARZANIE DANYCH")

    with Timer("Przetwarzanie danych"):
        preprocessor = DataPreprocessor(random_state=args.seed)

        n_features = 30 if args.quick else 50

        processed = preprocessor.full_pipeline(
            df=df,
            select_k_best=n_features,
            apply_scaling=True,
            balance=False
        )

        X_train = processed['X_train']
        X_test = processed['X_test']
        y_train = processed['y_train']
        y_test = processed['y_test']
        label_encoder = processed['label_encoder']
        selected_features = processed['selected_features']

    class_names = label_encoder.classes_.tolist()
    print(f"\n📊 Dane przetworzone:")
    print(f"   • X_train: {X_train.shape}")
    print(f"   • X_test: {X_test.shape}")
    print(f"   • Klasy: {class_names}")

    # =========================================================================
    # KROK 4: TRENOWANIE MODELI KLASYCZNYCH
    # =========================================================================
    print_section("KROK 4: TRENOWANIE MODELI KLASYCZNYCH")

    with Timer("Trenowanie modeli klasycznych"):
        classifier = ClassicalModels(random_state=args.seed)
        classifier.define_models(include_slow=not args.quick)

        X_train_values = X_train.values if hasattr(X_train, 'values') else X_train
        X_test_values = X_test.values if hasattr(X_test, 'values') else X_test

        results_df = classifier.train_and_evaluate_all(
            X_train=X_train_values,
            X_test=X_test_values,
            y_train=y_train,
            y_test=y_test,
            class_names=class_names
        )

    # =========================================================================
    # KROK 5: TRENOWANIE MODELI DEEP LEARNING (opcjonalnie)
    # =========================================================================
    dnn = None
    if not args.skip_deep:
        print_section("KROK 5: TRENOWANIE MODELI DEEP LEARNING")

        with Timer("Trenowanie DNN"):
            try:
                dnn = DeepLearningModel(
                    input_dim=X_train.shape[1],
                    num_classes=len(class_names),
                    random_state=args.seed
                )

                dnn.build_dnn(architecture='standard')

                epochs = 30 if args.quick else 50
                dnn.train(
                    X_train=X_train_values,
                    y_train=y_train,
                    epochs=epochs,
                    batch_size=64
                )

                dnn_results = dnn.evaluate(
                    X_test=X_test_values,
                    y_test=y_test,
                    class_names=class_names
                )

                dnn.plot_training_history()

                classifier.results['DNN (Keras)'] = {
                    'accuracy': dnn_results['accuracy'],
                    'f1_macro': dnn_results['f1_macro'],
                    'f1_weighted': dnn_results['f1_weighted'],
                    'y_pred': dnn_results['y_pred'],
                    'y_pred_proba': dnn_results['y_pred_proba'],
                    'train_time': 0
                }
            except Exception as e:
                print(f"⚠️ Błąd przy trenowaniu DNN: {e}")
                if args.debug:
                    import traceback
                    traceback.print_exc()

    # =========================================================================
    # KROK 6: EKSPERYMENTY Z CECHAMI (opcjonalnie)
    # =========================================================================
    experiment_results = {}

    if not args.skip_experiments and not args.quick:
        print_section("KROK 6: EKSPERYMENTY Z CECHAMI")

        with Timer("Eksperymenty z cechami"):
            try:
                experiments = FeatureExperiments(random_state=args.seed)

                # Filtruj kolumny które są w X_train
                static_in_train = [c for c in static_cols if c in X_train.columns]
                dynamic_in_train = [c for c in dynamic_cols if c in X_train.columns]

                if static_in_train or dynamic_in_train:
                    experiment_results['feature_types'] = experiments.run_feature_type_experiment(
                        X_train=X_train,
                        X_test=X_test,
                        y_train=y_train,
                        y_test=y_test,
                        static_cols=static_in_train,
                        dynamic_cols=dynamic_in_train
                    )

                experiments.results = experiment_results
                experiments.plot_experiment_results()
            except Exception as e:
                print(f"⚠️ Błąd przy eksperymentach: {e}")
                if args.debug:
                    import traceback
                    traceback.print_exc()

    # =========================================================================
    # KROK 7: EWALUACJA I WIZUALIZACJA
    # =========================================================================
    print_section("KROK 7: EWALUACJA I WIZUALIZACJA")

    with Timer("Generowanie wizualizacji"):
        evaluator = ModelEvaluator(
            results=classifier.results,
            class_names=class_names
        )

        evaluator.plot_confusion_matrices(y_test)
        evaluator.plot_model_comparison()

        summary_df = evaluator.generate_summary_table()
        best_model_name = summary_df.iloc[0]['Model']

        print("\n" + "="*70)
        print("TABELA WYNIKÓW")
        print("="*70)
        print(summary_df.to_string(index=False))
        print(f"\n🏆 Najlepszy model: {best_model_name}")

        evaluator.print_best_model_report(y_test)

        visualizer = Visualizer()
        visualizer.plot_final_comparison(summary_df, experiment_results)

    # =========================================================================
    # KROK 8: GENEROWANIE RAPORTU
    # =========================================================================
    print_section("KROK 8: GENEROWANIE RAPORTU")

    with Timer("Generowanie raportu"):
        report_gen = ReportGenerator()

        data_info = {
            'n_samples': len(df),
            'n_features': len(static_cols) + len(dynamic_cols),
            'n_static': len(static_cols),
            'n_dynamic': len(dynamic_cols),
            'classes': class_names,
            'class_distribution': df[label_col].value_counts().to_dict()
        }

        report = report_gen.generate_text_report(
            data_info=data_info,
            model_results=summary_df,
            experiment_results=experiment_results,
            best_model=best_model_name
        )

        report_gen.save_results_json(classifier.results)

        top_features = selected_features[:10] if selected_features else []
        report_gen.generate_presentation_summary(
            best_model=best_model_name,
            top_features=top_features
        )

    # =========================================================================
    # KROK 9: ZAPIS MODELI
    # =========================================================================
    print_section("KROK 9: ZAPIS MODELI")

    with Timer("Zapis modeli"):
        try:
            classifier.save_model(best_model_name)
        except Exception as e:
            print(f"⚠️ Błąd przy zapisie modelu: {e}")

        if dnn is not None:
            try:
                dnn.save_model()
            except Exception as e:
                print(f"⚠️ Błąd przy zapisie DNN: {e}")

    # =========================================================================
    # KROK 10: GENEROWANIE RAPORTU WORD
    # =========================================================================
    print_section("KROK 10: GENEROWANIE RAPORTU WORD")

    with Timer("Generowanie raportu Word"):
        try:
            from reports.word_report_generator import WordReportGenerator

            word_gen = WordReportGenerator()

            report_path = word_gen.generate_full_report(
                data_info=data_info,
                model_results=summary_df,
                experiment_results=experiment_results,
                best_model=best_model_name,
                author="Patryk Baranek",
                institution="Politechnika Krakowska",
                filename="raport_maldroid_2020.docx"
            )

            print(f"📄 Raport Word zapisany: {report_path}")

        except ImportError:
            print("⚠️ Brak biblioteki python-docx. Zainstaluj: pip install python-docx")
        except Exception as e:
            print(f"⚠️ Błąd przy generowaniu raportu Word: {e}")
            if args.debug:
                import traceback
                traceback.print_exc()

    # =========================================================================
    # PODSUMOWANIE
    # =========================================================================
    print_section("PROJEKT ZAKOŃCZONY POMYŚLNIE!")

    print(f"""
📊 PODSUMOWANIE:
   • Najlepszy model: {best_model_name}
   • F1 Macro: {summary_df.iloc[0]['F1 Macro']:.4f}
   • Accuracy: {summary_df.iloc[0]['Accuracy']:.4f}

📁 WYGENEROWANE PLIKI:
   • Wykresy: {config.paths.FIGURES_DIR}
   • Modele: {config.paths.MODELS_DIR}
   • Raporty: {config.paths.REPORTS_DIR}

🎉 Dziękuję za korzystanie z projektu!
""")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\n⚠️ Przerwano przez użytkownika")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Błąd krytyczny: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)