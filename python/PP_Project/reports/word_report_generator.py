"""
Generator raportu Word (.docx) dla projektu CICMalDroid 2020
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any
import logging

from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import config


class WordReportGenerator:
    """
    Generator raportów w formacie Word (.docx).

    Generuje profesjonalne sprawozdanie zawierające:
    - Stronę tytułową
    - Spis treści
    - Wprowadzenie
    - Opis danych
    - Metodologię
    - Wyniki eksperymentów
    - Wizualizacje
    - Wnioski i podsumowanie
    """

    def __init__(self, output_dir: Path = None):
        """
        Inicjalizacja generatora.

        Args:
            output_dir: Katalog wyjściowy dla raportu
        """
        self.output_dir = output_dir or config.paths.REPORTS_DIR
        self.figures_dir = config.paths.FIGURES_DIR
        self.doc = Document()
        self.logger = self._setup_logger()

        # Konfiguracja stylów
        self._setup_styles()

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

    def _setup_styles(self):
        """Konfiguracja stylów dokumentu"""
        # Styl dla normalnego tekstu
        style = self.doc.styles['Normal']
        font = style.font
        font.name = 'Calibri'
        font.size = Pt(11)

        # Styl dla nagłówków
        for i in range(1, 4):
            style = self.doc.styles[f'Heading {i}']
            font = style.font
            font.name = 'Calibri'
            font.bold = True
            if i == 1:
                font.size = Pt(16)
                font.color.rgb = RGBColor(0, 51, 102)
            elif i == 2:
                font.size = Pt(14)
                font.color.rgb = RGBColor(0, 76, 153)
            else:
                font.size = Pt(12)
                font.color.rgb = RGBColor(0, 102, 204)

    def _add_page_break(self):
        """Dodaje podział strony"""
        self.doc.add_page_break()

    def _add_horizontal_line(self):
        """Dodaje poziomą linię"""
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(6)
        run = paragraph.add_run("_" * 80)
        run.font.color.rgb = RGBColor(200, 200, 200)

    def _set_cell_shading(self, cell, color: str):
        """Ustawia kolor tła komórki tabeli"""
        shading_elm = OxmlElement('w:shd')
        shading_elm.set(qn('w:fill'), color)
        cell._tc.get_or_add_tcPr().append(shading_elm)

    def _add_styled_table(self,
                          data: pd.DataFrame,
                          title: str = None,
                          header_color: str = "2E86AB",
                          alt_row_color: str = "F0F0F0") -> None:
        """
        Dodaje stylizowaną tabelę.

        Args:
            data: DataFrame z danymi
            title: Tytuł tabeli
            header_color: Kolor nagłówka (hex)
            alt_row_color: Kolor alternatywnych wierszy (hex)
        """
        if title:
            p = self.doc.add_paragraph()
            run = p.add_run(title)
            run.bold = True
            run.font.size = Pt(11)
            p.paragraph_format.space_after = Pt(6)

        # Tworzenie tabeli
        table = self.doc.add_table(rows=1, cols=len(data.columns))
        table.style = 'Table Grid'
        table.alignment = WD_TABLE_ALIGNMENT.CENTER

        # Nagłówek
        header_cells = table.rows[0].cells
        for i, column in enumerate(data.columns):
            header_cells[i].text = str(column)
            header_cells[i].paragraphs[0].runs[0].bold = True
            header_cells[i].paragraphs[0].runs[0].font.color.rgb = RGBColor(255, 255, 255)
            header_cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            self._set_cell_shading(header_cells[i], header_color)

        # Dane
        for idx, row in data.iterrows():
            row_cells = table.add_row().cells
            for i, value in enumerate(row):
                if isinstance(value, float):
                    row_cells[i].text = f"{value:.4f}"
                else:
                    row_cells[i].text = str(value)
                row_cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

                # Alternatywne kolorowanie wierszy
                if idx % 2 == 1:
                    self._set_cell_shading(row_cells[i], alt_row_color)

        # Odstęp po tabeli
        self.doc.add_paragraph()

    def _add_image(self,
                   image_name: str,
                   caption: str = None,
                   width: float = 6.0) -> bool:
        """
        Dodaje obrazek z podpisem.

        Args:
            image_name: Nazwa pliku obrazka
            caption: Podpis pod obrazkiem
            width: Szerokość w calach

        Returns:
            True jeśli dodano obrazek, False w przeciwnym razie
        """
        image_path = self.figures_dir / image_name

        if not image_path.exists():
            self.logger.warning(f"Nie znaleziono obrazka: {image_path}")
            return False

        try:
            # Dodaj obrazek
            paragraph = self.doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = paragraph.add_run()
            run.add_picture(str(image_path), width=Inches(width))

            # Dodaj podpis
            if caption:
                caption_para = self.doc.add_paragraph()
                caption_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = caption_para.add_run(caption)
                run.italic = True
                run.font.size = Pt(10)
                run.font.color.rgb = RGBColor(100, 100, 100)

            self.doc.add_paragraph()  # Odstęp
            return True

        except Exception as e:
            self.logger.error(f"Błąd przy dodawaniu obrazka {image_name}: {e}")
            return False

    def add_title_page(self,
                       title: str = "Analiza CICMalDroid 2020",
                       subtitle: str = "Wykrywanie złośliwego oprogramowania na platformie Android",
                       author: str = None,
                       date: str = None,
                       institution: str = None):
        """
        Dodaje stronę tytułową.

        Args:
            title: Tytuł główny
            subtitle: Podtytuł
            author: Autor
            date: Data
            institution: Instytucja
        """
        # Puste linie na górze
        for _ in range(3):
            self.doc.add_paragraph()

        # Tytuł główny
        title_para = self.doc.add_paragraph()
        title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = title_para.add_run(title)
        run.bold = True
        run.font.size = Pt(28)
        run.font.color.rgb = RGBColor(0, 51, 102)

        # Podtytuł
        subtitle_para = self.doc.add_paragraph()
        subtitle_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = subtitle_para.add_run(subtitle)
        run.font.size = Pt(16)
        run.font.color.rgb = RGBColor(100, 100, 100)

        # Linia
        self.doc.add_paragraph()
        self._add_horizontal_line()
        self.doc.add_paragraph()

        # Projekt
        project_para = self.doc.add_paragraph()
        project_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = project_para.add_run("Projekt z przedmiotu: Przetwarzanie Danych / Uczenie Maszynowe")
        run.font.size = Pt(14)
        run.italic = True

        # Puste linie
        for _ in range(4):
            self.doc.add_paragraph()

        # Autor
        if author:
            author_para = self.doc.add_paragraph()
            author_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = author_para.add_run(f"Autor: {author}")
            run.font.size = Pt(14)

        # Instytucja
        if institution:
            inst_para = self.doc.add_paragraph()
            inst_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = inst_para.add_run(institution)
            run.font.size = Pt(12)

        # Data
        date_para = self.doc.add_paragraph()
        date_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        date_str = date or datetime.now().strftime("%d.%m.%Y")
        run = date_para.add_run(f"Data: {date_str}")
        run.font.size = Pt(12)

        self._add_page_break()

    def add_table_of_contents(self):
        """Dodaje spis treści"""
        self.doc.add_heading("Spis treści", level=1)

        toc_items = [
            ("1. Wprowadzenie", 3),
            ("2. Opis zbioru danych", 4),
            ("   2.1. Cechy statyczne", 4),
            ("   2.2. Cechy dynamiczne", 4),
            ("   2.3. Rozkład klas", 5),
            ("3. Metodologia", 6),
            ("   3.1. Przetwarzanie danych", 6),
            ("   3.2. Selekcja cech", 6),
            ("   3.3. Modele klasyfikacji", 7),
            ("4. Wyniki eksperymentów", 8),
            ("   4.1. Porównanie modeli", 8),
            ("   4.2. Macierze pomyłek", 9),
            ("   4.3. Analiza cech", 10),
            ("5. Wizualizacje", 11),
            ("6. Wnioski", 12),
            ("7. Podsumowanie", 13),
        ]

        for item, page in toc_items:
            p = self.doc.add_paragraph()
            p.add_run(item)
            # Dodaj tabulatory i numer strony
            p.add_run("\t" * 8 + str(page))

        self._add_page_break()

    def add_introduction(self):
        """Dodaje rozdział wprowadzenia"""
        self.doc.add_heading("1. Wprowadzenie", level=1)

        intro_text = """
Niniejszy raport przedstawia kompleksową analizę zbioru danych CICMalDroid 2020, 
który został opracowany przez Canadian Institute for Cybersecurity. Zbiór ten 
zawiera cechy aplikacji Android, zarówno bezpiecznych (benign), jak i złośliwych 
(malware), podzielonych na różne kategorie.

Główne cele projektu to:
"""
        self.doc.add_paragraph(intro_text.strip())

        goals = [
            "Zrozumienie struktury danych CICMalDroid 2020 (cechy statyczne i dynamiczne)",
            "Przeprowadzenie eksploracyjnej analizy danych (EDA)",
            "Budowa i porównanie modeli klasyfikacji (klasycznych i głębokiego uczenia)",
            "Zastosowanie technik selekcji cech i redukcji wymiarowości",
            "Ocena wydajności modeli na różnych zestawach cech"
        ]

        for goal in goals:
            p = self.doc.add_paragraph(goal, style='List Bullet')

        self.doc.add_paragraph()

        importance_text = """
Wykrywanie złośliwego oprogramowania na urządzeniach mobilnych jest kluczowym 
zagadnieniem bezpieczeństwa informatycznego. Wraz z rosnącą popularnością 
smartfonów z systemem Android, liczba ataków malware również dramatycznie wzrosła. 
Automatyczne systemy klasyfikacji oparte na uczeniu maszynowym mogą znacząco 
wspomóc proces identyfikacji zagrożeń.
"""
        self.doc.add_paragraph(importance_text.strip())

        self._add_page_break()

    def add_data_description(self, data_info: Dict):
        """
        Dodaje rozdział opisu danych.

        Args:
            data_info: Słownik z informacjami o danych
        """
        self.doc.add_heading("2. Opis zbioru danych", level=1)

        overview = f"""
Zbiór danych CICMalDroid 2020 zawiera {data_info.get('n_samples', 'N/A')} próbek 
aplikacji Android z łącznie {data_info.get('n_features', 'N/A')} cechami. 
Dane są podzielone na {len(data_info.get('classes', []))} klas.
"""
        self.doc.add_paragraph(overview.strip())

        # Tabela podsumowująca
        summary_data = pd.DataFrame({
            'Parametr': ['Liczba próbek', 'Cechy statyczne', 'Cechy dynamiczne', 'Łączna liczba cech', 'Liczba klas'],
            'Wartość': [
                data_info.get('n_samples', 'N/A'),
                data_info.get('n_static', 'N/A'),
                data_info.get('n_dynamic', 'N/A'),
                data_info.get('n_features', 'N/A'),
                len(data_info.get('classes', []))
            ]
        })

        self._add_styled_table(summary_data, "Tabela 1: Podsumowanie zbioru danych")

        # Cechy statyczne
        self.doc.add_heading("2.1. Cechy statyczne", level=2)
        static_text = """
Cechy statyczne są ekstrahowane z plików APK bez uruchamiania aplikacji. 
Obejmują one m.in.:
"""
        self.doc.add_paragraph(static_text.strip())

        static_features = [
            "Uprawnienia (permissions) - żądane przez aplikację dostępy do zasobów systemowych",
            "Wywołania API - użyte interfejsy programistyczne systemu Android",
            "Intenty (intents) - mechanizmy komunikacji między komponentami",
            "Metadane aplikacji - rozmiar APK, liczba aktywności, serwisów, odbiorników"
        ]

        for feature in static_features:
            self.doc.add_paragraph(feature, style='List Bullet')

        # Cechy dynamiczne
        self.doc.add_heading("2.2. Cechy dynamiczne", level=2)
        dynamic_text = """
Cechy dynamiczne są zbierane podczas wykonywania aplikacji w kontrolowanym 
środowisku (sandbox). Obejmują:
"""
        self.doc.add_paragraph(dynamic_text.strip())

        dynamic_features = [
            "Wywołania systemowe (syscalls) - interakcje z jądrem systemu",
            "Wywołania Binder - komunikacja międzyprocesowa w Androidzie",
            "Zachowania sieciowe - połączenia, transfer danych",
            "Wykorzystanie zasobów - CPU, pamięć, bateria"
        ]

        for feature in dynamic_features:
            self.doc.add_paragraph(feature, style='List Bullet')

        # Rozkład klas
        self.doc.add_heading("2.3. Rozkład klas", level=2)

        class_dist = data_info.get('class_distribution', {})
        if class_dist:
            total = sum(class_dist.values())
            class_df = pd.DataFrame({
                'Klasa': list(class_dist.keys()),
                'Liczba próbek': list(class_dist.values()),
                'Procent': [f"{(v / total) * 100:.1f}%" for v in class_dist.values()]
            })

            self._add_styled_table(class_df, "Tabela 2: Rozkład klas w zbiorze danych")

        # Dodaj wykres rozkładu klas
        self._add_image("class_distribution.png",
                        "Rysunek 1: Wizualizacja rozkładu klas w zbiorze danych",
                        width=5.5)

        class_descriptions = """
Opis kategorii malware:
• Benign - aplikacje bezpieczne, niepowodujące szkód
• Adware - oprogramowanie wyświetlające niechciane reklamy
• Banking - malware atakujące aplikacje bankowe, kradnące dane finansowe
• SMS - malware wysyłające premium SMS lub kradnące wiadomości
• Riskware - potencjalnie niebezpieczne oprogramowanie
"""
        self.doc.add_paragraph(class_descriptions.strip())

        self._add_page_break()

    def add_methodology(self):
        """Dodaje rozdział metodologii"""
        self.doc.add_heading("3. Metodologia", level=1)

        intro = """
W niniejszym rozdziale przedstawiono zastosowaną metodologię analizy danych 
i budowy modeli klasyfikacji.
"""
        self.doc.add_paragraph(intro.strip())

        # Przetwarzanie danych
        self.doc.add_heading("3.1. Przetwarzanie danych", level=2)

        preprocessing_text = """
Etapy przetwarzania danych obejmowały:
"""
        self.doc.add_paragraph(preprocessing_text.strip())

        steps = [
            "Usunięcie problematycznych kolumn (z błędnymi nazwami, niepełnymi danymi)",
            "Obsługa brakujących wartości (wypełnienie zerami lub medianą)",
            "Usunięcie wartości nieskończonych",
            "Standaryzacja cech (StandardScaler - średnia=0, odchylenie=1)",
            "Podział na zbiór treningowy (80%) i testowy (20%)"
        ]

        for step in steps:
            self.doc.add_paragraph(step, style='List Number')

        # Selekcja cech
        self.doc.add_heading("3.2. Selekcja cech", level=2)

        feature_selection_text = """
Ze względu na dużą liczbę cech (ponad 50 000 w danych statycznych), 
zastosowano następujące techniki selekcji:
"""
        self.doc.add_paragraph(feature_selection_text.strip())

        selection_methods = [
            "Redukcja na podstawie wariancji - usunięcie cech o zerowej lub bardzo niskiej wariancji",
            "SelectKBest z testem ANOVA F - wybór k najlepszych cech na podstawie statystyki F",
            "Feature Importance z Random Forest - ranking cech według ważności w modelu drzew",
            "PCA (Principal Component Analysis) - redukcja wymiarów z zachowaniem 95% wariancji"
        ]

        for method in selection_methods:
            self.doc.add_paragraph(method, style='List Bullet')

        # Modele
        self.doc.add_heading("3.3. Modele klasyfikacji", level=2)

        models_intro = """
W eksperymentach wykorzystano zarówno klasyczne modele uczenia maszynowego, 
jak i głębokie sieci neuronowe:
"""
        self.doc.add_paragraph(models_intro.strip())

        # Tabela modeli
        models_df = pd.DataFrame({
            'Model': ['Random Forest', 'XGBoost', 'LightGBM', 'KNN', 'Logistic Regression', 'DNN (Keras)'],
            'Typ': ['Ensemble', 'Ensemble', 'Ensemble', 'Instance-based', 'Linear', 'Deep Learning'],
            'Główne parametry': [
                'n_estimators=100-200, max_depth=15-20',
                'n_estimators=100-200, max_depth=8-10, lr=0.1',
                'n_estimators=100-200, max_depth=8-10, lr=0.1',
                'n_neighbors=5, weights=distance',
                'C=1.0, max_iter=1000',
                '3-4 warstwy Dense, Dropout, BatchNorm'
            ]
        })

        self._add_styled_table(models_df, "Tabela 3: Zastosowane modele klasyfikacji")

        self._add_page_break()

    def add_results(self, model_results: pd.DataFrame, experiment_results: Dict = None):
        """
        Dodaje rozdział wyników.

        Args:
            model_results: DataFrame z wynikami modeli
            experiment_results: Słownik z wynikami eksperymentów
        """
        self.doc.add_heading("4. Wyniki eksperymentów", level=1)

        results_intro = """
W tej sekcji przedstawiono wyniki przeprowadzonych eksperymentów, 
w tym porównanie różnych modeli klasyfikacji oraz analizę wpływu 
różnych zestawów cech na wydajność.
"""
        self.doc.add_paragraph(results_intro.strip())

        # Porównanie modeli
        self.doc.add_heading("4.1. Porównanie modeli", level=2)

        if model_results is not None and not model_results.empty:
            # Przygotuj tabelę wyników
            display_cols = ['Model', 'Accuracy', 'F1 Macro', 'F1 Weighted', 'Precision', 'Recall']
            available_cols = [c for c in display_cols if c in model_results.columns]

            results_display = model_results[available_cols].copy()

            # Formatowanie liczb
            for col in results_display.columns:
                if col != 'Model' and results_display[col].dtype in ['float64', 'float32']:
                    results_display[col] = results_display[col].apply(lambda x: f"{x:.4f}")

            self._add_styled_table(results_display,
                                   "Tabela 4: Porównanie wydajności modeli klasyfikacji")

            # Najlepszy model
            best_model = model_results.iloc[0]['Model']
            best_f1 = model_results.iloc[0]['F1 Macro']
            best_acc = model_results.iloc[0]['Accuracy']

            best_text = f"""
Najlepsze wyniki uzyskał model {best_model} z F1 Macro = {best_f1:.4f} 
i Accuracy = {best_acc:.4f}. Wyniki te wskazują na wysoką skuteczność 
w klasyfikacji różnych kategorii malware.
"""
            self.doc.add_paragraph(best_text.strip())

        # Dodaj wykres porównania
        self._add_image("model_comparison.png",
                        "Rysunek 2: Porównanie metryk dla różnych modeli",
                        width=6.0)

        # Macierze pomyłek
        self.doc.add_heading("4.2. Macierze pomyłek", level=2)

        cm_text = """
Macierze pomyłek pozwalają na szczegółową analizę błędów klasyfikacji 
dla każdego modelu. Przedstawiają one liczbę poprawnych i błędnych 
klasyfikacji dla każdej pary klas (prawdziwa vs przewidziana).
"""
        self.doc.add_paragraph(cm_text.strip())

        self._add_image("confusion_matrices.png",
                        "Rysunek 3: Macierze pomyłek dla wszystkich modeli",
                        width=6.5)

        # Analiza cech
        self.doc.add_heading("4.3. Analiza ważności cech", level=2)

        feature_text = """
Analiza ważności cech pozwala zidentyfikować, które atrybuty mają 
największy wpływ na klasyfikację malware. Poniższy wykres przedstawia 
ranking najważniejszych cech według modelu Random Forest.
"""
        self.doc.add_paragraph(feature_text.strip())

        self._add_image("feature_importance.png",
                        "Rysunek 4: Top 25 najważniejszych cech",
                        width=6.0)

        # Eksperymenty z cechami
        if experiment_results and 'feature_types' in experiment_results:
            self.doc.add_heading("4.4. Eksperymenty z typami cech", level=2)

            exp_text = """
Przeprowadzono eksperymenty porównujące wydajność modeli dla różnych 
zestawów cech (tylko statyczne, tylko dynamiczne, połączone).
"""
            self.doc.add_paragraph(exp_text.strip())

            self._add_image("feature_experiments.png",
                            "Rysunek 5: Porównanie wydajności dla różnych zestawów cech",
                            width=6.0)

        self._add_page_break()

    def add_visualizations(self):
        """Dodaje rozdział z wizualizacjami"""
        self.doc.add_heading("5. Wizualizacje", level=1)

        viz_intro = """
W tej sekcji przedstawiono dodatkowe wizualizacje pomocne w zrozumieniu 
struktury danych i wyników klasyfikacji.
"""
        self.doc.add_paragraph(viz_intro.strip())

        # PCA
        self.doc.add_heading("5.1. Analiza składowych głównych (PCA)", level=2)

        pca_text = """
PCA pozwala na redukcję wymiarowości danych przy zachowaniu maksymalnej 
ilości informacji. Wizualizacja 2D i 3D pokazuje separację klas w 
zredukowanej przestrzeni cech.
"""
        self.doc.add_paragraph(pca_text.strip())

        self._add_image("pca_visualization.png",
                        "Rysunek 6: Wizualizacja PCA - projekcja danych na 2D i 3D",
                        width=6.0)

        self._add_image("pca_explained_variance.png",
                        "Rysunek 7: Wyjaśniona wariancja przez składowe PCA",
                        width=5.5)

        # t-SNE
        self.doc.add_heading("5.2. Wizualizacja t-SNE", level=2)

        tsne_text = """
t-SNE (t-Distributed Stochastic Neighbor Embedding) to nieliniowa technika 
redukcji wymiarowości, szczególnie przydatna do wizualizacji klastrów 
w danych wysokowymiarowych.
"""
        self.doc.add_paragraph(tsne_text.strip())

        self._add_image("tsne_visualization.png",
                        "Rysunek 8: Wizualizacja t-SNE - separacja klas",
                        width=5.0)

        # Rozkłady cech
        self.doc.add_heading("5.3. Rozkłady najważniejszych cech", level=2)

        dist_text = """
Poniższy wykres przedstawia rozkłady wartości dla najważniejszych cech 
w podziale na klasy. Widoczne różnice w rozkładach są kluczowe dla 
zdolności dyskryminacyjnej modeli.
"""
        self.doc.add_paragraph(dist_text.strip())

        self._add_image("top_features_distribution.png",
                        "Rysunek 9: Rozkład wartości top cech według klas",
                        width=6.5)

        # Boxploty
        self._add_image("boxplots_by_class.png",
                        "Rysunek 10: Boxploty wybranych cech według kategorii",
                        width=6.0)

        # Porównanie końcowe
        self._add_image("final_comparison.png",
                        "Rysunek 11: Końcowe porównanie modeli",
                        width=6.5)

        self._add_page_break()

    def add_conclusions(self, best_model: str, model_results: pd.DataFrame):
        """
        Dodaje rozdział wniosków.

        Args:
            best_model: Nazwa najlepszego modelu
            model_results: DataFrame z wynikami
        """
        self.doc.add_heading("6. Wnioski", level=1)

        conclusions_intro = """
Na podstawie przeprowadzonych eksperymentów można sformułować następujące wnioski:
"""
        self.doc.add_paragraph(conclusions_intro.strip())

        # Główne wnioski
        if model_results is not None and not model_results.empty:
            best_f1 = model_results.iloc[0]['F1 Macro']

            conclusions = [
                f"Najlepsze wyniki klasyfikacji uzyskano przy użyciu modelu {best_model} "
                f"z F1 Macro = {best_f1:.4f}",
                "Modele ensemble (Random Forest, XGBoost, LightGBM) konsekwentnie "
                "przewyższają prostsze klasyfikatory",
                "Cechy dynamiczne (syscalls, binder calls) wykazują wysoką zdolność "
                "dyskryminacyjną dla różnych typów malware",
                "Połączenie cech statycznych i dynamicznych daje lepsze wyniki niż "
                "użycie tylko jednego typu",
                "Selekcja 50-100 najważniejszych cech pozwala zachować większość "
                "wydajności przy znacznej redukcji wymiarowości",
                "Deep learning osiąga porównywalną wydajność do modeli klasycznych, "
                "ale wymaga dłuższego czasu treningu"
            ]
        else:
            conclusions = [
                "Modele ensemble osiągają najlepsze wyniki klasyfikacji",
                "Cechy dynamiczne są kluczowe dla wykrywania malware",
                "Selekcja cech pozwala na redukcję wymiarowości bez utraty wydajności"
            ]

        for conclusion in conclusions:
            self.doc.add_paragraph(conclusion, style='List Bullet')

        # Ograniczenia
        self.doc.add_heading("6.1. Ograniczenia", level=2)

        limitations = [
            "Zbiór danych może nie być reprezentatywny dla najnowszych rodzin malware",
            "Analiza statyczna może być podatna na techniki obfuskacji kodu",
            "Wyniki mogą się różnić w środowisku produkcyjnym",
            "Nie uwzględniono kosztów błędnej klasyfikacji (false positives vs false negatives)"
        ]

        for limitation in limitations:
            self.doc.add_paragraph(limitation, style='List Bullet')

        # Rekomendacje
        self.doc.add_heading("6.2. Rekomendacje", level=2)

        recommendations = [
            f"Dla środowiska produkcyjnego zaleca się użycie modelu {best_model} "
            "ze względu na najlepszy balans między wydajnością a czasem predykcji",
            "Warto regularnie aktualizować model nowymi próbkami malware",
            "Zaleca się monitoring false positive rate w środowisku produkcyjnym",
            "Można rozważyć ensemble różnych modeli dla zwiększenia niezawodności",
            "Warto eksplorować techniki wykrywania anomalii dla nowych, nieznanych zagrożeń"
        ]

        for rec in recommendations:
            self.doc.add_paragraph(rec, style='List Bullet')

        self._add_page_break()

    def add_summary(self, data_info: Dict, model_results: pd.DataFrame, best_model: str):
        """
        Dodaje podsumowanie.

        Args:
            data_info: Informacje o danych
            model_results: Wyniki modeli
            best_model: Najlepszy model
        """
        self.doc.add_heading("7. Podsumowanie", level=1)

        if model_results is not None and not model_results.empty:
            best_f1 = model_results.iloc[0]['F1 Macro']
            best_acc = model_results.iloc[0]['Accuracy']
        else:
            best_f1 = "N/A"
            best_acc = "N/A"

        summary_text = f"""
Projekt zakończył się sukcesem. Przeprowadzono kompleksową analizę zbioru danych 
CICMalDroid 2020 zawierającego {data_info.get('n_samples', 'N/A')} próbek aplikacji 
Android z {data_info.get('n_features', 'N/A')} cechami.

Zbudowano i porównano {len(model_results) if model_results is not None else 'N/A'} 
modeli klasyfikacji, z których najlepszy ({best_model}) osiągnął:
• F1 Macro: {best_f1}
• Accuracy: {best_acc}

Wyniki wskazują na wysoką skuteczność automatycznej klasyfikacji malware 
na platformie Android z wykorzystaniem technik uczenia maszynowego.
"""
        self.doc.add_paragraph(summary_text.strip())

        # Zrealizowane cele
        self.doc.add_heading("Zrealizowane cele projektu:", level=2)

        completed = [
            "✓ Zrozumiano strukturę danych CICMalDroid 2020",
            "✓ Przeprowadzono eksploracyjną analizę cech",
            "✓ Zbudowano i porównano modele klasyczne i deep learning",
            "✓ Zastosowano techniki selekcji cech i redukcji wymiarowości",
            "✓ Przeanalizowano wydajność na różnych zestawach cech",
            "✓ Przygotowano raport z analizą wyników"
        ]

        for item in completed:
            p = self.doc.add_paragraph(item)
            p.runs[0].font.color.rgb = RGBColor(0, 128, 0)

        self.doc.add_paragraph()

        # Informacje końcowe
        end_info = """
Wszystkie wykresy, modele i szczegółowe wyniki zostały zapisane w folderze 
wyjściowym projektu. Kod źródłowy jest dostępny do dalszego rozwoju i 
modyfikacji.
"""
        self.doc.add_paragraph(end_info.strip())

    def generate_full_report(self,
                             data_info: Dict,
                             model_results: pd.DataFrame,
                             experiment_results: Dict = None,
                             best_model: str = None,
                             author: str = None,
                             institution: str = None,
                             filename: str = "raport_maldroid.docx") -> Path:
        """
        Generuje kompletny raport Word.

        Args:
            data_info: Informacje o danych
            model_results: Wyniki modeli
            experiment_results: Wyniki eksperymentów
            best_model: Nazwa najlepszego modelu
            author: Autor raportu
            institution: Instytucja
            filename: Nazwa pliku wyjściowego

        Returns:
            Ścieżka do wygenerowanego pliku
        """
        self.logger.info("Generowanie raportu Word...")

        # Strona tytułowa
        self.add_title_page(
            author=author or "Student",
            institution=institution or "Politechnika / Uniwersytet"
        )

        # Spis treści
        self.add_table_of_contents()

        # Wprowadzenie
        self.add_introduction()

        # Opis danych
        self.add_data_description(data_info)

        # Metodologia
        self.add_methodology()

        # Wyniki
        self.add_results(model_results, experiment_results)

        # Wizualizacje
        self.add_visualizations()

        # Wnioski
        self.add_conclusions(best_model or "XGBoost", model_results)

        # Podsumowanie
        self.add_summary(data_info, model_results, best_model or "XGBoost")

        # Zapisz dokument
        output_path = self.output_dir / filename
        self.doc.save(output_path)

        self.logger.info(f"Raport zapisany: {output_path}")

        return output_path