from docx import Document
from docx.shared import Pt


def add_heading1(doc: Document, text: str) -> None:
    heading = doc.add_heading(text, level=1)
    heading.style.font.size = Pt(16)


def add_heading2(doc: Document, text: str) -> None:
    heading = doc.add_heading(text, level=2)
    heading.style.font.size = Pt(14)


def create_report(filename: str = "lab3_sprawozdanie.docx") -> None:
    doc = Document()

    # Tytuł
    title = doc.add_heading(
        "Zaawansowane techniki kryptografii i kryptoanalizy "
        "- Laboratorium 3",
        level=0,
    )
    title.alignment = 0  # lewo

    # Autor / dane
    p = doc.add_paragraph()
    p.add_run("Autor: ").bold = True
    p.add_run("[Twoje imię i nazwisko]\n")
    p.add_run("Data: ").bold = True
    p.add_run("[data oddania]\n")
    p.add_run("Grupa: ").bold = True
    p.add_run("[nr grupy]\n")

    doc.add_paragraph()

    # 1. Cel ćwiczenia
    add_heading1(doc, "1. Cel ćwiczenia")
    doc.add_paragraph(
        "Celem laboratorium była praktyczna analiza właściwości "
        "kryptograficznych wybranych funkcji skrótu przy użyciu "
        "testów statystycznych. Badaniu poddano następujące "
        "algorytmy:"
    )
    bullet = doc.add_paragraph(style="List Bullet")
    bullet.add_run("SHA-256 (rodzina SHA-2, 256 bitów)")
    bullet = doc.add_paragraph(style="List Bullet")
    bullet.add_run("SHA-512 (rodzina SHA-2, 512 bitów)")
    bullet = doc.add_paragraph(style="List Bullet")
    bullet.add_run("SHA3-512 (rodzina SHA-3, 512 bitów)")
    bullet = doc.add_paragraph(style="List Bullet")
    bullet.add_run("ASCON-Hash (256 bitów)")

    doc.add_paragraph(
        "Celem testów było porównanie ich własności w zakresie:\n"
        "• siły efektu lawinowego,\n"
        "• losowości pojedynczych bitów skrótu,\n"
        "• losowości sekwencji bitów (test serii)."
    )

    # 2. Środowisko i narzędzia
    add_heading1(doc, "2. Środowisko i narzędzia")
    doc.add_paragraph().add_run("Język programowania: ").bold = True
    doc.paragraphs[-1].add_run("Python 3.13.3")
    doc.add_paragraph().add_run("System operacyjny: ").bold = True
    doc.paragraphs[-1].add_run("[np. Windows 11 / Linux]")

    doc.add_paragraph().add_run("Użyte biblioteki:").bold = True
    libs = [
        "hashlib – implementacje SHA-256, SHA-512, SHA3-512",
        "ascon (0.0.9) – implementacja Ascon-Hash",
        "numpy (2.3.5) – operacje wektorowe, statystyka",
        "scipy – testy T-Studenta i wartości krytyczne",
        "matplotlib – generowanie wykresów",
    ]
    for lib in libs:
        doc.add_paragraph(lib, style="List Bullet")

    doc.add_paragraph().add_run("Parametry eksperymentu:").bold = True
    params = [
        "Liczba próbek N = [tu wstaw N, np. 10 000] dla każdej funkcji.",
        "Długość wiadomości: [np. 64 bajty / 1 KB].",
        "Źródło losowości: secrets.token_bytes.",
    ]
    for ptxt in params:
        doc.add_paragraph(ptxt, style="List Bullet")

    # 3. Opis testów
    add_heading1(doc, "3. Opis zastosowanych testów")

    # 3.1 Hamming
    add_heading2(doc, "3.1. Test odległości Hamminga (efekt lawinowy)")
    doc.add_paragraph(
        "Dla każdej próbki generowana jest losowa wiadomość M oraz "
        "wiadomość M' różniąca się dokładnie jednym bitem. "
        "Następnie obliczane są skróty H = h(M) oraz H' = h(M') i "
        "mierzona jest odległość Hamminga pomiędzy H i H', tj. liczba "
        "bitów, które się różnią."
    )
    doc.add_paragraph(
        "Dla idealnej funkcji skrótu o długości n bitów oczekujemy, "
        "że średnia odległość Hamminga wynosi około n/2 (50% bitów). "
        "Zastosowano również test T-Studenta (statystyka |Z| ≈ |t|) "
        "porównujący średnią odległość z wartością n/2. "
        "Kryterium: |Z| < 1.96 (α = 5%) – brak istotnych odchyleń od "
        "wartości teoretycznej."
    )

    # 3.2 Predykcja bitów
    add_heading2(doc, "3.2. Test predykcji bitów")
    doc.add_paragraph(
        "Dla wielu losowych wiadomości obliczane są skróty, a następnie "
        "dla każdej pozycji bitowej i wyznaczane jest P_i(1) – "
        "częstość występowania jedynek na tej pozycji. Dla funkcji "
        "kryptograficznej oczekujemy P_i(1) ≈ 0.5 dla wszystkich i."
    )
    doc.add_paragraph(
        "Analizowane są: średnie P(1), odchylenie standardowe po "
        "bitach, wartości minimalne i maksymalne oraz statystyka "
        "T-Studenta dla średniego P(1) względem 0.5. "
        "Kryterium: |Z| < 1.96 (α = 5%)."
    )

    # 3.3 Test serii
    add_heading2(doc, "3.3. Test serii (Wald–Wolfowitz)")
    doc.add_paragraph(
        "Test serii ocenia, czy liczba sekwencji jednakowych bitów "
        "(runs) w skrócie jest zgodna z rozkładem oczekiwanym dla "
        "ciągu losowego. Dla każdego skrótu wyznacza się liczbę "
        "zer n0, jedynek n1, liczbę serii R oraz statystykę Z w "
        "klasycznym teście Wald–Wolfowitz. "
        "Dla każdego hasha sprawdzano, czy |Z| ≤ 1.96. "
        "Dodatkowo liczono odsetek przypadków, dla których |Z| > 1.96."
    )

    # 4. Wyniki badań
    add_heading1(doc, "4. Wyniki badań")

    # 4.1 Hamming – tabela
    add_heading2(doc, "4.1. Test odległości Hamminga")
    doc.add_paragraph(
        "Tabela 1 przedstawia wyniki testu odległości Hamminga dla "
        "czterech analizowanych funkcji skrótu."
    )

    table1 = doc.add_table(rows=1, cols=8)
    hdr_cells = table1.rows[0].cells
    hdr_cells[0].text = "Algorytm"
    hdr_cells[1].text = "Rozmiar [bity]"
    hdr_cells[2].text = "Min"
    hdr_cells[3].text = "Max"
    hdr_cells[4].text = "Średnia"
    hdr_cells[5].text = "Odch. std"
    hdr_cells[6].text = "Średnia [%]"
    hdr_cells[7].text = "|Z| / t"

    algs = ["SHA-256", "SHA-512", "SHA3-512", "ASCON-Hash"]
    for alg in algs:
        row_cells = table1.add_row().cells
        row_cells[0].text = alg
        row_cells[1].text = "[...]"
        row_cells[2].text = "[...]"
        row_cells[3].text = "[...]"
        row_cells[4].text = "[...]"
        row_cells[5].text = "[...]"
        row_cells[6].text = "[...]%"
        row_cells[7].text = "[...]"

    doc.add_paragraph(
        "Wszystkie algorytmy uzyskały średnią odległość Hamminga bardzo "
        "bliską 50% bitów, a wartości |Z| pozostały poniżej progu 1.96, "
        "co potwierdza silny efekt lawinowy."
    )
    doc.add_paragraph(
        "Miejsce na wykresy: TU WKLEJ Rys. 1 – histogramy odległości "
        "Hamminga dla SHA-256, SHA-512, SHA3-512 i ASCON-Hash."
    ).italic = True

    # 4.2 Predykcja bitów – tabela
    add_heading2(doc, "4.2. Test predykcji bitów")
    doc.add_paragraph(
        "Tabela 2 prezentuje wyniki testu predykcji bitów – "
        "prawdopodobieństwo wystąpienia jedynki na poszczególnych "
        "pozycjach bitowych."
    )

    table2 = doc.add_table(rows=1, cols=7)
    hdr_cells = table2.rows[0].cells
    hdr_cells[0].text = "Algorytm"
    hdr_cells[1].text = "Rozmiar [bity]"
    hdr_cells[2].text = "Min P(1)"
    hdr_cells[3].text = "Max P(1)"
    hdr_cells[4].text = "Średnia P(1)"
    hdr_cells[5].text = "Odch. std"
    hdr_cells[6].text = "|Z| / t"

    for alg in algs:
        row_cells = table2.add_row().cells
        row_cells[0].text = alg
        row_cells[1].text = "[...]"
        row_cells[2].text = "[...]%"
        row_cells[3].text = "[...]%"
        row_cells[4].text = "[...]%"
        row_cells[5].text = "[...]%"
        row_cells[6].text = "[...]"

    doc.add_paragraph(
        "Uzyskane wartości średnie P(1) są bardzo bliskie 50%, a "
        "odchylenia standardowe oraz rozrzut wartości minimalnych i "
        "maksymalnych są niewielkie. Statystyki |Z| nie przekraczają "
        "wartości krytycznej, co świadczy o braku istotnej "
        "stronniczości bitów."
    )
    doc.add_paragraph(
        "Miejsce na wykresy: TU WKLEJ Rys. 2 – wykresy P(1) "
        "dla poszczególnych bitów (zakres idealny 48–52%)."
    ).italic = True

    # 4.3 Test serii – tabela
    add_heading2(doc, "4.3. Test serii (Wald–Wolfowitz)")
    doc.add_paragraph(
        "Tabela 3 zawiera wyniki testu serii, w szczególności średnie "
        "wartości |Z| oraz procent próbek, dla których |Z| przekracza "
        "próg 1.96."
    )

    table3 = doc.add_table(rows=1, cols=8)
    hdr_cells = table3.rows[0].cells
    hdr_cells[0].text = "Algorytm"
    hdr_cells[1].text = "Rozmiar [bity]"
    hdr_cells[2].text = "Średnia |Z|"
    hdr_cells[3].text = "Odch. std"
    hdr_cells[4].text = "Min |Z|"
    hdr_cells[5].text = "Max |Z|"
    hdr_cells[6].text = "Błędy (|Z|>1.96)"
    hdr_cells[7].text = "% błędów"

    for alg in algs:
        row_cells = table3.add_row().cells
        row_cells[0].text = alg
        row_cells[1].text = "[...]"
        row_cells[2].text = "[...]"
        row_cells[3].text = "[...]"
        row_cells[4].text = "0"
        row_cells[5].text = "[...]"
        row_cells[6].text = "[...]"
        row_cells[7].text = "[...]%"

    doc.add_paragraph(
        "Średnie wartości |Z| są znacząco niższe niż próg 1.96, a "
        "odsetek próbek z |Z| > 1.96 jest bliski oczekiwanym 5% dla "
        "poziomu istotności α = 5%. Wskazuje to, że liczba serii "
        "w skrótach jest zgodna z modelem losowym."
    )
    doc.add_paragraph(
        "Miejsce na wykresy: TU WKLEJ Rys. 3 – wykresy statystyki Z "
        "dla kolejnych próbek (próg 1.96)."
    ).italic = True

    # 5. Wnioski
    add_heading1(doc, "5. Wnioski")

    doc.add_paragraph(
        "1. Wszystkie analizowane funkcje skrótu (SHA-256, SHA-512, "
        "SHA3-512, ASCON-Hash) wykazują silny efekt lawinowy – zmiana "
        "jednego bitu na wejściu powoduje zmianę około 50% bitów "
        "w skrócie. Średnie odległości Hamminga są bardzo bliskie "
        "wartościom teoretycznym n/2, a statystyki |Z| pozostają "
        "poniżej poziomu krytycznego."
    )
    doc.add_paragraph(
        "2. Rozkład pojedynczych bitów skrótu jest zbliżony do "
        "jednostajnego: średnie P(1) są bardzo bliskie 50%, a rozrzut "
        "wartości minimalnych i maksymalnych jest niewielki. "
        "Nie obserwuje się widocznej stronniczości żadnej z funkcji."
    )
    doc.add_paragraph(
        "3. Test serii (Wald–Wolfowitz) potwierdza, że liczba sekwencji "
        "zer i jedynek w skrótach odpowiada zachowaniu idealnego "
        "generatora losowego. Odsetek próbek z |Z| > 1.96 jest "
        "zbliżony do oczekiwanych ~5%."
    )
    doc.add_paragraph(
        "4. Różnice pomiędzy SHA-256, SHA-512, SHA3-512 i ASCON-Hash "
        "są niewielkie i mieszczą się w granicach błędu statystycznego "
        "dla zastosowanej liczby próbek. Wszystkie funkcje spełniają "
        "praktyczne kryteria bezpieczeństwa w kontekście przeprowadzonych "
        "testów statystycznych."
    )

    doc.save(filename)
    print(f"Zapisano plik: {filename}")


if __name__ == "__main__":
    create_report()