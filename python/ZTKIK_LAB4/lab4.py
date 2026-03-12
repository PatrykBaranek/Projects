#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LAB 4 — Shamir Secret Sharing (t, n) w GF(p)

Ten plik implementuje:
- split: podział sekretu na udziały
- reconstruct: rekonstrukcję sekretu z udziałów
- new-share: generowanie nowego udziału bez ponownego dzielenia sekretu
- demo: tryb interaktywny
- benchmark: pomiary czasu + wykresy

WAŻNE:
- Jeśli uruchomisz skrypt bez argumentów: python lab4.py
  to automatycznie uruchomi się tryb: demo
- Benchmark domyślnie spróbuje pokazać wykresy. Jeśli brak Tcl/Tk (tkinter),
  automatycznie przejdzie w tryb zapisu do plików PNG.
"""

from __future__ import annotations

import argparse
import os
import secrets
import sys
import time
from typing import List, Optional, Sequence, Tuple


Share = Tuple[int, int]

# Duża znana liczba pierwsza (Mersenne prime): 2^521 - 1
DEFAULT_P = 2**521 - 1


def mod_inverse(a: int, p: int) -> int:
    """Odwrotność modularna a^{-1} mod p."""
    return pow(a % p, -1, p)


def eval_polynomial(coeffs: Sequence[int], x: int, p: int) -> int:
    """
    Oblicza f(x) mod p dla wielomianu:
      f(x) = a0 + a1*x + ... + a_k*x^k
    Schemat Hornera.
    """
    x %= p
    acc = 0
    for c in reversed(coeffs):
        acc = (acc * x + (c % p)) % p
    return acc


def split_secret(secret_int: int, t: int, n: int, p: int = DEFAULT_P) -> List[Share]:
    """
    Dzieli sekret na n udziałów w schemacie (t, n).
    Zwraca listę par (x, y), gdzie x = 1..n.
    """
    if t < 2:
        raise ValueError("t musi być >= 2")
    if n < t:
        raise ValueError("n musi być >= t")
    if secret_int < 0:
        raise ValueError("Sekret musi być nieujemny (>= 0)")
    if secret_int >= p:
        raise ValueError("Sekret musi być mniejszy od p")
    if n >= p:
        raise ValueError("n musi być < p (żeby x były różne w GF(p))")

    # Losowy wielomian stopnia t-1: a0=sekret, reszta losowa z [1, p-1]
    coeffs = [secret_int] + [secrets.randbelow(p - 1) + 1 for _ in range(t - 1)]

    shares: List[Share] = []
    for x in range(1, n + 1):
        y = eval_polynomial(coeffs, x, p)
        shares.append((x, y))

    return shares


def lagrange_interpolate_at(x: int, shares: Sequence[Share], p: int) -> int:
    """
    Interpolacja Lagrange’a w punkcie x dla punktów (xi, yi) w GF(p).
    Złożoność: O(k^2), gdzie k=len(shares).
    """
    if len(shares) == 0:
        raise ValueError("Brak udziałów do interpolacji")

    xs = [xi for xi, _ in shares]
    if len(set(xs)) != len(xs):
        raise ValueError("Udziały muszą mieć różne wartości x")

    x %= p
    result = 0

    for i, (xi, yi) in enumerate(shares):
        xi %= p
        yi %= p

        num = 1
        den = 1
        for j, (xj, _) in enumerate(shares):
            if i == j:
                continue
            xj %= p
            num = (num * (x - xj)) % p
            den = (den * (xi - xj)) % p

        li = num * mod_inverse(den, p) % p
        result = (result + yi * li) % p

    return result


def reconstruct_secret(shares: Sequence[Share], p: int = DEFAULT_P) -> int:
    """Odtwarza sekret jako f(0) z podanych udziałów."""
    return lagrange_interpolate_at(0, shares, p)


def generate_new_share(
    x_new: int, known_shares: Sequence[Share], p: int = DEFAULT_P
) -> Share:
    """
    Generuje nowy udział (x_new, y_new) bez ponownego dzielenia sekretu,
    wykorzystując interpolację Lagrange’a w punkcie x_new.

    W praktyce known_shares powinno zawierać >= t udziałów.
    """
    if x_new <= 0:
        raise ValueError("x_new powinno być dodatnie (np. 1,2,3,...)")
    if x_new >= p:
        raise ValueError("x_new musi być < p")

    y_new = lagrange_interpolate_at(x_new, known_shares, p)
    return (x_new, y_new)


def text_to_int(s: str) -> int:
    data = s.encode("utf-8")
    return int.from_bytes(data, "big", signed=False)


def int_to_text(x: int) -> str:
    if x < 0:
        raise ValueError("Nie można zdekodować liczby ujemnej do tekstu")
    if x == 0:
        return ""
    length = (x.bit_length() + 7) // 8
    data = x.to_bytes(length, "big", signed=False)
    return data.decode("utf-8", errors="strict")


def parse_secret(value: str, secret_type: str) -> int:
    if secret_type == "int":
        return int(value)
    if secret_type == "text":
        return text_to_int(value)
    raise ValueError("Nieznany typ sekretu")


def format_shares(shares: Sequence[Share]) -> str:
    return "\n".join(f"{x},{y}" for x, y in shares)


def parse_share(s: str) -> Share:
    s = s.strip()
    if "," in s:
        a, b = s.split(",", 1)
    else:
        parts = s.split()
        if len(parts) != 2:
            raise ValueError(f"Niepoprawny format udziału: {s!r}")
        a, b = parts
    return int(a.strip()), int(b.strip())


def cmd_split(args: argparse.Namespace) -> int:
    p = args.p
    secret_int = parse_secret(args.secret, args.secret_type)

    shares = split_secret(secret_int=secret_int, t=args.t, n=args.n, p=p)

    print("=== SHAMIR: PODZIAŁ SEKRETU ===")
    print(f"t = {args.t}, n = {args.n}")
    print(f"p = {p}")
    print(f"secret_type = {args.secret_type}")
    print("Udziały (format: x,y):")
    print(format_shares(shares))
    return 0


def cmd_reconstruct(args: argparse.Namespace) -> int:
    p = args.p
    shares = [parse_share(s) for s in args.shares]
    secret_int = reconstruct_secret(shares, p=p)

    print("=== SHAMIR: ODTWARZANIE ===")
    print(f"p = {p}")
    print(f"Użyto udziałów: {len(shares)}")
    print(f"Sekret (int): {secret_int}")

    if args.secret_type == "text":
        try:
            print(f"Sekret (text): {int_to_text(secret_int)}")
        except Exception as e:
            print(f"Nie udało się zdekodować do UTF-8: {e}")

    return 0


def cmd_new_share(args: argparse.Namespace) -> int:
    p = args.p
    known_shares = [parse_share(s) for s in args.known_shares]
    new_share = generate_new_share(args.x_new, known_shares, p=p)

    print("=== SHAMIR: NOWY UDZIAŁ ===")
    print(f"p = {p}")
    print(f"x_new = {args.x_new}")
    print(f"Nowy udział (x,y): {new_share[0]},{new_share[1]}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    p = args.p

    print("=== SHAMIR: TRYB INTERAKTYWNY (DEMO) ===")
    t = int(input("Podaj t (próg): ").strip())
    n = int(input("Podaj n (liczba udziałów, n>=t): ").strip())
    secret_type = input("Typ sekretu [int/text]: ").strip().lower()
    if secret_type not in {"int", "text"}:
        print("Błędny typ sekretu.")
        return 2

    secret_raw = input("Podaj sekret: ").strip()
    secret_int = parse_secret(secret_raw, secret_type)

    shares = split_secret(secret_int=secret_int, t=t, n=n, p=p)

    print("\nWygenerowane udziały (x,y):")
    print(format_shares(shares))

    print("\nPodaj dowolne t udziałów do odtworzenia sekretu.")
    print("Format: x,y  (np. 1,12345)")
    selected: List[Share] = []
    while len(selected) < t:
        line = input(f"Udział {len(selected)+1}/{t}: ").strip()
        selected.append(parse_share(line))

    recovered_int = reconstruct_secret(selected, p=p)
    print("\nOdzyskany sekret:")
    print(f"- int:  {recovered_int}")
    if secret_type == "text":
        print(f"- text: {int_to_text(recovered_int)}")

    print("\nTest: mniej niż t udziałów (t-1) — wynik nie powinien być poprawny.")
    if t >= 2:
        subset = selected[: max(1, t - 1)]
        candidate = reconstruct_secret(subset, p=p)
        print(f"- rekonstrukcja z {len(subset)} udziałów daje: {candidate}")

    print("\nTest generowania nowego udziału bez ponownego dzielenia:")
    x_new = int(input("Podaj x_new (np. 100): ").strip())
    new_share = generate_new_share(x_new, selected, p=p)
    print(f"Nowy udział: {new_share[0]},{new_share[1]}")

    if t >= 2:
        extended = selected[: t - 1] + [new_share]
        check = reconstruct_secret(extended, p=p)
        print(f"Sekret z nowym udziałem (powinien być taki sam): {check}")

    return 0


def _qt_works() -> bool:
    try:
        import PyQt6  # type: ignore  # noqa: F401

        return True
    except Exception:
        pass
    try:
        import PySide6  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def _tkinter_works() -> bool:
    try:
        import tkinter as tk  # noqa: F401

        root = tk.Tk()
        root.withdraw()
        root.update_idletasks()
        root.destroy()
        return True
    except Exception:
        return False


def _setup_matplotlib(show: bool, backend: str) -> Tuple[object, bool, str]:
    """
    Zwraca (plt, final_show, chosen_backend).

    - Jeśli show=True, próbuje backendów GUI (auto): QtAgg -> TkAgg
    - Jeśli to się nie uda, przełącza na Agg i wymusza zapis do plików.
    """
    try:
        import matplotlib
    except Exception as e:
        raise RuntimeError(
            "Brak matplotlib. Zainstaluj: pip install matplotlib"
        ) from e

    chosen = backend

    if backend == "auto":
        if show:
            if _qt_works():
                chosen = "QtAgg"
            elif _tkinter_works():
                chosen = "TkAgg"
            else:
                chosen = "Agg"
                show = False
        else:
            chosen = "Agg"

    if chosen == "TkAgg" and not _tkinter_works():
        chosen = "Agg"
        show = False

    if chosen in {"QtAgg"} and not _qt_works():
        chosen = "Agg"
        show = False

    matplotlib.use(chosen, force=True)

    import matplotlib.pyplot as plt  # type: ignore

    return plt, show, chosen


def cmd_benchmark(args: argparse.Namespace) -> int:
    plt, final_show, chosen_backend = _setup_matplotlib(
        show=args.show, backend=args.backend
    )

    p = args.p
    secret_int = parse_secret(args.secret, args.secret_type)

    out_dir = args.out_dir
    if not final_show:
        os.makedirs(out_dir, exist_ok=True)

    print("=== BENCHMARK ===")
    print(f"Backend matplotlib: {chosen_backend}")
    if not final_show:
        print(
            "Tryb bez GUI: wykresy zostaną zapisane do plików PNG w katalogu:"
            f" {out_dir}"
        )

    # 1) Czas generowania w funkcji n
    n_values = args.n_values
    t_fixed = args.t

    generation_times: List[float] = []
    for n in n_values:
        start = time.perf_counter()
        split_secret(secret_int=secret_int, t=t_fixed, n=n, p=p)
        generation_times.append(time.perf_counter() - start)

    plt.figure()
    plt.plot(n_values, generation_times, marker="o")
    plt.xlabel("Liczba udziałów (n)")
    plt.ylabel("Czas generowania [s]")
    plt.title("Czas generowania udziałów w funkcji n")
    plt.grid(True)

    if not final_show:
        plt.savefig(
            os.path.join(out_dir, "benchmark_generation_vs_n.png"),
            dpi=args.dpi,
            bbox_inches="tight",
        )
        plt.close()

    # 2) Czas rekonstrukcji w funkcji t
    t_values = args.t_values
    n_fixed = max(50, max(n_values))

    reconstruction_times: List[float] = []
    for tv in t_values:
        shares = split_secret(secret_int=secret_int, t=tv, n=n_fixed, p=p)
        subset = shares[:tv]
        start = time.perf_counter()
        reconstruct_secret(subset, p=p)
        reconstruction_times.append(time.perf_counter() - start)

    plt.figure()
    plt.plot(t_values, reconstruction_times, marker="o")
    plt.xlabel("Próg rekonstrukcji (t)")
    plt.ylabel("Czas odtwarzania [s]")
    plt.title("Czas odtwarzania sekretu w funkcji t")
    plt.grid(True)

    if not final_show:
        plt.savefig(
            os.path.join(out_dir, "benchmark_reconstruct_vs_t.png"),
            dpi=args.dpi,
            bbox_inches="tight",
        )
        plt.close()

    # 3) Czas operacji w funkcji długości sekretu (tylko dla typu int)
    if args.secret_type == "int":
        lengths = args.secret_lengths
        op_times: List[float] = []

        for L in lengths:
            secret_len_int = int("9" * L)
            if secret_len_int >= p:
                op_times.append(float("nan"))
                continue

            start = time.perf_counter()
            shares = split_secret(
                secret_int=secret_len_int, t=args.op_t, n=args.op_n, p=p
            )
            reconstruct_secret(shares[: args.op_t], p=p)
            op_times.append(time.perf_counter() - start)

        plt.figure()
        plt.plot(lengths, op_times, marker="o")
        plt.xlabel("Długość sekretu (liczba cyfr)")
        plt.ylabel("Czas operacji [s]")
        plt.title("Czas (dzielenie + rekonstrukcja) w funkcji długości sekretu")
        plt.grid(True)

        if not final_show:
            plt.savefig(
                os.path.join(out_dir, "benchmark_operation_vs_secret_length.png"),
                dpi=args.dpi,
                bbox_inches="tight",
            )
            plt.close()

    if final_show:
        plt.show()

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shamir_secret_sharing",
        description="Implementacja algorytmu dzielenia sekretu Shamira (t,n) w GF(p).",
    )
    parser.add_argument(
        "--p",
        type=int,
        default=DEFAULT_P,
        help="Moduł pierwszy p (domyślnie: 2^521-1).",
    )

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_split = sub.add_parser("split", help="Podziel sekret na n udziałów.")
    p_split.add_argument("--t", type=int, required=True)
    p_split.add_argument("--n", type=int, required=True)
    p_split.add_argument("--secret", type=str, required=True)
    p_split.add_argument(
        "--secret-type",
        choices=["int", "text"],
        default="int",
        help="Typ sekretu na wejściu.",
    )
    p_split.set_defaults(func=cmd_split)

    p_rec = sub.add_parser("reconstruct", help="Odtwórz sekret z podanych udziałów.")
    p_rec.add_argument(
        "--shares",
        type=str,
        nargs="+",
        required=True,
        help='Udziały w formacie "x,y" (np. 1,123 2,456 ...).',
    )
    p_rec.add_argument(
        "--secret-type",
        choices=["int", "text"],
        default="int",
        help="Jeśli text, spróbuj zdekodować sekret do UTF-8.",
    )
    p_rec.set_defaults(func=cmd_reconstruct)

    p_new = sub.add_parser(
        "new-share",
        help="Wygeneruj nowy udział (x_new,y_new) na podstawie znanych udziałów.",
    )
    p_new.add_argument("--x-new", dest="x_new", type=int, required=True)
    p_new.add_argument(
        "--known-shares",
        type=str,
        nargs="+",
        required=True,
        help='Znane udziały w formacie "x,y" (zwykle >= t udziałów).',
    )
    p_new.set_defaults(func=cmd_new_share)

    p_demo = sub.add_parser("demo", help="Tryb interaktywny (split+reconstruct+new).")
    p_demo.set_defaults(func=cmd_demo)

    p_bench = sub.add_parser("benchmark", help="Pomiary czasu i wykresy.")
    p_bench.add_argument("--t", type=int, default=3)
    p_bench.add_argument("--secret", type=str, default="123456789")
    p_bench.add_argument("--secret-type", choices=["int", "text"], default="int")
    p_bench.add_argument(
        "--n-values",
        type=int,
        nargs="+",
        default=[10, 100, 1000, 5000],
    )
    p_bench.add_argument(
        "--t-values",
        type=int,
        nargs="+",
        default=[2, 3, 5, 10, 20, 30],
    )
    p_bench.add_argument(
        "--secret-lengths",
        type=int,
        nargs="+",
        default=[10, 50, 100, 200, 500],
    )
    p_bench.add_argument("--op-t", type=int, default=5)
    p_bench.add_argument("--op-n", type=int, default=20)

    p_bench.add_argument(
        "--show",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pokaż wykresy w oknie (wymaga działającego GUI).",
    )
    p_bench.add_argument(
        "--backend",
        choices=["auto", "Agg", "TkAgg", "QtAgg"],
        default="auto",
        help="Backend matplotlib. auto spróbuje GUI i spadnie do Agg.",
    )
    p_bench.add_argument(
        "--out-dir",
        type=str,
        default="plots",
        help="Katalog zapisu wykresów, gdy --no-show lub brak GUI.",
    )
    p_bench.add_argument("--dpi", type=int, default=150)

    p_bench.set_defaults(func=cmd_benchmark)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    Jeśli skrypt uruchomiony bez argumentów, domyślnie uruchamiamy 'demo'.
    """
    parser = build_parser()

    if argv is None:
        argv = sys.argv[1:]

    if len(argv) == 0:
        argv = ["demo"]

    args = parser.parse_args(list(argv))
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())