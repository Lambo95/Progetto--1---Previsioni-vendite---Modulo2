import pandas as pd
import numpy as np

""" Traccia:
Lavorare su un dataset di vendite storiche per comprendere i dati, pulirli, trasformarli e produrre delle
previsioni di base usando metodi semplici e direttamente implementabili con Pandas e Python “puro”. """

np.random.seed(42)

# Intervallo di date
date_range = pd.date_range("2022-01-01", "2024-01-01", freq="D")

# Lista prodotti
prodotti = ["Laptop", "Smartphone", "Tablet", "Monitor", "Mouse", "Tastiera", "Smartwatch"]

# Prezzi unitari
prezzi_unitari = {
    "Laptop": 1200,
    "Smartphone": 800,
    "Tablet": 500,
    "Monitor": 300,
    "Mouse": 25,
    "Tastiera": 40,
    "Smartwatch": 250
}

# Numero di prodotti venduti ogni giorno
n_prodotti_giorno = np.random.randint(1, 6, size=len(date_range))

righe = []

for data, n in zip(date_range, n_prodotti_giorno):
    prodotti_del_giorno = np.random.choice(prodotti, n, replace=True)
    vendite = np.random.randint(1, 10, size=n)

    # Prezzo unitario per ogni prodotto
    prezzi = [prezzi_unitari[p] for p in prodotti_del_giorno]

    for p, v, pr in zip(prodotti_del_giorno, vendite, prezzi):
        righe.append([data, p, v, pr])

df = pd.DataFrame(righe, columns=["Data", "Prodotto", "Vendite", "Prezzo"])

# 2% vendite mancanti
nan_mask = np.random.rand(len(df)) < 0.02
df.loc[nan_mask, "Vendite"] = np.nan

# 2% prezzi mancanti
nan_mask2 = np.random.rand(len(df)) < 0.02
df.loc[nan_mask2, "Prezzo"] = np.nan

duplicati = df.sample(200, random_state=42)
df = pd.concat([df, duplicati], ignore_index=True)

""" Parte 1 - Caricamento e esplorazione dati
1. Leggere il dataset con Pandas.
2. Visualizzare le prime righe, la struttura (.info()), e statistiche descrittive (.describe()). """

print(df.head())
print(f"Df info e descrizione:\n {df.info()}\n {df.describe()}")

""" Parte 2 - Pulizia
3. Gestire valori mancanti (es. sostituire con 0 o media).
4. Rimuovere duplicati.
5. Verificare che i tipi di dato siano corretti (date come datetime, quantità come numeri, ecc.). """

df["Vendite"] = df["Vendite"].fillna(df["Vendite"].mean())
df["Prezzo"] = df["Prezzo"].fillna(df["Prezzo"].mean())

df = df.sort_values('Data', ascending=False).drop_duplicates('Data', keep='first')

print(f"Verifico tipi di dati:\n {df.dtypes}")

""" Parte 3 - Analisi esplorativa
6. Calcolare vendite totali per prodotto.
7. Individuare il prodotto più venduto e quello meno venduto.
8. Calcolare vendite medie giornaliere. """

#vendite_totali_per_prodotto = df["Vendite"].groupby(df["Prodotto"]).count()
vendite_per_prodotto = df.groupby("Prodotto")["Vendite"].count()
print(f"Vendite totali per prodotto:\n{vendite_per_prodotto}")

prodotto_piu_venduto = vendite_per_prodotto.idxmax()
prodotto_meno_venduto = vendite_per_prodotto.idxmin()

print(f"Prodotto più venduto: {prodotto_piu_venduto} ({vendite_per_prodotto.max()} vendite)")
print(f"Prodotto meno venduto: {prodotto_meno_venduto} ({vendite_per_prodotto.min()} vendite)")

vendite_giornaliere = df.groupby("Data")["Vendite"].sum()
vendite_medie_giornaliere = vendite_giornaliere.mean()

print(f"Vendite medie giornaliere: {vendite_medie_giornaliere:.2f}")
