#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug  5 14:13:33 2025

@author: mariencivard
"""

import yfinance as yf
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns

# === Paramètres ===
start_date = "2024-08-01"
end_date = "2025-08-05"
btc_ticker = "BTC-EUR"
freq = "W-FRI"

actions = [
    {"nom": "IBIT ETF", "ticker": "IBIT"},
    {"nom": "MicroStrategy", "ticker": "MSTR"},
    {"nom": "The Blockchain Group", "ticker": "ALTBG.PA"},
    {"nom": "Sequans Communications S.A.", "ticker": "SQNS"},
]

# === Fonction Bitcoin (vendredi 22h heure Paris) ===
def get_btc_weekly_returns():
    btc = yf.download(btc_ticker, start=start_date, end=end_date, interval="60m", progress=False)
    
    if btc.empty:
        raise ValueError("⚠️ Données BTC non récupérées.")

    # Assurer timezone en Europe/Paris
    btc.index = btc.index.tz_convert("Europe/Paris") if btc.index.tz else btc.index.tz_localize("UTC").tz_convert("Europe/Paris")

    # Filtrer les vendredis 22h
    btc_22h = btc[(btc.index.weekday == 4) & (btc.index.hour == 22)]
    btc_weekly = btc_22h["Close"]

    # Calcul des rendements hebdomadaires
    btc_returns = btc_weekly.pct_change().dropna()
    btc_returns.name = "Crypto_return"

    # Convertir index en tz-naive et le normaliser
    btc_returns.index = btc_returns.index.tz_convert(None)
    btc_returns.index = btc_returns.index.normalize()

    print("\n📈 BTC (vendredi 22h Paris) returns:")
    print(btc_returns.head())
    return btc_returns


# === Analyse principale ===
btc_returns = get_btc_weekly_returns()
resultats = []

for action in actions:
    nom = action["nom"]
    ticker = action["ticker"]
    print(f"\n🔍 Traitement de {nom} ({ticker})")

    try:
        df_stock = yf.download(ticker, start=start_date, end=end_date, progress=False)["Close"]
        if df_stock.empty:
            raise ValueError("⚠️ Données boursières non récupérées.")

        weekly_prices = df_stock.resample(freq).last()
        stock_returns = weekly_prices.pct_change().dropna()
        stock_returns.name = "Stock_return"
        stock_returns.index = stock_returns.index.normalize()  # Supprimer heure

        print(f"📅 Index action : {stock_returns.index.min()} → {stock_returns.index.max()} ({len(stock_returns)} points)")
        print(f"📅 Index crypto : {btc_returns.index.min()} → {btc_returns.index.max()} ({len(btc_returns)} points)")

        df = pd.concat([stock_returns, btc_returns], axis=1).dropna()
        df.columns = ["Stock_return", "Crypto_return"]  # ✅ Renommer les colonnes
        print("✅ Colonnes concaténées :", df.columns.tolist())
        print("✅ df.head():\n", df.head())

        if df.empty:
            raise ValueError("Aucune donnée commune pour la régression.")

        # Régression linéaire
        X = sm.add_constant(df["Crypto_return"])
        y = df["Stock_return"]
        model = sm.OLS(y, X).fit()

        beta = round(model.params["Crypto_return"], 2)
        r_squared = round(model.rsquared, 2)
        p_val = round(model.pvalues["Crypto_return"], 4)

        resultats.append({
            "Société": nom,
            "Ticker": ticker,
            "Beta (BTC)": beta,
            "R²": r_squared,
            "p-value": p_val,
            "Erreur": ""
        })

        # Graphique de régression
        sns.regplot(x="Crypto_return", y="Stock_return", data=df,
                    scatter_kws={"alpha": 0.6}, line_kws={"color": "red"})
        plt.title(f"{nom} (β = {beta}, R² = {r_squared})")
        plt.xlabel("Rendement BTC")
        plt.ylabel("Rendement Action")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"❌ Erreur pour {nom} : {e}")
        resultats.append({
            "Société": nom,
            "Ticker": ticker,
            "Beta (BTC)": "Erreur",
            "R²": "-",
            "p-value": "-",
            "Erreur": str(e)
        })

# === Résultats finaux ===
df_resultats = pd.DataFrame(resultats)
print("\n📊 Résultats finaux de l'analyse beta crypto (hebdo) :\n")
print(df_resultats.to_string(index=False))

