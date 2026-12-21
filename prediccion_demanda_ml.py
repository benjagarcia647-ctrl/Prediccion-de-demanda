"""
Predicción de Demanda Eléctrica Horaria con Machine Learning (Regresión Ridge)
Garcia Lopez Hnos — Laboratorio IA + Ingeniería en Energía Eléctrica

Qué hace:
1. Genera un dataset realista de 90 días (2.160 horas) con:
   - Temperatura ambiente (verano, con picos de calor que disparan el aire acondicionado)
   - Hora del día y día de la semana (codificación cíclica seno/coseno)
   - Rezagos (lags): consumo 1 h antes y 24 h antes
2. Divide los datos respetando el orden temporal (80% entrenamiento / 20% prueba).
3. Entrena un modelo de Regresión Ridge desde cero con NumPy (ecuación normal):
       w = (X^T X + λ I)^(-1) X^T y
   (sin necesitar instalar librerías extra como scikit-learn).
4. Compara el modelo ML contra un baseline ingenuo (repetir el consumo de hace 24 h)
   usando MAE, RMSE, MAPE y R².
5. Exporta:
   - pronostico_test.csv (Real vs. Predicho para las últimas 18 jornadas)
   - prediccion_demanda.png (Gráfico de pronóstico y error por hora)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def generar_dataset_90d(dias: int = 90, semilla: int = 7) -> pd.DataFrame:
    """Simula 90 días de demanda horaria influida por temperatura y calendario."""
    rng = np.random.default_rng(semilla)
    fechas = pd.date_range("2026-10-01 00:00", periods=dias * 24, freq="h")
    n = len(fechas)
    t = np.arange(n)

    hora = fechas.hour.to_numpy()
    dow = fechas.dayofweek.to_numpy()
    es_finde = (dow >= 5).astype(float)

    # Temperatura ambiente (°C) con onda diaria + tendencia cálida hacia verano
    temp_base = 20.0 + 6.5 * (t / n)
    temp_diaria = 6.2 * np.sin((hora - 9) / 24 * 2 * np.pi)
    ola_calor = 2.8 * np.sin(t / (24 * 11) * 2 * np.pi)
    temp_c = temp_base + temp_diaria + ola_calor + rng.normal(0, 1.1, n)

    # Carga base según horario laboral / comercio (kW)
    perfil_habil = (
        3.2
        + 8.5 * np.exp(-0.5 * ((hora - 11.5) / 2.6) ** 2)
        + 9.8 * np.exp(-0.5 * ((hora - 19.5) / 2.3) ** 2)
    )
    perfil_finde = 2.6 + 4.8 * np.exp(-0.5 * ((hora - 13.0) / 3.2) ** 2)
    carga_base = np.where(es_finde > 0.5, perfil_finde, perfil_habil)

    # Efecto no lineal del aire acondicionado (se dispara arriba de 22 °C)
    grados_frio = np.maximum(0.0, temp_c - 22.0)
    carga_ac = 0.62 * grados_frio + 0.045 * (grados_frio ** 2)

    kw = carga_base + carga_ac + rng.normal(0, 0.7, n)
    kw = np.clip(kw, 1.2, None)

    return pd.DataFrame({
        "timestamp": fechas,
        "temp_c": np.round(temp_c, 2),
        "potencia_kw": np.round(kw, 2),
    })


def construir_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Crea variables de entrada (feature engineering) para pronosticar t."""
    d = df.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    hora = d["timestamp"].dt.hour.to_numpy()
    dow = d["timestamp"].dt.dayofweek.to_numpy()

    d["sin_h"] = np.sin(2 * np.pi * hora / 24)
    d["cos_h"] = np.cos(2 * np.pi * hora / 24)
    d["sin_2h"] = np.sin(4 * np.pi * hora / 24)
    d["cos_2h"] = np.cos(4 * np.pi * hora / 24)
    d["es_finde"] = (dow >= 5).astype(float)

    # Termo-dependencia del aire acondicionado (CDD: Cooling Degree Hours)
    d["cdh"] = np.maximum(0.0, d["temp_c"] - 22.0)
    d["cdh2"] = d["cdh"] ** 2
    d["cdh_x_habil"] = d["cdh"] * (1.0 - d["es_finde"])

    # Rezagos temporales (consumo previo conocido)
    d["lag_1h"] = d["potencia_kw"].shift(1)
    d["lag_24h"] = d["potencia_kw"].shift(24)

    d = d.dropna().reset_index(drop=True)
    feat_cols = [
        "sin_h", "cos_h", "sin_2h", "cos_2h", "es_finde",
        "temp_c", "cdh", "cdh2", "cdh_x_habil",
        "lag_1h", "lag_24h",
    ]
    return d, feat_cols


def entrenar_ridge(X: np.ndarray, y: np.ndarray, lam: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Estandariza X y resuelve Ridge por ecuación normal."""
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
    Xn = (X - mu) / sd
    y_mu = float(y.mean())
    yc = y - y_mu

    I = np.eye(Xn.shape[1])
    w = np.linalg.solve(Xn.T @ Xn + lam * I, Xn.T @ yc)
    return w, mu, sd, y_mu


def predecir_ridge(X: np.ndarray, w: np.ndarray, mu: np.ndarray, sd: np.ndarray, y_mu: float) -> np.ndarray:
    Xn = (X - mu) / sd
    return Xn @ w + y_mu


def metricas(y_real: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_real - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err) / np.maximum(np.abs(y_real), 0.1)) * 100)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_real - np.mean(y_real)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}


def graficar(test_df: pd.DataFrame, feat_cols: list[str], w: np.ndarray, salida_png: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.2), gridspec_kw={"height_ratios": [2.2, 1.1]})
    fig.patch.set_facecolor("#ffffff")

    # Mostrar últimos 7 días del conjunto de prueba para máxima claridad visual
    muestra = test_df.tail(24 * 7)
    ax1.plot(muestra["timestamp"], muestra["potencia_kw"], color="#0f172a", linewidth=1.8, label="Consumo real (kW)")
    ax1.plot(muestra["timestamp"], muestra["pred_ml"], color="#0284c7", linewidth=1.6, linestyle="--", label="Predicción ML (Ridge)")
    ax1.plot(muestra["timestamp"], muestra["lag_24h"], color="#94a3b8", linewidth=1.0, linestyle=":", alpha=0.85, label="Baseline (mismo horario ayer)")
    ax1.set_title("Pronóstico de Demanda Eléctrica — Últimos 7 días de prueba (Real vs. ML)", fontsize=12.5, fontweight="bold", pad=10)
    ax1.set_ylabel("Potencia (kW)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=9)

    # Importancia relativa de variables (|peso estandarizado|)
    imp = np.abs(w)
    orden = np.argsort(imp)
    ax2.barh([feat_cols[i] for i in orden], imp[orden], color="#059669", alpha=0.85)
    ax2.set_title("Peso relativo de cada variable en el modelo (coeficientes estandarizados)", fontsize=11, fontweight="bold", pad=8)
    ax2.set_xlabel("|w| (influencia sobre la demanda en kW)")
    ax2.grid(True, axis="x", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(salida_png, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pronóstico de demanda eléctrica con regresión Ridge.")
    parser.add_argument("--csv", type=str, default=None, help="CSV con columnas: timestamp, temp_c, potencia_kw")
    parser.add_argument("--lam", type=float, default=2.0, help="Regularización Ridge (λ)")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    df = pd.read_csv(args.csv) if args.csv else generar_dataset_90d()
    datos, feat_cols = construir_features(df)

    # Split temporal estricto (80% train / 20% test)
    split = int(len(datos) * 0.8)
    train_df = datos.iloc[:split].copy()
    test_df = datos.iloc[split:].copy()

    X_train = train_df[feat_cols].to_numpy(dtype=float)
    y_train = train_df["potencia_kw"].to_numpy(dtype=float)
    X_test = test_df[feat_cols].to_numpy(dtype=float)
    y_test = test_df["potencia_kw"].to_numpy(dtype=float)

    w, mu, sd, y_mu = entrenar_ridge(X_train, y_train, lam=args.lam)
    test_df["pred_ml"] = np.clip(predecir_ridge(X_test, w, mu, sd, y_mu), 0.5, None)
    test_df["error_kw"] = test_df["potencia_kw"] - test_df["pred_ml"]

    m_ml = metricas(y_test, test_df["pred_ml"].to_numpy())
    m_base = metricas(y_test, test_df["lag_24h"].to_numpy())

    mejora_rmse = (1.0 - m_ml["RMSE"] / m_base["RMSE"]) * 100 if m_base["RMSE"] > 0 else 0.0

    print("=" * 68)
    print("  PRONÓSTICO DE DEMANDA ELÉCTRICA (ML RIDGE) — GARCIA LOPEZ HNOS")
    print("=" * 68)
    print(f"Filas entrenamiento : {len(train_df)} h  |  Filas prueba : {len(test_df)} h")
    print(f"Variables usadas    : {len(feat_cols)} ({', '.join(feat_cols)})")
    print("-" * 68)
    print(f"{'Modelo':24s} | {'MAE (kW)':>8s} | {'RMSE (kW)':>9s} | {'MAPE (%)':>8s} | {'R²':>6s}")
    print("-" * 68)
    print(f"{'Baseline (ayer misma h)':24s} | {m_base['MAE']:8.2f} | {m_base['RMSE']:9.2f} | {m_base['MAPE']:8.2f} | {m_base['R2']:6.3f}")
    print(f"{'ML Ridge (este script)':24s} | {m_ml['MAE']:8.2f} | {m_ml['RMSE']:9.2f} | {m_ml['MAPE']:8.2f} | {m_ml['R2']:6.3f}")
    print("-" * 68)
    print(f"Mejora en RMSE vs. baseline: {mejora_rmse:.1f}%")
    print("=" * 68)

    csv_out = out_dir / "pronostico_test.csv"
    png_out = out_dir / "prediccion_demanda.png"
    test_df[["timestamp", "temp_c", "potencia_kw", "pred_ml", "lag_24h", "error_kw"]].to_csv(csv_out, index=False, encoding="utf-8-sig")
    graficar(test_df, feat_cols, w, png_out)

    print(f"\nArchivos generados en {out_dir}:")
    print(f" - {csv_out.name}")
    print(f" - {png_out.name}")


if __name__ == "__main__":
    main()