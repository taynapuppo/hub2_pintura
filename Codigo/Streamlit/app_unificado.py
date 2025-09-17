# app.py
# -*- coding: utf-8 -*-

import os
import re
from pathlib import Path
from typing import Dict, List
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import joblib

import streamlit as st
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, RobustScaler, PowerTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb


try:
    from lightgbm import LGBMRegressor
except Exception:
    LGBMRegressor = None

try:
    from catboost import CatBoostRegressor
except Exception:
    CatBoostRegressor = None

# ======================================================================
# CONFIG
# ======================================================================
st.set_page_config(page_title="Qualidade dos Dados • Sprint 4", layout="wide")

try:
    # Sobe 2 níveis: de Código/Streamlit → Código → Sprint 4
    BASE_DIR = Path(__file__).resolve().parents[2]
except NameError:
    BASE_DIR = Path.cwd()


# Caminho dos dados
DADOS_PATH = BASE_DIR / "Dados_concatenados" / "Dados_concatenados_sprint4.xlsx"

# Pasta de artefatos (dentro de Sprint 4)
ARTEFATOS_DIR = BASE_DIR / "Modelo" / "Sprint4"
ARTEFATOS_DIR.mkdir(exist_ok=True, parents=True)

# Diretório de logs de previsão (fica em Sprint 4/Modelo/Sprint4/logs)
LOGS_DIR = ARTEFATOS_DIR / "logs"
LOGS_DIR.mkdir(exist_ok=True, parents=True)

# Percentual fixo de validação (não exibido em UI)
TEST_SIZE_FIXED = 0.20

# ======================================================================
# IMAGENS
# ======================================================================

IMAGES_DIR = BASE_DIR / "Imagens"

# Exibir logo na barra lateral (se existir)
logo_path = IMAGES_DIR / "logo_aguia.png"
if logo_path.exists():
    st.sidebar.image(str(logo_path), width=250)
else:
    st.sidebar.warning("Logo não encontrada em 'Imagens/logo_aguia.png'")

# ======================================================================
# DADOS
# ======================================================================
@st.cache_data
def carregar_dados_inspecoes() -> pd.DataFrame:
    return pd.read_excel(DADOS_PATH)


# ======================================================================
# HELPERS DE COLUNAS / TIPOS
# ======================================================================
def _find_venturi_col(df: pd.DataFrame) -> str | None:
    """# NEW: Detecta a coluna de dias de Venturi por nome (flexível)."""
    cols = [c for c in df.columns if "venturi" in str(c).lower()]
    if not cols:
        return None
    # Preferir nomes que contenham 'dia' ou 'dias'
    prefer = [c for c in cols if "dia" in str(c).lower()]
    return prefer[0] if prefer else cols[0]

def _cols_out(df: pd.DataFrame) -> List[str]:
    """Saídas do modelo: vazões, velocidades e tensões (inclui Veloc. Estufa % se existir)."""
    outs = [f'Vazão {i}' for i in range(1, 25)]
    outs += ['Veloc. Pistolas Rec. 1', 'Veloc. Pistolas Rec. 2',
             'Tensão 1', 'Tensão 2', 'Veloc. Cabine %']
    # NEW: incluir Estufa como saída se houver
    if 'Veloc. Estufa %' in df.columns:
        outs.append('Veloc. Estufa %')
    return [c for c in outs if c in df.columns]

def _cols_cat(df: pd.DataFrame) -> List[str]:
    return [c for c in ['Família Item', 'Cor', 'Fornecedor'] if c in df.columns]

def _definir_colunas(df: pd.DataFrame):
    """
    Define alvo (apenas para referência), numéricas (entradas) e categóricas.
    NEW: remove das numéricas quaisquer colunas que sejam de SAÍDA
    e inclui a coluna de Venturi nas numéricas se existir.
    """
    alvo = "Média Geral (µm)"
    outs = _cols_out(df)
    venturi_col = _find_venturi_col(df)

    num_cand = [
        'Veloc. Cabine %', 'Veloc. Estufa %',
        'Veloc. Pistolas Rec. 1', 'Veloc. Pistolas Rec. 2',
        'Temp. Entrada (°C)', 'Temp. Saída (°C)', 'Tempo (s)',
        'Tensão 1', 'Tensão 2', alvo
    ] + [f'Vazão {i}' for i in range(1, 25)]

    # NEW: considerar Venturi como numérico de entrada, se existir
    if venturi_col:
        num_cand.append(venturi_col)

    # Apenas as que existem
    num_cols = [c for c in num_cand if c in df.columns]
    # NEW: remover saídas das numéricas
    num_cols = [c for c in num_cols if c not in outs]

    cat_cols = _cols_cat(df)
    return alvo, num_cols, cat_cols


# ======================================================================
# FILTROS
# ======================================================================
def aplicar_filtros_familia_fornecedor(df: pd.DataFrame, titulo: str = "Filtros"):
    """Retorna df filtrado e as seleções feitas (para logging)."""
    st.sidebar.markdown(f"### {titulo}")
    dff = df.copy()

    familias = sorted(dff['Família Item'].dropna().unique()) if 'Família Item' in dff.columns else []
    fornecedores = sorted(dff['Fornecedor'].dropna().unique()) if 'Fornecedor' in dff.columns else []

    sel_fam = st.sidebar.multiselect("Família (opcional)", familias)
    sel_forn = st.sidebar.multiselect("Fornecedor/Marca (opcional)", fornecedores)

    if sel_fam and 'Família Item' in dff.columns:
        dff = dff[dff['Família Item'].isin(sel_fam)]
    if sel_forn and 'Fornecedor' in dff.columns:
        dff = dff[dff['Fornecedor'].isin(sel_forn)]

    st.sidebar.caption(f"{len(dff)} registros após filtros")
    if len(dff) == 0:
        st.warning("Nenhum registro após aplicar os filtros de Família/Fornecedor.")
    return dff, sel_fam, sel_forn


# ======================================================================
# AGRUPAMENTO
# ======================================================================
def _resolver_agrupamento(df: pd.DataFrame, escolha: str):
    familia_col = "Família Item"
    marca_col = "Fornecedor"

    if escolha == "Família Item":
        if familia_col not in df.columns:
            st.warning("Coluna 'Família Item' não encontrada.")
            return None, None
        return [familia_col], familia_col

    if escolha == "Fornecedor":
        if marca_col not in df.columns:
            st.warning("Coluna 'Fornecedor' não encontrada.")
            return None, None
        return [marca_col], marca_col

    faltantes = [c for c in [familia_col, marca_col] if c not in df.columns]
    if faltantes:
        st.warning(f"Colunas não encontradas para agrupamento combinado: {', '.join(faltantes)}.")
        return None, None
    return [familia_col, marca_col], "Grupo"

def _montar_label_grupo(df: pd.DataFrame, group_cols, label_col):
    if group_cols is None:
        return df, None
    if len(group_cols) == 1:
        return df, group_cols[0]
    lab = df[group_cols].astype(str).fillna("-").agg(" | ".join, axis=1)
    df = df.copy()
    df[label_col] = lab
    return df, label_col


# ======================================================================
# QUALIDADE (SIMPLIFICADA: 50% COMPLETUDE + 50% CONSISTÊNCIA)
# ======================================================================
def _faixas_plausiveis(df: pd.DataFrame, num_cols):
    faixas = {}
    for c in num_cols:
        x = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(x) == 0:
            faixas[c] = (np.nan, np.nan)
            continue
        if len(x) >= 20:
            lo = np.nanpercentile(x, 0.5)
            hi = np.nanpercentile(x, 99.5)
        else:
            lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
        if lo > hi:
            lo, hi = hi, lo
        faixas[c] = (lo, hi)
    return faixas

def _quality_metrics_factory_v2(num_cols, cat_cols, faixas, key_cols):
    def _metrics(g: pd.DataFrame) -> pd.Series:
        n = len(g)
        cols_exist = [c for c in key_cols if c in g.columns]
        compl = float(1 - g[cols_exist].isna().mean().mean()) if cols_exist else 0.0

        ok_fracs = []
        for c in num_cols:
            lo, hi = faixas.get(c, (np.nan, np.nan))
            x = pd.to_numeric(g[c], errors="coerce").dropna()
            if len(x) == 0 or np.isnan(lo) or np.isnan(hi):
                continue
            ok = ((x >= lo) & (x <= hi)).mean()
            ok_fracs.append(float(ok))
        cons = float(np.mean(ok_fracs)) if ok_fracs else 0.0

        score = 100 * (0.5 * compl + 0.5 * cons)
        if n < 5:
            score = min(score, 40.0)
        elif n < 10:
            score = min(score, 60.0)

        cor = "VERDE" if score >= 75 else ("AMARELO" if score >= 50 else "VERMELHO")
        return pd.Series({
            "Registros": n,
            "completude%": round(compl * 100, 1),
            "consistência%": round(cons * 100, 1),
            "Score": round(float(score), 1),
            "Cor": cor
        })
    return _metrics


# ======================================================================
# MODELOS — TREINO/PREVISÃO
# ======================================================================
_time_pat = re.compile(r'^\d{1,2}:\d{1,2}(:\d{1,2})?$')
_num_pat  = re.compile(r'-?\d+(?:\.\d+)?')

def _to_float(val):
    s = str(val).strip()
    if s == "" or s.lower() in {"nan", "none"}:
        return np.nan
    if _time_pat.match(s):
        parts = [float(x) for x in s.split(':')]
        return parts[0]*60.0 + parts[1] + (parts[2]/60.0 if len(parts) == 3 else 0.0)
    if s.endswith('%'):
        s = s[:-1]
    if ',' in s and '.' in s:
        if s.rfind(',') > s.rfind('.'):
            s = s.replace('.', '').replace(',', '.')
        else:
            s = s.replace(',', '')
    else:
        s = s.replace(',', '.')
    m = _num_pat.search(s)
    if m:
        try:
            return float(m.group())
        except:
            return np.nan
    return np.nan

def _coerce_numeric(df: pd.DataFrame, cols: List[str]) -> None:
    for c in cols:
        if c in df.columns:
            df[c] = df[c].map(_to_float)

def _get_base_models() -> Dict[str, object]:
    models = {
        'XGB': xgb.XGBRegressor(
            n_estimators=400, learning_rate=0.05,
            objective='reg:squarederror', n_jobs=-1, random_state=42
        ),
        'RF': RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42),
    }
    if LGBMRegressor is not None:
        models['LGB'] = LGBMRegressor(n_estimators=400, learning_rate=0.05, random_state=42)
    if CatBoostRegressor is not None:
        models['CAT'] = CatBoostRegressor(iterations=400, learning_rate=0.05, verbose=0, random_state=42)
    return models

def _build_preprocessor(cols_num_present: List[str], cols_cat_present: List[str]):
    return ColumnTransformer([
        ('num', RobustScaler(), cols_num_present),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cols_cat_present)
    ])

def _train_and_eval(Xtr, ytr, Xte, yte, preproc, models: Dict[str, object]):
    results = []
    trained = {}
    for name, estimator in models.items():
        ttr = TransformedTargetRegressor(
            regressor=estimator,
            transformer=PowerTransformer(method='yeo-johnson')
        )
        pipe = Pipeline([
            ('prep', preproc),
            ('reg',  MultiOutputRegressor(ttr))
        ])
        pipe.fit(Xtr, ytr)
        preds = pipe.predict(Xte)

        # Garantir que não há NaN/inf nas previsões ou no target
        preds = np.nan_to_num(preds, nan=0.0, posinf=0.0, neginf=0.0)
        yte = np.nan_to_num(yte, nan=0.0, posinf=0.0, neginf=0.0)

        mae = mean_absolute_error(yte, preds, multioutput='raw_values').mean()
        rmse = np.sqrt(mean_squared_error(yte, preds, multioutput='raw_values')).mean()
        r2 = r2_score(yte, preds, multioutput='raw_values').mean()
        results.append({'Modelo': name, 'MAE médio': mae, 'RMSE médio': rmse, 'R² médio': r2})
        trained[name] = pipe
    df_res = pd.DataFrame(results).sort_values('MAE médio')
    best_name = df_res.iloc[0]['Modelo'] if not df_res.empty else None
    best_pipe = trained.get(best_name) if best_name else None
    return df_res, trained, best_name, best_pipe

def _save_artifacts_global(df_res: pd.DataFrame, best_name: str, best_pipe: Pipeline, Xte, yte):
    out_dir = ARTEFATOS_DIR
    out_dir.mkdir(exist_ok=True, parents=True)
    df_res.to_csv(out_dir / 'resumo_modelos_GLOBAL.csv', index=False, encoding='utf-8-sig')
    if best_pipe is not None:
        joblib.dump(best_pipe, out_dir / f'modelo_GLOBAL_{best_name}.pkl')
    joblib.dump(Xte, out_dir / 'X_test_GLOBAL.pkl')
    joblib.dump(yte, out_dir / 'y_test_GLOBAL.pkl')
    return out_dir

def _save_artifacts_family(fam: str, df_res: pd.DataFrame, trained: Dict[str, Pipeline], Xte, yte):
    fam_tag = re.sub(r"[\\/:*?\"<>|]+", "_", str(fam)).strip().replace(" ", "_")[:80]
    out_dir = ARTEFATOS_DIR / "familias" / fam_tag
    out_dir.mkdir(exist_ok=True, parents=True)
    df_res.to_csv(out_dir / f'resumo_modelos_{fam_tag}.csv', index=False, encoding='utf-8-sig')
    for name, pipe in trained.items():
        joblib.dump(pipe, out_dir / f'modelo_{fam_tag}_{name}.pkl')
    joblib.dump(Xte, out_dir / f'X_test_{fam_tag}.pkl')
    joblib.dump(yte, out_dir / f'y_test_{fam_tag}.pkl')
    return out_dir


# ======================================================================
# ==== LOGS DE PREVISÃO =================================================
# ======================================================================
def _append_csv_log(row: Dict[str, object]) -> Path:
    """Anexa uma linha de log ao arquivo diário em LOGS_DIR."""
    fname = f"predicoes_{datetime.now().date().isoformat()}.csv"
    fpath = LOGS_DIR / fname
    df_row = pd.DataFrame([row])
    if fpath.exists():
        df_row.to_csv(fpath, mode="a", header=False, index=False, encoding="utf-8-sig")
    else:
        df_row.to_csv(fpath, index=False, encoding="utf-8-sig")
    return fpath


def _imputar_df(df: pd.DataFrame, cols: List[str], imputer: SimpleImputer, titulo: str = "") -> pd.DataFrame:
    cols_real = [c for c in cols if c in df.columns]
    # descartar colunas completamente nulas
    cols_validas = [c for c in cols_real if not df[c].isna().all()]

    if not cols_validas:
        if titulo:
            st.info(f"Nenhuma coluna válida para imputar em {titulo}.")
        return df

    # se alguma foi descartada, avisa
    descartadas = set(cols_real) - set(cols_validas)
    if descartadas and titulo:
        st.warning(f"Colunas descartadas da imputação ({titulo}): {', '.join(descartadas)}")

    imputado = pd.DataFrame(
        imputer.fit_transform(df[cols_validas]),
        columns=cols_validas,
        index=df.index
    )
    df[cols_validas] = imputado
    return df

# ======================================================================
# PAINEL: QUALIDADE + TREINO + PREVISÃO
# ======================================================================
def qualidade_dados_dashboard(df_in: pd.DataFrame):
    st.title("Qualidade dos Dados • Dashboard")

    df_all = df_in.copy()
    df, filtros_fam, filtros_forn = aplicar_filtros_familia_fornecedor(df_all, "Filtros de Qualidade")

    # --- Se não sobrou nada após os filtros, já para aqui ---
    if df.empty:
        st.warning("Nenhum registro encontrado após aplicar os filtros.")
        return

    escolha = st.radio(
        "Como deseja avaliar a qualidade?",
        ["Família Item", "Fornecedor", "Família + Marca"],
        horizontal=True,
        index=2
    )

    alvo, num_cols, cat_cols = _definir_colunas(df)
    if not num_cols:
        st.warning("Não foram encontradas colunas numéricas relevantes para o diagnóstico.")
        return

    group_cols, label_col = _resolver_agrupamento(df, escolha)
    if group_cols is None:
        return

    key_cols = (group_cols + [c for c in ['Cor'] if c in df.columns] + num_cols)

    faixas = _faixas_plausiveis(df, num_cols)
    metrics_fn = _quality_metrics_factory_v2(num_cols, cat_cols, faixas, key_cols)

    # --- Evitar erro quando não há dados para agrupar ---
    if df.empty:
        sem = pd.DataFrame(columns=(group_cols + ["Registros", "completude%", "consistência%", "Score", "Cor"]))
    else:
        sem = df.groupby(group_cols, dropna=False).apply(metrics_fn).reset_index()
        # remover colunas duplicadas (como 'Fornecedor' em alguns cenários)
        sem = sem.loc[:, ~sem.columns.duplicated()]

    sem = df.groupby(group_cols, dropna=False).apply(metrics_fn).reset_index()
    sem = sem.loc[:, ~sem.columns.duplicated()]

    sem, plot_label = _montar_label_grupo(sem, group_cols, label_col or "Grupo")
    if plot_label is None:
        plot_label = group_cols[0]

    total = len(sem)
    n_verde = int((sem["Cor"] == "VERDE").sum()) if "Cor" in sem.columns else 0
    n_amarelo = int((sem["Cor"] == "AMARELO").sum()) if "Cor" in sem.columns else 0
    n_vermelho = int((sem["Cor"] == "VERMELHO").sum()) if "Cor" in sem.columns else 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Grupos", total)
    c2.metric("Verdes", n_verde)
    c3.metric("Amarelas", n_amarelo)
    c4.metric("Vermelhas", n_vermelho)

    if sem.empty:
        st.info("Nenhum grupo para exibir nos gráficos.")
        return

    st.subheader("Semáforo por Grupo")
    sem = sem.sort_values("Score", ascending=False)
    cols_ordem = ([plot_label] if plot_label in sem.columns else group_cols) + [
        "Registros", "completude%", "consistência%", "Score", "Cor"
    ]
    st.dataframe(sem[cols_ordem], use_container_width=True)

    st.subheader("Distribuição de Scores por Grupo")
    fig = px.bar(
        sem, x=plot_label, y="Score", color="Cor",
        color_discrete_map={"VERDE": "#2ca02c", "AMARELO": "#ffbf00", "VERMELHO": "#d62728"},
        title="Score de Qualidade (0–100)"
    )
    fig.update_layout(xaxis_title=None, yaxis_title="Score", legend_title="Semáforo")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.header("Treinamento do Modelo")

    base_sel = st.radio(
        "Base para treino",
        ["Usar dataset com filtros aplicados", "Usar todo o dataframe"],
        horizontal=True,
        index=0
    )
    df_train_base = df if base_sel.startswith("Usar dataset") else df_all

    fam_col = "Família Item" if "Família Item" in df_train_base.columns else None
    fam_opts = ["(Todas)"]
    if fam_col:
        fam_opts += sorted(df_train_base[fam_col].dropna().astype(str).unique().tolist())
    sel_fam_train = st.selectbox("Família para treinar", fam_opts, index=0)

    min_rows_family = st.number_input("Mínimo de registros por família", 50, 10000, 200, 50)

    cat_present = _cols_cat(df_train_base)
    _, num_present, _ = _definir_colunas(df_train_base)
    out_present = _cols_out(df_train_base)

    if not out_present:
        st.warning("Não há colunas de saída suficientes para treinar.")
        return

    _coerce_numeric(df_train_base, num_present + out_present)

    X_full = df_train_base[cat_present + num_present].copy()
    y_full = df_train_base[out_present].copy()

    imp_num = SimpleImputer(strategy='median')
    imp_cat = SimpleImputer(strategy='most_frequent')

    X_full = _imputar_df(X_full, num_present, imp_num, titulo="numéricas")
    X_full = _imputar_df(X_full, cat_present, imp_cat, titulo="categóricas")
    y_full = _imputar_df(y_full, y_full.columns.tolist(), SimpleImputer(strategy="median"), titulo="saídas")

    colb1, colb2, colb3 = st.columns([1, 1, 1])
    do_global = colb1.button("Treinar Global")
    do_family = colb2.button("Treinar Família selecionada", disabled=(sel_fam_train == "(Todas)" or fam_col is None))
    do_all_fams = colb3.button("Treinar todas as famílias elegíveis", disabled=(fam_col is None))

    models = _get_base_models()

    if do_all_fams:
        if fam_col is None:
            st.info("Coluna 'Família Item' não encontrada.")
        else:
            familias = sorted(df_train_base[fam_col].dropna().astype(str).unique().tolist())
            if not familias:
                st.info("Nenhuma família encontrada.")
            else:
                progress = st.progress(0.0, text="Treinando famílias elegíveis...")
                treinadas = []
                total = len(familias)
                for i, fam in enumerate(familias, start=1):
                    progress.progress(i / total, text=f"Família: {fam} ({i}/{total})")
                    mask_f = df_train_base[fam_col].astype(str).eq(fam)
                    n_rows = int(mask_f.sum())
                    if n_rows < min_rows_family:
                        continue
                    Xf = X_full.loc[mask_f].copy()
                    yf = y_full.loc[mask_f].copy()
                    Xtr, Xte, ytr, yte = train_test_split(Xf, yf, test_size=TEST_SIZE_FIXED, random_state=42)
                    preproc = _build_preprocessor(num_present, cat_present)
                    df_res, trained, best_name, _ = _train_and_eval(Xtr, ytr, Xte, yte, preproc, models)
                    _save_artifacts_family(fam, df_res, trained, Xte, yte)
                    best_row = df_res.sort_values('MAE médio').iloc[0]
                    treinadas.append({
                        "Família": fam,
                        "n_linhas": n_rows,
                        "Melhor Modelo": best_row["Modelo"],
                        "MAE médio": best_row["MAE médio"],
                        "RMSE médio": best_row["RMSE médio"],
                        "R² médio": best_row["R² médio"],
                    })
                if treinadas:
                    df_sum = pd.DataFrame(treinadas).sort_values(["MAE médio", "Família"])
                    st.success("Treino por famílias concluído.")
                    st.dataframe(df_sum, use_container_width=True)
                    st.caption("Artefatos em Modelo/Sprint4/familias/")
                else:
                    st.info(f"Nenhuma família com pelo menos {min_rows_family} registros.")

    if do_global:
        with st.spinner("Treinando Global..."):
            Xtr, Xte, ytr, yte = train_test_split(X_full, y_full, test_size=TEST_SIZE_FIXED, random_state=42)
            preproc = _build_preprocessor(num_present, cat_present)
            df_res, trained, best_name, best_pipe = _train_and_eval(Xtr, ytr, Xte, yte, preproc, models)
            out_dir = _save_artifacts_global(df_res, best_name, best_pipe, Xte, yte)
        st.success(f"Global treinado. Melhor: {best_name}")
        st.dataframe(df_res, use_container_width=True)
        st.caption(f"Artefatos: {out_dir}")

    if do_family:
        if fam_col is None or sel_fam_train == "(Todas)":
            st.info("Selecione uma família válida.")
        else:
            mask_f = df_train_base[fam_col].astype(str).eq(sel_fam_train)
            n_rows = int(mask_f.sum())
            if n_rows < min_rows_family:
                st.warning(f"A família '{sel_fam_train}' tem apenas {n_rows} linhas (< {min_rows_family}).")
            else:
                with st.spinner(f"Treinando família '{sel_fam_train}' ({n_rows} linhas)..."):
                    Xf = X_full.loc[mask_f].copy()
                    yf = y_full.loc[mask_f].copy()
                    Xtr, Xte, ytr, yte = train_test_split(Xf, yf, test_size=TEST_SIZE_FIXED, random_state=42)
                    preproc = _build_preprocessor(num_present, cat_present)
                    df_res, trained, best_name, _ = _train_and_eval(Xtr, ytr, Xte, yte, preproc, models)
                    out_dir = _save_artifacts_family(sel_fam_train, df_res, trained, Xte, yte)
                st.success(f"Família '{sel_fam_train}' treinada.")
                st.dataframe(df_res, use_container_width=True)
                st.caption(f"Artefatos: {out_dir}")

    # ------------------------------------------------------------------
    # Predição — agora com Família, Fornecedor, Cor, Dias Venturi + Espessura
    # ------------------------------------------------------------------
    st.markdown("---")
    st.header("Predição (Família, Fornecedor, Cor, Dias Venturi + Espessura)")

    modo_modelo = st.radio("Modelo para usar:", ["GLOBAL", "FAMÍLIA"], horizontal=True)

    if modo_modelo == "FAMÍLIA":
        fams_existentes = []
        fam_dir = ARTEFATOS_DIR / "familias"
        if fam_dir.exists():
            for p in sorted(fam_dir.iterdir()):
                if p.is_dir():
                    fams_existentes.append(p.name)
        fam_escolhida = st.selectbox("Família (modelo)", fams_existentes)
        modelos_disp = []
        if fam_escolhida:
            pdir = fam_dir / fam_escolhida
            modelos_disp = sorted([str(p) for p in pdir.glob("modelo_*.pkl")])
        modelo_path = st.selectbox("Modelo da família", modelos_disp)
    else:
        modelos_globais = sorted([str(p) for p in ARTEFATOS_DIR.glob("modelo_GLOBAL_*.pkl")])
        modelo_path = st.selectbox("Modelo global", modelos_globais)
        fam_escolhida = ""  # para logging

    # --- Entradas de usuário para a predição ---
    # Opções dinâmicas filtradas (Fornecedor/Cor dependem da Família selecionada no INPUT, não no modelo)
    fam_col_name = "Família Item" if "Família Item" in df_all.columns else None
    for_col_name = "Fornecedor" if "Fornecedor" in df_all.columns else None
    cor_col_name = "Cor" if "Cor" in df_all.columns else None
    venturi_col = _find_venturi_col(df_all)

    # Família
    if fam_col_name:
        familia_opts = sorted(df_all[fam_col_name].dropna().astype(str).unique().tolist())
        familia_sel = st.selectbox("Família (entrada)", familia_opts)
        df_filt_in = df_all[df_all[fam_col_name].astype(str).eq(familia_sel)]
    else:
        familia_sel = None
        df_filt_in = df_all

    # Fornecedor (dependente da família)
    if for_col_name:
        if familia_sel is not None:
            fornecedores_opts = sorted(df_filt_in[for_col_name].dropna().astype(str).unique().tolist())
        else:
            fornecedores_opts = sorted(df_all[for_col_name].dropna().astype(str).unique().tolist())
        fornecedor_sel = st.selectbox("Fornecedor/Marca (entrada)", fornecedores_opts if fornecedores_opts else [""])
    else:
        fornecedor_sel = None

    # Cor (dependente da família)
    if cor_col_name:
        if familia_sel is not None:
            cores_opts = sorted(df_filt_in[cor_col_name].dropna().astype(str).unique().tolist())
        else:
            cores_opts = sorted(df_all[cor_col_name].dropna().astype(str).unique().tolist())
        cor_sel = st.selectbox("Cor (entrada)", cores_opts if cores_opts else ["" ])
    else:
        cor_sel = None

    # Dias Venturi
    if venturi_col and venturi_col in df_all.columns:
        venturi_med = pd.to_numeric(df_all[venturi_col], errors="coerce").dropna()
        venturi_default = float(venturi_med.median()) if len(venturi_med) else 0.0
        dias_venturi_sel = st.number_input(f"Dias de uso do Venturi — [{venturi_col}]", min_value=0.0, value=venturi_default, step=1.0)
    else:
        dias_venturi_sel = None
        if venturi_col is None:
            st.info("Coluna de Venturi não encontrada. A predição seguirá sem este parâmetro.")

    media_geral_desejada = st.number_input("Média Geral desejada (µm)", min_value=0.0, max_value=300.0, value=80.0, step=0.5)

    # Derivar Topo/Meio/Baixo por proporções observadas
    base_prop = df_all.copy()
    means = {}
    for col in ['Média Topo (µm)', 'Média Meio (µm)', 'Média Baixo (µm)', 'Média Geral (µm)']:
        if col in base_prop.columns:
            means[col] = pd.to_numeric(base_prop[col], errors="coerce").mean()
    if all(k in means and np.isfinite(means[k]) for k in ['Média Topo (µm)','Média Meio (µm)','Média Baixo (µm)','Média Geral (µm)']) and means['Média Geral (µm)'] != 0:
        p_topo = means['Média Topo (µm)'] / means['Média Geral (µm)']
        p_meio = means['Média Meio (µm)'] / means['Média Geral (µm)']
        p_baixo = means['Média Baixo (µm)'] / means['Média Geral (µm)']
    else:
        p_topo = p_meio = p_baixo = 1.0
    esp_topo = media_geral_desejada * p_topo
    esp_meio = media_geral_desejada * p_meio
    esp_baixo = media_geral_desejada * p_baixo
    st.info(f"Espessuras derivadas automaticamente: Topo={esp_topo:.1f} • Meio={esp_meio:.1f} • Baixo={esp_baixo:.1f}")

    btn_pred = st.button("Calcular previsão")

    if btn_pred:
        if not modelo_path:
            st.error("Selecione um arquivo de modelo.")
            return
        try:
            pipe: Pipeline = joblib.load(modelo_path)
        except Exception as e:
            st.error(f"Falha ao carregar o modelo: {e}")
            return

        # Recuperar X_test para espelhar o schema de features
        X_base = None
        try:
            if modo_modelo == "FAMÍLIA":
                fam_tag = Path(modelo_path).parent.name
                X_base = joblib.load(Path(modelo_path).parent / f"X_test_{fam_tag}.pkl")
            else:
                X_base = joblib.load(ARTEFATOS_DIR / "X_test_GLOBAL.pkl")
        except Exception:
            pass

        if X_base is None or not isinstance(X_base, pd.DataFrame) or X_base.empty:
            st.error("Não foi possível recuperar a base de referência (X_test). Re-treine o modelo para salvar os artefatos.")
            return

        # Linha base com medianas/modas
        x_row = pd.DataFrame(columns=X_base.columns, index=[0])
        for c in X_base.columns:
            serie = X_base[c]
            if pd.api.types.is_numeric_dtype(serie):
                x_row.at[0, c] = float(pd.to_numeric(serie, errors="coerce").median())
            else:
                try:
                    x_row.at[0, c] = serie.mode(dropna=True).iloc[0]
                except Exception:
                    x_row.at[0, c] = serie.dropna().iloc[0] if serie.dropna().size else ""

        # NEW: sobrescrever com as ENTRADAS do usuário
        # Categóricas
        if fam_col_name and fam_col_name in x_row.columns and familia_sel is not None:
            x_row[fam_col_name] = familia_sel
        if for_col_name and for_col_name in x_row.columns and fornecedor_sel is not None:
            x_row[for_col_name] = fornecedor_sel
        if cor_col_name and cor_col_name in x_row.columns and cor_sel is not None:
            x_row[cor_col_name] = cor_sel

        # Venturi
        if venturi_col and venturi_col in x_row.columns and dias_venturi_sel is not None:
            x_row[venturi_col] = float(dias_venturi_sel)

        # Espessuras (derivadas) e média geral
        for col, val in [
            ('Média Topo (µm)', esp_topo),
            ('Média Meio (µm)', esp_meio),
            ('Média Baixo (µm)', esp_baixo),
            ('Média Geral (µm)', media_geral_desejada),
        ]:
            if col in x_row.columns:
                x_row[col] = float(val)

        # Predição
        try:
            y_pred = pipe.predict(x_row)[0]
        except Exception as e:
            st.error(f"Falha na predição: {e}")
            return

        out_cols = _cols_out(df_all)
        if len(out_cols) != len(y_pred):
            try:
                if modo_modelo == "FAMÍLIA":
                    fam_tag = Path(modelo_path).parent.name
                    y_base = joblib.load(Path(modelo_path).parent / f"y_test_{fam_tag}.pkl")
                else:
                    y_base = joblib.load(ARTEFATOS_DIR / "y_test_GLOBAL.pkl")
                out_cols = list(y_base.columns)
            except Exception:
                pass

        pred_series = pd.Series(y_pred, index=out_cols, dtype="float64")

        # Ajuste: velocidades das pistolas em múltiplos de 10, limitadas a [0, 100]
        for vel_col in ['Veloc. Pistolas Rec. 1', 'Veloc. Pistolas Rec. 2']:
            if vel_col in pred_series.index:
                val = float(pred_series[vel_col])
                val = round(val / 10.0) * 10.0
                val = min(max(val, 0.0), 100.0)
                pred_series[vel_col] = val

        df_pred = pred_series.reset_index()
        df_pred.columns = ["Saída", "Valor prev"]

        st.subheader("Resultados da Previsão")
        st.dataframe(df_pred, use_container_width=True)

        # ----------------------------
        # LOGGING DA PREVISÃO (CSV)
        # ----------------------------
        try:
            log_common = {
                "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                "modo_modelo": modo_modelo,
                "modelo_path": str(modelo_path),
                "familia_modelo": fam_escolhida if modo_modelo == "FAMÍLIA" else "",
                "media_geral_desejada": float(media_geral_desejada),
                "esp_topo": float(esp_topo),
                "esp_meio": float(esp_meio),
                "esp_baixo": float(esp_baixo),
                "entrada_familia": familia_sel or "",
                "entrada_fornecedor": fornecedor_sel or "",
                "entrada_cor": cor_sel or "",
                "entrada_venturi_col": venturi_col or "",
                "entrada_dias_venturi": float(dias_venturi_sel) if dias_venturi_sel is not None else "",
                "filtro_familia[]": "|".join(map(str, filtros_fam)) if filtros_fam else "",
                "filtro_fornecedor[]": "|".join(map(str, filtros_forn)) if filtros_forn else "",
            }

            # Entradas usadas (x_row) e Saídas previstas
            in_payload = {f"in_{k}": (None if pd.isna(x_row.loc[0, k]) else x_row.loc[0, k]) for k in x_row.columns}
            out_payload = {f"out_{k}": float(v) for k, v in pred_series.to_dict().items()}

            log_row = {**log_common, **in_payload, **out_payload}
            log_file = _append_csv_log(log_row)
            st.caption(f"Log salvo em: {log_file}")
        except Exception as e:
            st.warning(f"Não foi possível salvar o log de previsão: {e}")


# ======================================================================
# MAIN
# ======================================================================
def main():
    df = carregar_dados_inspecoes()
    try:
        st.sidebar.image("../../Imagens/logo_aguia.png", use_container_width=True)
    except Exception:
        pass
    qualidade_dados_dashboard(df)

if __name__ == "__main__":
    main()
