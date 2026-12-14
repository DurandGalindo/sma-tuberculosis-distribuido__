#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Constructor del dashboard estatico interactivo (Agente 6).
Genera un HTML autocontenido (SVG + JS puro, sin dependencias externas)
con los resultados reales del pipeline del Sistema Multiagente de TB.

Direccion de diseno: "consola de vigilancia epidemiologica".
  Paleta : papel #F7F6F2 / tinta #13211F / teal #0E6E6E / teal hondo #0A4F4F
           ambar alerta #B45309 / coral critico #B91C1C / musgo #6B7A78
  Tipos  : Space Grotesk (display) + Inter (cuerpo) + JetBrains Mono (datos)
  Firma  : franja de flujo de los 6 agentes pasando datos en cadena.
"""

import json
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Helpers de formato
# ---------------------------------------------------------------------------
def fmt(n, dec=0):
    try:
        if dec == 0:
            return f"{n:,.0f}"
        return f"{n:,.{dec}f}"
    except Exception:
        return str(n)


def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


# ---------------------------------------------------------------------------
# Graficos SVG (calculados con datos reales)
# ---------------------------------------------------------------------------
def svg_barras_r2(metricas, mejor):
    """Barras horizontales de R2 por modelo."""
    W, rowh, pad = 520, 54, 14
    H = pad * 2 + rowh * len(metricas)
    maxv = 1.0
    rows = []
    y = pad
    for m in metricas:
        r2 = max(0, m["R2"])
        bw = (r2 / maxv) * (W - 230)
        es_mejor = m["Modelo"] == mejor
        fill = "var(--teal)" if es_mejor else "var(--moss-200)"
        txtfill = "var(--teal-deep)" if es_mejor else "var(--ink)"
        star = " &#9733;" if es_mejor else ""
        rows.append(f'''
        <g transform="translate(0,{y})">
          <text x="0" y="20" class="lbl" fill="{txtfill}">{esc(m["Modelo"])}{star}</text>
          <text x="0" y="38" class="sub">{esc(m["Tipo"])}</text>
          <rect x="200" y="6" width="{W-230}" height="26" rx="4" fill="var(--hair)"/>
          <rect x="200" y="6" width="{bw:.1f}" height="26" rx="4" fill="{fill}"/>
          <text x="{200+bw+8:.1f}" y="24" class="val">{m["R2"]:.3f}</text>
        </g>''')
        y += rowh
    return f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="R2 por modelo">{"".join(rows)}</svg>'


def svg_barras_rmse(metricas, mejor):
    """Barras de RMSE (menor es mejor)."""
    W, rowh, pad = 520, 54, 14
    H = pad * 2 + rowh * len(metricas)
    maxv = max(m["RMSE"] for m in metricas) or 1
    rows, y = [], pad
    for m in metricas:
        bw = (m["RMSE"] / maxv) * (W - 230)
        es_mejor = m["Modelo"] == mejor
        fill = "var(--teal)" if es_mejor else "var(--moss-200)"
        rows.append(f'''
        <g transform="translate(0,{y})">
          <text x="0" y="20" class="lbl">{esc(m["Modelo"])}</text>
          <text x="0" y="38" class="sub">RMSE en casos</text>
          <rect x="200" y="6" width="{W-230}" height="26" rx="4" fill="var(--hair)"/>
          <rect x="200" y="6" width="{bw:.1f}" height="26" rx="4" fill="{fill}"/>
          <text x="{200+bw+8:.1f}" y="24" class="val">{fmt(m["RMSE"])}</text>
        </g>''')
        y += rowh
    return f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="RMSE por modelo">{"".join(rows)}</svg>'


def svg_importancia(imp_df, topn=8):
    """Barras horizontales de importancia de variables (SHAP)."""
    t = imp_df.head(topn).copy()
    W, rowh, pad = 520, 38, 12
    H = pad * 2 + rowh * len(t)
    maxv = t["importancia_norm"].max() or 1
    rows, y = [], pad
    for _, r in t.iterrows():
        frac = r["importancia_norm"] / maxv
        bw = frac * (W - 210)
        rows.append(f'''
        <g transform="translate(0,{y})">
          <text x="0" y="18" class="lbl mono">{esc(r["variable"])}</text>
          <rect x="160" y="4" width="{W-210}" height="18" rx="3" fill="var(--hair)"/>
          <rect x="160" y="4" width="{bw:.1f}" height="18" rx="3" fill="var(--amber)"/>
          <text x="{160+bw+8:.1f}" y="17" class="val">{r["importancia_norm"]*100:.1f}%</text>
        </g>''')
        y += rowh
    return f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Importancia de variables">{"".join(rows)}</svg>'


def svg_serie_temporal(serie):
    """Linea de notificaciones agregadas por anio."""
    anios = serie.index.values.astype(int)
    vals = serie.values.astype(float)
    W, H, padL, padB, padT, padR = 560, 240, 56, 34, 18, 16
    xmin, xmax = anios.min(), anios.max()
    ymax = vals.max() * 1.05
    def X(a): return padL + (a - xmin) / (xmax - xmin) * (W - padL - padR)
    def Y(v): return H - padB - v / ymax * (H - padB - padT)
    pts = " ".join(f"{X(a):.1f},{Y(v):.1f}" for a, v in zip(anios, vals))
    area = f"{padL},{H-padB} " + pts + f" {X(xmax):.1f},{H-padB}"
    # ticks
    yt = []
    for i in range(5):
        v = ymax * i / 4
        yy = Y(v)
        yt.append(f'<line x1="{padL}" y1="{yy:.1f}" x2="{W-padR}" y2="{yy:.1f}" class="grid"/>'
                  f'<text x="{padL-8}" y="{yy+4:.1f}" class="axis" text-anchor="end">{fmt(v/1e6,1)}M</text>')
    xt = []
    for a in range(int(np.ceil(xmin/5)*5), xmax+1, 5):
        xt.append(f'<text x="{X(a):.1f}" y="{H-padB+18}" class="axis" text-anchor="middle">{a}</text>')
    dots = " ".join(f'<circle cx="{X(a):.1f}" cy="{Y(v):.1f}" r="2.4" fill="var(--teal-deep)"/>'
                    for a, v in zip(anios, vals))
    return f'''<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Serie temporal">
      {"".join(yt)}{"".join(xt)}
      <polygon points="{area}" fill="var(--teal-wash)"/>
      <polyline points="{pts}" fill="none" stroke="var(--teal-deep)" stroke-width="2.4"/>
      {dots}
    </svg>'''


def svg_espacial(espacial, topn=8):
    """Barras de carga estimada por pais (top-N en test)."""
    t = espacial.head(topn).copy()
    W, rowh, pad = 560, 32, 12
    H = pad * 2 + rowh * len(t)
    maxv = t["casos_estimados"].max() or 1
    rows, y = [], pad
    for _, r in t.iterrows():
        bw = (r["casos_estimados"] / maxv) * (W - 250)
        rows.append(f'''
        <g transform="translate(0,{y})">
          <text x="0" y="16" class="lbl">{esc(r["Entity"])}</text>
          <rect x="200" y="3" width="{W-250}" height="16" rx="3" fill="var(--hair)"/>
          <rect x="200" y="3" width="{bw:.1f}" height="16" rx="3" fill="var(--teal)"/>
          <text x="{200+bw+8:.1f}" y="15" class="val">{fmt(r["casos_estimados"])}</text>
        </g>''')
        y += rowh
    return f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Carga por pais">{"".join(rows)}</svg>'


# ---------------------------------------------------------------------------
# Tabla de predicciones (HTML)
# ---------------------------------------------------------------------------
def tabla_predicciones(pred_df, n=40):
    t = pred_df.head(n)
    filas = []
    for _, r in t.iterrows():
        nivel = r["nivel_alerta"]
        filas.append(
            f'<tr data-nivel="{nivel}">'
            f'<td>{esc(r["Entity"])}</td>'
            f'<td class="mono">{int(r["Year"])}</td>'
            f'<td class="mono num">{fmt(r["c_newinc_real"])}</td>'
            f'<td class="mono num">{fmt(r["c_newinc_estimado"])}</td>'
            f'<td class="mono num">{fmt(r["error_absoluto"])}</td>'
            f'<td><span class="pill p-{nivel}">{nivel}</span></td>'
            f'</tr>'
        )
    return "".join(filas)


# ---------------------------------------------------------------------------
# Construccion del HTML completo
# ---------------------------------------------------------------------------
def construir_html(ctx, ruta_salida):
    meta = ctx["meta"]
    metricas = ctx["metricas"]
    mejor = ctx["mejor_modelo"]
    imp = ctx["importancia"]
    pred = ctx["predicciones"]
    serie = ctx["serie_temporal"]
    espacial = ctx["espacial"]

    mrow = next(m for m in metricas if m["Modelo"] == mejor)
    metodo_xai = imp["metodo"].iloc[0] if "metodo" in imp.columns else "SHAP"

    # KPIs
    kpi_r2 = f'{mrow["R2"]:.3f}'
    kpi_rmse = fmt(mrow["RMSE"])
    kpi_mae = fmt(mrow["MAE"])
    kpi_cv = f'{mrow["CV_R2_KFold5"]:.3f}'

    # Tarjetas de modelos
    cards = ""
    for m in metricas:
        es = m["Modelo"] == mejor
        cards += f'''
        <article class="mcard {'best' if es else ''}">
          {"<span class='ribbon'>RECOMENDADO</span>" if es else ""}
          <h4>{esc(m["Modelo"])}</h4>
          <p class="tipo">{esc(m["Tipo"])}</p>
          <dl>
            <div><dt>R&sup2;</dt><dd class="mono">{m["R2"]:.3f}</dd></div>
            <div><dt>CV-R&sup2;</dt><dd class="mono">{m["CV_R2_KFold5"]:.3f}</dd></div>
            <div><dt>RMSE</dt><dd class="mono">{fmt(m["RMSE"])}</dd></div>
            <div><dt>MAE</dt><dd class="mono">{fmt(m["MAE"])}</dd></div>
          </dl>
        </article>'''

    # Filtros de nivel
    niveles = ["TODOS", "CRITICO", "ALTO", "MEDIO", "BAJO"]
    botones = "".join(
        f'<button class="fbtn {"on" if n=="TODOS" else ""}" data-f="{n}">{n}</button>'
        for n in niveles)

    predictores = ", ".join(ctx["predictores"][:8]) + ("…" if len(ctx["predictores"]) > 8 else "")

    html = f'''<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>SMA Tuberculosis · Consola de vigilancia · WHO 2019</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@400;450;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root{{
  --paper:#F7F6F2; --panel:#FFFFFF; --ink:#13211F; --ink-soft:#34403E;
  --teal:#0E6E6E; --teal-deep:#0A4F4F; --teal-wash:#0e6e6e1a;
  --amber:#B45309; --coral:#B91C1C; --moss:#6B7A78; --moss-200:#A9B7B3;
  --hair:#E4E2DA; --hair-strong:#D2CFC4;
}}
*{{box-sizing:border-box}}
html{{scroll-behavior:smooth}}
body{{
  margin:0; background:var(--paper); color:var(--ink);
  font-family:'Inter',system-ui,sans-serif; font-size:15px; line-height:1.55;
  -webkit-font-smoothing:antialiased;
}}
.mono{{font-family:'JetBrains Mono',monospace}}
.wrap{{max-width:1100px;margin:0 auto;padding:0 28px}}

/* ---------- top bar ---------- */
.masthead{{border-bottom:1.5px solid var(--ink);background:var(--paper)}}
.masthead .wrap{{display:flex;align-items:baseline;justify-content:space-between;
  padding:14px 28px;gap:16px;flex-wrap:wrap}}
.brand{{font-family:'Space Grotesk','Inter',sans-serif;font-weight:700;letter-spacing:-.02em;font-size:15px}}
.brand b{{color:var(--teal-deep)}}
.masthead .meta{{font-family:'JetBrains Mono';font-size:11.5px;color:var(--moss);
  text-transform:uppercase;letter-spacing:.08em}}

/* ---------- hero ---------- */
.hero{{padding:46px 0 30px;border-bottom:1px solid var(--hair-strong)}}
.eyebrow{{font-family:'JetBrains Mono';font-size:12px;letter-spacing:.18em;
  text-transform:uppercase;color:var(--teal-deep);margin:0 0 14px}}
.hero h1{{font-family:'Space Grotesk','Inter',sans-serif;font-weight:700;letter-spacing:-.025em;
  font-size:clamp(30px,5vw,52px);line-height:1.04;margin:0 0 18px;max-width:18ch}}
.hero p.lede{{font-size:17px;color:var(--ink-soft);max-width:62ch;margin:0 0 26px}}
.hero .source{{font-family:'JetBrains Mono';font-size:12px;color:var(--moss);
  display:flex;gap:22px;flex-wrap:wrap;border-top:1px solid var(--hair);
  padding-top:16px;margin-top:4px}}
.hero .source b{{color:var(--ink)}}

/* ---------- agent flow strip (signature) ---------- */
.flow{{background:var(--ink);color:var(--paper);padding:22px 0}}
.flow .wrap{{display:flex;align-items:stretch;gap:0;overflow-x:auto}}
.node{{flex:1;min-width:118px;padding:4px 14px;position:relative}}
.node:not(:last-child)::after{{content:"";position:absolute;right:-1px;top:50%;
  width:14px;height:14px;border-top:1.5px solid var(--moss-200);
  border-right:1.5px solid var(--moss-200);transform:translateY(-50%) rotate(45deg)}}
.node .n{{font-family:'JetBrains Mono';font-size:11px;color:var(--moss-200);
  letter-spacing:.1em}}
.node .t{{font-family:'Space Grotesk','Inter',sans-serif;font-weight:600;font-size:13.5px;
  margin-top:4px;line-height:1.25}}
.node .d{{font-size:11.5px;color:#B7C4C0;margin-top:3px;line-height:1.3}}
.node.core{{background:#0d2b29;border-radius:6px}}

/* ---------- sections ---------- */
section{{padding:48px 0;border-bottom:1px solid var(--hair-strong)}}
.shead{{display:flex;align-items:baseline;gap:14px;margin-bottom:8px}}
.shead .num{{font-family:'JetBrains Mono';font-size:13px;color:var(--teal-deep);
  font-weight:600}}
.shead h2{{font-family:'Space Grotesk','Inter',sans-serif;font-weight:600;letter-spacing:-.02em;
  font-size:25px;margin:0}}
.snote{{color:var(--moss);font-size:14px;max-width:64ch;margin:0 0 26px}}

/* ---------- KPI row ---------- */
.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:30px}}
.kpi{{background:var(--panel);border:1px solid var(--hair-strong);border-radius:10px;
  padding:18px 18px 16px}}
.kpi .k{{font-family:'JetBrains Mono';font-size:11px;letter-spacing:.1em;
  text-transform:uppercase;color:var(--moss)}}
.kpi .v{{font-family:'Space Grotesk','Inter',sans-serif;font-weight:700;font-size:30px;
  color:var(--teal-deep);margin-top:6px;letter-spacing:-.02em}}
.kpi .s{{font-size:12px;color:var(--moss);margin-top:2px}}

/* ---------- model cards ---------- */
.models{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}}
.mcard{{background:var(--panel);border:1px solid var(--hair-strong);border-radius:12px;
  padding:20px;position:relative}}
.mcard.best{{border-color:var(--teal);box-shadow:0 0 0 1px var(--teal),
  0 10px 30px -16px var(--teal-deep)}}
.mcard h4{{font-family:'Space Grotesk','Inter',sans-serif;font-weight:600;font-size:17px;margin:0 0 2px}}
.mcard .tipo{{font-family:'JetBrains Mono';font-size:11.5px;color:var(--moss);
  margin:0 0 16px;text-transform:uppercase;letter-spacing:.06em}}
.mcard dl{{display:grid;grid-template-columns:1fr 1fr;gap:12px 10px;margin:0}}
.mcard dt{{font-size:11px;color:var(--moss);text-transform:uppercase;letter-spacing:.05em}}
.mcard dd{{margin:2px 0 0;font-size:19px;font-weight:600;color:var(--ink)}}
.ribbon{{position:absolute;top:14px;right:14px;background:var(--teal);color:#fff;
  font-family:'JetBrains Mono';font-size:9.5px;letter-spacing:.12em;
  padding:4px 8px;border-radius:4px;font-weight:600}}

/* ---------- chart grid ---------- */
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:30px;align-items:start}}
.card{{background:var(--panel);border:1px solid var(--hair-strong);border-radius:12px;
  padding:22px}}
.card h3{{font-family:'Space Grotesk','Inter',sans-serif;font-weight:600;font-size:16px;margin:0 0 4px}}
.card .ch-note{{font-size:12.5px;color:var(--moss);margin:0 0 16px}}
.chart{{width:100%;height:auto;overflow:visible}}
.chart .lbl{{font-family:'Inter';font-size:13px;font-weight:500;fill:var(--ink)}}
.chart .lbl.mono{{font-family:'JetBrains Mono';font-size:12px}}
.chart .sub{{font-family:'JetBrains Mono';font-size:10.5px;fill:var(--moss)}}
.chart .val{{font-family:'JetBrains Mono';font-size:12px;font-weight:600;fill:var(--ink)}}
.chart .axis{{font-family:'JetBrains Mono';font-size:10px;fill:var(--moss)}}
.chart .grid{{stroke:var(--hair);stroke-width:1}}

/* ---------- predictions table ---------- */
.filters{{display:flex;gap:8px;margin-bottom:14px;flex-wrap:wrap}}
.fbtn{{font-family:'JetBrains Mono';font-size:11.5px;letter-spacing:.04em;
  border:1px solid var(--hair-strong);background:var(--panel);color:var(--ink-soft);
  padding:6px 12px;border-radius:20px;cursor:pointer;transition:.15s}}
.fbtn:hover{{border-color:var(--teal)}}
.fbtn.on{{background:var(--ink);color:var(--paper);border-color:var(--ink)}}
.tablewrap{{background:var(--panel);border:1px solid var(--hair-strong);
  border-radius:12px;overflow:hidden}}
table{{width:100%;border-collapse:collapse;font-size:13.5px}}
thead th{{text-align:left;font-family:'JetBrains Mono';font-size:10.5px;
  letter-spacing:.08em;text-transform:uppercase;color:var(--moss);
  padding:13px 16px;border-bottom:1.5px solid var(--ink);background:var(--paper)}}
tbody td{{padding:11px 16px;border-bottom:1px solid var(--hair)}}
tbody tr:hover{{background:#0e6e6e0a}}
td.num{{text-align:right}}
.pill{{font-family:'JetBrains Mono';font-size:10px;font-weight:600;
  padding:3px 9px;border-radius:20px;letter-spacing:.05em}}
.p-CRITICO{{background:#fde7e7;color:var(--coral)}}
.p-ALTO{{background:#fdeede;color:var(--amber)}}
.p-MEDIO{{background:#e9f1ea;color:#2f6b46}}
.p-BAJO{{background:#eef0f0;color:var(--moss)}}

/* ---------- xai banner ---------- */
.xai{{display:grid;grid-template-columns:1.2fr 1fr;gap:30px;align-items:start}}
.xai .blurb{{background:var(--ink);color:var(--paper);border-radius:12px;padding:24px}}
.xai .blurb h3{{font-family:'Space Grotesk','Inter',sans-serif;font-size:18px;margin:0 0 10px;color:#fff}}
.xai .blurb p{{font-size:13.5px;color:#C3CFCB;margin:0 0 12px}}
.xai .blurb code{{font-family:'JetBrains Mono';font-size:12px;background:#0d2b29;
  padding:2px 7px;border-radius:5px;color:#7fded0}}

/* ---------- footer ---------- */
footer{{padding:40px 0 60px;color:var(--moss);font-size:12.5px}}
footer .wrap{{display:flex;justify-content:space-between;gap:20px;flex-wrap:wrap}}
.note{{background:#fdeede;border:1px solid #f0d4b0;border-radius:10px;padding:16px 18px;
  font-size:13px;color:#6b4317;margin-top:24px}}

@media(max-width:880px){{
  .kpis{{grid-template-columns:1fr 1fr}}
  .models,.grid2,.xai{{grid-template-columns:1fr}}
}}
@media(prefers-reduced-motion:no-preference){{
  .node{{animation:fade .5s ease both}}
  .node:nth-child(2){{animation-delay:.06s}}.node:nth-child(3){{animation-delay:.12s}}
  .node:nth-child(4){{animation-delay:.18s}}.node:nth-child(5){{animation-delay:.24s}}
  .node:nth-child(6){{animation-delay:.30s}}
  @keyframes fade{{from{{opacity:0;transform:translateY(6px)}}to{{opacity:1}}}}
}}
</style>
</head>
<body>

<header class="masthead">
  <div class="wrap">
    <div class="brand">SMA&middot;TB <b>/ Consola de vigilancia epidemiologica</b></div>
    <div class="meta">UNMSM &middot; FISI &middot; Grupo 6 &middot; WHO 2019</div>
  </div>
</header>

<div class="hero">
  <div class="wrap">
    <p class="eyebrow">Sistema multiagente &middot; Machine Learning de regresion</p>
    <h1>Estimacion cuantitativa de casos nuevos de tuberculosis</h1>
    <p class="lede">Seis agentes especializados recolectan, depuran, modelan, deciden,
    explican y visualizan las notificaciones historicas de TB de la OMS para estimar la
    variable <b>c_newinc</b> &mdash; el total de casos nuevos, recaidas y casos con
    historial de tratamiento previo desconocido.</p>
    <div class="source">
      <span><b>Dataset</b> Global Tuberculosis Report &middot; WHO 2019</span>
      <span><b>Entidades</b> {meta['n_paises']} paises</span>
      <span><b>Periodo</b> {meta['anio_min']}&ndash;{meta['anio_max']}</span>
      <span><b>Registros</b> {fmt(meta['filas_orig'])}</span>
      <span><b>Particion</b> {fmt(ctx['n_train'])} train / {fmt(ctx['n_test'])} test</span>
    </div>
  </div>
</div>

<!-- FIRMA: franja de flujo de agentes -->
<div class="flow">
  <div class="wrap">
    <div class="node"><div class="n">01</div><div class="t">Recoleccion</div><div class="d">Carga e integra WHO 2019</div></div>
    <div class="node"><div class="n">02</div><div class="t">Preprocesamiento</div><div class="d">Limpieza, anti-fuga, 80/20</div></div>
    <div class="node core"><div class="n">3a&middot;3b&middot;3c</div><div class="t">Nucleo multiagente</div><div class="d">Regresion + espacial + temporal</div></div>
    <div class="node"><div class="n">04</div><div class="t">Inferencia</div><div class="d">Selecciona y decide alertas</div></div>
    <div class="node"><div class="n">05</div><div class="t">XAI / SHAP</div><div class="d">Explica las variables</div></div>
    <div class="node"><div class="n">06</div><div class="t">Dashboard</div><div class="d">Este reporte interactivo</div></div>
  </div>
</div>

<!-- RESULTADOS -->
<section id="resultados">
  <div class="wrap">
    <div class="shead"><span class="num">01</span><h2>Modelo recomendado e indicadores</h2></div>
    <p class="snote">El Agente 4 selecciona <b>{esc(mejor)}</b> por presentar el menor RMSE
    sobre el conjunto de prueba (20% no visto), con validacion cruzada K=5 sobre el
    entrenamiento.</p>
    <div class="kpis">
      <div class="kpi"><div class="k">R&sup2; prueba</div><div class="v">{kpi_r2}</div><div class="s">varianza explicada</div></div>
      <div class="kpi"><div class="k">CV-R&sup2; K=5</div><div class="v">{kpi_cv}</div><div class="s">validacion cruzada</div></div>
      <div class="kpi"><div class="k">RMSE</div><div class="v mono">{kpi_rmse}</div><div class="s">casos &middot; menor es mejor</div></div>
      <div class="kpi"><div class="k">MAE</div><div class="v mono">{kpi_mae}</div><div class="s">error absoluto medio</div></div>
    </div>
    <div class="models">{cards}</div>
  </div>
</section>

<!-- COMPARATIVA -->
<section id="comparativa">
  <div class="wrap">
    <div class="shead"><span class="num">02</span><h2>Comparativa de modelos</h2></div>
    <p class="snote">Tres modelos con distinto grado de interpretabilidad: Ridge como
    linea base de caja blanca; Extra Trees y AdaBoost como ensambles de caja negra.</p>
    <div class="grid2">
      <div class="card">
        <h3>Coeficiente de determinacion R&sup2;</h3>
        <p class="ch-note">Proporcion de varianza de c_newinc explicada (mayor es mejor).</p>
        {svg_barras_r2(metricas, mejor)}
      </div>
      <div class="card">
        <h3>Error cuadratico medio RMSE</h3>
        <p class="ch-note">En unidades de casos (menor es mejor).</p>
        {svg_barras_rmse(metricas, mejor)}
      </div>
    </div>
  </div>
</section>

<!-- ESPACIAL + TEMPORAL -->
<section id="agentes">
  <div class="wrap">
    <div class="shead"><span class="num">03</span><h2>Monitoreo espacial y propagacion temporal</h2></div>
    <p class="snote">Salidas de los agentes 3b (agregacion territorial de la carga estimada)
    y 3c (tendencia agregada de notificaciones a lo largo del tiempo).</p>
    <div class="grid2">
      <div class="card">
        <h3>Carga estimada por pais &middot; Agente 3b</h3>
        <p class="ch-note">Suma de casos estimados en el conjunto de prueba (top 8).</p>
        {svg_espacial(espacial)}
      </div>
      <div class="card">
        <h3>Notificaciones por anio &middot; Agente 3c</h3>
        <p class="ch-note">Total mundial de c_newinc agregado por anio.</p>
        {svg_serie_temporal(serie)}
      </div>
    </div>
  </div>
</section>

<!-- XAI -->
<section id="xai">
  <div class="wrap">
    <div class="shead"><span class="num">04</span><h2>Explicabilidad XAI</h2></div>
    <p class="snote">El Agente 5 traduce las predicciones del modelo de caja negra en
    contribuciones por variable, abriendo la caja para la sustentacion academica.</p>
    <div class="xai">
      <div class="card">
        <h3>Importancia de variables</h3>
        <p class="ch-note">Metodo: {esc(metodo_xai)} &middot; archivo importancia_variables.csv</p>
        {svg_importancia(imp)}
      </div>
      <div class="blurb">
        <h3>De caja negra a decision explicable</h3>
        <p>Los ensambles como <b>{esc(mejor)}</b> predicen con alta precision pero no
        revelan directamente por que. SHAP asigna a cada variable su contribucion
        marginal a la estimacion de <code>c_newinc</code>.</p>
        <p>Esto permite responder en la defensa: que variable pesa mas, en que direccion
        y si es coherente con el conocimiento epidemiologico de la TB.</p>
        <p style="margin:0;color:#7fded0;font-family:'JetBrains Mono';font-size:12px">
        Predictores usados: {esc(predictores)}</p>
      </div>
    </div>
  </div>
</section>

<!-- PREDICCIONES -->
<section id="predicciones">
  <div class="wrap">
    <div class="shead"><span class="num">05</span><h2>Predicciones y niveles de alerta</h2></div>
    <p class="snote">Salida del Agente 4 (predicciones_test.csv). Cada registro recibe un
    nivel de alerta cuantitativo segun la magnitud estimada. Filtra por nivel:</p>
    <div class="filters">{botones}</div>
    <div class="tablewrap">
      <table id="ptab">
        <thead><tr>
          <th>Pais</th><th>Anio</th><th>Real</th><th>Estimado</th>
          <th>Error abs.</th><th>Alerta</th>
        </tr></thead>
        <tbody>{tabla_predicciones(pred)}</tbody>
      </table>
    </div>
    <div class="note"><b>Alcance academico.</b> Sistema estrictamente academico y
    experimental. No reemplaza el criterio medico ni constituye una herramienta sanitaria
    oficial; la georreferenciacion es una representacion analitica con fines ilustrativos.</div>
  </div>
</section>

<footer>
  <div class="wrap">
    <span>Sistema Multiagente para la prediccion cuantitativa de tuberculosis &middot;
    Ridge / Extra Trees / AdaBoost + SHAP</span>
    <span class="mono">UNMSM &middot; FISI &middot; Grupo 6 &middot; WHO 2019</span>
  </div>
</footer>

<script>
// Filtro de la tabla por nivel de alerta
const botones = document.querySelectorAll('.fbtn');
const filas = document.querySelectorAll('#ptab tbody tr');
botones.forEach(b => b.addEventListener('click', () => {{
  botones.forEach(x => x.classList.remove('on'));
  b.classList.add('on');
  const f = b.dataset.f;
  filas.forEach(tr => {{
    tr.style.display = (f === 'TODOS' || tr.dataset.nivel === f) ? '' : 'none';
  }});
}}));
</script>
</body>
</html>'''

    with open(ruta_salida, "w", encoding="utf-8") as fh:
        fh.write(html)
    return ruta_salida
