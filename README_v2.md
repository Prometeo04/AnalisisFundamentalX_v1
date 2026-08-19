# AnalisisFundamentalX

Screener fundamental automatizado del sector Tecnología del S&P 500, construido sobre la librería [`finratios`](https://github.com/Prometeo04/finratios). Corre cada dos lunes vía GitHub Actions y entrega el reporte a Telegram.

## Metodología

- **Universo:** empresas del S&P 500 clasificadas bajo el sector GICS 45 (Information Technology).
- **Buckets:** los 3 Industry Groups oficiales — Software & Services (4510), Technology Hardware & Equipment (4520), Semiconductors & Semiconductor Equipment (4530).
- **Ratios:** ~30 ratios fundamentales por bucket, agrupados en 7 dimensiones (Calidad, Valor, Crecimiento, Solvencia, Eficiencia del Capital, Asignación del Capital, Momentum).
- **Normalización:** winsorización 5-95 y z-score por bucket (los ratios de software no son comparables con los de hardware sin normalizar).
- **Composite:** media ponderada por horizonte (corto, medio, largo) con tilts ±5pp por bucket.
- **Output:** 12 rankings (4 scopes × 3 horizontes) por corrida.

## Referencias académicas para los pesos

- Momentum decay: Jegadeesh & Titman (1993), Dimensional Fund Advisors updates.
- Quality en horizonte largo: Novy-Marx (2013), Fama-French quality factor.
- Marco multi-factor: MSCI FaCS, Ilmanen "Expected Returns" (2011).

## Estructura del pipeline

```
universe_v1.py   → data/universe/sp500_it_YYYY-MM-DD.csv
fetch_v1.py      → data/interim/ratios_YYYY-MM-DD.parquet
normalize_v1.py  → data/interim/normalized_YYYY-MM-DD.parquet
dimensions_v1.py → data/interim/dimensions_YYYY-MM-DD.parquet
rankings_v1.py   → data/snapshots/rankings_YYYY-MM-DD.parquet + 12 slices
report_v3.py     → data/reports/YYYY-MM-DD/*.png + telegram_message.txt
send_v1.py       → delivery to Telegram
```

## Ejecución local

```bash
# Setup
pip install -r requirements_v3.txt
pip install git+https://github.com/Prometeo04/finratios.git
cp .env.example .env
# Edit .env with real API keys

# Run one step at a time (recommended for development)
python universe_v1.py
python fetch_v1.py
# ... etc

# Or run the whole pipeline
python run_pipeline.py --force
```

## Ejecución automatizada

GitHub Actions corre cada lunes a las 13:00 UTC (7am Villahermosa/CDMX). El script `run_pipeline.py` decide si ejecutar según la paridad de la semana ISO (solo semanas pares → aprox. cada 2 semanas). Botón `Run workflow` en la pestaña Actions permite disparo manual con `--force`.

## Roadmap

- [x] Sector 45 — Information Technology
- [ ] Sector 40 — Financials (bancos, aseguradoras, capital markets)
- [ ] Sector 35 — Health Care
- [ ] Sector 10 — Energy (requiere ratios específicos: netback, F&D cost)
- [ ] Sectores restantes (15, 20, 25, 30, 50, 55, 60)
- [ ] Bot interactivo (queries por comando)
- [ ] Módulo ML — Transformer para pesos aprendidos

## Licencia

MIT
