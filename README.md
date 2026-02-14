

# 🌍 Globális Melegedés Modell (GWM)

Statisztikai alapú globális hőmérsékleti anomália elemző és előrejelző eszköz.

A program:

- Letölti a történelmi globális hőmérsékleti adatokat

- Számolja a melegedési sebességet és gyorsulást

- Statikus és interaktív grafikonokat készít

- Többféle statisztikai előrejelzési modellt támogat

- Bootstrap bizonytalansági sávot számol

- Modelleket hasonlít össze

> ⚠️ Fontos: Ez **statisztikai extrapoláció**, nem fizikai klímamodell (nem CMIP6, nem sugárzási kényszer alapú modell).

---

# 📦 Telepítés

## 1️⃣ Repository klónozása

```bash
git clone https://github.com/felhasznalonev/gwm.git
cd gwm
```

## 2️⃣ Virtuális környezet létrehozása (ajánlott)

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3️⃣ Függőségek telepítése

```bash
pip install -r requirements.txt
```

Ha nincs `requirements.txt`:

```bash
pip install numpy pandas matplotlib plotly requests scipy scikit-learn statsmodels
```

---

# 🚀 Alap használat

## Elemzés előrejelzés nélkül

```bash
python3 gwm.py
```

Létrejön a `gw_data/` mappa:

```
gw_data/
 ├── historical.json
 ├── projections.json
 ├── consequences_regional.json
 ├── gwm_static.png
 └── gwm_interactive.html
```

Interaktív grafikon megnyitása:

```bash
xdg-open gw_data/gwm_interactive.html
```

---

# 🔮 Előrejelzés

Előrejelzés bekapcsolása:

```bash
python3 gwm.py --forecast
```

Alapértelmezett modell: `poly`

---

# 📊 Elérhető modellek

| Modell | Leírás                                          |
| ------ | ----------------------------------------------- |
| linear | Súlyozott lineáris regresszió                   |
| poly   | Polinom + Ridge regularizáció (alapértelmezett) |
| recent | Lineáris trend a modern korszakból              |
| spline | Simított spline + drift extrapoláció            |
| lowess | LOWESS simítás + drift                          |

---

# 🎯 Ajánlott futtatások (GISTEMP adatokhoz)

## 🥇 Kiegyensúlyozott, stabil (ajánlott)

```bash
python3 gwm.py --forecast --model spline --plot-forecast
```

Előnyei:

- sima görbe

- stabil extrapoláció

- nem túl agresszív

---

## 🥈 Modern korszak trendje (1970 után)

```bash
python3 gwm.py --forecast --model recent --cutoff-recent 1970 --plot-forecast
```

Feltételezés:

> A jelenlegi antropogén melegedési rezsim folytatódik.

---

## 🥉 Konzervatív polinom

```bash
python3 gwm.py \
  --forecast \
  --model poly \
  --poly-degree 2 \
  --ridge-alpha 1.2 \
  --tau-years 25 \
  --plot-forecast
```

---

## 🔥 Erősebb gyorsulás (kevésbé konzervatív)

```bash
python3 gwm.py \
  --forecast \
  --model poly \
  --poly-degree 3 \
  --ridge-alpha 0.3 \
  --tau-years 15 \
  --plot-forecast
```

⚠️ Ez magasabb 2100-as értéket adhat.

---

# 📊 Modellek összehasonlítása

```bash
python3 gwm.py --forecast --compare --plot-forecast
```

Kimenet:

```
gw_data/models_comparison.json
gw_data/best_model_forecast.png
```

---

# 🔬 Bizonytalansági sáv (Bootstrap)

Több bootstrap mintával:

```bash
python3 gwm.py --forecast --model poly --bootstrap 800 --plot-forecast
```

Alap:

- 400 bootstrap minta

- 5–95% percentilis CI

---

# ⚙️ Paraméterek magyarázata

## Polinom modell

| Paraméter       | Jelentés                            |
| --------------- | ----------------------------------- |
| `--poly-degree` | Polinom fokszám (2 vagy 3 ajánlott) |
| `--ridge-alpha` | Regularizáció erőssége              |
| `--tau-years`   | Recency súlyozás mértéke            |

Kis `tau` → legutóbbi évek dominálnak  
Nagy `tau` → hosszú távú átlag dominál

---

## Recent modell

```bash
--cutoff-recent 1980
```

Meghatározza, honnan számítjuk a modern korszakot.

---

## Konkrét értékek kiolvasása (2050 / 2100)

```bash
python3 - <<'PY'
import json
d=json.load(open("gw_data/forecast_poly.json"))
f={r["year"]:r for r in d["forecasts"]}
print("2050:", f[2050]["pred_temp_anom_pi"])
print("2100:", f[2100]["pred_temp_anom_pi"])
PY
```

---

# 📚 Adatforrások

Automatikus próbálkozási sorrend:

1. NASA GISTEMP

2. HadCRUT5

3. Berkeley Earth

4. Beépített példaadat

---

# ⚠️ Fontos szakmai megjegyzések

Ez az eszköz:

✔ Statisztikai trendeket vizsgál  
✔ Extrapolációt készít  
✔ Modellérzékenységet mutat

Nem:

❌ Fizikai klímamodell  
❌ Nem használ közvetlen CO₂ forcing számítást  
❌ Nem IPCC forgatókönyv

---

# 🧠 Értelmezési tanács

Ha:

- `poly` ~1.4°C 2100-ra → konzervatív extrapoláció

- `recent` ~2.5–3°C → jelenlegi trend folytatása

- `spline` köztes → kiegyensúlyozott statisztikai megoldás

---

# 🧪 Haladó használat

### Paraméterérzékenység vizsgálat

```bash
for tau in 15 20 25 30; do
  python3 gwm.py --forecast --model poly --tau-years $tau
done
```

### Fokszám összehasonlítás

```bash
python3 gwm.py --forecast --model poly --poly-degree 2
python3 gwm.py --forecast --model poly --poly-degree 3
```

---

# 🖥 Rendszerkövetelmény

- Python 3.9+

- Internetkapcsolat adatletöltéshez

- ~100MB RAM

---

# 📌 Jövőbeli fejlesztési ötletek

- Energia-mérleg modell (EBM)

- CO₂ forcing alapú modell

- SSP-szerű forgatókönyvek

- Strukturális töréspont detektálás

- Bayes-i bizonytalansági modell

- ARIMA / állapottér modell

---

# 🤝 Közreműködés

Pull requesteket szívesen fogadok.

Ötletek:

- CLI baseline paraméter

- Automatikus paraméterhangolás

- CMIP6 adatok integrálása

- Streamlit webes dashboard

---

# 📎 Ajánlott workflow

```bash
python3 gwm.py
python3 gwm.py --forecast --model spline --plot-forecast
python3 gwm.py --forecast --compare --plot-forecast
```


