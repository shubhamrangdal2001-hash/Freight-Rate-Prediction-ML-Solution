# 📐 Feature Engineering Formulas & Specifications

This document outlines all feature engineering formulas, mathematical definitions, temporal extractions, and categorical transformations implemented in `src/preprocess.py` for the Freight Rate Prediction Solution.

---

## 🌐 1. Geospatial & Distance Features

### 1.1 Vectorized Haversine Distance (`haversine_dist`)
Computes the great-circle (straight-line) distance in miles between pickup GPS coordinates $(\text{pickup\_lat}, \text{pickup\_lon})$ and delivery GPS coordinates $(\text{delivery\_lat}, \text{delivery\_lon})$.

$$\text{R} = 3958.8 \text{ miles (Earth radius)}$$

$$\Delta \phi = \text{radians}(\text{delivery\_lat}) - \text{radians}(\text{pickup\_lat})$$

$$\Delta \lambda = \text{radians}(\text{delivery\_lon}) - \text{radians}(\text{pickup\_lon})$$

$$a = \sin^2\left(\frac{\Delta \phi}{2}\right) + \cos(\text{radians}(\text{pickup\_lat})) \cdot \cos(\text{radians}(\text{delivery\_lat})) \cdot \sin^2\left(\frac{\Delta \lambda}{2}\right)$$

$$\text{haversine\_dist} = 2 \cdot R \cdot \arcsin\left(\sqrt{a}\right)$$

---

### 1.2 Detour Factor (`detour_factor`)
Measures the ratio of actual reported driving road distance to straight-line distance. Higher values indicate indirect routes, mountain detours, or urban routing complexities. Clamped between $[0.9, 3.0]$ to eliminate extreme coordinate noise.

$$\text{detour\_factor} = \text{clip}\left( \frac{\text{distance}}{\text{haversine\_dist} + 10^{-6}}, \, 0.9, \, 3.0 \right)$$

---

## ⚖️ 2. Density & Non-Linear Distance Proxies

### 2.1 Distance per Weight (`dist_per_weight`)
Represents the ratio of trip distance to shipment weight (in pounds), acting as a rate density proxy (distance payload ratio).

$$\text{dist\_per_weight} = \frac{\text{distance}}{\text{weight} + 10^{-6}}$$

---

### 2.2 Distance Squared (`dist_sq`)
Captures the quadratic non-linear relationship between distance and freight rates (e.g., rate per mile decreasing non-linearly over longer haul lengths).

$$\text{dist\_sq} = \text{distance}^2$$

---

## 📅 3. Temporal & Calendar Features

Extracted directly from the posting date column (`date`):

| Feature Name | Formula / Logic | Range / Values |
| :--- | :--- | :--- |
| `day_of_week` | `date.dt.dayofweek` | $0$ (Mon) to $6$ (Sun) |
| `day_of_year` | `date.dt.dayofyear` | $1$ to $366$ |
| `month` | `date.dt.month` | $1$ to $12$ |
| `week_of_year` | `date.dt.isocalendar().week` | $1$ to $53$ |
| `quarter` | `date.dt.quarter` | $1$ to $4$ |
| `year` | `date.dt.year` | $2023, 2024, 2025$ |
| `is_weekend` | $\mathbb{I}(\text{day\_of\_week} \ge 5)$ | $1$ if Sat/Sun, else $0$ |

---

## 🚚 4. Categorical Encoding (Equipment Types)

Trailer equipment categories (`equipment`) are dummy-encoded using One-Hot Encoding into binary flags ($1.0$ or $0.0$):

$$\text{equipment\_Dry Van} = \mathbb{I}(\text{equipment} = \text{'Dry Van'})$$

$$\text{equipment\_Reefer} = \mathbb{I}(\text{equipment} = \text{'Reefer'})$$

$$\text{equipment\_Flatbed} = \mathbb{I}(\text{equipment} = \text{'Flatbed'})$$

$$\dots \text{ (and other categories present in the dataset)}$$

---

## 🧹 5. Imputation & Data Quality Formulas

1. **Non-Positive Weight Filtering:**
   Rows with $\text{weight} \le 0$ are filtered out during cleaning:
   $$\text{Keep row if } \text{weight} > 0$$

2. **Market Signal Interpolation:**
   Missing values in $\text{market\_index}$ and $\text{quote\_signal}$ are imputed using linear temporal interpolation bounded by forward/backward fill:
   $$\hat{x}_t = \text{Interpolate}_{\text{linear}}(x_{t-1}, x_{t+1})$$
