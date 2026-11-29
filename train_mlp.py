"""Latih MLP kecil untuk memprediksi klaster Ward dari 7 rasio. DEMONSTRASI saja (lihat catatan di README)."""
import json, sqlite3, joblib, numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from fitur import FITUR, log_kolom
c = sqlite3.connect('peternakan_bojonegoro.db')
d = pd.read_sql('SELECT * FROM hasil_klaster', c); X, y = d[FITUR], d.klaster
def pipa(m): return Pipeline([('log', FunctionTransformer(log_kolom)), ('sc', StandardScaler()), ('m', m)])
mlp = lambda: MLPClassifier((8,), alpha=0.1, max_iter=3000, random_state=0)
hasil = {'n': int(len(d)), 'baseline_mayoritas': round(float(y.value_counts(normalize=True).max()), 3)}
for nama, m in [('mlp', mlp()), ('logreg', LogisticRegression(max_iter=1000))]:
    p = cross_val_predict(pipa(m), X, y, cv=LeaveOneOut()); hasil[f'akurasi_loo_{nama}'] = round(float((p == y).mean()), 3)
model = pipa(mlp()).fit(X, y); joblib.dump(model, 'model_mlp.joblib')
json.dump(hasil, open('model_info.json', 'w'), indent=1); print(hasil)
ev = pd.read_csv('evaluasi_klaster.csv'); ev['ukuran_klaster_ward'] = ev.ukuran_klaster_ward.astype(str)
ev.to_sql('evaluasi_klaster', c, if_exists='replace', index=False); c.commit()
