import os, json, sqlite3, joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fitur import FITUR
BASE = os.path.dirname(os.path.abspath(__file__)); DB = os.path.join(BASE, 'peternakan_bojonegoro.db')
model = joblib.load(os.path.join(BASE, 'model_mlp.joblib'))
app = FastAPI(title='API Peta Peternakan Rakyat Bojonegoro', version='1.0',
              description='Sumber: BPS, Sensus Pertanian 2023 Tahap II (UTP Peternakan), keadaan 1 Mei 2023. Data read-only.')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['GET', 'POST'], allow_headers=['*'])

def tabel(sql, params=()):
    with sqlite3.connect(DB) as c: return json.loads(pd.read_sql(sql, c, params=params).to_json(orient='records'))

class Masukan(BaseModel):
    sapi_per_rt: float = Field(ge=0, le=20); kambing_per_rt: float = Field(ge=0, le=20)
    domba_per_rt: float = Field(ge=0, le=20); ayam_kampung_per_rt: float = Field(ge=0, le=100)
    broiler_per_rt: float = Field(ge=0, le=1000); pct_diversifikasi: float = Field(ge=0, le=100)
    pct_penyuluhan: float = Field(ge=0, le=100)

@app.get('/health')
def health(): return {'status': 'ok'}

@app.get('/kecamatan')
def kecamatan(): return tabel('SELECT * FROM hasil_klaster ORDER BY kode_kecamatan')

@app.get('/kecamatan/{kode}')
def satu(kode: int):
    r = tabel('SELECT * FROM hasil_klaster WHERE kode_kecamatan = ?', (kode,))
    if not r: raise HTTPException(404, 'kode kecamatan tidak ditemukan')
    return r[0]

@app.get('/klaster')
def klaster():
    with sqlite3.connect(DB) as c: d = pd.read_sql('SELECT * FROM hasil_klaster', c)
    out = []
    for g, x in d.groupby('klaster'):
        out.append({'klaster': int(g), 'jumlah': int(len(x)), 'kecamatan': sorted(x.nama_kecamatan),
                    'median': {k: round(float(v), 2) for k, v in x[FITUR + ['rt_peternakan']].median().items()}})
    return out

@app.get('/evaluasi')
def evaluasi(): return tabel('SELECT * FROM evaluasi_klaster')

@app.get('/model')
def info(): return json.load(open(os.path.join(BASE, 'model_info.json')))

@app.post('/prediksi')
def prediksi(m: Masukan):
    X = pd.DataFrame([m.model_dump()])[FITUR]; p = model.predict_proba(X)[0]
    return {'klaster': int(model.classes_[p.argmax()]), 'probabilitas': {int(k): round(float(v), 3) for k, v in zip(model.classes_, p)},
            'catatan': 'Demonstrasi: model meniru pembagian Ward pada 28 kecamatan, bukan alat prediksi untuk kebijakan.'}
