# -*- coding: utf-8 -*-
"""
Mesa de ayuda escolar inteligente: ML + aprendizaje profundo + CNN
Requisitos: numpy, pandas, scikit-learn, matplotlib  (pip install numpy pandas scikit-learn matplotlib)
Ejecución: python mesa_ayuda_ia.py
"""
import json, heapq, random
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report, mean_absolute_error, r2_score)

SEED = 42
rng = np.random.default_rng(SEED); random.seed(SEED)
RES = {}
FIG = "figs/"

# ------------------------------------------------------------------
# 1. DATASET SINTÉTICO DE TICKETS (simulación del inicio de cuatrimestre)
# ------------------------------------------------------------------
CATS = {
 "horario":     ["no encuentro mi horario de clases", "tengo una duda con mi horario del cuatrimestre",
                 "me aparece cruce de horario en una materia", "mi horario no coincide con mi inscripción",
                 "quiero confirmar el salón de mi clase"],
 "constancia":  ["necesito descargar mi constancia de estudios", "no me deja descargar la constancia",
                 "mi constancia sale en blanco al abrirla", "quiero saber cómo tramitar mi constancia",
                 "el pdf de mi constancia no abre"],
 "correo":      ["mi correo institucional está bloqueado", "olvidé la contraseña de mi correo institucional",
                 "no puedo iniciar sesión en mi correo", "mi cuenta de correo dice usuario suspendido",
                 "no recibo códigos de verificación en mi correo"],
 "portal":      ["no puedo entrar al portal de alumnos", "el portal marca error de usuario o contraseña",
                 "la plataforma de clases no carga", "me saca de la plataforma al iniciar sesión",
                 "el portal se queda en pantalla blanca"],
 "laboratorio": ["no puedo acceder al laboratorio de cómputo", "mi credencial no abre el laboratorio",
                 "la computadora del laboratorio no enciende", "no me deja iniciar sesión en el equipo del laboratorio",
                 "el equipo del laboratorio no reconoce mi usuario"],
}
URG_PHR = {
 "alta":  ["tengo examen en una hora", "hoy cierra la entrega en la plataforma", "tengo evaluación hoy mismo",
           "es urgente porque presento ahora", "no puedo hacer mi práctica de hoy", "me quedo sin acceso a mi examen"],
 "media": ["mañana tengo clase y lo necesito", "lo necesito esta semana", "tengo una tarea para pasado mañana",
           "me gustaría resolverlo pronto"],
 "baja":  ["solo es una duda", "cuando tengan oportunidad", "no tengo prisa", "es solo para tener la información",
           "puedo esperar"],
}
P_URG = {  # P(urgencia | categoría)
 "horario":     [0.05, 0.25, 0.70], "constancia": [0.03, 0.22, 0.75],
 "correo":      [0.30, 0.40, 0.30], "portal":     [0.55, 0.30, 0.15],
 "laboratorio": [0.60, 0.30, 0.10],
}
URG = ["alta", "media", "baja"]
BASE_MIN = {"horario": 4, "constancia": 5, "correo": 8, "portal": 9, "laboratorio": 11}
URG_MIN = {"alta": 3, "media": 1, "baja": 0}
FILL = ["hola", "buenas tardes", "disculpen", "por favor", "gracias", "buen día", ""]

GENERICOS = ["no me deja entrar", "tengo un problema con mi cuenta", "no funciona", "me sale un error",
             "no puedo ingresar", "necesito ayuda con mi acceso"]

def typo(t):
    out = []
    for w in t.split():
        if len(w) > 4 and random.random() < 0.08:
            i = random.randrange(1, len(w) - 1); w = w[:i] + w[i+1:]      # letra omitida
        out.append(w)
    return " ".join(out)

def make_ticket():
    c = random.choice(list(CATS))
    u = rng.choice(URG, p=P_URG[c])
    base_txt = random.choice(GENERICOS) if rng.random() < 0.25 else random.choice(CATS[c])   # 25% mensajes ambiguos
    parts = [random.choice(FILL), base_txt]
    if rng.random() < 0.85:                      # 15% de tickets sin pista de urgencia
        parts.append(random.choice(URG_PHR[u]))
    random.shuffle(parts[1:])
    text = typo(", ".join(p for p in parts if p))
    minutes = max(1.5, BASE_MIN[c] + URG_MIN[u] + rng.normal(0, 1.8))
    if rng.random() < 0.08:                      # 8% de ruido en la etiqueta de urgencia
        u = random.choice(URG)
    if rng.random() < 0.04:                      # 4% de tickets mal categorizados por el humano
        c = random.choice(list(CATS))
    return text, c, u, round(float(minutes), 1)

N = 3000
df = pd.DataFrame([make_ticket() for _ in range(N)], columns=["texto", "categoria", "urgencia", "minutos"])
df.to_csv("tickets_sinteticos.csv", index=False, encoding="utf-8")
RES["n_tickets"] = N
RES["dist_categoria"] = df.categoria.value_counts().to_dict()
RES["dist_urgencia"] = df.urgencia.value_counts().to_dict()

tr, te = train_test_split(df, test_size=0.25, random_state=SEED, stratify=df.categoria)
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
Xtr, Xte = vec.fit_transform(tr.texto), vec.transform(te.texto)

def plot_cm(cm, labels, title, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right"); ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black")
    ax.set_xlabel("Predicción"); ax.set_ylabel("Real"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)

# ------------------------------------------------------------------
# 2. APRENDIZAJE AUTOMÁTICO: tipo de reporte + tiempo estimado
# ------------------------------------------------------------------
cats = list(CATS)
lr = LogisticRegression(max_iter=2000).fit(Xtr, tr.categoria)
rf = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(Xtr, tr.categoria)
for name, m in [("reg_logistica", lr), ("random_forest", rf)]:
    p = m.predict(Xte)
    RES[f"cat_{name}"] = {"accuracy": accuracy_score(te.categoria, p),
                          "f1_macro": f1_score(te.categoria, p, average="macro")}
p_cat = lr.predict(Xte)
RES["cat_report"] = classification_report(te.categoria, p_cat, output_dict=True)
plot_cm(confusion_matrix(te.categoria, p_cat, labels=cats), cats,
        "Tipo de reporte (Regresión logística)", FIG + "cm_categoria.png")

# tiempo estimado: texto + categoría predicha implícita en TF-IDF
rg = Ridge(alpha=0.5).fit(Xtr, tr.minutos)
pm = rg.predict(Xte)
base = np.full(len(te), tr.minutos.mean())
RES["tiempo"] = {"MAE_modelo": mean_absolute_error(te.minutos, pm), "MAE_base_media": mean_absolute_error(te.minutos, base),
                 "R2": r2_score(te.minutos, pm)}

# ------------------------------------------------------------------
# 3. APRENDIZAJE PROFUNDO: red densa (2 capas ocultas) para urgencia
# ------------------------------------------------------------------
ytr, yte = tr.urgencia, te.urgencia
lr_u = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
mlp = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", early_stopping=True,
                    validation_fraction=0.15, n_iter_no_change=8, max_iter=200, random_state=SEED).fit(Xtr, ytr)
p_lr, p_mlp = lr_u.predict(Xte), mlp.predict(Xte)
RES["urg_logistica"] = {"accuracy": accuracy_score(yte, p_lr), "f1_macro": f1_score(yte, p_lr, average="macro")}
RES["urg_mlp"] = {"accuracy": accuracy_score(yte, p_mlp), "f1_macro": f1_score(yte, p_mlp, average="macro"),
                  "epocas": int(mlp.n_iter_)}
RES["urg_mlp_report"] = classification_report(yte, p_mlp, output_dict=True)
plot_cm(confusion_matrix(yte, p_mlp, labels=URG), URG, "Urgencia (red densa MLP)", FIG + "cm_urgencia.png")
fig, ax = plt.subplots(figsize=(5.4, 3.6))
ax.plot(mlp.loss_curve_, label="Pérdida de entrenamiento"); ax.plot(np.array(mlp.validation_scores_)*0+np.nan)
ax2 = ax.twinx(); ax2.plot(mlp.validation_scores_, color="tab:orange", label="Exactitud de validación")
ax.set_xlabel("Época"); ax.set_ylabel("Pérdida"); ax2.set_ylabel("Exactitud validación")
ax.set_title("Entrenamiento de la red densa"); fig.tight_layout(); fig.savefig(FIG + "mlp_curva.png", dpi=160); plt.close(fig)

# ------------------------------------------------------------------
# 4. CNN (implementada desde cero con NumPy) sobre imágenes adjuntas simuladas
# ------------------------------------------------------------------
IMG = 26
CLASES_IMG = ["captura_error", "credencial", "falla_equipo"]

def make_img_base(c):
    return make_img(c, nested=True)

def make_img(c, nested=False):
    im = rng.normal(rng.uniform(0.1, 0.35), 0.08, (IMG, IMG))
    dx, dy = rng.integers(-3, 4, 2)
    if c == 0:   # captura de error: barra superior clara + bloque central + líneas de texto
        im[2+dy:6+dy, 2+dx:IMG-2+dx] += 0.8
        im[10+dy:15+dy, 6+dx:IMG-6+dx] += 0.5
        for r in (18, 21): im[r+dy, 4+dx:IMG-8+dx] += 0.6
    elif c == 1: # credencial: tarjeta con cuadro de foto y renglones
        im[5+dy:21+dy, 3+dx:23+dx] += 0.35
        im[8+dy:15+dy, 5+dx:10+dx] += 0.65
        for r in (9, 12, 15): im[r+dy, 12+dx:21+dx] += 0.55
    else:        # falla de equipo: pantalla oscura con franjas horizontales y diagonales
        for r in range(2, IMG-2, 5): im[r+dy:r+dy+1, :] += 0.7
        for k in range(IMG): im[(k+dy) % IMG, (k+dx) % IMG] += 0.6
    k = 0 if nested else rng.integers(0, 3)                      # distractor: manchas aleatorias comunes a todas las clases
    for _ in range(k):
        r, q = rng.integers(0, IMG-5, 2); im[r:r+4, q:q+4] += rng.uniform(0.3, 0.7)
    if (not nested) and rng.random() < 0.15: c2 = rng.integers(0, 3); im += 0.35*make_img_base(c2)   # imagen ambigua
    return np.clip(im * rng.uniform(0.7, 1.1) + rng.normal(0, 0.18, im.shape), 0, 1)

def make_set(n):
    y = rng.integers(0, 3, n)
    return np.stack([make_img(c) for c in y])[:, None], y

Xi_tr, yi_tr = make_set(900); Xi_te, yi_te = make_set(300)

def windows(x, k): return np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(2, 3))
def conv_f(x, w, b):
    return np.einsum("nchwij,fcij->nfhw", windows(x, w.shape[2]), w, optimize=True) + b[None, :, None, None]
def conv_b(x, w, dout):
    k = w.shape[2]; Ho, Wo = dout.shape[2:]
    dw = np.einsum("nchwij,nfhw->fcij", windows(x, k), dout, optimize=True)
    dx = np.zeros_like(x)
    for i in range(k):
        for j in range(k):
            dx[:, :, i:i+Ho, j:j+Wo] += np.einsum("nfhw,fc->nchw", dout, w[:, :, i, j], optimize=True)
    return dx, dw, dout.sum((0, 2, 3))
def pool_f(x):
    n, c, h, w = x.shape
    r = x.reshape(n, c, h//2, 2, w//2, 2); out = r.max((3, 5))
    mask = (r == out[:, :, :, None, :, None]); return out, mask
def pool_b(dout, mask):
    n, c, h, w = dout.shape
    d = mask * dout[:, :, :, None, :, None]
    d = d / np.maximum(mask.sum((3, 5), keepdims=True), 1)
    return d.reshape(n, c, h*2, w*2)

class CNN:
    def __init__(s):
        s.p = {"w1": rng.normal(0, np.sqrt(2/9), (8, 1, 3, 3)), "b1": np.zeros(8),
               "w2": rng.normal(0, np.sqrt(2/72), (16, 8, 3, 3)), "b2": np.zeros(16),
               "w3": rng.normal(0, np.sqrt(2/400), (400, 3)), "b3": np.zeros(3)}
        s.m = {k: np.zeros_like(v) for k, v in s.p.items()}; s.v = {k: np.zeros_like(v) for k, v in s.p.items()}; s.t = 0
    def forward(s, x):
        p = s.p; z1 = conv_f(x, p["w1"], p["b1"]); a1 = np.maximum(z1, 0); q1, m1 = pool_f(a1)
        z2 = conv_f(q1, p["w2"], p["b2"]); a2 = np.maximum(z2, 0); q2, m2 = pool_f(a2)
        f = q2.reshape(len(x), -1); lg = f @ p["w3"] + p["b3"]
        e = np.exp(lg - lg.max(1, keepdims=True)); pr = e / e.sum(1, keepdims=True)
        s.c = (x, z1, m1, q1, z2, m2, q2, f); return pr
    def backward(s, pr, y):
        x, z1, m1, q1, z2, m2, q2, f = s.c; p = s.p; n = len(y)
        d = pr.copy(); d[np.arange(n), y] -= 1; d /= n
        g = {"w3": f.T @ d, "b3": d.sum(0)}
        dq2 = (d @ p["w3"].T).reshape(q2.shape)
        da2 = pool_b(dq2, m2) * (z2 > 0)
        dq1, g["w2"], g["b2"] = conv_b(q1, p["w2"], da2)
        da1 = pool_b(dq1, m1) * (z1 > 0)
        _, g["w1"], g["b1"] = conv_b(x, p["w1"], da1); return g
    def step(s, g, lr=3e-3, b1=0.9, b2=0.999):
        s.t += 1
        for k in s.p:
            s.m[k] = b1*s.m[k] + (1-b1)*g[k]; s.v[k] = b2*s.v[k] + (1-b2)*g[k]**2
            s.p[k] -= lr * (s.m[k]/(1-b1**s.t)) / (np.sqrt(s.v[k]/(1-b2**s.t)) + 1e-8)

cnn = CNN(); hist = {"loss": [], "acc_tr": [], "acc_te": []}
EPOCAS, BS = 15, 32
for ep in range(EPOCAS):
    idx = rng.permutation(len(yi_tr)); ls = []
    for i in range(0, len(idx), BS):
        b = idx[i:i+BS]; pr = cnn.forward(Xi_tr[b])
        ls.append(-np.log(pr[np.arange(len(b)), yi_tr[b]] + 1e-9).mean())
        cnn.step(cnn.backward(pr, yi_tr[b]))
    hist["loss"].append(float(np.mean(ls)))
    hist["acc_tr"].append(float((cnn.forward(Xi_tr).argmax(1) == yi_tr).mean()))
    hist["acc_te"].append(float((cnn.forward(Xi_te).argmax(1) == yi_te).mean()))
    print(f"CNN época {ep+1:2d}  pérdida={hist['loss'][-1]:.4f}  acc_ent={hist['acc_tr'][-1]:.3f}  acc_prueba={hist['acc_te'][-1]:.3f}")
pi = cnn.forward(Xi_te).argmax(1)
RES["cnn"] = {"accuracy_prueba": float((pi == yi_te).mean()), "accuracy_entrenamiento": hist["acc_tr"][-1],
              "epocas": EPOCAS, "parametros": int(sum(v.size for v in cnn.p.values())), "hist": hist}
# línea base: red densa sobre píxeles planos
mlp_px = MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=SEED).fit(Xi_tr.reshape(len(yi_tr), -1), yi_tr)
RES["cnn"]["acc_mlp_pixeles"] = float(mlp_px.score(Xi_te.reshape(len(yi_te), -1), yi_te))
plot_cm(confusion_matrix(yi_te, pi), CLASES_IMG, "Imágenes adjuntas (CNN)", FIG + "cm_cnn.png")
fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.4))
ax[0].plot(hist["loss"]); ax[0].set_title("Pérdida (CNN)"); ax[0].set_xlabel("Época")
ax[1].plot(hist["acc_tr"], label="Entrenamiento"); ax[1].plot(hist["acc_te"], label="Prueba")
ax[1].set_title("Exactitud (CNN)"); ax[1].set_xlabel("Época"); ax[1].legend()
fig.tight_layout(); fig.savefig(FIG + "cnn_curvas.png", dpi=160); plt.close(fig)
fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.4))
for c in range(3):
    ax[c].imshow(Xi_te[np.where(yi_te == c)[0][0], 0], cmap="gray"); ax[c].set_title(CLASES_IMG[c], fontsize=9); ax[c].axis("off")
fig.tight_layout(); fig.savefig(FIG + "cnn_ejemplos.png", dpi=160); plt.close(fig)

# ------------------------------------------------------------------
# 5. SIMULACIÓN: orden fijo (FIFO) vs. cola con prioridad por IA
# ------------------------------------------------------------------
te = te.reset_index(drop=True)
te["urg_pred"] = p_mlp; te["min_pred"] = pm
RANK = {"alta": 0, "media": 1, "baja": 2}

def simular(muestra, modo, servidores=3):
    llegadas = np.sort(muestra["llegada"].values); orden = np.argsort(muestra["llegada"].values)
    m = muestra.iloc[orden].reset_index(drop=True)
    libre = [0.0]*servidores; cola = []; esperas = np.zeros(len(m)); i = 0; t = 0.0; atendidos = 0
    while atendidos < len(m):
        while i < len(m) and m.llegada[i] <= t:
            clave = (i,) if modo == "fifo" else (RANK[m.urg_pred[i]], m.min_pred[i], i)
            heapq.heappush(cola, clave + (i,)); i += 1
        s = int(np.argmin(libre))
        if libre[s] > t or not cola:
            prox = [libre[s]] if cola else []
            if i < len(m): prox.append(m.llegada[i])
            t = max(t, min(prox)) if prox else t; 
            if libre[s] > t: t = libre[s]
            continue
        j = heapq.heappop(cola)[-1]
        esperas[j] = t - m.llegada[j]; libre[s] = t + m.minutos[j]; atendidos += 1
    m["espera"] = esperas; return m

res = {"fifo": [], "ia": []}
for rep in range(300):
    n = rng.integers(36, 46)
    ms = te.sample(n, random_state=int(rng.integers(1e9))).copy()
    ms["llegada"] = rng.uniform(0, 90, n)
    for modo, k in (("fifo", "fifo"), ("ia", "ia")):
        r = simular(ms, k)
        a = r[r.urgencia == "alta"]
        res[modo].append({"espera_alta": a.espera.mean() if len(a) else np.nan, "espera_media": r.espera.mean(),
                          "espera_baja": r[r.urgencia == "baja"].espera.mean(), "p90_alta": a.espera.quantile(.9) if len(a) else np.nan,
                          "alta_antes10": (a.espera <= 10).mean() if len(a) else np.nan})
SIM = {k: pd.DataFrame(v).mean().round(2).to_dict() for k, v in res.items()}
RES["simulacion"] = SIM
fig, ax = plt.subplots(figsize=(6, 3.6)); x = np.arange(3); w = 0.35
ks = ["espera_alta", "espera_media", "espera_baja"]
ax.bar(x-w/2, [SIM["fifo"][k] for k in ks], w, label="Orden fijo (FIFO)")
ax.bar(x+w/2, [SIM["ia"][k] for k in ks], w, label="Prioridad con IA")
ax.set_xticks(x); ax.set_xticklabels(["Urgentes", "Todos", "Baja urgencia"]); ax.set_ylabel("Espera promedio (min)")
ax.set_title("Simulación: 300 repeticiones, 3 ventanillas"); ax.legend(); fig.tight_layout(); fig.savefig(FIG + "simulacion.png", dpi=160); plt.close(fig)

# distribución del dataset
fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.2))
df.categoria.value_counts().plot.bar(ax=ax[0], color="#4472c4"); ax[0].set_title("Tickets por categoría"); ax[0].set_xlabel("")
df.urgencia.value_counts().reindex(URG).plot.bar(ax=ax[1], color=["#c0392b", "#e6a117", "#2e8b57"]); ax[1].set_title("Tickets por urgencia"); ax[1].set_xlabel("")
fig.tight_layout(); fig.savefig(FIG + "dataset.png", dpi=160); plt.close(fig)

def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (np.floating, float)): return float(o)
    if isinstance(o, (np.integer,)): return int(o)
    return o
json.dump(clean(RES), open("resultados.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: clean(v) for k, v in RES.items() if k not in ("cat_report", "urg_mlp_report", "cnn")}, ensure_ascii=False, indent=1))
print("CNN:", {k: v for k, v in clean(RES["cnn"]).items() if k != "hist"})