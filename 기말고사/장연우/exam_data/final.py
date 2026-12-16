import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# ── 0. 열기 + 원본 먼저 ──────────────────────────────
DATA_DIR = Path(r"C:\Users\user\gitcode\imageprocessing_2026\기말고사\장연우\exam_data")
npz_path = DATA_DIR / "202425021.npz"
print("파일 있음?", npz_path.exists())
data = np.load(npz_path)
print("키 목록:", data.files)
X_train, y_train = data["X_train"], data["y_train"]
X_test,  y_test  = data["X_test"],  data["y_test"]
print("X_train[0] 원본 8x8:\n", X_train[0])
print("y_train[0] =", y_train[0])
print("y_train 앞 30개:", y_train[:30])

Xtr = X_train.astype(float); Xte = X_test.astype(float)

def show(X, idx, y, title):
    idx = list(idx)[:20]
    n = max(len(idx), 1)
    fig, ax = plt.subplots(1, n, figsize=(1.2*n, 1.8))
    for a, i in zip(np.atleast_1d(ax), idx):
        a.imshow(X[i], cmap="gray_r", vmin=0, vmax=16)
        a.set_title(f"#{i} y={y[i]}", fontsize=7); a.axis("off")
    fig.suptitle(title); plt.show()

def show_pixels(img, title):
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(img, cmap="gray", vmin=0, vmax=16)
    for r in range(8):
        for c in range(8):
            v = int(img[r, c])
            ax.text(c, r, v, ha="center", va="center", fontsize=9,
                    color="white" if v < 8 else "black")
    ax.set_xticks(range(8)); ax.set_yticks(range(8))
    ax.set_title(title); plt.show()
    print(title); print(img)

# ════ 문제 1: 데이터 감사 ════
# ── ① 형식: 타입과 값 범위 ───────────────────────────
print("dtype", X_train.dtype, "범위", X_train.min(), X_train.max(), X_test.min(), X_test.max())

# ── ② 라벨별 개수 ───────────────────────────────────
print("train 개수:", np.bincount(y_train, minlength=10))
print("test  개수:", np.bincount(y_test,  minlength=10))

# ── ③ 같은 그림이 두 번 이상 있는지, 빈 그림이 있는지 ─
ftr = X_train.reshape(len(X_train), -1); fte = X_test.reshape(len(X_test), -1)
dup_tr = len(ftr) - len(np.unique(ftr, axis=0))
both = np.concatenate([ftr, fte])
print("train 안 같은 그림:", dup_tr)
print("train과 test에 함께 있는 그림:", len(both) - len(np.unique(both, axis=0)) - dup_tr)
print("합이 0인 그림:", (ftr.sum(1)==0).sum(), (fte.sum(1)==0).sum())

# ── ④ 그림 전체 밝기 평균: train 범위와 비교 ─────────
mtr, mte = Xtr.mean((1,2)), Xte.mean((1,2))
print("train 평균 밝기 범위:", mtr.min().round(2), mtr.max().round(2))
print("test 평균 밝기 상위 10:", np.sort(mte)[-10:].round(2))
out_mean = np.where(mte > mtr.max())[0]
print("평균 밝기가 train 최대보다 큰 test:", out_mean)
show(X_test, out_mean, y_test, "평균 밝기가 train 범위 밖인 test")

# ── ⑤ 가로 무게중심: train 범위와 비교 ──────────────
cx = lambda X: (X.sum(1) * np.arange(8)).sum(1) / (X.sum((1,2)) + 1e-9)
ctr, cte = cx(Xtr), cx(Xte)
print("train 가로 무게중심 범위:", ctr.min().round(2), ctr.max().round(2))
out_cx = np.where(((cte > ctr.max()) | (cte < ctr.min())) & ~np.isin(np.arange(len(Xte)), out_mean))[0]
print("무게중심이 train 범위 밖인 test(④ 제외):", out_cx)
print("그중 맨 오른쪽 열(7열) 합:", X_test[out_cx][:, :, 7].sum(1))
show(X_test, out_cx, y_test, "가로 무게중심이 train 범위 밖인 test")

# ── ⑥ 라벨과 가까운 이웃 라벨 비교 (5-NN) ────────────
d = ((ftr[:,None,:].astype(float) - ftr[None,:,:])**2).sum(2)
np.fill_diagonal(d, np.inf)
nn = np.argsort(d, 1)[:, :5]
maj = np.array([np.bincount(y_train[nn[i]], minlength=10).argmax() for i in range(len(y_train))])

# ⑥-a 이웃 5개가 모두 자기 라벨과 다른 train
all_diff = np.where((y_train[nn] != y_train[:,None]).all(1))[0]
print("이웃 5개 모두 다름:", all_diff, "\n자기 라벨:", y_train[all_diff], "\n이웃 다수:", maj[all_diff])
print("이 목록의 라벨별 개수:", np.bincount(y_train[all_diff], minlength=10))
show(X_train, all_diff, y_train, "이웃 5개 라벨이 모두 다른 train")

# ⑥-b 이웃 다수결이 자기 라벨과 다른 train (⑥-a 제외)
maj_diff = np.where((maj != y_train) & ~np.isin(np.arange(len(y_train)), all_diff))[0]
print("다수결만 다름:", maj_diff, "\n자기 라벨:", y_train[maj_diff], "\n이웃 다수:", maj[maj_diff])
show(X_train, maj_diff, y_train, "이웃 다수결이 자기 라벨과 다른 train")

# ── 원본 숫자로 확인 ────────────────────────────────
rng = np.random.default_rng(0)
i_ref = rng.integers(len(X_train))
show_pixels(X_train[i_ref], f"train #{i_ref} y={y_train[i_ref]} 무작위 비교용")
if len(out_mean): show_pixels(X_test[out_mean[0]], f"test #{out_mean[0]} y={y_test[out_mean[0]]} ④ 목록 첫 번째")
if len(out_cx):   show_pixels(X_test[out_cx[0]],   f"test #{out_cx[0]} y={y_test[out_cx[0]]} ⑤ 목록 첫 번째")
for i in all_diff[:3]:
    show_pixels(X_train[i], f"train #{i} y={y_train[i]} 이웃={y_train[nn[i]]}")

# ════ 문제 2: 최근접 평균 분류기 (NumPy만) ════
def fit_means(X, y):
    # 숫자 k마다 학습 이미지 평균 (10, 8, 8)
    return np.stack([X[y == k].mean(0) for k in range(10)])

def predict(M, X):
    # 새 이미지와 평균 10개의 유클리드 거리 → 가장 가까운 숫자
    dist = np.sqrt(((X[:, None, :, :] - M[None, :, :, :])**2).sum((2, 3)))   # (N, 10)
    return dist.argmin(1), dist

def evaluate(pred, y):
    overall = (pred == y).mean()
    per = np.array([(pred[y == k] == k).mean() for k in range(10)])
    return overall, per

# ── 1. 처리 전 ───────────────────────────────────
M0 = fit_means(Xtr, y_train)
p0, dist0 = predict(M0, Xte)
acc0, per0 = evaluate(p0, y_test)
print("처리 전 전체:", acc0.round(3)); print("처리 전 숫자별:", per0.round(2))
print("test #0 정답", y_test[0], "거리:", dist0[0].round(1), "→ 판정", p0[0])

# ── 2. 문제 1 처리 적용 ──────────────────────────
inv_idx   = out_mean                                   # ④에서 반전으로 판정한 목록
shift_idx = out_cx[X_test[out_cx][:, :, 7].sum(1) > 0] # ⑤ 중 7열에 획이 남은(잘린) 것만
label_bad = np.array([3, 82, 139, 143, 222, 413, 737, 759, 767,
                      853, 861, 870, 1008, 1036, 1077])  # ⑥에서 눈으로 판정한 목록
print("반전 처리:", inv_idx, "\n이동 처리:", shift_idx, "\n라벨 제외:", label_bad)

Xte_fix = Xte.copy()
Xte_fix[inv_idx] = 16 - Xte_fix[inv_idx]              # 0~16 범위라 16에서 뺌
for i in shift_idx:
    Xte_fix[i] = np.roll(Xte_fix[i], -2, axis=1)       # 왼쪽으로 2칸
    Xte_fix[i][:, -2:] = 0                             # 넘어온 값 지움
print("처리 후 평균 밝기 최대:", Xte_fix.mean((1,2)).max().round(2), "(train 최대", mtr.max().round(2), ")")
show(Xte_fix, np.concatenate([inv_idx, shift_idx]), y_test, "처리한 test (반전 되돌림 + 왼쪽 2칸 이동)")

keep = ~np.isin(np.arange(len(y_train)), label_bad)
M1 = fit_means(Xtr[keep], y_train[keep])
p1, dist1 = predict(M1, Xte_fix)
acc1, per1 = evaluate(p1, y_test)
print("처리 후 전체:", acc1.round(3)); print("처리 후 숫자별:", per1.round(2))

# ── 3. 비교표 ───────────────────────────────────
print(f"\n{'':6}{'전체':>7}" + "".join(f"{k:>6}" for k in range(10)))
print(f"{'처리전':6}{acc0:7.3f}" + "".join(f"{v:6.2f}" for v in per0))
print(f"{'처리후':6}{acc1:7.3f}" + "".join(f"{v:6.2f}" for v in per1))

for name, idx in [("반전", inv_idx), ("이동", shift_idx)]:
    print(name, "정답", y_test[idx], "처리전", p0[idx], "처리후", p1[idx])

print("라벨만 처리:", evaluate(predict(M1, Xte)[0], y_test)[0].round(3))
print("test만 처리:", evaluate(predict(M0, Xte_fix)[0], y_test)[0].round(3))
print("숫자 2 평균이 바뀌었나:", np.abs(M0[2] - M1[2]).max())

fig, ax = plt.subplots(2, 10, figsize=(12, 2.8))
for k in range(10):
    ax[0,k].imshow(M0[k], cmap="gray_r"); ax[0,k].set_title(f"전 {k}", fontsize=8); ax[0,k].axis("off")
    ax[1,k].imshow(M1[k], cmap="gray_r"); ax[1,k].set_title(f"후 {k}", fontsize=8); ax[1,k].axis("off")
plt.suptitle("숫자별 평균 이미지 (위: 처리 전, 아래: 처리 후)"); plt.show()

# ── 그림 C처럼: 한 장의 평균까지 거리 막대 + margin ──
def explain(M, x, true, title):
    dist = np.sqrt(((x[None] - M)**2).sum((1, 2)))
    order = np.argsort(dist)
    margin = dist[order[1]] - dist[order[0]]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3), gridspec_kw={"width_ratios": [1, 4]})
    ax[0].imshow(x, cmap="gray_r", vmin=0, vmax=16); ax[0].set_title(f"정답 {true}"); ax[0].axis("off")
    colors = ["tab:red" if k == order[0] else "tab:orange" if k == order[1] else "tab:blue" for k in range(10)]
    ax[1].bar(range(10), dist, color=colors)
    for k in range(10): ax[1].text(k, dist[k], f"{dist[k]:.1f}", ha="center", va="bottom", fontsize=8)
    ax[1].axhline(dist[order[1]], ls="--", c="gray")
    ax[1].set_xticks(range(10)); ax[1].set_ylabel("평균 이미지까지 거리")
    ax[1].set_title(f"{title}: 판정 {order[0]}({dist[order[0]]:.1f}) / 2등 {order[1]}({dist[order[1]]:.1f}) → margin={margin:.1f}")
    plt.show()
    print(title, "거리:", dist.round(1), "margin:", round(margin, 1))

i = inv_idx[0]
explain(M0, Xte[i],     y_test[i], f"test #{i} 처리 전")
explain(M1, Xte_fix[i], y_test[i], f"test #{i} 처리 후")

# ── margin을 숫자별로 ──
def margins(M, X):
    d = np.sqrt(((X[:, None] - M[None])**2).sum((2, 3)))
    s = np.sort(d, 1)
    return s[:, 1] - s[:, 0]
mg0, mg1 = margins(M0, Xte), margins(M1, Xte_fix)
print(f"{'':6}" + "".join(f"{k:>6}" for k in range(10)))
print(f"{'margin전':6}" + "".join(f"{mg0[y_test==k].mean():6.1f}" for k in range(10)))
print(f"{'margin후':6}" + "".join(f"{mg1[y_test==k].mean():6.1f}" for k in range(10)))
ok_small = np.where((p1 == y_test) & (mg1 < 2))[0]
print("맞혔지만 margin<2인 test:", ok_small, "개수", len(ok_small), f"(test의 {len(ok_small)/len(y_test):.1%})")
show(Xte_fix, ok_small, y_test, "맞혔지만 2등과 거리 차이가 2 미만 (처리 후 그림)")


# ════ 문제 3: 결과의 신뢰도 검증 ════
wrong = np.where(p1 != y_test)[0]
print("틀린 개수:", len(wrong), "/", len(y_test))

# ── 1. 틀린 것 전수 확인: 20장씩 나눠 전부 연다 ──
def show_wrong(idx, title):
    for s in range(0, len(idx), 20):
        part = idx[s:s+20]
        fig, ax = plt.subplots(1, len(part), figsize=(1.3*len(part), 2))
        for a, i in zip(np.atleast_1d(ax), part):
            a.imshow(Xte_fix[i], cmap="gray_r", vmin=0, vmax=16)
            a.set_title(f"#{i}\n{y_test[i]}→{p1[i]}", fontsize=7); a.axis("off")
        fig.suptitle(f"{title} ({s+1}~{s+len(part)})"); plt.show()
show_wrong(wrong, "틀린 test: 정답→예측")

# 정답→예측 쌍별 개수 (분류의 출발점)
pairs = {}
for i in wrong:
    pairs.setdefault((y_test[i], p1[i]), []).append(i)
for (t, pr), ids in sorted(pairs.items(), key=lambda kv: -len(kv[1])):
    print(f"{t}→{pr}: {len(ids)}장 {ids}")

# 그림을 보고 직접 정한 실수 종류 (쌍 → 종류). 보고 나서 고쳐 쓰세요.
kind_of = {}
for t, pr in pairs:
    if {t, pr} <= {3, 5, 8, 9}:            kind = "A 고리·굴곡 혼동"
    elif 1 in (t, pr):                     kind = "B 가는 세로획 혼동"
    elif pr == 7 or t == 7:                kind = "C 위쪽 가로획 혼동"
    else:                                  kind = "E 기타"
    kind_of[(t, pr)] = kind
processed = np.concatenate([inv_idx, shift_idx])
kinds = np.array(["D 처리 후에도 남은 문제" if i in processed else kind_of[(y_test[i], p1[i])] for i in wrong])
print("\n실수 종류별 개수")
for k in sorted(set(kinds)):
    print(f"{k}: {(kinds==k).sum()}장  예: {wrong[kinds==k][:6]}")

# ── 2. 신뢰도 지표: margin = 2등 거리 − 1등 거리 ──
dist_s = np.sort(dist1, 1)
margin = dist_s[:, 1] - dist_s[:, 0]
edges = np.quantile(margin, [0.2, 0.4, 0.6, 0.8])      # 5구간, 구간마다 100장
bins = np.digitize(margin, edges)
print("\n구간 경계:", edges.round(2))
print(f"{'구간':>4}{'margin 범위':>18}{'장수':>6}{'오답률':>8}")
lo = np.r_[margin.min(), edges]; hi = np.r_[edges, margin.max()]
for b in range(5):
    m = bins == b
    print(f"{b+1:>4}{lo[b]:>9.2f} ~ {hi[b]:<7.2f}{m.sum():>6}{(p1[m]!=y_test[m]).mean():>8.2f}")

# ── 3. 판정 보류 기준 ─────────────────────────────
print(f"\n{'기준':>5}{'판정 비율':>9}{'판정한 것 정확도':>14}{'보류 장수':>8}{'보류 중 오답':>10}")
for t in [1, 2, 3, 4, 5]:
    a = margin >= t
    print(f"{t:>5}{a.mean():>9.2f}{(p1[a]==y_test[a]).mean():>14.3f}{(~a).sum():>8}{(p1[~a]!=y_test[~a]).sum():>10}")

T = 3   # 고른 기준
held = np.where(margin < T)[0]
held_ok = held[p1[held] == y_test[held]]; held_ng = held[p1[held] != y_test[held]]
print(f"\n기준 {T}: 보류 {len(held)}장 = 오답 {len(held_ng)} + 정답 {len(held_ok)}")
show_wrong(held_ng, f"보류된 것 중 틀린 것 (margin<{T})")
show(Xte_fix, held_ok, y_test, f"보류됐지만 맞았던 것 (margin<{T})")
for i in held[:2]:
    explain(M1, Xte_fix[i], y_test[i], f"보류 test #{i}")
    