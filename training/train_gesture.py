"""손동작 분류 모델 학습 (구글 코랩에서 실행한 코드를 파일 하나로 정리)

준비 (코랩):
  !wget -c -O ann.zip https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/annotations_with_landmarks/annotations.zip
  !pip -q install onnx onnxruntime
  !python train_gesture.py
결과: gesture.onnx, gesture.npz, train_result.json
"""
import collections, json, random, time, zipfile
import numpy as np, torch, torch.nn as nn

CLASSES = ["palm", "one", "peace", "three", "rock", "fist", "no_gesture"]
FILES = {"palm": ["palm", "stop"], "one": ["one"], "peace": ["peace"], "three": ["three"],
         "rock": ["rock"], "fist": ["fist"], "no_gesture": ["no_gesture"]}
LAB = {f: CLASSES.index(c) for c, fs in FILES.items() for f in fs}


# ===== 1. HaGRIDv2 손 관절 좌표 -> 학습용 표 =====
def load(z, split, cap):
    pool = collections.defaultdict(list)
    for fs in FILES.values():
        for f in fs:
            for v in json.loads(z.read(f"annotations/{split}/{f}.json")).values():
                for lab, lm in zip(v["labels"], v.get("hand_landmarks") or []):
                    if lab in LAB and lm is not None and len(lm) == 21:
                        pool[LAB[lab]].append(lm)
    X, y = [], []
    for k in sorted(pool):
        random.shuffle(pool[k])
        X += pool[k][:cap]
        y += [k] * len(pool[k][:cap])
        print(split, CLASSES[k], "전체", len(pool[k]), "사용", len(pool[k][:cap]))
    return torch.tensor(np.array(X, np.float32)[:, :, :2]), torch.tensor(y)


# ===== 2. 전처리, 변형, 모델 =====
def norm(p):
    """손 상자 기준 0~1 (가로, 세로 각각) -> 위치, 크기, 화면 비율의 영향 제거"""
    lo, hi = p.amin(1, keepdim=True), p.amax(1, keepdim=True)
    return ((p - lo) / (hi - lo).clamp_min(1e-6)).reshape(len(p), 42, 1, 1)


def aug(p):
    """좌우 반전(왼손/오른손), 회전(약 20도 이내), 떨림"""
    n, d = len(p), p.device
    q = p - p.mean(1, keepdim=True)
    q = torch.stack([q[..., 0] * torch.where(torch.rand(n, 1, device=d) < .5, -1., 1.), q[..., 1]], -1)
    a = (torch.rand(n, device=d) - .5) * 2 * 0.35
    q = q @ torch.stack([torch.cos(a), -torch.sin(a), torch.sin(a), torch.cos(a)], 1).view(n, 2, 2)
    return q + torch.randn_like(q) * 0.015 * (q.amax(1, keepdim=True) - q.amin(1, keepdim=True))


class Net(nn.Module):
    """1x1 Conv = 완전연결층과 같은 계산. 42 -> 128 -> 64 -> 7"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(42, 128, 1), nn.ReLU(), nn.Conv2d(128, 64, 1), nn.ReLU(),
                                 nn.Conv2d(64, 7, 1))

    def forward(self, x):
        return self.net(x)


def rule(X):
    """비교용 규칙: 손끝이 가운데 마디보다 손목에서 멀면 펴진 손가락"""
    dist = lambda i: (X[:, i] - X[:, 0:1]).norm(dim=2)
    ext = (dist([8, 12, 16, 20]) > dist([6, 10, 14, 18])).int()
    code = (ext * torch.tensor([8, 4, 2, 1])).sum(1)
    return torch.tensor([{15: 0, 8: 1, 12: 2, 14: 3, 9: 4, 0: 5}.get(int(c), 6) for c in code])


# ===== 3. 학습과 저장 =====
def main(epochs=30, bs=512):
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    z = zipfile.ZipFile("ann.zip")
    (Xtr, ytr), (Xva, yva), (Xte, yte) = load(z, "train", 15000), load(z, "val", 3000), load(z, "test", 3000)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, steps = Net().to(dev), len(Xtr) // bs
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * steps)
    Xtr, ytr = Xtr.to(dev), ytr.to(dev)

    def pred(X):
        m.eval()
        with torch.no_grad():
            return m(norm(X.to(dev))).flatten(1).argmax(1).cpu()

    best, log, t = -1.0, [], time.time()
    for e in range(epochs):
        m.train()
        idx, total = torch.randperm(len(Xtr), device=dev), 0.0
        for i in range(steps):
            b = idx[i * bs:(i + 1) * bs]
            loss = nn.functional.cross_entropy(m(norm(aug(Xtr[b]))).flatten(1), ytr[b], label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            total += loss.item()
        acc = (pred(Xva) == yva).float().mean().item()
        log.append([e + 1, total / steps, acc])
        if acc > best:
            best = acc
            torch.save(m.state_dict(), "best.pt")
        print(f"epoch {e + 1:2d} loss {total / steps:.4f} val {acc:.4f} {time.time() - t:.0f}s", flush=True)

    m.load_state_dict(torch.load("best.pt"))
    p, r = pred(Xte), rule(Xte)
    print(f"시험 정확도: 학습 모델 {(p == yte).float().mean():.4f}, 규칙 {(r == yte).float().mean():.4f}")
    cm = torch.zeros(7, 7, dtype=int)
    for a, b in zip(yte, p):
        cm[a, b] += 1
    print("혼동행렬 (행=정답)\n", cm.numpy())

    m.cpu().eval()
    torch.onnx.export(m, torch.zeros(1, 42, 1, 1), "gesture.onnx", input_names=["landmarks"],
                      output_names=["scores"], opset_version=13, dynamo=False)
    sd = m.state_dict()
    np.savez("gesture.npz", classes=np.array(CLASSES),
             **{f"w{i}": sd[f"net.{j}.weight"].numpy()[:, :, 0, 0] for i, j in enumerate([0, 2, 4])},
             **{f"b{i}": sd[f"net.{j}.bias"].numpy() for i, j in enumerate([0, 2, 4])})
    json.dump({"log": log, "cm": cm.tolist(), "classes": CLASSES}, open("train_result.json", "w"))


if __name__ == "__main__":
    main()
