"""Compact replication: training of standard segmentation networks on BUSI lesion images (CPU, fully deterministic).

Usage: python train_replication.py --data busi128.npz --jobs jobs.json --out <dir> --worker <k>
Each job is {tag, arch, seed, split, epochs}. Several workers can run at the same time; a job is claimed with a lock file.
Outputs per job: <out>/<tag>.json (configuration, environment, per-epoch log, class probabilities) and
<maps>/probmaps_<tag>.npz (validation and test probability maps of the evaluated checkpoint, float16).
"""
import argparse, copy, json, os, platform, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision

THREADS = int(os.environ.get("REP_THREADS", 3))
torch.set_num_threads(THREADS); torch.use_deterministic_algorithms(True); torch.set_flush_denormal(True)
HERE = os.path.dirname(os.path.abspath(__file__))


def conv2(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class UNet(nn.Module):
    """U-Net trained from random initialization (five levels, 12 to 192 channels, batch normalization)."""
    def __init__(self, b=12):
        super().__init__(); c = [b, 2 * b, 4 * b, 8 * b, 16 * b]
        self.enc = nn.ModuleList([conv2(1 if i == 0 else c[i - 1], c[i]) for i in range(5)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, 2) for i in range(4)])
        self.dec = nn.ModuleList([conv2(2 * c[i], c[i]) for i in range(4)])
        self.seg = nn.Conv2d(b, 1, 1); self.cls = nn.Sequential(nn.Dropout(0.2), nn.Linear(c[4], 2))

    def forward(self, x):
        x = (x - 0.5) / 0.25; f = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2)); f.append(x)
        h = self.cls(x.mean((2, 3)))
        for i in (3, 2, 1, 0): x = self.dec[i](torch.cat([self.up[i](x), f[i]], 1))
        return self.seg(x)[:, 0], h

    def groups(self, lr): return [{"params": self.parameters(), "lr": lr}]


class ResNetUNet(nn.Module):
    """U-Net with an ImageNet-pretrained ResNet-18 encoder; the decoder (128 to 16 channels) ends at half resolution, followed by bilinear upsampling."""
    def __init__(self, weights):
        super().__init__(); r = torchvision.models.resnet18(weights=None); r.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu); self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.dec = nn.ModuleList([conv2(i, o) for i, o in [(512 + 256, 128), (128 + 128, 64), (64 + 64, 32), (32 + 64, 16)]])
        self.seg = nn.Conv2d(16, 1, 1); self.cls = nn.Sequential(nn.Dropout(0.2), nn.Linear(512, 2))
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)); self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x.expand(-1, 3, -1, -1) - self.m) / self.s
        c1 = self.stem(x); c2 = self.l1(self.pool(c1)); c3 = self.l2(c2); c4 = self.l3(c3); c5 = self.l4(c4); h = self.cls(c5.mean((2, 3))); y = c5
        for d, k in zip(self.dec, (c4, c3, c2, c1)): y = d(torch.cat([F.interpolate(y, scale_factor=2.0, mode="nearest"), k], 1))
        return F.interpolate(self.seg(y), scale_factor=2.0, mode="bilinear", align_corners=False)[:, 0], h
    def groups(self, lr):
        e = [p for m in (self.stem, self.l1, self.l2, self.l3, self.l4) for p in m.parameters()]; ids = {id(p) for p in e}
        return [{"params": [p for p in self.parameters() if id(p) not in ids], "lr": lr}, {"params": e, "lr": 0.2 * lr}]


def augment(x, y, g):
    """Flips, rotation (15 deg), scaling (0.9 to 1.1), translation (5%), contrast, brightness, gamma, noise."""
    n = len(x); u = lambda a, b: torch.rand(n, generator=g) * (b - a) + a
    a, s = u(-15, 15) * np.pi / 180, u(0.9, 1.1); fx = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0); fy = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)
    th = torch.stack([torch.stack([torch.cos(a) * s * fx, -torch.sin(a) * s * fy, u(-0.1, 0.1)], 1), torch.stack([torch.sin(a) * s * fx, torch.cos(a) * s * fy, u(-0.1, 0.1)], 1)], 1)
    grid = F.affine_grid(th, (n, 1, *x.shape[-2:]), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False); y = F.grid_sample(y[:, None], grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0]
    v = lambda t: t.view(n, 1, 1, 1)
    x = ((x - 0.3) * v(u(0.8, 1.2)) + 0.3 + v(u(-0.1, 0.1))).clamp(0, 1) ** v(u(0.8, 1.25)); x = (x + 0.02 * torch.randn(x.shape, generator=g)).clamp(0, 1)
    return x, y


def loss_fn(o, h, y, lab):
    p = torch.sigmoid(o); num = 2 * (p * y).sum((1, 2)) + 1; den = p.sum((1, 2)) + y.sum((1, 2)) + 1
    return F.binary_cross_entropy_with_logits(o, y) + (1 - num / den).mean() + 0.5 * F.cross_entropy(h, lab)


@torch.no_grad()
def predict(m, x, views=1):
    m.eval(); P, H = [], []
    for i in range(0, len(x), 32):
        b = x[i:i + 32]; p = 0; h = 0
        fs = [(lambda t: t, lambda t: t), (lambda t: t.flip(-1),) * 2, (lambda t: t.flip(-2),) * 2, (lambda t: t.rot90(1, (-2, -1)), lambda t: t.rot90(-1, (-2, -1)))][:views]
        for f, inv in fs:
            o, c = m(f(b).contiguous()); p = p + inv(torch.sigmoid(o)) / views; h = h + c / views
        P.append(p); H.append(h)
    return torch.cat(P).numpy(), torch.cat(H).numpy()


def dice(p, y, t=0.5):
    a = p > t; return (2 * (a & y).sum((1, 2)) + 1e-9) / (a.sum((1, 2)) + y.sum((1, 2)) + 1e-9)


def environment():
    return dict(python=sys.version.split()[0], torch=torch.__version__, torchvision=torchvision.__version__, numpy=np.__version__, os=platform.platform(),
                processor=os.environ.get("PROCESSOR_IDENTIFIER", ""), device="cpu", threads=THREADS, deterministic_algorithms=True, build=torch.__config__.show())


def run(job, D, weights, out, maps):
    t0 = time.time(); names = [str(n) for n in D["name"]]; ix = {n: i for i, n in enumerate(names)}
    X = torch.from_numpy(D["image"].astype(np.float32) / 255)[:, None]; Y = D["mask"].astype(bool); L = torch.from_numpy(D["label"].astype(np.int64)); T = torch.from_numpy(Y.astype(np.float32))
    sp = json.load(open(os.path.join(HERE, "splits", job["split"] + ".json"), encoding="utf-8")); tr, va, te = (np.array([ix[n] for n in sp[k]]) for k in ("train", "val", "test"))
    torch.manual_seed(job["seed"]); g = torch.Generator().manual_seed(job["seed"]); rng = np.random.default_rng(job["seed"])
    m = UNet() if job["arch"] == "unet" else ResNetUNet(weights); m = m.to(memory_format=torch.channels_last)
    E, B, lr = job["epochs"], 16, 1e-3; opt = torch.optim.AdamW(m.groups(lr), weight_decay=1e-4); steps = len(tr) // B
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * min(1, s / (E * steps)))))
    log, best, state = [], -1.0, None
    for ep in range(1, E + 1):
        m.train(); o = rng.permutation(tr); tl = 0.0
        for k in range(steps):
            b = o[k * B:(k + 1) * B]; x, y = augment(X[b], T[b], g); q, h = m(x.contiguous(memory_format=torch.channels_last)); l = loss_fn(q, h, y, L[b])
            opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); tl += l.item() / steps
        pv, _ = predict(m, X[va]); dv = float(dice(pv, Y[va]).mean()); log.append(dict(epoch=ep, train_loss=tl, val_dice=dv))
        if dv > best:   # the test images are evaluated only at validation records, and never used for a decision
            best, state, ck = dv, copy.deepcopy(m.state_dict()), ep; pt, _ = predict(m, X[te]); log[-1]["test_dice"] = float(dice(pt, Y[te]).mean())
        print(f"{job['tag']} ep {ep:3d} loss {tl:.3f} val {dv:.4f}  {time.time() - t0:.0f}s", flush=True)
    m.load_state_dict(state); pv, hv = predict(m, X[va], 4); pt, ht = predict(m, X[te], 4)
    np.savez_compressed(os.path.join(maps, f"probmaps_{job['tag']}.npz"), prob_val=pv.astype(np.float16), prob_test=pt.astype(np.float16), gt_val=np.packbits(Y[va], -1), gt_test=np.packbits(Y[te], -1),
                        name_val=np.array([names[i] for i in va]), name_test=np.array([names[i] for i in te]), map_shape=np.array(Y.shape[1:]), tag=job["tag"])
    res = dict(job=job, ckpt_epoch=ck, val_dice=best, params=sum(p.numel() for p in m.parameters()), seconds=time.time() - t0, environment=environment(), name_val=[names[i] for i in va],
               name_test=[names[i] for i in te], label_val=L[va].tolist(), label_test=L[te].tolist(), logit_val=np.round(hv, 6).tolist(), logit_test=np.round(ht, 6).tolist(), epochs=log)
    p = os.path.join(out, job["tag"] + ".json"); json.dump(res, open(p + ".tmp", "w")); os.replace(p + ".tmp", p)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--data"); a.add_argument("--jobs"); a.add_argument("--out"); a.add_argument("--maps"); a.add_argument("--weights"); a.add_argument("--worker", type=int, default=0); a = a.parse_args()
    D = dict(np.load(a.data)); os.makedirs(a.out, exist_ok=True); os.makedirs(a.maps, exist_ok=True)
    for j in json.load(open(a.jobs)):
        if os.path.exists(os.path.join(a.out, j["tag"] + ".json")): continue
        try: os.close(os.open(os.path.join(a.out, j["tag"] + ".lock"), os.O_CREAT | os.O_EXCL))
        except FileExistsError: continue
        run(j, D, a.weights, a.out, a.maps)
