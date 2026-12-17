"""实验七：ResNet-18 在 Fashion-MNIST 上的微调与对照试验。"""
import csv
from contextlib import redirect_stdout
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torchvision
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'vendor'))
from torchsummary import summary

DATA, OUT = ROOT / 'data', ROOT / 'result'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED, BATCH, EPOCHS = 42, 16, 10
RUNS = {'main': (5, True, 1e-5), 'scratch': (10, False, 1e-3),
        'transfer': (10, True, 1e-4)}


def subset(dataset, divisor, rng):
    ids = rng.choice(len(dataset), len(dataset) // divisor, replace=False)
    # 缓存缩放后的单通道整数图，按批复制到三通道，避免逐轮重复插值。
    resize = transforms.Resize(224)
    images = np.empty((len(ids), 224, 224), dtype=np.uint8)
    for j, idx in enumerate(ids):
        images[j] = np.asarray(resize(dataset[int(idx)][0]))
    x = torch.from_numpy(images).to(DEVICE)
    y = dataset.targets[ids].to(DEVICE)
    ref = transforms.Compose([resize, transforms.Grayscale(3), transforms.ToTensor()])
    torch.testing.assert_close(to_input(x[:1])[0].cpu(), ref(dataset[int(ids[0])][0]))
    return ids, x, y


def to_input(x):
    return x[:, None].float().div_(255).expand(-1, 3, -1, -1).contiguous(
        memory_format=torch.channels_last)


@torch.inference_mode()
def evaluate(model, x, y):
    model.eval()
    loss, preds = [], []
    for xb, yb in zip(x.split(BATCH), y.split(BATCH)):
        out = model(to_input(xb))
        loss.append(F.cross_entropy(out, yb))
        preds.append(out.argmax(1))
    # 参考文档对测试批次的平均交叉熵取算术平均。
    return torch.stack(loss).mean().item(), torch.cat(preds).cpu().numpy()


def train(name, train_set, test_set):
    divisor, pretrain, lr = RUNS[name]
    tr_ids, x, y = train_set
    te_ids, xt, yt = test_set
    labels = yt.cpu().numpy()
    torch.manual_seed(SEED)
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrain else None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model.to(DEVICE, memory_format=torch.channels_last)
    model.eval()
    with (OUT / f'{name}_summary.txt').open('w') as stream, redirect_stdout(stream), torch.no_grad():
        summary(model, (3, 224, 224), device=DEVICE.type)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, fused=DEVICE.type == 'cuda')
    # 每次训练重置独立的乱序生成器，两个对照组看到同样的批次。
    gen = torch.Generator().manual_seed(SEED)
    with (OUT / f'{name}_log.txt').open('w', encoding='utf-8') as log, \
            (OUT / f'{name}_metrics.csv').open('w', newline='') as stream:
        def report(line):
            print(line, flush=True)
            print(line, file=log, flush=True)
        report(f"ResNet-18  |  {'ImageNet' if pretrain else 'Random'}  |  Adam lr={lr:g}  |  batch={BATCH}")
        report(f"Fashion-MNIST  |  train={len(x)}  test={len(xt)}  |  seed={SEED}")
        writer = csv.writer(stream)
        writer.writerow(['epoch', 'train_loss', 'test_loss', 'correct', 'accuracy', 'seconds'])
        report('Epoch      Train CE    Test CE      Correct       Accuracy')
        for epoch in range(1, EPOCHS + 1):
            start = time.perf_counter()
            model.train()
            total = torch.zeros((), device=DEVICE)
            order = torch.randperm(len(x), generator=gen).to(DEVICE)
            for ids in order.split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                out = model(to_input(x.index_select(0, ids)))
                loss = F.cross_entropy(out, y.index_select(0, ids))
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(ids)
            test_loss, pred = evaluate(model, xt, yt)
            train_loss = total.item() / len(x)
            correct = int((pred == labels).sum())
            acc = correct / len(xt)
            elapsed = time.perf_counter() - start
            writer.writerow([epoch, train_loss, test_loss, correct, acc, round(elapsed, 2)])
            stream.flush()
            report(f'{epoch:>3}/{EPOCHS}      {train_loss:8.4f}   {test_loss:8.4f}    '
                   f'{correct:>4}/{len(xt)}       {acc:6.2%}')
    cm = np.bincount(10 * labels + pred, minlength=100).reshape(10, 10)
    assert cm.trace() == correct and cm.sum() == len(xt)
    np.savetxt(OUT / f'{name}_confusion.csv', cm, fmt='%d', delimiter=',')
    np.savetxt(OUT / f'{name}_predictions.csv', np.c_[te_ids, labels, pred],
               fmt='%d', delimiter=',', header='test_index,true,pred', comments='')
    np.save(OUT / f'{name}_train_ids.npy', tr_ids)


def main():
    OUT.mkdir(exist_ok=True)
    torch.hub.set_dir(str(DATA / 'torch' / 'hub'))
    env = dict(python=platform.python_version(), torch=torch.__version__,
               torchvision=torchvision.__version__, numpy=np.__version__,
               device=torch.cuda.get_device_name() if DEVICE.type == 'cuda' else 'CPU',
               batch=BATCH, epochs=EPOCHS, seed=SEED, runs=RUNS)
    (OUT / 'environment.json').write_text(json.dumps(env, indent=2), encoding='utf-8')
    print(env, flush=True)
    train_full = datasets.FashionMNIST(DATA, train=True, download=True)
    test_full = datasets.FashionMNIST(DATA, train=False, download=True)
    chosen = sys.argv[1:] or list(RUNS)
    for div in (5, 10):
        groups = [g for g in chosen if RUNS[g][0] == div]
        if not groups:
            continue
        rng = np.random.default_rng(SEED)
        train_set = subset(train_full, div, rng)
        test_set = subset(test_full, div, rng)
        for name in groups:
            train(name, train_set, test_set)
        del train_set, test_set


if __name__ == '__main__':
    main()
