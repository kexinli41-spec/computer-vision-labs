"""MNIST 全连接自编码器。运行本文件完成训练、测试和样本保存。"""
import csv
import json
from pathlib import Path
import platform

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / 'data', ROOT / 'result'
SEED, BATCH, EPOCHS, LR = 42, 64, 20, 1e-3


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(28*28, 128), nn.ReLU(),
                                     nn.Linear(128, 64), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(64, 128), nn.ReLU(),
                                     nn.Linear(128, 28*28), nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x))


class IndexedMNIST(datasets.MNIST):
    @property
    def raw_folder(self):
        # 训练集和测试集共享 torchvision 的标准 MNIST 缓存。
        return str(Path(self.root) / 'MNIST' / 'raw')

    # 保留原数据集编号，便于核对可视化中的图像。
    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        return image, label, index


@torch.inference_mode()
def reconstruct(model, images):
    model.eval()
    return torch.cat([model(batch) for batch in images.split(512)])


def main():
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train = IndexedMNIST(DATA, train=True, transform=transforms.ToTensor(), download=True)
    test = datasets.MNIST(DATA, train=False, transform=transforms.ToTensor(), download=True)
    loader = DataLoader(train, batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    # 测试集按原始顺序缓存，像素缩放与训练集的 ToTensor 一致。
    xt = test.data.to(device).flatten(1).float().div_(255)
    torch.testing.assert_close(xt[0].cpu(), test[0][0].flatten())
    model = Autoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    params = sum(p.numel() for p in model.parameters())
    env = dict(python=platform.python_version(), torch=torch.__version__,
               torchvision=torchvision.__version__, device=torch.cuda.get_device_name() if device.type=='cuda' else 'CPU',
               train=len(train), test=len(test), batch_size=BATCH, epochs=EPOCHS,
               batches=len(loader), seed=SEED, parameters=params, lr=LR)
    print(env, flush=True)
    (OUT / 'environment.json').write_text(json.dumps(env, indent=2), encoding='utf-8')
    summary = ['Stage       Layer         In      Out       Parameters']
    for name, layers in model.named_children():
        for layer in layers:
            if isinstance(layer, nn.Linear):
                n = sum(p.numel() for p in layer.parameters())
                summary.append(f'{name:<12}Linear      {layer.in_features:>4}     {layer.out_features:>4}       {n:>10,}')
            else:
                summary.append(f'{"":12}{type(layer).__name__}')
    summary.append(f'Total trainable parameters: {params:,}')
    (OUT / 'model.txt').write_text('\n'.join(summary), encoding='utf-8')
    examples = {'test_original': xt[:5].cpu().numpy()}
    with (OUT / 'metrics.csv').open('w', newline='') as stream, (OUT / 'run_log.txt').open('w') as log:
        writer = csv.writer(stream)
        writer.writerow(['epoch', 'last_batch_mse', 'train_mse', 'test_mse'])
        for epoch in range(1, EPOCHS+1):
            model.train()
            total = torch.zeros((), device=device, dtype=torch.float64)
            seen = 0
            for images, _, _ in loader:
                inputs = images.flatten(1).to(device)
                outputs = model(inputs)
                loss = criterion(outputs, inputs)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(inputs)
                seen += len(inputs)
            assert seen == len(train)
            pred = reconstruct(model, xt)
            errors = (pred-xt).square().mean(1)
            train_mse, test_mse = total.item()/seen, errors.double().mean().item()
            writer.writerow([epoch, loss.item(), train_mse, test_mse])
            stream.flush()
            line = (f'Epoch [{epoch:2}/{EPOCHS}], Loss: {loss.item():.6f}   '
                    f'Train MSE: {train_mse:.6f}   Test MSE: {test_mse:.6f}')
            print(line, flush=True)
            print(line, file=log, flush=True)
            if epoch in (1, 5, EPOCHS):
                examples[f'test_epoch_{epoch}'] = pred[:5].cpu().numpy()
    # 按参考代码在训练完成后重新取一个打乱的批次，展示前五张。
    images, _, ids = next(iter(loader))
    x = images.flatten(1).to(device)
    examples.update(train_ids=ids[:5].numpy(), train_original=x[:5].cpu().numpy(),
                    train_reconstruction=reconstruct(model, x)[:5].cpu().numpy())
    np.savez_compressed(OUT / 'samples.npz', **examples)
    torch.save(model.state_dict(), OUT / 'autoencoder.pt')
    with (OUT / 'test_errors.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['test_index', 'digit', 'mse'])
        writer.writerows(zip(range(len(test)), test.targets.tolist(), errors.tolist()))
    print('Training image IDs:', ids[:5].tolist(), flush=True)


if __name__ == '__main__':
    main()
