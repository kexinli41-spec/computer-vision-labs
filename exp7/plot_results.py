"""从训练数据表绘图，并用逐图预测核对第十轮的统计数。"""
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
from show_results import OUT, ROOT, metrics

plt.rcParams.update({'font.family': 'Microsoft YaHei', 'font.size': 12,
                     'axes.spines.right': False, 'axes.spines.top': False,
                     'axes.edgecolor': '#94a8b4', 'axes.labelcolor': '#1b3850',
                     'text.color': '#1b3850', 'xtick.color': '#405666',
                     'ytick.color': '#405666', 'axes.unicode_minus': False})
NAMES = ['T恤', '长裤', '套衫', '连衣裙', '外套', '凉鞋', '衬衫', '运动鞋', '包', '短靴']
BLUE, TEAL, ORANGE = '#205782', '#007971', '#bd501a'


def verify(group):
    rows = metrics(group)
    main = group == 'main'
    size = 2000 if main else 1000
    tr = np.load(OUT / f'{group}_train_ids.npy')
    idx, y, p = np.loadtxt(OUT / f'{group}_predictions.csv', skiprows=1,
                           delimiter=',', dtype=int).T
    rng = np.random.default_rng(42)
    np.testing.assert_array_equal(tr, rng.choice(60000, size * 6, replace=False))
    np.testing.assert_array_equal(idx, rng.choice(10000, size, replace=False))
    raw = ROOT / 'data/FashionMNIST/raw'
    targets = np.fromfile(raw / 't10k-labels-idx1-ubyte', dtype='uint8', offset=8)
    np.testing.assert_array_equal(y, targets[idx])
    for r in rows:
        assert int(r['correct']) / size == float(r['accuracy'])
        assert 0 < float(r['test_loss']) < np.inf and 0 < float(r['train_loss']) < np.inf
    cm = np.loadtxt(OUT / f'{group}_confusion.csv', delimiter=',', dtype=int)
    check = np.zeros((10, 10), dtype=int)
    np.add.at(check, (y, p), 1)
    np.testing.assert_array_equal(cm, check)
    assert cm.sum() == size and cm.trace() == int(rows[-1]['correct'])
    print(f'{group} | correct: {cm.trace()}/{size} | peak: {max(float(r["accuracy"]) for r in rows):.2%}')
    return idx, y, p, cm


def curves(compare):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9 if compare else 3.65))
    epochs = np.arange(1, 11)
    groups = [('transfer', '预训练', TEAL, 'o'), ('scratch', '随机初始化', ORANGE, 's')] \
        if compare else [('main', '主实验', BLUE, 'o')]
    for ax, key, title in zip(axs, ['test_loss', 'accuracy'], ['测试交叉熵', '测试准确率']):
        for name, label, color, marker in groups:
            values = [float(r[key]) for r in metrics(name)]
            ax.plot(epochs, values, marker=marker, markersize=6, color=color, lw=2.2,
                    label=label, markeredgecolor='white', markeredgewidth=.8)
        ax.set(xticks=epochs, xlabel='训练轮次')
        ax.set_title(title, fontsize=14, loc='left', fontweight='bold', pad=10)
        ax.margins(x=.05, y=.11)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if key == 'accuracy':
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.grid(axis='y', color='#dae4e9', linewidth=.9)
        ax.tick_params(length=0, pad=6)
    if compare:
        h, labels = axs[0].get_legend_handles_labels()
        fig.legend(h, labels, ncol=2, loc='upper right', frameon=False, bbox_to_anchor=(.99, .996))
    fig.tight_layout(pad=1.05, w_pad=2.7)
    fig.savefig(OUT / ('resnet18_loss_acc_comparison.png' if compare else 'resnet18_loss_acc.png'),
                dpi=120)
    plt.close(fig)


def confusion(cm):
    fig, ax = plt.subplots(figsize=(9.2, 6.0))
    ax.imshow(cm, cmap='Blues', aspect='auto', vmin=0, vmax=cm.max())
    ax.set_xticks(range(10), NAMES)
    ax.set_yticks(range(10), [f'{i}  {name}' for i, name in enumerate(NAMES)])
    ax.set_xlabel('预测类别', labelpad=9, fontweight='bold')
    ax.set_ylabel('真实类别', labelpad=9, fontweight='bold')
    ax.tick_params(length=0, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, j in np.ndindex(cm.shape):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=13,
                color='white' if cm[i, j] > .55*cm.max() else BLUE if cm[i,j] else '#8b9eaf',
                fontweight='bold' if i == j else 'normal')
    fig.tight_layout(pad=1)
    fig.savefig(OUT / 'resnet18_confusion_matrix.png', dpi=130)
    plt.close(fig)


def mistakes(idx, y, p, cm):
    raw = ROOT / 'data/FashionMNIST/raw/t10k-images-idx3-ubyte'
    imgs = np.fromfile(raw, dtype='uint8', offset=16).reshape(-1, 28, 28)
    # 选取数量最多的三种错分，每种按测试顺序展示前两张。
    errors = sorted(((int(cm[i,j]), i, j) for i,j in np.ndindex(cm.shape)
                     if i != j and cm[i,j] >= 2), reverse=True)[:3]
    print('Most common mistakes:', errors)
    fig, axs = plt.subplots(1, 6, figsize=(11, 2.36))
    points = []
    for k, (_, i, j) in enumerate(errors):
        for m, n in enumerate(np.flatnonzero((y == i) & (p == j))[:2]):
            ax = axs[2*k + m]
            ax.imshow(imgs[idx[n]], cmap='gray', vmin=0, vmax=255, interpolation='nearest')
            ax.set_title(f'#{idx[n]}', fontsize=12, pad=5)
            ax.set_xlabel(f'{NAMES[i]} → {NAMES[j]}', fontsize=12, labelpad=6)
            ax.set_xticks([])
            ax.set_yticks([])
            points.append((idx[n], i, j))
    fig.tight_layout(pad=.75, w_pad=.9)
    fig.savefig(OUT / 'mistakes.png', dpi=120)
    np.savetxt(OUT / 'mistakes.csv', points, delimiter=',', fmt='%d',
               header='test_index,true,pred', comments='')
    plt.close(fig)


def main():
    if 'compare' not in sys.argv:
        idx, y, p, cm = verify('main')
        curves(False)
        confusion(cm)
        mistakes(idx, y, p, cm)
    if 'main' not in sys.argv:
        idx, y, p, _ = verify('scratch')
        tidx, ty, tp, _ = verify('transfer')
        np.testing.assert_array_equal(idx, tidx)
        np.testing.assert_array_equal(y, ty)
        flags = np.stack([((p == y) == a) & ((tp == y) == b)
                          for a, b in [(1,1), (1,0), (0,1), (0,0)]], axis=1)
        counts = np.stack([flags[y == i].sum(0) for i in range(10)])
        np.testing.assert_array_equal(counts.sum(1), np.bincount(y))
        print('Both right / scratch only / transfer only / both wrong:', counts.sum(0))
        print('Difference in correct predictions by class:', counts[:,2] - counts[:,1])
        with (OUT / 'paired_comparison.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['类别', '均正确', '仅随机初始化正确', '仅预训练正确', '均错误', '预训练净增正确数'])
            for label, row in zip(NAMES + ['合计'], [*counts, counts.sum(0)]):
                writer.writerow([label, *row, row[2]-row[1]])
        curves(True)


if __name__ == '__main__':
    main()

