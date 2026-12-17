"""读取已完成的训练记录，显示并截取本实验窗口（Windows，Pillow 12）。"""
import csv
import ctypes
from pathlib import Path
import sys
import tkinter as tk
from PIL import Image, ImageGrab, ImageTk

ROOT = Path(__file__).resolve().parent
OUT, IMG = ROOT / 'result', ROOT / 'img'


def metrics(group):
    with (OUT / f'{group}_metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r['epoch']) for r in rows] == list(range(1, 11))
    return rows


def summary_text():
    lines = (OUT / 'main_summary.txt').read_text().splitlines()
    keep = [s for s in lines if 'BasicBlock' in s or 'AvgPool' in s or 'Linear' in s]
    return '\n'.join([lines[1], *lines[3:7], *keep,
                      next(s for s in lines if s.startswith('Trainable params:'))])


def comparison():
    lines = ['              Random  /  lr 0.001       ImageNet  /  lr 0.0001',
             'Epoch         Test CE    Accuracy        Test CE    Accuracy']
    for a, b in zip(metrics('scratch'), metrics('transfer')):
        lines.append(f"{int(a['epoch']):>3}/10         {float(a['test_loss']):.4f}"
                     f"      {float(a['accuracy']):.2%}          {float(b['test_loss']):.4f}"
                     f"      {float(b['accuracy']):.2%}")
    return '\n'.join(lines)


PAGES = {
    '01_summary': ('torchsummary   /   ResNet-18   ·   关键层输出', summary_text),
    '02_training': ('主实验   /   训练与测试日志', lambda: (OUT / 'main_log.txt').read_text().strip()),
    '03_curves': ('主实验   /   测试损失与准确率', OUT / 'resnet18_loss_acc.png'),
    '04_confusion': ('主实验   /   第 10 轮混淆矩阵', OUT / 'resnet18_confusion_matrix.png'),
    '05_samples': ('错分样本   /   真实类别 → 预测类别', OUT / 'mistakes.png'),
    '06_comparison': ('迁移学习对照   /   同一组 1,000 张测试图像', comparison),
    '07_curves': ('迁移学习对照   /   逐轮测试结果', OUT / 'resnet18_loss_acc_comparison.png'),
}


def capture(names):
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    IMG.mkdir(exist_ok=True)
    root = tk.Tk()
    root.overrideredirect(True)
    root.configure(bg='#d6e1e6', padx=2, pady=2)
    root.geometry('+30+55')
    root.title('实验七 · ResNet-18')
    bar = tk.Label(root, font=('Microsoft YaHei', -25, 'bold'), bg='#193851',
                   fg='white', anchor='w', padx=22, pady=10)
    bar.pack(fill='x')
    body = tk.Label(root, bg='white', fg='#17344d', font=('Consolas', -28),
                    justify='left', padx=24, pady=14, bd=0)
    body.pack(fill='both', expand=True)
    try:
        for name in names:
            title, source = PAGES[name]
            bar.configure(text=title)
            if callable(source):
                body.configure(text=source(), image='')
            else:
                with Image.open(source) as img:
                    body.pic = ImageTk.PhotoImage(img)
                body.configure(image=body.pic, text='')
            root.update_idletasks()
            root.update()
            root.after(320)
            root.update()
            # 仅截取本进程窗口，不包含桌面或其他应用。
            shot = ImageGrab.grab(window=root.winfo_id())
            assert shot.size == (root.winfo_width(), root.winfo_height())
            assert shot.getpixel((8, 8)) == (25, 56, 81), '结果窗口未正确绘制'
            shot = shot.crop((0, body.winfo_y(), shot.width, shot.height))
            shot.save(IMG / (name + '.png'))
            print(name, shot.size)
    finally:
        root.destroy()


if __name__ == '__main__':
    capture(sys.argv[1:] or list(PAGES))
