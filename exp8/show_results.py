"""读取已完成的训练记录，显示并截取本实验窗口（Windows，Pillow 12）。"""
import csv
import ctypes
from pathlib import Path
import sys
import tkinter as tk
from PIL import Image, ImageGrab, ImageTk

ROOT = Path(__file__).resolve().parent
OUT, IMG = ROOT / 'result', ROOT / 'img'


def train_log():
    with (OUT / 'metrics.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==20
    header = 'Epoch    Last batch    Train MSE    Test MSE'
    lines = [header + '     |     ' + header]
    def entry(row):
        return (f"{int(row['epoch']):3d}/20     {float(row['last_batch_mse']):.6f}"
                f"      {float(row['train_mse']):.6f}    {float(row['test_mse']):.6f}")
    for a, b in zip(rows[:10],rows[10:]):
        lines.append(entry(a) + '     |     ' + entry(b))
    return chr(10).join(lines)


PAGES = {
    '01_model': ('网络结构', lambda: (OUT / 'model.txt').read_text().strip()),
    '02_training': ('20 轮训练记录', train_log),
    '03_curves': ('训练与测试误差', OUT / 'curves.png'),
    '04_reconstruction': ('训练集原图与重建图', OUT / 'reconstruction.png'),
    '05_progress': ('固定测试样本的重建过程', OUT / 'progress.png'),
    '06_by_digit': ('分数字统计测试误差', OUT / 'by_digit.png'),
    '07_error_maps': ('同一数字的不同写法', OUT / 'error_maps.png'),
}


def capture(names):
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    IMG.mkdir(exist_ok=True)
    root = tk.Tk()
    root.overrideredirect(True)
    root.configure(bg='#d6e1e6', padx=2, pady=2)
    root.geometry('+30+55')
    root.title('实验八 · Autoencoder')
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
            shot = shot.crop((body.winfo_x(), body.winfo_y(),
                              body.winfo_x()+body.winfo_width(), body.winfo_y()+body.winfo_height()))
            shot.save(IMG / (name + '.png'))
            print(name, shot.size)
    finally:
        root.destroy()


if __name__ == '__main__':
    capture(sys.argv[1:] or list(PAGES))
