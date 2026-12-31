"""用保存的权重复核所有测试误差，绘制报告用图。"""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets, transforms
from autoencoder import DATA, OUT, Autoencoder, IndexedMNIST, reconstruct

plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':13,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#a3b7c2','axes.labelcolor':'#1b3850',
                     'text.color':'#193852','xtick.color':'#405666','ytick.color':'#405666'})
NAVY, TEAL, AMBER = '#205782','#00776b','#b34b12'


def save(fig, name):
    fig.savefig(OUT / name, dpi=130, bbox_inches='tight', pad_inches=.13)
    plt.close(fig)


def curves(history):
    fig, ax = plt.subplots(figsize=(10,3.8))
    for field,label,color,style in [('train_mse','训练集整轮平均',NAVY,'o-'),
                                    ('test_mse','测试集轮末评估',AMBER,'s--')]:
        ax.plot(history['epoch'],history[field],style,color=color,label=label,
                lw=2.1,markersize=5.6,markeredgecolor='white',markeredgewidth=.6)
    ax.set(xlabel='训练轮次',ylabel='平均每像素 MSE',xticks=range(1,21),ylim=(0,.041))
    ax.legend(frameon=False,loc='upper right')
    ax.grid(axis='y',color='#dae4e9')
    ax.margins(x=.025)
    save(fig,'curves.png')


def grid(rows, titles, name, error=False):
    m,n=len(rows),len(titles)
    fig,axs=plt.subplots(m,n,figsize=(n*1.75,m*1.75))
    fig.subplots_adjust(wspace=.09,hspace=.09)
    for i,(label,x) in enumerate(rows):
        for j,im in enumerate(x):
            ax=axs[i,j]
            ax.imshow(im.reshape(28,28),vmin=0,vmax=1,interpolation='nearest',
                      cmap='inferno' if error and i==m-1 else 'gray')
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i==0:
                ax.set_title(titles[j],fontsize=13,pad=9)
            if j==0:
                ax.set_ylabel(label,rotation=0,ha='right',va='center',labelpad=9,fontsize=14)
    save(fig,name)


def grouped_errors(labels,errors,x,pred):
    groups=[np.where(labels==d)[0] for d in range(10)]
    means=np.array([errors[ids].mean() for ids in groups])
    with (OUT/'by_digit.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['digit','count','mean_mse','median_mse'])
        for d,ids in enumerate(groups):
            writer.writerow([d,len(ids),means[d],np.median(errors[ids])])
    fig,ax=plt.subplots(figsize=(10,3.0))
    colors=[TEAL if d==means.argmin() else AMBER if d==means.argmax() else NAVY for d in range(10)]
    bars=ax.bar(range(10),means,width=.68,color=colors)
    ax.bar_label(bars,fmt='%.5f',fontsize=11,padding=3)
    ax.set(xticks=range(10),ylabel='平均每像素 MSE',ylim=(0,means.max()*1.19))
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dae4e9')
    ax.margins(x=.018)
    save(fig,'by_digit.png')
    # 取平均误差最高的一类，按同类样本 MSE 排名展示第 10、50、90、99 百分位附近的样本。
    ids=groups[means.argmax()]
    ordered=ids[np.argsort(errors[ids])]
    pct=np.array([10,50,90,99])
    chosen=ordered[np.rint(pct/100*(len(ids)-1)).astype(int)]
    original,decoded=x[chosen],pred[chosen]
    grid([('原图',original),('重建',decoded),('绝对误差',np.abs(original-decoded))],
         [f'#{k}\n{errors[k]:.5f}' for k in chosen],'error_maps.png',True)
    np.savetxt(OUT/'selected.csv',np.c_[pct,chosen,labels[chosen],errors[chosen]],
               fmt=['%d','%d','%d','%.9f'],delimiter=',',header='percentile,index,digit,mse',comments='')


def main():
    history=np.genfromtxt(OUT/'metrics.csv',delimiter=',',names=True)
    np.testing.assert_array_equal(history['epoch'],np.arange(1,21))
    model=Autoencoder()
    model.load_state_dict(torch.load(OUT/'autoencoder.pt',map_location='cpu',weights_only=True))
    test=datasets.MNIST(DATA,train=False,download=True)
    train=IndexedMNIST(DATA,train=True,transform=transforms.ToTensor(),download=True)
    samples=np.load(OUT/'samples.npz')
    inputs=test.data.flatten(1).float()/255
    predicted=reconstruct(model,inputs).numpy()
    x=inputs.numpy()
    records=np.genfromtxt(OUT/'test_errors.csv',delimiter=',',names=True)
    np.testing.assert_array_equal(records['test_index'],np.arange(10000))
    np.testing.assert_array_equal(records['digit'],test.targets.numpy())
    errors=records['mse']
    np.testing.assert_allclose(errors,np.mean((predicted-x)**2,axis=1),atol=1e-7)
    np.testing.assert_allclose(errors.mean(),history['test_mse'][-1],atol=1e-10)
    np.testing.assert_allclose(samples['test_epoch_20'],predicted[:5],atol=2e-5)
    # CPU 和 GPU 的浮点除法有舍入差异，先还原到原始 8 位灰度再逐像素比较。
    np.testing.assert_array_equal(np.rint(samples['test_original']*255),test.data[:5].flatten(1).numpy())
    np.testing.assert_allclose(samples['test_original'],x[:5],rtol=0,atol=1e-7)
    ids=samples['train_ids']
    tr=torch.stack([train[i][0].flatten() for i in ids])
    np.testing.assert_array_equal(samples['train_original'],tr.numpy())
    np.testing.assert_allclose(samples['train_reconstruction'],reconstruct(model,tr).numpy(),atol=2e-5)
    print('CPU verification passed for all 10,000 test images and 5 training examples.')
    curves(history)
    grid([('原图',samples['train_original']),('重建',samples['train_reconstruction'])],
         [f'#{i}' for i in ids],'reconstruction.png')
    rows=[('原图',x[:5])]
    for epoch in (1,5,20):
        out=samples[f'test_epoch_{epoch}']
        rows.append((f'第 {epoch} 轮',out))
        print('Epoch',epoch,'first five test errors:',((out-x[:5])**2).mean(1))
    grid(rows,[f'#{k}' for k in range(5)],'progress.png')
    grouped_errors(test.targets.numpy(),errors,x,predicted)


if __name__=='__main__':
    main()
