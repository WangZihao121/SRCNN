# 导入必要的库
import argparse  # 用于解析命令行参数
import os        # 文件路径操作
import copy      # 深拷贝模型权重

import torch
from torch import nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.utils.data.dataloader import DataLoader
from tqdm import tqdm  # 显示训练进度条

# 导入自定义模块
from models import SRCNN  # SRCNN模型定义
from datasets import TrainDataset, EvalDataset  # 训练和评估数据集类
from utils import AverageMeter, calc_psnr  # 工具函数：平均值计算器和PSNR计算

# 主程序入口
if __name__ == '__main__':
    # 设置命令行参数
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-file', type=str, required=True)  # 训练数据路径
    parser.add_argument('--eval-file', type=str, required=True)   # 验证数据路径
    parser.add_argument('--outputs-dir', type=str, required=True) # 输出模型保存路径
    parser.add_argument('--scale', type=int, default=3)           # 放大倍数
    parser.add_argument('--lr', type=float, default=1e-4)         # 学习率
    parser.add_argument('--batch-size', type=int, default=16)     # 批大小
    parser.add_argument('--num-epochs', type=int, default=400)    # 训练轮数
    parser.add_argument('--num-workers', type=int, default=8)     # 数据加载线程数
    parser.add_argument('--seed', type=int, default=123)          # 随机种子
    args = parser.parse_args()

    # 创建输出目录，按 scale 命名子文件夹
    args.outputs_dir = os.path.join(args.outputs_dir, 'x{}'.format(args.scale))
    if not os.path.exists(args.outputs_dir):
        os.makedirs(args.outputs_dir)

    # 启用 cudnn 加速
    cudnn.benchmark = True
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')  # 自动选择 GPU 或 CPU

    # 设置随机种子，随机种子确定会导致生成的随机数也确定，这保证结果可复现。
    #伪随机
    #随机数的引入会影响模型参数初始值（如 nn.Linear、nn.Conv2d 等）
    torch.manual_seed(args.seed)

    # 初始化模型并移动到设备
    model = SRCNN().to(device)
    criterion = nn.MSELoss()  # 损失函数为均方误差
    optimizer = optim.Adam([
        {'params': model.conv1.parameters()},
        {'params': model.conv2.parameters()},
        {'params': model.conv3.parameters(), 'lr': args.lr * 0.1}  # conv3 使用较小学习率
    ], lr=args.lr)

    # 加载训练数据集
    train_dataset = TrainDataset(args.train_file)
    train_dataloader = DataLoader(dataset=train_dataset,
                                  batch_size=args.batch_size,
                                  shuffle=True,
                                  num_workers=args.num_workers,
                                  pin_memory=True,
                                  drop_last=True)   #丢掉最后不足一个batch的数据              #FSRCNN中没有设置drop_last=True

    # 加载验证数据集
    eval_dataset = EvalDataset(args.eval_file)
    eval_dataloader = DataLoader(dataset=eval_dataset, batch_size=1)

    # 初始化最佳模型参数记录
    best_weights = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_psnr = 0.0

    # 开始训练循环
    for epoch in range(args.num_epochs):
        model.train()
        epoch_losses = AverageMeter()  # 用于记录每轮平均损失

        # tqdm 显示训练进度条
        with tqdm(total=(len(train_dataset) - len(train_dataset) % args.batch_size)) as t:
            t.set_description('epoch: {}/{}'.format(epoch, args.num_epochs - 1))

            for data in train_dataloader:
                inputs, labels = data
                inputs = inputs.to(device)
                labels = labels.to(device)

                preds = model(inputs)  # 前向传播
                loss = criterion(preds, labels)  # 计算损失

                epoch_losses.update(loss.item(), len(inputs))  # 更新平均损失

                optimizer.zero_grad()
                loss.backward()  # 反向传播
                optimizer.step()  # 参数更新

                t.set_postfix(loss='{:.6f}'.format(epoch_losses.avg))  # 显示当前平均损失
                t.update(len(inputs))

        # 保存当前轮次模型
        torch.save(model.state_dict(), os.path.join(args.outputs_dir, 'epoch_{}.pth'.format(epoch)))

        # 模型评估阶段
        model.eval()
        epoch_psnr = AverageMeter()  # 用于记录每轮平均 PSNR

        for data in eval_dataloader:
            inputs, labels = data
            inputs = inputs.to(device)
            labels = labels.to(device)

            with torch.no_grad():
                preds = model(inputs).clamp(0.0, 1.0)  # 推理并限制输出范围

            epoch_psnr.update(calc_psnr(preds, labels), len(inputs))  # 计算并更新 PSNR

        print('eval psnr: {:.2f}'.format(epoch_psnr.avg))

        # 如果当前 PSNR 更好，则更新最佳模型
        if epoch_psnr.avg > best_psnr:
            best_epoch = epoch
            best_psnr = epoch_psnr.avg
            best_weights = copy.deepcopy(model.state_dict())

    # 输出最佳轮次和 PSNR，并保存最佳模型
    print('best epoch: {}, psnr: {:.2f}'.format(best_epoch, best_psnr))
    torch.save(best_weights, os.path.join(args.outputs_dir, 'best.pth'))
