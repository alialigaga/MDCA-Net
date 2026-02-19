"""
知识蒸馏后的预测代码

"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = '0'
import csv
import segmentation_models_pytorch as smp
import math
import torch
from PIL import Image
import numpy as np
import time
import argparse
import datetime
import multiprocessing
import collections
from torchvision.transforms import transforms
from models.newmodelV9 import MyModel as seg




def yuce_oneimg(args):
    ## 冻住backbone微调得到权重后的预测代码，整张图片预测，适合UNEt等，不适合Swin transformer
    # Create file
    output_dir = os.path.join(args.savepathdir, args.model + "/")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    csv_dir = os.path.join(args.csvdir, args.model + "/")
    if not os.path.exists(csv_dir):
        os.makedirs(csv_dir)
    # 定义模型和优化器
    model = seg()
    model.eval()
    model = model.cuda()
    # 模型参数读取
    checkpoint_dir = args.checkpointdir + args.checkpoint
    checkpoint = torch.load(checkpoint_dir)

    new_state_dict = collections.OrderedDict()
    for k, v in checkpoint['state_dict'].items():
        name = k[6:]  # remove module.
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict)

    # model.load_state_dict(checkpoint['state_dict'])

    data_transform = transforms.Compose([
        transforms.ToTensor(),
        # transforms.Resize(224),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])

    start_time = time.time()
    # import image
    for root, dir, files in os.walk(args.testpath):
        for file in files:
            _image = os.path.join(args.testpath, file)
            image1 = Image.open(_image).convert('RGB')

            # 预测
            image1 = data_transform(image1)
            image1 = image1.unsqueeze(0)  # 在a的第0维增加一个维度
            image1 = image1.cuda()
            output = model(image1)
            pred = torch.argmax(output, 1)
            pred = pred.cpu().data.numpy()
            predict = pred.squeeze(0)

            # 将不敢兴趣的区域像素设置成255(白色)
            predict[predict == 0] = 255
            # 将前景对应的像素值改成0(黑色)
            predict[predict == 1] = 0
            image2 = Image.fromarray(np.uint8(predict))

            total_time = time.time() - start_time
            total_time_str = str(datetime.timedelta(seconds=int(total_time)))
            print("predicted time {}".format(total_time_str))
            # 保存预测图片
            image2.save(output_dir + str(file[:-4]) + ".png")


def writeCsv(list, name):
    with open(name + ".csv", "w", newline='\n') as f:
        f_csv = csv.writer(f)
        f_csv.writerows(list)


def AUC(image, label):
    image = image.astype('uint8').astype('bool')
    label = label.astype('uint8').astype('bool')
    args = []
    result = {
        'SIZE': image.size,
        'TN': np.logical_and(image, label).sum(),  # 白色 255，True
        'TP': np.logical_and(~image, ~label).sum(),  # 黑色 0，False
        'FN': np.logical_and(image, ~label).sum(),
        'FP': np.logical_and(~image, label).sum(),
        'P': label.sum()
    }

    result["acc"] = (result["TP"] + result["TN"]) / result["SIZE"]

    if (result["TP"] + result["FP"]) == 0:
        result["pre"] = 0
    else:
        result["pre"] = result["TP"] / (result["TP"] + result["FP"])

    if (result["TP"] + result["FN"]) == 0:
        result["rec"] = 0
    else:
        result["rec"] = result["TP"] / (result["TP"] + result["FN"])

    if result["pre"] + result["rec"] == 0:
        result["f1"] = 0
    else:
        result["f1"] = 2 * result["pre"] * result["rec"] / (result["pre"] + result["rec"])

    # if math.sqrt(
    #         (result["TP"] + result["FP"]) * (result["TP"] + result["FN"]) * (result["TN"] + result["FP"]) * (
    #                 result["TN"] + result["FN"])) == 0:
    #     result["mcc"] = 0
    # else:
    #     result["mcc"] = (result["TP"] * result["TN"] - result["FP"] * result["FN"]) / math.sqrt(
    #         (result["TP"] + result["FP"]) * (result["TP"] + result["FN"]) * (result["TN"] + result["FP"]) * (
    #                 result["TN"] + result["FN"]))

    args.append(result["acc"])
    args.append(result["rec"])
    args.append(result["pre"])
    args.append(result["f1"])
    return args


def muti_thread_cacu(args, name, image_auc, tableImage2_AUC):
    for root, dir, files in os.walk(args.savepathdir):
        for file in files:
            label = Image.open(args.labelpath + str(file)).convert('L')
            img = Image.open(args.savepathdir + name + '/' + str(file)).convert('L')
            img_np = np.array(img)
            label_np = np.array(label)

            auc = AUC(img_np, label_np)
            # print(auc)
            image_auc.append(str(name) + "_" + str(file))
            image_auc += auc
            tableImage2_AUC.append(image_auc)
            image_auc = []
            # print(tableImage2_AUC)
    print("---------计算完毕----------")
    print("开始写入 Excel 文件...")
    csv_dir = os.path.join(args.csvdir + "/")
    writeCsv(tableImage2_AUC, csv_dir + str(name) + "/" + str(name) + "_" + str(args.epoch) + "_auc")


def all_func(args):
    image_auc = []
    pool = multiprocessing.Pool(processes=30)
    for name in os.listdir(os.path.join(args.savepathdir)):
        tableImage1_AUC = [['图片名称', 'Acc', 'Rec', 'Pre', 'F1'], ]
        pool.apply_async(muti_thread_cacu, (args, name, image_auc, tableImage1_AUC))
        print(str(name) + "任务添加")
    pool.close()
    pool.join()


def predicted():
    parser = argparse.ArgumentParser(description="preferentialFlow predicted")
    parser.add_argument('--model', type=str, default='proposedv7',
                        choices=['proposedv6', ])
    parser.add_argument('--testpath', type=str, default='/data3/smh/IRDM_phy_enhance/dataset_new/test/input/')
    parser.add_argument('--labelpath', type=str, default='/data3/pakho/AllCTImage/TuneData/ceshiji224/label/')
    parser.add_argument('--savepathdir', type=str, default='/data3/smh/mask_pred_newv41/')
    parser.add_argument('--checkpointdir', type=str, default='./output/proposedv9/test01/ckpts/')
    parser.add_argument('--csvdir', type=str, default='./output/proposedv9/test01/csvfile/')
    # parser.add_argument('--checkpoint', type=str, default='res34-unet-img2k-ep2000.ckpt')
    parser.add_argument('--checkpoint', type=str, default='miou_best_model.ckpt')
    parser.add_argument('--epoch', type=int, default='100')

    args = parser.parse_args()
    yuce_oneimg(args)
    # all_func(args)


if __name__ == '__main__':
    predicted()
