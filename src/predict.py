import os
from model import MV_CLIP
from transformers import CLIPProcessor
from torch.utils.data import DataLoader
import torch
from data_set import MyDataset
import argparse
from tqdm import tqdm
import json
import numpy as np
from sklearn import metrics


def predict(args, model, device, data, processor, pre = None):

    data_loader = DataLoader(data, batch_size=args.test_batch_size, collate_fn=MyDataset.collate_func,shuffle=False)
    n_correct, n_total = 0, 0
    t_targets_all, t_outputs_all = None, None

    model.eval()
    data = []
    image = []
    text = []
    logit = []
    with open(pre,'w',encoding='utf-8') as fout:
        with torch.no_grad():
            for i_batch, t_batch in enumerate(data_loader):
                text_list, image_list, label_list, id_list = t_batch
                image.extend(id_list)
                text.extend(text_list)
                inputs = processor(text=text_list, images=image_list, padding='max_length', truncation=True, max_length=args.max_len, return_tensors="pt").to(device)
                labels = torch.tensor(label_list).to(device)

                t_targets = labels
                loss, t_outputs = model(inputs,labels=labels)
                logit.extend(t_outputs.cpu().tolist())

                n_correct += (torch.argmax(t_outputs, -1) == t_targets).sum().item()
                n_total += len(t_outputs)

                if t_targets_all is None:
                    t_targets_all = t_targets
                    t_outputs_all = t_outputs
                else:
                    t_targets_all = torch.cat((t_targets_all, t_targets), dim=0)
                    t_outputs_all = torch.cat((t_outputs_all, t_outputs), dim=0)
        if pre != None:
            predict = torch.argmax(t_outputs_all, -1).cpu().numpy().tolist()
            label = t_targets_all.cpu().numpy().tolist()
            for image_, text_, label_, predict_, logi_ in zip(image, text,label, predict, logit):
                data.append({'image_id':image_, 'text':text_, 'label':label_, 'predict':predict_, 'logit':logi_}) 
        json.dump({'data': data}, fout)            
        
        acc = n_correct / n_total
        f1 = metrics.f1_score(t_targets_all.cpu(), torch.argmax(t_outputs_all, -1).cpu())
        precision =  metrics.precision_score(t_targets_all.cpu(),torch.argmax(t_outputs_all, -1).cpu())
        recall = metrics.recall_score(t_targets_all.cpu(),torch.argmax(t_outputs_all, -1).cpu())
        f1_ = metrics.f1_score(t_targets_all.cpu(), torch.argmax(t_outputs_all, -1).cpu(), labels=[0, 1],average='macro')
        precision_ =  metrics.precision_score(t_targets_all.cpu(),torch.argmax(t_outputs_all, -1).cpu(), labels=[0, 1],average='macro')
        recall_ = metrics.recall_score(t_targets_all.cpu(),torch.argmax(t_outputs_all, -1).cpu(), labels=[0, 1],average='macro')
        print("test_acc is {}, macro_test_f1 is {}, macro_test_precision is {}, macro_test_recall is {}, micro_test_f1 is {}, micro_test_precision is {}, micro_test_recall is {}".format(acc, f1_, precision_, recall_, f1, precision, recall))



def set_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='0', type=str, help='device number')
    parser.add_argument('--max_len', type=int, default=77, help='max length of text')
    parser.add_argument('--text_size', default=512, type=int, help='text hidden size')
    parser.add_argument('--image_size', default=768, type=int, help='image hidden size')
    parser.add_argument('--dropout_rate', default=0.5, type=float, help='dropout rate')
    parser.add_argument('--label_number', type=int, default=2, help='number of classification labels')
    parser.add_argument('--test_batch_size', type=int, default=8, help='batch size for text phase')
    parser.add_argument('--model_path', type=str, default="../output_dir/MV_CLIP", help='save model dpath')
    parser.add_argument('--save_file', type=str, default="result.json", help='save result path')
    parser.add_argument('--text_name', default='text_json_final', type=str, help='the text data folder name')
    parser.add_argument('--layers', default=3, type=int, help='number of layers of transformers')
    parser.add_argument('--simple_linear', default=False, type=bool, help='linear implementation choice')
    parser.add_argument('--mib_mode', default='none', choices=['none', 'fuse', 'multiview', 'emib', 'lmib', 'cmib'],
                        help='information bottleneck mode used by the checkpoint')
    parser.add_argument('--mib_dim', default=64, type=int, help='latent dimension for information bottleneck')
    parser.add_argument('--mib_beta', default=1e-5, type=float, help='weight of information bottleneck KL loss')
    parser.add_argument('--mib_loss_weight', default=0.1, type=float, help='weight of the whole information bottleneck branch')
    parser.add_argument('--mib_aux_weight', default=0.2, type=float, help='weight of unimodal auxiliary bottleneck losses')
    parser.add_argument('--mib_score_weight', default=0.0, type=float, help='weight of MIB prediction branch in final score')
    parser.add_argument('--mib_warmup_ratio', default=0.1, type=float, help='ratio of training steps used to warm up MIB loss')
    return parser.parse_args()


def main():
    args = set_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    device = torch.device("cuda" if torch.cuda.is_available() and int(args.device) >= 0 else "cpu")

    processor = CLIPProcessor.from_pretrained("../clip_model")
    model = MV_CLIP(args)

    test_data = MyDataset(mode='test', text_name=args.text_name, limit=None)

    model.load_state_dict(torch.load(os.path.join(args.model_path, "model.pt"), map_location="cpu"))
    model.to(device)
    model.eval()

    predict(args, model, device, test_data, processor, pre=args.save_file)


if __name__ == '__main__':
    main()
