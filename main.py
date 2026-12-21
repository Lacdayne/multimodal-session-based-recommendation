# Training entry point for next-item ranking.

import argparse
import pickle
import time
import os

import torch
torch.backends.cudnn.benchmark = True
import numpy as np

from util import Data, split_validation, init_seed
from model import *

# ===== args =====
parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default='Cell_Phones_and_Accessories',
                    help='dataset name: Office_Products/Grocery_and_Gourmet_Food/Cell_Phones_and_Accessories/Clothing_Shoes_and_Jewelry/Home_and_Kitchen/Sports_and_Outdoors')
parser.add_argument('--epoch', type=int, default=100, help='number of epochs to train for')
parser.add_argument('--batchSize', type=int, default=100, help='input batch size')
parser.add_argument('--embSize', type=int, default=64, help='embedding size')
parser.add_argument('--imgEmbSize', type=int, default=64, help='image embedding size')
parser.add_argument('--textEmbSize', type=int, default=64, help='text embedding size')
parser.add_argument('--featureEmbSize', type=int, default=64, help='feature embedding size')
parser.add_argument('--layer', type=float, default=6, help='number of stacked layers (will be cast to int)')
parser.add_argument('--num_heads', type=int, default=4, help='number of attention heads')
parser.add_argument('--feature_num', type=int, default=4, help='the number of generated features')
parser.add_argument('--l2', type=float, default=1e-5, help='l2 penalty')
parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
parser.add_argument('--num_negatives', type=int, default=100, help='the number of negatives')
parser.add_argument('--lam', type=float, default=0.01, help='ssl task magnitude')
parser.add_argument('--filter', type=bool, default=False, help='filter incidence matrix')

opt = parser.parse_args()

# ===== map dataset_base for *_mini / *_light =====
opt.dataset_base = opt.dataset
for _suf in ["_mini", "_light"]:
    if opt.dataset_base.endswith(_suf):
        opt.dataset_base = opt.dataset_base[:-len(_suf)]

# layer must be int
opt.layer = int(opt.layer)

print(opt)

# set GPU (if available)
if torch.cuda.is_available():
    torch.cuda.set_device(0)


def infer_n_node_n_price_from_pickle(train_tuple):
    # train_tuple format:
    # 0:id_seq, 1:price_seq, 2:cate_seq, 3:price_list, 4:cate_list, 5:targets
    price_list = train_tuple[3]
    cate_list = train_tuple[4]

    # item ids start from 1, index 0 is padding
    n_node = len(price_list) - 1

    # IMPORTANT:
    # The price branch needs one score per candidate item.
    # so n_price must match n_node, not max(price_bin)+1
    n_price = len(price_list) - 1

    # category embedding is indexed by category ids
    n_category = max(cate_list) + 1 if len(cate_list) > 0 else 0

    return n_node, n_price, n_category


def infer_n_category(dataset_base: str) -> int:
    # keep original categories from repo settings
    if dataset_base == 'Grocery_and_Gourmet_Food':
        return 665
    elif dataset_base == 'Cell_Phones_and_Accessories':
        return 48
    elif dataset_base == 'Sports_and_Outdoors':
        return 1259
    elif dataset_base == 'Office_Products':
        # if your repo supports this dataset, fill the true value; else keep 0
        return 0
    elif dataset_base == 'Clothing_Shoes_and_Jewelry':
        return 0
    elif dataset_base == 'Home_and_Kitchen':
        return 0
    else:
        return 0


def main():
    print('TIME_MARK_MAIN_START')
    t_main = time.time()

    # ===== load pickles (must be inside main) =====
    train_path = os.path.join('./datasets', opt.dataset, 'train.txt')
    test_path = os.path.join('./datasets', opt.dataset, 'test.txt')

    train_data = pickle.load(open(train_path, 'rb'))
    test_data = pickle.load(open(test_path, 'rb'))

    # ===== infer sizes from the actual data (works for _mini/_light) =====
    n_node, n_price, n_category = infer_n_node_n_price_from_pickle(train_data)

    print(f"[infer] dataset={opt.dataset} base={opt.dataset_base} n_node={n_node} n_price={n_price} n_category={n_category}")

    # ===== build Data objects =====
    print('TIME_MARK_BEFORE_TRAIN_DATA', time.time() - t_main)
    train_data = Data(train_data, shuffle=True, n_node=n_node, n_price=n_price)
    print('TIME_MARK_AFTER_TRAIN_DATA', time.time() - t_main)
    test_data = Data(test_data, shuffle=False, n_node=n_node, n_price=n_price)

    # ===== model =====
    model = trans_to_cuda(Beyond(
        price_list=train_data.price_list,
        category_list=train_data.cate_list,
        n_node=n_node,
        n_price=n_price,
        n_category=n_category,
        lr=opt.lr,
        layers=opt.layer,
        feature_num=opt.feature_num,
        l2=opt.l2,
        lam=opt.lam,
        dataset=opt.dataset,
        num_heads=opt.num_heads,
        emb_size=opt.embSize,
        img_emb_size=opt.imgEmbSize,
        text_emb_size=opt.textEmbSize,
        feature_emb_size=opt.featureEmbSize,
        batch_size=opt.batchSize,
        num_negatives=opt.num_negatives
    ))

    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "best_model_gorcery.pth")

    #if os.path.exists(model_path):
       # model.load_state_dict(torch.load(model_path))
       # print("Loaded previous trained model")

    # ===== training loop (keep original style) =====
    top_K = [1, 5, 10, 20]
    best_results = {}
    for K in top_K:
        best_results['epoch%d' % K] = [0, 0, 0]
        best_results['metric%d' % K] = [0, 0, 0]
#
    best_hit10 = -1
    best_mrr10 = -1
    best_ndcg10 = -1

    best_hit10_path = os.path.join(output_dir, "best_hit10_grocery.pth")
    best_mrr10_path = os.path.join(output_dir, "best_mrr10_grocery.pth")
    best_ndcg10_path = os.path.join(output_dir, "best_ndcg10_grocery.pth")

    for epoch in range(opt.epoch):
        print('-------------------------------------------------------')
        print('epoch: ', epoch)
        metrics, total_loss = train_test(model, train_data, test_data)

        # convert về %
        for K in top_K:
            metrics['hit%d' % K] = np.mean(metrics['hit%d' % K]) * 100
            metrics['mrr%d' % K] = np.mean(metrics['mrr%d' % K]) * 100
            metrics['ndcg%d' % K] = np.mean(metrics['ndcg%d' % K]) * 100

        hit10 = metrics['hit10']
        mrr10 = metrics['mrr10']
        ndcg10 = metrics['ndcg10']

        if hit10 > best_hit10:
            best_hit10 = hit10
            torch.save(model.state_dict(), best_hit10_path)
            print(f"Saved BEST Hit@10 model at epoch {epoch}: {best_hit10:.4f}")

        if mrr10 > best_mrr10:
            best_mrr10 = mrr10
            torch.save(model.state_dict(), best_mrr10_path)
            print(f"Saved BEST MRR@10 model at epoch {epoch}: {best_mrr10:.4f}")

        if ndcg10 > best_ndcg10:
            best_ndcg10 = ndcg10
            torch.save(model.state_dict(), best_ndcg10_path)
            print(f"Saved BEST NDCG@10 model at epoch {epoch}: {best_ndcg10:.4f}")

        for K in top_K:
            if best_results['metric%d' % K][0] < metrics['hit%d' % K]:
                best_results['metric%d' % K][0] = metrics['hit%d' % K]
                best_results['epoch%d' % K][0] = epoch
            if best_results['metric%d' % K][1] < metrics['mrr%d' % K]:
                best_results['metric%d' % K][1] = metrics['mrr%d' % K]
                best_results['epoch%d' % K][1] = epoch
            if best_results['metric%d' % K][2] < metrics['ndcg%d' % K]:
                best_results['metric%d' % K][2] = metrics['ndcg%d' % K]
                best_results['epoch%d' % K][2] = epoch

        print(metrics)
        print('P@1\tP@5\tM@5\tN@5\tP@10\tM@10\tN@10\tP@20\tM@20\tN@20\t')
        print("%.2f\t %.2f\t %.2f\t %.2f\t %.2f\t %.2f\t %.2f\t %.2f\t %.2f\t %.2f" % (
            best_results['metric1'][0], best_results['metric5'][0], best_results['metric5'][1],
            best_results['metric5'][2], best_results['metric10'][0], best_results['metric10'][1],
            best_results['metric10'][2], best_results['metric20'][0], best_results['metric20'][1],
            best_results['metric20'][2]))
        print("%d\t %d\t %d\t %d\t %d\t %d\t %d\t %d\t %d\t %d" % (
            best_results['epoch1'][0], best_results['epoch5'][0], best_results['epoch5'][1],
            best_results['epoch5'][2], best_results['epoch10'][0], best_results['epoch10'][1],
            best_results['epoch10'][2], best_results['epoch20'][0], best_results['epoch20'][1],
            best_results['epoch20'][2]))
        
#
        for K in top_K:
            metrics['hit%d' % K] = np.mean(metrics['hit%d' % K]) * 100
            metrics['mrr%d' % K] = np.mean(metrics['mrr%d' % K]) * 100
            metrics['ndcg%d' % K] = np.mean(metrics['ndcg%d' % K]) * 100

            if best_results['metric%d' % K][0] < metrics['hit%d' % K]:
                best_results['metric%d' % K][0] = metrics['hit%d' % K]
                best_results['epoch%d' % K][0] = epoch
            if best_results['metric%d' % K][1] < metrics['mrr%d' % K]:
                best_results['metric%d' % K][1] = metrics['mrr%d' % K]
                best_results['epoch%d' % K][1] = epoch
            if best_results['metric%d' % K][2] < metrics['ndcg%d' % K]:
                best_results['metric%d' % K][2] = metrics['ndcg%d' % K]
                best_results['epoch%d' % K][2] = epoch

        print(metrics)
        print('P@1\tP@5\tM@5\tN@5\tP@10\tM@10\tN@10\tP@20\tM@20\tN@20\t')
        print("%.2f\t %.2f\t %.2f\t %.2f\t %.2f\t %.2f\t %.2f\t %.2f\t %.2f\t %.2f" % (
            best_results['metric1'][0], best_results['metric5'][0], best_results['metric5'][1],
            best_results['metric5'][2], best_results['metric10'][0], best_results['metric10'][1],
            best_results['metric10'][2], best_results['metric20'][0], best_results['metric20'][1],
            best_results['metric20'][2]))
        print("%d\t %d\t %d\t %d\t %d\t %d\t %d\t %d\t %d\t %d" % (
            best_results['epoch1'][0], best_results['epoch5'][0], best_results['epoch5'][1],
            best_results['epoch5'][2], best_results['epoch10'][0], best_results['epoch10'][1],
            best_results['epoch10'][2], best_results['epoch20'][0], best_results['epoch20'][1],
            best_results['epoch20'][2]))


if __name__ == '__main__':
    main()
