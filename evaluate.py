import math
import multiprocessing
import numpy as np
import tensorflow as tf
import random as rd
import heapq


def evaluate_one_user(items_all, pos_items_train, pos_items_test, rating, k):
    test_items_pool = rd.sample(
        list(items_all - set(pos_items_train) - set(pos_items_test)), 99
    ) + pos_items_test  # 用作测试集的物品池。
    items_scores = {item_id: rating[item_id] for item_id in test_items_pool}  # 字典推导式
    top_k_items = heapq.nlargest(k, items_scores, key=items_scores.get)
    for index, item_id in enumerate(top_k_items):
        if item_id in pos_items_test:
            return 1.0, math.log(2) / math.log(index + 2)
    return 0.0, 0.0


def model_evaluate(n_users, n_items, lam, E_Gr, E_Gs, E_Gv, E_Gt, train_items_of_user, test_items_of_user, k, n_cores):
    """模型评估。"""

    n_users = n_users  # 总用户数量。
    n_items = n_items  # 总物品数量。
    n_users_in_test = len(test_items_of_user.keys())  # 测试集中的用户数量。

    # 各图的输出张量，按用户特征，物品特征拆分。
    user_feature_Gr = E_Gr[:n_users]
    item_feature_Gr = E_Gr[n_users:]
    user_feature_Gs = E_Gs[:n_users]
    item_feature_Gs = E_Gs[n_users:n_users + n_items]
    user_feature_Gv = E_Gv[:n_users]
    img_feature_Gv = E_Gv[n_users:]
    if E_Gt is not None:
        user_feature_Gt = E_Gt[:n_users]
        text_feature_Gt = E_Gt[n_users:]

        # 分批次计算各图的评分，计算总评分矩阵。
        y = []
        batch_size_matmul = 1024  # 矩阵分块行数。
        for start in range(0, n_users, batch_size_matmul):
            end = min(start + batch_size_matmul, n_users)
            y_Gr = tf.matmul(user_feature_Gr[start:end], tf.transpose(item_feature_Gr))
            y_Gs = tf.matmul(user_feature_Gs[start:end], tf.transpose(item_feature_Gs))
            y_Gv = tf.matmul(user_feature_Gv[start:end], tf.transpose(img_feature_Gv))
            y_Gt = tf.matmul(user_feature_Gt[start:end], tf.transpose(text_feature_Gt))
            y.append(y_Gr + y_Gs + lam['lambda_V'] * y_Gv + lam['lambda_T'] * y_Gt)
        y = tf.concat(y, axis=0)
    else:
        # 分批次计算各图的评分，计算总评分矩阵。
        y = []
        batch_size_matmul = 1024  # 矩阵分块行数。
        for start in range(0, n_users, batch_size_matmul):
            end = min(start + batch_size_matmul, n_users)
            y_Gr = tf.matmul(user_feature_Gr[start:end], tf.transpose(item_feature_Gr))
            y_Gs = tf.matmul(user_feature_Gs[start:end], tf.transpose(item_feature_Gs))
            y_Gv = tf.matmul(user_feature_Gv[start:end], tf.transpose(img_feature_Gv))
            y.append(y_Gr + y_Gs + lam['lambda_V'] * y_Gv)
        y = tf.concat(y, axis=0)

    # 计算指标：命中率（Hit Ratio, HR@K）。
    pool = multiprocessing.Pool(n_cores)  # 创建进程池
    items_all = set(range(n_items))  # 所有物品的id集合。
    users_in_test = list(test_items_of_user.keys())  # 测试集中的用户集合
    batch_size_users = 32
    hit_sum = 0.0
    ndcg_sum = 0.0
    for start in range(0, n_users_in_test, batch_size_users):
        end = min(start + batch_size_users, n_users_in_test)
        user_batch = users_in_test[start:end]
        args = [(items_all, train_items_of_user[user_id], test_items_of_user[user_id], np.array(y[user_id]), k)
                for user_id in user_batch]
        results = pool.starmap(evaluate_one_user, args)
        hit_list_batch, ndcg_list_batch = zip(*results)
        hit_sum += sum(hit_list_batch)
        ndcg_sum += sum(ndcg_list_batch)

    HR_k = hit_sum / n_users_in_test
    NDCG_k = ndcg_sum / n_users_in_test
    pool.close()  # 关闭进程池
    pool.join()  # 进程同步

    # 计算指标：归一化折损累计增益（NDCG@K）。
    return HR_k, NDCG_k
