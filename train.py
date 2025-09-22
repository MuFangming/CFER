import os
import multiprocessing
import tensorflow as tf
from tensorflow import keras
from load_data import Data
import my_model, my_model_Taobao
from loss import model_loss
from evaluate import model_evaluate


def train():
    """模型训练入口"""

    # 动态分配 GPU 显存
    os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"

    # 启用所有能检测到的gpu
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
                print(f'GPU: {gpu} 启用成功')
        except RuntimeError as e:
            print("Failed to set memory growth:", e)

    # 启用 cpu 核心数
    n_cores = multiprocessing.cpu_count() // 2

    # 训练过程超参数
    n_epoch = 1500  # 训练轮数
    batch_size = 2048  # 批大小
    lr = 1.1e-4  # 学习率
    lam_1 = {'lambda_V': 0.2, 'lambda_T': 1.0}  # 各图上的评分系数
    lam_2 = {'lambda_cf': 1.0, 'lambda_disentangled': 0.001}  # 损失函数系数
    block_size = 9  # 解纠缠时，特征向量分块大小
    k = 5  # top_k 推荐列表长度

    # 加载数据集
    data_name = 'Taobao'
    data = Data(path='Data/' + data_name, batch_size=batch_size)
    data.print_statistics()
    norm_adj_mat, norm_adj_mat_all = data.get_adj_mat()  # 邻接矩阵

    # 创建模型实例
    if data_name == 'amazon-beauty' or data_name == 'Art':
        model = my_model.MyModel(data.n_users, data.n_items, data.n_entity, norm_adj_mat, norm_adj_mat_all, data.imageFeaMatrix, data.textFeatMatrix)
    elif data_name == 'Taobao':
        lam_1['lambda_V'] = 0.225
        block_size = 5
        model = my_model_Taobao.MyModel(data.n_users, data.n_items, data.n_entity, norm_adj_mat, norm_adj_mat_all, data.imageFeaMatrix)
    else:
        raise ValueError('The dataset name is incorrect. It does not belong to any of amazon-beauty, Art, or Taobao.')

    # 创建训练优化器
    optimizer = keras.optimizers.Adam(learning_rate=lr)

    # 进行训练
    res_all = list()  # 训练结果记录（每轮）
    for epoch in range(n_epoch):
        for user_batch, pos_item_batch, neg_item_batch, item_batch, pos_entity_batch, neg_entity_batch in data:

            # 记录计算
            with tf.GradientTape() as tape:
                E_Gr, E_Gs, E_Gv, E_Gt, E_Gr_cf, E_Gs_cf, E_Gv_cf, E_Gt_cf = model(inputs=(user_batch, pos_item_batch, neg_item_batch))  # 模型特征输出
                loss = model_loss(
                    data.n_users, data.n_items, block_size, lam_2,
                    user_batch, pos_item_batch, neg_item_batch,
                    item_batch, pos_entity_batch, neg_entity_batch,
                    E_Gr, E_Gs, E_Gv, E_Gt, E_Gr_cf, E_Gs_cf, E_Gv_cf, E_Gt_cf
                )

            # 计算梯度，反向传播
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))

            # 检查 loss_total 张量中是否有任何元素是 NaN 或 Inf。
            if tf.math.reduce_any(tf.math.logical_or(tf.math.is_nan(loss), tf.math.is_inf(loss))):
                raise ValueError(f'ERROR: loss is NaN or Inf at epoch {epoch}. Exiting.')

        # 模型指标评测
        print(f'epoch = {epoch + 1}, Loss = {loss.numpy():.4f}, ', end='')
        HR_k, NDCG_k = model_evaluate(
            data.n_users, data.n_items, lam_1,
            E_Gr, E_Gs, E_Gv, E_Gt,
            data.train_items_of_user, data.test_items_of_user,
            k, n_cores
        )
        print(f'HR@{k} = {HR_k * 100:.4f}%, NDCG@{k} = {NDCG_k:.4f}')
        res = dict()
        res['epoch'] = epoch + 1
        res['Loss'] = loss.numpy()
        res[f'HR@{k}'] = HR_k
        res[f'NDCG@{k}'] = NDCG_k
        res[f'sum@{k}'] = HR_k + NDCG_k
        res_all.append(res)

    # 打印训练结果（注：训练轮数不低于25）
    print(f'- result top25 by HR@{k} -')
    res_HR = sorted(res_all, key=lambda x: x[f'HR@{k}'], reverse=True)
    for res in res_HR[0:25]:
        print(f"epoch = {res['epoch']}, Loss = {res['Loss']:.4f}, HR@{k} = {res[f'HR@{k}'] * 100:.4f}%, NDCG@{k} = {res[f'NDCG@{k}']:.4f}")
    print(f'- result top25 by NDCG@{k} -')
    res_NDCG = sorted(res_all, key=lambda x: x[f'NDCG@{k}'], reverse=True)
    for res in res_NDCG[0:25]:
        print(f"epoch = {res['epoch']}, Loss = {res['Loss']:.4f}, HR@{k} = {res[f'HR@{k}'] * 100:.4f}%, NDCG@{k} = {res[f'NDCG@{k}']:.4f}")
    print(f'- result top25 by HR@{k}+NDCG@{k} -')
    res_sum = sorted(res_all, key=lambda x: x[f'sum@{k}'], reverse=True)
    for res in res_sum[0:25]:
        print(f"epoch = {res['epoch']}, Loss = {res['Loss']:.4f}, HR@{k} = {res[f'HR@{k}'] * 100:.4f}%, NDCG@{k} = {res[f'NDCG@{k}']:.4f}")


if __name__ == '__main__':
    train()
