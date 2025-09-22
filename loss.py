import tensorflow as tf


def bpr_loss(user_feature, pos_item_feature, neg_item_feature):
    """
    计算BPR损失
    :param user_feature: 用户特征
    :param pos_item_feature: 与用户有交互的物品特征
    :param neg_item_feature: 与用户无交互的物品特征
    :return: BPR损失
    """
    pos_score = tf.reduce_sum(tf.multiply(user_feature, pos_item_feature), axis=1)
    neg_score = tf.reduce_sum(tf.multiply(user_feature, neg_item_feature), axis=1)
    loss = tf.reduce_mean(tf.nn.softplus(-(pos_score - neg_score)))  # softplus = log(1+exp(x))
    return loss


def correlation_loss(x, block_size):
    """
    计算相关性损失
    :param x: 输入特征，由 batch size 个特征向量组成
    :param block_size: 每个特征向量被划分成 n_block 个子块，每个子块的长度为 block_size
    :return: 相关性损失
    """
    # 获取输入规模（断言：2 <= n_block <= dim）
    batch_size = tf.shape(x)[0]
    dim = tf.shape(x)[1]

    # 根据块长 block_size 对每个特征向量分块
    n_block = dim // block_size
    x = x[:, :n_block * block_size]

    # 计算正交损失，使得每个特征向量的各个分块之间两两正交
    x = tf.reshape(x, [batch_size, n_block, block_size])  # 将每个特征向量的子块逐行堆叠成矩阵：[B,n*s]->[B,n,s]。
    x = tf.math.l2_normalize(x, axis=-1, epsilon=1e-12)  # 对每个（分块）向量长度归一化，使得每个向量与自己的内积为 1
    x_T = tf.transpose(x, perm=[0, 2, 1])
    G = tf.matmul(x, x_T)  # 得到子块两两之间内积
    I = tf.eye(n_block, batch_shape=[batch_size], dtype=G.dtype)
    G_off_diag = tf.multiply(G, 1.0 - I)  # 对应元素相乘，去除了G的对角线（不对对角线的元素进行惩罚）

    # 返回损失
    loss = tf.reduce_sum(tf.square(G_off_diag)) / tf.reduce_sum(1.0 - I)
    return loss


def model_loss(n_users, n_items, block_size, lam,
               user_batch, pos_item_batch, neg_item_batch,
               item_batch, pos_entity_batch, neg_entity_batch,
               E_Gr, E_Gs, E_Gv, E_Gt, E_Gr_cf, E_Gs_cf, E_Gv_cf, E_Gt_cf):
    # 图 Gr 上的 bpr 损失
    user_feature_Gr = E_Gr[:n_users]
    item_feature_Gr = E_Gr[n_users:]
    loss_Gr = bpr_loss(
        tf.nn.embedding_lookup(user_feature_Gr, user_batch),
        tf.nn.embedding_lookup(item_feature_Gr, pos_item_batch),
        tf.nn.embedding_lookup(item_feature_Gr, neg_item_batch)
    )

    # 图 Gs 上的 bpr 损失
    user_feature_Gs = E_Gs[:n_users]
    item_feature_Gs = E_Gs[n_users:n_users + n_items]
    entity_feature_Gs = E_Gs[n_users + n_items:]
    loss_Gs = bpr_loss(
        tf.nn.embedding_lookup(user_feature_Gs, user_batch),
        tf.nn.embedding_lookup(item_feature_Gs, pos_item_batch),
        tf.nn.embedding_lookup(item_feature_Gs, neg_item_batch)
    ) + bpr_loss(
        tf.nn.embedding_lookup(item_feature_Gs, item_batch),
        tf.nn.embedding_lookup(entity_feature_Gs, pos_entity_batch),
        tf.nn.embedding_lookup(entity_feature_Gs, neg_entity_batch)
    )

    # 图 Gv 上的 bpr 损失
    user_feature_Gv = E_Gv[:n_users]
    img_feature_Gv = E_Gv[n_users:]
    loss_Gv = bpr_loss(
        tf.nn.embedding_lookup(user_feature_Gv, user_batch),
        tf.nn.embedding_lookup(img_feature_Gv, pos_item_batch),
        tf.nn.embedding_lookup(img_feature_Gv, neg_item_batch)
    )

    # 图 Gt 上的 bpr 损失
    if E_Gt is not None:
        user_feature_Gt = E_Gt[:n_users]
        text_feature_Gt = E_Gt[n_users:]
        loss_Gt = bpr_loss(
            tf.nn.embedding_lookup(user_feature_Gt, user_batch),
            tf.nn.embedding_lookup(text_feature_Gt, pos_item_batch),
            tf.nn.embedding_lookup(text_feature_Gt, neg_item_batch)
        )
    else:
        loss_Gt = 0.0

    loss_backbone = loss_Gr + loss_Gs + loss_Gv + loss_Gt

    # 反事实层损失
    user_feature_Gr_cf = E_Gr_cf[:n_users]
    item_feature_Gr_cf = E_Gr_cf[n_users:]
    loss_Gr_cf = bpr_loss(
        tf.nn.embedding_lookup(user_feature_Gr_cf, user_batch),
        tf.nn.embedding_lookup(item_feature_Gr_cf, pos_item_batch),
        tf.nn.embedding_lookup(item_feature_Gr_cf, neg_item_batch)
    )
    user_feature_Gs_cf = E_Gs_cf[:n_users]
    item_feature_Gs_cf = E_Gs_cf[n_users:n_users + n_items]
    loss_Gs_cf = bpr_loss(
        tf.nn.embedding_lookup(user_feature_Gs_cf, user_batch),
        tf.nn.embedding_lookup(item_feature_Gs_cf, pos_item_batch),
        tf.nn.embedding_lookup(item_feature_Gs_cf, neg_item_batch)
    )
    user_feature_Gv_cf = E_Gv_cf[:n_users]
    img_feature_Gv_cf = E_Gv_cf[n_users:]
    loss_Gv_cf = bpr_loss(
        tf.nn.embedding_lookup(user_feature_Gv_cf, user_batch),
        tf.nn.embedding_lookup(img_feature_Gv_cf, pos_item_batch),
        tf.nn.embedding_lookup(img_feature_Gv_cf, neg_item_batch)
    )
    if E_Gt_cf is not None:
        user_feature_Gt_cf = E_Gt_cf[:n_users]
        text_feature_Gt_cf = E_Gt_cf[n_users:]
        loss_Gt_cf = bpr_loss(
            tf.nn.embedding_lookup(user_feature_Gt_cf, user_batch),
            tf.nn.embedding_lookup(text_feature_Gt_cf, pos_item_batch),
            tf.nn.embedding_lookup(text_feature_Gt_cf, neg_item_batch)
        )
    else:
        loss_Gt_cf = 0.0

    loss_causaldifference = loss_Gr_cf + loss_Gs_cf + loss_Gv_cf + loss_Gt_cf

    # 解纠缠损失
    loss_Gr_disentangled = (correlation_loss(tf.nn.embedding_lookup(user_feature_Gr, user_batch), block_size) +
                            correlation_loss(tf.nn.embedding_lookup(item_feature_Gr, pos_item_batch), block_size) +
                            correlation_loss(tf.nn.embedding_lookup(item_feature_Gr, neg_item_batch), block_size))
    loss_Gs_disentangled = (correlation_loss(tf.nn.embedding_lookup(user_feature_Gs, user_batch), block_size) +
                            correlation_loss(tf.nn.embedding_lookup(item_feature_Gs, pos_item_batch), block_size) +
                            correlation_loss(tf.nn.embedding_lookup(item_feature_Gs, neg_item_batch), block_size) +
                            correlation_loss(tf.nn.embedding_lookup(item_feature_Gs, item_batch), block_size) +
                            correlation_loss(tf.nn.embedding_lookup(entity_feature_Gs, pos_entity_batch), block_size) +
                            correlation_loss(tf.nn.embedding_lookup(entity_feature_Gs, neg_entity_batch), block_size))
    loss_Gv_disentangled = (correlation_loss(tf.nn.embedding_lookup(user_feature_Gv, user_batch), block_size) +
                            correlation_loss(tf.nn.embedding_lookup(img_feature_Gv, pos_item_batch), block_size) +
                            correlation_loss(tf.nn.embedding_lookup(img_feature_Gv, neg_item_batch), block_size))

    if E_Gt is not None:
        loss_Gt_disentangled = (correlation_loss(tf.nn.embedding_lookup(user_feature_Gt, user_batch), block_size) +
                                correlation_loss(tf.nn.embedding_lookup(text_feature_Gt, pos_item_batch), block_size) +
                                correlation_loss(tf.nn.embedding_lookup(text_feature_Gt, neg_item_batch), block_size))
    else:
        loss_Gt_disentangled = 0.0
    loss_disentangled = loss_Gr_disentangled + loss_Gs_disentangled + loss_Gv_disentangled + loss_Gt_disentangled

    # 组合所有得到的损失
    return loss_backbone + lam['lambda_cf'] * loss_causaldifference + lam['lambda_disentangled'] * loss_disentangled
